"""`route_single` places a Manhattan route between two ports.

`route_single` only works for an individual routes. For routing groups of ports you need to use `route_bundle` instead

To make a route, you need to supply:

 - input port
 - output port
 - bend
 - straight
 - taper to taper to wider straights and reduce straight loss (Optional)

To generate a route:

 1. Generate the backbone of the route.
 This is a list of manhattan coordinates that the route would pass through
 if it used only sharp bends (right angles)

 2. Replace the corners by bend references
 (with rotation and position computed from the manhattan backbone)

 3. Add tapers if needed and if space permits

 4. generate straight portions in between tapers or bends

"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal, cast

import kfactory as kf
from kfactory.routing.generic import ManhattanRoute
from kfactory.routing.optical import place_manhattan

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.config import CONF
from gdsfactory.routing.auto_taper import add_auto_tapers
from gdsfactory.routing.utils import (
    get_default_bend,
    get_pdk_port_cross_section,
    to_kf_error_action,
    validate_bend90,
)
from gdsfactory.typings import (
    STEP_DIRECTIVES,
    ComponentSpec,
    CrossSectionSpec,
    LayerSpec,
    LayerTransitions,
    Port,
    Step,
    WayPoints,
)


def route_single(
    component: Component,
    port1: Port,
    port2: Port,
    cross_section: CrossSectionSpec | None = None,
    layer: LayerSpec | None = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec = "straight",
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    waypoints: WayPoints | None = None,
    steps: Sequence[Step] | None = None,
    port_type: str | None = None,
    allow_width_mismatch: bool = False,
    radius: float | None = None,
    route_width: float | None = None,
    auto_taper: bool = True,
    on_collision: Literal["error", "show_error", "warning", "ignore"] | None = None,
    on_placer_error: Literal["error", "show_error", "warning", "ignore"] | None = None,
    on_error: Literal["error"] | None = None,
    layer_transitions: LayerTransitions | None = None,
    raise_on_error: bool | None = None,
) -> ManhattanRoute:
    """Returns a Manhattan Route between 2 ports.

    The references are straights, bends and tapers.

    Args:
        component: to place the route into.
        port1: start port.
        port2: end port.
        cross_section: spec.
        layer: layer spec.
        bend: bend spec. If None, follows the type of the ports being routed:
            wire_corner for an electrical route (wire_corner_sections for a
            multi-section one), bend_euler otherwise.
        straight: straight spec.
        start_straight_length: length of starting straight.
        end_straight_length: length of end straight.
        waypoints: optional list of points to pass through.
        steps: optional list of steps to pass through.
            Each step is a dict with keys: x (absolute), y (absolute), dx (relative), dy (relative).
            Use x/y to set an absolute coordinate and dx/dy to shift relative to the current position.
        port_type: port type to route.
        allow_width_mismatch: allow different port widths.
        radius: bend radius. If None, defaults to cross_section.radius.
        route_width: width of the route in um. If None, defaults to cross_section.width.
        auto_taper: add auto tapers.
        on_collision: action to take on route collision. "error" raises an exception.
            "show_error" shows the error in klayout's marker database.
            "warning" emits a warning and falls back to error markers.
            "ignore" places the route without checking for collisions.
            If None, uses CONF.on_collision.
        on_placer_error: action to take on placer error. "error", "show_error" and
            "warning" behave as for on_collision. "ignore" silently falls back to
            error markers. If None, uses CONF.on_placer_error.
        on_error: deprecated, use on_placer_error instead. Maps to on_placer_error.
        layer_transitions: dictionary of layer transitions to use for the routing when auto_taper=True.
        raise_on_error: if True, raises an exception on routing error instead of adding error markers.
            If None, uses CONF.raise_on_error (False by default).

    Example:
        ```python
        import gdsfactory as gf

        c = gf.Component()
        mmi1 = c << gf.components.mmi1x2()
        mmi2 = c << gf.components.mmi1x2()
        mmi2.move((40, 20))
        gf.routing.route_single(c, mmi1.ports["o2"], mmi2.ports["o1"], radius=5, cross_section="strip")
        c.plot()
        ```
    """
    if on_error is not None:
        warnings.warn(
            "on_error is deprecated, use on_placer_error instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        on_placer_error = on_placer_error or (on_error if on_error == "error" else None)

    on_collision = on_collision or CONF.on_collision
    on_placer_error = on_placer_error or CONF.on_placer_error
    if raise_on_error is None:
        raise_on_error = CONF.raise_on_error

    if cross_section is None and (layer is None or route_width is None):
        raise ValueError(
            f"Either {cross_section=} or {layer=} and route_width must be provided"
        )

    c = component
    p1 = port1
    p2 = port2
    port_type = port_type or p1.port_type

    if cross_section is None:
        cross_section = get_pdk_port_cross_section(
            cast("float", route_width), cast("LayerSpec", layer), c.kcl
        )
    if cross_section is None:
        cross_section = gf.cross_section.cross_section(
            layer=cast("LayerSpec", layer),
            width=cast("float", route_width),
            port_names=("e1", "e2") if port_type == "electrical" else ("o1", "o2"),
            port_types=(port_type, port_type),
        )

    if route_width:
        xs = gf.get_cross_section(cross_section, width=route_width)
    else:
        xs = gf.get_cross_section(cross_section)
    width = route_width or xs.width

    radius = radius or xs.radius
    default_bend = get_default_bend(port_type, xs)
    if bend is None:
        bend = default_bend
    bend90 = gf.get_component(bend, cross_section=xs, radius=radius, width=width)
    validate_bend90(bend90, port_type, default_bend)
    if auto_taper:
        p1, p2 = add_auto_tapers(component, [p1, p2], xs, layer_transitions)

    def straight_(width: float, length: float, **kwargs: Any) -> gf.Component:
        straight_xs = kwargs.pop("cross_section", xs)
        return gf.get_component(
            straight, length=length, cross_section=straight_xs, **kwargs
        )

    def straight_dbu(width: int, length: int, **kwargs: Any) -> gf.Component:
        straight_xs = kwargs.pop("cross_section", xs)
        return straight_(
            c.kcl.to_um(width),
            c.kcl.to_um(length),
            cross_section=straight_xs,
            **kwargs,
        )

    if steps and waypoints:
        raise ValueError("Provide only one of steps or waypoints")

    waypoints_list = [] if waypoints is None else list(waypoints)

    if steps:
        x, y = p1.center
        for d in steps:
            if isinstance(d, dict):
                if not STEP_DIRECTIVES.issuperset(d):
                    raise ValueError(
                        f"Invalid step directives: {list(d.keys() - STEP_DIRECTIVES)}."
                        f"Valid directives are {list(STEP_DIRECTIVES)}"
                    )
                x = d.get("x", x) + d.get("dx", 0)
                y = d.get("y", y) + d.get("dy", 0)
            else:
                raise ValueError(
                    f"Invalid step {d!r}. Each step must be a dict with keys (x, y, dx, dy)."
                )
            waypoints_list.append((x, y))

    if waypoints_list and steps and len(waypoints_list) < 2:
        p = waypoints_list[-1]
        x, y = (p.x, p.y) if isinstance(p, kf.kdb.DPoint) else (p[0], p[1])
        x1, y1 = p1.center
        x2, y2 = p2.center
        orientation = p2.orientation
        if orientation is not None and int(orientation) in {0, 180}:
            yt = y1 + (y2 - y1) / 3
            ytt = y1 + 2 * (y2 - y1) / 3
            waypoints_list = [(x, yt), (x, ytt)]
        elif orientation is not None and int(orientation) in {90, 270}:
            xt = x1 + (x2 - x1) / 3
            xtt = x1 + 2 * (x2 - x1) / 3
            waypoints_list = [(xt, y), (xtt, y)]

    if waypoints_list:
        w: list[kf.kdb.Point] = []
        if not isinstance(waypoints_list[0], kf.kdb.DPoint):
            w.append(c.kcl.to_dbu(kf.kdb.DPoint(*p1.center)))
            for p in waypoints_list:
                if isinstance(p, kf.kdb.DPoint):
                    w.append(p.to_itype(c.kcl.dbu))
                else:
                    w.append(c.kcl.to_dbu(kf.kdb.DPoint(p[0], p[1])))
            w.append(c.kcl.to_dbu(kf.kdb.DPoint(*p2.center)))
        else:
            w = [
                p.to_itype(c.kcl.dbu)
                for p in cast("Sequence[gf.kdb.DPoint]", waypoints_list)
            ]

        try:
            return place_manhattan(
                component.to_itype(),
                p1=p1.to_itype(),
                p2=p2.to_itype(),
                straight_factory=straight_dbu,
                bend90_cell=bend90.to_itype(),
                pts=w,
                port_type=port_type,
                allow_width_mismatch=allow_width_mismatch,
                route_width=c.kcl.to_dbu(width),
            )
        except Exception as e:
            if on_placer_error == "error" or (
                raise_on_error and on_placer_error == "warning"
            ):
                raise kf.routing.generic.PlacerError(
                    f"Error while trying to place route from {p1.name} to {p2.name} at"
                    f" points (dbu): {w}"
                ) from e

            if on_placer_error == "show_error":
                ps = p1
                pe = p2
                c = component
                pts = w
                db = kf.rdb.ReportDatabase("Route Placing Errors")
                cell = db.create_cell(
                    (
                        c.kcl._future_cell_name or c.name
                        if c.name is not None and c.name.startswith("Unnamed_")
                        else c.name
                    )
                    or ""
                )
                cat = db.create_category(f"{ps.name} - {pe.name}")
                it = db.create_item(cell=cell, category=cat)
                it.add_value(
                    f"Error while trying to place route from {ps.name} to {pe.name} at"
                    f" points (dbu): {pts}"
                )
                it.add_value(f"Exception: {e}")
                if route_width is not None:
                    path = kf.kdb.Path(pts, c.kcl.to_dbu(route_width))
                else:
                    path = kf.kdb.Path(pts, c.kcl.to_dbu(ps.width))
                it.add_value(c.kcl.to_um(path.polygon()))
                c.name = (
                    c.kcl._future_cell_name or c.name
                    if c.name is not None and c.name.startswith("Unnamed_")
                    else c.name
                ) or ""
                c.show(lyrdb=db)
                raise kf.routing.generic.PlacerError(
                    f"Error while trying to place route from {ps.name} to {pe.name} at"
                    f" points (dbu): {pts}"
                ) from e

            if on_placer_error == "warning":
                gf.logger.error(f"Error in route_single: {e}")
                warnings.warn(f"Routing failed: {e}", stacklevel=2)

            layer_error = gf.CONF.layer_error_path
            layer_index = c.kcl.layer(*layer_error)
            if route_width is not None:
                path = kf.kdb.Path(w, c.kcl.to_dbu(route_width))
            else:
                path = kf.kdb.Path(w, c.kcl.to_dbu(p1.width))
            c.shapes(layer_index).insert(path)
            return ManhattanRoute(
                backbone=w,
                start_port=p1.to_itype(),
                end_port=p2.to_itype(),
            )

    else:
        try:
            routes = kf.routing.optical.route_bundle(
                c=component,
                start_ports=[p1],
                end_ports=[p2],
                straight_factory=straight_,
                bend90_cell=bend90,
                starts=start_straight_length,
                ends=end_straight_length,
                separation=0,
                place_port_type=port_type,
                allow_width_mismatch=allow_width_mismatch,
                route_width=route_width,
                on_collision=to_kf_error_action(on_collision),
                on_placer_error=to_kf_error_action(on_placer_error),
            )
        except Exception as e:
            if raise_on_error or on_placer_error == "error" or on_collision == "error":
                raise

            if on_placer_error == "show_error" or on_collision == "show_error":
                raise

            if on_placer_error == "warning" or on_collision == "warning":
                gf.logger.error(f"Error in route_single: {e}")
                warnings.warn(f"Routing failed: {e}", stacklevel=2)
        else:
            # No routes returned if placement fails with on_placer_error="ignore"
            if routes:
                return routes[0]

        layer_error_path = gf.get_layer_info(gf.CONF.layer_error_path)
        route = kf.routing.electrical.route_bundle(
            component,
            [p1],
            [p2],
            separation=0,
            starts=start_straight_length,
            ends=end_straight_length,
            on_collision=None,
            on_placer_error=None,
            route_width=width,
            place_layer=layer_error_path,
        )
        return route[0]


def route_single_electrical(
    component: Component,
    port1: Port,
    port2: Port,
    start_straight_length: float | None = None,
    end_straight_length: float | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "metal_routing",
) -> None:
    """Places a route between two electrical ports.

    Args:
        component: The cell to place the route in.
        port1: The first port.
        port2: The second port.
        start_straight_length: The length of the straight at the start of the route.
        end_straight_length: The length of the straight at the end of the route.
        layer: The layer of the route.
        width: The width of the route.
        cross_section: The cross section of the route.

    """
    xs = gf.get_cross_section(cross_section)
    layer = layer or xs.layer
    width = width or xs.width
    layer = gf.get_layer(layer)
    kf.routing.electrical.route_bundle(
        c=component,
        start_ports=[port1],
        end_ports=[port2],
        separation=0,
        route_width=width,
        place_layer=kf.kdb.LayerInfo(layer[0], layer[1])
        if isinstance(layer, tuple)
        else None,
        starts=start_straight_length,
        ends=end_straight_length,
    )
