"""Routes bundles of ports (river routing).

get bundle is the generic river routing function
route_bundle calls different function depending on the port orientation.

 - route_bundle_same_axis: ports facing each other with arbitrary pitch on each side
 - route_bundle_corner: 90Deg / 270Deg between ports with arbitrary pitch
 - route_bundle_udirect: ports with direct U-turns
 - route_bundle_uindirect: ports with indirect U-turns

"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Any, Literal, cast
from warnings import warn

import kfactory as kf
from kfactory.routing.generic import ManhattanRoute
from kfactory.routing.optical import PathLengthConfig
from kfactory.schematic import Constraint

import gdsfactory as gf
from gdsfactory.config import CONF
from gdsfactory.routing.auto_taper import add_auto_tapers
from gdsfactory.routing.resolve_pins import resolve_pins
from gdsfactory.routing.sort_ports import get_port_x, get_port_y
from gdsfactory.routing.utils import (
    get_default_bend,
    to_kf_error_action,
    validate_bend90,
)
from gdsfactory.typings import (
    STEP_DIRECTIVES,
    ComponentSpec,
    Coordinates,
    CrossSectionSpec,
    LayerSpec,
    LayerSpecs,
    LayerTransitions,
    Pin,
    Port,
    Ports,
    Step,
)

OpticalManhattanRoute = ManhattanRoute

TOLERANCE = 1


def get_min_spacing(
    ports1: Ports,
    ports2: Ports,
    separation: float = 5.0,
    radius: float = 5.0,
    sort_ports: bool = True,
) -> float:
    """Returns the minimum amount of spacing in um required to create a fanout.

    Args:
        ports1: first list of ports.
        ports2: second list of ports.
        separation: minimum separation between two straights in um.
        radius: bend radius in um.
        sort_ports: sort the ports according to the axis.

    """
    if not ports1 or not ports2:
        raise ValueError("ports1 and ports2 must be non-empty")
    if len(ports1) != len(ports2):
        raise ValueError(f"ports1={len(ports1)} and ports2={len(ports2)} must be equal")

    axis = "X" if ports1[0].orientation in [0, 180] else "Y"
    j = 0
    min_j = 0
    max_j = 0
    if sort_ports:
        if axis in {"X", "x"}:
            ports1 = sorted(ports1, key=get_port_y)
            ports2 = sorted(ports2, key=get_port_y)
        else:
            ports1 = sorted(ports1, key=get_port_x)
            ports2 = sorted(ports2, key=get_port_x)

    for port1, port2 in zip(ports1, ports2, strict=False):
        if axis in {"X", "x"}:
            x1 = get_port_y(port1)
            x2 = get_port_y(port2)
        else:
            x1 = get_port_x(port1)
            x2 = get_port_x(port2)
        if x2 >= x1:
            j += 1
        else:
            j -= 1
        if j < min_j:
            min_j = j
        if j > max_j:
            max_j = j
    return (max_j - min_j) * separation + 2 * radius + 1.0


def _ensure_manhattan_waypoints(
    waypoints: list[kf.kdb.DPoint],
    start_port: gf.Port | None = None,
) -> list[kf.kdb.DPoint]:
    """Insert corner points between non-Manhattan waypoints to make the path Manhattan.

    For each pair of consecutive waypoints that are not axis-aligned,
    an intermediate corner point is inserted so all segments are
    either purely horizontal or purely vertical.

    Args:
        waypoints: list of waypoints that may contain non-Manhattan segments.
        start_port: optional start port to determine initial routing direction.

    Returns:
        list of waypoints with corner points inserted where needed.
    """
    if len(waypoints) < 2:
        return list(waypoints)

    tol = 1.5 * gf.kcl.dbu
    go_horizontal_first = (
        int(start_port.orientation) % 360 in {0, 180}
        if start_port is not None and start_port.orientation is not None
        else True
    )
    result = [waypoints[0]]
    for i in range(1, len(waypoints)):
        prev = result[-1]
        curr = waypoints[i]

        dx = abs(curr.x - prev.x)
        dy = abs(curr.y - prev.y)

        if dx < tol or dy < tol:
            # Manhattan segment — update direction from actual geometry
            go_horizontal_first = dx >= dy
            result.append(curr)
            continue

        # Non-Manhattan segment: insert corner, then alternate for next
        corner = (
            kf.kdb.DPoint(curr.x, prev.y)
            if go_horizontal_first
            else kf.kdb.DPoint(prev.x, curr.y)
        )
        go_horizontal_first = not go_horizontal_first
        result.append(corner)
        result.append(curr)

    # Collapse collinear runs: kfactory treats every waypoint as a bundle front,
    # so redundant intermediate points on the same axis produce degenerate routing.
    if len(result) >= 3:
        collapsed = [result[0]]
        for i in range(1, len(result) - 1):
            prev, curr, nxt = result[i - 1], result[i], result[i + 1]
            same_x = abs(prev.x - curr.x) < tol and abs(curr.x - nxt.x) < tol
            same_y = abs(prev.y - curr.y) < tol and abs(curr.y - nxt.y) < tol
            if not same_x and not same_y:
                collapsed.append(curr)
        collapsed.append(result[-1])
        return collapsed
    return result


def route_bundle(
    component: gf.Component,
    ports1: Port | Ports | list[Pin] | None = None,
    ports2: Port | Ports | list[Pin] | None = None,
    cross_section: CrossSectionSpec | None = None,
    layer: LayerSpec | None = None,
    separation: float = 3.0,
    bend: ComponentSpec | tuple[ComponentSpec, ComponentSpec] | None = None,
    sort_ports: bool = False,
    start_straight_length: float = 0,
    end_straight_length: float = 0,
    min_straight_taper: float = 100,
    taper: ComponentSpec | None = None,
    port_type: str | None = None,
    collision_check_layers: LayerSpecs | None = None,
    on_collision: Literal["error", "show_error", "warning", "ignore"] | None = None,
    on_placer_error: Literal["error", "show_error", "warning", "ignore"] | None = None,
    bboxes: Sequence[kf.kdb.DBox] | None = None,
    allow_width_mismatch: bool | None = None,
    allow_layer_mismatch: bool | None = None,
    allow_type_mismatch: bool | None = None,
    radius: float | None = None,
    route_width: float | None = None,
    straight: ComponentSpec = "straight",
    sbend: ComponentSpec | None = None,
    auto_taper: bool = True,
    auto_taper_taper: ComponentSpec | None = None,
    waypoints: Coordinates | Sequence[gf.kdb.DPoint] | None = None,
    steps: Sequence[Step] | None = None,
    start_angles: float | list[float] | None = None,
    end_angles: float | list[float] | None = None,
    router: Literal["optical", "electrical"] | None = None,
    layer_transitions: LayerTransitions | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    raise_on_error: bool | None = None,
    path_length_matching_config: PathLengthConfig | None = None,
    constraints: Sequence[Constraint] | None = None,
    layer_label: LayerSpec | None = None,
    port1: Port | None = None,
    port2: Port | None = None,
    name: str | None = None,
) -> list[ManhattanRoute]:
    """Places a bundle of routes to connect two groups of ports.

    Routes connect a bundle of ports with a river router.
    Chooses the correct routing function depending on port angles.

    Can also be used with single ports instead of lists, replacing route_single.

    Args:
        component: component to add the routes to.
        ports1: starting port or list of starting ports.
        ports2: end port or list of end ports.
        cross_section: CrossSection or function that returns a cross_section.
            Required unless both layer and route_width are given. Mutually exclusive with layer.
        layer: layer to use for the route. Requires route_width. Mutually exclusive with cross_section.
        separation: bundle separation (center to center) in um.
        bend: function for the bend. If None, follows the type of the ports being
            routed: wire_corner for an electrical route (wire_corner_sections for a
            multi-section one), bend_euler otherwise. For asymmetric cross sections,
            factories must accept angle=90 and angle=-90. Alternatively, pass a pair
            of opposite-handed bend cells with the same cross section.
        sort_ports: sort port coordinates.
        start_straight_length: minimum straight length in um after the start ports.
        end_straight_length: minimum straight length in um before the end ports.
        min_straight_taper: minimum straight length in um before attempting to place tapers.
        taper: function for tapering long straight waveguides beyond min_straight_taper. Defaults to None.
        port_type: port type to route. If None, uses the port_type of the first port in ports1.
        collision_check_layers: list of layers to check for collisions.
        on_collision: action to take on route collision. "error" raises an exception.
            "show_error" records the error in klayout's marker database.
            "warning" emits a warning and falls back to error markers.
            "ignore" places the route without checking for collisions.
            If None, uses CONF.on_collision ("warning" by default). See also raise_on_error.
        on_placer_error: action to take on placer error. Same options as on_collision.
            If None, uses CONF.on_placer_error ("warning" by default).
        bboxes: list of bounding boxes to avoid collisions.
        allow_width_mismatch: allow different port widths.
        allow_layer_mismatch: allow different port layers to connect.
        allow_type_mismatch: allow different port types to connect.
        radius: bend radius. If None, defaults to cross_section.radius.
        route_width: width of the route. If None, defaults to cross_section.width.
        straight: function for the straight. Defaults to straight.
        sbend: function for the s-bend. If None, s-bends are not used in the routing.
        auto_taper: if True, auto-tapers ports to the cross-section of the route.
        auto_taper_taper: deprecated, use layer_transitions instead. When set together with
            auto_taper=True this taper is used and layer_transitions is ignored.
        waypoints: list of waypoints to add to the route.
        steps: list of steps to add to the route.
            Each step is a dict with keys: x (absolute), y (absolute), dx (relative), dy (relative).
            Use x/y to set an absolute coordinate and dx/dy to shift relative to the current position.
        start_angles: overrides the orientation of the start ports. Pass a single value to apply
            it to every port, or one value per port.
        end_angles: overrides the orientation of the end ports. Pass a single value to apply it
            to every port, or one value per port. Without waypoints all end angles must match.
        router: deprecated and ignored. Passing any value emits a warning.
        layer_transitions: dictionary of layer transitions to use for the routing when auto_taper=True.
        show_waypoints: if True, places markers at each waypoint or step. No effect when neither
            waypoints nor steps are given.
        layer_marker: layer for the waypoint and step markers. Setting it places markers even when
            show_waypoints=False. If None and show_waypoints=True, uses CONF.layer_marker.
        raise_on_error: if True, raises an exception on routing error instead of adding error markers.
            If None, uses CONF.raise_on_error (False by default).
        path_length_matching_config: path length matching configuration. Convenience \
            shortcut that is converted into a single ``kf.schematic.PathLengthMatch`` \
            constraint. Mutually exclusive with ``constraints``.
        constraints: list of kfactory routing constraints (``kf.schematic.Constraint`` \
            instances, e.g. ``kf.schematic.PathLengthMatch``) passed through to \
            kfactory. Mutually exclusive with ``path_length_matching_config``.
        layer_label: layer to place length labels (in um) on the route.
        port1: deprecated, use ports1. Single start port for single-port routing.
        port2: deprecated, use ports2. Single end port for single-port routing.
        name: Name for the route. This is not important yet, but once constraints are implemented, the constraint, depending
            on the constraint class, might check against names to make enforcement or checking decisions.

    Example:
        ```python
        import gdsfactory as gf

        dy = 200.0
        xs1 = [-500, -300, -100, -90, -80, -55, -35, 200, 210, 240, 500, 650]

        pitch = 10.0
        N = len(xs1)
        xs2 = [-20 + i * pitch for i in range(N // 2)]
        xs2 += [400 + i * pitch for i in range(N // 2)]

        a1 = 90
        a2 = a1 + 180

        ports1 = [gf.Port(name=f"top_{i}", center=(xs1[i], +0), width=0.5, orientation=a1, layer=(1, 0)) for i in range(N)]
        ports2 = [gf.Port(name=f"bot_{i}", center=(xs2[i], dy), width=0.5, orientation=a2, layer=(1, 0)) for i in range(N)]

        c = gf.Component()
        gf.routing.route_bundle(component=c, ports1=ports1, ports2=ports2, cross_section='strip', separation=5)
        c.plot()
        ```
    """
    name = name or "unnamed_route_bundle"
    if on_collision is None:
        on_collision = CONF.on_collision
    if on_placer_error is None:
        on_placer_error = CONF.on_placer_error

    if raise_on_error is None:
        raise_on_error = CONF.raise_on_error

    # Support deprecated port1/port2 keyword arguments
    if port1 is not None:
        if ports1 is not None:
            raise ValueError("Cannot specify both ports1 and port1")
        ports1 = port1
    if port2 is not None:
        if ports2 is not None:
            raise ValueError("Cannot specify both ports2 and port2")
        ports2 = port2

    if ports1 is None or ports2 is None:
        raise ValueError("ports1 and ports2 are required")

    # Wrap single ports in lists
    if isinstance(ports1, kf.DPort):
        ports1 = [ports1]
    if isinstance(ports2, kf.DPort):
        ports2 = [ports2]

    # Ensure ports are lists (they may be reversed, generators, etc.)
    port_list1 = list(ports1)
    port_list2 = list(ports2)

    # Resolve Pin inputs to Ports
    if port_list1 and isinstance(port_list1[0], kf.DPin):
        if not (port_list2 and isinstance(port_list2[0], kf.DPin)):
            raise TypeError(
                "Cannot mix Pins and Ports. "
                "If ports1 contains Pins, ports2 must also contain Pins."
            )
        port_list1, port_list2 = resolve_pins(  # type: ignore[assignment]
            cast(list[Pin], port_list1), cast(list[Pin], port_list2)
        )
    elif port_list2 and isinstance(port_list2[0], kf.DPin):
        raise TypeError(
            "Cannot mix Pins and Ports. "
            "If ports2 contains Pins, ports1 must also contain Pins."
        )

    if show_waypoints and layer_marker is None:
        layer_marker = gf.CONF.layer_marker

    component = gf.Component(base=component.base)  # type: ignore[call-overload]
    ports1_resolved = [gf.Port(base=p1.base) for p1 in cast(list[kf.DPort], port_list1)]
    ports2_resolved = [gf.Port(base=p2.base) for p2 in cast(list[kf.DPort], port_list2)]

    if router:
        warnings.warn(
            f"The argument {router=} is ignored and will be removed in a future release.",
            stacklevel=2,
        )

    if cross_section is None:
        if layer is None or route_width is None:
            raise ValueError(
                f"Either {cross_section=} or {layer=} and {route_width=} must be provided"
            )
    elif layer is not None:
        raise ValueError(
            f"Cannot have both {layer=} and {cross_section=} provided. Choose one."
        )

    c = component
    ports1_ = ports1_resolved
    ports2_ = ports2_resolved
    port_type = port_type or ports1_[0].port_type

    if cross_section is None:
        cross_section = partial(
            gf.cross_section.cross_section,
            layer=cast("LayerSpec", layer),
            width=cast("float", route_width),
        )

    if len(ports1_) != len(ports2_):
        raise ValueError(
            f"ports1={len(ports1_)} and ports2={len(ports2_)} must be equal"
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

    def get_bend(spec: ComponentSpec, **kwargs: Any) -> gf.Component:
        if isinstance(spec, gf.Component):
            return spec
        return gf.get_component(
            spec, cross_section=cross_section, radius=radius, width=width, **kwargs
        )

    bend90: gf.Component | tuple[gf.Component, gf.Component]
    if isinstance(bend, tuple):
        bend90 = (get_bend(bend[0]), get_bend(bend[1]))
    elif isinstance(xs, gf.AsymmetricCrossSection) and not isinstance(
        bend, gf.Component
    ):
        bend90 = (get_bend(bend, angle=90), get_bend(bend, angle=-90))
    else:
        bend90 = get_bend(bend)
    for bend_cell in bend90 if isinstance(bend90, tuple) else (bend90,):
        validate_bend90(bend_cell, port_type, default_bend)

    taper_cell = gf.get_component(taper) if taper else None

    if collision_check_layers:
        collision_check_layer_enums = [
            gf.get_layer(layer) for layer in collision_check_layers
        ]
    else:
        collision_check_layer_enums = None

    bboxes = list(bboxes or [])

    if steps and waypoints:
        raise ValueError("Provide only one of steps or waypoints")

    for d in steps or []:
        if not isinstance(d, dict):
            raise ValueError(
                f"Invalid step {d!r}. Each step must be a dict with keys (x, y, dx, dy)."
            )
        if not STEP_DIRECTIVES.issuperset(d):
            raise ValueError(
                f"Invalid step directives: {list(d.keys() - STEP_DIRECTIVES)}."
                f"Valid directives are {list(STEP_DIRECTIVES)}"
            )

    if path_length_matching_config is not None and constraints is not None:
        raise ValueError(
            "path_length_matching_config and constraints are mutually exclusive. "
            "Pass a kf.schematic.PathLengthMatch constraint via constraints instead."
        )

    if auto_taper and auto_taper_taper:
        warn(
            "Use of `auto_taper_taper` is deprecated. Please use `layer_transitions` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        taper_ = gf.get_component(auto_taper_taper)
        taper_o1 = taper_.ports[0].name
        taper_o2 = taper_.ports[1].name
        ports1_new: list[gf.Port] = []
        ports2_new: list[gf.Port] = []

        for p1, p2 in zip(ports1_, ports2_, strict=False):
            t1 = c << taper_
            t2 = c << taper_
            t1.connect(taper_o1, p1)
            t2.connect(taper_o1, p2)

            ports1_new.append(t1.ports[taper_o2])
            ports2_new.append(t2.ports[taper_o2])

        ports1_ = ports1_new
        ports2_ = ports2_new

        bbox1 = gf.kdb.DBox()
        bbox2 = gf.kdb.DBox()

        for port in ports1_:
            bbox1 += port.dcplx_trans.disp.to_p()

        for port in ports2_:
            bbox2 += port.dcplx_trans.disp.to_p()

        bboxes.append(bbox1)
        bboxes.append(bbox2)

    elif auto_taper:
        bbox1 = gf.kdb.DBox()
        bbox2 = gf.kdb.DBox()
        for port in ports1_:
            bbox1 += port.dcplx_trans.disp.to_p()

        for port in ports2_:
            bbox2 += port.dcplx_trans.disp.to_p()

        tapered = add_auto_tapers(
            component,
            ports1_ + ports2_,
            cross_section=xs,
            layer_transitions=layer_transitions,
        )
        ports1_, ports2_ = tapered[: len(ports1_)], tapered[len(ports1_) :]

        for port in ports1_:
            bbox1 += port.dcplx_trans.disp.to_p()

        for port in ports2_:
            bbox2 += port.dcplx_trans.disp.to_p()

        bboxes.append(bbox1)
        bboxes.append(bbox2)
        # component.shapes(component.kcl.layer(1,0)).insert(bbox)

    if steps:
        waypoints = []
        x, y = ports1_[0].center
        for d in steps:
            x = d.get("x", x) + d.get("dx", 0)
            y = d.get("y", y) + d.get("dy", 0)
            waypoints += [(x, y)]  # type: ignore[arg-type]
            if layer_marker:
                marker = component << gf.components.rectangle(
                    size=(10, 10), layer=layer_marker, centered=True
                )
                marker.center = (x, y)

    if waypoints is not None and steps and len(waypoints) < 2:
        x1, y1 = ports1_[0].center
        port2 = ports2_[0]
        x2, y2 = port2.center
        orientation = port2.orientation
        if orientation is not None and int(orientation) in {0, 180}:
            yt = y1 + (y2 - y1) / 3
            ytt = y1 + 2 * (y2 - y1) / 3
            waypoints = [(x, yt), (x, ytt)]
        elif orientation is not None and int(orientation) in {90, 270}:
            xt = x1 + (x2 - x1) / 3
            xtt = x1 + 2 * (x2 - x1) / 3
            waypoints = [(xt, y), (xtt, y)]

    waypoints_: list[kf.kdb.DPoint] | None
    if waypoints is None:
        waypoints_ = None
    else:
        waypoints_ = [
            p if isinstance(p, kf.kdb.DPoint) else kf.kdb.DPoint(p[0], p[1])
            for p in waypoints
        ]

    if layer_marker and waypoints_ is not None:
        for p in waypoints_:
            marker = component << gf.components.rectangle(
                size=(10, 10), layer=layer_marker, centered=True
            )
            marker.center = (p.x, p.y)

    if waypoints_ is not None and len(waypoints_) >= 2:
        waypoints_ = _ensure_manhattan_waypoints(waypoints_, start_port=ports1_[0])

    def straight_um(width: float, length: float) -> gf.Component:
        return gf.get_component(
            straight, length=length, cross_section=cross_section, width=width
        )

    if sbend:

        def _sbend(
            c: gf.kf.ProtoTKCell[Any], offset: float, length: float, width: float
        ) -> gf.kf.DInstanceGroup:
            sb = gf.get_component(
                sbend,
                cross_section=cross_section,
                width=width,
                size=(length, offset),
            )
            sb_ref = component << sb
            return gf.kf.DInstanceGroup(insts=[sb_ref], ports=list(sb_ref.ports))

    if path_length_matching_config is not None:
        route_constraints: list[Constraint] = [
            kf.schematic.PathLengthMatch(
                route_names=[name],
                instance_names=[],
                on_failure=None,
                loops=path_length_matching_config.get("loops", 1),
                loop_side=path_length_matching_config.get("loop_side", -1),
                element=path_length_matching_config.get("element", -1),
                loop_position=path_length_matching_config.get("loop_position", -1),
                length=path_length_matching_config.get("total_length"),
                all=True,
            )
        ]
    else:
        route_constraints = list(constraints or [])

    try:
        check_port_pairs(
            ports1_,
            ports2_,
            allow_width_mismatch=allow_width_mismatch,
            allow_layer_mismatch=allow_layer_mismatch,
            allow_type_mismatch=allow_type_mismatch,
            sort_ports=sort_ports,
        )
        route = kf.routing.optical.route_bundle(
            component,
            ports1_,
            ports2_,
            separation=separation,
            straight_factory=straight_um,
            bend90_cell=bend90,
            taper_cell=taper_cell,
            starts=start_straight_length,
            ends=end_straight_length,
            min_straight_taper=min_straight_taper,
            place_port_type=port_type,
            collision_check_layers=[
                c.kcl.layout.get_info(layer) for layer in collision_check_layer_enums
            ]
            if collision_check_layer_enums
            else None,
            on_collision=to_kf_error_action(on_collision),
            on_placer_error=to_kf_error_action(on_placer_error),
            allow_width_mismatch=allow_width_mismatch,
            allow_layer_mismatch=allow_layer_mismatch,
            allow_type_mismatch=allow_type_mismatch,
            bboxes=list(bboxes or []),
            route_width=width,
            sort_ports=sort_ports,
            waypoints=waypoints_,
            end_angles=end_angles,
            start_angles=start_angles,
            constraints=route_constraints,
            sbend_factory=_sbend if sbend else None,
        )
    except Exception as e:
        if raise_on_error:
            if "kdb.Trans" in str(e):
                raise ValueError("You need at least 2 waypoints or steps.") from e
            if "non-manhattan" in str(e):
                raise ValueError(
                    "Waypoints need to be Manhattan (axis-aligned) coordinates."
                ) from e
            raise

        if "kdb.Trans" in str(e):
            e = ValueError("You need at least 2 waypoints or steps.")
        elif "non-manhattan" in str(e):
            e = ValueError("Waypoints need to be Manhattan (axis-aligned) coordinates.")
        gf.logger.error(f"Error in route_bundle: {e}")
        warn(f"Routing failed: {e}", stacklevel=2)
        layer_error_path = gf.get_layer_info(gf.CONF.layer_error_path)
        route = kf.routing.electrical.route_bundle(
            component,
            ports1_,
            ports2_,
            separation=separation,
            starts=start_straight_length,
            ends=end_straight_length,
            on_collision=None,
            on_placer_error=None,
            bboxes=bboxes,
            route_width=width,
            sort_ports=sort_ports,
            waypoints=waypoints_,
            end_angles=end_angles,
            start_angles=start_angles,
            place_layer=layer_error_path,
        )

        if waypoints and waypoints_ is not None:
            layer_marker = gf.CONF.layer_error_path
            for p in waypoints_:
                marker = component << gf.components.rectangle(
                    size=(10, 10), layer=layer_marker, centered=True
                )
                marker.center = (p.x, p.y)

    if layer_label:
        for route_i in route:
            c.add_label(
                text=f"{c.kcl.to_um(route_i.length):.3f}",
                layer=layer_label,
                position=route_i.instances[0].dcenter,
            )

    return route


def _layer_label(layer: int) -> str:
    """Returns the layer name, or ``layer/datatype`` for layers without a name."""
    if gf.get_active_pdk().layers is not None:
        try:
            return gf.get_layer_name(layer)
        except (KeyError, ValueError):
            pass
    return str(gf.get_layer_info(layer))


def check_port_pairs(
    ports1: Sequence[Port],
    ports2: Sequence[Port],
    allow_width_mismatch: bool | None = None,
    allow_layer_mismatch: bool | None = None,
    allow_type_mismatch: bool | None = None,
    sort_ports: bool = False,
) -> None:
    """Raises if the two ends of a route differ in width, layer or port type.

    The router only checks the start of each route, so a mismatch at the end
    would otherwise give a route that silently connects incompatible ports.

    Args:
        ports1: start ports.
        ports2: end ports, in the same order as ports1.
        allow_width_mismatch: allow different widths. None uses the kfactory config.
        allow_layer_mismatch: allow different layers. None uses the kfactory config.
        allow_type_mismatch: allow different port types. None uses the kfactory config.
        sort_ports: the router pairs the ports after sorting them. The pairs are
            not known here, so check that every end port matches some port on
            the other side instead.

    Raises:
        ValueError: if the two port lists have different lengths, or a checked
            property differs between the paired ports.
    """
    if len(ports1) != len(ports2):
        raise ValueError(
            "ports1 and ports2 must have the same length: "
            f"{len(ports1)} != {len(ports2)}"
        )

    if allow_width_mismatch is None:
        allow_width_mismatch = kf.config.allow_width_mismatch
    if allow_layer_mismatch is None:
        allow_layer_mismatch = kf.config.allow_layer_mismatch
    if allow_type_mismatch is None:
        allow_type_mismatch = kf.config.allow_type_mismatch

    checks: list[tuple[str, str, Any]] = []
    if not allow_width_mismatch:
        checks.append(("width", "allow_width_mismatch", lambda p: p.width))
    if not allow_layer_mismatch:
        checks.append(("layer", "allow_layer_mismatch", lambda p: p.layer))
    if not allow_type_mismatch:
        checks.append(("port_type", "allow_type_mismatch", lambda p: p.port_type))

    def _label(name: str, value: Any) -> str:
        return repr(_layer_label(value) if name == "layer" else value)

    def _pairs() -> list[tuple[Port, Port]]:
        if not sort_ports:
            return list(zip(ports1, ports2, strict=True))
        # Pair every port with a port of the other side that has the same values,
        # or with the first one, so that the error names a real mismatch.
        pairs: list[tuple[Port, Port]] = []
        for side, other in ((ports1, ports2), (ports2, ports1)):
            for p in side:
                keys = tuple(get(p) for _, _, get in checks)
                if not any(
                    tuple(get(o) for _, _, get in checks) == keys for o in other
                ):
                    pairs.append((p, other[0]) if side is ports1 else (other[0], p))
        return pairs

    for p1, p2 in _pairs():
        mismatches = [
            f"{name} {_label(name, get(p1))} != {_label(name, get(p2))} ({flag})"
            for name, flag, get in checks
            if get(p1) != get(p2)
        ]
        if mismatches:
            raise ValueError(
                f"Cannot route port {p1.name!r} to port {p2.name!r}: "
                + ", ".join(mismatches)
                + ". Set the allow_* flag to True to route anyway."
            )


route_bundle_electrical = partial(
    route_bundle,
    port_type="electrical",
    allow_width_mismatch=True,
)
