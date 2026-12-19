"""Place a fiber array and route to it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, TypedDict, Unpack

import gdsfactory as gf
from gdsfactory._migration import MirrorTypeDivergence, mirrors
from gdsfactory._resolve import _rehydrate

from ._smart import _Box
from .route_bundle import get_min_spacing
from .route_single import _factory, _takes_radius, route_single

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import (
        BoundingBoxes,
        ComponentSpec,
        ComponentSpecOrList,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        PortsFactory,
        Step,
        Strs,
    )


__all__ = ["route_fiber_array"]


def _as_component(spec: gt.ComponentSpecOrComponent) -> gf.Component:
    """A component spec as a `Component`: itself, or a name/callable resolved."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)


class _BendOptions(TypedDict, total=False):
    radius: float
    cross_section: gt.CrossSectionSpec


class _BundleOptions(TypedDict, total=False):
    waypoints: Coordinates | None
    steps: Sequence[Step] | None
    start_angles: float | Sequence[float] | None
    end_angles: float | Sequence[float] | None
    layer_label: LayerSpec | None
    show_waypoints: bool
    layer_marker: LayerSpec | None


def _resolve_bend(
    bend: gt.ComponentSpecOrComponent,
    *,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    radius: float | None = None,
) -> gf.Component:
    """Resolve a bend spec (name, callable/partial, dict, or Component) to a Component."""
    if isinstance(bend, gf.Component):
        return bend
    import inspect

    factory = _factory(bend, "bend_euler")
    if isinstance(factory, gf.Component):
        return factory
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )
    bend_kwargs: _BendOptions = {}
    if radius is not None and _takes_radius(factory):
        bend_kwargs["radius"] = radius
    if cross_section is not None and (accepts_kwargs or "cross_section" in parameters):
        bend_kwargs["cross_section"] = cross_section
    return gf.get_component(factory, **bend_kwargs)


def _optical(ports: gf.Ports | list[gf.Port]) -> list[gf.Port]:
    """Optical ports by profile (gdsfactory9's ``port_type`` equivalent).

    A named project profile is optical, as before. A profile resolved lazily
    through the PDK can instead be a builtin rect; it is optical when it is on
    the waveguide layer, matching the inverse electrical test used by
    ``add_fiber_array_optical_south_electrical_north``.
    """
    waveguide_layer = gf.get_layer("WG")[0]
    return [
        port
        for port in ports
        if port.domain == "optical"
        or (port.domain == "unspecified" and port.layer[0] == waveguide_layer)
    ]


def _direction_ports(ports: list[gf.Port]) -> dict[str, list[gf.Port]]:
    """Ports grouped E/N/W/S by orientation, each group sorted like gdsfactory9."""
    direction = {"E": [], "N": [], "W": [], "S": []}
    for port in ports:
        orientation = (port.orientation + 360.0) % 360
        if orientation <= 45.0 or orientation >= 315:
            direction["E"].append(port)
        elif orientation <= 135.0:
            direction["N"].append(port)
        elif orientation <= 225.0:
            direction["W"].append(port)
        else:
            direction["S"].append(port)
    direction["E"].sort(key=lambda port: port.y)
    direction["W"].sort(key=lambda port: port.y)
    direction["N"].sort(key=lambda port: port.x)
    direction["S"].sort(key=lambda port: port.x)
    return direction


def _route(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    *,
    match_fibers: bool,
    cross_section: gf.cross_section.CrossSectionSpec,
    bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
    radius: float,
    start_straight_length: float,
    end_straight_length: float,
    separation: float = 0.0,
    bboxes: Sequence[_Box] = (),
    sort_ports: bool = False,
    auto_taper: bool = False,
    **bundle: Unpack[_BundleOptions],
) -> list[int] | None:
    """Route the bundle, returning the grating index per source for fiber arrays.

    `auto_taper` tapers a port whose width differs from the route's to the
    route's profile first, as gdsfactory9's `route_bundle(auto_taper=True)` does. `bundle` is the rest of gdsfactory9's `**kwargs` for
    `route_bundle` (`waypoints`, `steps`, `start_angles`, ...).
    """
    from .route_bundle import route_bundle

    if auto_taper:
        from .auto_taper import add_auto_tapers

        ports1 = add_auto_tapers(component, ports1, cross_section)
        ports2 = add_auto_tapers(component, ports2, cross_section)

    # A square corner turns sharply, so the planner must not reserve a bend
    # radius for it: gdsfactory's bundle derives the planning radius from the
    # bend it was given, and a `wire_corner` has none. Ask the resolved bend
    # whether it declares a radius rather than sniffing its name. Planning a 90
    # degree fanout with a radius makes the route take a dogleg where a
    # two-corner Z fits.
    planning_radius = radius if _takes_radius(bend) else 0.0
    routes = route_bundle(
        component,
        list(ports1),
        list(ports2),
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        radius=planning_radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=bboxes,
        sort_ports=sort_ports,
        **bundle,
    )
    if not match_fibers:
        return None

    # A sorted bundle may permute both banks. The route retains the exact
    # ports it reached, in either direction. Match the post-taper objects:
    # taper outputs can all have the same name and sit away from the device.
    peers = {route.start: route.end for route in routes}
    peers.update((route.end, route.start) for route in routes)
    slots = {port: index for index, port in enumerate(ports2)}
    try:
        return [slots.pop(peers[port]) for port in ports1]
    except KeyError as exc:
        raise ValueError(
            "Could not match each routed port to a distinct grating"
        ) from exc


@mirrors(
    "gdsfactory.routing.route_fiber_array",
    alternative={
        "layer": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well",
        "port2": "the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=("min_straight_taper", "path_length_matching_config", "sbend", "taper"),
    type_divergence={
        "component_to_route": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def route_fiber_array(
    component: Component,
    component_to_route: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    pitch: float = 127.0,
    grating_coupler: ComponentSpecOrList = "grating_coupler_te",
    bend: ComponentSpec = "bend_euler",
    straight: ComponentSpec = "straight",
    fanout_length: float | None = None,
    max_y0_optical: None = None,
    with_loopback: bool = True,
    with_loopback_inside: bool = True,
    straight_separation: float = 6.0,
    straight_to_grating_spacing: float = 5.0,
    nb_optical_ports_lines: int = 1,
    force_manhattan: bool = False,
    excluded_ports: list[str] | None = None,
    grating_indices: list[int] | None = None,
    gc_port_name: str = "o1",
    gc_port_name_fiber: str = "o2",
    gc_rotation: int = -90,
    x_grating_offset: float = 0.0,
    port_names: Strs | None = None,
    select_ports: PortsFactory | None = None,
    radius: float | None = None,
    radius_loopback: float | None = None,
    cross_section: CrossSectionSpec | None = None,
    port_type: str = "optical",
    route_width: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    auto_taper: bool = True,
    waypoints: Coordinates | None = None,
    steps: Sequence[Step] | None = None,
    bboxes: BoundingBoxes | None = None,
    avoid_component_bbox: bool = True,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> Component:
    """Place a fiber array under `component_to_route` and route to it.

    Returns `component` with the grating couplers placed, the routes drawn and the
    fiber-side ports added. Optical ports follow the selected device order
    after exclusions, even when the bundle connects them to the gratings in
    a different order.

    Args:
        component: top level component.
        component_to_route: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] component to route.
        pitch: pitch between the array.
        grating_coupler: grating coupler instance, function or list of functions.
        bend: for bends.
        straight: straight.
        fanout_length: target distance between gratings and the southmost component port. If None, automatically calculated.
        max_y0_optical: Maximum y coordinate at which the intermediate optical ports can be set. Usually fine to leave at None.
        with_loopback: If True, add compact loopback alignment ports.
        with_loopback_inside: If True, the loopback is inside the component.
        straight_separation: min separation between routing straights.
        straight_to_grating_spacing: from align ports.
        nb_optical_ports_lines: number of lines with I/O grating couplers. One line by default.
        force_manhattan: sometimes port linker defaults to an S-bend due to lack of space to do manhattan. Force manhattan offsets all the ports to replace the s-bend by a straight link. This fails if multiple ports have the same issue.
        excluded_ports: ports excluded from routing.
        grating_indices: allows to fine skip some grating slots. e.g [0,1,4,5] will put two gratings separated by the pitch. Then there will be two empty grating slots, and after that an additional two gratings.
        gc_port_name: grating_coupler port name, where to route straights.
        gc_port_name_fiber: grating_coupler port name, where to route fibers.
        gc_rotation: grating_coupler rotation (deg).
        x_grating_offset: x offset.
        port_names: port names to route_to_fiber_array.
        select_ports: function to select ports for which to add grating couplers.
        radius: optional radius of the bend. Defaults to the cross_section.
        radius_loopback: optional radius of the loopback bend. Defaults to the cross_section.
        cross_section: cross_section.
        port_type: port type.
        route_width: width of the route. If None, defaults to cross_section.width.
        start_straight_length: length of the start straight.
        end_straight_length: length of the end straight.
        auto_taper: taper length for the IO.
        waypoints: waypoints for the route.
        steps: steps for the route.
        bboxes: list bounding boxes to avoid for routing.
        avoid_component_bbox: avoid component bbox for routing.
        start_angles: passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        end_angles: passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        layer_label: passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        show_waypoints: passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        layer_marker: passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        gf.routing.route_fiber_array(c, gf.components.straight(length=20))
        c.plot()
        ```
    """
    excluded_ports = excluded_ports or []
    if port_names is None:
        to_route = (
            _optical(component_to_route.ports)
            if select_ports is None
            else list(select_ports(component_to_route.ports))
        )
        port_names = [port.name for port in to_route]
    else:
        to_route = [component_to_route.ports[name] for name in port_names]
    to_route = [port for port in to_route if port.name not in excluded_ports]
    ports_not_terminated = [
        port for port in component_to_route.ports if port.name not in port_names
    ]

    from gdsfactory.pdk import get_cross_section

    if cross_section:
        xs = get_cross_section(cross_section)
    else:
        reference = getattr(to_route[0], "cross_section", None) if to_route else None
        xs = _rehydrate(reference) if reference else None
    # As gdsfactory's `route_bundle(route_width=)`: the route's profile at
    # that width. gdsfactory widens only the straights and keeps its bends at
    # the port width, a width step at every bend; here the bends widen too.
    if route_width and xs is not None:
        xs = get_cross_section(xs, width=route_width)

    n = len(to_route)
    if n == 0:
        return component

    if isinstance(grating_coupler, (list, tuple)):
        grating_couplers = [_as_component(g) for g in grating_coupler]
        grating_coupler = grating_couplers[0]
    else:
        grating_coupler = _as_component(grating_coupler)
        grating_couplers = [grating_coupler] * n

    gc_port_names = [port.name for port in grating_coupler.ports]
    if gc_port_name not in gc_port_names:
        raise ValueError(f"{gc_port_name!r} not in {gc_port_names}")

    if radius is None:
        radius = getattr(xs, "radius", None) or 10.0
    # The profile decides when the caller does not, as gdsfactory's
    # `route_fiber_array`: `get_default_bend(port_type, xs)` - a wire corner for
    # an electrical route, an Euler bend otherwise.
    #
    if bend is None:
        from .utils import get_default_bend

        bend = get_default_bend(port_type, xs)
    bend90 = _resolve_bend(bend, cross_section=xs, radius=radius)
    dy = bend90.ysize
    delta_gr_min = 2 * dy + 1

    x_c = round(sum(port.x for port in to_route) / n, 1)
    direction_ports = _direction_ports(to_route)
    separation = straight_separation

    k = len(to_route)
    k = k + 1 if k % 2 else k

    pxs = [port.x for port in to_route]
    is_big_component = (
        (k > 2)
        or (max(pxs) - min(pxs) > pitch - delta_gr_min)
        or (component_to_route.xsize > pitch)
    )
    has_ew_ports = len(direction_ports["E"]) > 0 or len(direction_ports["W"]) > 0
    has_ns_ports = len(direction_ports["N"]) > 0 or len(direction_ports["S"]) > 0
    is_one_sided_horizontal = False
    for side1, side2 in [("E", "W"), ("W", "E")]:
        if len(direction_ports[side1]) >= 2 and all(
            len(direction_ports[side]) == 0 for side in ["N", "S", side2]
        ):
            is_one_sided_horizontal = True

    if fanout_length is None:
        fanout_length = dy + 1.0
        if has_ew_ports and is_big_component:
            fanout_length = max(fanout_length, 3 * dy + 1.0)
        if has_ns_ports or is_one_sided_horizontal:
            fanout_length = max(fanout_length, 2 * dy + 1.0)
        if has_ew_ports and not is_big_component:
            fanout_length = max(fanout_length, dy + 1.0)
    fanout_length += dy

    y0_optical = (
        component_to_route.ymin
        - fanout_length
        - grating_coupler.ports[gc_port_name].x
        - dy
    )
    y0_optical += -k / 2 * separation
    if max_y0_optical is not None:
        y0_optical = round(min(max_y0_optical, y0_optical), 1)

    ports = []
    north_ports = direction_ports["N"]
    north_start = north_ports[: len(north_ports) // 2]
    north_finish = north_ports[len(north_ports) // 2 :]
    west_ports = direction_ports["W"]
    west_ports.reverse()
    north_finish.reverse()
    north_start.reverse()

    nb_ports_per_line = n // nb_optical_ports_lines
    y_gr_gap = (k / nb_optical_ports_lines + 1) * separation
    gr_coupler_y_sep = grating_coupler.ysize + y_gr_gap + dy
    offset = (nb_ports_per_line - 1) * pitch / 2 - x_grating_offset
    io_gratings_lines = []

    grating_coupler_port_names = [port.name for port in grating_coupler.ports]
    with_fiber_port = gc_port_name_fiber in grating_coupler_port_names

    if grating_indices is None:
        grating_indices = list(range(nb_ports_per_line))
    elif len(grating_indices) != nb_ports_per_line:
        raise ValueError(
            f"grating_indices has {len(grating_indices)} slots for {nb_ports_per_line} ports per line"
        )

    io_gratings = []
    for j in range(nb_optical_ports_lines):
        for i, gc in zip(grating_indices, grating_couplers):
            gc_ref = component << gc
            gc_ref.rotate(gc_rotation)
            gc_ref.x = x_c - offset + i * pitch
            gc_ref.ymax = y0_optical - j * gr_coupler_y_sep
            io_gratings.append(gc_ref)
        io_gratings_lines.append(list(io_gratings))
        if with_fiber_port:
            ports += [grating.ports[gc_port_name_fiber] for grating in io_gratings]

    if force_manhattan:
        # As gdsfactory: a grating closer to a port than a bend pair fits
        # would make the link an S-bend, so shift the row by that offset.
        min_dist = 2 * dy + 10.0
        min_dist_threshold = 2 * dy + 1.0
        for line in io_gratings_lines:
            for gr in line:
                for port in to_route:
                    dist = gr.x - port.x
                    if abs(dist) < abs(min_dist):
                        min_dist = dist
            if abs(min_dist) < min_dist_threshold:
                for gr in line:
                    gr.movex(-min_dist)

    gc_ports_tmp = []
    for line in io_gratings_lines:
        gc_ports_tmp += [gc.ports[gc_port_name] for gc in line]
    route_ports = to_route
    pad_tapers = []
    if port_type == "electrical" and auto_taper and xs is not None:
        from .auto_taper import _attach, _auto_taper_cells, add_auto_tapers

        # Device tapers can be placed now. Measure the pad tapers in a
        # temporary component so moving the row cannot leave them behind.
        route_ports = add_auto_tapers(component, to_route, xs)
        pad_tapers = _auto_taper_cells(gc_ports_tmp, xs)
        probe = gf.Component()
        gc_ports_tmp = [_attach(probe, p, taper) for p, taper in pad_tapers]
        auto_taper = False

    min_y = get_min_spacing(route_ports, gc_ports_tmp, separation=separation, radius=dy)
    if port_type == "electrical" and xs is not None:
        # Each bank needs its separation and half a wire width before the
        # first turn. Nearly aligned ports need another wire width between
        # those turns for the extra pair of square corners in the dogleg.
        min_y = max(min_y, 2 * (separation + xs.width))
        delta_y = min(p.y for p in route_ports) - max(p.y for p in gc_ports_tmp)
    else:
        delta_y = abs(to_route[0].y - gc_ports_tmp[0].y)
    if min_y > delta_y:
        for line in io_gratings_lines:
            for gr in line:
                gr.y += delta_y - min_y

    io_gratings = io_gratings_lines[0]
    gc_ports = [gc.ports[gc_port_name] for gc in io_gratings]
    if pad_tapers:
        gc_ports = [
            _attach(component, p, taper)
            for p, (_, taper) in zip(gc_ports, pad_tapers, strict=True)
        ]

    _bboxes = []
    for bbox in bboxes or []:
        x0, y0, x1, y1 = bbox
        _bboxes.append(
            _Box.from_dbu(
                round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)
            )
        )
    if avoid_component_bbox:
        (x0, y0), (x1, y1) = component_to_route.bbox
        _bboxes.append(
            _Box.from_dbu(
                round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)
            )
        )
    fiber_indices = _route(
        component,
        route_ports,
        gc_ports,
        match_fibers=port_type != "electrical",
        cross_section=xs,
        bend=bend,
        straight=straight,
        radius=radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=_bboxes,
        sort_ports=True,
        auto_taper=auto_taper,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        layer_label=layer_label,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )

    if gc_port_name_fiber not in grating_coupler_port_names:
        gc_port_name_fiber = gc_port_names[0]
        if gc_port_name_fiber is None:
            raise ValueError(
                f"{gc_port_name_fiber!r} not in {grating_coupler_port_names}"
            )

    if fiber_indices is not None:
        # Keep the selected device order. Only the ports left after exclusions
        # took part in the bundle, and each has a grating at its other end.
        port_names = [port.name for port in to_route]
        io_gratings = [io_gratings[i] for i in fiber_indices]
    fiber_ports = [gc.ports[gc_port_name_fiber] for gc in io_gratings]

    component.clear_ports()
    for component_port, port in zip(port_names, fiber_ports):
        component.add_port(component_port, port=port)
    component.add_ports(ports_not_terminated)

    if with_loopback:
        ii = [grating_indices[0] - 1, grating_indices[-1] + 1]
        gca1 = component << grating_coupler
        gca2 = component << grating_coupler
        gca1.rotate(gc_rotation)
        gca2.rotate(gc_rotation)
        gca1.x = x_c - offset + ii[0] * pitch
        gca2.x = x_c - offset + ii[1] * pitch
        gc_loopback_dymin = io_gratings_lines[0][0].ymin
        gca1.ymin = gc_loopback_dymin
        gca2.ymin = gc_loopback_dymin

        port0 = gca1[gc_port_name]
        port1 = gca2[gc_port_name]
        loop_radius = radius_loopback or radius or getattr(xs, "radius", None)
        d_loop = straight_to_grating_spacing + loop_radius + gca1.ysize
        from .route_loopback import route_loopback

        waypoints_loopback = route_loopback(
            port0, port1, loop_radius, d_loop=d_loop, inside=with_loopback_inside
        )
        route_single(
            component,
            port0,
            port1,
            waypoints=waypoints_loopback,
            straight=straight,
            bend=bend,
            cross_section=xs,
            radius=loop_radius,
            auto_taper=False,
        )

        con = gca1[gc_port_name_fiber]
        component.add_port("loopback1", port=con)
        con = gca2[gc_port_name_fiber]
        component.add_port("loopback2", port=con)
    # This is the caller's builder, not a completed factory result. The
    # caller may still add loopbacks, copy metadata or route another row.
    return component
