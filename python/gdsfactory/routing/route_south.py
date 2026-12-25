"""gdsfactory10's mirror of gdsfactory9's ``routing/route_south.py``.

Routes a reference's ports down to the south. gdsfactory10 re-models the route return
(the spine `route_bundle` gives) and the temporary ports (built on a throwaway
component, since a gdsfactory10 `Port` is an attached view).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Annotated

from gdsfactory._migration import MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import ComponentSpec, CrossSectionSpec, SelectPorts, Strs


__all__ = ["route_south"]


def _temp_port(
    name: str, x: float, y: float, width: float, cross_section: gt.CrossSectionSpec
) -> gf.Port:
    """A port at `(x, y)` facing north, built on a throwaway component."""
    from gdsfactory._gdsf import Component

    c = Component()
    c.add_port(name, x=x, y=y, angle=90, cross_section=cross_section)
    return list(c.ports)[0]


@mirrors(
    "gdsfactory.routing.route_south.route_south",
    type_divergence={
        "component_to_route": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
        "io_gratings_lines": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
    },
)
def route_south(
    component: Component,
    component_to_route: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    optical_routing_type: int = 1,
    excluded_ports: Sequence[str] | None = None,
    straight_separation: float = 4.0,
    io_gratings_lines: Annotated[
        list[list[Instance]] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ] = None,
    gc_port_name: str = "o1",
    bend: ComponentSpec | None = None,
    straight: ComponentSpec = "straight",
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    cross_section: CrossSectionSpec = "strip",
    start_straight_length: float = 0.5,
    port_type: str | None = None,
    allow_width_mismatch: bool = False,
    auto_taper: bool = True,
) -> Annotated[
    list[PlacedRoute],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Route a component's ports to the south, as gdsfactory9's.

    Re-modeled: returns the route spines, and the ports are temporary views.
    `auto_taper` tapers each port whose width differs from `cross_section`'s
    (`add_auto_tapers`) and routes from the taper's far end, which keeps the
    original port's name. When `select_ports` is omitted, the default selector
    picks `optical` and `unspecified` ports (consistent with `auto_rename_ports`),
    since gdsfactory10 does not default a port's domain to `"optical"`; pass
    `select_ports=gf.port.select_ports_optical` to select optical ports only.

    Args:
        component: top level component to add the routes.
        component_to_route: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] component or reference to route ports to south.
        optical_routing_type: routing heuristic `1` or `2` 1: uses the component size info to estimate the box size. 2: only looks at the optical port positions to estimate the size.
        excluded_ports: list of port names to NOT route.
        straight_separation: in um.
        io_gratings_lines: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] list of ports to which the ports produced by this function will be connected. Supplying this information helps avoiding straight collisions.
        gc_port_name: grating coupler port name. Used only if io_gratings_lines is supplied.
        bend: spec.
        straight: spec.
        select_ports: function to select_ports.
        port_names: optional port names. Overrides select_ports.
        cross_section: cross_section spec.
        start_straight_length: in um.
        port_type: optical or electrical.
        allow_width_mismatch: allow width mismatch.
        auto_taper: auto taper. Works well if the component looks roughly like a rectangular box with: north ports on the north of the box. south ports on the south of the box. east ports on the east of the box. west ports on the west of the box.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Route]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        ref = c << gf.components.mmi1x2()
        gf.routing.route_south(c, ref)
        c.plot()
        ```
    """

    from gdsfactory._resolve import get_component
    from gdsfactory.pdk import get_cross_section
    from gdsfactory.port import _select_ports_optical_or_unspecified
    from gdsfactory.routing.route_bundle import route_bundle
    from gdsfactory.routing.utils import (
        direction_ports_from_list_ports,
        get_default_bend,
        validate_bend90,
    )

    select_ports = select_ports or _select_ports_optical_or_unspecified
    xs = get_cross_section(cross_section)
    excluded_ports = excluded_ports or ()
    start_straight_length0 = start_straight_length
    routes = []

    if optical_routing_type not in {1, 2}:
        raise ValueError(
            f"optical_routing_type = {optical_routing_type} not in supported [1, 2]"
        )

    if port_names:
        optical_ports = [component_to_route[name] for name in port_names]
    else:
        optical_ports = [
            p
            for p in select_ports(list(component_to_route.ports))
            if p.name not in excluded_ports
        ]
    # gdsfactory renames a taper's far port to the port it tapers; a gdsfactory10 port
    # is an attached view, so the original names are kept alongside.
    names = {id(p): p.name for p in optical_ports}
    if auto_taper:
        from gdsfactory.routing.auto_taper import add_auto_tapers

        tapered = add_auto_tapers(component, optical_ports, cross_section)
        names = {id(t): p.name for t, p in zip(tapered, optical_ports)}
        optical_ports = tapered
    if not optical_ports:
        return []

    # The cross-section's domain decides, as gdsfactory's port type.
    port_type = port_type or xs.domain
    default_bend = get_default_bend(port_type, xs)
    bend = bend or default_bend
    try:
        bend90 = get_component(bend, cross_section=cross_section, radius=10.0)
    except TypeError:
        # A bend without a `radius` (a wire corner) is built as-is; the
        # port-type check below rejects it.
        bend90 = get_component(bend, cross_section=cross_section)
    validate_bend90(bend90, port_type, default_bend)
    start, end = bend90.ports
    # A wire corner turns inside its own box, which `dy` holds.
    dy = bend90.info.get("dy", abs(end.y - start.y))

    route_with_conn_params = partial(
        route_bundle,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
    )

    direction_ports = direction_ports_from_list_ports(optical_ports)
    north_ports = direction_ports["N"]
    north_start = north_ports[: len(north_ports) // 2]
    north_finish = north_ports[len(north_ports) // 2 :]
    west_ports = direction_ports["W"]
    west_ports.reverse()
    east_ports = direction_ports["E"]
    south_ports = direction_ports["S"]
    north_finish.reverse()
    north_start.reverse()
    ordered_ports = north_start + west_ports + south_ports + east_ports + north_finish

    west_ports.reverse()
    y0 = min(p.y for p in ordered_ports) - dy - 0.5
    ports_to_route = []
    optical_xs = [p.x for p in ordered_ports]

    if optical_routing_type == 1:
        x = component_to_route.xmin - dy - 1
    else:
        x = min(optical_xs) - dy - 1
    sep = straight_separation

    # Closer to its grating than this, a wire has no room for two bends.
    delta_gr_min = 2 * dy + 1

    def align_to_grating(x: float, side: int) -> float:
        """`x` moved onto the nearest grating, or outwards (`side`) clear of it."""
        if not io_gratings_lines:
            return x
        gratings = [line[gc_port_name].x for line in io_gratings_lines[-1]]
        x_gr = min(gratings, key=lambda grating: abs(x - grating))
        if x == x_gr or abs(x - x_gr) >= delta_gr_min:
            return x
        return x_gr if (x - x_gr) * side < 0 else x_gr + side * delta_gr_min

    for p in west_ports:
        x = align_to_grating(x, -1)
        tmp_port = _temp_port(names[id(p)], x, y0, p.width, p.cross_section)
        ports_to_route.append(tmp_port)
        # Placed, but not returned: gdsfactory's west routes are not in the
        # returned list.
        route_with_conn_params(component, tmp_port, p)
        x -= sep

    north_start.reverse()
    start_straight_length = start_straight_length0
    if north_start:
        y_max = max(p.y for p in west_ports + north_start)
        for p in north_start:
            tmp_port = _temp_port(names[id(p)], x, y0, p.width, p.cross_section)
            routes.append(
                route_with_conn_params(
                    component,
                    tmp_port,
                    p,
                    end_straight_length=start_straight_length + y_max - p.y,
                )[0]
            )
            ports_to_route.append(tmp_port)
            x -= sep
            start_straight_length += sep

    if optical_routing_type == 1:
        x = component_to_route.xmax + dy + 1
    else:
        x = max(optical_xs) + dy + 1

    start_straight_length = start_straight_length0
    for p in east_ports:
        x = align_to_grating(x, 1)
        tmp_port = _temp_port(names[id(p)], x, y0, p.width, p.cross_section)
        routes.append(
            route_with_conn_params(
                component, tmp_port, p, end_straight_length=start_straight_length
            )[0]
        )
        ports_to_route.append(tmp_port)
        x += sep

    start_straight_length = start_straight_length0
    if north_finish:
        y_max = max(p.y for p in east_ports + north_finish)
        for p in north_finish:
            tmp_port = _temp_port(names[id(p)], x, y0, p.width, p.cross_section)
            ports_to_route.append(tmp_port)
            routes.append(
                route_with_conn_params(
                    component,
                    tmp_port,
                    p,
                    end_straight_length=start_straight_length + y_max - p.y,
                )[0]
            )
            x += sep
            start_straight_length += sep

    for port in ports_to_route:
        component.add_port(
            port.name, x=port.center[0], y=port.center[1], angle=180, cross_section=xs
        )
    for port in south_ports:
        component.add_port(names[id(port)], port=port)
    return routes
