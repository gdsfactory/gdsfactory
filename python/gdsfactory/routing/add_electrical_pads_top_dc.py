"""gdsfactory10's mirror of gdsfactory9's ``routing/add_electrical_pads_top_dc.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorAdded, mirrors

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        BoundingBoxes,
        ComponentSpec,
        Coordinates,
        CrossSectionSpec,
        Float2,
        LayerSpec,
        SelectPorts,
        Step,
        Strs,
    )


__all__ = ["add_electrical_pads_top_dc"]


def _port_facing(port: _gdsf.Port, orientation: float) -> gf.Port:
    """A new port at the same centre, facing `orientation` (ports are read-only)."""
    from gdsfactory._gdsf import Component

    c = Component()
    c.add_port(
        port.name,
        x=port.center[0],
        y=port.center[1],
        angle=orientation,
        cross_section=port.cross_section,
    )
    return list(c.ports)[0]


@mirrors(
    "gdsfactory.routing.add_electrical_pads_top_dc.add_electrical_pads_top_dc",
    alternative={
        "auto_taper_taper": "taper",
        "layer": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "bend": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no bend cells",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "min_straight_taper": "gdsfactory10's electrical route is one polygon: it has no long straights to taper",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well",
        "port2": "the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well",
        "port_type": "a route's port type is its cross-section's domain",
        "radius": "gdsfactory10's electrical route is a straight mitered wire with no bend radius",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "route_bundle_electrical is already the electrical model",
        "sbend": "a wire with zero bend radius never needs an S-bend fallback",
        "straight": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no straight cells",
    },
    pending=("path_length_matching_config",),
    adds=(
        "auto_taper",
        "bboxes",
        "end_angles",
        "end_straight_length",
        "layer_label",
        "layer_marker",
        "route_width",
        "separation",
        "show_waypoints",
        "sort_ports",
        "start_angles",
        "start_straight_length",
        "steps",
        "taper",
        "waypoints",
    ),
)
def add_electrical_pads_top_dc(
    component: ComponentSpec,
    spacing: Float2 = (0.0, 100.0),
    pad_array: ComponentSpec = "pad_array270",
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    cross_section: CrossSectionSpec = "metal_routing",
    route_width: Annotated[float | None, MirrorAdded] = None,
    start_straight_length: Annotated[float, MirrorAdded] = 0.0,
    end_straight_length: Annotated[float, MirrorAdded] = 0.0,
    separation: Annotated[float, MirrorAdded] = 3.0,
    sort_ports: Annotated[bool, MirrorAdded] = False,
    auto_taper: Annotated[bool, MirrorAdded] = False,
    taper: Annotated[ComponentSpec | None, MirrorAdded] = None,
    bboxes: Annotated[BoundingBoxes | None, MirrorAdded] = (),
    waypoints: Annotated[Coordinates | None, MirrorAdded] = None,
    steps: Annotated[Sequence[Step] | None, MirrorAdded] = None,
    start_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None,
    end_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None,
    layer_label: Annotated[LayerSpec | None, MirrorAdded] = None,
    show_waypoints: Annotated[bool, MirrorAdded] = False,
    layer_marker: Annotated[LayerSpec | None, MirrorAdded] = None,
) -> Component:
    """Legacy · gdsfactory9. Route electrical ports to a top pad array.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: `select_ports` defaults to gdsfactory10's selector, the ports are
    rebuilt facing 90 (ports are read-only views), and `pads.ports.filter` is
    an explicit orientation filter. The route arguments are the
    `route_bundle_electrical` ones, forwarded as gdsfactory9 forwards its
    `**kwargs`.

    Args:
        component: component spec to connect to.
        spacing: component to pad spacing.
        pad_array: component factor for pad_array.
        select_ports: function to select_ports.
        port_names: optional port names. Overrides select_ports.
        cross_section: cross_section for the route.
        route_width: [adds] width of the route. If None, defaults to cross_section.width.
        start_straight_length: [adds] minimum straight length in um after the component ports.
        end_straight_length: [adds] minimum straight length in um before the pad ports.
        separation: [adds] edge-to-edge gap between neighbouring routes in um. Their center-to-center pitch is the route width plus this.
        sort_ports: [adds] sort port coordinates.
        auto_taper: [adds] with taper, tapers each port whose width differs from the route's.
        taper: [adds] with auto_taper, the taper placed on each port whose width differs from the route's.
        bboxes: [adds] list of bounding boxes to avoid.
        waypoints: [adds] list of waypoints for the bundle's corridor.
        steps: [adds] list of steps, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        start_angles: [adds] overrides the orientation of the component ports: one value for every port, or one per port.
        end_angles: [adds] overrides the orientation of the pad ports: one value for every port, or one per port.
        layer_label: [adds] layer to place length labels on the route.
        show_waypoints: [adds] if True, places markers at each waypoint or step. Needs layer_marker.
        layer_marker: [adds] layer for the waypoint and step markers.

    gdsfactory9 Args:
        auto_taper_taper: [alternative -> taper] Use `taper` instead (deprecated in gdsfactory9 in favour of layer_transitions).
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        bend: [removed] gdsfactory10's electrical route is a mitered polygon — it places no bend cells.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        min_straight_taper: [removed] gdsfactory10's electrical route is one polygon: it has no long straights to taper.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well.
        port_type: [removed] a route's port type is its cross-section's domain.
        radius: [removed] gdsfactory10's electrical route is a straight mitered wire with no bend radius.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] route_bundle_electrical is already the electrical model.
        sbend: [removed] a wire with zero bend radius never needs an S-bend fallback.
        straight: [removed] gdsfactory10's electrical route is a mitered polygon — it places no straight cells.
        path_length_matching_config: [pending] as `route_bundle_electrical`: the bundle planner has no path-length-matching pass yet.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.routing.add_electrical_pads_top_dc(gf.components.straight_heater_metal())
        c.plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component
    from gdsfactory.port import select_ports_electrical
    from gdsfactory.routing.route_bundle import route_bundle_electrical
    from gdsfactory.routing.sort_ports import sort_ports_x

    select_ports = select_ports or select_ports_electrical
    c = Component()
    component = get_component(component)
    reference = c << component
    ports = (
        [reference[name] for name in port_names]
        if port_names
        else select_ports(list(reference.ports))
    )
    if not ports:
        raise ValueError(
            f"select_ports or port_names did not match any ports in "
            f"{[port.name for port in component.ports]}"
        )

    sorted_originals = sort_ports_x(ports)
    ports_component = [_port_facing(port, 90) for port in sorted_originals]
    pads = c << get_component(pad_array, columns=len(ports))
    pads.x = reference.x + spacing[0]
    pads.ymin = reference.ymax + spacing[1]

    ports_pads = sort_ports_x(
        [port for port in pads.ports if int(port.orientation) == 270]
    )
    route_bundle_electrical(
        c,
        ports_component,
        ports_pads,
        cross_section=cross_section,
        route_width=route_width,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        sort_ports=sort_ports,
        auto_taper=auto_taper,
        taper=taper,
        bboxes=bboxes,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        layer_label=layer_label,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )
    for orig_port, pad_port in zip(sorted_originals, ports_pads):
        c.record_route_connect(orig_port, pad_port)

    routed_names = {port.name for port in ports_component}
    for port in reference.ports:
        if port.name not in routed_names:
            c.add_port(name=port.name, port=port)
    for i, port_pad in enumerate(ports_pads):
        c.add_port(name=f"elec-{component.name}-{i}", port=port_pad)
    c.copy_child_info(component)
    return c
