"""gdsfactory10's mirror of gdsfactory9's ``routing/add_pads.py``.

``add_pads_bot`` places a pad row and routes to it through
`route_fiber_array`. A pad with no ``pad_port_name`` port but a **pin** is a pin pad: its pin supplies the route and fiber ports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        BoundingBoxes,
        ComponentSpec,
        CrossSectionSpec,
        LayerSpec,
        Port,
        SelectPorts,
        Strs,
    )


__all__ = ["add_pads_bot", "add_pads_top"]


def _pin_route_ports(
    pad_component: gf.Component,
) -> tuple[str, str] | None:
    """A pin pad's ``(route port, fiber port)`` names, or ``None``.

    ``add_pads_bot`` places a bottom pad below the component, so the pin's port
    facing up (90 degrees) is where the route lands and the one facing down
    (270) is the fiber side; a pin without a vertical pair falls back to its
    first port.
    """
    pins = list(pad_component.pins)
    if not pins:
        return None
    ports = list(pins[0].ports)
    if not ports:
        return None

    def facing(angle: float) -> gf.Port | None:
        return next(
            (port for port in ports if int(port.orientation) % 360 == angle),
            None,
        )

    route = facing(90) or ports[0]
    fiber = facing(270) or route
    return route.name, fiber.name


@mirrors(
    "gdsfactory.routing.add_pads.add_pads_bot",
    alternative={
        "layer": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well",
        "port2": "the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=("min_straight_taper", "path_length_matching_config", "sbend", "taper"),
)
def add_pads_bot(
    component: ComponentSpec = "interdigitated_electrodes",
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    cross_section: CrossSectionSpec = "metal_routing",
    pad_port_name: str = "e1",
    pad: ComponentSpec = "pad_rectangular",
    bend: ComponentSpec | None = None,
    straight_separation: float = 15.0,
    pad_pitch: float = 100.0,
    port_type: str = "electrical",
    allow_width_mismatch: bool = True,
    fanout_length: float | None = None,
    route_width: float | None = None,
    bboxes: BoundingBoxes | None = None,
    avoid_component_bbox: bool = False,
    auto_taper: bool = True,
    straight: str = "straight",
    max_y0_optical: float | None = None,
    with_loopback_inside: bool = True,
    straight_to_grating_spacing: float = 5.0,
    nb_optical_ports_lines: int = 1,
    force_manhattan: bool = False,
    excluded_ports: Sequence[Port] | None = None,
    grating_indices: Sequence[int] | None = None,
    gc_rotation: int = -90,
    x_grating_offset: float = 0.0,
    radius: float | None = None,
    radius_loopback: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    waypoints: Sequence[tuple[float, float]] | None = None,
    steps: Sequence[gt.Step] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> Component:
    """Legacy · gdsfactory9. Connect a device to pads below it.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Re-modeled: `select_ports` defaults to gdsfactory10's cross-section-keyed
    electrical selector, a pad's **pin** supplies the route and fiber ports when
    it has one, and `route_fiber_array` comes from the
    project's store.

    Args:
        component: component spec to connect to.
        select_ports: function to select_ports.
        port_names: optional port names. Overrides select_ports.
        cross_section: cross_section spec.
        pad_port_name: pad input port name.
        pad: spec for route terminations.
        bend: bend spec.
        straight_separation: from wire edge to edge. Defaults to xs.width+xs.gap.
        pad_pitch: in um. Defaults to pad_pitch constant from the PDK.
        port_type: port type.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded.
        fanout_length: if None, automatic calculation of fanout length.
        route_width: width of the route. If None, defaults to cross_section.width.
        bboxes: list bounding boxes to avoid for routing.
        avoid_component_bbox: avoid component bbox for routing.
        auto_taper: adds tapers to the routing.
        straight: straight spec.
        max_y0_optical: in um.
        with_loopback_inside: With loopback inside.
        straight_to_grating_spacing: Straight to grating spacing.
        nb_optical_ports_lines: number of grating coupler lines.
        force_manhattan: False.
        excluded_ports: list of port names to exclude when adding gratings.
        grating_indices: list of grating coupler indices.
        gc_rotation: fiber coupler rotation in degrees. Defaults to -90.
        x_grating_offset: X grating offset.
        radius: Bend radius in um.
        radius_loopback: Radius loopback.
        start_straight_length: Start straight length.
        end_straight_length: End straight length.
        waypoints: Waypoints.
        steps: Steps.
        start_angles: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        end_angles: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        layer_label: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        show_waypoints: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        layer_marker: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        Resulting component.
    """
    return _pad_row(
        top=False,
        component=component,
        select_ports=select_ports,
        port_names=port_names,
        cross_section=cross_section,
        pad_port_name=pad_port_name,
        pad=pad,
        bend=bend,
        straight_separation=straight_separation,
        pitch=pad_pitch,
        port_type=port_type,
        fanout_length=fanout_length,
        route_width=route_width,
        bboxes=bboxes,
        avoid_component_bbox=avoid_component_bbox,
        auto_taper=auto_taper,
        straight=straight,
        max_y0_optical=max_y0_optical,
        with_loopback_inside=with_loopback_inside,
        straight_to_grating_spacing=straight_to_grating_spacing,
        nb_optical_ports_lines=nb_optical_ports_lines,
        force_manhattan=force_manhattan,
        excluded_ports=excluded_ports,
        grating_indices=grating_indices,
        gc_rotation=gc_rotation,
        x_grating_offset=x_grating_offset,
        radius=radius,
        radius_loopback=radius_loopback,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        layer_label=layer_label,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )


def _pad_row(
    *,
    top: bool,
    component: ComponentSpec,
    select_ports: SelectPorts | None,
    port_names: Strs | None,
    pad: ComponentSpec,
    pad_port_name: str,
    **route_options: object,
) -> Component:
    """Route in the bottom row's frame, keeping selection in the device frame."""
    from gdsfactory import Component
    from gdsfactory._migration import GdsfDivergenceWarning
    from gdsfactory._resolve import get_component
    from gdsfactory.port import select_ports_electrical
    from gdsfactory.routing.route_fiber_array import route_fiber_array

    select_ports = select_ports or select_ports_electrical
    component_new = Component()
    component = get_component(component)
    reference = component_new << component
    if port_names is None:
        port_names = [p.name for p in select_ports(list(reference.ports))]
    if top:
        south_facing = [
            name
            for name in port_names
            if name in reference.ports
            and round(reference.ports[name].orientation) % 360 == 270
        ]
        if south_facing:
            import warnings

            warnings.warn(
                "add_pads_top keeps the device upright (unlike gdsfactory9); "
                f"selected south-facing port(s) {south_facing!r} face away from the top pads. "
                "Select north-facing ports for a direct fanout.",
                GdsfDivergenceWarning,
                stacklevel=3,
            )
        # The final reflection moves the pads north and restores the device.
        reference.mirror_y()
    pad_component = get_component(pad)

    gc_port_name = pad_port_name
    gc_port_name_fiber = pad_port_name
    pad_ports = {port.name: port for port in pad_component.ports}
    # A pad with a pin and **no** `pad_port_name` port is a pin pad: its pin groups its side ports, the route lands
    # on the pin's port facing the component (up) and the fiber leaves the
    # opposite one. A pad that does name a `pad_port_name` port is routed by
    # that name, as gdsfactory's `pad_has_pins` branch still does (it only
    # skips the existence/orientation assertion, not the port choice); routing
    # `pad_rectangular` through its pin instead would shift the pad row.
    if len(pad_component.pins) > 0 and pad_port_name not in pad_ports:
        resolved = _pin_route_ports(pad_component)
        if resolved is None:
            raise ValueError(
                f"pad {pad_component.name!r} exposes a pin but none of its ports "
                "faces the route"
            )
        gc_port_name, gc_port_name_fiber = resolved
    else:
        if pad_port_name not in pad_ports:
            raise ValueError(
                f"pad_port_name = {pad_port_name!r} not in {pad_component.name!r} ports "
                f"{list(pad_ports)}"
            )
        pad_orientation = int(pad_ports[pad_port_name].orientation)
        if pad_orientation != 180:
            raise ValueError(
                f"port.orientation={pad_orientation} for port {pad_port_name!r} needs to be 180 degrees."
            )

    if not port_names:
        raise ValueError(
            f"select_ports or port_names did not match any ports in {list(component.ports)}"
        )

    route_fiber_array(
        component_new,
        reference,
        grating_coupler=pad,
        gc_port_name=gc_port_name,
        with_loopback=False,
        port_names=port_names,
        gc_port_name_fiber=gc_port_name_fiber,
        **route_options,
    )
    component_new.copy_child_info(component)
    return component_new


@mirrors(
    "gdsfactory.routing.add_pads.add_pads_top",
    alternative={
        "layer": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well",
        "port2": "the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=("min_straight_taper", "path_length_matching_config", "sbend", "taper"),
)
def add_pads_top(
    component: ComponentSpec = "interdigitated_electrodes",
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    cross_section: CrossSectionSpec = "metal_routing",
    pad_port_name: str = "e1",
    pad: ComponentSpec = "pad_rectangular",
    bend: ComponentSpec | None = None,
    straight_separation: float = 15.0,
    pad_pitch: float = 100.0,
    port_type: str = "electrical",
    allow_width_mismatch: bool = True,
    fanout_length: float | None = None,
    route_width: float | None = 0,
    bboxes: BoundingBoxes | None = None,
    avoid_component_bbox: bool = False,
    auto_taper: bool = True,
    straight: str = "straight",
    max_y0_optical: float | None = None,
    with_loopback_inside: bool = True,
    straight_to_grating_spacing: float = 5.0,
    nb_optical_ports_lines: int = 1,
    force_manhattan: bool = False,
    excluded_ports: Sequence[Port] | None = None,
    grating_indices: Sequence[int] | None = None,
    gc_rotation: int = -90,
    x_grating_offset: float = 0.0,
    radius: float | None = None,
    radius_loopback: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    waypoints: Sequence[tuple[float, float]] | None = None,
    steps: Sequence[gt.Step] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> Component:
    """Legacy · gdsfactory9. Connect a device to pads above it without rotating it.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Select north-facing contacts for a direct fanout. Port selection runs
    on the original device before routing in the reflected frame.

    Args:
        component: component spec to connect to.
        select_ports: function to select_ports.
        port_names: optional port names. Overrides select_ports.
        cross_section: cross_section spec.
        pad_port_name: pad input port name.
        pad: spec for route terminations.
        bend: bend spec.
        straight_separation: from wire edge to edge. Defaults to xs.width+xs.gap.
        pad_pitch: in um. Defaults to pad_pitch constant from the PDK.
        port_type: port type.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded.
        fanout_length: if None, automatic calculation of fanout length.
        route_width: width of the route. If None, defaults to cross_section.width.
        bboxes: list of bounding boxes to avoid.
        avoid_component_bbox: True.
        auto_taper: adds tapers to the routing.
        straight: straight spec.
        max_y0_optical: in um.
        with_loopback_inside: With loopback inside.
        straight_to_grating_spacing: Straight to grating spacing.
        nb_optical_ports_lines: number of grating coupler lines.
        force_manhattan: False.
        excluded_ports: list of port names to exclude when adding gratings.
        grating_indices: list of grating coupler indices.
        gc_rotation: fiber coupler rotation in degrees. Defaults to -90.
        x_grating_offset: X grating offset.
        radius: Bend radius in um.
        radius_loopback: Radius loopback.
        start_straight_length: Start straight length.
        end_straight_length: End straight length.
        waypoints: Waypoints.
        steps: Steps.
        start_angles: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        end_angles: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        layer_label: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        show_waypoints: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.
        layer_marker: passed to `route_fiber_array`, as gdsfactory9's `**kwargs`.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        Resulting component.
    """
    from gdsfactory import Component

    from ._routed_row import add_pads_first

    c = Component()
    bottom = _pad_row(
        top=True,
        component=component,
        select_ports=select_ports,
        port_names=port_names,
        cross_section=cross_section,
        pad_port_name=pad_port_name,
        pad=pad,
        bend=bend,
        straight_separation=straight_separation,
        pitch=pad_pitch,
        port_type=port_type,
        fanout_length=fanout_length,
        route_width=route_width,
        bboxes=bboxes,
        avoid_component_bbox=avoid_component_bbox,
        auto_taper=auto_taper,
        straight=straight,
        max_y0_optical=max_y0_optical,
        with_loopback_inside=with_loopback_inside,
        straight_to_grating_spacing=straight_to_grating_spacing,
        nb_optical_ports_lines=nb_optical_ports_lines,
        force_manhattan=force_manhattan,
        excluded_ports=excluded_ports,
        grating_indices=grating_indices,
        gc_rotation=gc_rotation,
        x_grating_offset=x_grating_offset,
        radius=radius,
        radius_loopback=radius_loopback,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        layer_label=layer_label,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )
    reference = c << add_pads_first(bottom)
    reference.mirror_y()
    c.add_ports(reference.ports)
    c.copy_child_info(bottom)
    return c
