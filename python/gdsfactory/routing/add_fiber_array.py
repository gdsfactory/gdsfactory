"""`add_fiber_array`: a component with a south fiber array."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import gdsfactory as gf
from gdsfactory._migration import MirrorAdded, mirrors

from .route_fiber_array import _as_component, _optical, route_fiber_array

if TYPE_CHECKING:
    from typing import Sequence

    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        BoundingBoxes,
        ComponentSpec,
        ComponentSpecOrList,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        Port,
        PortsFactory,
        Step,
        Strs,
    )


__all__ = ["add_fiber_array"]


@mirrors(
    "gdsfactory.routing.add_fiber_array",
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
    adds=(
        "auto_taper",
        "avoid_component_bbox",
        "bboxes",
        "bend",
        "end_angles",
        "excluded_ports",
        "fanout_length",
        "force_manhattan",
        "gc_port_name_fiber",
        "gc_rotation",
        "grating_indices",
        "layer_label",
        "layer_marker",
        "max_y0_optical",
        "nb_optical_ports_lines",
        "pitch",
        "port_names",
        "port_type",
        "radius",
        "radius_loopback",
        "route_width",
        "show_waypoints",
        "start_angles",
        "steps",
        "straight",
        "straight_separation",
        "straight_to_grating_spacing",
        "waypoints",
        "with_loopback",
        "with_loopback_inside",
        "x_grating_offset",
    ),
)
def add_fiber_array(
    component: ComponentSpec = "straight",
    grating_coupler: ComponentSpecOrList = "grating_coupler_te",
    gc_port_name: str = "o1",
    select_ports: PortsFactory | None = None,
    cross_section: CrossSectionSpec | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    mirror_grating_coupler: bool = False,
    pitch: Annotated[float, MirrorAdded] = 127.0,
    with_loopback: Annotated[bool, MirrorAdded] = True,
    fanout_length: Annotated[float | None, MirrorAdded] = None,
    bend: Annotated[str, MirrorAdded] = "bend_euler",
    straight: Annotated[str, MirrorAdded] = "straight",
    excluded_ports: Annotated[Sequence[Port] | None, MirrorAdded] = None,
    max_y0_optical: Annotated[float | None, MirrorAdded] = None,
    with_loopback_inside: Annotated[bool, MirrorAdded] = True,
    straight_separation: Annotated[float, MirrorAdded] = 6.0,
    straight_to_grating_spacing: Annotated[float, MirrorAdded] = 5.0,
    nb_optical_ports_lines: Annotated[int, MirrorAdded] = 1,
    force_manhattan: Annotated[bool, MirrorAdded] = False,
    grating_indices: Annotated[list[int] | None, MirrorAdded] = None,
    gc_port_name_fiber: Annotated[str, MirrorAdded] = "o2",
    gc_rotation: Annotated[int, MirrorAdded] = -90,
    x_grating_offset: Annotated[float, MirrorAdded] = 0.0,
    port_names: Annotated[Strs | None, MirrorAdded] = None,
    radius: Annotated[float | None, MirrorAdded] = None,
    radius_loopback: Annotated[float | None, MirrorAdded] = None,
    port_type: Annotated[str, MirrorAdded] = "optical",
    route_width: Annotated[float | None, MirrorAdded] = None,
    auto_taper: Annotated[bool, MirrorAdded] = True,
    waypoints: Annotated[Coordinates | None, MirrorAdded] = None,
    steps: Annotated[Sequence[Step] | None, MirrorAdded] = None,
    bboxes: Annotated[BoundingBoxes | None, MirrorAdded] = None,
    avoid_component_bbox: Annotated[bool, MirrorAdded] = True,
    start_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None,
    end_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None,
    layer_label: Annotated[LayerSpec | None, MirrorAdded] = None,
    show_waypoints: Annotated[bool, MirrorAdded] = False,
    layer_marker: Annotated[LayerSpec | None, MirrorAdded] = None,
) -> Component:
    """A component with a south fiber array, as `gf.routing.add_fiber_array`.

    `component` and `grating_coupler` are `Component`s or resolvable names;
    `cross_section` is a `CrossSection`. The other arguments are the
    `route_fiber_array` ones, forwarded as gdsfactory9 forwards its `**kwargs`
    — including `excluded_ports`, which leaves those ports unrouted.

    Each fiber port takes the name of the device port its waveguide reaches.
    For example, `o1` can be on the second grating from the left.

    Args:
        component: component spec to connect to grating couplers.
        grating_coupler: spec for route terminations.
        gc_port_name: grating coupler input port name.
        select_ports: function to select ports.
        cross_section: cross_section function.
        start_straight_length: length of the start straight.
        end_straight_length: length of the end straight.
        mirror_grating_coupler: if True, mirrors the grating coupler.
        pitch: [adds] in um.
        with_loopback: [adds] True, adds loopback structures.
        fanout_length: [adds] if None, automatic calculation of fanout length.
        bend: [adds] bend spec.
        straight: [adds] straight spec.
        excluded_ports: [adds] list of port names to exclude when adding gratings.
        max_y0_optical: [adds] Maximum y coordinate at which the intermediate optical ports can be set. Usually fine to leave at None.
        with_loopback_inside: [adds] If True, the loopback is inside the component.
        straight_separation: [adds] min separation between routing straights.
        straight_to_grating_spacing: [adds] from align ports.
        nb_optical_ports_lines: [adds] number of lines with I/O grating couplers. One line by default.
        force_manhattan: [adds] sometimes port linker defaults to an S-bend due to lack of space to do manhattan. Force manhattan offsets all the ports to replace the s-bend by a straight link. This fails if multiple ports have the same issue.
        grating_indices: [adds] allows to fine skip some grating slots. e.g [0,1,4,5] will put two gratings separated by the pitch. Then there will be two empty grating slots, and after that an additional two gratings.
        gc_port_name_fiber: [adds] grating_coupler port name, where to route fibers.
        gc_rotation: [adds] grating_coupler rotation (deg).
        x_grating_offset: [adds] x offset.
        port_names: [adds] port names to route_to_fiber_array.
        radius: [adds] optional radius of the bend. Defaults to the cross_section.
        radius_loopback: [adds] optional radius of the loopback bend. Defaults to the cross_section.
        port_type: [adds] port type.
        route_width: [adds] width of the route. If None, defaults to cross_section.width.
        auto_taper: [adds] taper length for the IO.
        waypoints: [adds] waypoints for the route.
        steps: [adds] steps for the route.
        bboxes: [adds] list bounding boxes to avoid for routing.
        avoid_component_bbox: [adds] avoid component bbox for routing.
        start_angles: [adds] passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        end_angles: [adds] passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        layer_label: [adds] passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        show_waypoints: [adds] passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.
        layer_marker: [adds] passed to the `route_bundle` call, as gdsfactory9's `**kwargs`.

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

        c = gf.routing.add_fiber_array(gf.components.straight(length=20))
        c.plot()
        ```
    """
    component = _as_component(component)
    gc = _as_component(
        grating_coupler
        if not isinstance(grating_coupler, (list, tuple))
        else grating_coupler[0]
    )
    if mirror_grating_coupler:
        gc = gf.functions.mirror(gc)
    if gc_port_name not in [port.name for port in gc.ports]:
        raise ValueError(
            f"gc_port_name = {gc_port_name!r} not in {[p.name for p in gc.ports]}"
        )
    if int(gc.ports[gc_port_name].orientation) != 180:
        raise ValueError(
            "add_fiber_array requires a grating coupler port facing west (180); "
            f"got {gc.ports[gc_port_name].orientation} for {gc_port_name!r}"
        )

    if not list((select_ports or _optical)(component.ports)):
        raise ValueError(f"no optical ports found in {component.cell_name()!r}")

    component_new = gf.Component("add_fiber_array")
    ref = component_new << component
    route_gc = (
        grating_coupler
        if mirror_grating_coupler or isinstance(grating_coupler, (list, tuple))
        else gc
    )
    route_fiber_array(
        component_new,
        ref,
        grating_coupler=route_gc,
        gc_port_name=gc_port_name,
        select_ports=select_ports,
        cross_section=cross_section,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        pitch=pitch,
        with_loopback=with_loopback,
        fanout_length=fanout_length,
        bend=bend,
        straight=straight,
        excluded_ports=excluded_ports,
        max_y0_optical=max_y0_optical,
        with_loopback_inside=with_loopback_inside,
        straight_separation=straight_separation,
        straight_to_grating_spacing=straight_to_grating_spacing,
        nb_optical_ports_lines=nb_optical_ports_lines,
        force_manhattan=force_manhattan,
        grating_indices=grating_indices,
        gc_port_name_fiber=gc_port_name_fiber,
        gc_rotation=gc_rotation,
        x_grating_offset=x_grating_offset,
        port_names=port_names,
        radius=radius,
        radius_loopback=radius_loopback,
        port_type=port_type,
        route_width=route_width,
        auto_taper=auto_taper,
        waypoints=waypoints,
        steps=steps,
        bboxes=bboxes,
        avoid_component_bbox=avoid_component_bbox,
        start_angles=start_angles,
        end_angles=end_angles,
        layer_label=layer_label,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )
    component_new.copy_child_info(component)
    return component_new
