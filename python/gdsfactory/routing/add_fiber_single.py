"""`add_fiber_single`: a component with a grating coupler each side."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated

import gdsfactory as gf
from gdsfactory._migration import MirrorAdded, mirrors

from .route_fiber_array import _as_component, _optical, route_fiber_array

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        BoundingBoxes,
        ComponentSpec,
        ComponentSpecOrList,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        SelectPorts,
        Step,
    )


__all__ = ["add_fiber_single"]


def _fiber_single_first(
    component: gf.Component,
    grating_coupler: gt.ComponentSpecOrComponent,
    gc_port_name: str,
    cross_section: gf.cross_section.CrossSectionSpec,
    pitch: float,
    port_names: Sequence[str],
    select_ports: Callable[..., Sequence[gf.Port]],
    **kwargs: object,
) -> gf.Component:
    """The first pass of `add_fiber_single`: the component turned a quarter and
    one grating row, routed to `port_names`."""
    from ._routed_row import add_fiber_single_first

    c1 = gf.Component("add_fiber_single_first")
    ref = c1 << component
    ref.rotate(90.0)
    route_fiber_array(
        c1,
        ref,
        grating_coupler=grating_coupler,
        gc_port_name=gc_port_name,
        cross_section=cross_section,
        with_loopback=False,
        port_names=tuple(port_names),
        pitch=pitch,
        select_ports=select_ports,
        **kwargs,
    )
    return add_fiber_single_first(c1)


@mirrors(
    "gdsfactory.routing.add_fiber_single",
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
        "end_straight_length",
        "excluded_ports",
        "fanout_length",
        "force_manhattan",
        "gc_rotation",
        "grating_indices",
        "layer_label",
        "layer_marker",
        "max_y0_optical",
        "nb_optical_ports_lines",
        "port_type",
        "radius",
        "radius_loopback",
        "route_width",
        "show_waypoints",
        "start_angles",
        "start_straight_length",
        "steps",
        "straight_separation",
        "straight_to_grating_spacing",
        "waypoints",
        "with_loopback_inside",
        "x_grating_offset",
    ),
)
def add_fiber_single(
    component: ComponentSpec = "straight",
    grating_coupler: ComponentSpecOrList = "grating_coupler_te",
    gc_port_name: str = "o1",
    gc_port_name_fiber: str = "o2",
    select_ports: SelectPorts | None = None,
    cross_section: CrossSectionSpec | None = None,
    input_port_names: Sequence[str] | None = None,
    pitch: float = 70.0,
    with_loopback: bool = True,
    loopback_spacing: float = 100.0,
    straight: ComponentSpec = "straight",
    mirror_grating_coupler: bool = False,
    bend: Annotated[ComponentSpec, MirrorAdded] = "bend_euler",
    fanout_length: Annotated[float | None, MirrorAdded] = None,
    max_y0_optical: Annotated[float | None, MirrorAdded] = None,
    with_loopback_inside: Annotated[bool, MirrorAdded] = True,
    straight_separation: Annotated[float, MirrorAdded] = 6.0,
    straight_to_grating_spacing: Annotated[float, MirrorAdded] = 5.0,
    nb_optical_ports_lines: Annotated[int, MirrorAdded] = 1,
    force_manhattan: Annotated[bool, MirrorAdded] = False,
    excluded_ports: Annotated[list[str] | None, MirrorAdded] = None,
    grating_indices: Annotated[list[int] | None, MirrorAdded] = None,
    gc_rotation: Annotated[int, MirrorAdded] = -90,
    x_grating_offset: Annotated[float, MirrorAdded] = 0.0,
    radius: Annotated[float | None, MirrorAdded] = None,
    radius_loopback: Annotated[float | None, MirrorAdded] = None,
    port_type: Annotated[str, MirrorAdded] = "optical",
    route_width: Annotated[float | None, MirrorAdded] = None,
    start_straight_length: Annotated[float, MirrorAdded] = 0.0,
    end_straight_length: Annotated[float, MirrorAdded] = 0.0,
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
    """Legacy · gdsfactory9. Add a grating coupler on each side.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    The component's west-facing ports go to one grating row (rotated a quarter),
    the rest to a second row turned back; with loopback, a straight joins a
    grating pair past the rows. The `route_fiber_array` arguments go to both
    routing passes, as gdsfactory9 forwards its `**kwargs`.

    Args:
        component: component spec to connect to grating couplers.
        grating_coupler: spec for route terminations.
        gc_port_name: grating coupler input port name.
        gc_port_name_fiber: grating coupler output port name.
        select_ports: function to select ports.
        cross_section: cross_section function.
        input_port_names: list of input port names to connect to grating couplers.
        pitch: spacing between fibers.
        with_loopback: True, adds loopback structures.
        loopback_spacing: spacing between loopback and test structure.
        straight: straight spec.
        mirror_grating_coupler: if True, mirrors the grating coupler.
        bend: [adds] for bends.
        fanout_length: [adds] target distance between gratings and the southmost component port. If None, automatically calculated.
        max_y0_optical: [adds] Maximum y coordinate at which the intermediate optical ports can be set. Usually fine to leave at None.
        with_loopback_inside: [adds] If True, the loopback is inside the component.
        straight_separation: [adds] min separation between routing straights.
        straight_to_grating_spacing: [adds] from align ports.
        nb_optical_ports_lines: [adds] number of lines with I/O grating couplers. One line by default.
        force_manhattan: [adds] sometimes port linker defaults to an S-bend due to lack of space to do manhattan. Force manhattan offsets all the ports to replace the s-bend by a straight link. This fails if multiple ports have the same issue.
        excluded_ports: [adds] ports excluded from routing.
        grating_indices: [adds] allows to fine skip some grating slots. e.g [0,1,4,5] will put two gratings separated by the pitch. Then there will be two empty grating slots, and after that an additional two gratings.
        gc_rotation: [adds] grating_coupler rotation (deg).
        x_grating_offset: [adds] x offset.
        radius: [adds] optional radius of the bend. Defaults to the cross_section.
        radius_loopback: [adds] optional radius of the loopback bend. Defaults to the cross_section.
        port_type: [adds] port type.
        route_width: [adds] width of the route. If None, defaults to cross_section.width.
        start_straight_length: [adds] length of the start straight.
        end_straight_length: [adds] length of the end straight.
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
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.routing.add_fiber_single(gf.components.straight(length=20))
        c.plot()
        ```
    """
    component = _as_component(component)
    pick = select_ports or _optical
    if not list(pick(component.ports)):
        raise ValueError(f"no optical ports found in {component.cell_name()!r}")
    gc = _as_component(
        grating_coupler[0]
        if isinstance(grating_coupler, (list, tuple))
        else grating_coupler
    )
    if mirror_grating_coupler:
        gc = gf.functions.mirror(gc)
    gc_port_names = [port.name for port in gc.ports]
    if gc_port_name_fiber not in gc_port_names:
        gc_port_name_fiber = next(
            (name for name in gc_port_names if name is not None), None
        )
    if gc_port_name not in gc_port_names:
        gc_port_name = next((name for name in gc_port_names if name is not None), None)
    if gc_port_name is None or gc_port_name_fiber is None:
        raise ValueError("no valid grating coupler port names")
    if int(gc.ports[gc_port_name].orientation) != 180:
        raise ValueError(
            "add_fiber_single requires a grating coupler port facing west (180); "
            f"got {gc.ports[gc_port_name].orientation} for {gc_port_name!r}"
        )

    # As gdsfactory's `**kwargs`: forwarded to both `route_fiber_array` passes.
    route_kwargs = dict(
        bend=bend,
        fanout_length=fanout_length,
        max_y0_optical=max_y0_optical,
        with_loopback_inside=with_loopback_inside,
        straight_separation=straight_separation,
        straight_to_grating_spacing=straight_to_grating_spacing,
        nb_optical_ports_lines=nb_optical_ports_lines,
        force_manhattan=force_manhattan,
        excluded_ports=excluded_ports,
        grating_indices=grating_indices,
        gc_rotation=gc_rotation,
        x_grating_offset=x_grating_offset,
        radius=radius,
        radius_loopback=radius_loopback,
        port_type=port_type,
        route_width=route_width,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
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

    input_port_names = list(input_port_names) if input_port_names is not None else None
    if input_port_names is None:
        input_port_names = [
            port.name for port in component.ports if round(port.angle) % 360 == 180
        ]
    c1 = _fiber_single_first(
        component=component,
        grating_coupler=gc,
        gc_port_name=gc_port_name,
        cross_section=cross_section if cross_section is not None else "",
        pitch=pitch,
        port_names=tuple(input_port_names),
        select_ports=pick,
        **route_kwargs,
    )

    c2 = gf.Component("add_fiber_single")
    ref2 = c2 << c1
    ref2.rotate(-180.0)
    output_port_names = [
        port.name for port in c1.ports if port.name not in input_port_names
    ]
    route_fiber_array(
        c2,
        ref2,
        grating_coupler=grating_coupler,
        gc_port_name=gc_port_name,
        cross_section=cross_section,
        select_ports=pick,
        with_loopback=False,
        port_names=output_port_names,
        pitch=pitch,
        **route_kwargs,
    )
    c2.copy_child_info(component)

    if with_loopback:
        straight_kwargs = (
            {"cross_section": cross_section} if cross_section is not None else {}
        )
        straight_component = c2 << gf.get_component(
            straight, length=c2.ysize - 2 * gc.xsize, **straight_kwargs
        )
        gc1 = c2 << gc
        gc2 = c2 << gc
        straight_component.rotate(90.0)
        straight_component.xmin = c2.xmax + loopback_spacing
        straight_component.ymin = c2.ymin + gc1.xsize
        gc1.connect(gc_port_name, straight_component.ports[0])
        gc2.connect(gc_port_name, straight_component.ports[1])
        c2.add_port("loopback1", port=gc1.ports[gc_port_name_fiber])
        c2.add_port("loopback2", port=gc2.ports[gc_port_name_fiber])
    return c2
