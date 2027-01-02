# Legacy · gdsfactory9 routers

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

52 mirrored callable(s) · 50 with runnable examples.

For new routes, [plan port pairs](../guide/routing.md) with `gf.plan` and call
`mat(c, spines)`. See the [planner reference](../guide/routing-planners.md)
and [materializer passes](../guide/routing-materializers.md).

The supported compatibility functions below combine planning and placement
or provide low-level helpers. See [one-call examples](../guide/routing-legacy.md).

## `gdsfactory.routing.add_electrical_pads_shortest.add_electrical_pads_shortest`

```python
def add_electrical_pads_shortest(component: ComponentSpec = 'wire_straight', pad: ComponentSpec = 'pad', pad_port_spacing: float = 50.0, pad_size: Size | None = None, select_ports: PortsFactory | None = None, port_names: Strs | None = None, port_orientation: AngleInDegrees = 90, layer: LayerSpec = 'M3') -> Component
```

*Source: [`python/gdsfactory/routing/add_electrical_pads_shortest.py:24`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_electrical_pads_shortest.py#L24)*

Legacy · gdsfactory9. Place a pad next to each electrical port.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Re-modeled: `select_ports` defaults to gdsfactory10's selector, `pad`/`component`
come from the project's store, and `layer` is a `(layer, datatype)` pair.

Args:
    component: to route.
    pad: pad element or function.
    pad_port_spacing: spacing between pad and port.
    pad_size: pad size.
    select_ports: function to select ports.
    port_names: optional port names. Overrides select_ports.
    port_orientation: in degrees.
    layer: for the routing.

Returns:
    Resulting component.

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.add_electrical_pads_shortest(gf.components.straight_heater_metal())
c.plot()
```

## `gdsfactory.routing.add_electrical_pads_top.add_electrical_pads_top`

```python
def add_electrical_pads_top(component: ComponentSpec, direction: Literal['top', 'right'] = 'top', spacing: Float2 = (0.0, 100.0), pad_array: ComponentSpec = 'pad_array', select_ports: SelectPorts | None = None, port_names: Strs | None = None, layer: LayerSpec = 'MTOP') -> Component
```

*Source: [`python/gdsfactory/routing/add_electrical_pads_top.py:19`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_electrical_pads_top.py#L19)*

Legacy · gdsfactory9. Route electrical ports to a pad array.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Re-modeled: `select_ports` defaults to gdsfactory10's cross-section-keyed selector,
`pad_array` comes from the project's store, and `layer` is a `(layer,
datatype)` pair (no PDK).

Args:
    component: to route.
    direction: sets direction of the array (top or right).
    spacing: component to pad spacing.
    pad_array: function for pad_array.
    select_ports: function to select electrical ports.
    port_names: optional port names. Overrides select_ports.
    layer: for the routes.

Returns:
    Resulting component.

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.add_electrical_pads_top(gf.components.straight_heater_metal())
c.plot()
```

## `gdsfactory.routing.add_electrical_pads_top_dc.add_electrical_pads_top_dc`

```python
def add_electrical_pads_top_dc(component: ComponentSpec, spacing: Float2 = (0.0, 100.0), pad_array: ComponentSpec = 'pad_array270', select_ports: SelectPorts | None = None, port_names: Strs | None = None, cross_section: CrossSectionSpec = 'metal_routing', route_width: Annotated[float | None, MirrorAdded] = None, start_straight_length: Annotated[float, MirrorAdded] = 0.0, end_straight_length: Annotated[float, MirrorAdded] = 0.0, separation: Annotated[float, MirrorAdded] = 3.0, sort_ports: Annotated[bool, MirrorAdded] = False, auto_taper: Annotated[bool, MirrorAdded] = False, taper: Annotated[ComponentSpec | None, MirrorAdded] = None, bboxes: Annotated[BoundingBoxes | None, MirrorAdded] = (), waypoints: Annotated[Coordinates | None, MirrorAdded] = None, steps: Annotated[Sequence[Step] | None, MirrorAdded] = None, start_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, end_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, layer_label: Annotated[LayerSpec | None, MirrorAdded] = None, show_waypoints: Annotated[bool, MirrorAdded] = False, layer_marker: Annotated[LayerSpec | None, MirrorAdded] = None) -> Component
```

*Source: [`python/gdsfactory/routing/add_electrical_pads_top_dc.py:46`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_electrical_pads_top_dc.py#L46)*

Legacy · gdsfactory9. Route electrical ports to a top pad array.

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

!!! note "Argument dispositions"
    - **Alternative:** `auto_taper_taper` → `taper`, `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `bend` (gdsfactory10's electrical route is a mitered polygon — it places no bend cells); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `min_straight_taper` (gdsfactory10's electrical route is one polygon: it has no long straights to taper); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well); `port_type` (a route's port type is its cross-section's domain); `radius` (gdsfactory10's electrical route is a straight mitered wire with no bend radius); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (route_bundle_electrical is already the electrical model); `sbend` (a wire with zero bend radius never needs an S-bend fallback); `straight` (gdsfactory10's electrical route is a mitered polygon — it places no straight cells)
    - **Pending:** `path_length_matching_config`
    - **gdsfactory10 additions:** `auto_taper`, `bboxes`, `end_angles`, `end_straight_length`, `layer_label`, `layer_marker`, `route_width`, `separation`, `show_waypoints`, `sort_ports`, `start_angles`, `start_straight_length`, `steps`, `taper`, `waypoints`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.add_electrical_pads_top_dc(gf.components.straight_heater_metal())
c.plot()
```

## `gdsfactory.routing.add_fiber_array`

```python
def add_fiber_array(component: ComponentSpec = 'straight', grating_coupler: ComponentSpecOrList = 'grating_coupler_te', gc_port_name: str = 'o1', select_ports: PortsFactory | None = None, cross_section: CrossSectionSpec | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, mirror_grating_coupler: bool = False, pitch: Annotated[float, MirrorAdded] = 127.0, with_loopback: Annotated[bool, MirrorAdded] = True, fanout_length: Annotated[float | None, MirrorAdded] = None, bend: Annotated[str, MirrorAdded] = 'bend_euler', straight: Annotated[str, MirrorAdded] = 'straight', excluded_ports: Annotated[Sequence[Port] | None, MirrorAdded] = None, max_y0_optical: Annotated[float | None, MirrorAdded] = None, with_loopback_inside: Annotated[bool, MirrorAdded] = True, straight_separation: Annotated[float, MirrorAdded] = 6.0, straight_to_grating_spacing: Annotated[float, MirrorAdded] = 5.0, nb_optical_ports_lines: Annotated[int, MirrorAdded] = 1, force_manhattan: Annotated[bool, MirrorAdded] = False, grating_indices: Annotated[list[int] | None, MirrorAdded] = None, gc_port_name_fiber: Annotated[str, MirrorAdded] = 'o2', gc_rotation: Annotated[int, MirrorAdded] = -90, x_grating_offset: Annotated[float, MirrorAdded] = 0.0, port_names: Annotated[Strs | None, MirrorAdded] = None, radius: Annotated[float | None, MirrorAdded] = None, radius_loopback: Annotated[float | None, MirrorAdded] = None, port_type: Annotated[str, MirrorAdded] = 'optical', route_width: Annotated[float | None, MirrorAdded] = None, auto_taper: Annotated[bool, MirrorAdded] = True, waypoints: Annotated[Coordinates | None, MirrorAdded] = None, steps: Annotated[Sequence[Step] | None, MirrorAdded] = None, bboxes: Annotated[BoundingBoxes | None, MirrorAdded] = None, avoid_component_bbox: Annotated[bool, MirrorAdded] = True, start_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, end_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, layer_label: Annotated[LayerSpec | None, MirrorAdded] = None, show_waypoints: Annotated[bool, MirrorAdded] = False, layer_marker: Annotated[LayerSpec | None, MirrorAdded] = None) -> Component
```

*Source: [`python/gdsfactory/routing/add_fiber_array.py:33`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_fiber_array.py#L33)*

Legacy · gdsfactory9. Add a fiber array south of the component.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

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

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **gdsfactory10 additions:** `auto_taper`, `avoid_component_bbox`, `bboxes`, `bend`, `end_angles`, `excluded_ports`, `fanout_length`, `force_manhattan`, `gc_port_name_fiber`, `gc_rotation`, `grating_indices`, `layer_label`, `layer_marker`, `max_y0_optical`, `nb_optical_ports_lines`, `pitch`, `port_names`, `port_type`, `radius`, `radius_loopback`, `route_width`, `show_waypoints`, `start_angles`, `steps`, `straight`, `straight_separation`, `straight_to_grating_spacing`, `waypoints`, `with_loopback`, `with_loopback_inside`, `x_grating_offset`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.add_fiber_array(gf.components.straight(length=20))
c.plot()
```

## `gdsfactory.routing.add_fiber_single`

```python
def add_fiber_single(component: ComponentSpec = 'straight', grating_coupler: ComponentSpecOrList = 'grating_coupler_te', gc_port_name: str = 'o1', gc_port_name_fiber: str = 'o2', select_ports: SelectPorts | None = None, cross_section: CrossSectionSpec | None = None, input_port_names: Sequence[str] | None = None, pitch: float = 70.0, with_loopback: bool = True, loopback_spacing: float = 100.0, straight: ComponentSpec = 'straight', mirror_grating_coupler: bool = False, bend: Annotated[ComponentSpec, MirrorAdded] = 'bend_euler', fanout_length: Annotated[float | None, MirrorAdded] = None, max_y0_optical: Annotated[float | None, MirrorAdded] = None, with_loopback_inside: Annotated[bool, MirrorAdded] = True, straight_separation: Annotated[float, MirrorAdded] = 6.0, straight_to_grating_spacing: Annotated[float, MirrorAdded] = 5.0, nb_optical_ports_lines: Annotated[int, MirrorAdded] = 1, force_manhattan: Annotated[bool, MirrorAdded] = False, excluded_ports: Annotated[list[str] | None, MirrorAdded] = None, grating_indices: Annotated[list[int] | None, MirrorAdded] = None, gc_rotation: Annotated[int, MirrorAdded] = -90, x_grating_offset: Annotated[float, MirrorAdded] = 0.0, radius: Annotated[float | None, MirrorAdded] = None, radius_loopback: Annotated[float | None, MirrorAdded] = None, port_type: Annotated[str, MirrorAdded] = 'optical', route_width: Annotated[float | None, MirrorAdded] = None, start_straight_length: Annotated[float, MirrorAdded] = 0.0, end_straight_length: Annotated[float, MirrorAdded] = 0.0, auto_taper: Annotated[bool, MirrorAdded] = True, waypoints: Annotated[Coordinates | None, MirrorAdded] = None, steps: Annotated[Sequence[Step] | None, MirrorAdded] = None, bboxes: Annotated[BoundingBoxes | None, MirrorAdded] = None, avoid_component_bbox: Annotated[bool, MirrorAdded] = True, start_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, end_angles: Annotated[float | Sequence[float] | None, MirrorAdded] = None, layer_label: Annotated[LayerSpec | None, MirrorAdded] = None, show_waypoints: Annotated[bool, MirrorAdded] = False, layer_marker: Annotated[LayerSpec | None, MirrorAdded] = None) -> Component
```

*Source: [`python/gdsfactory/routing/add_fiber_single.py:65`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_fiber_single.py#L65)*

Legacy · gdsfactory9. Add a grating coupler on each side.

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

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **gdsfactory10 additions:** `auto_taper`, `avoid_component_bbox`, `bboxes`, `bend`, `end_angles`, `end_straight_length`, `excluded_ports`, `fanout_length`, `force_manhattan`, `gc_rotation`, `grating_indices`, `layer_label`, `layer_marker`, `max_y0_optical`, `nb_optical_ports_lines`, `port_type`, `radius`, `radius_loopback`, `route_width`, `show_waypoints`, `start_angles`, `start_straight_length`, `steps`, `straight_separation`, `straight_to_grating_spacing`, `waypoints`, `with_loopback_inside`, `x_grating_offset`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.add_fiber_single(gf.components.straight(length=20))
c.plot()
```

## `gdsfactory.routing.add_pads.add_pads_bot`

```python
def add_pads_bot(component: ComponentSpec = 'interdigitated_electrodes', select_ports: SelectPorts | None = None, port_names: Strs | None = None, cross_section: CrossSectionSpec = 'metal_routing', pad_port_name: str = 'e1', pad: ComponentSpec = 'pad_rectangular', bend: ComponentSpec | None = None, straight_separation: float = 15.0, pad_pitch: float = 100.0, port_type: str = 'electrical', allow_width_mismatch: bool = True, fanout_length: float | None = None, route_width: float | None = None, bboxes: BoundingBoxes | None = None, avoid_component_bbox: bool = False, auto_taper: bool = True, straight: str = 'straight', max_y0_optical: float | None = None, with_loopback_inside: bool = True, straight_to_grating_spacing: float = 5.0, nb_optical_ports_lines: int = 1, force_manhattan: bool = False, excluded_ports: Sequence[Port] | None = None, grating_indices: Sequence[int] | None = None, gc_rotation: int = -90, x_grating_offset: float = 0.0, radius: float | None = None, radius_loopback: float | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, waypoints: Sequence[tuple[float, float]] | None = None, steps: Sequence[gt.Step] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None) -> Component
```

*Source: [`python/gdsfactory/routing/add_pads.py:61`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_pads.py#L61)*

Legacy · gdsfactory9. Connect a device to pads below it.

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

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`

## `gdsfactory.routing.add_pads.add_pads_top`

```python
def add_pads_top(component: ComponentSpec = 'interdigitated_electrodes', select_ports: SelectPorts | None = None, port_names: Strs | None = None, cross_section: CrossSectionSpec = 'metal_routing', pad_port_name: str = 'e1', pad: ComponentSpec = 'pad_rectangular', bend: ComponentSpec | None = None, straight_separation: float = 15.0, pad_pitch: float = 100.0, port_type: str = 'electrical', allow_width_mismatch: bool = True, fanout_length: float | None = None, route_width: float | None = 0, bboxes: BoundingBoxes | None = None, avoid_component_bbox: bool = False, auto_taper: bool = True, straight: str = 'straight', max_y0_optical: float | None = None, with_loopback_inside: bool = True, straight_to_grating_spacing: float = 5.0, nb_optical_ports_lines: int = 1, force_manhattan: bool = False, excluded_ports: Sequence[Port] | None = None, grating_indices: Sequence[int] | None = None, gc_rotation: int = -90, x_grating_offset: float = 0.0, radius: float | None = None, radius_loopback: float | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, waypoints: Sequence[tuple[float, float]] | None = None, steps: Sequence[gt.Step] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None) -> Component
```

*Source: [`python/gdsfactory/routing/add_pads.py:325`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/add_pads.py#L325)*

Legacy · gdsfactory9. Connect a device to pads above it without rotating it.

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

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`

## `gdsfactory.routing.auto_taper.add_auto_tapers`

```python
def add_auto_tapers(component: Component, ports: Ports, cross_section: CrossSectionSpec, layer_transitions: LayerTransitions | None = None) -> list[Port]
```

*Source: [`python/gdsfactory/routing/auto_taper.py:105`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/auto_taper.py#L105)*

Add tapers to the ports of a component, as gdsfactory9's.

Re-modeled: a port whose **layer** differs from the route's takes a
registered `layer_transitions` entry or is returned unchanged (gdsfactory10 has no
PDK cross-layer transitions); a port on the route's own layer whose
**width** differs takes the plain width taper gdsfactory9's generic PDK
registers for its routing layers (`{"WG": taper, "M3": taper_electrical}`,
both a length-10 `taper`), which is what a fanout to a wide pad needs.

Args:
    component: the component to add tapers to.
    ports: the list of ports.
    cross_section: the cross section to route to.
    layer_transitions: the layer transitions dictionary to use (use the pdk default if None).

Returns:
    The new list of ports, on the opposite end of the tapers.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.auto_taper import add_auto_tapers

c = gf.Component()
ref = c << gf.components.straight(length=10, width=1.0)
ports = add_auto_tapers(c, list(ref.ports), gf.cross_section.strip(width=0.5))
c.plot()
```

## `gdsfactory.routing.auto_taper.auto_taper_to_cross_section`

```python
def auto_taper_to_cross_section(component: Component, port: Port, cross_section: CrossSectionSpec, layer_transitions: LayerTransitions | None = None) -> Port
```

*Source: [`python/gdsfactory/routing/auto_taper.py:189`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/auto_taper.py#L189)*

Taper a port to a cross-section, as gdsfactory9's.

Re-modeled: a port with no registered transition is returned unchanged.

Args:
    component: the component to place into.
    port: a port to connect to, usually from a ComponentReference.
    cross_section: a cross section to transition to.
    layer_transitions: the layer transitions dictionary to use (use the pdk default if None).

Returns:
    The port at the opposite (unconnected end) of the taper.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.auto_taper import auto_taper_to_cross_section

c = gf.Component()
ref = c << gf.components.straight(length=10, width=1.0)
p = auto_taper_to_cross_section(c, ref.ports["o2"], gf.cross_section.strip(width=0.5))
round(p.width, 3)
```

## `gdsfactory.routing.factories.support_nets`

```python
def support_nets(func: RoutingStrategy) -> RoutingStrategy
```

*Source: [`python/gdsfactory/routing/factories.py:24`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/factories.py#L24)*

Adapt a `ports1`/`ports2` bundle router to also accept schematic nets.

A schematic calls a strategy as `strategy(component, nets, **settings)`;
gdsfactory9's `from_yaml` calls it as `strategy(component, ports1=...,
ports2=..., **settings)`. This accepts both.

Args:
    func: Func.

Returns:
    Result of type `RoutingStrategy`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.factories import support_nets

router = support_nets(gf.routing.route_bundle)
callable(router)
```

## `gdsfactory.routing.fanout2x2`

```python
def fanout2x2(component: ComponentSpec = 'mmi2x2', port_spacing: float = 20.0, bend_length: float | None = None, npoints: int = 101, select_ports: PortsFactory | None = None, cross_section: CrossSectionSpec | None = None, port1: str = 'o1', port2: str = 'o2', port3: str = 'o3', port4: str = 'o4') -> gf.Component
```

*Source: [`python/gdsfactory/routing/fanout2x2.py:25`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/fanout2x2.py#L25)*

Legacy · gdsfactory9. Fan out a 2x2 component's ports with four S-bends.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

The four S-bends are `bend_s` cells (`size=(bend_length, port_spacing/2 -
p_e1.y)`), each connected to one of the component's ports; the far ends
become the returned component's `o1`..`o4`.

Args:
    component: to fanout.
    port_spacing: for the returned component.
    bend_length: length of the bend (defaults to port_spacing).
    npoints: for sbend.
    select_ports: function to select optical_ports ports.
    cross_section: cross_section spec.
    port1: bottom west port.
    port2: top west port.
    port3: top east port.
    port4: bottom east port.

Returns:
    Result of type `'gdsfactory.Component'`.

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.routing.fanout2x2(gf.components.mmi2x2(), port_spacing=20.0)
c.plot()
```

## `gdsfactory.routing.resolve_pins.resolve_pin_pair`

```python
def resolve_pin_pair(pin_a: Pin, pin_b: Pin) -> tuple[Port, Port]
```

*Source: [`python/gdsfactory/routing/resolve_pins.py:33`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/resolve_pins.py#L33)*

The closest `(port_from_a, port_from_b)` pair, as gdsfactory9's.

`pin_a`/`pin_b` are duck-typed (anything with `.ports`), so a bare `Port`
works as its own single-port pin.

Args:
    pin_a: first Pin.
    pin_b: second Pin.

Returns:
    Tuple of (port_from_a, port_from_b) with minimum distance.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.resolve_pins import resolve_pin_pair

s = gf.components.straight(length=10)
pa, pb = resolve_pin_pair(s.ports["o1"], s.ports["o2"])
(pa.name, pb.name)
```

## `gdsfactory.routing.resolve_pins.resolve_pins`

```python
def resolve_pins(pins1: list[Pin], pins2: list[Pin]) -> tuple[list[Port], list[Port]]
```

*Source: [`python/gdsfactory/routing/resolve_pins.py:77`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/resolve_pins.py#L77)*

Resolve pin lists to port lists, as gdsfactory9's.

Args:
    pins1: list of source Pins.
    pins2: list of destination Pins. Must be same length as pins1.

Returns:
    Tuple of (resolved_ports1, resolved_ports2).

```gdsf
import gdsfactory as gf
from gdsfactory.routing.resolve_pins import resolve_pins

s = gf.components.straight(length=10)
p1, p2 = resolve_pins([s.ports["o1"]], [s.ports["o2"]])
([p.name for p in p1], [p.name for p in p2])
```

## `gdsfactory.routing.route_astar.astar_grid`

```python
def astar_grid(blocked: NDArray[np.bool_], start_node: tuple[int, int], end_node: tuple[int, int]) -> list[tuple[int, int]]
```

*Source: [`python/gdsfactory/routing/route_astar.py:80`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L80)*

Legacy · gdsfactory9. A shortest Manhattan grid path.

Re-modeled: gdsfactory9 raises `networkx.NetworkXNoPath`; gdsfactory10 does not
depend on networkx and raises a `ValueError` instead.

Args:
    blocked: Blocked.
    start_node: Start node.
    end_node: End node.

Returns:
    Result of type `list[tuple[int, int]]`.

```gdsf
import numpy as np
from gdsfactory.routing.route_astar import astar_grid

grid = np.zeros((5, 5), dtype=bool)
grid[2, 1:4] = True
len(astar_grid(grid, (0, 0), (4, 4)))
```

## `gdsfactory.routing.route_astar.count_bends`

```python
def count_bends(waypoints: Annotated[Sequence[Coordinate], MirrorTypeDivergence("gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint]")]) -> int
```

*Source: [`python/gdsfactory/routing/route_astar.py:115`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L115)*

Legacy · gdsfactory9. The number of direction changes along a polyline.

Re-modeled: waypoints are `(x, y)` pairs (gdsfactory9 takes kfactory
`DPoint`s).

Args:
    waypoints: [type_divergence: gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint]] Waypoints.

Returns:
    Computed integer value.

!!! note "Argument dispositions"
    - **Type divergence (review):** `waypoints` (gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint])

```gdsf
from gdsfactory.routing.route_astar import count_bends

count_bends([(0, 0), (10, 0), (10, 10), (20, 10)])
```

## `gdsfactory.routing.route_astar.get_route_bend_count`

```python
def get_route_bend_count(route: Route | Sequence[Coordinate]) -> int
```

*Source: [`python/gdsfactory/routing/route_astar.py:156`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L156)*

Legacy · gdsfactory9. The number of 90° bends in a route.

Re-modeled: a gdsfactory10 route is a spine (points), so the bends are the path's
direction changes (`count_bends`).

Args:
    route: Route.

Returns:
    Computed integer value.

```gdsf
from gdsfactory.routing.route_astar import get_route_bend_count

get_route_bend_count([(0, 0), (10, 0), (10, 10), (20, 10)])
```

## `gdsfactory.routing.route_astar.nearest_open_node`

```python
def nearest_open_node(node: tuple[int, int], blocked: NDArray[np.bool_]) -> tuple[int, int]
```

*Source: [`python/gdsfactory/routing/route_astar.py:628`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L628)*

Legacy · gdsfactory9. The closest unblocked grid node (local BFS).

Args:
    node: Node.
    blocked: Blocked.

Returns:
    Result of type `tuple[int, int]`.

```gdsf
import numpy as np
from gdsfactory.routing.route_astar import nearest_open_node

grid = np.zeros((5, 5), dtype=bool)
grid[2, 2] = True
nearest_open_node((2, 2), grid)
```

## `gdsfactory.routing.route_astar.path_from_nodes`

```python
def path_from_nodes(blocked_grid: NDArray[np.bool_] | None, start_node: tuple[int, int], end_node: tuple[int, int]) -> list[tuple[int, int]]
```

*Source: [`python/gdsfactory/routing/route_astar.py:657`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L657)*

Legacy · gdsfactory9. The grid path between two nodes of a blocked grid.

Re-modeled: gdsfactory9 also accepts a networkx graph `G`; gdsfactory10 does not
depend on networkx and takes the blocked grid alone.

Args:
    blocked_grid: Blocked grid.
    start_node: Start node.
    end_node: End node.

gdsfactory9 Args:
    G: [removed] gdsfactory10 does not depend on networkx — it takes the blocked grid alone.

Returns:
    Result of type `list[tuple[int, int]]`.

!!! note "Argument dispositions"
    - **Removed:** `G` (gdsfactory10 does not depend on networkx — it takes the blocked grid alone)

```gdsf
import numpy as np
from gdsfactory.routing.route_astar import path_from_nodes

grid = np.zeros((4, 4), dtype=bool)
len(path_from_nodes(grid, (0, 0), (3, 3)))
```

## `gdsfactory.routing.route_astar.route_astar`

```python
def route_astar(component: Component, port1: Port, port2: Port, resolution: float = 1, avoid_layers: Sequence[LayerSpec] | None = None, distance: float = 8, cross_section: CrossSectionSpec = 'strip', bend: ComponentSpec | None = None, radius: Annotated[float | None, MirrorAdded] = None) -> Annotated[PlacedRoute, MirrorTypeDivergence("gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route")]
```

*Source: [`python/gdsfactory/routing/route_astar.py:383`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L383)*

Legacy · gdsfactory9. An A* router that picks the fewest-bend route.

Args:
    component: Component on which the final (optimized) route will be built.
    port1: Starting port for the route.
    port2: Ending port for the route.
    resolution: Grid discretization step in microns.
    avoid_layers: Layers that should be treated as obstacles.
    distance: Clearance distance from obstacles in microns.
    cross_section: Cross-section specification for the routed waveguide.
    bend: Component to use for bends (e.g. ``wire_corner`` or ``bend_euler``).
    radius: [adds] Bend radius in um.

Returns:
    [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Route`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route)
    - **gdsfactory10 additions:** `radius`

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_astar import route_astar

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((35, 25))
route_astar(c, s1.ports["o2"], s2.ports["o1"], resolution=2)
c.plot()
```

## `gdsfactory.routing.route_astar.route_astar_single`

```python
def route_astar_single(component: Component, port1: Port, port2: Port, resolution: float = 1, cross_section: CrossSectionSpec = 'strip', bend: ComponentSpec | None = None, G: Annotated[object, MirrorTypeDivergence('gdsfactory10 does not depend on networkx')] = None, x: NDArray[np.float64] | None = None, y: NDArray[np.float64] | None = None, start_node: tuple[int, int] | None = None, end_node: tuple[int, int] | None = None, blocked_grid: NDArray[np.bool_] | None = None) -> Annotated[PlacedRoute, MirrorTypeDivergence("gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route")]
```

*Source: [`python/gdsfactory/routing/route_astar.py:280`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L280)*

Legacy · gdsfactory9. A single A* route between two ports.

Args:
    component: Component in which the final route geometry will be inserted.
    port1: Start port of the route.
    port2: End port of the route.
    resolution: Grid discretization step in microns.
    cross_section: Cross-section specification for the routed waveguide.
    bend: Component used for bends (e.g. wire_corner or bend_euler).
    G: [type_divergence: gdsfactory10 does not depend on networkx] Precomputed NetworkX grid graph with obstacle nodes removed.
    x: 1D array of x-coordinates for grid columns.
    y: 1D array of y-coordinates for grid rows.
    start_node: Approximate (i, j) index of the start grid cell.
    end_node: Approximate (i, j) index of the end grid cell.
    blocked_grid: Precomputed grid with blocked obstacle cells.

Returns:
    [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Route`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `G` (gdsfactory10 does not depend on networkx); `return` (gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route)

```gdsf
import numpy as np
import gdsfactory as gf
from gdsfactory.routing.route_astar import route_astar_single

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((30, 20))
xs = np.linspace(-5, 40, 46)
ys = np.linspace(-5, 30, 36)
grid = np.zeros((len(xs), len(ys)), dtype=bool)
route_astar_single(
    c,
    s1.ports["o2"],
    s2.ports["o1"],
    resolution=1,
    blocked_grid=grid,
    x=xs,
    y=ys,
    start_node=(10, 5),
    end_node=(35, 25),
)
c.plot()
```

## `gdsfactory.routing.route_astar.route_astar_waypoints`

```python
def route_astar_waypoints(*, port1: Port, port2: Port, resolution: float, G: Annotated[object, MirrorRemoved('gdsfactory10 does not depend on networkx — it builds the graph itself')] = None, blocked_grid: NDArray[np.bool_] | None = None, x: NDArray[np.float64] | None = None, y: NDArray[np.float64] | None = None, start_node: tuple[int, int] | None = None, end_node: tuple[int, int] | None = None) -> Annotated[list[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint]")]
```

*Source: [`python/gdsfactory/routing/route_astar.py:187`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L187)*

Legacy · gdsfactory9. The waypoints of an A* route.

Re-modeled: gdsfactory9 also accepts a networkx graph `G`; gdsfactory10 takes the
blocked grid alone, and `clean_points` is local.

Args:
    port1: Start port.
    port2: End port.
    resolution: Resolution.
    G: [removed: gdsfactory10 does not depend on networkx — it builds the graph itself] G.
    blocked_grid: Blocked grid.
    x: X.
    y: Y.
    start_node: Start node.
    end_node: End node.

Returns:
    [type_divergence: gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint]] Result of type `list[NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Removed:** `G` (gdsfactory10 does not depend on networkx — it builds the graph itself)
    - **Type divergence (review):** `return` (gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint])

```gdsf
import numpy as np
import gdsfactory as gf
from gdsfactory.routing.route_astar import route_astar_waypoints

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((20, 15))
xs = np.linspace(-5, 30, 36)
ys = np.linspace(-5, 20, 26)
grid = np.zeros((len(xs), len(ys)), dtype=bool)
pts = route_astar_waypoints(
    port1=s1.ports["o2"],
    port2=s2.ports["o1"],
    resolution=1,
    blocked_grid=grid,
    x=xs,
    y=ys,
    start_node=(10, 5),
    end_node=(25, 20),
)
len(pts)
```

## `gdsfactory.routing.route_astar.simplify_path`

```python
def simplify_path(waypoints: Coordinates, tolerance: float) -> list[Coordinate]
```

*Source: [`python/gdsfactory/routing/route_astar.py:696`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_astar.py#L696)*

Legacy · gdsfactory9. Douglas-Peucker-simplified waypoints.

Re-modeled onto gdsfactory10's Rust `simplify` (gdsfactory9 uses shapely).

Args:
    waypoints: List of waypoints as coordinate pairs (x, y).
    tolerance: Simplification tolerance.

Returns:
    List of simplified waypoints.

```gdsf
from gdsfactory.routing.route_astar import simplify_path

simplify_path([(0, 0), (5, 0.01), (10, 0), (10, 10)], tolerance=0.1)
```

## `gdsfactory.routing.route_bundle`

```python
def route_bundle(component: Component, ports1: Port | Ports | list[Pin] | list[Port] | None = None, ports2: Port | Ports | list[Pin] | list[Port] | None = None, *, config: Annotated[dict[str, object] | None, MirrorAdded] = None, bend: ComponentSpec | None = None, straight: ComponentSpec | None = None, cross_section: CrossSectionSpec | None = None, radius: float | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, separation: float = 3.0, bboxes: Annotated[Sequence[BoundingBox] | None, MirrorTypeDivergence("gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box")] = (), sort_ports: bool = False, layer_label: LayerSpec | None = None, port1: Annotated[Port | None, MirrorAlternative('ports1')] = None, port2: Annotated[Port | None, MirrorAlternative('ports2')] = None, waypoints: Annotated[Coordinates | Sequence[Coordinate] | None, MirrorTypeDivergence("gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point")] = None, steps: Sequence[dict[str, float]] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None, auto_taper: bool = True, check_port_compatibility: Annotated[bool, MirrorAdded] = False) -> Annotated[list[Route], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]")]
```

*Source: [`python/gdsfactory/routing/route_bundle.py:799`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_bundle.py#L799)*

Legacy · gdsfactory9. Route a bundle of port pairs, as `gf.routing.route_bundle`.

`ports1`/`ports2` are two sequences of ports, or (with `ports2=None`)
`ports1` is a sequence of `(start, end)` pairs. The pairs are one
`route_smart` bundle, each materialized through `route_single`. An optical
route whose first or last leg leaves its port more than 0.001 radians off
the port orientation raises `ValueError`; `start_angles` skips the start
check and `end_angles` the end check. Returns the spines.

With `auto_taper` and a `cross_section`, a port on the route's layer whose
width differs from the route's takes a taper first, as in `route_single`.
The bundle is planned between the far ends of the tapers, and the returned
routes start and end there.

Args:
    component: component to add the routes to.
    ports1: starting port or list of starting ports.
    ports2: end port or list of end ports.
    config: [adds] Optional gdsfactory10 route materializer configuration.
    bend: function for the bend. Defaults to euler.
    straight: function for the straight. Defaults to straight.
    cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
    radius: bend radius in um. If None, use a pre-built bend's radius or
        10 um raised to the cross-section's minimum if necessary.
    start_straight_length: minimum straight length in um after the start ports.
    end_straight_length: minimum straight length in um before the end ports.
    separation: edge-to-edge gap between neighbouring routes in um. Their center-to-center pitch is the route width plus this.
    bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
    sort_ports: sort port coordinates.
    layer_label: layer to place length labels on the route.
    port1: [alternative -> ports1] deprecated, use ports1. Single start port for single-port routing.
    port2: [alternative -> ports2] deprecated, use ports2. Single end port for single-port routing.
    waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
    steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
    start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
    end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
    show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
    layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.
    auto_taper: if True, tapers each port to the width of `cross_section`. Without a `cross_section` the route takes the width of its start port and places no taper.
    check_port_compatibility: [adds] if True, raise ValueError when paired ends, after any tapers, differ in width, layer or port_type.

gdsfactory9 Args:
    layer: [alternative -> cross_section] Use `cross_section` instead (layer to use for the route. Requires route_width. Mutually exclusive with cross_section.).
    route_width: [alternative -> cross_section] the route's width is its cross-section's.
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
    port_type: [removed] a route's port type is its cross-section's domain.
    raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    router: [removed] use route_bundle_electrical for the electrical model.
    min_straight_taper: [pending] only meaningful with taper.
    path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.
    sbend: [pending] the bundle planner has no S-bend fallback for ports offset by less than two bend radii.
    taper: [pending] long straights are not widened: the materializer places one straight per leg.

Returns:
    [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`, `port1` → `ports1`, `port2` → `ports2`, `route_width` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port_type` (a route's port type is its cross-section's domain); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **Type divergence (review):** `bboxes` (gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box); `return` (gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]); `waypoints` (gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point)
    - **gdsfactory10 additions:** `check_port_compatibility`, `config`

```gdsf
import gdsfactory as gf

c = gf.Component()
a = c << gf.components.mmi1x2()
b = c << gf.components.mmi1x2()
b.move((60, 20))
b.mirror()
gf.routing.route_bundle(c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]], sort_ports=True)
c.plot()
```

## `gdsfactory.routing.route_bundle.get_min_spacing`

```python
def get_min_spacing(ports1: Ports, ports2: Ports, separation: float = 5.0, radius: float = 5.0, sort_ports: bool = True) -> float
```

*Source: [`python/gdsfactory/routing/route_bundle.py:1419`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_bundle.py#L1419)*

The vertical room a fanout needs, as gdsfactory9's `get_min_spacing`.

Args:
    ports1: first list of ports.
    ports2: second list of ports.
    separation: minimum separation between two straights in um.
    radius: bend radius in um.
    sort_ports: sort the ports according to the axis.

Returns:
    Computed floating-point value.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_bundle import get_min_spacing

a = gf.components.mmi1x2()
get_min_spacing([a.ports["o2"], a.ports["o3"]], [a.ports["o2"], a.ports["o3"]])
```

## `gdsfactory.routing.route_bundle_all_angle.route_bundle_all_angle`

```python
def route_bundle_all_angle(component: ComponentSpec, ports1: list[Port], ports2: list[Port], backbone: Coordinates | None = None, separation: list[float] | float = 3.0, straight: CellAllAngleSpec = 'straight_all_angle', bend: CellAllAngleSpec = 'bend_euler_all_angle', bend_ports: tuple[str, str] = ('o1', 'o2'), straight_ports: tuple[str, str] = ('o1', 'o2'), cross_section: CrossSectionSpec | None = None) -> Annotated[list[PlacedRoute], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute]")]
```

*Source: [`python/gdsfactory/routing/route_bundle_all_angle.py:418`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_bundle_all_angle.py#L418)*

Legacy · gdsfactory9. Route a bundle between non-Manhattan ports.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

A `backbone` is offset into one lane per route, the first leftmost, at a
pitch of the port width plus `separation` (a float, or one per route);
each route bends from its port onto its lane and off it to its end port.
With no `backbone`, gdsfactory10 derives a trunk when all start ports share a
direction and all end ports share one, assigns the lanes in the start
ports' order, and the routes run at `separation` along it — gdsfactory9
routes each pair on its own there and ignores `separation`. Otherwise
(or when the trunk leaves no room for the bends) each pair is routed on
its own, as gdsfactory9's. Returns one spine per route, carrying its
placed references and its polyline length in µm.

Args:
    component: to add the routing.
    ports1: list of start ports to connect.
    ports2: list of end ports to connect.
    backbone: list of points to connect the ports.
    separation: list of spacings.
    straight: function to create straights.
    bend: function to create bends.
    bend_ports: tuple of ports to connect the bends.
    straight_ports: tuple of ports to connect the straights.
    cross_section: cross_section to use. Overrides the cross_section.

Returns:
    [type_divergence: gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute]] Result of type `list[Route]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute])

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
a = c << gf.components.mmi1x2()
b = c << gf.components.mmi1x2()
b.move((80, 30))
b.rotate(150)
gf.routing.route_bundle_all_angle(c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]])
c.plot()
```

## `gdsfactory.routing.route_bundle_electrical`

```python
def route_bundle_electrical(component: Component, ports1: Port | Ports | list[Pin] | list[Port] | None, ports2: Port | Ports | list[Pin] | list[Port] | None = None, *, layer: Annotated[LayerSpec | None, MirrorAlternative('cross_section')] = None, width: Annotated[float | None, MirrorAdded] = None, route_width: float | None = None, cross_section: CrossSectionSpec | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, separation: float = 3.0, sort_ports: bool = False, auto_taper: bool = False, taper: ComponentSpec | None = None, bboxes: Annotated[Sequence[BoundingBox] | None, MirrorTypeDivergence("gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box")] = (), waypoints: Annotated[Coordinates | Sequence[Coordinate] | None, MirrorTypeDivergence("gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point")] = None, steps: Sequence[dict[str, float]] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None, check_port_compatibility: Annotated[bool, MirrorAdded] = False) -> Annotated[list[Route], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]")]
```

*Source: [`python/gdsfactory/routing/route_bundle.py:1159`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_bundle.py#L1159)*

Legacy · gdsfactory9. Route a bundle of electrical port pairs, as `gf.routing.route_bundle_electrical`.

The pairs are one `route_smart` bundle (bend radius 0), each a mitered metal
polygon. `width`/`route_width` is the wire width and `layer` a resolved
`(layer, datatype)` pair; a `cross_section` supplies the layer, and the
width unless `width`/`route_width` overrides it. With
`auto_taper`, a `taper` spec adds a width taper on each port whose width
differs from the profile's.

Args:
    component: component to add the routes to.
    ports1: starting port or list of starting ports.
    ports2: end port or list of end ports.
    layer: [alternative -> cross_section] layer to use for the route. Requires route_width. Mutually exclusive with cross_section.
    width: [adds] Main waveguide or strip width in um.
    route_width: width of the route. If None, defaults to cross_section.width.
    cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
    start_straight_length: minimum straight length in um after the start ports.
    end_straight_length: minimum straight length in um before the end ports.
    separation: edge-to-edge gap between neighbouring routes in um. Their center-to-center pitch is the route width plus this.
    sort_ports: sort port coordinates.
    auto_taper: if True, auto-tapers ports to the cross-section of the route.
    taper: with auto_taper, the taper placed on each port whose width differs from the route's.
    bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
    waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
    steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
    start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
    end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
    layer_label: layer to place length labels on the route.
    show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
    layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.
    check_port_compatibility: [adds] if True, raise ValueError when paired ends, after any tapers, differ in width, layer or port_type.

gdsfactory9 Args:
    auto_taper_taper: [alternative -> taper] Use `taper` instead (deprecated, use layer_transitions instead. When set together with auto_taper=True this taper is used and layer_transitions is ignored.).
    port1: [alternative -> ports1] Use `ports1` instead (deprecated, use ports1. Single start port for single-port routing.).
    port2: [alternative -> ports2] Use `ports2` instead (deprecated, use ports2. Single end port for single-port routing.).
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
    port_type: [removed] a route's port type is its cross-section's domain.
    radius: [removed] gdsfactory10's electrical route is a straight mitered wire with no bend radius.
    raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    router: [removed] route_bundle_electrical is already the electrical model.
    sbend: [removed] a wire with zero bend radius never needs an S-bend fallback.
    straight: [removed] gdsfactory10's electrical route is a mitered polygon — it places no straight cells.
    path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.

Returns:
    [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

!!! note "Argument dispositions"
    - **Alternative:** `auto_taper_taper` → `taper`, `layer` → `cross_section`, `port1` → `ports1`, `port2` → `ports2`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `bend` (gdsfactory10's electrical route is a mitered polygon — it places no bend cells); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `min_straight_taper` (gdsfactory10's electrical route is one polygon: it has no long straights to taper); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port_type` (a route's port type is its cross-section's domain); `radius` (gdsfactory10's electrical route is a straight mitered wire with no bend radius); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (route_bundle_electrical is already the electrical model); `sbend` (a wire with zero bend radius never needs an S-bend fallback); `straight` (gdsfactory10's electrical route is a mitered polygon — it places no straight cells)
    - **Pending:** `path_length_matching_config`
    - **Type divergence (review):** `bboxes` (gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box); `return` (gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]); `waypoints` (gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point)
    - **gdsfactory10 additions:** `check_port_compatibility`, `width`

```gdsf
import gdsfactory as gf

c = gf.Component()
p1 = c << gf.components.pad_array(columns=2)
p2 = c << gf.components.pad_array(columns=2)
p2.move((0, 250))
gf.routing.route_bundle_electrical(c, [p1.ports["e11"], p1.ports["e12"]], [p2.ports["e11"], p2.ports["e12"]], width=10, layer=(49, 0))
c.plot()
```

## `gdsfactory.routing.route_dubins.dubins_path`

```python
def dubins_path(start: tuple[float, float, float], end: tuple[float, float, float], cross_section: CrossSectionSpec, radius: float | None = None) -> list[tuple[str, float, float]]
```

*Source: [`python/gdsfactory/routing/route_dubins.py:84`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_dubins.py#L84)*

Legacy · gdsfactory9. The Dubins path between two points.

Args:
    start: Start.
    end: End.
    cross_section: Cross-section specification.
    radius: Bend radius in um.

Returns:
    Result of type `list[tuple[str, float, float]]`.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `radius`

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_dubins import dubins_path

sol = dubins_path((0.0, 0.0, 0.0), (30.0, 20.0, 0.0), gf.cross_section.strip())
len(sol)
```

## `gdsfactory.routing.route_dubins.dubins_path_length`

```python
def dubins_path_length(start: tuple[float, float, float], end: tuple[float, float, float], xs: CrossSectionSpec) -> float
```

*Source: [`python/gdsfactory/routing/route_dubins.py:31`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_dubins.py#L31)*

Legacy · gdsfactory9. The length of a Dubins path.

Args:
    start: Start.
    end: End.
    xs: Cross-section object.

Returns:
    Computed floating-point value.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_dubins import dubins_path_length

round(float(dubins_path_length((0.0, 0.0, 0.0), (30.0, 20.0, 0.0), gf.cross_section.strip())), 2)
```

## `gdsfactory.routing.route_dubins.place_dubins_path`

```python
def place_dubins_path(component: Component, xs: CrossSectionSpec, port1: Port, solution: list[tuple[str, float, float]]) -> Annotated[list[Instance], MirrorTypeDivergence("gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance]")]
```

*Source: [`python/gdsfactory/routing/route_dubins.py:120`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_dubins.py#L120)*

Legacy · gdsfactory9. Place the Dubins path's bends and straights.

Re-modeled: the bend/straight cells come from the project's store, and the
references are returned (gdsfactory10 has no kfactory `VInstance`).

Args:
    component: component to add the route to.
    xs: cross-section.
    port1: input port.
    solution: Dubins path solution.

Returns:
    [type_divergence: gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance]] Result of type `list[Instance]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance])

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_dubins import dubins_path, place_dubins_path

c = gf.Component()
s1 = c << gf.components.straight(length=5)
xs = gf.cross_section.strip()
sol = dubins_path((s1.ports["o2"].x, s1.ports["o2"].y, 0.0), (35.0, 20.0, 0.0), xs)
place_dubins_path(c, xs, s1.ports["o2"], sol)
c.plot()
```

## `gdsfactory.routing.route_dubins.route_dubins`

```python
def route_dubins(component: Component, port1: Port, port2: Port, cross_section: CrossSectionSpec, radius: float | None = None) -> Annotated[PlacedRoute, MirrorTypeDivergence("gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute")]
```

*Source: [`python/gdsfactory/routing/route_dubins.py:193`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_dubins.py#L193)*

Legacy · gdsfactory9. Route between two ports using Dubins paths.

Re-modeled: returns the placed references (gdsfactory10 has no kfactory all-angle
route type); the bend/straight cells come from the project's store.

Args:
    component: component to add the route to.
    port1: input port.
    port2: output port.
    cross_section: cross-section.
    radius: Bend radius in um.

Returns:
    [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute] Result of type `Route`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute)
    - **gdsfactory10 additions:** `radius`

```gdsf
import gdsfactory as gf
from gdsfactory.routing.route_dubins import route_dubins

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((40, 25))
route_dubins(c, s1.ports["o2"], s2.ports["o1"], gf.cross_section.strip())
c.plot()
```

## `gdsfactory.routing.route_fiber_array`

```python
def route_fiber_array(component: Component, component_to_route: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], pitch: float = 127.0, grating_coupler: ComponentSpecOrList = 'grating_coupler_te', bend: ComponentSpec = 'bend_euler', straight: ComponentSpec = 'straight', fanout_length: float | None = None, max_y0_optical: None = None, with_loopback: bool = True, with_loopback_inside: bool = True, straight_separation: float = 6.0, straight_to_grating_spacing: float = 5.0, nb_optical_ports_lines: int = 1, force_manhattan: bool = False, excluded_ports: list[str] | None = None, grating_indices: list[int] | None = None, gc_port_name: str = 'o1', gc_port_name_fiber: str = 'o2', gc_rotation: int = -90, x_grating_offset: float = 0.0, port_names: Strs | None = None, select_ports: PortsFactory | None = None, radius: float | None = None, radius_loopback: float | None = None, cross_section: CrossSectionSpec | None = None, port_type: str = 'optical', route_width: float | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, auto_taper: bool = True, waypoints: Coordinates | None = None, steps: Sequence[Step] | None = None, bboxes: BoundingBoxes | None = None, avoid_component_bbox: bool = True, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None) -> Component
```

*Source: [`python/gdsfactory/routing/route_fiber_array.py:193`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_fiber_array.py#L193)*

Legacy · gdsfactory9. Place and route a fiber array below `component_to_route`.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Returns `component` with the grating couplers placed, the routes drawn and the
fiber-side ports added. Each grating or pad takes the name of the device
port it connects to. Ports follow the selected device order after
exclusions, even when the bundle reorders the connections.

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

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well); `port2` (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **Type divergence (review):** `component_to_route` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
gf.routing.route_fiber_array(c, gf.components.straight(length=20))
c.plot()
```

## `gdsfactory.routing.route_ports_to_side`

```python
def route_ports_to_side(component: Component, cross_section: CrossSectionSpec, ports: Ports | None = None, side: Literal['north', 'east', 'south', 'west'] = 'north', x: float | None | Literal['east', 'west'] = None, y: float | None | Literal['north', 'south'] = None, separation: Annotated[float, MirrorAdded] = 10.0, radius: Annotated[float, MirrorAdded] = 10.0, extension_length: Annotated[float, MirrorAdded] = 0.0, extend_bottom: Annotated[float, MirrorAdded] = 0.0, extend_top: Annotated[float, MirrorAdded] = 0.0, extend_left: Annotated[float, MirrorAdded] = 0.0, extend_right: Annotated[float, MirrorAdded] = 0.0, y0_bottom: Annotated[float | None, MirrorAdded] = None, y0_top: Annotated[float | None, MirrorAdded] = None, x0_left: Annotated[float | None, MirrorAdded] = None, x0_right: Annotated[float | None, MirrorAdded] = None, backward_port_side_split_index: Annotated[int, MirrorAdded] = 0, start_straight_length: Annotated[float, MirrorAdded] = 0.01, dx_start: Annotated[float | None, MirrorAdded] = None, dy_start: Annotated[float | None, MirrorAdded] = None, bend: Annotated[ComponentSpec | None, MirrorAdded] = None, straight: Annotated[ComponentSpec | None, MirrorAdded] = None, end_straight_length: Annotated[float, MirrorAdded] = 0.0, bboxes: Annotated[tuple[float, ...], MirrorAdded] = (), sort_ports: Annotated[bool, MirrorAdded] = False, config: Annotated[dict[str, object] | None, MirrorAdded] = None, waypoints: Coordinates | None = None, steps: Sequence[dict[str, float]] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None, auto_taper: bool = True) -> Annotated[tuple[list[PlacedRoute], NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]]")]
```

*Source: [`python/gdsfactory/routing/route_ports_to_side.py:70`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_ports_to_side.py#L70)*

Legacy · gdsfactory9. Route ports to a given side.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Returns the spines and the new ports as an `(N, 3)` `float64` array of
`(x, y, angle)` anchors (gdsfactory10 ports are read-only). `side` is one of
`"north"`, `"south"`, `"east"`, `"west"`.

Args:
    component: component to route.
    cross_section: cross_section to use for routing.
    ports: ports to route to a side.
    side: 'north', 'south', 'east' or 'west'.
    x: position to route ports for east/west. None, uses most east/west value.
    y: position to route ports for south/north. None, uses most north/south value.
    separation: [adds] in um. extend_bottom/extend_top for east/west routing. extend_left, extend_right for south/north routing.
    radius: [adds] in um.
    extension_length: [adds] Extension length.
    extend_bottom: [adds] Extend bottom.
    extend_top: [adds] Extend top.
    extend_left: [adds] Extend left.
    extend_right: [adds] Extend right.
    y0_bottom: [adds] Y0 bottom.
    y0_top: [adds] Y0 top.
    x0_left: [adds] X0 left.
    x0_right: [adds] X0 right.
    backward_port_side_split_index: [adds] Backward port side split index.
    start_straight_length: [adds] Start straight length.
    dx_start: [adds] Dx start.
    dy_start: [adds] Dy start.
    bend: [adds] Bend.
    straight: [adds] Straight.
    end_straight_length: [adds] End straight length.
    bboxes: [adds] Bboxes.
    sort_ports: [adds] Sort ports.
    config: [adds] Optional gdsfactory10 route materializer configuration.
    waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
    steps: passed to each port's `route_bundle` call; relative to that port.
    start_angles: passed to each port's `route_bundle` call.
    end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
    layer_label: passed to each port's `route_bundle` call: labels each route with its length.
    show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
    layer_marker: passed to each port's `route_bundle` call.
    auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

gdsfactory9 Args:
    layer: [alternative -> cross_section] the route's layer is its cross-section's.
    route_width: [alternative -> cross_section] the route's width is its cross-section's.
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
    port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
    port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
    port_type: [removed] a route's port type is its cross-section's domain.
    raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    router: [removed] use route_bundle_electrical for the electrical model.
    min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
    path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
    sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
    taper: [pending] as `route_bundle`: long straights are not widened yet.

Returns:
    [type_divergence: gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`, `route_width` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well); `port2` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well); `port_type` (a route's port type is its cross-section's domain); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **Type divergence (review):** `return` (gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]])
    - **gdsfactory10 additions:** `backward_port_side_split_index`, `bboxes`, `bend`, `config`, `dx_start`, `dy_start`, `end_straight_length`, `extend_bottom`, `extend_left`, `extend_right`, `extend_top`, `extension_length`, `radius`, `separation`, `sort_ports`, `start_straight_length`, `straight`, `x0_left`, `x0_right`, `y0_bottom`, `y0_top`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
ref = c << gf.components.mmi1x2()
gf.routing.route_ports_to_side(c, gf.cross_section.strip(), ports=list(ref.ports), side="north")
c.plot()
```

## `gdsfactory.routing.route_ports_to_x`

```python
def route_ports_to_x(component: Component, ports: Ports, cross_section: CrossSectionSpec, x: float | Literal['east', 'west'] = 'east', separation: float = 10.0, radius: float = 10.0, extend_bottom: float = 0.0, extend_top: float = 0.0, extension_length: float = 0.0, y0_bottom: float | None = None, y0_top: float | None = None, backward_port_side_split_index: int = 0, start_straight_length: float = 0.01, dx_start: float | None = None, dy_start: float | None = None, side: Literal['east', 'west'] = 'east', bend: Annotated[ComponentSpec | None, MirrorAdded] = None, straight: Annotated[ComponentSpec | None, MirrorAdded] = None, end_straight_length: Annotated[float, MirrorAdded] = 0.0, bboxes: Annotated[tuple[float, ...], MirrorAdded] = (), sort_ports: Annotated[bool, MirrorAdded] = False, config: Annotated[dict[str, object] | None, MirrorAdded] = None, waypoints: Coordinates | None = None, steps: Sequence[dict[str, float]] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None, auto_taper: bool = True) -> Annotated[tuple[list[PlacedRoute], NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]")]
```

*Source: [`python/gdsfactory/routing/route_ports_to_side.py:322`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_ports_to_side.py#L322)*

Legacy · gdsfactory9. Route ports to a vertical side.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Args:
    component: component to route.
    ports: reasonably well behaved list of ports. ports facing north ports are norther than any other ports ports facing south ports are souther ... ports facing west ports are the wester ... ports facing east ports are the easter ...
    cross_section: cross_section to use for routing.
    x: float or string. if float: x coordinate to which the ports will be routed if string: "east" -> route to east if string: "west" -> route to west.
    separation: in um.
    radius: in um.
    extend_bottom: in um.
    extend_top: in um.
    extension_length: in um.
    y0_bottom: in um.
    y0_top: in um.
    backward_port_side_split_index: integer represents and index in the list of backwards ports (bottom to top) all ports with an index strictly lower or equal are routed bottom all ports with an index larger or equal are routed top.
    start_straight_length: in um.
    dx_start: override minimum starting x distance.
    dy_start: override minimum starting y distance.
    side: "east" or "west".
    bend: [adds] Bend.
    straight: [adds] Straight.
    end_straight_length: [adds] End straight length.
    bboxes: [adds] Bboxes.
    sort_ports: [adds] Sort ports.
    config: [adds] Optional gdsfactory10 route materializer configuration.
    waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
    steps: passed to each port's `route_bundle` call; relative to that port.
    start_angles: passed to each port's `route_bundle` call.
    end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
    layer_label: passed to each port's `route_bundle` call: labels each route with its length.
    show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
    layer_marker: passed to each port's `route_bundle` call.
    auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

gdsfactory9 Args:
    layer: [alternative -> cross_section] the route's layer is its cross-section's.
    route_width: [alternative -> cross_section] the route's width is its cross-section's.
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
    port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
    port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
    port_type: [removed] a route's port type is its cross-section's domain.
    raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    router: [removed] use route_bundle_electrical for the electrical model.
    min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
    path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
    sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
    taper: [pending] as `route_bundle`: long straights are not widened yet.

Returns:
    [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`, `route_width` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well); `port2` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well); `port_type` (a route's port type is its cross-section's domain); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **Type divergence (review):** `return` (gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute])
    - **gdsfactory10 additions:** `bboxes`, `bend`, `config`, `end_straight_length`, `sort_ports`, `straight`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
ref = c << gf.components.mmi1x2()
gf.routing.route_ports_to_x(c, list(ref.ports), gf.cross_section.strip(), x="east")
c.plot()
```

## `gdsfactory.routing.route_ports_to_y`

```python
def route_ports_to_y(component: Component, ports: Ports, cross_section: CrossSectionSpec, y: float | Literal['north', 'south'] = 'north', separation: float = 10.0, radius: float = 10.0, x0_left: float | None = None, x0_right: float | None = None, extension_length: float = 0.0, extend_left: float = 0.0, extend_right: float = 0.0, backward_port_side_split_index: int = 0, start_straight_length: float = 0.01, dx_start: float | None = None, dy_start: float | None = None, side: Literal['north', 'south'] = 'north', bend: Annotated[ComponentSpec | None, MirrorAdded] = None, straight: Annotated[ComponentSpec | None, MirrorAdded] = None, end_straight_length: Annotated[float, MirrorAdded] = 0.0, bboxes: Annotated[tuple[float, ...], MirrorAdded] = (), sort_ports: Annotated[bool, MirrorAdded] = False, config: Annotated[dict[str, object] | None, MirrorAdded] = None, waypoints: Coordinates | None = None, steps: Sequence[dict[str, float]] | None = None, start_angles: float | Sequence[float] | None = None, end_angles: float | Sequence[float] | None = None, layer_label: LayerSpec | None = None, show_waypoints: bool = False, layer_marker: LayerSpec | None = None, auto_taper: bool = True) -> Annotated[tuple[list[PlacedRoute], NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]")]
```

*Source: [`python/gdsfactory/routing/route_ports_to_side.py:592`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_ports_to_side.py#L592)*

Legacy · gdsfactory9. Route ports to a horizontal side.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Args:
    component: component to route.
    ports: reasonably well behaved list of ports. ports facing north ports are norther than any other ports ports facing south ports are souther ... ports facing west ports are the wester ... ports facing east ports are the easter ...
    cross_section: cross_section to use for routing.
    y: float or string. if float: y coordinate to which the ports will be routed if string: "north" -> route to north if string: "south" -> route to south.
    separation: in um.
    radius: in um.
    x0_left: in um.
    x0_right: in um.
    extension_length: in um.
    extend_left: in um.
    extend_right: in um.
    backward_port_side_split_index: integer this integer represents and index in the list of backwards ports (sorted from left to right) all ports with an index strictly larger are routed right all ports with an index lower or equal are routed left.
    start_straight_length: in um.
    dx_start: override minimum starting x distance.
    dy_start: override minimum starting y distance.
    side: "north" or "south".
    bend: [adds] Bend.
    straight: [adds] Straight.
    end_straight_length: [adds] End straight length.
    bboxes: [adds] Bboxes.
    sort_ports: [adds] Sort ports.
    config: [adds] Optional gdsfactory10 route materializer configuration.
    waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
    steps: passed to each port's `route_bundle` call; relative to that port.
    start_angles: passed to each port's `route_bundle` call.
    end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
    layer_label: passed to each port's `route_bundle` call: labels each route with its length.
    show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
    layer_marker: passed to each port's `route_bundle` call.
    auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

gdsfactory9 Args:
    layer: [alternative -> cross_section] the route's layer is its cross-section's.
    route_width: [alternative -> cross_section] the route's width is its cross-section's.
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
    port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
    port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
    port_type: [removed] a route's port type is its cross-section's domain.
    raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    router: [removed] use route_bundle_electrical for the electrical model.
    min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
    path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
    sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
    taper: [pending] as `route_bundle`: long straights are not widened yet.

Returns:
    [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`, `route_width` → `cross_section`
    - **Removed:** `allow_layer_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce layer matching); `allow_type_mismatch` (a route's port type is its cross-section's domain); `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `auto_taper_taper` (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model); `collision_check_layers` (gdsfactory10 routes do not collision-check); `constraints` (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to); `layer_transitions` (gdsfactory10 has no layer-transition model); `name` (only names kfactory constraints, which gdsfactory10 does not have); `on_collision` (gdsfactory10 routes do not collision-check); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port1` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well); `port2` (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well); `port_type` (a route's port type is its cross-section's domain); `raise_on_error` (gdsfactory10 routes place or raise — there is no error policy); `router` (use route_bundle_electrical for the electrical model)
    - **Pending:** `min_straight_taper`, `path_length_matching_config`, `sbend`, `taper`
    - **Type divergence (review):** `return` (gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute])
    - **gdsfactory10 additions:** `bboxes`, `bend`, `config`, `end_straight_length`, `sort_ports`, `straight`

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
ref = c << gf.components.mmi1x2()
gf.routing.route_ports_to_y(c, list(ref.ports), gf.cross_section.strip(), y="north")
c.plot()
```

## `gdsfactory.routing.route_quad`

```python
def route_quad(component: Component, port1: Port, port2: Port, width1: float | None = None, width2: float | None = None, layer: LayerSpec = (1, 0)) -> None
```

*Source: [`python/gdsfactory/routing/route_quad.py:60`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_quad.py#L60)*

Legacy · gdsfactory9. Draw a quadrilateral between two ports.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

`layer` is a resolved `(layer, datatype)` pair. Widths default to the ports'
cross-section widths.

Args:
    component: Component to add the route to.
    port1: Port to start route. port2 : Port objects to end route.
    port2: End port.
    width1: Width of quadrilateral at ports. If None, uses port widths.
    width2: Width of quadrilateral at ports. If None, uses port widths.
    layer: Layer to put the route on.

gdsfactory9 Args:
    manhattan_target_step: [removed] gdsfactory9's has no effect: both of its branches add the same four-vertex polygon.

Returns:
    None.

!!! note "Argument dispositions"
    - **Removed:** `manhattan_target_step` (gdsfactory9's has no effect: both of its branches add the same four-vertex polygon)

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
p1 = c << gf.components.pad()
p2 = c << gf.components.pad()
p2.move((200, 120))
gf.routing.route_quad(c, p1.ports["e3"], p2.ports["e1"], layer=(49, 0))
c.plot()
```

## `gdsfactory.routing.route_sharp.route_sharp`

```python
def route_sharp(component: Component, port1: Port, port2: Port, width: float | None = None, path_type: str = 'manhattan', manual_path: Path | None = None, layer: LayerSpec | None = None, cross_section: CrossSectionSpec | None = None, port_names: tuple[str, str] = ('o1', 'o2'), length1: float | None = None, left1: float | None = None, length2: float | None = None) -> None
```

*Source: [`python/gdsfactory/routing/route_sharp.py:54`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_sharp.py#L54)*

Legacy · gdsfactory9. Add a sharp route between two ports.

Args:
    component: Component to add the route to.
    port1: start port.
    port2: end port.
    width: None, int, float, array-like[2], or CrossSection. If None, the route linearly tapers between the widths the ports If set to a single number (e.g. `width=1.7`): makes a fixed-width route If set to a 2-element array (e.g. `width=[1.8,2.5]`): makes a route whose width varies linearly from width[0] to width[1] If set to a CrossSection: uses the CrossSection parameters for the route. path_type : {'manhattan', 'L', 'U', 'J', 'C', 'V', 'Z', 'straight', 'manual'}.
    path_type: Path type.
    manual_path: array-like[N][2] or Path Waypoint for manual route.
    layer: Layer to put route on.
    cross_section: CrossSection to use for the route.
    port_names: Tuple of port names for the start and end of the route.
    length1: first segment length of a C, J, U or Z path (that path's default if None).
    left1: second segment length of a C path (its default if None).
    length2: last segment length of a C, J or Z path (that path's default if None). Method of waypoint path creation. Should be one of: - manhattan: automatic manhattan routing (see path_manhattan() ). - L: L-shaped path for orthogonal ports that can be directly connected. - U: U-shaped path for parallel or facing ports. - J: J-shaped path for orthogonal ports that cannot be directly connected. - C: C-shaped path for ports that face away from each other. - Z: Z-shaped path with three segments for ports at any angles. - V: V-shaped path with two segments for ports at any angles. - straight: straight path for ports that face each other. - manual: use an explicit waypoint path provided in manual_path.

Returns:
    None.

```gdsf
import gdsfactory as gf

c = gf.Component()
c1 = c << gf.components.pad()
c2 = c << gf.components.pad()

c2.movex(400)
c2.movey(-200)

gf.routing.route_sharp(c, c1.ports["e4"], c2.ports["e1"], path_type="L")
c.plot()
```

## `gdsfactory.routing.route_single`

```python
def route_single(component: Component, port1: Port, port2: Port, *, config: Annotated[dict[str, object] | None, MirrorAdded] = None, bend: ComponentSpec | None = None, straight: ComponentSpec | None = None, cross_section: CrossSectionSpec | None = None, radius: float | None = None, start_straight_length: float = 0.0, end_straight_length: float = 0.0, waypoints: WayPoints | None = None, steps: Sequence[dict[str, float]] | None = None, auto_taper: bool = True) -> Annotated[PlacedRoute, MirrorTypeDivergence("gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute")]
```

*Source: [`python/gdsfactory/routing/route_single.py:562`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_single.py#L562)*

Legacy · gdsfactory9. Place one bends-and-straights route between two ports, as `gf.routing.route_single`.

The Manhattan backbone uses the bend's ordered port distances, retaining
kfactory's `place_manhattan` for equal arms. It is materialized with the
same passes as `gdsfactory.route`. With no `config`, a `BendsAndStraights` is built from `bend`,
`straight`, `cross_section` and `radius` (at least the profile minimum by default); a
`None` bend/straight resolves to `bend_euler`/`straight`. When `waypoints`
is given it is the polyline itself (as gdsfactory9's `waypoints`), not an
interior hint; `steps` are lowered to the interior of that polyline, as
gdsfactory9's. With `auto_taper` and a `cross_section`, a port whose width
differs from the route's takes a taper first (`add_auto_tapers`), and the
route starts at the taper's far end. An optical route whose first or last
leg leaves its port more than 0.001 radians off the port orientation raises
`ValueError`. Returns the spine.

Args:
    component: to place the route into.
    port1: start port.
    port2: end port.
    config: [adds] Optional gdsfactory10 route materializer configuration.
    bend: bend spec.
    straight: straight spec.
    cross_section: spec.
    radius: bend radius in um. If None, use a pre-built bend's radius or
        10 um raised to the cross-section's minimum if necessary.
    start_straight_length: length of starting straight.
    end_straight_length: length of end straight.
    waypoints: optional list of points to pass through.
    steps: optional list of steps, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
    auto_taper: add auto tapers.

gdsfactory9 Args:
    layer: [alternative -> cross_section] Use `cross_section` instead (layer spec.).
    allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
    layer_transitions: [removed] gdsfactory10 has no layer-transition model.
    on_collision: [removed] gdsfactory10 routes do not collision-check.
    on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
    on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
    port_type: [removed] a route's port type is its cross-section's domain.
    route_width: [removed] the route width comes from the cross-section.

Returns:
    [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute] Result of type `Route`.

!!! note "Argument dispositions"
    - **Alternative:** `layer` → `cross_section`
    - **Removed:** `allow_width_mismatch` (gdsfactory10 pairs ports by geometry — it does not enforce width matching); `layer_transitions` (gdsfactory10 has no layer-transition model); `on_collision` (gdsfactory10 routes do not collision-check); `on_error` (gdsfactory10 routes place or raise — there is no error policy); `on_placer_error` (gdsfactory10 routes place or raise — there is no placer callback); `port_type` (a route's port type is its cross-section's domain); `route_width` (the route width comes from the cross-section)
    - **Type divergence (review):** `return` (gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute)
    - **gdsfactory10 additions:** `config`

```gdsf
import gdsfactory as gf

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((40, 20))
gf.routing.route_single(c, s1.ports["o2"], s2.ports["o1"])
c.plot()
```

## `gdsfactory.routing.route_single_electrical`

```python
def route_single_electrical(component: Component, port1: Port, port2: Port, *, layer: LayerSpec | None = None, width: float | None = None, cross_section: CrossSectionSpec | None = None, start_straight_length: float | None = 0.0, end_straight_length: float | None = 0.0, radius: Annotated[float, MirrorAdded] = 0.0) -> PlacedRoute
```

*Source: [`python/gdsfactory/routing/route_single.py:757`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_single.py#L757)*

Legacy · gdsfactory9. Place one metal route between two ports, as `gf.routing.route_single_electrical`.

A mitered polygon swept along the backbone, matching
kfactory's `place_single_wire`: the profile is a rect of `width` on `layer`.
The first designated core of `cross_section` supplies `layer` and `width` when they are
not given, and `cross_section` then defaults to "metal_routing"; `layer` is a
resolved `(layer, datatype)` pair. Returns the routed `Spine`.

Args:
    component: The cell to place the route in.
    port1: The first port.
    port2: The second port.
    layer: The layer of the route.
    width: The width of the route.
    cross_section: The cross section of the route.
    start_straight_length: The length of the straight at the start of the route.
    end_straight_length: The length of the straight at the end of the route.
    radius: [adds] Bend radius in um.

Returns:
    Result of type `Route`.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `radius`

```gdsf
import gdsfactory as gf

c = gf.Component()
p1 = c << gf.components.pad()
p2 = c << gf.components.pad()
p2.move((200, 150))
gf.routing.route_single_electrical(c, p1.ports["e3"], p2.ports["e1"], width=10, layer=(49, 0))
c.plot()
```

## `gdsfactory.routing.route_single_sbend.route_bundle_sbend`

```python
def route_bundle_sbend(component: Component, port1: Port, port2: Port, bend_s: ComponentSpec = 'bend_s', cross_section: CrossSectionSpec = 'strip', allow_layer_mismatch: bool = False, allow_width_mismatch: bool = False, start_straight_length: float = 0.0, end_straight_length: float = 0.0) -> Annotated[Instance, MirrorTypeDivergence("gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference")]
```

*Source: [`python/gdsfactory/routing/route_single_sbend.py:51`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_single_sbend.py#L51)*

Legacy · gdsfactory9. Connect two ports with an S-bend.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

Re-modeled: `bend_s`/`straight` come from the project's store.

Args:
    component: to add the route to.
    port1: start port.
    port2: end port.
    bend_s: Sbend component.
    cross_section: cross_section.
    allow_layer_mismatch: allow layer mismatch.
    allow_width_mismatch: allow width mismatch.
    start_straight_length: length of the straight at the start of the route.
    end_straight_length: length of the straight at the end of the route.

Returns:
    [type_divergence: gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference] Result of type `Instance`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns Instance instead of gdsfactory9's ComponentReference)

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
s1 = c << gf.components.straight(length=5)
s2 = c << gf.components.straight(length=5)
s2.move((30, 10))
gf.routing.route_bundle_sbend(c, [s1.ports["o2"]], [s2.ports["o1"]])
c.plot()
```

## `gdsfactory.routing.route_south.route_south`

```python
def route_south(component: Component, component_to_route: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], optical_routing_type: int = 1, excluded_ports: Sequence[str] | None = None, straight_separation: float = 4.0, io_gratings_lines: Annotated[list[list[Instance]] | None, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")] = None, gc_port_name: str = 'o1', bend: ComponentSpec | None = None, straight: ComponentSpec = 'straight', select_ports: SelectPorts | None = None, port_names: Strs | None = None, cross_section: CrossSectionSpec = 'strip', start_straight_length: float = 0.5, port_type: str | None = None, allow_width_mismatch: bool = False, auto_taper: bool = True) -> Annotated[list[PlacedRoute], MirrorTypeDivergence("gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]")]
```

*Source: [`python/gdsfactory/routing/route_south.py:40`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/route_south.py#L40)*

Legacy · gdsfactory9. Route a component's ports to the south.

For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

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

!!! note "Argument dispositions"
    - **Type divergence (review):** `component_to_route` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference); `io_gratings_lines` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference); `return` (gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute])

```gdsf
# Legacy · gdsfactory9
import gdsfactory as gf

c = gf.Component()
ref = c << gf.components.mmi1x2()
gf.routing.route_south(c, ref)
c.plot()
```

## `gdsfactory.routing.sort_ports.get_port_x`

```python
def get_port_x(port: Port) -> float
```

*Source: [`python/gdsfactory/routing/sort_ports.py:19`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/sort_ports.py#L19)*

A port's center x, as gdsfactory9's.

Args:
    port: Port to inspect or transform.

Returns:
    Computed floating-point value.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.sort_ports import get_port_x

get_port_x(gf.components.straight(length=10).ports["o2"])
```

## `gdsfactory.routing.sort_ports.get_port_y`

```python
def get_port_y(port: Port) -> float
```

*Source: [`python/gdsfactory/routing/sort_ports.py:40`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/sort_ports.py#L40)*

A port's center y, as gdsfactory9's.

Args:
    port: Port to inspect or transform.

Returns:
    Computed floating-point value.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.sort_ports import get_port_y

get_port_y(gf.components.straight(length=10).ports["o2"])
```

## `gdsfactory.routing.sort_ports.sort_ports`

```python
def sort_ports(ports1: Ports, ports2: Ports, enforce_port_ordering: bool) -> tuple[list[Port], list[Port]]
```

*Source: [`python/gdsfactory/routing/sort_ports.py:114`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/sort_ports.py#L114)*

Two sorted port lists, as `gf.routing.sort_ports.sort_ports`.

With `enforce_port_ordering`, only `ports2` is reordered to match `ports1`;
otherwise the two lists sort independently.

Args:
    ports1: the starting ports.
    ports2: the ending ports.
    enforce_port_ordering: if True, only ports2 will be sorted in accordance with ports1. If False, the two lists will be sorted independently.

Returns:
    Result of type `tuple[list[Port], list[Port]]`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.sort_ports import sort_ports

a = gf.components.mmi1x2()
p1, p2 = sort_ports([a.ports["o3"], a.ports["o2"]], [a.ports["o2"], a.ports["o3"]], enforce_port_ordering=False)
([p.name for p in p1], [p.name for p in p2])
```

## `gdsfactory.routing.sort_ports.sort_ports_x`

```python
def sort_ports_x(ports: Ports) -> list[Port]
```

*Source: [`python/gdsfactory/routing/sort_ports.py:61`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/sort_ports.py#L61)*

Ports sorted west-to-east by center x, as gdsfactory9's.

Args:
    ports: Ports to process.

Returns:
    Result of type `list[Port]`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.sort_ports import sort_ports_x

[p.name for p in sort_ports_x(gf.components.mmi1x2().ports)]
```

## `gdsfactory.routing.sort_ports.sort_ports_y`

```python
def sort_ports_y(ports: Ports) -> list[Port]
```

*Source: [`python/gdsfactory/routing/sort_ports.py:82`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/sort_ports.py#L82)*

Ports sorted south-to-north by center y, as gdsfactory9's.

Args:
    ports: Ports to process.

Returns:
    Result of type `list[Port]`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.sort_ports import sort_ports_y

[p.name for p in sort_ports_y(gf.components.mmi1x2().ports)]
```

## `gdsfactory.routing.utils.check_ports_have_equal_spacing`

```python
def check_ports_have_equal_spacing(list_ports: Sequence[Port]) -> float
```

*Source: [`python/gdsfactory/routing/utils.py:35`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/utils.py#L35)*

The port separation, raising unless it is constant, as gdsfactory9's.

Args:
    list_ports: List ports.

Returns:
    Computed floating-point value.

```gdsf
import gdsfactory as gf
from gdsfactory.port import port_array
from gdsfactory.routing.utils import check_ports_have_equal_spacing

ports = port_array(n=3, pitch=(0.0, 5.0), cross_section=gf.cross_section.strip())
check_ports_have_equal_spacing(ports)
```

## `gdsfactory.routing.utils.direction_ports_from_list_ports`

```python
def direction_ports_from_list_ports(optical_ports: Sequence[Port]) -> dict[str, list[Port]]
```

*Source: [`python/gdsfactory/routing/utils.py:73`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/utils.py#L73)*

Ports grouped E/N/W/S, each sorted like gdsfactory9's.

Args:
    optical_ports: Optical ports.

Returns:
    Result of type `dict[str, list[Port]]`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.utils import direction_ports_from_list_ports

grouped = direction_ports_from_list_ports(list(gf.components.mmi1x2().ports))
{k: [p.name for p in v] for k, v in grouped.items() if v}
```

## `gdsfactory.routing.utils.get_default_bend`

```python
def get_default_bend(port_type: str, cross_section: CrossSection) -> str
```

*Source: [`python/gdsfactory/routing/utils.py:114`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/utils.py#L114)*

The default bend for a Manhattan route, as gdsfactory9's.

Re-modeled: the caller passes the cross-section's `domain`; an electrical route gets a square corner, a multi-band
cross-section the sections corner.

Args:
    port_type: Port type string.
    cross_section: Cross-section specification.

Returns:
    Formatted string result.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.utils import get_default_bend

get_default_bend("optical", gf.cross_section.strip())
```

## `gdsfactory.routing.utils.get_list_ports_angle`

```python
def get_list_ports_angle(list_ports: Sequence[Port]) -> float | None
```

*Source: [`python/gdsfactory/routing/utils.py:141`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/utils.py#L141)*

The shared orientation of a list of ports, as gdsfactory9's.

Args:
    list_ports: List ports.

Returns:
    Result of type `float | None`.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.utils import get_list_ports_angle

a = gf.components.mmi1x2()
get_list_ports_angle([a.ports["o2"], a.ports["o3"]])
```

## `gdsfactory.routing.utils.validate_bend90`

```python
def validate_bend90(bend90: ComponentSpec, port_type: str, default_bend: str) -> None
```

*Source: [`python/gdsfactory/routing/utils.py:167`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/utils.py#L167)*

Raise unless a bend can be placed on a route, as gdsfactory9's.

A bend must have exactly two ports carrying `port_type`, a domain or a
legacy type (an unspecified port, or an unspecified `port_type`, matches
any); the error suggests a different bend unless the caller already
asked for the default one (the `function_name` is the leaf the
name is compared by).

Args:
    bend90: Bend90.
    port_type: Port type string.
    default_bend: Default bend.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.utils import validate_bend90

validate_bend90(gf.components.bend_euler(), "optical", "bend_euler")
```

## `gdsfactory.routing.validation.is_invalid_bundle_topology`

```python
def is_invalid_bundle_topology(ports1: list[Port], ports2: list[Port]) -> bool
```

*Source: [`python/gdsfactory/routing/validation.py:59`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/validation.py#L59)*

Whether a bundle is topologically unroutable without crossings, as gdsfactory9's.

Args:
    ports1: the starting ports of the bundle.
    ports2: the ending ports of the bundle.

Returns:
    True if the bundle is unroutable. False otherwise.

```gdsf
import gdsfactory as gf
from gdsfactory.routing.validation import is_invalid_bundle_topology

c = gf.Component()
a = c << gf.components.mmi1x2()
b = c << gf.components.mmi1x2()
b.move((40, 0))
b.mirror()
is_invalid_bundle_topology([a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]])
```

## `gdsfactory.routing.validation.make_error_traces`

```python
def make_error_traces(component: Component, ports1: list[Port], ports2: list[Port], message: str) -> None
```

*Source: [`python/gdsfactory/routing/validation.py:111`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/routing/validation.py#L111)*

Warn and draw error traces between port pairs, as gdsfactory9's.

Re-modeled: the error layer is `(1, 0)` (gdsfactory9 uses
`CONF.layer_error_path`).

Args:
    component: the Component to add the error traces to.
    ports1: the list of starting ports.
    ports2: the list of ending ports.
    message: a message to include in the RouteWarning that is raised.

Returns:
    A list of Routes (the error traces).

```gdsf
import warnings
import gdsfactory as gf
from gdsfactory.routing.validation import make_error_traces

c = gf.Component("error_trace_demo")
a = c << gf.components.straight(length=5)
b = c << gf.components.straight(length=5)
b.move((20, 10))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    make_error_traces(c, [a.ports["o2"]], [b.ports["o1"]], "demo error")
c.flatten()
c.plot()
```
