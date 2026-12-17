# add_ports

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

6 mirrored callable(s) · 6 with runnable examples.

## `gdsfactory.add_ports.add_ports_from_boxes`

```python
def add_ports_from_boxes(component: Component, pin_layer: LayerSpec, port_layer: LayerSpec | None = None, inside: bool = False, use_opposite_side: bool = False, tol: float = 0.1, pin_extra_width: float = 0.0, min_pin_area_um2: float | None = None, max_pin_area_um2: float | None = 150.0 * 150.0, skip_square_ports: bool = False, xcenter: float | None = None, ycenter: float | None = None, port_name_prefix: str | None = None, port_type: str = 'optical', ports_on_short_side: bool = False, auto_rename_ports: bool = True, debug: bool = False) -> Component
```

*Source: [`python/gdsfactory/add_ports.py:484`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L484)*

Add a port per marker box, as gdsfactory9's.

gdsfactory9 reads the box shapes on `pin_layer`; gdsfactory10 has no separate box
shape, so a box is any axis-aligned rectangle on `pin_layer` (in the
flattened hierarchy). A rectangle gdsfactory9 stores as a polygon is a box
here too.

Args:
    component: to read polygons from and to write ports to.
    pin_layer: layer for pin maker.
    port_layer: for the new created port. Defaults to pin_layer.
    inside: True-> markers inside. False-> markers at center.
    use_opposite_side: if True and inside=True, place port at opposite edge of pin.
    tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
    pin_extra_width: 2*offset from pin to straight.
    min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
    max_pin_area_um2: ignore pins for area above certain size.
    skip_square_ports: skips square ports (hard to guess orientation).
    xcenter: for guessing orientation of rectangular ports.
    ycenter: for guessing orientation of rectangular ports.
    port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
    port_type: type of port (optical, electrical ...).
    ports_on_short_side: if the port is on the short side rather than the long side.
    auto_rename_ports: if True auto rename ports to avoid duplicates.
    debug: if True prints ports that are skipped.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_ports import add_ports_from_boxes

c = gf.Component()
c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
add_ports_from_boxes(c, pin_layer=(1, 10), port_layer=(1, 0))
[p.name for p in c.ports]
```

## `gdsfactory.add_ports.add_ports_from_labels`

```python
def add_ports_from_labels(component: Component, port_width: float, port_layer: LayerSpec, xcenter: float | None = None, port_name_prefix: str | None = None, port_type: str = 'optical', get_name_from_label: bool = False, layer_label: LayerSpec | None = None, fail_on_duplicates: bool = False, port_orientation: AngleInDegrees = 0, guess_port_orientation: bool = True, port_filter_prefix: str | None = None, skip_duplicates: bool = False) -> Component
```

*Source: [`python/gdsfactory/add_ports.py:952`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L952)*

Add a port at each label's position, as gdsfactory9's.

Re-modeled: the port is built from a `cross_section(width=port_width,
layer=port_layer)` (gdsfactory10 ports carry no `layer`) with `port_type` set on
each port, read through the Rust `Component.labels()`.

Args:
    component: to read polygons from and to write ports to.
    port_width: for ports.
    port_layer: for the new created port.
    xcenter: center of the component, for guessing port orientation.
    port_name_prefix: defaults to 'o' for optical and 'e' for electrical.
    port_type: optical, electrical.
    get_name_from_label: uses the label text as port name.
    layer_label: layer for the label.
    fail_on_duplicates: raises ValueError for duplicated port names. if False adds incremental suffix (1, 2 ...) to port name.
    port_orientation: None for electrical ports.
    guess_port_orientation: assumes right: 0, left: 180, top: 90, bot: 270.
    port_filter_prefix: prefix for the port name.
    skip_duplicates: if True skips ports with the same name.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_ports import add_ports_from_labels

c = gf.Component()
c.add_label(text="o1", position=(0, 0), layer=(66, 0))
add_ports_from_labels(c, port_width=0.5, port_layer=(1, 0), layer_label=(66, 0))
[p.name for p in c.ports]
```

## `gdsfactory.add_ports.add_ports_from_markers_center`

```python
def add_ports_from_markers_center(component: Component, pin_layer: LayerSpec, port_layer: LayerSpec | None = None, inside: bool = False, tol: float = 0.1, pin_extra_width: float = 0.0, min_pin_area_um2: float | None = None, max_pin_area_um2: float | None = None, skip_square_ports: bool = False, xcenter: float | None = None, ycenter: float | None = None, port_name_prefix: str | None = None, port_type: str = 'optical', ports_on_short_side: bool = False, auto_rename_ports: bool = True, auto_detect_port_layer: bool = False, debug: bool = False) -> Component
```

*Source: [`python/gdsfactory/add_ports.py:616`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L616)*

Add a port at each marker's center, as gdsfactory9's.

Each marker on `pin_layer` (in the flattened hierarchy) becomes a port at
its centre, or with `inside` at its outer edge. A marker flush (within
`tol`) with one component boundary faces out of it; otherwise a rectangle
faces out of its long side (its short side with `ports_on_short_side`)
toward the side of `(xcenter, ycenter)` it sits on (the component centre by
default), and a square takes the first flush boundary or else east/west.
The width is the marker's side less `pin_extra_width` twice, snapped to
2 nm, as gdsfactory 9.51's.

Args:
    component: to read polygons from and to write ports to.
    pin_layer: layer for pin maker.
    port_layer: for the new created port. Defaults to pin_layer.
    inside: True-> markers inside. False-> markers at center.
    tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
    pin_extra_width: 2*offset from pin to straight.
    min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
    max_pin_area_um2: ignore pins for area above certain size.
    skip_square_ports: skips square ports (hard to guess orientation).
    xcenter: for guessing orientation of rectangular ports.
    ycenter: for guessing orientation of rectangular ports.
    port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
    port_type: type of port (optical, electrical ...).
    ports_on_short_side: if the port is on the short side rather than the long side.
    auto_rename_ports: if True auto rename ports to avoid duplicates.
    auto_detect_port_layer: if True, detect the actual port layer from adjacent component geometry when port_layer has no geometry at the port position.
    debug: if True prints ports that are skipped.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_ports import add_ports_from_markers_center

c = gf.Component()
c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
add_ports_from_markers_center(c, pin_layer=(1, 10), port_layer=(1, 0))
[p.name for p in c.ports]
```

## `gdsfactory.add_ports.add_ports_from_markers_inside`

```python
def add_ports_from_markers_inside(component: Component, pin_layer: LayerSpec, port_layer: LayerSpec | None = None, inside: bool = True, tol: float = 0.1, pin_extra_width: float = 0.0, min_pin_area_um2: float | None = None, max_pin_area_um2: float | None = None, skip_square_ports: bool = False, xcenter: float | None = None, ycenter: float | None = None, port_name_prefix: str | None = None, port_type: str = 'optical', ports_on_short_side: bool = False, auto_rename_ports: bool = True, auto_detect_port_layer: bool = False, debug: bool = False) -> Component
```

*Source: [`python/gdsfactory/add_ports.py:702`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L702)*

Add a port inside each marker, as gdsfactory9's.

gdsfactory9's `partial(add_ports_from_markers_center, inside=True)`: the
port sits on the marker's outer edge.

Args:
    component: to read polygons from and to write ports to.
    pin_layer: layer for pin maker.
    port_layer: for the new created port. Defaults to pin_layer.
    inside: True-> markers inside. False-> markers at center.
    tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
    pin_extra_width: 2*offset from pin to straight.
    min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
    max_pin_area_um2: ignore pins for area above certain size.
    skip_square_ports: skips square ports (hard to guess orientation).
    xcenter: for guessing orientation of rectangular ports.
    ycenter: for guessing orientation of rectangular ports.
    port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
    port_type: type of port (optical, electrical ...).
    ports_on_short_side: if the port is on the short side rather than the long side.
    auto_rename_ports: if True auto rename ports to avoid duplicates.
    auto_detect_port_layer: if True, detect the actual port layer from adjacent component geometry when port_layer has no geometry at the port position.
    debug: if True prints ports that are skipped.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_ports import add_ports_from_markers_inside

c = gf.Component()
c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
add_ports_from_markers_inside(c, pin_layer=(1, 10), port_layer=(1, 0))
[p.name for p in c.ports]
```

## `gdsfactory.add_ports.add_ports_from_markers_square`

```python
def add_ports_from_markers_square(component: Component, pin_layer: LayerSpec = 'DEVREC', port_layer: LayerSpec | None = None, orientation: AngleInDegrees = 90, min_pin_area_um2: float = 0, max_pin_area_um2: float | None = 150 * 150, pin_extra_width: float = 0.0, port_names: Sequence[str] | None = None, port_name_prefix: str | None = None, port_type: str = 'optical') -> Component
```

*Source: [`python/gdsfactory/add_ports.py:782`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L782)*

Add a port at each square marker, as gdsfactory9's.

Each square marker on `pin_layer` (in the flattened hierarchy) whose area
lies strictly between `min_pin_area_um2` and `max_pin_area_um2` becomes a
port at its centre facing `orientation`, named from `port_names` (else
`<prefix><n>`, numbered over every marker, square or not). The width is the
side less `pin_extra_width` twice, snapped to 2 nm; `port_type` only picks
the prefix, and the port is optical, as gdsfactory 9.51 writes it.

gdsfactory 9.51's own function raises `AttributeError` before adding a
port (it reads `.polygons` off an extracted cell, which has none); gdsfactory10
runs the body that code describes.

Args:
    component: to read polygons from and to write ports to.
    pin_layer: for port markers.
    port_layer: for the new created port.
    orientation: in degrees 90 north, 0 east, 180 west, 270 south.
    min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
    max_pin_area_um2: ignore pins for area above certain size.
    pin_extra_width: 2*offset from pin to straight.
    port_names: names of the ports (defaults to {i}).
    port_name_prefix: defaults to 'o' for optical and 'e' for electrical.
    port_type: optical, electrical.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_ports import add_ports_from_markers_square

c = gf.Component()
c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 10))
add_ports_from_markers_square(c, pin_layer=(1, 10), port_layer=(1, 0))
[p.name for p in c.ports]
```

## `gdsfactory.add_ports.add_ports_from_siepic_pins`

```python
def add_ports_from_siepic_pins(component: Component, pin_layer: LayerSpec = 'PORT', port_layer: LayerSpec | None = None, port_type: str = 'optical') -> Component
```

*Source: [`python/gdsfactory/add_ports.py:868`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_ports.py#L868)*

Add a port at each SiEPIC pin path's center, as gdsfactory9's.

Re-modeled: the pin paths come from the Rust `Component.paths()`, and the
orientation is the path's direction in degrees. The requested port
type determines the port's domain.

Args:
    component: component.
    pin_layer: layer for optical pins.
    port_layer: layer for optical ports.
    port_type: optical, electrical.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_path
from gdsfactory.add_ports import add_ports_from_siepic_pins

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_path(c, ref.ports["o1"], layer=(1, 10))
add_ports_from_siepic_pins(c, pin_layer=(1, 10), port_layer=(1, 0))
[p.name for p in c.ports]
```
