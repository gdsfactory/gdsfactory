# add_pins

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

10 mirrored callable(s) · 10 with runnable examples.

## `gdsfactory.add_pins.add_bbox`

```python
def add_bbox(component: Component, bbox_layer: LayerSpec = 'DEVREC', top: float = 0, bottom: float = 0, left: float = 0, right: float = 0) -> Component
```

*Source: [`python/gdsfactory/add_pins.py:92`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L92)*

Add a bbox outline to a component, as gdsfactory9's.

Re-modeled: `bbox_layer` is a `(layer, datatype)` pair (no PDK).

Args:
    component: component to add bbox.
    bbox_layer: bbox layer.
    top: padding.
    bottom: padding.
    left: padding.
    right: padding.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_bbox

c = gf.Component()
c << gf.components.straight(length=10)
add_bbox(c, bbox_layer=(68, 0), top=1, bottom=1)
c.plot()
```

## `gdsfactory.add_pins.add_bbox_siepic`

```python
def add_bbox_siepic(component: Component, bbox_layer: LayerSpec = 'DEVREC', remove_layers: LayerSpecs = ('PORT', 'PORTE')) -> Component
```

*Source: [`python/gdsfactory/add_pins.py:585`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L585)*

A copy of `component` without the port layers, plus a bbox, as gdsfactory9's.

Re-modeled: gdsfactory10 has no `remove_layers`, so a new component is built from
the kept polygons and the bbox.

Args:
    component: to add bbox.
    bbox_layer: bounding box.
    remove_layers: remove other layers.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_bbox_siepic

c = gf.components.straight(length=10)
add_bbox_siepic(c, bbox_layer=(68, 0)).plot()
```

## `gdsfactory.add_pins.add_electrical_pins`

```python
def add_electrical_pins(component: Component, port_pin_mapping: dict[str, list[str]] | None = None, pin_layer_map: dict[LayerSpec, LayerSpec] | None = None, pin_label_layer_map: dict[LayerSpec, LayerSpec] | None = None, default_pin_layer: LayerSpec | None = None, default_label_layer: LayerSpec | None = None, pin_function: AddPinFunction = add_pin_rectangle_inside, pin_type: Annotated[str, MirrorRemoved("gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read")] = 'DC') -> None
```

*Source: [`python/gdsfactory/add_pins.py:632`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L632)*

Draw pin markers and record logical pins for electrical ports, as gdsfactory9's.

Only a port whose `port_type` is `electrical` gets a pin;
`component.add_pin` records each logical pin as (name, ports). A
given `pin_layer_map` (or `pin_label_layer_map`) replaces the default
layer: a port whose layer it does not list gets no marker on that layer.

Args:
    component: Component to add pins to.
    port_pin_mapping: Explicit mapping from pin name to port names. When provided, each key becomes a logical pin whose ports are looked up by name from the component. When None, electrical ports are auto-grouped by their own name.
    pin_layer_map: Mapping from port layer to pin layer for PDK-specific layer routing. When None, ``default_pin_layer`` is used as fallback (which itself defaults to None, meaning no pin markers are drawn).
    pin_label_layer_map: Mapping from port layer to label layer for PDK-specific label routing. When None, ``default_label_layer`` is used as fallback.
    default_pin_layer: Fallback pin layer used when ``pin_layer_map`` is not provided.
    default_label_layer: Fallback label layer used when ``pin_label_layer_map`` is not provided.
    pin_function: Function to draw each pin marker.
    pin_type: [removed: gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read] Pin type string passed to create_pin().

Returns:
    None.

!!! note "Argument dispositions"
    - **Removed:** `pin_type` (gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read)

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_electrical_pins

c = gf.Component()
ref = c << gf.components.pad()
c.add_ports(ref.ports)
add_electrical_pins(c)
len(c.pins)
```

## `gdsfactory.add_pins.add_instance_label`

```python
def add_instance_label(component: Component, reference: InstanceOrVInstance, layer: LayerSpec | None = None, instance_name: str | None = None) -> None
```

*Source: [`python/gdsfactory/add_pins.py:723`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L723)*

Add a label at a reference in a component, as gdsfactory9's.

Re-modeled: the fallback instance name uses the reference's own name (gdsfactory10
references expose no child cell name).

Args:
    component: to add instance label.
    reference: to add label.
    layer: layer for the label. Defaults to the PDK's `LABEL_INSTANCE`, or to
        (1, 0) with a warning when it has no such layer.
    instance_name: label name.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_instance_label

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_instance_label(c, ref, layer=(66, 0))
len(c.labels())
```

## `gdsfactory.add_pins.add_pin_path`

```python
def add_pin_path(component: Component, port: Port, pin_length: float = 2 * nm, layer: LayerSpec = 'PORT', layer_label: LayerSpec | None = None) -> None
```

*Source: [`python/gdsfactory/add_pins.py:295`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L295)*

Add a half-out path pin to a port, as gdsfactory9's (SiEPIC-compatible).

Args:
    component: to add pin.
    port: Port.
    pin_length: length of the pin marker for the port.
    layer: for the pin marker.
    layer_label: optional layer label. Defaults to layer. _______________ | | | | | | ||| | ||| | | | | __ | |_______________| __.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_path

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_path(c, ref.ports["o1"], layer=(1, 10))
len(c.paths((1, 10)))
```

## `gdsfactory.add_pins.add_pin_rectangle`

```python
def add_pin_rectangle(component: Component, port: Port, pin_length: float = 0.1, layer: LayerSpec | None = 'PORT', layer_label: LayerSpec | None = 'TEXT', port_margin: float = 0.0) -> None
```

*Source: [`python/gdsfactory/add_pins.py:238`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L238)*

Add a half-out rectangle pin to a port, as gdsfactory9's.

Args:
    component: to add pin.
    port: Port.
    pin_length: length of the pin marker for the port.
    layer: for the pin marker.
    layer_label: for the label.
    port_margin: margin to port edge. _______________ | | | | | | ||| | ||| | | | | __ | |_______________| __.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_rectangle

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_rectangle(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
c.plot()
```

## `gdsfactory.add_pins.add_pin_rectangle_inside`

```python
def add_pin_rectangle_inside(component: Component, port: Port, pin_length: float = 0.1, layer: LayerSpec = 'PORT', layer_label: LayerSpec | None = 'TEXT') -> None
```

*Source: [`python/gdsfactory/add_pins.py:196`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L196)*

Add a square pin towards the inside of a port, as gdsfactory9's.

Args:
    component: to add pins.
    port: Port.
    pin_length: length of the pin marker for the port.
    layer: layer to place the pin rectangle on.
    layer_label: layer to place the text label on. _______________ | | | | | | || | || | | | | __ | |_______________|.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_rectangle_inside

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_rectangle_inside(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
c.plot()
```

## `gdsfactory.add_pins.add_pin_triangle`

```python
def add_pin_triangle(component: Component, port: Port, layer: LayerSpec = 'PORT', layer_label: LayerSpec | None = 'TEXT') -> None
```

*Source: [`python/gdsfactory/add_pins.py:161`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L161)*

Add a triangle pin pointing out of a port, as gdsfactory9's.

Args:
    component: to add pin.
    port: Port.
    layer: for the pin marker.
    layer_label: for the label.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_triangle

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_triangle(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
c.plot()
```

## `gdsfactory.add_pins.add_pins_and_outline`

```python
def add_pins_and_outline(component: Component, reference: Annotated[Instance | None, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")] = None, add_outline_function: AddInstanceLabelFunction | None = add_outline, add_pins_function: AddPinsFunction | None = add_pins, add_settings_function: AddInstanceLabelFunction | None = add_settings_label, add_instance_label_function: AddInstanceLabelFunction | None = add_settings_label) -> None
```

*Source: [`python/gdsfactory/add_pins.py:522`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L522)*

Add pins and the component outline, as gdsfactory9's.

Args:
    component: where to add the markers.
    reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to add pins.
    add_outline_function: to add outline around the component.
    add_pins_function: to add pins to ports.
    add_settings_function: to add outline around the component.
    add_instance_label_function: labels each instance.

Returns:
    None.

!!! note "Argument dispositions"
    - **Type divergence (review):** `reference` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pins_and_outline

c = gf.Component()
ref = c << gf.components.straight(length=10)
c.add_ports(ref.ports)
add_pins_and_outline(c)
c.plot()
```

## `gdsfactory.add_pins.add_settings_label`

```python
def add_settings_label(component: Component, reference: Annotated[Instance | None, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")] = None, layer_label: LayerSpec = 'LABEL_SETTINGS', with_yaml_format: bool = False) -> None
```

*Source: [`python/gdsfactory/add_pins.py:442`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/add_pins.py#L442)*

Add the component's (or `reference`'s cell's) info as a label, as gdsfactory9's.

The text is ``settings=<json>``, or a YAML dump with `with_yaml_format`,
placed at the reference's (or component's) center.

Args:
    component: to add pins.
    reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] ComponentReference.
    layer_label: layer spec.
    with_yaml_format: add yaml format, False uses json.

Returns:
    None.

!!! note "Argument dispositions"
    - **Type divergence (review):** `reference` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_settings_label

c = gf.Component()
c << gf.components.straight(length=10)
add_settings_label(c, layer_label=(202, 0))
len(c.labels())
```
