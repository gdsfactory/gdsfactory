# port

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

20 mirrored callable(s) · 20 with runnable examples.

## `gdsfactory.port.auto_rename_ports`

```python
def auto_rename_ports(component: Component, function: Callable[..., None] = _rename_ports_clockwise, select_ports_optical: Callable[..., list[Port]] | None = _select_ports_optical_or_unspecified, select_ports_electrical: Callable[..., list[Port]] | None = select_ports_electrical, select_ports_placement: Callable[..., list[Port]] | None = select_ports_placement, prefix: str = '', prefix_optical: str = 'o', prefix_electrical: str = 'e', prefix_placement: str = 'p', port_type: str | None = None, layers_excluded: LayerSpecs | None = None, layer: Annotated[LayerSpec | None, MirrorAdded] = None, suffix: Annotated[str | None, MirrorAdded] = None, orientation: Annotated[AngleInDegrees | None, MirrorAdded] = None, width: Annotated[float | None, MirrorAdded] = None, names: Annotated[Sequence[str] | None, MirrorAdded] = None) -> Component
```

*Source: [`python/gdsfactory/port.py:532`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L532)*

A copy of `component` with ports renumbered, as gdsfactory9's.

As gdsfactory9: each of `select_ports_optical`, `select_ports_electrical`
and `select_ports_placement` picks a group (`None` skips it), and
`rename_ports_by_orientation` names each group with `function` and its
prefix (`o1`…, `e1`…, `p1`…); a port no group picks keeps its name. With
`port_type` set, only that type is renamed, with `prefix`.
`layers_excluded` and the `select_ports` criteria (`layer`, `suffix`,
`orientation`, `width`, `names`) are handed on, as gdsfactory9's `**kwargs`.

Unlike gdsfactory9, the default optical selector also picks an
`unspecified` port: gdsfactory10 does not default a port to `"optical"` (its
cross-section's domain decides), and this keeps the
behaviour the function had before it separated the types. Passing
`select_ports_optical=gf.port.select_ports_optical` selects optical
ports only.

Re-modeled: a renamer returns a copy, ports in the
original order.

Args:
    component: to auto_rename_ports.
    function: to rename ports.
    select_ports_optical: to select optical ports.
    select_ports_electrical: to select electrical ports.
    select_ports_placement: to select placement ports.
    prefix: prefix of the renamed ports when `port_type` is set.
    prefix_optical: prefix of optical ports.
    prefix_electrical: prefix of electrical ports.
    prefix_placement: prefix of electrical ports.
    port_type: select ports with port type (optical, electrical, vertical_te).
    layers_excluded: passed to `rename_ports_by_orientation`, as gdsfactory9's `**kwargs`.
    layer: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    suffix: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    orientation: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    width: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    names: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.

Returns:
    Resulting component.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `layer`, `names`, `orientation`, `suffix`, `width`

```gdsf
import gdsfactory as gf
from gdsfactory.port import auto_rename_ports

c = auto_rename_ports(gf.components.straight_heater_metal())
[p.name for p in c.ports]
```

## `gdsfactory.port.auto_rename_ports_layer_orientation`

```python
def auto_rename_ports_layer_orientation(component: Component, function: Callable[..., None] = _rename_ports_facing_side) -> Component
```

*Source: [`python/gdsfactory/port.py:671`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L671)*

A copy of `component` with ports named by layer and orientation (`1_0_W0`).

`function` names each layer's ports from their orientation, as
gdsfactory9's, prefixed `<layer>_<datatype>_`.

Re-modeled: a renamer returns a copy where gdsfactory9
returns `None`. Unlike gdsfactory 9.51, each layer is numbered on its own:
9.51 keeps one set of direction buckets across layers, so a later layer's
prefix renames the earlier layers' ports too.

Args:
    component: Component to operate on.
    function: to rename ports.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.port import auto_rename_ports_layer_orientation

c = auto_rename_ports_layer_orientation(gf.components.straight_heater_metal())
[p.name for p in c.ports]
```

## `gdsfactory.port.core_port`

```python
def core_port(port: Port) -> Port
```

*Source: [`python/gdsfactory/port.py:705`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L705)*

A port on the core alone, as gdsfactory9's.

Re-modeled: a gdsfactory10 port is a read-only view and carries
no separate cladding, so the port itself is the core port.

Args:
    port: Port to inspect or transform.

Returns:
    Result of type `Port`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import core_port

core_port(gf.components.straight(length=10).ports["o1"]).name
```

## `gdsfactory.port.csv2port`

```python
def csv2port(csvpath: PathType) -> dict[str, list[str]]
```

*Source: [`python/gdsfactory/port.py:729`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L729)*

Ports read from a CSV file, as gdsfactory9's.

Args:
    csvpath: Csvpath.

Returns:
    Result of type `dict[str, list[str]]`.

```gdsf
import pathlib
from gdsfactory.port import csv2port

csv = pathlib.Path("ports.csv")
csv.write_text("name,x,y,orientation,width,layer\no1,0,0,180,0.5,1/0\n", encoding="utf-8")
list(csv2port(csv).keys())
```

## `gdsfactory.port.deco_rename_ports`

```python
def deco_rename_ports(component_factory: ComponentFactory) -> ComponentFactory
```

*Source: [`python/gdsfactory/port.py:756`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L756)*

A decorator that renames a factory's ports, as gdsfactory9's.

Re-modeled: the wrapper replaces the result with the renamed copy.

Args:
    component_factory: Component factory.

Returns:
    Result of type `ComponentFactory`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import deco_rename_ports

@deco_rename_ports
def my_wg():
    return gf.components.straight(length=10)

[p.name for p in my_wg().ports]
```

## `gdsfactory.port.flipped`

```python
def flipped(port: Port) -> Port
```

*Source: [`python/gdsfactory/port.py:789`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L789)*

The same port facing the other way, as `gf.port.flipped`.

Re-modeled: a gdsfactory10 port is a read-only view, so this **derives a new
view** rather than copying and mutating.

Args:
    port: Port to inspect or transform.

Returns:
    Result of type `Port`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import flipped

p = gf.components.straight(length=10).ports["o1"]
(p.orientation, flipped(p).orientation)
```

## `gdsfactory.port.get_port_definitions`

```python
def get_port_definitions(ports: Ports) -> str
```

*Source: [`python/gdsfactory/port.py:814`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L814)*

Port definitions as `add_port` calls, as gdsfactory9's.

Re-modeled: a gdsfactory10 port's `cross_section_name` stands in for gdsfactory9's
`layer`/`port_type`.

Args:
    ports: Ports to process.

Returns:
    Formatted string result.

```gdsf
import gdsfactory as gf
from gdsfactory.port import get_port_definitions

get_port_definitions(gf.components.straight(length=10).ports)
```

## `gdsfactory.port.get_ports_facing`

```python
def get_ports_facing(ports: Sequence[Port], direction: str = 'W') -> list[Port]
```

*Source: [`python/gdsfactory/port.py:843`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L843)*

The ports facing a direction (E/N/W/S), as `gf.port.get_ports_facing`.

`ports` is a `Ports`, a dict, or a `Component`/`Instance`. An
unknown `direction` is a `ValueError` (gdsfactory9's `PortOrientationError`
is not ported).

Args:
    ports: Ports to process.
    direction: Direction.

Returns:
    Result of type `list[Port]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import get_ports_facing

[p.name for p in get_ports_facing(gf.components.mmi1x2(), direction="E")]
```

## `gdsfactory.port.map_ports_layer_to_orientation`

```python
def map_ports_layer_to_orientation(ports: PortDict, function: Callable[..., None] = _rename_ports_facing_side, layer: LayerSpec | None = None, prefix: str | None = None, suffix: str | None = None, orientation: AngleInDegrees | None = None, width: float | None = None, layers_excluded: Sequence[tuple[int, int]] | None = None, port_type: str | None = None, names: Sequence[str] | None = None, clockwise: bool = True, sort_ports: bool = False) -> dict[str, str]
```

*Source: [`python/gdsfactory/port.py:911`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L911)*

A `{renamed: original}` mapping by layer and orientation (`1_0_W0`), as gdsfactory9's.

`select_ports` picks the ports from the criteria gdsfactory9 takes as
`**kwargs`; `function` names each layer's ports from their orientation,
prefixed `<layer>_<datatype>_`. No port is mutated. A
port with no GDS layer is prefixed with its cross-section name.

Args:
    ports: dict of ports (or a sequence of ports).
    function: to rename ports.
    layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    prefix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    suffix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    orientation: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    width: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    names: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    clockwise: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    sort_ports: passed to `select_ports`, as gdsfactory9's `**kwargs`.

Returns:
    Result of type `dict[str, str]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import map_ports_layer_to_orientation

map_ports_layer_to_orientation(gf.components.straight_heater_metal().ports)
```

## `gdsfactory.port.map_ports_to_orientation_cw`

```python
def map_ports_to_orientation_cw(ports: PortDict, function: Callable[..., None] = _rename_ports_facing_side, layer: LayerSpec | None = None, prefix: str | None = None, suffix: str | None = None, orientation: AngleInDegrees | None = None, width: float | None = None, layers_excluded: Sequence[tuple[int, int]] | None = None, port_type: str | None = None, names: Sequence[str] | None = None, clockwise: bool = True, sort_ports: bool = False) -> dict[str, str]
```

*Source: [`python/gdsfactory/port.py:974`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L974)*

A `{renamed: original}` port mapping clockwise, as gdsfactory9's.

`select_ports` picks the ports from the criteria gdsfactory9 takes as
`**kwargs`, and `function` names them from their orientation. No port is
mutated.

Args:
    ports: dict of ports (or a sequence of ports).
    function: to rename ports.
    layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    prefix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    suffix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    orientation: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    width: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    names: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    clockwise: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    sort_ports: passed to `select_ports`, as gdsfactory9's `**kwargs`.

Returns:
    Result of type `dict[str, str]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import map_ports_to_orientation_cw

map_ports_to_orientation_cw(gf.components.straight_heater_metal().ports)
```

## `gdsfactory.port.move_copy`

```python
def move_copy(port: Port, x: int = 0, y: int = 0) -> Port
```

*Source: [`python/gdsfactory/port.py:1042`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1042)*

The port at a centre shifted by `(x, y)`, as `gf.port.move_copy`.

Deprecated in gdsfactory9; gdsfactory10 keeps the shim, warns, and derives a new
view.

Args:
    port: Port to inspect or transform.
    x: X.
    y: Y.

Returns:
    Result of type `Port`.

```gdsf
import warnings
import gdsfactory as gf
from gdsfactory.port import move_copy

p = gf.components.straight(length=10).ports["o1"]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    p2 = move_copy(p, x=5, y=2)
p2.center
```

## `gdsfactory.port.port_array`

```python
def port_array(center: tuple[float, float] = (0.0, 0.0), width: float = 0.5, orientation: AngleInDegrees = 0, pitch: tuple[float, float] = (10.0, 0.0), n: int = 2, layer: LayerSpec | None = None, port_type: str | None = None, cross_section: CrossSectionSpec | None = None, info: dict[str, object] | None = None) -> list[Port]
```

*Source: [`python/gdsfactory/port.py:1081`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1081)*

A list of ports placed in an array, as gdsfactory9's.

Re-modeled: the ports are built on a throwaway component; `cross_section`
is honored, else a `layer` profile of `width` is built. `layer`,
`port_type`, `cross_section` and `info` are gdsfactory9's `Unpack[PortKwargs]`
fields, named here rather than carried in a bag;
`info` is each port's `info`.

Args:
    center: center point of the port.
    width: port width.
    orientation: angle in degrees.
    pitch: period of the port array.
    n: number of ports in the array.
    layer: Layer specification.
    port_type: Port type string.
    cross_section: Cross-section specification.
    info: Info.

Returns:
    Result of type `list[Port]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import port_array

ports = port_array(n=3, pitch=(0.0, 5.0), cross_section=gf.cross_section.strip())
[p.center for p in ports]
```

## `gdsfactory.port.pprint_ports`

```python
def pprint_ports(ports: Ports) -> None
```

*Source: [`python/gdsfactory/port.py:1148`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1148)*

Print the ports as a plain text table.

Re-modeled: gdsfactory9 prints a rich table with `layer`/`port_type` columns;
gdsfactory10 prints the cross-section instead and takes no rich dependency.

Args:
    ports: Ports to process.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.port import pprint_ports

pprint_ports(gf.components.straight(length=10).ports)
```

## `gdsfactory.port.read_port_markers`

```python
def read_port_markers(component: Component, layers: LayerSpecs = ('PORT',)) -> Component
```

*Source: [`python/gdsfactory/port.py:1189`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1189)*

A component of the port marker polygons, as gdsfactory9's.

Re-modeled: `layers` are names or `(layer, datatype)` pairs (no PDK).

Args:
    component: Component to extract markers.
    layers: GDS layer specs.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.add_pins import add_pin_rectangle
from gdsfactory.port import read_port_markers

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_pin_rectangle(c, ref.ports["o1"], layer=(1, 10))
read_port_markers(c, layers=((1, 10),)).plot()
```

## `gdsfactory.port.rename_ports_by_orientation`

```python
def rename_ports_by_orientation(component: Component, layers_excluded: LayerSpecs | None = None, select_ports: SelectPorts | None = None, function: Callable[..., None] = _rename_ports_facing_side, prefix: str = 'o', layer: Annotated[LayerSpec | None, MirrorAdded] = None, suffix: Annotated[str | None, MirrorAdded] = None, orientation: Annotated[AngleInDegrees | None, MirrorAdded] = None, width: Annotated[float | None, MirrorAdded] = None, port_type: Annotated[str | None, MirrorAdded] = None, names: Annotated[Sequence[str] | None, MirrorAdded] = None) -> Component
```

*Source: [`python/gdsfactory/port.py:451`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L451)*

A copy of `component` with ports named by orientation (E/N/W/S), as gdsfactory9's.

`select_ports(component.ports, **criteria)` picks the ports (gdsfactory9's
`select_ports` when `None`), a port on a `layers_excluded` layer is left
out, and `function` names the rest from their orientation, as gdsfactory9's
`_rename_ports_*` functions do. The criteria gdsfactory9 takes as
`**kwargs` (`layer`, `suffix`, `orientation`, `width`, `port_type`,
`names`) are named here and handed on only when given.

Re-modeled: a renamer returns a copy holding every port in
the original order, the unselected ones under their old names.

Args:
    component: to rename ports.
    layers_excluded: to exclude.
    select_ports: function to select_ports.
    function: to rename ports.
    prefix: to add on each port name.
    layer: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    suffix: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    orientation: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    width: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    port_type: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
    names: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.

Returns:
    Resulting component.

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `layer`, `names`, `orientation`, `port_type`, `suffix`, `width`

```gdsf
import gdsfactory as gf
from gdsfactory.port import rename_ports_by_orientation

c = rename_ports_by_orientation(gf.components.straight_heater_metal())
[p.name for p in c.ports]
```

## `gdsfactory.port.select_ports`

```python
def select_ports(ports: Annotated[Ports | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], prefix: str | None = None, suffix: str | None = None, orientation: AngleInDegrees | None = None, width: float | None = None, names: Sequence[str] | None = None, clockwise: bool = True, sort_ports: bool = False, layer: LayerSpec | None = None, layers_excluded: Sequence[tuple[int, int]] | None = None, port_type: str | None = None) -> list[Port]
```

*Source: [`python/gdsfactory/port.py:97`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L97)*

Select ports by name, orientation, width or layer, as `gf.port.select_ports`.

Returns a list. `port_type` matches a port's `port_type`: its legacy type,
else its domain.

Args:
    ports: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] port list.
    prefix: select ports with port name prefix.
    suffix: select ports with port name suffix.
    orientation: select ports with orientation in degrees.
    width: select ports with port width.
    names: select ports with port names.
    clockwise: if True, sort ports clockwise, False: counter-clockwise.
    sort_ports: if True, sort ports.
    layer: select ports with port GDS layer.
    layers_excluded: List of layers to exclude.
    port_type: select ports with port type (optical, electrical, vertical_te).

Returns:
    List containing the selected ports.

!!! note "Argument dispositions"
    - **Type divergence (review):** `ports` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.port import select_ports

[p.name for p in select_ports(gf.components.mmi1x2().ports, orientation=0)]
```

## `gdsfactory.port.select_ports_list`

```python
def select_ports_list(ports: Annotated[Ports | Ports | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], layer: LayerSpec | None = None, prefix: Annotated[str | None, MirrorAdded] = None, suffix: Annotated[str | None, MirrorAdded] = None, orientation: Annotated[float | None, MirrorAdded] = None, width: Annotated[float | None, MirrorAdded] = None, layers_excluded: Sequence[tuple[int, int]] | None = None, port_type: str | None = None, names: Annotated[Sequence[str] | None, MirrorAdded] = None, sort_ports: Annotated[bool, MirrorAdded] = False, clockwise: Annotated[bool, MirrorAdded] = True) -> list[_gdsf.Port]
```

*Source: [`python/gdsfactory/port.py:1222`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1222)*

The selected ports, as `gf.port.select_ports_list`.

gdsfactory9 forwards `**kwargs` to `select_ports`; gdsfactory10 names every
criterion, so the call is explicit.

Args:
    ports: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] Ports to process.
    layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    prefix: [adds] Prefix.
    suffix: [adds] Suffix.
    orientation: [adds] Orientation.
    width: [adds] Main waveguide or strip width in um.
    layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
    names: [adds] Names.
    sort_ports: [adds] Sort ports.
    clockwise: [adds] Clockwise.

Returns:
    Result of type `Ports`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `ports` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)
    - **gdsfactory10 additions:** `clockwise`, `names`, `orientation`, `prefix`, `sort_ports`, `suffix`, `width`

```gdsf
import gdsfactory as gf
from gdsfactory.port import select_ports_list

[p.name for p in select_ports_list(gf.components.straight_heater_metal().ports, port_type="optical")]
```

## `gdsfactory.port.sort_ports_clockwise`

```python
def sort_ports_clockwise(ports: Sequence[TPort]) -> list[TPort]
```

*Source: [`python/gdsfactory/port.py:1302`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1302)*

Ports in clockwise order around the component, as gdsfactory9's.

gdsfactory10's `Port.angle` is degrees (gdsfactory9's is orientation/90), so the
direction is read from each port's `orientation`.

Args:
    ports: Ports to process.

Returns:
    Result of type `list[TPort]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import sort_ports_clockwise

[p.name for p in sort_ports_clockwise(gf.components.mmi1x2().ports)]
```

## `gdsfactory.port.sort_ports_counter_clockwise`

```python
def sort_ports_counter_clockwise(ports: Sequence[TPort]) -> list[TPort]
```

*Source: [`python/gdsfactory/port.py:1346`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1346)*

Ports in counter-clockwise order, as gdsfactory9's.

Args:
    ports: Ports to process.

Returns:
    Result of type `list[TPort]`.

```gdsf
import gdsfactory as gf
from gdsfactory.port import sort_ports_counter_clockwise

[p.name for p in sort_ports_counter_clockwise(gf.components.mmi1x2().ports)]
```

## `gdsfactory.port.to_dict`

```python
def to_dict(port: Annotated[gf.Port, MirrorTypeDivergence('gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any])')]) -> dict[str, object]
```

*Source: [`python/gdsfactory/port.py:1387`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/port.py#L1387)*

A port as a dict, as `gf.port.to_dict`.

Re-modeled: a gdsfactory10 port carries a cross-section, not a `layer`, so that
key is omitted and `cross_section_name` is added; `port_type` is the
port's legacy type, else its domain.

Args:
    port: [type_divergence: gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any])] Port to inspect or transform.

Returns:
    Port name, center, width, orientation, type and cross-section name.

!!! note "Argument dispositions"
    - **Type divergence (review):** `port` (gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any]))

```gdsf
import gdsfactory as gf
from gdsfactory.port import to_dict

to_dict(gf.components.straight(length=10).ports["o1"])
```
