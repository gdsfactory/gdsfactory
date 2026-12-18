# read

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

14 mirrored callable(s) · 13 with runnable examples.

## `gdsfactory.read.from_gdspaths.from_gdsdir`

```python
def from_gdsdir(dirpath: PathType) -> Component
```

*Source: [`python/gdsfactory/read/from_gdspaths.py:25`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_gdspaths.py#L25)*

Merge a directory's GDS files into one component, as gdsfactory9's.

Args:
    dirpath: Directory path.

Returns:
    Resulting component.

```gdsf
import pathlib
from gdsfactory.read.from_gdspaths import from_gdsdir

d = pathlib.Path("empty_gds_dir")
d.mkdir(exist_ok=True)
from_gdsdir(d).name
```

## `gdsfactory.read.from_gdspaths.from_gdspaths`

```python
def from_gdspaths(cells: Sequence[ComponentOrPath]) -> Component
```

*Source: [`python/gdsfactory/read/from_gdspaths.py:51`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_gdspaths.py#L51)*

Merge components or GDS files into one component, as gdsfactory9's.

A `str`/`Path` is read with `gdsfactory.read_gds`; a `Component` is placed as
itself.

Args:
    cells: List of gdspaths or Components.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.read.from_gdspaths import from_gdspaths

c = from_gdspaths([gf.components.straight(length=5), gf.components.bend_euler()])
c.plot()
```

## `gdsfactory.read.from_np.compute_area_signed`

```python
def compute_area_signed(pr: NDArray[np.float64]) -> float
```

*Source: [`python/gdsfactory/read/from_np.py:21`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_np.py#L21)*

The signed area of a ring (>= 0 is counter-clockwise), as gdsfactory9's.

Args:
    pr: Pr.

Returns:
    Computed floating-point value.

```gdsf
import numpy as np
from gdsfactory.read.from_np import compute_area_signed

compute_area_signed(np.array([[0, 0], [4, 0], [4, 2], [0, 2]], dtype=float))
```

## `gdsfactory.read.from_np.from_image`

```python
def from_image(image_path: PathType, nm_per_pixel: int = 20, layer: LayerSpec = (1, 0), threshold: float = 0.99, invert: bool = True) -> Component
```

*Source: [`python/gdsfactory/read/from_np.py:45`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_np.py#L45)*

A component from an image file, as gdsfactory9's `from_image`.

Re-modeled: gdsfactory10 has no matplotlib/PIL, so the image is loaded from a NumPy
``.npy`` array (a 3-channel image is flattened to luminance); the other arguments go to
`from_np`.

Args:
    image_path: png file path.
    nm_per_pixel: scale_factor.
    layer: layer tuple to output gds.
    threshold: value along which to find contours in the array.
    invert: Invert.

Returns:
    Resulting component.

## `gdsfactory.read.from_np.from_np`

```python
def from_np(ndarray: NDArray[np.float64], nm_per_pixel: int = 20, layer: tuple[int, int] = (1, 0), threshold: float = 0.99, invert: bool = True) -> Component
```

*Source: [`python/gdsfactory/read/from_np.py:83`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_np.py#L83)*

A component from a 2D ndarray, as gdsfactory9's `from_np`.

Contours are `skimage.measure.find_contours` at `threshold`, combined from
the outside in so an island inside a hole is restored after its enclosing
hole is subtracted (gdsfactory9's even-odd nesting). `layer` is a
`(layer, datatype)` pair.

Args:
    ndarray: 2D ndarray representing the device layout.
    nm_per_pixel: scale_factor.
    layer: layer tuple to output gds.
    threshold: value along which to find contours in the array.
    invert: invert the mask.

Returns:
    Resulting component.

```gdsf
import numpy as np
from gdsfactory.read.from_np import from_np

img = np.zeros((20, 20), dtype=float)
img[4:16, 4:16] = 1.0
try:
    from_np(img, nm_per_pixel=100, invert=False).plot()
except ModuleNotFoundError as err:
    print(f"optional dependency not installed: {err}")
```

## `gdsfactory.read.from_yaml.cell_from_yaml`

```python
def cell_from_yaml(yaml_str: str | Path | IO[str] | dict[str, object], routing_strategies: RoutingStrategies | None = None, label_instance_function: LabelInstanceFunction | None = None, name: str | None = None) -> Callable[[], Component]
```

*Source: [`python/gdsfactory/read/from_yaml.py:95`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml.py#L95)*

A component factory from a `.pic.yml` netlist, as gdsfactory9's `cell_from_yaml`.

Re-modeled: the netlist is lowered by the Rust `from_picyml` and composed
through the open store.

Args:
    yaml_str: YAML string or file.
    routing_strategies: for each route.
    label_instance_function: labels each instance; `None` is `add_instance_label`.
    name: component: (ComponentSpec) settings (Optional) length: 10 ...

Returns:
    Result of type `Callable[[], Component]`.

```gdsf
from gdsfactory.read.from_yaml import cell_from_yaml

yaml_str = '''
instances:
  s1:
    component: straight
    settings:
      length: 10
'''
factory = cell_from_yaml(yaml_str, name="my_yaml_cell")
factory().plot()
```

## `gdsfactory.read.from_yaml.from_yaml`

```python
def from_yaml(yaml_str: str | Path | IO[str] | dict[str, object], routing_strategies: RoutingStrategies | None = None, label_instance_function: LabelInstanceFunction | None = None, name: str | None = None) -> Component
```

*Source: [`python/gdsfactory/read/from_yaml.py:145`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml.py#L145)*

A component from a `.pic.yml` netlist, as gdsfactory9's `from_yaml`.

Re-modeled: the netlist is lowered by the Rust `from_picyml`
(`Session.pic_yml_to_circuit`) and composed through the open store; each
referenced cell is realized on the calling thread, in the enclosing build's
context, and the compose reads the build's staged cells, so a netlist read
inside a cell build finds the instances it just realized.
The composed instances carry the netlist's names, and
`label_instance_function` (default `add_instance_label`) labels each; a
no-op callable labels none. A bundle's `routing_strategy`
resolves through `routing_strategies` first, then the PDK's strategies, then
`gdsfactory.routing`.

Args:
    yaml_str: YAML string or file.
    routing_strategies: for each route.
    label_instance_function: labels each instance; `None` is `add_instance_label`.
    name: component: (ComponentSpec) settings (Optional) length: 10 ...

Returns:
    Resulting component.

```gdsf
from gdsfactory.read.from_yaml import from_yaml

yaml_str = '''
instances:
  s1:
    component: straight
    settings:
      length: 10
  b1:
    component: bend_euler
connections:
  b1,o1: s1,o2
'''
from_yaml(yaml_str).plot()
```

## `gdsfactory.read.from_yaml.make_connection`

```python
def make_connection(instance_src_name: str, port_src_name: str, instance_dst_name: str, port_dst_name: str, instances: dict[str, InstanceOrVInstance], src_ia: int | None = None, src_ib: int | None = None, dst_ia: int | None = None, dst_ib: int | None = None) -> None
```

*Source: [`python/gdsfactory/read/from_yaml.py:545`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml.py#L545)*

Connect one instance's port to another's, as gdsfactory9's `make_connection`.

Re-modeled: `instances` are gdsfactory10 references and the connect goes through
`Instance.connect`. With both indices given, the port is that array
element's (`ports[name, ia, ib]`), and the recorded connect names the
element, so the netlist spells it `inst<ia.ib>,port`.

Args:
    instance_src_name: source instance name.
    port_src_name: from instance_src_name.
    instance_dst_name: destination instance name.
    port_dst_name: from instance_dst_name.
    instances: dict of instances.
    src_ia: the a-index of the source instance, if it is an arrayed instance.
    src_ib: the b-index of the source instance, if it is an arrayed instance.
    dst_ia: the a-index of the destination instance, if it is an arrayed instance.
    dst_ib: the b-index of the destination instance, if it is an arrayed instance.

Returns:
    None.

```gdsf
import gdsfactory as gf
from gdsfactory.read.from_yaml import make_connection

c = gf.Component()
s = c << gf.components.straight(length=10)
b = c << gf.components.bend_euler()
make_connection("b", "o1", "s", "o2", {"s": s, "b": b})
c.plot()
```

## `gdsfactory.read.from_yaml.transform_connections_dict`

```python
def transform_connections_dict(connections_conf: dict[str, str]) -> dict[str, dict[str, str | int | None]]
```

*Source: [`python/gdsfactory/read/from_yaml.py:708`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml.py#L708)*

A `{source instance: connection}` dict, as gdsfactory9's.

Args:
    connections_conf: Connections conf.

Returns:
    Result of type `dict[str, dict[str, str | int | None]]`.

```gdsf
from gdsfactory.read.from_yaml import transform_connections_dict

transform_connections_dict({"b,o1": "s,o2"})
```

## `gdsfactory.read.from_yaml_template.get_default_settings_dict`

```python
def get_default_settings_dict(default_settings: dict[str, dict[str, object]]) -> dict[str, object]
```

*Source: [`python/gdsfactory/read/from_yaml_template.py:30`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml_template.py#L30)*

The `value` of each default setting, as gdsfactory9's.

Args:
    default_settings: Default settings.

Returns:
    Default values keyed by setting name, with lists converted to tuples.

```gdsf
from gdsfactory.read.from_yaml_template import get_default_settings_dict

get_default_settings_dict({"length": {"value": 10, "description": "wg length"}})
```

## `gdsfactory.read.from_yaml_template.split_default_settings_from_yaml`

```python
def split_default_settings_from_yaml(yaml_lines: list[str]) -> tuple[str, str]
```

*Source: [`python/gdsfactory/read/from_yaml_template.py:65`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/from_yaml_template.py#L65)*

Split the `default_settings` block from the file body, as gdsfactory9's.

Pure string parsing (no PyYAML): returns `(main contents, setting block)`.

Args:
    yaml_lines: the lines of text in the yaml file.

Returns:
    a tuple of (main file contents), (setting block), both as multi-line strings.

```gdsf
from gdsfactory.read.from_yaml_template import split_default_settings_from_yaml

lines = ["default_settings:", "  length:", "    value: 10", "instances:", "  s1:", "    component: straight"]
main, settings = split_default_settings_from_yaml(lines)
(len(main), len(settings))
```

## `gdsfactory.read.import_gds.import_gds`

```python
def import_gds(gdspath: str | Path, cellname: str | None = None, post_process: PostProcesses | None = None, rename_duplicated_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False, skip_new_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False) -> Component
```

*Source: [`python/gdsfactory/read/import_gds.py:73`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/import_gds.py#L73)*

Read a layout file and return a cell, as gdsfactory9's ``import_gds``.

Re-modeled over the format-agnostic `Component.read`: a `.gds` or `.oas`
file is read (the format comes from the bytes, never the name), so an
OASIS file handled here warns — `import_oas` is the named path.

`cellname` selects one cell (default the top cell); a missing name is a
`ValueError`, and so is a file with more than one top cell and no
`cellname`, as gdsfactory9's. Each `post_process` function is called on
the cell before it is returned.

Args:
    gdspath: path to GDS file.
    cellname: name of the cell to return. Defaults to top cell.
    post_process: function to run after reading the GDS file.
    rename_duplicated_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Rename all duplicated cells.
    skip_new_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Skip new cells on conflict.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.read.import_gds import import_gds

gf.write_gds([gf.components.straight(length=10)], "imported.gds")
import_gds("imported.gds").plot()
```

## `gdsfactory.read.import_gds.import_gds_multiple_top_cells`

```python
def import_gds_multiple_top_cells(gdspath: str | Path, cellnames: list[str] | None = None, post_process: PostProcesses | None = None, rename_duplicated_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False, skip_new_cells: Annotated[bool, MirrorRemoved(_NO_CONFLICT)] = False) -> dict[str, Component]
```

*Source: [`python/gdsfactory/read/import_gds.py:159`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/import_gds.py#L159)*

Every top cell in a GDS file, as `{name: cell}`, as gdsfactory9's.

A top cell is one no other cell in the file places. `cellnames` selects a
subset (default all); a name that is not a top cell is a `ValueError`.
Each `post_process` function is called on every returned cell.

Args:
    gdspath: path to GDS file.
    cellnames: list of names of the cells to return. Defaults to all top cells.
    post_process: list of post-processing functions to apply to each cell.
    rename_duplicated_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Rename all duplicated cells.
    skip_new_cells: [removed: KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with] Skip new cells on conflict.

Returns:
    dict of cellname to Component.

```gdsf
import gdsfactory as gf
from gdsfactory.read.import_gds import import_gds_multiple_top_cells

gf.write_gds([gf.components.straight(length=10)], "multi.gds")
list(import_gds_multiple_top_cells("multi.gds").keys())
```

## `gdsfactory.read.import_gds.import_gds_with_conflicts`

```python
def import_gds_with_conflicts(gdspath: str | Path, cellname: str | None = None) -> Component
```

*Source: [`python/gdsfactory/read/import_gds.py:217`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/read/import_gds.py#L217)*

Read a layout file, as gdsfactory9's ``import_gds_with_conflicts``.

Re-modeled: there is no layout cache to conflict with, so this is
`import_gds`.

Args:
    gdspath: path to GDS file.
    cellname: name of the cell to return. Defaults to top cell. Modes:.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.read.import_gds import import_gds_with_conflicts

gf.write_gds([gf.components.straight(length=10)], "conflict.gds")
import_gds_with_conflicts("conflict.gds").plot()
```
