# labels

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

6 mirrored callable(s) · 6 with runnable examples.

## `gdsfactory.labels.add_label_yaml.add_label_yaml`

```python
def add_label_yaml(component: Component, layer: LayerSpec = 'TEXT', measurement: str | None = None, measurement_settings: dict[str, object] | None = None, analysis: str | None = None, analysis_settings: dict[str, object] | None = None, doe: str | None = None, with_yaml_format: bool = True, anchor: str = 'sw') -> Component
```

*Source: [`python/gdsfactory/labels/add_label_yaml.py:36`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/add_label_yaml.py#L36)*

Add a measurement label to a component, as gdsfactory9's.

Re-modeled: `layer` is a `(layer, datatype)` pair (no PDK), the anchor is
read off the bbox (gdsfactory10 has no `dsize_info`), and a non-yaml format is
JSON (gdsfactory10 has no PyYAML).

Args:
    component: to add labels to.
    layer: text label layer.
    measurement: measurement config name. Defaults to component['info']['measurement'].
    measurement_settings: measurement settings. Defaults to component['info']['measurement_settings'].
    analysis: analysis name. Defaults to component['info']['analysis'].
    analysis_settings: Extra analysis settings. Defaults to component settings.
    doe: Design of Experiment name. Defaults to component['info']['doe'].
    with_yaml_format: whether to use yaml or json format.
    anchor: anchor point for the label. Defaults to south-west "sw". Valid options are: "n", "s", "e", "w", "ne", "nw", "se", "sw", "c" and gdsfactory9's "nc", "sc", "ce", "cw", "cc", "center".

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.labels.add_label_yaml import add_label_yaml

c = gf.Component()
c << gf.components.straight(length=10)
add_label_yaml(c, layer=(66, 0), doe="wg_test")
len(c.labels())
```

## `gdsfactory.labels.add_labels.add_port_labels`

```python
def add_port_labels(component: Component, ports: Ports, layer: LayerSpec, texts: Sequence[str] | None = None) -> Component
```

*Source: [`python/gdsfactory/labels/add_labels.py:32`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/add_labels.py#L32)*

Add a text label at each port's center, as gdsfactory9's.

Args:
    component: to add the labels.
    ports: list of ports to add the labels.
    layer: layer to add the labels.
    texts: text to add to the labels. Defaults to port names.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.labels.add_labels import add_port_labels

c = gf.Component()
ref = c << gf.components.straight(length=10)
add_port_labels(c, ref.ports, layer=(66, 0))
len(c.labels())
```

## `gdsfactory.labels.ehva.add_label_ehva`

```python
def add_label_ehva(component: Component, die: str = 'demo', prefix_to_type: dict[str, str] = prefix_to_type_default, layer: Layer = (66, 0), metadata_ignore: list[str] | None = None, metadata_include_parent: list[str] | None = None, metadata_include_child: list[str] | None = None) -> Component
```

*Source: [`python/gdsfactory/labels/ehva.py:36`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/ehva.py#L36)*

Add an EHVA measurement label, as gdsfactory9's.

Re-modeled: `layer` is a `(layer, datatype)` pair and ports are selected by
prefix (gdsfactory10 ports carry a cross-section, not a `port_type`).

Args:
    component: to add labels to.
    die: string.
    prefix_to_type: dict of port prefix to port type.
    layer: text label layer.
    metadata_ignore: list of settings keys to ignore. Works with flatdict setting:subsetting.
    metadata_include_parent: includes parent metadata. Works with flatdict setting:subsetting.
    metadata_include_child: includes child metadata.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.labels.ehva import add_label_ehva

c = gf.Component()
ref = c << gf.components.straight(length=10)
c.add_ports(ref.ports)
add_label_ehva(c, die="demo", layer=(66, 0))
len(c.labels())
```

## `gdsfactory.labels.write_labels.find_labels`

```python
def find_labels(gdspath: PathType, layer_label: LayerSpec = (66, 0), prefixes: Iterable[str] = ('opt-', 'elec-')) -> Iterator[tuple[str, float, float, float]]
```

*Source: [`python/gdsfactory/labels/write_labels.py:55`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/write_labels.py#L55)*

An iterator of `(text, x, y, angle)` labels, as gdsfactory9's.

A label inside a referenced cell is returned once per placement, at its
position in the top cell.

Re-modeled: `layer_label` is a `(layer, datatype)` pair, and the angle is
always 0 (gdsfactory10 labels carry no rotation).

Args:
    gdspath: for the gds.
    layer_label: for the labels.
    prefixes: prefixes to extract labels.

Returns:
    string: for the label. x: x position (um). y: y position (um). angle: in degrees.

```gdsf
import gdsfactory as gf
from gdsfactory.labels.write_labels import find_labels

c = gf.Component("labeled")
c << gf.components.straight(length=10)
c.add_label(text="opt-in", position=(0, 0), layer=(66, 0))
gf.write_gds([c], "labeled.gds")
list(find_labels("labeled.gds", layer_label=(66, 0)))
```

## `gdsfactory.labels.write_labels.write_labels`

```python
def write_labels(gdspath: PathType, layer_label: LayerSpec = (66, 0), filepath: PathType | None = None, prefixes: Iterable[str] = ('opt-', 'elec-')) -> Path
```

*Source: [`python/gdsfactory/labels/write_labels.py:92`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/write_labels.py#L92)*

Write a GDS's labels to a CSV, as gdsfactory9's.

Returns the CSV path; columns are `text`, `x`, `y`, `angle`. A label inside a
referenced cell gets one row per placement, at its position in the top cell.

Args:
    gdspath: for the mask.
    layer_label: for labels to write.
    filepath: for CSV file. Defaults to gdspath with CSV suffix.
    prefixes: prefixes to extract labels.

Returns:
    Constructed path.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.labels.write_labels import write_labels

c = gf.Component("labeled2")
c << gf.components.straight(length=10)
c.add_label(text="opt-out", position=(10, 0), layer=(66, 0))
gf.write_gds([c], "labeled2.gds")
csv = write_labels("labeled2.gds", layer_label=(66, 0), filepath=pathlib.Path("labels.csv"))
csv.read_text(encoding="utf-8")
```

## `gdsfactory.labels.write_test_manifest.write_test_manifest`

```python
def write_test_manifest(component: Component, csvpath: str | Path, search_strings: Iterable[str] | None = None, parameters: Sequence[str] = ('doe', 'analysis', 'analysis_parameters', 'measurement', 'measurement_parameters', 'ports_optical', 'ports_electrical'), warn_if_missing: bool = True) -> None
```

*Source: [`python/gdsfactory/labels/write_test_manifest.py:46`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/labels/write_test_manifest.py#L46)*

Write a CSV test manifest for a component, as gdsfactory9's.

Each row corresponds to a `kfnetlist` instance. The bounding box centre
(`x`, `y`), port centres and widths are in microns in the parent layout.
The `ports` column is a JSON object keyed by port name. Arrays use
`name_row_column` with one-based indices. An instance without a placed
reference has blank coordinates and an empty port map.

The `info` column remains an empty JSON object. Rows are unfiltered.

Args:
    component: the component to write the test manifest for.
    csvpath: the path to the CSV file to write.
    search_strings: accepted for compatibility. Does not filter the instance rows.
    parameters: settings to include as additional columns.
    warn_if_missing: if True, report missing settings.

Returns:
    None.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.labels.write_test_manifest import write_test_manifest

c = gf.components.mzi()
csv = pathlib.Path("manifest.csv")
write_test_manifest(c, csv, warn_if_missing=False)
csv.exists()
```
