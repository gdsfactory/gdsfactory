# export

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

13 mirrored callable(s) · 13 with runnable examples.

## `gdsfactory.export.to_3d.to_3d`

```python
def to_3d(component: Component, layer_views: LayerViews | str | PathType | None = None, layer_stack: LayerStack | None = None, exclude_layers: LayerSpecs | None = None) -> trimesh.Scene
```

*Source: [`python/gdsfactory/export/to_3d.py:155`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_3d.py#L155)*

A `trimesh.Scene` of the layer stack, as gdsfactory9's `to_3d`.

Each level's own polygons are extruded; a `background` level fills the
component's bounding box. `exclude_layers` are names or `(layer, datatype)`
pairs. A stack that yields no geometry raises `ValueError`.

A level takes the hex `fill_color` of the view of its layer at half opacity,
and stays grey without one. It is left out if the view is not visible, unless
it is a `background` level.

Args:
    component: to extrude in 3D.
    layer_views: layer colors from Klayout Layer Properties file. Defaults to active PDK.layer_views.
    layer_stack: contains thickness and zmin for each layer. Defaults to active PDK.layer_stack.
    exclude_layers: list of layer index to exclude.

Returns:
    A `trimesh.Scene` containing the extruded layers.

```gdsf
import gdsfactory as gf
from gdsfactory.export.to_3d import to_3d

try:
    scene = to_3d(gf.components.straight(length=10))
    print(len(scene.geometry))
except ModuleNotFoundError as err:
    print(f"optional dependency not installed: {err}")
```

## `gdsfactory.export.to_gerber.decimal_digits`

```python
def decimal_digits(resolution: float) -> int
```

*Source: [`python/gdsfactory/export/to_gerber.py:79`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L79)*

The Gerber decimal digits for a linear resolution, as gdsfactory9's.

Args:
    resolution: smallest distance represented in the file, in file units.

Returns:
    Number of decimal digits in the `%FS` command.

```gdsf
from gdsfactory.export.to_gerber import decimal_digits

decimal_digits(0.001)
```

## `gdsfactory.export.to_gerber.file_unit_scale`

```python
def file_unit_scale(layout_unit: LayoutUnit, mode: Literal['mm', 'in']) -> float
```

*Source: [`python/gdsfactory/export/to_gerber.py:125`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L125)*

The scale from component units into Gerber `%MO` units, as gdsfactory9's.

Args:
    layout_unit: Layout unit.
    mode: Mode.

Returns:
    Computed floating-point value.

```gdsf
from gdsfactory.export.to_gerber import file_unit_scale

file_unit_scale("um", "mm")
```

## `gdsfactory.export.to_gerber.format_specification`

```python
def format_specification(int_size: int, digits: int) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:104`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L104)*

A spec-compliant Gerber `%FS` command, as gdsfactory9's.

Args:
    int_size: Int size.
    digits: Digits.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.export.to_gerber import format_specification

format_specification(4, 6)
```

## `gdsfactory.export.to_gerber.linestring`

```python
def linestring(pp: PolygonPoints, decimal_digits: int = 4) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:241`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L241)*

Format a polyline as Gerber draw commands.

Args:
    pp: Pp.
    decimal_digits: Decimal digits.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.export.to_gerber import linestring

linestring([(0, 0), (2, 0), (2, 1)], decimal_digits=2)
```

## `gdsfactory.export.to_gerber.number`

```python
def number(n: float, decimal_digits: int = 4) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:146`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L146)*

Format a coordinate for Gerber, as gdsfactory9's.

Args:
    n: Coordinate in `%MO` file units.
    decimal_digits: Decimal digits from the `%FS` command.

Returns:
    Digit string without a unit prefix, including a leading `-` when negative.

```gdsf
from gdsfactory.export.to_gerber import number

number(1.25, decimal_digits=4)
```

## `gdsfactory.export.to_gerber.points`

```python
def points(pp: PolygonPoints, decimal_digits: int = 4) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:176`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L176)*

Format a point sequence as Gerber move/draw commands.

Args:
    pp: Pp.
    decimal_digits: Decimal digits.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.export.to_gerber import points

points([(0, 0), (1, 0), (1, 1)], decimal_digits=2)
```

## `gdsfactory.export.to_gerber.polygon`

```python
def polygon(pp: PolygonPoints, decimal_digits: int = 4) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:262`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L262)*

Format a filled polygon region as Gerber commands.

Args:
    pp: Pp.
    decimal_digits: Decimal digits.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.export.to_gerber import polygon

polygon([(0, 0), (2, 0), (2, 1), (0, 1)], decimal_digits=2)
```

## `gdsfactory.export.to_gerber.rect`

```python
def rect(x0: float, y0: float, x1: float, y1: float, decimal_digits: int = 4) -> str
```

*Source: [`python/gdsfactory/export/to_gerber.py:208`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L208)*

Format a rectangle outline as Gerber draw commands.

Args:
    x0: X0.
    y0: Y0.
    x1: X1.
    y1: Y1.
    decimal_digits: Decimal digits.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.export.to_gerber import rect

rect(0, 0, 2, 1, decimal_digits=2)
```

## `gdsfactory.export.to_gerber.to_gerber`

```python
def to_gerber(component: Component, dirpath: Path, layermap_to_gerber_layer: dict[LayerSpec, GerberLayer], options: GerberOptions | None = None, board: BoardOptions | None = None, write_job: bool = True) -> list[Path]
```

*Source: [`python/gdsfactory/export/to_gerber.py:334`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_gerber.py#L334)*

Write each layer to a Gerber file and an optional Ucamco `.gbrjob`.

Re-modeled: the layer map's keys are `(layer, datatype)` pairs (no PDK).

Args:
    component: to export.
    dirpath: directory path.
    layermap_to_gerber_layer: map of GDS layer to GerberLayer.
    options: Gerber image options (`mode`, `layout_unit`, `resolution`).
    board: optional job-file size (mm) and copper layer count.
    write_job: write `<component>.gbrjob` next to the image files.

Returns:
    Paths of files written, job file last when `write_job` is true.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.export.to_gerber import GerberLayer, to_gerber

out = pathlib.Path("gerber_out")
c = gf.components.rectangle(size=(100, 50), layer=(1, 0))
to_gerber(c, out, {(1, 0): GerberLayer(name="top")}, write_job=False)
any(out.glob("*.gbr"))
```

## `gdsfactory.export.to_np.to_np`

```python
def to_np(component: Component, nm_per_pixel: int = 20, layers: Layers | None = ((1, 0),), values: Floats | None = None, pad_width: int = 1) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/export/to_np.py:44`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_np.py#L44)*

A pixelated numpy array from a component's polygons, as gdsfactory9's.

Re-modeled: the fill is numpy's, and `layers` are `(layer, datatype)`
pairs (no PDK).

Args:
    component: Component.
    nm_per_pixel: you can go from 20 (coarse) to 4 (fine).
    layers: to convert. Order matters (latter overwrite former). Defaults to WG. If None, converts all layers.
    values: associated to each layer (defaults to 1).
    pad_width: padding pixels around the image.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
import gdsfactory as gf
from gdsfactory.export.to_np import to_np

arr = to_np(gf.components.rectangle(size=(2, 1)), nm_per_pixel=100)
arr.shape
```

## `gdsfactory.export.to_stl.to_stl`

```python
def to_stl(component: Component, filepath: PathType, layer_stack: LayerStack | None = None, exclude_layers: LayerSpecs | None = None, hull_invalid_polygons: bool = False, scale: float | None = None) -> None
```

*Source: [`python/gdsfactory/export/to_stl.py:75`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_stl.py#L75)*

Write each layer's geometry as an ASCII STL, as gdsfactory9's.

Re-modeled: the prism is built with numpy and written as ASCII STL (no
shapely/trimesh); `hull_invalid_polygons` is not honored. `exclude_layers`
are `(layer, datatype)` pairs.

Args:
    component: to export.
    filepath: filepath prefix to write STL to. Each file will have each exported layer as suffix.
    layer_stack: contains thickness and zmin for each layer.
    exclude_layers: list of layer index to exclude.
    hull_invalid_polygons: If True, replaces invalid polygons (determined by shapely.Polygon.is_valid) with its convex hull.
    scale: Optional factor by which to scale meshes before writing.

Returns:
    None.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.export.to_stl import to_stl

out = pathlib.Path("slab.stl")
c = gf.components.rectangle(size=(10, 5), layer=(2, 0))
to_stl(c, out)
any(pathlib.Path(".").glob("slab*.stl"))
```

## `gdsfactory.export.to_svg.to_svg`

```python
def to_svg(component: Component, layer_views: LayerViews | None = None, layer_stack: LayerStack | None = None, exclude_layers: LayerSpecs | None = None, filename: str = 'component.svg', scale: float = 1.0) -> None
```

*Source: [`python/gdsfactory/export/to_svg.py:26`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/export/to_svg.py#L26)*

Write a 2D SVG file from a component, as gdsfactory9's.

Each layer-stack level is drawn on its derived layer, in stack order, from
the merged polygons of `get_component_with_derived_layers`.

Args:
    component: The component to render.
    layer_views: Layer colors from Klayout Layer Properties file. Defaults to active `PDK.layer_views`.
    layer_stack: Contains thickness and zmin for each layer. Defaults to active `PDK.layer_stack`.
    exclude_layers: Layers to exclude from the SVG.
    filename: Output SVG filename.
    scale: Scaling factor for the SVG dimensions.

Returns:
    None.

```gdsf
import pathlib
import gdsfactory as gf
from gdsfactory.export.to_svg import to_svg

out = pathlib.Path("straight.svg")
to_svg(gf.components.straight(length=10), filename=out)
out.exists()
```
