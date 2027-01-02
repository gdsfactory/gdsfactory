# functions

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

23 mirrored callable(s) · 23 with runnable examples.

## `gdsfactory.functions.angles_deg`

```python
def angles_deg(pts: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:73`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L73)*

The angles (degrees) between each point and the next, as gdsfactory9's.

Args:
    pts: Pts.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
import numpy as np
from gdsfactory.functions import angles_deg

angles_deg(np.array([(0, 0), (1, 0), (1, 1)], dtype=float)).round(1).tolist()
```

## `gdsfactory.functions.angles_rad`

```python
def angles_rad(pts: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:94`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L94)*

The angles (radians) between each point and the next, as gdsfactory9's.

Args:
    pts: Pts.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
import numpy as np
from gdsfactory.functions import angles_rad

angles_rad(np.array([(0, 0), (1, 0), (1, 1)], dtype=float)).round(3).tolist()
```

## `gdsfactory.functions.area`

```python
def area(pts: NDArray[np.float64]) -> float
```

*Source: [`python/gdsfactory/functions.py:116`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L116)*

The area of a polygon from its points, as `gf.functions.area`.

Args:
    pts: Pts.

Returns:
    Computed floating-point value.

```gdsf
from gdsfactory.functions import area

area([(0, 0), (4, 0), (4, 3), (0, 3)])
```

## `gdsfactory.functions.centered_diff`

```python
def centered_diff(a: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:140`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L140)*

A centered first difference over axis 0, as gdsfactory9's.

Args:
    a: A.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
from gdsfactory.functions import centered_diff

centered_diff([0.0, 1.0, 4.0, 9.0]).tolist()
```

## `gdsfactory.functions.centered_diff2`

```python
def centered_diff2(a: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:161`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L161)*

A centered second difference over axis 0, as gdsfactory9's.

Args:
    a: A.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
from gdsfactory.functions import centered_diff2

centered_diff2([0.0, 1.0, 4.0, 9.0]).tolist()
```

## `gdsfactory.functions.curvature`

```python
def curvature(points: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:182`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L182)*

The curvature at each interior point, as `gf.functions.curvature`.

`points` is `(n, 2)` and `t` the tangent size `n`; the first and last point
are excluded.

Args:
    points: Sequence of (x, y) coordinates in um.
    t: T.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
import numpy as np
from gdsfactory.functions import curvature

t = np.linspace(0, np.pi / 2, 20)
pts = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
round(float(np.mean(curvature(pts, t))), 3)
```

## `gdsfactory.functions.extract`

```python
def extract(component: Component, layers: LayerSpecs, recursive: bool = True) -> Component
```

*Source: [`python/gdsfactory/functions.py:221`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L221)*

Extract a list of layers into a new component, as gdsfactory9's.

Re-modeled: `layers` are `(layer, datatype)` pairs (no PDK), and gdsfactory10
reads a component's own boundaries (`recursive` is not honored).

Args:
    component: to extract the layers from.
    layers: list of layers to extract.
    recursive: if True, extracts the shapes recursively.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import extract

c = gf.components.straight(length=10)
extract(c, layers=[(1, 0)]).plot()
```

## `gdsfactory.functions.extrude_path`

```python
def extrude_path(points: NDArray[np.float64], width: float, with_manhattan_facing_angles: bool = True, spike_length: np.float64 | int | float = 0, start_angle: int | None = None, end_angle: int | None = None, grid: float | None = None) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:272`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L272)*

Extrude a path of `width` along `points`, as gdsfactory9's.

Re-modeled: the default grid is the 1 nm store grid (gdsfactory9 reads the
layout's dbu).

Args:
    points: numpy 2D array of shape (N, 2).
    width: of the path to extrude.
    with_manhattan_facing_angles: snaps to manhattan angles.
    spike_length: in um.
    start_angle: in degrees.
    end_angle: in degrees.
    grid: in um.

Returns:
    numpy 2D array of shape (2*N, 2).

```gdsf
from gdsfactory.functions import extrude_path

extrude_path([(0, 0), (10, 0)], width=0.5).shape
```

## `gdsfactory.functions.get_layers`

```python
def get_layers(component: Component) -> list[tuple[int, int]]
```

*Source: [`python/gdsfactory/functions.py:347`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L347)*

The `(layer, datatype)` pairs a component's own geometry sits on.

Args:
    component: to get the layers from.

Returns:
    Result of type `list[tuple[int, int]]`.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import get_layers

get_layers(gf.components.straight(length=10))
```

## `gdsfactory.functions.get_point_inside`

```python
def get_point_inside(component_or_instance: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], layer: LayerSpec) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:368`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L368)*

Return a point strictly inside the geometry on `layer`, including child cells.

Args:
    component_or_instance: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to find a point inside.
    layer: to find a point inside.

Returns:
    The mean of the distinct vertices of the largest interior trapezoid,
    in microns. For an instance, coordinates are in the parent cell's frame.
    The point can be off grid. Snapping it may move it onto an edge.

Raises:
    ValueError: If the layer has no geometry with positive area.

!!! note "Argument dispositions"
    - **Type divergence (review):** `component_or_instance` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.functions import get_point_inside

get_point_inside(gf.components.rectangle(size=(10, 4)), layer=(1, 0))
```

## `gdsfactory.functions.get_polygons`

```python
def get_polygons(component_or_instance: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference")], merge: bool = False, by: Literal['index', 'name', 'tuple'] = 'index', layers: LayerSpecs | None = None, smooth: Annotated[float | None, MirrorRemoved('gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries')] = None) -> Annotated[dict[tuple[int, int] | str, list[NDArray[np.float64]]], MirrorTypeDivergence("gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists)")]
```

*Source: [`python/gdsfactory/functions.py:487`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L487)*

A dict of polygons per layer, as gdsfactory9's `get_polygons`.

Re-modeled: gdsfactory10 has no klayout `Region`; the value is a list of point
arrays (the boundary vertices). `by` is honoured for `name`, but `index`
and `tuple` both key by the `(layer, datatype)` pair (no layer index).

Args:
    component_or_instance: [type_divergence: gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference] to extract the polygons.
    merge: if True, merges the polygons.
    by: the format of the resulting keys in the dictionary ('index', 'name', 'tuple').
    layers: list of layer specs to extract the polygons from. If None, extracts all layers.
    smooth: [removed: gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries] if True, smooths the polygons.

Returns:
    [type_divergence: gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists)] Result of type `dict[tuple[int, int] | str, list[NDArray[np.float64]]]`.

!!! note "Argument dispositions"
    - **Removed:** `smooth` (gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries)
    - **Type divergence (review):** `component_or_instance` (gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference); `return` (gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists))

```gdsf
import gdsfactory as gf
from gdsfactory.functions import get_polygons

polys = get_polygons(gf.components.straight(length=10))
{k: len(v) for k, v in polys.items()}
```

## `gdsfactory.functions.get_polygons_points`

```python
def get_polygons_points(component_or_instance: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference")], merge: bool = False, scale: float | None = None, by: Literal['index', 'name', 'tuple'] = 'index', layers: LayerSpecs | None = None) -> dict[int | str | tuple[int, int], list[NDArray[np.float64]]]
```

*Source: [`python/gdsfactory/functions.py:562`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L562)*

A dict with a list of point arrays per layer, as gdsfactory9's.

Args:
    component_or_instance: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to extract the polygons.
    merge: if True, merges the polygons.
    scale: if not None, scales the points.
    by: the format of the resulting keys in the dictionary ('index', 'name', 'tuple').
    layers: list of layer specs to extract the polygons from. If None, extracts all layers.

Returns:
    Result of type `dict[int | str | tuple[int, int], list[NDArray[np.float64]]]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `component_or_instance` (gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference)

```gdsf
import gdsfactory as gf
from gdsfactory.functions import get_polygons_points

polys = get_polygons_points(gf.components.straight(length=10))
{k: len(v) for k, v in polys.items()}
```

## `gdsfactory.functions.mirror`

```python
def mirror(component: Component, x_mirror: bool = True) -> Component
```

*Source: [`python/gdsfactory/functions.py:621`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L621)*

A mirrored copy of a component, as gdsfactory9's.

Args:
    component: to rotate.
    x_mirror: if True, mirrors the component along the x-axis. Returns: Rotated component.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import mirror

mirror(gf.components.bend_euler()).plot()
```

## `gdsfactory.functions.move_port`

```python
def move_port(component: Component, port_name: str, dx: float = 0, dy: float = 0) -> Component
```

*Source: [`python/gdsfactory/functions.py:656`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L656)*

A container with `component` referenced so `port_name` sits at (dx, dy).

Re-modeled: gdsfactory9 moves the component in place; gdsfactory10's `Component`
has no `transform`, so it returns a new container instead.

Args:
    component: to move the port.
    port_name: to move.
    dx: to move the port.
    dy: to move the port.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import move_port

c = move_port(gf.components.straight(length=10), "o2", dx=5, dy=2)
c.ports["o2"].center
```

## `gdsfactory.functions.move_port_to_zero`

```python
def move_port_to_zero(component: Component, port_name: str = 'o1', mirror: bool = False) -> Component
```

*Source: [`python/gdsfactory/functions.py:697`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L697)*

A container with `component` referenced so `port_name` sits at (0, 0),
as gdsfactory9's.

Args:
    component: to move the port to (0, 0).
    port_name: to move to (0, 0).
    mirror: if True, mirrors the component.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import move_port_to_zero

c = move_port_to_zero(gf.components.straight(length=10), "o2")
c.ports["o2"].center
```

## `gdsfactory.functions.move_to_center`

```python
def move_to_center(component: Component, dx: float = 0, dy: float = 0) -> Component
```

*Source: [`python/gdsfactory/functions.py:740`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L740)*

A container with `component` referenced so its center sits at (dx, dy).

Re-modeled: gdsfactory9 moves the component in place; gdsfactory10's `Component`
has no `transform`, so it returns a new container instead.

Args:
    component: Component to operate on.
    dx: Dx.
    dy: Dy.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import move_to_center

move_to_center(gf.components.straight(length=10)).plot()
```

## `gdsfactory.functions.path_length`

```python
def path_length(points: NDArray[np.float64]) -> float
```

*Source: [`python/gdsfactory/functions.py:778`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L778)*

The length of a point path, as `gf.functions.path_length`.

Args:
    points: With shape (N, 2) representing N points with coordinates x, y.

Returns:
    Computed floating-point value.

```gdsf
import numpy as np
from gdsfactory.functions import path_length

path_length(np.array([(0, 0), (3, 0), (3, 4)], dtype=float))
```

## `gdsfactory.functions.radius_of_curvature`

```python
def radius_of_curvature(points: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]
```

*Source: [`python/gdsfactory/functions.py:801`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L801)*

The radius of curvature at each interior point, as gdsfactory9's.

Args:
    points: Sequence of (x, y) coordinates in um.
    t: T.

Returns:
    Result of type `NDArray[np.float64]`.

```gdsf
import numpy as np
from gdsfactory.functions import radius_of_curvature

t = np.linspace(0, np.pi / 2, 20)
pts = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
round(float(np.mean(radius_of_curvature(pts, t))), 1)
```

## `gdsfactory.functions.remove_shapes_near_exclusion`

```python
def remove_shapes_near_exclusion(c: Component, target_layer: LayerSpec, exclusion_layer: LayerSpec, *, margin: float = 2.0, remove_entire_shapes: bool = True, flatten: bool = True) -> Component
```

*Source: [`python/gdsfactory/functions.py:844`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L844)*

A copy of `c` without target-layer shapes near the exclusion layer, as gdsfactory9's.

The halo is the exclusion layer (read through the whole hierarchy) grown by
`margin`. With `remove_entire_shapes` every merged target shape that
overlaps the halo with non-zero area is dropped; without it the halo is
subtracted from the target layer. Either way the remaining target shapes
come back merged, as gdsfactory9's KLayout region does. Only `c`'s own
target shapes are processed, so `flatten=False` leaves target shapes inside
references untouched. gdsfactory9 edits `c` in place; gdsfactory10 returns a new
cell because a built cell is an immutable store entry.

Args:
    c: Component to modify.
    target_layer: Layer containing shapes to potentially remove.
    exclusion_layer: Layer defining exclusion zones.
    margin: Exclusion margin/halo in microns (default 2.0).
    remove_entire_shapes: If True, removes entire shapes that touch the exclusion zone. If False, only clips the overlapping portions.
    flatten: If True, flattens the component before processing.

Returns:
    Modified component with shapes removed/clipped.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import remove_shapes_near_exclusion

c = gf.Component()
c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(1, 0))
c.add_polygon([(10, 0), (12, 0), (12, 2), (10, 2)], layer=(1, 0))
c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(2, 0))
remove_shapes_near_exclusion(c, target_layer=(1, 0), exclusion_layer=(2, 0)).plot()
```

## `gdsfactory.functions.rotate`

```python
def rotate(component: Component, angle: float) -> Component
```

*Source: [`python/gdsfactory/functions.py:942`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L942)*

A rotated copy of a component, as gdsfactory9's.

Args:
    component: to rotate.
    angle: in increments of 90°. Returns: Rotated component.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import rotate

rotate(gf.components.straight(length=10), 45).plot()
```

## `gdsfactory.functions.sign_shape`

```python
def sign_shape(pts: NDArray[np.float64]) -> float
```

*Source: [`python/gdsfactory/functions.py:983`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L983)*

The orientation sign of a polygon, as `gf.functions.sign_shape`.

Args:
    pts: Pts.

Returns:
    Computed floating-point value.

```gdsf
import numpy as np
from gdsfactory.functions import sign_shape

sign_shape(np.array([(0, 0), (4, 0), (4, 2), (0, 2)], dtype=float))
```

## `gdsfactory.functions.snap_angle`

```python
def snap_angle(a: float) -> float
```

*Source: [`python/gdsfactory/functions.py:1007`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L1007)*

Snap an angle in degrees to 0/90/180/270, as `gf.functions.snap_angle`.

Args:
    a: A.

Returns:
    Computed floating-point value.

```gdsf
from gdsfactory.functions import snap_angle

snap_angle(89.9)
```

## `gdsfactory.functions.trim`

```python
def trim(component: Component, domain: Sequence[tuple[float, float]], flatten: bool = False) -> Component
```

*Source: [`python/gdsfactory/functions.py:1036`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/functions.py#L1036)*

A copy of `component` clipped to `domain`, as gdsfactory9's `trim`.

Re-modeled: the clipping is Sutherland–Hodgman (no klayout), which is exact
for a convex `domain`; a new component is returned rather than mutating.

Args:
    component: Component(/Reference).
    domain: list of array-like[N][2] representing the boundary of the component to keep.
    flatten: if True, flattens the component. Returns: New component with layers (and possibly ports) of the component restricted to the domain.

Returns:
    Resulting component.

```gdsf
import gdsfactory as gf
from gdsfactory.functions import trim

c = gf.components.rectangle(size=(10, 4))
trim(c, domain=[(0, 0), (5, 0), (5, 4), (0, 4)]).plot()
```
