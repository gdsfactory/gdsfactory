# component

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

9 mirrored callable(s) · 9 with runnable examples.

## `gdsfactory.component.boolean_and`

```python
def boolean_and(component1: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")], component2: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")]) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns Component instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:56`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L56)*

The intersection of two components, as gdsfactory9's.

Re-modeled over the Rust boolean (`a` not (`a` not `b`)).

Args:
    component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
    component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

gdsfactory9 Args:
    region1: [alternative -> component1] Use `component1` instead.
    region2: [alternative -> component2] Use `component2` instead.

Returns:
    [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

!!! note "Argument dispositions"
    - **Alternative:** `region1` → `component1`, `region2` → `component2`
    - **Type divergence (review):** `component1` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `component2` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns Component instead of gdsfactory9's kdb.Region)

```gdsf
import gdsfactory as gf
from gdsfactory.component import boolean_and

a = gf.components.rectangle(size=(6, 4))
b = gf.components.rectangle(size=(4, 6))
boolean_and(a, b).plot()
```

## `gdsfactory.component.boolean_not`

```python
def boolean_not(component1: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")], component2: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")]) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns Component instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:117`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L117)*

`component1` minus `component2`, as gdsfactory9's.

Args:
    component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
    component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

gdsfactory9 Args:
    region1: [alternative -> component1] Use `component1` instead.
    region2: [alternative -> component2] Use `component2` instead.

Returns:
    [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

!!! note "Argument dispositions"
    - **Alternative:** `region1` → `component1`, `region2` → `component2`
    - **Type divergence (review):** `component1` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `component2` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns Component instead of gdsfactory9's kdb.Region)

```gdsf
import gdsfactory as gf
from gdsfactory.component import boolean_not

a = gf.components.rectangle(size=(6, 4))
b = gf.components.rectangle(size=(3, 2))
boolean_not(a, b).plot()
```

## `gdsfactory.component.boolean_or`

```python
def boolean_or(component1: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")], component2: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")]) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns Component instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:185`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L185)*

The union of two components, as gdsfactory9's.

Re-modeled: the components are placed by reference in a new component.

Args:
    component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
    component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

gdsfactory9 Args:
    region1: [alternative -> component1] Use `component1` instead.
    region2: [alternative -> component2] Use `component2` instead.

Returns:
    [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

!!! note "Argument dispositions"
    - **Alternative:** `region1` → `component1`, `region2` → `component2`
    - **Type divergence (review):** `component1` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `component2` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns Component instead of gdsfactory9's kdb.Region)

```gdsf
import gdsfactory as gf
from gdsfactory.component import boolean_or

a = gf.components.rectangle(size=(6, 2))
b = gf.components.rectangle(size=(2, 6))
boolean_or(a, b).plot()
```

## `gdsfactory.component.boolean_xor`

```python
def boolean_xor(component1: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")], component2: Annotated[Component, MirrorTypeDivergence("gdsfactory10 takes Component instead of gdsfactory9's kdb.Region")]) -> Annotated[Component, MirrorTypeDivergence("gdsfactory10 returns Component instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:249`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L249)*

The symmetric difference of two components, as gdsfactory9's.

Args:
    component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
    component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

gdsfactory9 Args:
    region1: [alternative -> component1] Use `component1` instead.
    region2: [alternative -> component2] Use `component2` instead.

Returns:
    [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

!!! note "Argument dispositions"
    - **Alternative:** `region1` → `component1`, `region2` → `component2`
    - **Type divergence (review):** `component1` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `component2` (gdsfactory10 takes Component instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns Component instead of gdsfactory9's kdb.Region)

```gdsf
import gdsfactory as gf
from gdsfactory.component import boolean_xor

a = gf.components.rectangle(size=(6, 4))
b = gf.components.rectangle(size=(4, 6))
len(boolean_xor(a, b).get_polygons()[(1, 0)])
```

## `gdsfactory.component.copy`

```python
def copy(region: Annotated[Sequence[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region")]) -> Annotated[list[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:390`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L390)*

A copy of a region (a sequence of polygons), as gdsfactory9's `copy`.

Re-modeled: gdsfactory10 has no klayout `Region`, so `region` is an iterable of
`(n, 2)` point arrays and the copy is a list of those arrays.

Args:
    region: [type_divergence: gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Region.

Returns:
    [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Result of type `list[NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `region` (gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region)

```gdsf
from gdsfactory.component import copy

region = [[(0, 0), (4, 0), (4, 2), (0, 2)]]
len(copy(region))
```

## `gdsfactory.component.ensure_tuple_of_tuples`

```python
def ensure_tuple_of_tuples(points: np.ndarray | Sequence[Sequence[float]]) -> Sequence[Sequence[float]]
```

*Source: [`python/gdsfactory/component.py:432`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L432)*

Points as a tuple of `(x, y)` tuples, as gdsfactory9's.

Args:
    points: Sequence of (x, y) coordinates in um.

Returns:
    Result of type `tuple[tuple[float, float], ...]`.

```gdsf
import numpy as np
from gdsfactory.component import ensure_tuple_of_tuples

ensure_tuple_of_tuples(np.array([[0, 0], [10, 5]]))
```

## `gdsfactory.component.nets_to_connections`

```python
def nets_to_connections(nets: list[dict[str, str]], connections: dict[str, str]) -> dict[str, str]
```

*Source: [`python/gdsfactory/component.py:460`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L460)*

Merge a netlist's nets into a connections dict, as gdsfactory9's.

Raises on a port used twice (the SAX multiply-connected limitation).

Args:
    nets: Nets.
    connections: Connections.

Returns:
    Result of type `dict[str, str]`.

```gdsf
from gdsfactory.component import nets_to_connections

nets_to_connections([{"p1": "a,o2", "p2": "b,o1"}], {})
```

## `gdsfactory.component.points_to_polygon`

```python
def points_to_polygon(points: Coordinates) -> Annotated[NDArray[np.float64], MirrorTypeDivergence("gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:515`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L515)*

A polygon from points, as gdsfactory9's.

Re-modeled: gdsfactory10 has no klayout `Polygon`, so the points come back as a
NumPy array.

Args:
    points: Sequence of (x, y) coordinates in um.

Returns:
    [type_divergence: gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region] Result of type `NDArray[np.float64]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region)

```gdsf
from gdsfactory.component import points_to_polygon

points_to_polygon([(0, 0), (5, 0), (5, 2), (0, 2)]).shape
```

## `gdsfactory.component.size`

```python
def size(region: Annotated[Sequence[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region")], offset: float, dbu: float = 1000.0) -> Annotated[list[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region")]
```

*Source: [`python/gdsfactory/component.py:550`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/component.py#L550)*

Grow a region by `offset`, as gdsfactory9's `size`.

Re-modeled: `region` is an iterable of `(n, 2)` point arrays; `dbu` is
accepted for compatibility and the offset is in microns.

Args:
    region: [type_divergence: gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Region.
    offset: Transverse offset in um.
    dbu: Dbu.

Returns:
    [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Result of type `list[NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `region` (gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region); `return` (gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region)

```gdsf
from gdsfactory.component import size

sized = size([[(0, 0), (4, 0), (4, 2), (0, 2)]], offset=0.5)
sized[0].round(3).tolist()
```
