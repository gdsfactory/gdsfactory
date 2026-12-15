# utils

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

2 mirrored callable(s) · 2 with runnable examples.

## `gdsfactory.utils.is_component_spec`

```python
def is_component_spec(obj: Any) -> TypeGuard[ComponentSpec]
```

*Source: [`python/gdsfactory/utils.py:24`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/utils.py#L24)*

Whether `obj` names, builds or is a component, as gdsfactory9's.

Re-modeled: a gdsfactory10 `Component` is a spec; klayout's cell is not a concern.

Args:
    obj: Obj.

Returns:
    Result of type `TypeGuard[ComponentSpec]`.

```gdsf
import gdsfactory as gf
from gdsfactory.utils import is_component_spec

(is_component_spec("straight"), is_component_spec(gf.components.straight()), is_component_spec(123))
```

## `gdsfactory.utils.to_kdb_dpoints`

```python
def to_kdb_dpoints(points: Coordinates | NDArray[np.floating[Any]]) -> Annotated[list[tuple[float, float]], MirrorTypeDivergence("gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint]")]
```

*Source: [`python/gdsfactory/utils.py:47`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/utils.py#L47)*

Points as `(x, y)` pairs, as gdsfactory9's `to_kdb_dpoints`.

Re-modeled: gdsfactory10 has no klayout `DPoint`, so each point is a plain
`(x, y)` tuple.

Args:
    points: Sequence of (x, y) coordinates in um.

Returns:
    [type_divergence: gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint]] Result of type `list[tuple[float, float]]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint])

```gdsf
from gdsfactory.utils import to_kdb_dpoints

to_kdb_dpoints([(0, 0), (10, 5)])
```
