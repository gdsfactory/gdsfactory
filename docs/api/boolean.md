# boolean

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

1 mirrored callable(s) · 1 with runnable examples.

## `gdsfactory.boolean.get_ref_shapes`

```python
def get_ref_shapes(ref: Annotated[Component | Instance, MirrorTypeDivergence("gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference")], layer_index: int) -> Annotated[list[NDArray[np.float64]], MirrorTypeDivergence("gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region")]
```

*Source: [`python/gdsfactory/boolean.py:23`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/boolean.py#L23)*

A component's shapes on a layer as a list of polygons, as gdsfactory9's.

Re-modeled: gdsfactory10 has no klayout `Region` (so the result is the boundary
point arrays directly) and no separate reference type, so `ref` is a
`Component` and `layer_index` a `(layer, datatype)` pair.

Args:
    ref: [type_divergence: gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference] Component or placed instance reference.
    layer_index: Layer index.

Returns:
    [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region] Result of type `list[NDArray[np.float64]]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `ref` (gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference); `return` (gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region)

```gdsf
import gdsfactory as gf
from gdsfactory.boolean import get_ref_shapes

c = gf.components.straight(length=10)
len(get_ref_shapes(c, (1, 0)))
```
