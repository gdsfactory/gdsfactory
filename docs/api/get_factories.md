# get_factories

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

3 mirrored callable(s) · 3 with runnable examples.

## `gdsfactory.get_factories.get_cells`

```python
def get_cells(modules: ModuleType | Iterable[ModuleType], ignore_non_decorated: bool = False, ignore_underscored: bool = True, ignore_partials: bool = False) -> Annotated[dict[str, ComponentFactory], MirrorTypeDivergence('gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory)')]
```

*Source: [`python/gdsfactory/get_factories.py:96`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_factories.py#L96)*

The cell functions in a module or modules, as gdsfactory9's.

Args:
    modules: A module or an iterable of modules.
    ignore_non_decorated: only include functions that are decorated with gf.cell.
    ignore_underscored: only include functions that do not start with '_'.
    ignore_partials: only include functions, not partials.

Returns:
    [type_divergence: gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory)] Result of type `dict[str, ComponentFactory]`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns dict[str, ComponentFactory] (no separate ComponentAllAngleFactory))

```gdsf
import gdsfactory as gf
from gdsfactory.get_factories import get_cells

len(get_cells([gf.components]))
```

## `gdsfactory.get_factories.get_cells_from_dict`

```python
def get_cells_from_dict(cells: dict[str, Callable[..., gf.Component]]) -> dict[str, Callable[..., Component]]
```

*Source: [`python/gdsfactory/get_factories.py:151`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_factories.py#L151)*

The valid cell functions in a dict, as gdsfactory9's.

Args:
    cells: A dictionary of cells.

Returns:
    A dictionary of valid component functions.

```gdsf
import gdsfactory as gf
from gdsfactory.get_factories import get_cells_from_dict

def custom_wg() -> gf.Component:
    return gf.components.straight()

list(get_cells_from_dict({"custom_wg": custom_wg, "other": 42}))
```

## `gdsfactory.get_factories.is_cell`

```python
def is_cell(func: collections.abc.Callable[..., gf.Component], ignore_non_decorated: bool = False, ignore_underscored: bool = True, ignore_partials: bool = False, name: str = '') -> bool
```

*Source: [`python/gdsfactory/get_factories.py:40`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_factories.py#L40)*

Whether a function is a gdsfactory10 cell, as gdsfactory9's ``is_cell``.

Args:
    func: The function to check.
    ignore_non_decorated: only include functions that are decorated with gf.cell.
    ignore_underscored: only include functions that do not start with '_'.
    ignore_partials: only include functions, not partials.
    name: The name of the function.

Returns:
    True if the condition holds, False otherwise.

```gdsf
import gdsfactory as gf
from gdsfactory.get_factories import is_cell

(is_cell(gf.components.straight), is_cell(len))
```
