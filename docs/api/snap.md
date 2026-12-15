# snap

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

5 mirrored callable(s) · 5 with runnable examples.

## `gdsfactory.snap.assert_on_2x_grid`

```python
def assert_on_2x_grid(x: float) -> None
```

*Source: [`python/gdsfactory/snap.py:142`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/snap.py#L142)*

Raise unless a length is on the 2x grid, as gdsfactory9's.

Args:
    x: X.

Returns:
    None.

```gdsf
import gdsfactory as gf

gf.snap.assert_on_2x_grid(1.002)
```

## `gdsfactory.snap.assert_on_grid`

```python
def assert_on_grid(x: Value, nm: int | None = None, grid_factor: int = 1) -> None
```

*Source: [`python/gdsfactory/snap.py:110`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/snap.py#L110)*

Raise unless a length is on the grid, as `gf.snap.assert_on_grid`.

Args:
    x: X.
    nm: Nm.
    grid_factor: Grid factor.

Returns:
    None.

```gdsf
import gdsfactory as gf

gf.snap.assert_on_grid(1.005)
```

## `gdsfactory.snap.is_on_grid`

```python
def is_on_grid(x: Value, nm: int | None = None, grid_factor: int = 1) -> bool
```

*Source: [`python/gdsfactory/snap.py:82`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/snap.py#L82)*

Whether a length is on the grid, as `gf.snap.is_on_grid`.

Args:
    x: X.
    nm: Nm.
    grid_factor: Grid factor.

Returns:
    True if the condition holds, False otherwise.

```gdsf
import gdsfactory as gf

(gf.snap.is_on_grid(1.001), gf.snap.is_on_grid(1.0004))
```

## `gdsfactory.snap.snap_to_grid2x`

```python
def snap_to_grid2x(x: Value, nm: int | None = None) -> NDArray[np.floating[Any]] | float
```

*Source: [`python/gdsfactory/snap.py:59`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/snap.py#L59)*

Snap a length to the 2x grid, as gdsfactory9's.

Args:
    x: X.
    nm: Nm.

Returns:
    Result of type `NDArray[np.floating[Any]] | float`.

```gdsf
import gdsfactory as gf

gf.snap.snap_to_grid2x(1.0014)
```

## `gdsfactory.snap.warn_if_not_on_grid`

```python
def warn_if_not_on_grid(x: Value) -> None
```

*Source: [`python/gdsfactory/snap.py:164`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/snap.py#L164)*

Warn if a length is off the grid, as gdsfactory9's.

Args:
    x: X.

Returns:
    None.

```gdsf
import warnings
import gdsfactory as gf

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    gf.snap.warn_if_not_on_grid(1.0004)
    print(len(caught))
```
