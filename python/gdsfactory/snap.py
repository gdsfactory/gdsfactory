"""gdsfactory10's mirror of gdsfactory9's ``snap.py``."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Union

import numpy as np

from gdsfactory._gdsf import snap
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from numpy.typing import NDArray


__all__ = [
    "Value",
    "assert_on_1nm_grid",
    "assert_on_2nm_grid",
    "assert_on_2x_grid",
    "assert_on_grid",
    "is_on_grid",
    "snap",
    "snap_to_grid",
    "snap_to_grid2x",
    "warn_if_not_on_grid",
]

# gdsfactory's ``Value`` is a scalar, a sequence or an array; the grid helpers
# take any of them, as gdsfactory's do.
Value = Union[float, Sequence[float], "np.ndarray"]

# The store's grid, in micrometres (one nanometre), the value gdsfactory reads
# from the layout's database unit.
_DBU = 1e-3


from typing import overload


@overload
def snap_to_grid(x: float, nm: float | None = None, grid_factor: int = 1) -> float: ...


@overload
def snap_to_grid(
    x: Sequence[float] | np.ndarray, nm: float | None = None, grid_factor: int = 1
) -> NDArray[np.float64]: ...


def snap_to_grid(
    x: Value, nm: float | None = None, grid_factor: int = 1
) -> float | NDArray[np.float64]:
    """Snap `x` to the grid, as `gf.snap.snap_to_grid`.

    `nm` is the grid size in nanometres (default the store's 1 nm grid);
    `grid_factor` multiplies it. Rounds half up, as gdsfactory9's does, and
    returns a scalar for a scalar and an array otherwise.
    """
    grid_um = (nm / 1000 if nm is not None else _DBU) * grid_factor
    res = grid_um * np.floor(np.asarray(x, dtype=np.float64) / grid_um + 0.5)
    if np.ndim(res) == 0:
        return float(res)
    return res


@overload
def snap_to_grid2x(x: float, nm: float | None = None) -> float: ...


@overload
def snap_to_grid2x(
    x: Sequence[float] | np.ndarray, nm: float | None = None
) -> NDArray[np.float64]: ...


@mirrors("gdsfactory.snap.snap_to_grid2x")
def snap_to_grid2x(x: Value, nm: float | None = None) -> NDArray[np.float64] | float:
    """Snap a length to the 2x grid, as gdsfactory9's.

    Args:
        x: X.
        nm: Nm.

    Returns:
        Result of type `NDArray[np.float64] | float`.

    Example:
        ```gdsf
        import gdsfactory as gf

        gf.snap.snap_to_grid2x(1.0014)
        ```
    """
    return snap_to_grid(x, nm, grid_factor=2)


@mirrors("gdsfactory.snap.is_on_grid")
def is_on_grid(
    x: Value,
    nm: float | None = None,
    grid_factor: int = 1,
) -> bool:
    """Whether a length is on the grid, as `gf.snap.is_on_grid`.

    Args:
        x: X.
        nm: Nm.
        grid_factor: Grid factor.

    Returns:
        True if the condition holds, False otherwise.

    Example:
        ```gdsf
        import gdsfactory as gf

        (gf.snap.is_on_grid(1.001), gf.snap.is_on_grid(1.0004))
        ```
    """
    x_grid = snap_to_grid(x, grid_factor=grid_factor, nm=nm)
    return bool(np.allclose(x_grid, np.round(x, 6), rtol=0))


@mirrors("gdsfactory.snap.assert_on_grid")
def assert_on_grid(
    x: Value,
    nm: float | None = None,
    grid_factor: int = 1,
) -> None:
    """Raise unless a length is on the grid, as `gf.snap.assert_on_grid`.

    Args:
        x: X.
        nm: Nm.
        grid_factor: Grid factor.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf

        gf.snap.assert_on_grid(1.005)
        ```
    """
    x_grid = snap_to_grid(x, nm=nm, grid_factor=grid_factor)
    if not np.isclose(x_grid, x, rtol=0).all():
        raise ValueError(f"{x} needs to be on 1nm grid and should be {x_grid}")


assert_on_1nm_grid = partial(assert_on_grid, nm=1)
assert_on_2nm_grid = partial(assert_on_grid, nm=2)


@mirrors("gdsfactory.snap.assert_on_2x_grid")
def assert_on_2x_grid(x: float) -> None:
    """Raise unless a length is on the 2x grid, as gdsfactory9's.

    Args:
        x: X.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf

        gf.snap.assert_on_2x_grid(1.002)
        ```
    """
    x_grid = snap_to_grid(x, grid_factor=2)
    if not np.isclose(x_grid, x, rtol=0).all():
        raise ValueError(f"{x} needs to be on 2x grid and should be {x_grid}")


@mirrors("gdsfactory.snap.warn_if_not_on_grid")
def warn_if_not_on_grid(x: Value) -> None:
    """Warn if a length is off the grid, as gdsfactory9's.

    Args:
        x: X.

    Returns:
        None.

    Example:
        ```gdsf
        import warnings
        import gdsfactory as gf

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gf.snap.warn_if_not_on_grid(1.0004)
            print(len(caught))
        ```
    """
    if not is_on_grid(x):
        warnings.warn(f"{x} is not on grid", stacklevel=3)
