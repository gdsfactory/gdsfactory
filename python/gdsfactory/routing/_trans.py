"""Orthogonal transforms and the dbu/micron boundary for the routers.

The backbone arithmetic is integer dbu on the active project grid, as kfactory's
is; ports cross in microns. Kept here so every router shares
one transform model.

"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, overload

from gdsfactory import _gdsf

if TYPE_CHECKING:
    from typing_extensions import TypeIs


# Database units of a micron: the default 1 nm grid.
_NM = 1000


def _dbu(value: float) -> int:
    grid = _gdsf.dbu()
    # Preserve the kfactory reference rounding on the default grid.
    if grid == 0.001:
        return round(float(value) * _NM)
    return round(_gdsf.snap(float(value)) / grid)


def _um(value: int) -> float:
    grid = _gdsf.dbu()
    return value / _NM if grid == 0.001 else value * grid


def _rotate(angle: int, x: int, y: int) -> tuple[int, int]:
    """Rotate a vector by `angle` quarter turns counter-clockwise."""
    angle %= 4
    if angle == 0:
        return x, y
    if angle == 1:
        return -y, x
    if angle == 2:
        return -x, -y
    return y, -x


class _Trans:
    """An orthogonal transform: a quarter-turn `angle` and a dbu displacement."""

    __slots__ = ("x", "y", "angle")

    def __init__(self, x: int = 0, y: int = 0, angle: int = 0) -> None:
        self.x = int(x)
        self.y = int(y)
        self.angle = angle % 4

    def dup(self) -> "_Trans":
        return _Trans(self.x, self.y, self.angle)

    def disp(self) -> tuple[int, int]:
        return (self.x, self.y)

    @overload
    def __mul__(self, other: _Trans) -> _Trans: ...

    @overload
    def __mul__(self, other: tuple[int, int]) -> tuple[int, int]: ...

    def __mul__(self, other: _Trans | tuple[int, int]) -> _Trans | tuple[int, int]:
        if isinstance(other, _Trans):
            x, y = _rotate(self.angle, other.x, other.y)
            return _Trans(self.x + x, self.y + y, (self.angle + other.angle) % 4)
        x, y = _rotate(self.angle, other[0], other[1])
        return (self.x + x, self.y + y)

    def inverted(self) -> "_Trans":
        angle = (-self.angle) % 4
        x, y = _rotate(angle, -self.x, -self.y)
        return _Trans(x, y, angle)

    def rotate_vector(self, vector: tuple[int, int]) -> tuple[int, int]:
        """Rotate a direction: a `Vector`, so no displacement (kdb's semantics)."""
        return _rotate(self.angle, vector[0], vector[1])


def _is_placement_port(
    value: _gdsf.Port | SimpleNamespace | tuple[float, float, float],
) -> TypeIs[_gdsf.Port | SimpleNamespace]:
    return hasattr(value, "x") and hasattr(value, "y")


def _trans_of(
    port: _gdsf.Port | SimpleNamespace | _Trans | tuple[float, float, float],
) -> _Trans:
    """A port's transform in dbu: a `Port`/placement port, `(x, y, angle)`, or a `_Trans`."""
    if isinstance(port, _Trans):
        return port
    if _is_placement_port(port):
        return _Trans(_dbu(port.x), _dbu(port.y), round(port.angle / 90.0) % 4)
    return _Trans(_dbu(port[0]), _dbu(port[1]), round(port[2] / 90.0) % 4)
