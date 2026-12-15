"""Orthogonal transforms and the dbu/micron boundary for the routers.

The backbone arithmetic is integer dbu on the default 1 nm grid, as kfactory's
is; ports cross in microns. Kept here so every router shares
one transform model.

"""

from __future__ import annotations

# Database units of a micron: the default 1 nm grid.
_NM = 1000


def _dbu(value: float) -> int:
    return round(float(value) * _NM)


def _um(value: int) -> float:
    return value / _NM


def _rotate(angle: int, x: float, y: float) -> tuple[float, float]:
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

    def __init__(self, x: int = 0, y: int = 0, angle: int = 0):
        self.x = int(x)
        self.y = int(y)
        self.angle = angle % 4

    def dup(self) -> "_Trans":
        return _Trans(self.x, self.y, self.angle)

    def disp(self) -> tuple[int, int]:
        return (self.x, self.y)

    def __mul__(self, other):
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


def _trans_of(port) -> _Trans:
    """A port's transform in dbu: a `Port`/placement port, `(x, y, angle)`, or a `_Trans`."""
    if isinstance(port, _Trans):
        return port
    if hasattr(port, "x") and hasattr(port, "y"):
        return _Trans(_dbu(port.x), _dbu(port.y), round(port.angle / 90.0) % 4)
    return _Trans(_dbu(port[0]), _dbu(port[1]), round(port[2] / 90.0) % 4)
