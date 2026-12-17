"""gdsfactory9's ``kdb`` namespace: the simple klayout value types, and stubs.

gdsfactory10 is Rust-native and does not depend on klayout, so most of
``gdsfactory.kdb`` is a namespace stub whose every use raises a
``MigrationError``. The **simple value types** are the exception: ``Box``/``DBox``, ``Trans``/``DTrans``, ``Point``/
``DPoint`` and ``Polygon``/``DPolygon`` carry no engine, gdsfactory10 already models
the transform, and a gdsfactory9 PDK constructs them constantly.

These are tuple- and list-compatible values, not live klayout objects.
Keep the value intact when drawing: Box, Point and Polygon are in database
units and their D-prefixed counterparts are in microns. The engine types (``Region``, ``Layout``, ``Path``, …) stay refused.

"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Self

from gdsfactory import _gdsf
from gdsfactory._removed import MigrationError

__all__ = [
    "Box",
    "DBox",
    "DPoint",
    "DPolygon",
    "DTrans",
    "Point",
    "Polygon",
    "Trans",
]


class Point(tuple[int, int]):
    """Integer (x, y) in database units."""

    __slots__ = ()

    def __new__(cls, x: float, y: float) -> Self:
        return super().__new__(cls, (int(x), int(y)))

    def __getnewargs__(self) -> tuple[int, int]:
        return tuple(self)


class DPoint(tuple[float, float]):
    """(x, y) in microns."""

    __slots__ = ()

    def __new__(cls, x: float, y: float) -> Self:
        return super().__new__(cls, (float(x), float(y)))

    def __getnewargs__(self) -> tuple[float, float]:
        return tuple(self)


class Box(tuple[int, int, int, int]):
    """Integer (x0, y0, x1, y1) in database units."""

    __slots__ = ()

    def __new__(cls, x0: float, y0: float, x1: float, y1: float) -> Self:
        return super().__new__(cls, (int(x0), int(y0), int(x1), int(y1)))

    def __getnewargs__(self) -> tuple[int, int, int, int]:
        return tuple(self)


class DBox(tuple[float, float, float, float]):
    """(x0, y0, x1, y1) in microns."""

    __slots__ = ()

    def __new__(cls, x0: float, y0: float, x1: float, y1: float) -> Self:
        return super().__new__(cls, (float(x0), float(y0), float(x1), float(y1)))

    def __getnewargs__(self) -> tuple[float, float, float, float]:
        return tuple(self)


class Polygon(list[Point]):
    """Polygon with integer vertices in database units."""

    def __init__(self, points: Iterable[Iterable[float]]) -> None:
        super().__init__(Point(x, y) for x, y in points)


class DPolygon(list[DPoint]):
    """Polygon with vertices in microns."""

    def __init__(self, points: Iterable[Iterable[float]]) -> None:
        super().__init__(DPoint(x, y) for x, y in points)


def _transform(args: tuple[Any, ...]) -> _gdsf.Trans:
    """klayout's ``Trans``/``DTrans`` overloads → the gdsfactory10 ``Trans``."""
    if len(args) == 0:
        return _gdsf.Trans(0.0, 0.0, 0.0, False)
    if len(args) == 2:
        x, y = args
        return _gdsf.Trans(float(x), float(y), 0.0, False)
    if len(args) == 4:
        angle, mirror, x, y = args
        return _gdsf.Trans(float(x), float(y), float(angle), bool(mirror))
    raise TypeError(
        "Trans/DTrans takes (), (x, y) or (angle, mirror, x, y)",
    )


def Trans(*args: Any) -> _gdsf.Trans:
    """klayout's integer transform, as the gdsfactory10 ``Trans``."""
    return _transform(args)


def DTrans(*args: Any) -> _gdsf.Trans:
    """klayout's double transform, as the gdsfactory10 ``Trans``."""
    return _transform(args)


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    raise MigrationError(
        f"gdsfactory.kdb.{name}: gdsfactory10 does not depend on klayout; "
        "use the gdsfactory10 types instead"
    )
