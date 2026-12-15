"""gdsfactory9's ``kdb`` namespace: the simple klayout value types, and stubs.

gdsfactory10 is Rust-native and does not depend on klayout, so most of
``gdsfactory.kdb`` is a namespace stub whose every use raises a
``MigrationError``. The **simple value types** are the exception: ``Box``/``DBox``, ``Trans``/``DTrans``, ``Point``/
``DPoint`` and ``Polygon``/``DPolygon`` carry no engine, gdsfactory10 already models
the transform, and a gdsfactory9 PDK constructs them constantly.

They are a compatibility tier, not mirror re-exports, and they return the plain
values gdsfactory10's APIs take — a tuple or a list of points, not a klayout object with
methods. The engine types (``Region``, ``Layout``, ``Path``, …) stay refused.

"""

from __future__ import annotations

from typing import Any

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


def Point(x: float, y: float) -> tuple[int, int]:  # noqa: N802
    """klayout's integer point, as the ``(x, y)`` pair gdsfactory10 takes."""
    return (int(x), int(y))


def DPoint(x: float, y: float) -> tuple[float, float]:  # noqa: N802
    """klayout's double point, as the ``(x, y)`` pair gdsfactory10 takes."""
    return (float(x), float(y))


def Box(x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:  # noqa: N802
    """klayout's integer box, as the ``(x0, y0, x1, y1)`` gdsfactory10 takes."""
    return (int(x0), int(y0), int(x1), int(y1))


def DBox(
    x0: float, y0: float, x1: float, y1: float
) -> tuple[float, float, float, float]:  # noqa: N802
    """klayout's double box, as the ``(x0, y0, x1, y1)`` gdsfactory10 takes."""
    return (float(x0), float(y0), float(x1), float(y1))


def Polygon(points: Any) -> list[tuple[int, int]]:  # noqa: N802
    """klayout's integer polygon, as the list of points gdsfactory10 takes."""
    return [(int(x), int(y)) for x, y in points]


def DPolygon(points: Any) -> list[tuple[float, float]]:  # noqa: N802
    """klayout's double polygon, as the list of points gdsfactory10 takes."""
    return [(float(x), float(y)) for x, y in points]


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


def Trans(*args: Any) -> _gdsf.Trans:  # noqa: N802
    """klayout's integer transform, as the gdsfactory10 ``Trans``."""
    return _transform(args)


def DTrans(*args: Any) -> _gdsf.Trans:  # noqa: N802
    """klayout's double transform, as the gdsfactory10 ``Trans``."""
    return _transform(args)


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    raise MigrationError(
        f"gdsfactory.kdb.{name}: gdsfactory10 does not depend on klayout; "
        "use the gdsfactory10 types instead"
    )
