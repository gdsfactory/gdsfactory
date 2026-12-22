"""gdsfactory9's ``kdb`` namespace: the simple klayout value types, and stubs.

gdsfactory10 is Rust-native and does not depend on klayout, so most of
``gdsfactory.kdb`` is a namespace stub whose every use raises a
``MigrationError``. The **simple value types** are the exception: ``Box``/``DBox``, ``Trans``/``DTrans``, ``Point``/
``DPoint`` and ``Polygon``/``DPolygon`` carry no engine, gdsfactory10 already models
the transform, and a gdsfactory9 PDK constructs them constantly.

These are lightweight values, not live klayout objects. Keep them intact:
integer coordinates are database units, D-prefixed coordinates are microns.
Both simple transforms count quarter turns, not degrees. The engine types (``Region``, ``Layout``, ``Path``, …) stay refused.

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Self, TypeGuard

from gdsfactory._kcl import kcl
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

    @property
    def x(self) -> int:
        return self[0]

    @property
    def y(self) -> int:
        return self[1]

    def _gdsf_point_um(self) -> tuple[float, float]:
        """Shared by PyO3 point arguments and Python geometry adapters."""
        return kcl.to_um(self.x), kcl.to_um(self.y)

    def __getnewargs__(self) -> tuple[int, int]:
        return tuple(self)


class DPoint(tuple[float, float]):
    """(x, y) in microns."""

    __slots__ = ()

    def __new__(cls, x: float, y: float) -> Self:
        return super().__new__(cls, (float(x), float(y)))

    @property
    def x(self) -> float:
        return self[0]

    @property
    def y(self) -> float:
        return self[1]

    def __getnewargs__(self) -> tuple[float, float]:
        return tuple(self)


class Box(tuple[int, int, int, int]):
    """Integer (x0, y0, x1, y1) in database units."""

    __slots__ = ()

    def __new__(cls, x0: float, y0: float, x1: float, y1: float) -> Self:
        left, right = sorted((int(x0), int(x1)))
        bottom, top = sorted((int(y0), int(y1)))
        return super().__new__(cls, (left, bottom, right, top))

    def __getnewargs__(self) -> tuple[int, int, int, int]:
        return tuple(self)


class DBox(tuple[float, float, float, float]):
    """(x0, y0, x1, y1) in microns."""

    __slots__ = ()

    def __new__(cls, x0: float, y0: float, x1: float, y1: float) -> Self:
        left, right = sorted((float(x0), float(x1)))
        bottom, top = sorted((float(y0), float(y1)))
        return super().__new__(cls, (left, bottom, right, top))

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


def _point_um(point: tuple[float, float]) -> tuple[float, float]:
    if isinstance(point, Point):
        return point._gdsf_point_um()
    return point


def _dbu_points(points: Sequence[object]) -> TypeGuard[Sequence[Point]]:
    if not isinstance(points, Polygon):
        found = False
        for p in points:
            kind = type(p)
            if kind is Point:
                found = True
                break
            if kind is not tuple and kind is not list and isinstance(p, Point):
                found = True
                break
        if not found:
            return False
    if isinstance(points, DPolygon) or not all(isinstance(p, Point) for p in points):
        raise ValueError("cannot mix DBU and micron points in one contour")
    return True


def _points_um(points: Any) -> Any:
    # Do this before NumPy erases the types. Numeric arrays are already µm.
    if isinstance(points, Point):
        return points._gdsf_point_um()
    if isinstance(points, (list, tuple)) and _dbu_points(points):
        return [_point_um(p) for p in points]
    return points


class _Orientation:
    """A fresh transform on each access so mutating one cannot change R90."""

    def __init__(self, angle: int, mirror: bool = False) -> None:
        self.angle = angle
        self.mirror = mirror

    def __get__(self, obj: object, owner: type[_SimpleTransform]) -> _SimpleTransform:
        return owner(self.angle, self.mirror)


class _SimpleTransform:
    """Simple KLayout transforms retain their units until applied."""

    R0, R90, R180, R270 = (_Orientation(i) for i in range(4))
    M0, M45, M90, M135 = (_Orientation(i, True) for i in range(4))
    _point: type[Point] | type[DPoint]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args and isinstance(args[0], _SimpleTransform):
            other, *offset = args
            if type(other) is not type(self):
                raise TypeError("cannot mix Trans and DTrans")
            self._set(other.angle, other.mirror, *offset, **kwargs)
            self.disp = (self.disp.x + other.disp.x, self.disp.y + other.disp.y)
        elif len(args) == 1 and isinstance(args[0], self._point):
            self._set(0, False, *args[0], **kwargs)
        elif len(args) == 2 and not kwargs and not self._rotation_pair(*args):
            self._set(0, False, *args)
        else:
            self._set(*args, **kwargs)

    def _set(
        self, rot: int = 0, mirrx: bool = False, x: float = 0, y: float = 0
    ) -> None:
        self.angle = rot
        self.mirror = bool(mirrx)
        self.disp = (x, y)

    def _rotation_pair(self, first: object, second: object) -> bool:
        raise NotImplementedError

    @property
    def angle(self) -> int:
        return self._angle

    @angle.setter
    def angle(self, value: int) -> None:
        self._angle = int(value) % 4

    @property
    def rot(self) -> int:
        return self.angle + (4 if self.mirror else 0)

    @rot.setter
    def rot(self, value: int) -> None:
        self.angle = value
        self.mirror = bool(value & 4)

    @property
    def disp(self) -> Point | DPoint:
        return self._disp

    @disp.setter
    def disp(self, value: tuple[float, float]) -> None:
        if isinstance(value, (Point, DPoint)) and not isinstance(value, self._point):
            raise TypeError("displacement and transform must use the same units")
        self._disp = self._point(*value)

    def is_mirror(self) -> bool:
        return self.mirror

    def trans(self, point: Point | DPoint) -> Point | DPoint:
        """Apply reflection, quarter turns, then translation in the same units."""
        if not isinstance(point, self._point):
            raise TypeError("point and transform must use the same units")
        x, y = point
        if self.mirror:
            y = -y
        for _ in range(self.angle):
            x, y = -y, x
        return self._point(x + self.disp.x, y + self.disp.y)

    __mul__ = trans


class Trans(_SimpleTransform):
    """Quarter turns, optional reflection, and displacement in DBU."""

    _point = Point

    def _rotation_pair(self, first: object, second: object) -> bool:
        # Trans(1, True) rotates and reflects, but Trans(1, 1) translates.
        return isinstance(second, bool)


class DTrans(_SimpleTransform):
    """Quarter turns, optional reflection, and displacement in microns."""

    _point = DPoint

    def _rotation_pair(self, first: object, second: object) -> bool:
        # KLayout selects (rot, mirrx) for two ints, (x, y) for doubles.
        return (
            isinstance(first, int)
            and isinstance(second, int)
            and (not isinstance(first, bool) or isinstance(second, bool))
        )


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    raise MigrationError(
        f"gdsfactory.kdb.{name}: gdsfactory10 does not depend on klayout; "
        "use the gdsfactory10 types instead"
    )
