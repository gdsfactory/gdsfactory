"""The manhattan backbone: kfactory's `place_manhattan`.

`route_manhattan` returns the sharp-corner polyline a router materializes. It is
ported point-for-point from kfactory's `ManhattanRouter` so the straights and
bends match gdsfactory9 and a 1 dbu XOR against them holds.

"""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from gdsfactory import _gdsf
from gdsfactory._planning import NoRoute

from ._trans import _dbu, _is_placement_port, _Trans, _trans_of, _um

__all__ = [
    "check_ports",
    "plan_handed",
    "plan_points",
    "route_manhattan",
    "validate_points",
]

_ANGLE_180 = 2
_ANGLE_270 = 3


class _Side:
    """One end of a route being built: its transform and the points so far."""

    def __init__(self, router: "_Router", trans: _Trans) -> None:
        self.router = router
        self._t = trans
        self.pts: list[tuple[int, int]] = [trans * (0, 0)]

    @property
    def t(self) -> _Trans:
        return self._t

    @t.setter
    def t(self, value: _Trans) -> None:
        self._t = value

    @property
    def other(self) -> "_Side":
        return self.router.end if self is self.router.start else self.router.start

    @property
    def tv(self) -> tuple[int, int]:
        other = self.other.t
        delta = (other.x - self._t.x, other.y - self._t.y)
        return self._t.inverted().rotate_vector(delta)

    @property
    def ta(self) -> int:
        return (self.other.t.angle - self._t.angle) % 4

    def right(self) -> None:
        self.pts.append(self._t * (self.router.r, 0))
        self._t = self._t * _Trans(self.router.r, -self.router.r, 3)

    def left(self) -> None:
        self.pts.append(self._t * (self.router.r, 0))
        self._t = self._t * _Trans(self.router.r, self.router.r, 1)

    def straight(self, distance: float) -> None:
        self._t = self._t * _Trans(max(int(distance), 0), 0, 0)


class _Router:
    """The manhattan backbone router: kfactory's `ManhattanRouter`."""

    def __init__(self, radius: int, start: _Trans, end: _Trans) -> None:
        self.r = int(radius)
        self.start = _Side(self, start.dup())
        self.end = _Side(self, end.dup())
        self.finished = False

    def auto_route(self, max_try: int = 20) -> list[tuple[int, int]]:
        if self.finished:
            return self.start.pts
        if max_try <= 0:
            raise NoRoute("the router could not find a route")
        x, y = self.start.tv
        y_abs = abs(y)
        ta = self.start.ta
        if ta == 0:
            if y_abs >= 2 * self.r:
                if x > 0:
                    self.start.straight(x)
                if y > 0:
                    self.start.left()
                else:
                    self.start.right()
                return self.auto_route(max_try - 1)
            # ports are close, so route like a P
            if x > 0:
                self.start.straight(2 * self.r - x)
            if y > 0:
                self.start.right()
            else:
                self.start.left()
            return self.auto_route(max_try - 1)
        if ta == _ANGLE_180:
            if y == 0:
                return self.finish()
            if y_abs < 2 * self.r:
                if y > 0:
                    self.start.right()
                else:
                    self.start.left()
                return self.auto_route(max_try - 1)
            if y > 0:
                self.start.left()
            else:
                self.start.right()
            return self.auto_route(max_try - 1)
        # ta is 90 or 270: one is the other with y and right/left flipped
        if ta == _ANGLE_270:
            right, left, y_ = self.start.right, self.start.left, y
        else:
            right, left, y_ = self.start.left, self.start.right, -y
        if x >= self.r and y_ >= self.r:
            self.start.straight(x - self.r)
            left()
            return self.finish()
        if x >= 3 * self.r:
            right()
            return self.auto_route(max_try - 1)
        if y_ >= 3 * self.r:
            self.start.straight(self.r + x)
            left()
            return self.auto_route(max_try - 1)
        if y_ <= -self.r or x <= 0:
            self.start.straight(x + self.r)
            right()
            return self.auto_route(max_try - 1)
        if x < self.r and y_abs < self.r:
            right()
            self.start.straight(self.r - y_)
            left()
        else:
            right()
        return self.auto_route(max_try - 1)

    def finish(self) -> list[tuple[int, int]]:
        if self.start.ta != _ANGLE_180:
            raise NoRoute("the route is not finished: the ports do not face")
        if self.end.pts[-1] != self.start.pts[-1]:
            self.start.pts.extend(reversed(self.end.pts))
        else:
            self.start.pts.extend(reversed(self.end.pts[:-1]))
        self.end.pts = []
        self.finished = True
        return self.start.pts


def _route_manhattan_dbu(
    t1: _Trans,
    t2: _Trans,
    radius: int,
    start: int = 0,
    end: int = 0,
    invert: bool = False,
) -> list[tuple[int, int]]:
    """The backbone at the dbu level, the form the routers compose internally."""
    if invert:
        t1, t2 = t2.dup(), t1.dup()
        start, end = end, start
    router = _Router(int(radius), t1, t2)
    router.start.straight(start)
    router.end.straight(end)
    pts = router.auto_route()
    if invert:
        pts = list(reversed(pts))
    return pts


def route_manhattan(
    port1: _gdsf.Port | SimpleNamespace | tuple[float, float, float],
    port2: _gdsf.Port | SimpleNamespace | tuple[float, float, float],
    radius: float,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    invert: bool = False,
) -> NDArray[np.float64]:
    """kfactory's `place_manhattan` backbone: the sharp-corner polyline, in microns.

    `port1`/`port2` are ports (a `Port` or `(x, y, angle)`) and `radius`,
    `start_straight`, `end_straight` are microns. The points are the backbone of
    a route with 90-degree bends, exactly as kfactory computes it.
    """
    t1, t2 = _trans_of(port1), _trans_of(port2)
    pts = _route_manhattan_dbu(
        t1, t2, _dbu(radius), _dbu(start_straight), _dbu(end_straight), invert
    )
    return np.asarray([(_um(x), _um(y)) for x, y in pts], dtype=np.float64)


type _Endpoint = _gdsf.Port | SimpleNamespace | tuple[float, float, float]
type _Point = tuple[int, int]
type _Arms = tuple[int, int]


def _simple(
    source: _Trans,
    target: _Trans,
    left: _Arms,
    right: _Arms,
    start: int,
    end: int,
    sbend_max_offset: int = 0,
) -> list[_Point] | None:
    """Straight, L, Z or U in the source frame. Dimensions are integer dbu."""
    relative = source.inverted() * target
    x, y = relative.disp()
    a, b = source.disp(), target.disp()
    if relative.angle % 2:
        # Directed intersection. The incoming heading opposes the target.
        entry, exit_length = left if relative.angle == 3 else right
        if x >= max(1, start + entry) and (y if relative.angle == 3 else -y) >= max(
            1, end + exit_length
        ):
            return [a, source * (x, 0), b]
        return None
    if not y:
        return [a, b] if relative.angle == 2 and x >= start + end else None
    first, opposite = (left, right) if y > 0 else (right, left)
    last = opposite if relative.angle == 2 else first
    if abs(y) < first[1] + last[0]:
        # When an S-bend pass is advertised, emit a centered tight step for
        # opposing parallel ports rather than detouring around the jog.
        if (
            relative.angle == 2
            and sbend_max_offset > 0
            and abs(y) < sbend_max_offset
            and x >= max(2, start + end)
        ):
            middle = max(1, start, min(x - max(1, end), x // 2))
            if middle >= start and x - middle >= end and 0 < middle < x:
                return [a, source * (middle, 0), source * (middle, y), b]
        return None
    # Even a zero allowance needs a nonempty leg to establish its heading.
    middle = max(1, start + first[0])
    final = max(1, end + last[1])
    if relative.angle == 2:
        if middle > x - final:
            return None
    else:
        middle = max(middle, x + final)
    return [a, source * (middle, 0), source * (middle, y), b]


def _validate(
    source: _Trans,
    target: _Trans,
    points: list[_Point],
    left: _Arms,
    right: _Arms,
    start: int,
    end: int,
    sbend_max_offset: int = 0,
) -> None:
    """Check the realized path in travel order, including scalar fallbacks."""
    if not points or points[0] != source.disp() or points[-1] != target.disp():
        raise NoRoute("Manhattan path does not reach both endpoints")
    corners = [points[0]]
    headings: list[int] = []
    for x, y in points[1:]:
        dx, dy = x - corners[-1][0], y - corners[-1][1]
        if dx and dy:
            raise NoRoute("Manhattan path has a diagonal leg")
        if not dx and not dy:
            continue
        heading = (0 if dx > 0 else 2) if dx else (1 if dy > 0 else 3)
        if headings and heading == headings[-1]:
            corners[-1] = (x, y)
            continue
        if headings and (heading - headings[-1]) % 4 == 2:
            raise NoRoute("Manhattan path doubles back on itself")
        headings.append(heading)
        corners.append((x, y))
    if not headings:
        return  # Coincident ports.
    if headings[0] != source.angle or headings[-1] != (target.angle + 2) % 4:
        raise NoRoute("Manhattan path does not follow the port headings")
    turn_dirs = [(b - a) % 4 for a, b in zip(headings, headings[1:])]
    turns = [left if d == 1 else right for d in turn_dirs]
    leg_lengths = [
        abs(x1 - x2) + abs(y1 - y2) for (x1, y1), (x2, y2) in zip(corners, corners[1:])
    ]
    # Identify middle legs that form a forward S-bend step allowed by
    # `sbend_max_offset`: two consecutive opposite turns separated by a short leg.
    step_legs: set[int] = set()
    step_turns: set[int] = set()
    if sbend_max_offset > 0:
        for i in range(1, len(leg_lengths) - 1):
            if (
                turn_dirs[i - 1] != turn_dirs[i]
                and 0 < leg_lengths[i] < sbend_max_offset
                and (i - 1) not in step_turns
            ):
                step_legs.add(i)
                step_turns.add(i - 1)
                step_turns.add(i)

    boxes: list[tuple[int, int, int, int]] = []
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(corners, corners[1:])):
        distance = leg_lengths[i]
        if i not in step_legs:
            before = (0 if (i - 1) in step_turns else turns[i - 1][1]) if i else start
            after = (0 if i in step_turns else turns[i][0]) if i < len(turns) else end
            if distance < before + after:
                raise NoRoute(
                    f"Leg {i + 1} is {_um(distance):g} µm; needs {_um(before + after):g} µm "
                    f"({_um(before):g} + {_um(after):g}). Short by {_um(before + after - distance):g} µm."
                )
        # Axis-aligned segments intersect iff both projected intervals touch.
        xmin, xmax = sorted((x1, x2))
        ymin, ymax = sorted((y1, y2))
        if any(
            xmin <= xhi and xlo <= xmax and ymin <= yhi and ylo <= ymax
            for xlo, ylo, xhi, yhi in boxes[:-1]
        ):
            raise NoRoute("Manhattan path intersects itself")
        boxes.append((xmin, ymin, xmax, ymax))


def _crosses_itself(points: NDArray[np.float64]) -> bool:
    """Whether two legs of a Manhattan path that do not follow each other touch."""
    corners: list[tuple[float, float]] = []
    for x, y in points.tolist():
        if corners and corners[-1] == (x, y):
            continue
        if len(corners) > 1 and (
            corners[-2][0] == corners[-1][0] == x
            or corners[-2][1] == corners[-1][1] == y
        ):
            corners.pop()
        corners.append((x, y))
    boxes = [
        (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        for (x1, y1), (x2, y2) in zip(corners, corners[1:])
    ]
    return any(
        a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
        for i, a in enumerate(boxes)
        for b in boxes[i + 2 :]
    )


def check_ports(port1: _Endpoint, port2: _Endpoint) -> None:
    """Do not silently round the headings of a modern planning request."""
    for port in (port1, port2):
        angle = port.angle if _is_placement_port(port) else port[2]
        if angle % 90:
            raise NoRoute("Manhattan path requires cardinal port headings")


def validate_points(
    port1: _Endpoint,
    port2: _Endpoint,
    points: Iterable[tuple[float, float]] | np.ndarray,
    arms: tuple[float, float],
    start_straight: float = 0.0,
    end_straight: float = 0.0,
) -> None:
    """Check a planner's result without altering its chosen path, in microns."""
    check_ports(port1, port2)
    pair = (_dbu(arms[0]), _dbu(arms[1]))
    start, end = _dbu(start_straight), _dbu(end_straight)
    _validate(
        _trans_of(port1),
        _trans_of(port2),
        [(_dbu(x), _dbu(y)) for x, y in points],
        pair,
        pair,
        start,
        end,
    )


def plan_points(
    port1: _Endpoint,
    port2: _Endpoint,
    arms: tuple[float, float],
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    invert: bool = False,
    sbend_max_offset: float = 0.0,
) -> list[tuple[float, float]]:
    """Plan with an ordered (entry, exit) allowance in microns for either hand."""
    return _plan_handed(
        port1,
        port2,
        arms,
        arms,
        start_straight,
        end_straight,
        invert,
        sbend_max_offset,
    )


def plan_handed(
    port1: _Endpoint,
    port2: _Endpoint,
    left_arms: tuple[float, float],
    right_arms: tuple[float, float],
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    invert: bool = False,
    sbend_max_offset: float = 0.0,
) -> list[tuple[float, float]]:
    """Plan with distinct ordered ``(entry, exit)`` footprints per turn hand."""
    return _plan_handed(
        port1,
        port2,
        left_arms,
        right_arms,
        start_straight,
        end_straight,
        invert,
        sbend_max_offset,
    )


def _plan_handed(
    port1: _Endpoint,
    port2: _Endpoint,
    left_arms: tuple[float, float],
    right_arms: tuple[float, float],
    start_straight: float,
    end_straight: float,
    invert: bool = False,
    sbend_max_offset: float = 0.0,
) -> list[tuple[float, float]]:
    check_ports(port1, port2)
    source, target = _trans_of(port1), _trans_of(port2)
    left, right = (
        (_dbu(left_arms[0]), _dbu(left_arms[1])),
        (_dbu(right_arms[0]), _dbu(right_arms[1])),
    )
    start, end = _dbu(start_straight), _dbu(end_straight)
    sbend = _dbu(sbend_max_offset)
    points = None
    if source.disp() == target.disp():
        points = [source.disp()]
    elif left != right or left[0] != left[1] or not left[0] or sbend > 0:
        if invert:
            # Reversing traversal exchanges hands *and* input/output arms.
            points = _simple(target, source, right[::-1], left[::-1], end, start, sbend)
            if points is not None:
                points.reverse()
        else:
            points = _simple(source, target, left, right, start, end, sbend)
    if points is None:
        points = _route_manhattan_dbu(
            source, target, max(1, *left, *right), start, end, invert
        )
    _validate(source, target, points, left, right, start, end, sbend)
    return [(_um(x), _um(y)) for x, y in points]
