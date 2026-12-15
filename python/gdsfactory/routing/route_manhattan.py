"""The manhattan backbone: kfactory's `place_manhattan`.

`route_manhattan` returns the sharp-corner polyline a router materializes. It is
ported point-for-point from kfactory's `ManhattanRouter` so the straights and
bends match gdsfactory9 and a 1 dbu XOR against them holds.

"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from gdsfactory import _gdsf

from ._trans import _dbu, _Trans, _trans_of, _um

__all__ = ["route_manhattan"]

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
            raise ValueError("the router could not find a route")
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
            raise ValueError("the route is not finished: the ports do not face")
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
