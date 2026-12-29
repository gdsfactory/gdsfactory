"""kfactory's `route_smart` backbone: the bbox-aware bundle router.

The optical `route_bundle` and the electrical `route_bundle` both route with
kfactory's `route_smart`: a bundle of `ManhattanRouter`s is placed around the
start and end bounding boxes, then each is `auto_route`d. `place_manhattan`
(the optical `route_single` backbone) is not enough when a port must leave its
cell's box, so the electrical and fiber-array routers use this. Ported
point-for-point (dbu arithmetic) so their output is XOR-clean.

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from types import SimpleNamespace
from typing import Protocol, Self

from gdsfactory._gdsf import Port
from gdsfactory._planning import NoRoute

from ._trans import _Trans, _trans_of

_ANGLE_180 = 2
_ANGLE_270 = 3


class _Box:
    """A KLayout box: two opposite corners, empty when inverted."""

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(
        self,
        p1: tuple[float, float] | None = None,
        p2: tuple[float, float] | None = None,
    ) -> None:
        if p1 is None:
            self.x0 = self.y0 = 0
            self.x1 = self.y1 = -1
        else:
            assert p2 is not None
            self.x0 = min(int(p1[0]), int(p2[0]))
            self.x1 = max(int(p1[0]), int(p2[0]))
            self.y0 = min(int(p1[1]), int(p2[1]))
            self.y1 = max(int(p1[1]), int(p2[1]))

    @classmethod
    def from_dbu(cls, x0: int, y0: int, x1: int, y1: int) -> Self:
        box = cls()
        box.x0, box.y0, box.x1, box.y1 = int(x0), int(y0), int(x1), int(y1)
        return box

    @property
    def left(self) -> int:
        return self.x0

    @property
    def right(self) -> int:
        return self.x1

    @property
    def bottom(self) -> int:
        return self.y0

    @property
    def top(self) -> int:
        return self.y1

    def empty(self) -> bool:
        return self.x0 > self.x1 or self.y0 > self.y1

    def dup(self) -> "_Box":
        return _Box.from_dbu(self.x0, self.y0, self.x1, self.y1)

    def center(self) -> tuple[int, int]:
        return ((self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2)

    def contains(self, point: tuple[float, float]) -> bool:
        if self.empty():
            return False
        return self.x0 <= point[0] <= self.x1 and self.y0 <= point[1] <= self.y1

    def enlarged(self, distance: int) -> "_Box":
        box = _Box.from_dbu(
            self.x0 - distance,
            self.y0 - distance,
            self.x1 + distance,
            self.y1 + distance,
        )
        return box

    def transformed(self, trans: _Trans) -> "_Box":
        corners = [trans * (self.x0, self.y0), trans * (self.x1, self.y1)]
        return _Box(corners[0], corners[1])

    def __and__(self, other: "_Box") -> "_Box":
        if self.empty() or other.empty():
            return _Box()
        return _Box.from_dbu(
            max(self.x0, other.x0),
            max(self.y0, other.y0),
            min(self.x1, other.x1),
            min(self.y1, other.y1),
        )

    def __iadd__(self, other: _Box | tuple[int, int]) -> Self:
        if isinstance(other, _Box):
            if other.empty():
                return self
            if self.empty():
                self.x0, self.y0, self.x1, self.y1 = (
                    other.x0,
                    other.y0,
                    other.x1,
                    other.y1,
                )
                return self
            self.x0 = min(self.x0, other.x0)
            self.y0 = min(self.y0, other.y0)
            self.x1 = max(self.x1, other.x1)
            self.y1 = max(self.y1, other.y1)
            return self
        point = other
        if self.empty():
            self.x0 = self.x1 = int(point[0])
            self.y0 = self.y1 = int(point[1])
        else:
            self.x0 = min(self.x0, int(point[0]))
            self.x1 = max(self.x1, int(point[0]))
            self.y0 = min(self.y0, int(point[1]))
            self.y1 = max(self.y1, int(point[1]))
        return self

    def __add__(self, other: _Box | tuple[int, int]) -> _Box:
        result = self.dup()
        result += other
        return result


class _Side:
    """One end of a `_Router`: its transform and the points so far."""

    def __init__(
        self, router: "_Router", trans: _Trans, pts: list[tuple[int, int]] | None = None
    ) -> None:
        self.router = router
        self._t = trans
        self.pts = [tuple(p) for p in pts] if pts else [trans.disp()]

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
        delta = (self.other.t.x - self.t.x, self.other.t.y - self.t.y)
        return self.t.inverted().rotate_vector(delta)

    @property
    def ta(self) -> int:
        return (self.other.t.angle - self.t.angle) % 4

    def right(self) -> None:
        self.pts.append(self.t * (self.router.r, 0))
        self._t = self._t * _Trans(self.router.r, -self.router.r, 3)

    def left(self) -> None:
        self.pts.append(self.t * (self.router.r, 0))
        self._t = self._t * _Trans(self.router.r, self.router.r, 1)

    def straight(self, distance: int) -> None:
        self._t = self._t * _Trans(max(int(distance), 0), 0, 0)

    def straight_nobend(self, distance: int) -> None:
        self._t = self._t * _Trans(max(int(distance) - self.router.r, 0), 0, 0)

    def reset(self) -> None:
        self.pts = [self.t.disp()]

    def path_length(self) -> int:
        length = 0
        for i in range(1, len(self.pts)):
            a, b = self.pts[i - 1], self.pts[i]
            length += abs(b[0] - a[0]) + abs(b[1] - a[1])
        return length


class _Step(Protocol):
    def execute(self, side: _Side, include_bend: bool, /) -> None: ...


class _Router:
    """kfactory's `ManhattanRouter`: the router state `route_smart` builds."""

    def __init__(
        self,
        r: int,
        separation: int,
        start: _Trans,
        end: _Trans,
        start_steps: int | Sequence[_Step] = (),
        end_steps: int | Sequence[_Step] = (),
        width: int = 0,
        start_index: int = 0,
        end_index: int = 0,
    ) -> None:
        self.r = int(r)
        self.separation = int(separation)
        self.width = int(width)
        self.start_index = start_index
        self.end_index = end_index
        self.error: str | None = None
        self.allow_sbends = False
        self.start_transformation = start.dup()
        self.end_transformation = end.dup()
        start = start.dup()
        end = end.dup()
        self.start = _Side(self, start)
        self.end = _Side(self, end)
        for side, steps in ((self.start, start_steps), (self.end, end_steps)):
            if isinstance(steps, int):
                side.straight(steps)
            else:
                for step in steps:
                    step.execute(side, False)

    @property
    def finished(self) -> bool:
        return getattr(self, "_finished", False)

    @finished.setter
    def finished(self, value: bool) -> None:
        self._finished = value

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
                self.start.right() if y > 0 else self.start.left()
                return self.auto_route(max_try - 1)
            self.start.left() if y > 0 else self.start.right()
            return self.auto_route(max_try - 1)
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


def route_to_bbox(
    routers: Iterable[_Side], bbox: _Box, separation: int, bbox_routing: str
) -> None:
    """Extend each router's start straight out to `bbox`, as kfactory's does."""
    if bbox.empty():
        return
    if bbox_routing == "minimal":
        directive = bbox.dup()
        for router in routers:
            hw1 = router.router.width // 2 + separation
            directive += router.t * (router.router.r - hw1, 0)
        for router in routers:
            hw1 = router.router.width // 2 + separation
            match router.t.angle:
                case 0:
                    router.straight_nobend(directive.right + hw1 - router.t.x)
                case 1:
                    router.straight_nobend(directive.top + hw1 - router.t.y)
                case 2:
                    router.straight_nobend(-directive.left + hw1 + router.t.x)
                case _:
                    router.straight_nobend(-directive.bottom + hw1 + router.t.y)
    elif bbox_routing == "full":
        for router in routers:
            hw1 = max(router.router.width // 2 + separation - router.router.r, 0)
            match router.t.angle:
                case 0:
                    router.straight(bbox.right + hw1 - router.t.x)
                case 1:
                    router.straight(bbox.top + hw1 - router.t.y)
                case 2:
                    router.straight(-bbox.left + hw1 + router.t.x)
                case _:
                    router.straight(-bbox.bottom + hw1 + router.t.y)
    else:
        raise ValueError(f"routing mode {bbox_routing=} is not supported")


def _sort_routers(routers: list[_Router]) -> list[_Router]:
    angle = routers[0].end.t.angle
    if angle == 0:
        return sorted(routers, key=lambda router: -router.end.t.y)
    if angle == 1:
        return sorted(routers, key=lambda router: router.end.t.x)
    if angle == 2:
        return sorted(routers, key=lambda router: router.end.t.y)
    return sorted(routers, key=lambda router: -router.end.t.x)


def _route_p(sorted_routers: list[_Router], start_bbox: _Box, separation: int) -> None:
    _route_p_side(sorted_routers, start_bbox, separation, reverse_order=False)
    _route_p_side(sorted_routers, start_bbox, separation, reverse_order=True)


def _route_p_side(
    sorted_routers: list[_Router],
    start_bbox: _Box,
    separation: int,
    reverse_order: bool,
) -> None:
    box = _Box()
    extend = 0
    ordered = list(reversed(sorted_routers)) if reverse_order else list(sorted_routers)
    i = 0
    for i, router in enumerate(ordered):
        if router.start.ta == 0:
            v = router.start.tv
            br = router.r
            p1 = (router.start.t.x, router.start.t.y)
            if not box.empty():
                if router.start.t.angle in (0, 2):
                    contains_p = box.contains((box.left, p1[1]))
                else:
                    contains_p = box.contains((p1[0], box.bottom))
            else:
                contains_p = box.contains(p1)
            ws = router.width // 2 + separation
            if reverse_order:
                comparison = v[1] >= 0
                d_p = (br, -(br + ws))
            else:
                comparison = v[1] < 0
                d_p = (br, br + ws)
            if contains_p or (abs(v[1]) < 2 * br and comparison):
                route_to_bbox([router.start], start_bbox, separation, "full")
                box += _Box(p1, router.start.t * d_p).enlarged(
                    router.width // 2 + separation
                )
                extend += 1
            else:
                _box = start_bbox.dup()
                for j in range(i - 1, i - extend - 1, -1):
                    other = ordered[j]
                    route_to_bbox([other.start], _box, separation, "full")
                    v = other.start.tv
                    _box += other.start.t * (other.width + separation, 0)
                    if v[1] < 0:
                        other.start.left()
                        other.start.right()
                    else:
                        other.start.right()
                        other.start.left()
                box = _Box()
                extend = 0
        else:
            _box = start_bbox.dup()
            for j in range(i - 1, i - extend - 1, -1):
                other = ordered[j]
                route_to_bbox([other.start], _box, separation, "full")
                v = other.start.tv
                _box += other.start.t * (other.width + separation, 0)
                if v[1] < 0:
                    other.start.left()
                    other.start.right()
                else:
                    other.start.right()
                    other.start.left()
            box = _Box()
            extend = 0
    _box = start_bbox.dup()
    for j in range(i, i - extend, -1):
        other = ordered[j]
        route_to_bbox([other.start], _box, separation, "full")
        v = other.start.tv
        _box += other.start.t * (other.width + separation, 0)
        if v[1] < 0:
            other.start.left()
            other.start.right()
        else:
            other.start.right()
            other.start.left()


def _route_group(
    router_groups: list[list[_Router]],
    separation: int,
    bbox: _Box,
    reverse: bool = False,
) -> None:
    for router_group in router_groups:
        delta = 0
        routers = reversed(router_group) if reverse else iter(router_group)
        for router in routers:
            if not router.finished:
                router.start.straight(delta)
                delta += router.width + separation
                router.auto_route()


def _route_to_side(
    routers: Iterable[_Side],
    clockwise: bool,
    bbox: _Box,
    separation: int,
    bbox_routing: str = "minimal",
    allow_sbends: bool = False,
) -> _Box:
    bbox = bbox.dup()

    def sort_route(side: _Side) -> int:
        y = (_Trans(0, 0, -side.t.angle) * (side.t.x, side.t.y))[1]
        return -y if clockwise else y

    for side in sorted(routers, key=sort_route):
        hw1 = side.router.width // 2
        hw2 = side.router.width - hw1
        match side.t.angle:
            case 0:
                s = bbox.right + hw1 + separation - side.t.x - side.router.r
            case 1:
                s = bbox.top + hw1 + separation - side.t.y - side.router.r
            case 2:
                s = side.t.x - (bbox.left - hw1 - separation) - side.router.r
            case _:
                s = side.t.y - (bbox.bottom - hw1 - separation) - side.router.r
        side.straight(s)
        x, y = side.tv
        if clockwise:
            if side.ta == 3:
                if x >= side.router.r:
                    side.straight_nobend(x)
                elif x > -side.router.r and not allow_sbends:
                    side.straight(side.router.r + x)
            elif side.ta == 0 and x > 0:
                side.straight(x)
            if not (y == 0 and side.ta == _ANGLE_180 and x > 0):
                side.left()
            bbox += side.t * (0, -hw2)
        else:
            if side.ta == 1:
                if x >= side.router.r:
                    side.straight_nobend(x)
                elif x > -side.router.r and not allow_sbends:
                    side.straight(side.router.r + x)
            elif side.ta == 0 and x > 0:
                side.straight(x)
            if not (y == 0 and side.ta == _ANGLE_180 and x > 0):
                side.right()
            bbox += side.t * (0, hw2)
    return bbox


def route_loosely(
    routers: list[_Router],
    separation: int,
    bbox_routing: str,
    start_bbox: _Box | None = None,
    end_bbox: _Box | None = None,
    allow_sbend: bool = False,
) -> None:
    if start_bbox is None:
        start_bbox = _Box()
    if end_bbox is None:
        end_bbox = _Box()
    router_start_box = start_bbox.dup()
    if not routers:
        return
    angle = (routers[0].end.t.angle - 2) % 4
    sorted_routers = _sort_routers(routers)
    routers_per_angle = {0: [], 1: [], 2: [], 3: []}
    route_to_bbox(
        (r.start for r in sorted_routers), start_bbox, separation, bbox_routing
    )
    for router in sorted_routers:
        routers_per_angle[(router.start.t.angle - angle + 2) % 4].append(router)

    def route_one_angle(key: int, clockwise: bool, reverse: bool) -> None:
        nonlocal router_start_box
        group = (
            list(reversed(routers_per_angle[key]))
            if reverse
            else list(routers_per_angle[key])
        )
        if not group:
            return
        delta = -group[0].width // 2
        for router in group:
            route_to_bbox([router.start], router_start_box, separation, bbox_routing)
            x, y = router.start.tv
            s = max(router.r, router.width + separation)
            if x >= s:
                router.auto_route()
                continue
            delta += router.width // 2
            router.start.straight(s + x)
            router_start_box += router.start.t * (router.width + separation, 0)
            router.start.left() if clockwise else router.start.right()
            route_to_bbox([router.start], router_start_box, separation, bbox_routing)
            router_start_box += router.start.t * (
                router.r + router.width + separation,
                0,
            )
            delta += router.width - router.width // 2 + separation

    route_one_angle(1, clockwise=True, reverse=True)
    route_one_angle(3, clockwise=False, reverse=False)

    reverse_groups = []
    forward_groups = []
    s = 0
    group = []
    group_bbox = _Box()
    for router in sorted_routers:
        x, y = router.start.tv
        if y == 0:
            if group:
                (reverse_groups if s == -1 else forward_groups).append(group)
                group = []
            router.auto_route()
            s = 0
        elif y > 0:
            r_bbox = _Box(
                (router.start.t.x, router.start.t.y), (router.end.t.x, router.end.t.y)
            ).enlarged(router.width)
            if s == -1:
                if group:
                    reverse_groups.append(group)
                group = []
                group_bbox = r_bbox
            elif s == 0:
                if group:
                    reverse_groups.append(group)
                group = []
            if not (r_bbox & group_bbox.enlarged(separation)).empty():
                group_bbox += r_bbox
                group.append(router)
            else:
                if group:
                    forward_groups.append(group)
                group = [router]
                group_bbox = r_bbox
            s = 1
        else:
            r_bbox = _Box(
                (router.start.t.x, router.start.t.y), (router.end.t.x, router.end.t.y)
            ).enlarged(router.width)
            if s in (1, 0):
                if group:
                    forward_groups.append(group)
                group = [router]
                group_bbox = r_bbox
            if not (r_bbox & group_bbox.enlarged(separation)).empty():
                group_bbox += r_bbox
                group.append(router)
            else:
                if group:
                    reverse_groups.append(group)
                group = [router]
                group_bbox = r_bbox
            s = -1
    if s == 1 and group:
        forward_groups.append(group)
    elif s == -1 and group:
        reverse_groups.append(group)
    _route_group(forward_groups, separation, start_bbox, reverse=True)
    _route_group(reverse_groups, separation, start_bbox, reverse=False)


def _sort_trans_bank(transformations: list[_Trans]) -> list[_Trans]:
    if not transformations:
        return []
    angle = transformations[0].angle
    if angle == 0:
        return sorted(transformations, key=lambda t: t.y)
    if angle == 1:
        return sorted(transformations, key=lambda t: -t.x)
    if angle == 2:
        return sorted(transformations, key=lambda t: -t.y)
    return sorted(transformations, key=lambda t: t.x)


def _sort_transformations(
    transformations: list[_Trans],
    target_side: int,
    box: _Box,
    split: int,
    clockwise: bool,
) -> list[_Trans]:
    by_dir = {0: [], 1: [], 2: [], 3: []}
    for trans in transformations:
        by_dir[trans.angle].append(trans)
    back_angle = (target_side + 2) % 4
    back = by_dir[back_angle]
    start_transformations = []
    end_transformations = []
    if back:
        center = box.center()
        if split == -1:
            start_transformations = _sort_trans_bank(back)
        elif split == 0:
            if back_angle in (0, 2):
                start_transformations = _sort_trans_bank(
                    [t for t in back if t.y < center[1]]
                )
                end_transformations = _sort_trans_bank(
                    [t for t in back if t.y >= center[1]]
                )
            else:
                start_transformations = _sort_trans_bank(
                    [t for t in back if t.x < center[0]]
                )
                end_transformations = _sort_trans_bank(
                    [t for t in back if t.x >= center[0]]
                )
            end_transformations.reverse()
        else:
            end_transformations = _sort_trans_bank(back)
    for delta in (-1, 0, 1):
        start_transformations.extend(
            _sort_trans_bank(by_dir[(target_side + delta) % 4])
        )
    transformations = start_transformations + end_transformations
    if not clockwise:
        transformations.reverse()
    return transformations


def _bank_box(bank: list[_Trans]) -> _Box:
    box = _Box()
    for ts in bank:
        box += ts.disp()
    return box


def ordered_banks(
    starts: list[_Trans],
    ends: list[_Trans],
    start_box: _Box | None = None,
    end_box: _Box | None = None,
) -> tuple[list[_Trans], list[_Trans]]:
    """Order the two banks independently, before a route is attempted."""
    if not ends:
        return [], []
    start_box = start_box or _bank_box(starts)
    end_box = end_box or _bank_box(ends)
    end_side = ends[0].angle
    axis = end_side % 2
    delta = start_box.center()[axis] - end_box.center()[axis]
    same_side = delta < 0 if end_side < 2 else delta > 0
    start_side = end_side if same_side else (end_side + 2) % 4
    return (
        _sort_transformations(starts, start_side, start_box, 1, True),
        _sort_transformations(ends, end_side, end_box, 1, False),
    )


def _lane_boxes(router: _Router) -> list[_Box]:
    """The area each leg of a routed lane covers, corners filled, ends flush."""
    half = router.width // 2
    points = router.start.pts
    last = len(points) - 2
    boxes = []
    for i, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
        dx, dy = (bx > ax) - (bx < ax), (by > ay) - (by < ay)
        head = half if i > 0 else 0
        tail = half if i < last else 0
        leg = _Box((ax - dx * head, ay - dy * head), (bx + dx * tail, by + dy * tail))
        side = (half * abs(dy), half * abs(dx))
        boxes.append(
            _Box.from_dbu(
                leg.x0 - side[0], leg.y0 - side[1], leg.x1 + side[0], leg.y1 + side[1]
            )
        )
    return boxes


def _overlap(a: Sequence[_Box], b: Sequence[_Box]) -> _Box:
    """The bounding box of the area two sets of boxes share, touching aside."""
    shared = _Box()
    for left in a:
        for right in b:
            common = left & right
            if common.x0 < common.x1 and common.y0 < common.y1:
                shared += common
    return shared


def _reach_obstacles(box: _Box, bboxes: Sequence[_Box]) -> _Box:
    """`box` extended by the obstacles it touches and those connected to them."""
    result = box.dup()
    pending = list(bboxes)
    reached = [box]
    while reached and pending:
        current = reached.pop()
        remaining = []
        for obstacle in pending:
            if (obstacle & current).empty():
                remaining.append(obstacle)
            else:
                result += obstacle
                reached.append(obstacle)
        pending = remaining
    return result


def _with_obstacles(box: _Box, bboxes: Sequence[_Box]) -> _Box:
    """As `_reach_obstacles`, but only if `box` overlaps one, touching aside."""
    if _overlap([box], bboxes).empty():
        return box.dup()
    return _reach_obstacles(box, bboxes)


def _group_lanes(
    all_routers: list[_Router],
    router_bboxes: list[_Box],
    separation: int,
    bboxes: Sequence[_Box],
) -> list[list[_Router]]:
    """Split the lanes into the groups whose boxes interact.

    Lanes that leave one obstacle on different sides interact through it.
    """
    if bboxes:
        router_bboxes = [_with_obstacles(b, bboxes) for b in router_bboxes]
    complete_bbox = router_bboxes[0].dup()
    bundled_bboxes = []
    bundled_routers = [[all_routers[0]]]
    bundle = bundled_routers[0]
    bundle_bbox = complete_bbox.dup()
    for router, bbox in zip(all_routers[1:], router_bboxes[1:]):
        dbrbox = bbox.enlarged(separation + router.width // 2)
        overlap_box = dbrbox & bundle_bbox
        if overlap_box.empty():
            if (dbrbox & complete_bbox).empty():
                bundled_bboxes.append(bundle_bbox)
                bundle_bbox = bbox.dup()
                bundle = [router]
                bundled_routers.append(bundle)
            else:
                for i in range(len(bundled_bboxes)):
                    if not (dbrbox & bundled_bboxes[i]).empty():
                        bundled_routers[i].append(router)
                        bundled_bboxes[i] = bundled_bboxes[i] + bbox
                        # The last block is still pending. Replacing it here
                        # would merge an unrelated block on interleaved input.
                        break
                else:
                    bundled_bboxes.append(bundle_bbox)
                    bundle_bbox = bbox.dup()
                    bundle = [router]
                    bundled_routers.append(bundle)
                    continue
        else:
            bundle.append(router)
            bundle_bbox += bbox
        complete_bbox += bbox
    bundled_bboxes.append(bundle_bbox)

    merge_bboxes = []
    for i in range(len(bundled_bboxes)):
        for j in range(i):
            if not (bundled_bboxes[j] & bundled_bboxes[i]).empty():
                merge_bboxes.append((i, j))
                break
    for i, j in reversed(merge_bboxes):
        bundled_bboxes[j] = bundled_bboxes[i] + bundled_bboxes[j]
        bundled_routers[j] = bundled_routers[i] + bundled_routers[j]
    for i, _ in reversed(merge_bboxes):
        del bundled_bboxes[i]
        del bundled_routers[i]
    return bundled_routers


_OVERLAP_RETRIES = 5


def _bundle_block(
    all_routers: list[_Router],
    widths: Sequence[float],
    separation: int,
    bend90_radius: int,
    bbox_routing: str,
    bboxes: Sequence[_Box] = (),
    collect_errors: bool = False,
) -> list[_Router]:
    """The bundle grouping and routing shared by both `route_smart` paths.

    Lanes are grouped by the box between their ports. A lane that detours leaves
    that box, so groups whose lanes ran into each other are routed again as one.
    """
    router_bboxes = [
        _Box((r.start.t.x, r.start.t.y), (r.end.t.x, r.end.t.y)).enlarged(r.width // 2)
        for r in all_routers
    ]

    def route_block(router_bundle: list[_Router]) -> None:
        sorted_routers = _sort_routers(router_bundle)
        angle = router_bundle[0].end.t.angle
        r = router_bundle[0]
        end_angle = r.end.t.angle
        re = router_bundle[-1]
        start_bbox = _Box(r.start.pts[0], (re.start.t.x, re.start.t.y))
        end_bbox = _Box(r.end.pts[0], (re.end.t.x, re.end.t.y))
        start_bbox += re.start.t * (-1, 0)
        end_bbox += re.end.t * (-1, 0)
        _route_p(sorted_routers, start_bbox, separation)
        for r in router_bundle:
            start_bbox += _Box(
                r.start.pts[0], (r.start.t.x, r.start.t.y)
            ) + _Box.from_dbu(0, -r.width // 2, 0, r.width // 2).transformed(r.start.t)
            end_bbox += _Box(r.end.pts[0], (r.end.t.x, r.end.t.y)) + _Box.from_dbu(
                0, -r.width // 2, 0, r.width // 2
            ).transformed(r.end.t)
            if r.end.t.angle != end_angle:
                raise NoRoute("all end ports must have the same angle")
        if bbox_routing == "minimal":
            route_to_bbox(
                (r.start for r in sorted_routers), start_bbox, separation, "full"
            )
            route_to_bbox((r.end for r in sorted_routers), end_bbox, separation, "full")
        if bboxes:
            start_bbox = _reach_obstacles(start_bbox, bboxes)
            end_bbox = _reach_obstacles(end_bbox, bboxes)
        route_to_bbox(
            (r.start for r in sorted_routers), start_bbox, separation, bbox_routing
        )
        route_to_bbox(
            (r.end for r in sorted_routers), end_bbox, separation, bbox_routing
        )
        bb_start2end = start_bbox.transformed(_Trans(0, 0, -angle))
        bb_end2start = end_bbox.transformed(_Trans(0, 0, -angle))
        if bb_start2end.left - bb_end2start.right > bend90_radius + sum(widths):
            target_angle = (angle - 2) % 4
        else:
            target_angle = angle
            end_routers = [r.end for r in sorted_routers]
            average = (0, 0)
            for side in end_routers:
                average = (average[0] + side.tv[0], average[1] + side.tv[1])
            route_to_bbox(end_routers, end_bbox, separation, bbox_routing)
            _route_to_side(
                end_routers,
                clockwise=average[1] > 0,
                bbox=end_bbox,
                separation=separation,
                bbox_routing=bbox_routing,
            )
            _route_to_side(
                end_routers,
                clockwise=average[1] > 0,
                bbox=end_bbox,
                separation=separation,
                bbox_routing=bbox_routing,
            )

        router_groups = []
        group_angle = None
        current_group = []
        for router in sorted_routers:
            ang = router.start.t.angle
            if ang != group_angle:
                if group_angle is not None:
                    router_groups.append(
                        ((group_angle - target_angle) % 4, current_group)
                    )
                group_angle = ang
                current_group = []
            current_group.append(router)
        if group_angle is not None:
            router_groups.append(((group_angle - target_angle) % 4, current_group))
        total_bbox = start_bbox.dup()

        if len(router_groups) > 1:
            rg_angles = [group[0] for group in router_groups]
            traverses0 = False
            a = rg_angles[0]
            for other in rg_angles[1:]:
                if other == 0:
                    continue
                if other <= a:
                    traverses0 = True
                a = other
            angle = rg_angles[0]
            i = 0
            if traverses0 or rg_angles[-1] in (0, 3):
                clockwise_routers = router_groups[0][1].copy()
                for i in range(1, len(router_groups)):
                    new_angle, new_routers = router_groups[i]
                    a = angle
                    if clockwise_routers:
                        while (
                            (a not in (new_angle, 0))
                            if traverses0
                            else (a != new_angle)
                        ):
                            a = (a + 1) % 4
                            total_bbox += _route_to_side(
                                [router.start for router in clockwise_routers],
                                clockwise=True,
                                bbox=start_bbox,
                                separation=separation,
                            )
                    if new_angle <= angle:
                        if new_angle != 0:
                            i -= 1
                        break
                    clockwise_routers.extend(new_routers)
                    angle = new_angle
                else:
                    a = angle
                    while a != 0:
                        a = (a + 1) % 4
                        total_bbox += _route_to_side(
                            [router.start for router in clockwise_routers],
                            clockwise=True,
                            bbox=start_bbox,
                            separation=separation,
                        )
            if i < len(router_groups) - 1:
                angle = rg_angles[-1]
                anticlockwise_routers = router_groups[-1][1].copy()
                n = i
                for i in reversed(range(n, len(router_groups) - 1)):
                    new_angle, new_routers = router_groups[i]
                    a = angle
                    if anticlockwise_routers:
                        while a not in (new_angle, 0):
                            a = (a - 1) % 4
                            total_bbox += _route_to_side(
                                [router.start for router in anticlockwise_routers],
                                clockwise=False,
                                bbox=start_bbox,
                                separation=separation,
                            )
                    if new_angle == 0:
                        anticlockwise_routers.extend(new_routers)
                        break
                    if new_angle >= angle:
                        break
                    anticlockwise_routers.extend(new_routers)
                    angle = new_angle
                else:
                    a = angle
                    while a != 0:
                        a = (a - 1) % 4
                        total_bbox += _route_to_side(
                            [router.start for router in anticlockwise_routers],
                            clockwise=False,
                            bbox=start_bbox,
                            separation=separation,
                        )
            route_to_bbox(
                [router.start for router in sorted_routers],
                total_bbox,
                separation,
                bbox_routing,
            )
            route_loosely(
                sorted_routers,
                separation=separation,
                start_bbox=total_bbox,
                end_bbox=end_bbox,
                bbox_routing=bbox_routing,
            )
        else:
            routers = router_groups[0][1]
            r = routers[0]
            if (target_angle - r.start.t.angle) % 4 == 2:
                total_bbox = _route_to_side(
                    [r.start for r in routers],
                    clockwise=routers[0].start.tv[1] > 0,
                    bbox=total_bbox,
                    separation=separation,
                )
                total_bbox = _route_to_side(
                    [r.start for r in routers],
                    clockwise=routers[0].start.tv[1] > 0,
                    bbox=total_bbox,
                    separation=separation,
                )
            route_to_bbox(
                [router.start for router in router_bundle],
                total_bbox,
                separation,
                bbox_routing,
            )
            route_loosely(
                routers,
                separation=separation,
                start_bbox=total_bbox,
                end_bbox=end_bbox,
                bbox_routing=bbox_routing,
            )

    fresh = [(r.start.t, r.start.pts[:], r.end.t, r.end.pts[:]) for r in all_routers]
    index = {id(router): i for i, router in enumerate(all_routers)}
    for attempt in range(_OVERLAP_RETRIES):
        if attempt:
            for router, (start, start_pts, end, end_pts) in zip(all_routers, fresh):
                router.start.t, router.start.pts = start, start_pts[:]
                router.end.t, router.end.pts = end, end_pts[:]
                router.finished = False
                router.error = None
        groups = _group_lanes(all_routers, router_bboxes, separation, bboxes)
        for group in groups:
            try:
                route_block(group)
            except NoRoute as error:
                if not collect_errors:
                    raise
                # The block shares a floorplan; a partial search cannot be used.
                for router in group:
                    router.error = str(error)
        if len(groups) == 1 or attempt + 1 == _OVERLAP_RETRIES:
            break
        drawn = [
            [box for r in group if r.error is None for box in _lane_boxes(r)]
            for group in groups
        ]
        extents = [sum(boxes, _Box()) for boxes in drawn]
        clash = False
        for i, group in enumerate(groups):
            for j in range(i):
                if (extents[i] & extents[j]).empty():
                    continue
                shared = _overlap(drawn[i], drawn[j])
                if shared.empty():
                    continue
                clash = True
                for router in group + groups[j]:
                    router_bboxes[index[id(router)]] += shared
        if not clash:
            break
    return all_routers


def route_smart(
    start_ports: Sequence[_Trans | Port | SimpleNamespace | tuple[float, float, float]],
    end_ports: Sequence[_Trans | Port | SimpleNamespace | tuple[float, float, float]],
    widths: Sequence[int] | None = None,
    bend90_radius: int | None = None,
    separation: int | None = None,
    starts: Sequence[int] = (),
    ends: Sequence[int] = (),
    bboxes: Sequence[_Box] | None = None,
    sort_ports: bool = False,
    bbox_routing: str = "minimal",
    collect_errors: bool = False,
) -> list[_Router]:
    """kfactory's `route_smart`, as the spine a router materializes.

    `start_ports`/`end_ports` are `(x, y, angle)` tuples or gdsfactory10 ports;
    `bend90_radius`, `separation`, `starts`/`ends` and `bboxes` are dbu. Returns
    the routers, each with a `start.pts` backbone.
    """
    length = len(start_ports)
    if length == 0:
        return []
    if bend90_radius is None or separation is None:
        raise ValueError("route_smart needs bend90_radius and separation")
    start_ts = [_trans_of(port) for port in start_ports]
    end_ts = [_trans_of(port) for port in end_ports]
    if widths is None:
        widths = [0] * length
    bboxes = list(bboxes or [])

    if sort_ports:
        w0 = widths[0]
        routers = [
            _Router(
                bend90_radius,
                separation,
                s_t,
                e_t,
                start_steps=s,
                end_steps=e,
                width=w0,
                start_index=idx,
                end_index=idx,
            )
            for idx, (s, s_t, e, e_t) in enumerate(zip(starts, start_ts, ends, end_ts))
        ]
        start_ts = [router.start.t for router in routers]
        end_ts = [router.end.t for router in routers]
        start_mapping = {id(router.start.t): router for router in routers}
        end_mapping = {id(router.end.t): router for router in routers}

        start_bundles = []
        b = _Box()
        default_start = []
        for ts in start_ts:
            point = (ts.x, ts.y)
            if b.contains(point):
                start_bundles[-1][1].append(ts)
                continue
            for candidate in bboxes:
                if candidate.contains(point):
                    start_bundles.append((candidate, [ts]))
                    b = candidate
                    break
            else:
                default_start.append(ts)
        if default_start:
            start_bundles.append((_bank_box(default_start), default_start))

        end_bundles = []
        b = _Box()
        default_end = []
        for ts in end_ts:
            point = (ts.x, ts.y)
            if b.contains(point):
                end_bundles[-1][1].append(ts)
                continue
            for candidate in bboxes:
                if candidate.contains(point):
                    end_bundles.append((candidate, [ts]))
                    b = candidate
                    break
            else:
                default_end.append(ts)
        if default_end:
            end_bundles.append((_bank_box(default_end), default_end))

        allowed = [(box, len(bundle)) for box, bundle in end_bundles]
        matches = []
        for box, s_bundle in sorted(
            start_bundles, key=lambda item: (item[0].left, item[0].bottom)
        ):
            block = len(s_bundle)
            center = box.center()
            potential = [item for item in allowed if item[1] == block]
            if not potential:
                raise ValueError("the sorting algorithm cannot match the bundles")
            match = min(
                potential,
                key=lambda item: (
                    abs(center[0] - item[0].center()[0])
                    + abs(center[1] - item[0].center()[1])
                ),
            )
            matches.append((box, match[0], block))
            allowed.remove(match)

        ordered_start = []
        ordered_end = []
        for start_box, end_box, _block in matches:
            start_bundle = next(
                bundle for box, bundle in start_bundles if box is start_box
            )
            end_bundle = next(bundle for box, bundle in end_bundles if box is end_box)
            starts_in_order, ends_in_order = ordered_banks(
                start_bundle, end_bundle, start_box, end_box
            )
            ordered_start.extend(starts_in_order)
            ordered_end.extend(ends_in_order)

        all_routers = []
        for ts, te, w, ss, es in zip(ordered_start, ordered_end, widths, starts, ends):
            s_router = start_mapping[id(ts)]
            e_router = end_mapping[id(te)]
            all_routers.append(
                _Router(
                    bend90_radius,
                    separation,
                    s_router.start_transformation,
                    e_router.end_transformation,
                    start_steps=ss,
                    end_steps=es,
                    width=w,
                    start_index=s_router.start_index,
                    end_index=e_router.end_index,
                )
            )
    else:
        all_routers = []
        for idx, (ts, te, w, ss, es) in enumerate(
            zip(start_ts, end_ts, widths, starts, ends)
        ):
            all_routers.append(
                _Router(
                    bend90_radius,
                    separation,
                    ts,
                    te,
                    start_steps=ss,
                    end_steps=es,
                    width=w,
                    start_index=idx,
                    end_index=idx,
                )
            )

    return _bundle_block(
        all_routers,
        widths,
        separation,
        bend90_radius,
        bbox_routing,
        bboxes,
        collect_errors,
    )
