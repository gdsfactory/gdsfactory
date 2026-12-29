"""How `route_smart` groups routes into bundles around obstacles."""

from __future__ import annotations

from itertools import combinations

from gdsfactory.routing._bundle import lane_points
from gdsfactory.routing._smart import _Box, _group_lanes, _Router, route_smart
from gdsfactory.routing._trans import _Trans

Port = tuple[float, float, float]


def _plan(
    starts: list[Port],
    ends: list[Port],
    boxes: list[tuple[float, float, float, float]],
    separation: int = 6000,
) -> list[_Router]:
    return route_smart(
        starts,
        ends,
        widths=[350] * len(starts),
        bend90_radius=10000,
        separation=separation,
        starts=[0] * len(starts),
        ends=[0] * len(starts),
        bboxes=[_Box.from_dbu(*(round(v * 1000) for v in box)) for box in boxes],
        sort_ports=True,
    )


def _crossings(routers: list[_Router]) -> int:
    lanes = [
        [_Box(a, b) for a, b in zip(r.start.pts, r.start.pts[1:])] for r in routers
    ]
    return sum(
        any(not (a & b).empty() for a in lane1 for b in lane2)
        for lane1, lane2 in combinations(lanes, 2)
    )


def test_routes_around_one_obstacle_are_one_bundle() -> None:
    """Ports on two sides of a device clear it at the same distance."""
    routers = _plan(
        [(-30, -3, 180), (-30, 3, 180), (500, -3, 0), (500, 3, 0)],
        [(46, -116, 90), (173, -116, 90), (300, -116, 90), (427, -116, 90)],
        [(-100, -40, 570, 460)],
    )

    lanes = sorted([tuple(map(float, p)) for p in lane_points(r)] for r in routers)

    # separation + width / 2 to the obstacle, then separation + width per lane
    assert lanes == [
        [(-30, -3), (-106.175, -3), (-106.175, -46.175), (173, -46.175), (173, -116)],
        [(-30, 3), (-112.525, 3), (-112.525, -52.525), (46, -52.525), (46, -116)],
        [(500, -3), (576.175, -3), (576.175, -46.175), (300, -46.175), (300, -116)],
        [(500, 3), (582.525, 3), (582.525, -52.525), (427, -52.525), (427, -116)],
    ]


def test_lanes_after_an_aligned_route_do_not_cross() -> None:
    """A route that needs no detour closes the group before it."""
    routers = _plan(
        [(0, -62.5, 270), (0, 62.5, 90), (12, 62.5, 90)]
        + [(25, y, 0) for y in (-48, -36, -24)],
        [(x, -172.5, 90) for x in (-70, -40, -10, 420, 450, 480)],
        [(-30, -67.5, 30, 67.5)],
        separation=3000,
    )

    assert _crossings(routers) == 0


def test_late_lane_can_join_groups_through_an_obstacle() -> None:
    obstacle = _Box((0, 0), (100, 10))
    boxes = [_Box((x, 0), (x + 10, 10)) for x in (0, 105, 97)]
    routers = [
        _Router(1, 1, _Trans(box.left, 0), _Trans(box.right, 10, 2)) for box in boxes
    ]
    assert len(_group_lanes(routers, boxes, 1, [obstacle])) == 1


def test_connected_obstacles_do_not_depend_on_input_order() -> None:
    boxes = [(-100, -40, 0, 460), (0, -40, 100, 460), (100, -40, 570, 460)]
    starts = [(-30, -3, 180), (-30, 3, 180)]
    ends = [(46, -116, 90), (173, -116, 90)]
    combined = _plan(starts, ends, [(-100, -40, 570, 460)])
    for order in (boxes, boxes[::-1]):
        routes = _plan(starts, ends, order)
        assert [r.start.pts for r in routes] == [r.start.pts for r in combined]
