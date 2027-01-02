"""The bundle routers keep their routes `separation` apart, and
`route_bundle_sbend` pairs ports in order whatever order they arrive in."""

from __future__ import annotations

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.routing.route_bundle import Route


def _segments(spine: gf.Spine | Route) -> list[tuple[np.ndarray, np.ndarray]]:
    points = np.asarray(spine, dtype=float)
    return list(zip(points, points[1:]))


def _distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """The shortest distance between segments `ab` and `cd`."""

    def point_segment(p: np.ndarray, s: np.ndarray, e: np.ndarray) -> float:
        v = e - s
        t = 0.0 if not v.any() else np.clip(np.dot(p - s, v) / np.dot(v, v), 0, 1)
        return float(np.hypot(*(p - (s + t * v))))

    def cross(o: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
        return 0.0
    return min(
        point_segment(a, c, d),
        point_segment(b, c, d),
        point_segment(c, a, b),
        point_segment(d, a, b),
    )


def _gap(spine1: gf.Spine | Route, spine2: gf.Spine | Route) -> float:
    return min(
        _distance(a, b, c, d)
        for a, b in _segments(spine1)
        for c, d in _segments(spine2)
    )


def _all_angle_bundle(
    separation: float,
) -> tuple[list[Route], list[gf.Port], list[gf.Port]]:
    c = gf.Component(f"all_angle_{separation}")
    w1 = c << gf.components.array(
        gf.components.straight, rows=3, columns=1, row_pitch=10
    )
    w2 = c << gf.components.array(
        gf.components.straight, rows=3, columns=1, row_pitch=10
    )
    w2.rotate(-30)
    w2.movex(140)
    w2.movey(-10)
    p1 = list(w1.ports.filter(orientation=0))
    p2 = list(w2.ports.filter(orientation=150))
    p1.reverse()
    p2.reverse()
    return gf.routing.route_bundle_all_angle(c, p1, p2, separation=separation), p1, p2


@pytest.mark.parametrize("separation", [3.0, 5.0])
def test_route_bundle_all_angle_keeps_separation(separation: float) -> None:
    routes, p1, _ = _all_angle_bundle(separation)
    width = p1[0].width
    pitch = width + separation
    for first, second in zip(routes, routes[1:]):
        # Neighbouring centrelines never come closer than the lane pitch.
        assert _gap(first, second) >= pitch - 0.01


def test_route_bundle_all_angle_ends_on_port_axis() -> None:
    routes, _, p2 = _all_angle_bundle(3.0)
    for route, port in zip(routes, p2):
        last = route.points[-1] - route.points[-2]
        heading = np.degrees(np.arctan2(last[1], last[0])) % 360
        # The route arrives travelling into the port, against its orientation.
        assert heading == pytest.approx((port.orientation + 180) % 360, abs=0.01)


@pytest.mark.parametrize("width", [0.5, 5.0])
@pytest.mark.parametrize("electrical", [False, True])
def test_route_bundle_separation_is_edge_to_edge(
    width: float, electrical: bool
) -> None:
    c = gf.Component(f"bundle_pitch_{electrical}_{width}")
    xs = gf.cross_section.cross_section(
        width=width, layer=(1, 0), domain="electrical" if electrical else "optical"
    )
    starts, ends = (
        [
            gf.Port(
                f"{x}_{i}", center=(x, y0 + 20 * i), orientation=o, cross_section=xs
            )
            for i in range(3)
        ]
        for x, y0, o in ((0, 0, 0), (400, 300, 180))
    )
    route = (
        gf.routing.route_bundle_electrical if electrical else gf.routing.route_bundle
    )
    routes = route(c, starts, ends, cross_section=xs, separation=4)
    for first, second in zip(routes, routes[1:]):
        # The centrelines sit one route width further apart than `separation`.
        assert _gap(first, second) == pytest.approx(width + 4)


def test_route_bundle_waypoints_keeps_separation() -> None:
    c = gf.Component("bundle_waypoints_lanes")
    starts, ends = [], []
    for i in range(3):
        s = c << gf.components.straight(length=10)
        s.move((0, 10 * i))
        t = c << gf.components.straight(length=10)
        t.move((150, 200 + 10 * i))
        starts.append(s.ports["o2"])
        ends.append(t.ports["o1"])
    routes = gf.routing.route_bundle(
        c,
        starts,
        ends,
        cross_section="strip",
        radius=10,
        separation=3,
        waypoints=[(60, -10), (60, 100), (90, 100), (90, 160)],
    )
    pitch = starts[0].width + 3
    for i, first in enumerate(routes):
        for second in routes[i + 1 :]:
            assert _gap(first, second) >= pitch - 0.01
    for route, start, end in zip(routes, starts, ends):
        assert tuple(route.points[0]) == pytest.approx(tuple(start.center))
        assert tuple(route.points[-1]) == pytest.approx(tuple(end.center))


def test_route_bundle_waypoint_lanes_fan_out_without_crossing() -> None:
    # The corridor ends heading north, so both routes loop over onto ports
    # just below its end: as kfactory, the fan-out is planned as one sorted
    # bundle and the loops nest, the outer lane looping highest.
    c = gf.Component("bundle_waypoints_fan_out")
    a = c << gf.components.mmi1x2()
    b = c << gf.components.mmi1x2()
    b.rotate(180)
    b.move((200, 80))
    routes = gf.routing.route_bundle(
        c,
        [a.ports["o2"], a.ports["o3"]],
        [b.ports["o2"], b.ports["o3"]],
        sort_ports=True,
        cross_section="strip",
        waypoints=[(60, 0), (60, 80)],
    )
    # The routes never cross: they come no closer than the ports themselves.
    assert _gap(routes[0], routes[1]) == pytest.approx(1.25)
    assert [r.points.tolist()[-4:] for r in routes] == [
        [[58.25, 102.875], [85.25, 102.875], [85.25, 80.625], [184.5, 80.625]],
        [[61.75, 99.375], [81.75, 99.375], [81.75, 79.375], [184.5, 79.375]],
    ]


def test_route_bundle_sbend_sorts_both_lists() -> None:
    c = gf.Component("sbend_sorted")
    c1 = c << gf.components.nxn(east=3, ysize=20)
    c2 = c << gf.components.nxn(west=3)
    c2.move((80, 0))
    ports1 = list(c1.ports.filter(orientation=0))
    ports2 = list(c2.ports.filter(orientation=180))
    # Opposite orders on the two sides would pair top with bottom.
    ports1.sort(key=lambda p: p.center[1])
    ports2.sort(key=lambda p: -p.center[1])
    references = gf.routing.route_bundle_sbend(c, ports1, ports2, cross_section="strip")
    ends = sorted(
        ((r.ports["o1"].center[1], r.ports["o2"].center[1]) for r in references),
        key=lambda pair: pair[0],
    )
    # Sorted on both sides, the n-th lowest start joins the n-th lowest end.
    assert [end for _, end in ends] == sorted(end for _, end in ends)
