"""The `waypoints` of `route_single` are the points between its ports."""

from __future__ import annotations

from collections.abc import Callable

import gdsfactory as gf
import pytest

A, B = (0, 0), (200, 0)
DETOUR = [(50, 0), (50, 40), (150, 40), (150, 0)]

Route = Callable[..., tuple[gf.Component, float]]


def _pieces(c: gf.Component) -> int:
    return len(c.get_polygons(layers=["WG"], merge=True)[(1, 0)])


@pytest.fixture
def route() -> Route:
    """Route between two straights that face each other 200 um apart."""

    def build(
        waypoints: list[tuple[float, float]], width: float = 0.5
    ) -> tuple[gf.Component, float]:
        c = gf.Component()
        start = c.add_ref(gf.components.straight(length=10, width=width), name="a")
        end = c.add_ref(gf.components.straight(length=10, width=width), name="b")
        start.move((-10, 0))
        end.move((200, 0))
        placed = gf.routing.route_single(
            c, start["o2"], end["o1"], cross_section="strip", waypoints=waypoints
        )
        return c, sum(instance.cell.info["length"] for instance in placed.instances)

    return build


@pytest.mark.parametrize(
    "waypoints",
    [
        DETOUR,
        [A, *DETOUR, B],
        [A, *DETOUR],
        [*DETOUR, B],
        [B, *reversed(DETOUR), A],
        [*reversed(DETOUR), A],
    ],
)
def test_the_route_reaches_both_ports(
    route: Route, waypoints: list[tuple[float, float]]
) -> None:
    c, length = route(waypoints)
    # gdsfactory 9.51 routes 266.5487 um through the interior points.
    assert length == pytest.approx(266.5468, abs=1e-3)
    assert _pieces(c) == 1


@pytest.mark.parametrize("waypoints", [[], [(100, 0)]])
def test_points_on_the_line_leave_it_straight(
    route: Route, waypoints: list[tuple[float, float]]
) -> None:
    _, length = route(waypoints)
    assert length == pytest.approx(200)


def test_a_tapered_end_keeps_the_waypoints(route: Route) -> None:
    c, length = route(DETOUR, width=1)
    assert _pieces(c) == 1
    # Two 10 um tapers take the place of route.
    assert length == pytest.approx(246.5468, abs=1e-3)


def test_a_waypoint_beside_the_ports_is_passed(route: Route) -> None:
    c, _ = route([(100, 60)])
    assert _pieces(c) == 1
    assert c.ymax == pytest.approx(60.25)
