"""`gf.routing.plan` returns `Spine`s that materialize through `gf.route`."""

from collections.abc import Callable

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._materializers import Spine, place_bends, place_straights

XS = gf.rect((1, 0), 0.5)


def port(x: float, y: float, orientation: float) -> gf.Port:
    return gf.Port(center=(x, y), orientation=orientation, cross_section=XS)


def planners() -> list[tuple[str, Callable[[], Spine]]]:
    p1 = port(0, 0, 0)
    return [
        ("spine", lambda: gf.routing.plan.plan_spine(p1, port(100, 50, 270))),
        (
            "spine_waypoints",
            lambda: gf.routing.plan.plan_spine(
                p1, port(100, 50, 270), [(30, 0), (30, 50)]
            ),
        ),
        (
            "manhattan",
            lambda: gf.routing.plan.plan_manhattan(p1, port(100, 50, 270), 10),
        ),
        ("loopback", lambda: gf.routing.plan.plan_loopback(p1, port(0, 50, 0), 10)),
        ("straight", lambda: gf.routing.plan.plan_straight(p1, port(50, 0, 180))),
        ("L", lambda: gf.routing.plan.plan_L(p1, port(100, 50, 270))),
        ("U", lambda: gf.routing.plan.plan_U(p1, port(0, 50, 0), length1=50)),
        (
            "J",
            lambda: gf.routing.plan.plan_J(
                p1, port(50, 50, 90), length1=30, length2=40
            ),
        ),
        (
            "C",
            lambda: gf.routing.plan.plan_C(
                p1, port(0, 50, 180), length1=20, left1=30, length2=20
            ),
        ),
        (
            "Z",
            lambda: gf.routing.plan.plan_Z(
                p1, port(100, 50, 0), length1=30, length2=50
            ),
        ),
        ("V", lambda: gf.routing.plan.plan_V(p1, port(100, 100, 270))),
        (
            "manhattan_shape",
            lambda: gf.routing.plan.plan_manhattan_shape(p1, port(100, 50, 180), 10),
        ),
    ]


@pytest.mark.parametrize(("name", "make"), planners())
def test_each_planner_returns_a_spine_that_routes(
    name: str, make: Callable[[], Spine]
) -> None:
    spine = make()
    assert isinstance(spine, Spine), name
    np.testing.assert_allclose(spine.start.center, spine.points[0])
    np.testing.assert_allclose(spine.end.center, spine.points[-1])
    component = gf.Component(f"plan_{name}")
    gf.route(component, spine)
    assert len(component.get_polygons()) > 0


def test_plan_spine_keeps_waypoints_and_matches_legacy_points() -> None:
    p1 = port(0, 0, 0)
    p2 = port(100, 50, 270)
    spine = gf.routing.plan.plan_spine(p1, p2)
    np.testing.assert_array_equal(spine.points, gf.route_spine(p1, p2))
    ways = gf.routing.plan.plan_spine(p1, p2, [(30, 0), (30, 50)])
    np.testing.assert_array_equal(
        ways.points, gf.route_spine(p1, p2, [(30, 0), (30, 50)])
    )


def test_plan_astar_returns_a_port_connected_spine() -> None:
    p1 = port(0, 0, 0)
    p2 = port(20, 15, 180)
    xs = np.linspace(-5, 30, 36)
    ys = np.linspace(-5, 20, 26)
    grid = np.zeros((len(xs), len(ys)), dtype=bool)
    spine = gf.routing.plan.plan_astar(
        port1=p1,
        port2=p2,
        resolution=1,
        blocked_grid=grid,
        x=xs,
        y=ys,
        start_node=(10, 5),
        end_node=(25, 20),
    )
    assert isinstance(spine, Spine)
    np.testing.assert_allclose(spine.points[0], p1.center)
    np.testing.assert_allclose(spine.points[-1], p2.center)
    component = gf.Component("plan_astar")
    gf.route(component, spine)
    assert len(component.get_polygons()) > 0


def test_plan_bundle_returns_one_spine_per_pair_without_placing() -> None:
    xs = gf.get_cross_section("strip")
    left = [
        gf.Port(f"L{i}", center=(0, y), orientation=0, cross_section=xs)
        for i, y in enumerate([0, 20])
    ]
    right = [
        gf.Port(f"R{i}", center=(100, y + 10), orientation=180, cross_section=xs)
        for i, y in enumerate([0, 20])
    ]
    spines = gf.routing.plan.plan_bundle(
        left,
        right,
        cross_section=xs,
        radius=10,
        sort_ports=True,
        separation=5,
    )
    assert len(spines) == 2
    assert all(isinstance(spine, Spine) for spine in spines)
    component = gf.Component("plan_bundle")
    gf.route(component, spines)
    assert len(component.get_polygons()) > 0


def test_plan_dubins_returns_a_spine_for_all_angle_bends() -> None:
    xs = gf.get_cross_section("strip")
    p1 = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
    p2 = gf.Port(center=(30, 20), orientation=180, cross_section=xs)
    spine = gf.routing.plan.plan_dubins(p1, p2, xs, radius=10)
    assert isinstance(spine, Spine)
    np.testing.assert_allclose(spine.points[0], p1.center)
    np.testing.assert_allclose(spine.points[-1], p2.center)

    component = gf.Component("plan_dubins")
    leftover = place_bends(
        component,
        spine,
        lambda turn: gf.components.bend_circular(
            angle=turn, radius=10, cross_section=xs
        ),
        off_grid=True,
    )
    leftover = place_straights(
        component, leftover, gf.components.straight, off_grid=True
    )
    assert leftover == []
    assert len(list(component.insts)) > 0

    legacy = gf.Component("legacy_dubins")
    gf.routing.route_dubins(legacy, p1, p2, xs, radius=10)
    np.testing.assert_allclose(
        [
            component.bbox().left,
            component.bbox().bottom,
            component.bbox().right,
            component.bbox().top,
        ],
        [
            legacy.bbox().left,
            legacy.bbox().bottom,
            legacy.bbox().right,
            legacy.bbox().top,
        ],
        atol=1e-3,
    )


def test_plan_dubins_accepts_legacy_pose_tuples() -> None:
    spine = gf.routing.plan.plan_dubins((0, 0, 0), (30, 20, 0), radius=10)
    assert isinstance(spine, Spine)
    np.testing.assert_allclose(spine.points[0], (0, 0))
    np.testing.assert_allclose(spine.points[-1], (30, 20))
