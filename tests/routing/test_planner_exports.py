"""Planners are available without importing individual router modules."""

import gdsfactory as gf
import numpy as np
from gdsfactory.routing.route_astar import route_astar_waypoints
from gdsfactory.routing.route_dubins import dubins_path
from gdsfactory.routing.route_loopback import route_loopback
from gdsfactory.routing.route_manhattan import route_manhattan
from gdsfactory.routing.route_sharp import (
    path_C,
    path_J,
    path_L,
    path_manhattan,
    path_straight,
    path_U,
    path_V,
    path_Z,
)


def test_planners_are_public_reexports() -> None:
    for planner in (
        gf.route_spine,
        route_manhattan,
        route_loopback,
        path_straight,
        path_L,
        path_U,
        path_J,
        path_C,
        path_Z,
        path_V,
        path_manhattan,
        route_astar_waypoints,
        dubins_path,
    ):
        assert planner.__name__ in gf.routing.__all__
        assert getattr(gf.routing, planner.__name__) is planner


def test_plan_an_elbow_before_materializing() -> None:
    xs = gf.rect((1, 0), 0.5)
    p1 = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
    p2 = gf.Port(center=(100, 50), orientation=270, cross_section=xs)
    spine = gf.Spine(gf.routing.path_L(p1, p2).points, p1, p2)
    np.testing.assert_array_equal(spine.points, [(0, 0), (100, 0), (100, 50)])
    np.testing.assert_array_equal(gf.routing.route_spine(p1, p2), spine.points)
