"""gdsfactory's `route_ports_to_side`/`_x`/`_y` hand their `**kwargs` to each
port's `route_bundle` call; gdsfactory10 forwards the ones `route_bundle` honors."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDivergenceWarning


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _straight() -> tuple[gf.Component, gf.Port]:
    c = gf.Component()
    ref = c << gf.components.straight()
    return c, ref.ports["o2"]


def test_layer_label_labels_every_route() -> None:
    c = gf.Component()
    ref = c << gf.components.mmi2x2()
    routes, _ = gf.routing.route_ports_to_side(
        c, "strip", ports=list(ref.ports), side="north", layer_label=(10, 0)
    )
    # As gdsfactory: the length in µm, at each route's first instance.
    assert sorted(c.labels()) == [
        ("56.637", -15.0, 0.625, 10, 0),
        ("56.637", 20.5, 0.625, 10, 0),
        ("67.887", -20.0, -0.625, 10, 0),
        ("67.887", 25.5, -0.625, 10, 0),
    ]
    assert len(routes) == 4


def test_steps_are_relative_to_each_port_and_marked() -> None:
    c, port = _straight()
    before = len(c.insts)
    (route,), _ = gf.routing.route_ports_to_x(
        c, [port], "strip", x=100, steps=[{"dx": 30}, {"dy": 40}], layer_marker=(2, 0)
    )
    # Out along the port to x=40, up to y=40, then a bend-radius loop over
    # and down onto the anchor's axis, as kfactory joins a last waypoint.
    assert route.points.tolist() == [
        [10, 0],
        [40, 0],
        [40, 40],
        [40, 50],
        [60, 50],
        [60, 0],
        [100, 0],
    ]
    # What is drawn is that route: a bend at each of its four corners.
    assert route.n_bend90 == 4
    markers = [i for i in list(c.insts)[before:] if "rectangle" in i.cell.name]
    assert len(markers) == 2


def test_start_angles_reach_route_bundle() -> None:
    c, port = _straight()
    (route,), _ = gf.routing.route_ports_to_y(
        c, [port], "strip", y=100, start_angles=90
    )
    # It leaves north, not east.
    assert route.points[1][0] == pytest.approx(route.points[0][0])
    assert route.points[1][1] > route.points[0][1]


def test_end_angles_reach_route_bundle() -> None:
    c, port = _straight()
    (route,), _ = gf.routing.route_ports_to_x(c, [port], "strip", x=100, end_angles=270)
    # It reaches the anchor from below, not from the west.
    assert route.points[-2][0] == pytest.approx(route.points[-1][0])
    assert route.points[-2][1] < route.points[-1][1]


def test_show_waypoints_needs_a_marker_layer() -> None:
    c, port = _straight()
    with pytest.raises(ValueError, match="needs layer_marker"):
        gf.routing.route_ports_to_x(
            c,
            [port],
            "strip",
            x=100,
            waypoints=[(40, 0), (40, 20)],
            show_waypoints=True,
        )


@pytest.mark.parametrize("name", ["min_straight_taper", "taper", "sbend"])
def test_pending_route_bundle_args_still_warn(name: str) -> None:
    c, port = _straight()
    with pytest.raises(GdsfDivergenceWarning, match=name):
        gf.routing.route_ports_to_side(
            c, "strip", ports=[port], side="east", **{name: True}
        )


def test_route_bundle_turns_onto_a_tuple_end_off_a_diagonal_waypoint() -> None:
    c, port = _straight()
    (route,) = gf.routing.route_bundle(
        c, [port], [(100, 0, 180)], cross_section="strip", waypoints=[(40, 0), (40, 40)]
    )
    # The last leg would run diagonally from (40, 40) to (100, 0); the route
    # instead carries on up off the last waypoint and turns onto the end's
    # axis with room for its bends, never doubling back over the waypoints.
    assert route.points.tolist() == [
        [10, 0],
        [40, 0],
        [40, 40],
        [40, 50],
        [60, 50],
        [60, 0],
        [100, 0],
    ]
    assert route.n_bend90 == 4


def test_route_single_refuses_waypoints_that_double_back() -> None:
    c, port = _straight()
    with pytest.raises(ValueError, match=r"double back on themselves at \(40, 40\)"):
        gf.routing.route_single(
            c,
            port,
            (100, 0, 180),
            cross_section="strip",
            waypoints=[(10, 0), (40, 0), (40, 40), (40, 0), (100, 0)],
        )
