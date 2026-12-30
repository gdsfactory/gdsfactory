"""The modern joint planner keeps the caller's connections and does not place."""

import importlib
import inspect

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.routing import _smart


def _pair(
    y: float, *, x: float = 100, dy: float = 30, angle: float = 180, width: float = 0.5
) -> tuple[gf.Port, gf.Port]:
    return (
        gf.Port(center=(0, y), orientation=0, width=0.5, layer=(1, 0)),
        gf.Port(center=(x, y + dy), orientation=angle, width=width, layer=(1, 0)),
    )


def test_bundle_keeps_connections_until_explicit_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("planning must not ask a legacy adapter or build a cell")

    legacy = importlib.import_module("gdsfactory.routing.route_bundle")
    single = importlib.import_module("gdsfactory.routing.route_single")
    monkeypatch.setattr(legacy, "_plan_bundle", forbidden)
    monkeypatch.setattr(single, "_default_cells", forbidden)
    monkeypatch.setattr(gf, "get_component", forbidden)
    low, high = _pair(0), _pair(20)
    pairs = [(high[0], low[1]), (low[0], high[1])]
    ordered = gf.plan.sort_ports(pairs)
    assert ordered is not pairs and ordered == [low, high]
    assert pairs == [(high[0], low[1]), (low[0], high[1])]
    for requested in (pairs, ordered):
        result = gf.plan.bundle(requested)
        for (a, b), lane in zip(requested, result, strict=True):
            assert isinstance(lane, gf.Spine)
            assert lane.start is a and lane.end is b
            np.testing.assert_array_equal(lane.points[[0, -1]], [a.center, b.center])
            assert not lane.points.flags.writeable
    assert gf.plan.bundle([]) == gf.plan.sort_ports([]) == []


@pytest.mark.parametrize(
    ("properties", "separation", "expected"),
    [
        ({}, None, 5),  # Widest involved port is an end, not a start.
        ({"width": 0.5}, None, 3),
        ({"width": 0.5, "spacing": 1}, None, 1),
        ({"width": 0.5, "spacing": 6}, 2, 6),
        ({"width": 0.5, "spacing": 6}, 7, 7),
        ({"width": 8, "spacing": 6}, 7, 8),
    ],
)
def test_bundle_joint_pitch(
    properties: dict[str, float], separation: float | None, expected: float
) -> None:
    lower, upper = gf.plan.bundle(
        [_pair(0), _pair(20, width=5)], properties=properties, separation=separation
    )
    assert isinstance(lower, gf.Spine) and isinstance(upper, gf.Spine)
    # The vertical runs overlap in y, so they must occupy different lanes.
    assert lower.points[1, 0] - upper.points[1, 0] == pytest.approx(expected)


def test_bundle_keeps_the_joint_scalar_reserve() -> None:
    pairs = [_pair(0, dy=23)]
    (lane,) = gf.plan.bundle(pairs, properties={"bend": [10, 13]})
    (scalar,) = gf.plan.bundle(pairs, properties={"bend": 13})
    assert isinstance(lane, gf.Spine) and isinstance(scalar, gf.Spine)
    assert len(lane.points) == 6
    np.testing.assert_array_equal(lane.points, scalar.points)


def test_bundle_isolates_failed_pairs_and_interleaved_blocks() -> None:
    pairs = [_pair(0), _pair(200), _pair(20, angle=90), _pair(200, angle=45)]
    result = gf.plan.bundle(pairs)
    for (a, b), lane in zip(pairs, result, strict=True):
        assert lane.start is a and lane.end is b
    first, distant, third, invalid = result
    assert isinstance(first, gf.ErrorSpine) and isinstance(third, gf.ErrorSpine)
    assert first.message == third.message and "same angle" in first.message
    assert isinstance(distant, gf.Spine)
    assert isinstance(invalid, gf.ErrorSpine) and "cardinal" in invalid.message
    assert not hasattr(invalid, "points")


def test_bundle_configuration_and_solver_bugs_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs = [_pair(0)]
    with pytest.raises(ValueError, match="spacing"):
        gf.plan.bundle(pairs, properties={"spacing": -1})
    with pytest.raises(ValueError, match="start_straight"):
        gf.plan.bundle(pairs, start_straight=-1)
    assert "sort_ports" not in inspect.signature(gf.plan.bundle).parameters

    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError("unexpected solver error")

    monkeypatch.setattr(_smart._Router, "auto_route", broken)
    with pytest.raises(ValueError, match="unexpected solver error"):
        gf.plan.bundle(pairs)


def test_bundle_shared_bank_and_lane_geometry() -> None:
    xs = gf.get_cross_section("strip")
    starts = [gf.Port(center=(0, y), orientation=0, cross_section=xs) for y in (20, 0)]
    ends = [
        gf.Port(center=(100, y), orientation=180, cross_section=xs) for y in (30, 50)
    ]
    boxes = [(-5.0, -10.0, 18.0, 35.0)]
    # Legacy separation is the gap; modern spacing is the centre pitch.
    placed = gf.routing.route_bundle(
        gf.Component(),
        starts,
        ends,
        sort_ports=True,
        separation=2.5,
        radius=10,
        cross_section=xs,
        bboxes=boxes,
    )
    ordered = gf.plan.sort_ports(list(zip(starts, ends)))
    planned = gf.plan.bundle(
        ordered, properties={"bend": 10, "spacing": 3}, bboxes=boxes
    )
    for route, lane in zip(placed, planned, strict=True):
        assert isinstance(lane, gf.Spine)
        np.testing.assert_array_equal(route.points, lane.points)
        assert lane.points[1, 0] > 18


@pytest.mark.parametrize(
    "waypoints",
    [
        [(60, 80), (120, 80)],
        [(60.0004, 80.0002), (90.0004, 80.0002), (90.0004, 120.0002), (120, 120.0002)],
    ],
)
def test_bundle_waypoints_keep_odd_grid_pitch(
    waypoints: list[tuple[float, float]],
) -> None:
    xs = gf.get_cross_section("strip")
    pairs = [
        (
            gf.Port(center=(0, y), orientation=0, cross_section=xs),
            gf.Port(center=(180, y), orientation=180, cross_section=xs),
        )
        for y in (0, 15)
    ]
    lower, upper = gf.plan.bundle(pairs, bend=10, separation=5.001, waypoints=waypoints)
    assert isinstance(lower, gf.Spine) and isinstance(upper, gf.Spine)
    for lane in (lower, upper):
        np.testing.assert_array_equal(lane.points, np.round(lane.points, 3))
        assert np.all(np.count_nonzero(np.diff(lane.points, axis=0), axis=1) == 1)
    # Snap the corridor as a unit: rounding the two half-grid offsets
    # separately would shrink the 5001 dbu pitch to 5000 dbu.
    assert lower.points[2, 1] == 77.499
    assert upper.points[2, 1] == 82.5
    gf.materialize.bends_and_straights(gf.Component(), [lower, upper], radius=10)


@pytest.mark.parametrize("ys", [(0,), (0, 20)])
def test_bundle_waypoints_extend_both_banks(ys: tuple[int, ...]) -> None:
    pairs = [_pair(y, x=180, dy=40) for y in ys]
    # Each box contains just the first port, not the entire bank.
    lanes = gf.plan.bundle(
        pairs,
        bend=10,
        waypoints=[(60, 80), (120, 80)],
        bboxes=[(-5, -10, 40, 15), (140, 30, 185, 55)],
    )
    for lane, (a, b) in zip(lanes, pairs, strict=True):
        assert isinstance(lane, gf.Spine)
        assert lane.start is a and lane.end is b
        assert lane.points[1, 0] > 40
        assert lane.points[-2, 0] < 140


def test_sort_ports_keeps_repeated_occurrences() -> None:
    a, b = _pair(0)
    other_a, other_b = _pair(0)
    ordered = gf.plan.sort_ports([(a, b), (other_a, other_b), (a, b)])
    assert sorted(id(x) for x, _ in ordered) == sorted([id(a), id(other_a), id(a)])
    assert sorted(id(y) for _, y in ordered) == sorted([id(b), id(other_b), id(b)])


def test_legacy_bundle_reuses_measured_bend_for_all_corners() -> None:
    from functools import partial

    probes = []

    def live_bend(radius: float, p: float) -> gf.Component:
        probes.append(radius)
        return gf.c.bend_euler(radius=radius, p=p)

    xs = gf.get_cross_section("strip")
    starts = [gf.Port(center=(0, y), orientation=0, cross_section=xs) for y in (0, 20)]
    ends = [
        gf.Port(center=(100, y), orientation=180, cross_section=xs) for y in (30, 50)
    ]
    routes = gf.routing.route_bundle(
        gf.Component(),
        starts,
        ends,
        bend=partial(live_bend, p=0.4),
        radius=10,
        cross_section=xs,
    )
    assert [route.n_bend90 for route in routes] == [2, 2]
    assert probes == [10]


def test_bundle_checks_each_finished_lane_with_its_straights() -> None:
    a, b = _pair(0)
    c, d = _pair(200)
    tight, exact = gf.plan.bundle(
        [(a, b.moved(-80, 0)), (c, d.moved(-70, 0))],
        bend=10,
        start_straight=4,
        end_straight=6,
    )
    # A self-intersecting fallback on one lane must not escape as a real path.
    assert isinstance(tight, gf.ErrorSpine) and "intersects" in tight.message
    assert isinstance(exact, gf.Spine)
    assert exact.points[1, 0] == 14
    assert exact.points[-1, 0] - exact.points[-2, 0] == 16
