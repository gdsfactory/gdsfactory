"""Ordered arm budgets in the open planner and the legacy single-route adapter."""

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory import _gdsf
from gdsfactory._planning import NoRoute
from gdsfactory._routes import _measure_bend
from gdsfactory.routing._manhattan import _plan_handed, plan_points, validate_points


@gf.cell
def directional_bend(
    angle: float = 90, cross_section: gf.CrossSection | str = "strip"
) -> gf.Component:
    """Local left (10, 13), local right (12, 9), including one lead."""
    cell = gf.Component()
    left = angle > 0
    arc = cell << gf.c.bend_circular(
        radius=10 if left else 9, angle=angle, cross_section=cross_section
    )
    lead = cell << gf.c.straight(length=3, cross_section=cross_section)
    if left:
        lead.connect("o1", arc["o2"])
        cell.add_port("o1", port=arc["o1"])
        cell.add_port("o2", port=lead["o2"])
    else:
        lead.connect("o2", arc["o1"])
        cell.add_port("o1", port=lead["o1"])
        cell.add_port("o2", port=arc["o2"])
    return cell


def _check_chain(
    source: gf.Port, target: gf.Port, instances: tuple[gf.Instance, ...]
) -> None:
    last = source
    for instance in instances:
        assert last.center == instance["o1"].center
        assert last.cross_section.bands() == instance["o1"].cross_section.bands()
        assert (last.angle - instance["o1"].angle) % 360 == 180
        last = instance["o2"]
    assert last.center == target.center
    assert last.cross_section.bands() == target.cross_section.bands()
    assert (last.angle - target.angle) % 360 == 180


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("gap", [22, 23, 24, 26])
def test_automatic_lead_out_bend(sign: int, gap: int) -> None:
    c = gf.Component()
    source, target = c << gf.c.straight(length=20), c << gf.c.straight(length=20)
    target.move((120, sign * gap))
    p, q = source["o2"], target["o1"]
    bend = directional_bend()
    assert _measure_bend(bend).arms == (10, 13)
    route = gf.routing.route_single(c, p, q, bend=bend, cross_section="strip")
    _check_chain(p, q, route.instances)
    if gap == 22:
        assert route.n_bend90 == 4
        assert route.length > 100 + gap
        count = len(list(c.insts))
        with pytest.raises(
            ValueError,
            match="does not fit.*leg 2 is 22 µm; needs 23 µm.*remaining -1 µm",
        ):
            gf.routing.route_single(
                c,
                p,
                q,
                bend=bend,
                waypoints=[(20, 0), (60, 0), (60, sign * gap), (120, sign * gap)],
            )
        assert len(list(c.insts)) == count
    else:
        assert route.n_bend90 == 2
        assert route.length == 100 + gap
        bends = [
            i for i, inst in enumerate(route.instances) if inst.cell.name == bend.name
        ]
        middle = route.instances[bends[0] + 1 : bends[1]]
        assert [i.cell.settings["length"] for i in middle] == (
            [] if gap == 23 else [gap - 23]
        )


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_distinct_local_hands(mirror: bool, explicit: bool) -> None:
    xs = gf.cross_section.cross_section(
        width=None, domain="optical", sections=(((1, 0), -1, 1), ((2, 0), 3, 5))
    )
    pad = gf.c.straight(length=20, cross_section=xs)
    c = gf.Component()
    a, b = c << pad, c << pad
    if mirror:
        a.mirror_y()
        b.mirror_y()
    # Physical L-R uses local R-L on the mirrored lane.
    gap = 19 if mirror else 25
    b.move((120, gap))
    pair = (
        directional_bend(cross_section=xs),
        directional_bend(angle=-90, cross_section=xs),
    )
    assert [_measure_bend(cell).arms for cell in pair] == [(10, 13), (12, 9)]
    route = gf.routing.route_single(
        c,
        a["o2"],
        b["o1"],
        cross_section=xs,
        bend=pair if explicit else directional_bend,
    )
    assert route.length == 100 + gap
    assert route.n_bend90 == 2
    _check_chain(a["o2"], b["o1"], route.instances)
    bends = [i for i in route.instances if "directional_bend" in i.cell.name]
    assert [i.cell.name for i in bends] == [
        cell.name for cell in (pair[::-1] if mirror else pair)
    ]
    assert all(i.mirrored == mirror for i in route.instances)


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_z_rotations_and_inversion(angle: int, sign: int, invert: bool) -> None:
    def rotate(x: int, y: int) -> tuple[int, int]:
        for _ in range(angle // 90):
            x, y = -y, x
        return x, y

    # Exact horizontal interval with different start and end straights.
    points = _plan_handed(
        (0, 0, angle),
        (*rotate(26, sign * 25), (angle + 180) % 360),
        (10, 13),
        (12, 9),
        3,
        4,
        invert,
    )
    if sign > 0:
        assert points == [(0, 0), rotate(13, 0), rotate(13, 25), rotate(26, 25)]
    else:
        # R-L requires 12 + 13 plus both straights, so this Z cannot fit.
        assert len(points) > 4


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("dx", [-60, 60])
def test_same_facing_u(dx: int, invert: bool) -> None:
    points = plan_points((0, 0, 0), (dx, -23, 0), (10, 13), 3, 4, invert)
    x = max(13, dx + 17)
    assert points == [(0, 0), (x, 0), (x, -23), (dx, -23)]


@pytest.mark.parametrize("leg", [0, 1, 2])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_leg_thresholds(leg: int, delta: int) -> None:
    lengths = [13000, 23001, 17001]
    lengths[leg] += delta
    x, y, final = (v / 1000 for v in lengths)
    points = [(0, 0), (x, 0), (x, y), (x + final, y)]
    source, target = (0, 0, 0), (x + final, y, 180)
    if delta < 0:
        with pytest.raises(NoRoute, match=rf"Leg {leg + 1} .*Short by 0.001"):
            validate_points(source, target, points, (10, 13.001), 3, 4)
    else:
        validate_points(source, target, points, (10, 13.001), 3, 4)
        assert len(plan_points(source, target, (10, 13.001), 3, 4)) == 4


def test_straight_elbow_and_invalid_paths() -> None:
    start = (0, 0, 0)
    assert plan_points(start, (7, 0, 180), (10, 13), 3, 4) == [(0, 0), (7, 0)]
    assert plan_points(start, (13, 17, 270), (10, 13), 3, 4) == [
        (0, 0),
        (13, 0),
        (13, 17),
    ]
    with pytest.raises(NoRoute, match="headings"):
        validate_points(start, (-100, 0, 180), [(0, 0), (-100, 0)], (10, 13))
    with pytest.raises(NoRoute, match="cardinal"):
        plan_points(start, (100, 100, 45), (10, 13))
    with pytest.raises(NoRoute, match="doubles back"):
        validate_points(start, (50, 0, 0), [(0, 0), (80, 0), (50, 0)], (10, 13))
    with pytest.raises(NoRoute, match="intersects"):
        validate_points(
            start,
            (50, -50, 90),
            [(0, 0), (100, 0), (100, 50), (50, 50), (50, -50)],
            (10, 13),
        )


def test_active_grid_and_zero_allowance() -> None:
    previous = _gdsf.dbu()
    try:
        _gdsf.set_grid(0.005)
        points = plan_points((0, 0, 0), (100, 23, 180), (0, 0))
        assert points[1] == (0.005, 0)
        assert len(plan_points((0, 0, 0), (100, 23.005, 180), (10, 13.005))) == 4
        assert len(plan_points((0, 0, 0), (100, 23, 180), (10, 13.005))) == 6
    finally:
        _gdsf.set_grid(previous)


@pytest.mark.parametrize("invert", [False, True])
def test_equal_arm_scalar_path(invert: bool) -> None:
    a, b = (20, 0, 0), (120, 23, 180)
    expected = gf.routing.route_manhattan(a, b, 13, 2, 3, invert)
    np.testing.assert_array_equal(plan_points(a, b, (13, 13), 2, 3, invert), expected)


def test_automatic_single_reuses_bend_measured_before_search() -> None:
    from functools import partial

    calls = []

    def live_bend(radius: float, sign: int) -> gf.Component:
        calls.append(radius)
        return directional_bend(angle=90 * sign)

    c = gf.Component()
    a, b = c << gf.c.straight(length=20), c << gf.c.straight(length=20)
    b.move((120, 23))
    p, q = a["o2"], b["o1"]
    (planned,) = gf.plan.manhattan([(p, q)], properties={"bend": [10, 13]})
    assert isinstance(planned, gf.Spine)
    assert not calls
    route = gf.routing.route_single(c, p, q, bend=partial(live_bend, sign=1))
    assert calls == [10]
    np.testing.assert_array_equal(route.points, planned.points)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("straight", [0, 20])
def test_collinear_ports_that_face_away_are_routed_around(
    angle: int, straight: float
) -> None:
    dx, dy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[angle]
    end = (-80 * dx, -80 * dy, (angle + 180) % 360)
    points = plan_points((0, 0, angle), end, (10, 10), straight)
    assert len(points) == 6
    validate_points((0, 0, angle), end, points, (10, 10), straight)


def test_route_single_goes_around_ports_that_face_away() -> None:
    c = gf.Component()
    a = c.add_port("a", center=(0, 0), orientation=180, cross_section="strip")
    b = c.add_port("b", center=(80, 0), orientation=0, cross_section="strip")
    route = gf.routing.route_single(
        c, a, b, cross_section="strip", start_straight_length=20
    )
    assert route.points.tolist() == [
        [0, 0],
        [-30, 0],
        [-30, -20],
        [90, -20],
        [90, 0],
        [80, 0],
    ]


def test_a_path_without_a_radius_has_no_detour() -> None:
    points = gf.routing.route_manhattan((0, 0, 270), (0, 70, 90), 0)
    assert points.tolist() == [[0, 0], [0, 70]]
