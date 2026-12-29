from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

import gdsfactory as gf
import numpy as np
import numpy.typing as npt
import pytest
from gdsfactory.component import Component
from gdsfactory.component_functions import _geometry
from gdsfactory.difftest import difftest
from gdsfactory.gpdk import LAYER
from gdsfactory.path import Path, _parabolic_transition
from hypothesis import given
from hypothesis import strategies as st
from pytest_regressions.data_regression import DataRegressionFixture


@pytest.mark.parametrize("insets", [(2, 0), (0, 1)])
def test_curved_path_insets_preserve_endpoint_tangents(
    insets: tuple[float, float],
) -> None:
    path = gf.path.straight(length=10) + gf.path.euler(
        radius=100, angle=15, p=0.5, use_eff=False
    )
    cross_section = gf.cross_section.cross_section(width=6, layer=(2, 0))

    component = gf.path.extrude(
        path,
        cross_section,
        insets={0: insets},
        ports={0: ("o1", "o2", "optical")},
    )

    if insets[1] == 0:
        expected_end_angle = path.end_angle
    else:
        segments = np.diff(path.points, axis=0)
        reverse_lengths = np.cumsum(np.linalg.norm(segments, axis=1)[::-1])
        reverse_index = np.flatnonzero(reverse_lengths >= insets[1])[0]
        segment = segments[len(segments) - 1 - reverse_index]
        expected_end_angle = np.degrees(np.arctan2(segment[1], segment[0]))

    assert component.ports["o1"].orientation == pytest.approx(180)
    assert component.ports["o2"].orientation == pytest.approx(expected_end_angle)


@pytest.mark.parametrize("npoints", [17, 100])
def test_spiral_archimedean_matches_reference(npoints: int) -> None:
    min_bend_radius = 5.0
    separation = 2.0
    number_of_loops = 3.0
    theta = np.linspace(0, number_of_loops * 2 * np.pi, npoints)
    expected = np.array(
        [
            (separation / np.pi * t + min_bend_radius)
            * np.array((np.sin(t), np.cos(t)))
            for t in theta
        ]
    )

    actual = gf.path.spiral_archimedean(
        min_bend_radius, separation, number_of_loops, npoints
    ).points

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert actual.shape == (npoints, 2)


def test_path_append() -> None:
    """Append paths."""
    P = gf.Path()
    P.append(gf.path.arc(radius=10, angle=90))  # Circular arc
    P.append(gf.path.straight(length=10))  # Straight section
    P.append(
        gf.path.euler(radius=3, angle=-90, p=1)
    )  # Euler bend (aka "racetrack" curve)
    P.append(gf.path.straight(length=40))
    P.append(gf.path.arc(radius=8, angle=-45))
    P.append(gf.path.straight(length=10))
    P.append(gf.path.arc(radius=8, angle=45))
    P.append(gf.path.straight(length=10))
    assert np.round(P.length(), 3) == 107.697, P.length()


def test_layers1() -> None:
    P = gf.path.straight(length=10.001)
    s = (LAYER.WG, -0.25, 0.25)
    X = gf.cross_section.strip(width=None, sections=(s,))
    c = gf.path.extrude(P, X, simplify=5e-3, ports={0: ("in", "out", "optical")})
    assert c.ports["in"].layer == LAYER.WG
    assert c.ports["out"].center[0] == 10.001, c.ports["out"].center[0]


def test_path_add() -> None:
    p1 = gf.path.straight(length=5)
    p2 = gf.path.straight(length=5)
    p3 = p1 + p2
    assert p3.length() == 10

    p2 += p1
    assert p2.length() == 10

    p1 = gf.path.straight(length=5)
    p2 = gf.path.euler(radius=5, angle=45, p=0.5, use_eff=False)

    p = p2 + p1
    assert p.start_angle == 0
    assert p.end_angle == 45


def test_init_with_no_path() -> None:
    path = Path()
    assert np.array_equal(path.points, np.array([(0, 0)], dtype=np.float64))
    assert path.start_angle == 0
    assert path.end_angle == 0


def test_init_with_array() -> None:
    points = [(0, 0), (1, 1), [2, 0]]
    path = Path(points)
    assert np.array_equal(path.points, np.array(points))
    assert path.start_angle == pytest.approx(45.0)
    assert path.end_angle == pytest.approx(-45.0)


def test_init_with_path() -> None:
    original_path = Path([(0, 0), (1, 1), [2, 0]])
    path = Path(original_path)
    assert np.array_equal(path.points, original_path.points)
    assert path.start_angle == original_path.start_angle
    assert path.end_angle == original_path.end_angle


def test_invalid_path() -> None:
    with pytest.raises(ValueError):
        Path("invalid path")


def test_append_path() -> None:
    path1 = Path([(0, 0), (1, 1)])
    path2 = Path([(0, 0), (1, 1)])
    path1.append(path2)
    expected_points = np.array([(0, 0), (1, 1), (2, 2)])
    assert np.array_equal(path1.points, expected_points)


def test_append_points() -> None:
    path = Path([(0, 0), (1, 1)])
    points = [(1, 1), (2, 2)]
    path.append(points)
    expected_points = np.array([(0, 0), (1, 1), (2, 2)])
    assert np.array_equal(path.points, expected_points)


def test_length() -> None:
    path = Path([(0, 0), (1, 1), [2, 0]])
    assert path.length() == pytest.approx(2.8284, rel=1e-3)


def test_dmove() -> None:
    path = Path([(0, 0), (1, 1), [2, 0]])
    path.move((0, 0), (1, 1))
    expected_points = np.array([(1, 1), (2, 2), [3, 1]])
    assert np.array_equal(path.points, expected_points)


def test_drotate() -> None:
    path = Path([(0, 0), (1, 1), [2, 0]])
    path.rotate(90)
    expected_points = np.array([(0, 0), [-1, 1], [0, 2]])
    np.testing.assert_allclose(path.points, expected_points, atol=1e-4)


def test_dmirror() -> None:
    path = Path([(0, 0), (1, 1), [2, 0]])
    path.mirror((0, 0), (0, 1))
    expected_points = np.array([(0, 0), [-1, 1], [-2, 0]])
    np.testing.assert_allclose(path.points, expected_points, atol=1e-4)


def test_right_euler_exit_tangent() -> None:
    path = gf.path.euler(radius=10, angle=-90, use_eff=True)
    assert path.end_angle == 270
    assert path.extrude("strip").ports[1].angle == 270
    path.append(gf.path.straight(length=7))
    np.testing.assert_allclose(path.points[-1], (10, -17))


def test_path_append_list() -> None:
    p = gf.Path()

    # Create the basic Path components
    left_turn = gf.path.euler(radius=4, angle=90)
    right_turn = gf.path.euler(radius=4, angle=-90)
    p = gf.Path()

    # Create an "S-turn" using a list
    s_turn = [left_turn, right_turn]

    # Repeat the S-turn 3 times by nesting our S-turn list 3x times in another list
    triple_s_turn = [s_turn, s_turn, s_turn]
    p.append(triple_s_turn)
    assert p.length() == 56.545, p.length()


def test_path_init() -> None:
    path_empty = Path()
    assert np.array_equal(path_empty.points, np.array([(0, 0)]))

    path_multiple = Path([(0, 0), (1, 1), (2, 2)])
    expected_points = np.array([(0, 0), (1, 1), (2, 2)])
    assert np.array_equal(path_multiple.points, expected_points)

    with pytest.raises(ValueError):
        Path([(0, 0), (1,)])

    with pytest.raises(ValueError):
        Path([(1,)])

    path_from_path = Path(path_multiple)
    assert np.array_equal(path_from_path.points, expected_points)


def test_path_len() -> None:
    path = Path([(0, 0), (1, 1), (2, 0)])
    assert len(path) == 3

    path = Path()
    assert len(path) == 1


def test_path_bbox_np() -> None:
    path = Path([(0, 0), (1, 1), (2, 0)])
    assert np.array_equal(path.bbox_np(), np.array([(0, 0), (2, 1)]))


def test_path_offset() -> None:
    path = Path([(i, 0) for i in range(10)])
    path.offset(2)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, -2) for i in range(10)], dtype=np.float64)
    )

    path = Path([(i, 0) for i in range(10)])
    path.offset(lambda t: t * 9)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, -i) for i in range(10)], dtype=np.float64)
    )

    path = Path([(i, 0) for i in range(10)])
    path.offset(0)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, 0) for i in range(10)], dtype=np.float64)
    )


def test_path_offset_miters_corners() -> None:
    """Every segment stays parallel at the offset distance."""
    path = Path([(0, 0), (10, 0), (10, 10)]).offset(1)
    np.testing.assert_allclose(path.points, [(0, -1), (11, -1), (11, 10)], atol=1e-9)

    path = Path([(0, 0), (10, 0), (10, 10)]).offset(-1)
    np.testing.assert_allclose(path.points, [(0, 1), (9, 1), (9, 10)], atol=1e-9)


def test_path_offset_ends_are_square_to_the_end_angles() -> None:
    """An arc's offset ends on the exact concentric arc, not half a step off."""
    path = gf.path.arc(radius=10, angle=90).offset(2)
    np.testing.assert_allclose(path.points[[0, -1]], [(0, -2), (12, 10)], atol=1e-9)
    assert (path.start_angle, path.end_angle) == (0, 90)


def test_path_offset_callable_follows_length_and_turns_the_ends() -> None:
    """`t` is the fraction of the length, however the points are spaced."""
    path = Path([(0, 0), (1, 0), (10, 0)]).offset(lambda t: 5 * t)
    np.testing.assert_allclose(path.points, [(0, 0), (1, -0.5), (10, -5)], atol=1e-9)
    expected = -np.degrees(np.arctan(0.5)) % 360
    np.testing.assert_allclose(
        [path.start_angle, path.end_angle], [expected, expected], atol=1e-6
    )

    # A constant callable matches the scalar and leaves the ends alone.
    points = [(0, 0), (10, 0), (10, 10)]
    constant = Path(points).offset(lambda t: 1)
    np.testing.assert_allclose(constant.points, Path(points).offset(1).points)
    assert (constant.start_angle, constant.end_angle) == (0, 90)


def test_path_offset_repeated_point_and_reversal_stay_finite() -> None:
    path = Path([(0, 0), (10, 0), (10, 0), (10, 10)]).offset(1)
    np.testing.assert_allclose(
        path.points, [(0, -1), (11, -1), (11, -1), (11, 10)], atol=1e-9
    )

    # A repeat that differs by a rounding error, as at a joint of two paths.
    path = Path([(0, 0), (10, 0), (10 - 1e-14, 1e-14), (10, 10)]).offset(1)
    np.testing.assert_allclose(
        path.points, [(0, -1), (11, -1), (11, -1), (11, 10)], atol=1e-9
    )

    # A 180-degree turn has no finite miter, so its vertex stays in place.
    path = Path([(0, 0), (10, 0), (0, 0)]).offset(1)
    np.testing.assert_allclose(path.points, [(0, -1), (10, 0), (0, 1)], atol=1e-9)


def test_rotate() -> None:
    path = Path([(i, 0) for i in range(10)])
    path.rotate(90)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(0, i) for i in range(10)], dtype=np.float64)
    )

    path = Path([(i, 0) for i in range(10)])
    path.rotate(0)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, 0) for i in range(10)], dtype=np.float64)
    )

    path = Path([(i, 0) for i in range(10)])
    path.rotate(45)
    expected_points = np.array(
        [
            (
                i * np.cos(np.radians(45)) - 0 * np.sin(np.radians(45)),
                i * np.sin(np.radians(45)) + 0 * np.cos(np.radians(45)),
            )
            for i in range(10)
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_almost_equal(path.points, expected_points)


def test_mirror() -> None:
    path = Path([(i, 0) for i in range(10)])
    path.mirror((0, 0), (0, 1))
    np.testing.assert_array_almost_equal(
        path.points, np.array([(-i, 0) for i in range(10)], dtype=np.float64)
    )

    # the default line is the y axis, as in gdsfactory9
    path = gf.path.arc(radius=10, angle=90)
    points = path.points * (-1, 1)
    path.mirror()
    np.testing.assert_allclose(path.points, points, atol=1e-9)
    ports = path.extrude("strip").ports
    assert (ports["o1"].orientation, ports["o2"].orientation) == (0, 90)

    path = Path([(i, 0) for i in range(10)])
    path.mirror((0, 0), (1, 0))
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, 0) for i in range(10)], dtype=np.float64)
    )


@pytest.mark.parametrize(
    "line",
    [(), ((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, 0), (1, 1)), ((0, 3), (1, 3))],
)
def test_mirror_updates_endpoint_angles(
    line: tuple[tuple[float, float], ...],
) -> None:
    path = Path([(0, 0), (10, 2), (12, 8)]).mirror(*line)
    for angle, (dx, dy) in (
        (path.start_angle, path.points[1] - path.points[0]),
        (path.end_angle, path.points[-1] - path.points[-2]),
    ):
        heading = np.degrees(np.arctan2(dy, dx))
        assert (angle - heading + 180) % 360 - 180 == pytest.approx(0)


def test_mirror_extrudes_the_same_ports_as_axis_mirrors() -> None:
    cases = [
        (
            gf.path.arc(radius=10, angle=90).mirror().extrude("strip"),
            gf.path.arc(radius=10, angle=90).mirror_x().extrude("strip"),
        ),
        (
            gf.path.arc(radius=10, angle=90).mirror((0, 0), (1, 0)).extrude("strip"),
            gf.path.arc(radius=10, angle=90).mirror_y().extrude("strip"),
        ),
    ]
    for mirrored, expected in cases:
        for name in ("o1", "o2"):
            port, reference = mirrored.ports[name], expected.ports[name]
            assert port.center == pytest.approx(reference.center)
            assert port.orientation == pytest.approx(reference.orientation)


def test_invert() -> None:
    path = Path([(0, 0), (1, 0), (1, 1)])
    assert path.start_angle == 0
    assert path.end_angle == 90
    path.invert()
    np.testing.assert_array_equal(
        path.points, np.array([(1, 1), (1, 0), (0, 0)], dtype=np.float64)
    )
    assert path.start_angle == 270
    assert path.end_angle == 180

    path = Path([(0, 0), (1, 0)], start_angle=200, end_angle=270)
    path.invert()
    assert path.start_angle == 90
    assert path.end_angle == 20


def test_centerpoint_offset_curve() -> None:
    path = Path([(0, 0), (1, 0), (2, 0)])
    offset_distance = [0.5]
    new_points = path.centerpoint_offset_curve(path.points, offset_distance)
    expected_points = np.array(
        [
            (0, -0.5),
            (1, -0.5),
            (2, -0.5),
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_almost_equal(new_points, expected_points)

    path = Path([(0, 0), (1, 0), (2, 0)])
    offset_distance = np.array([0.5, 1, 0.5], dtype=np.float64)
    new_points = path.centerpoint_offset_curve(path.points, offset_distance)
    expected_points = np.array(
        [
            (0, -0.5),
            (1, -1),
            (2, -0.5),
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_almost_equal(new_points, expected_points)


def test_centerpoint_offset_curve_across_angle_branch_cut() -> None:
    """Nearly collinear segments stay stable when their angles cross +/- pi."""
    points = np.array([(1, 0), (0, 1e-6), (-1, 0)], dtype=np.float64)
    path = Path(points)

    new_points = path.centerpoint_offset_curve(points, offset_distance=0.5)

    assert np.all(np.isfinite(new_points))
    assert np.max(np.linalg.norm(new_points - points, axis=1)) < 0.501


def test_path_hash() -> None:
    assert hash(Path([(0, 0), (1, 1), (2, 0)])) == hash(Path([(0, 0), (1, 1), (2, 0)]))


def test_path_equality_uses_points_and_endpoint_angles() -> None:
    points = [(0.0, 0.0), (1.0, 0.0)]
    path = Path(points)
    assert path == Path(points)
    assert len({path, Path(points)}) == 1
    assert path != Path(points, start_angle=1)
    assert path != Path(points, end_angle=1)
    # Distinct points can round to the same hash.
    assert path != Path([(0.0, 0.0), (1.000001, 0.0)])
    assert path != points


def test_path_hash_geometry() -> None:
    assert (
        Path([(0, 0), (1, 1), (2, 0)]).hash_geometry()
        == Path([(0, 0), (1, 1), (2, 0)]).hash_geometry()
    )


def test_path_extrude_transition_matches_sections_by_layer() -> None:
    # Bare test profiles must not claim the PDK's waveguide radius defaults.
    layer = (4569, 0)
    cross_section1 = gf.cross_section.cross_section(width=1, layer=layer)
    cross_section2 = gf.cross_section.cross_section(
        width=None, sections=((layer, -1, 1),)
    )
    transition = gf.path.transition(cross_section1, cross_section2)

    component = gf.path.extrude_transition(gf.path.straight(length=10), transition)

    assert component.area(layer) == pytest.approx(15)


def test_path_copy() -> None:
    path = gf.path.euler()
    path_copy = path.copy()
    assert np.array_equal(path_copy.points, path.points)
    assert path_copy.start_angle == path.start_angle
    assert path_copy.end_angle == path.end_angle


def test_parabolic_transition() -> None:
    y1 = 1.0
    y2 = 3.0
    transition_func = _parabolic_transition(y1, y2)

    t_scalar = 0.5
    assert transition_func(t_scalar) == y1 + np.sqrt(t_scalar) * (y2 - y1)

    t_array = np.array([0.0, 0.5, 1.0])
    expected_array = y1 + np.sqrt(t_array) * (y2 - y1)
    np.testing.assert_array_equal(transition_func(t_array), expected_array)


def test_path_transform_keeps_analytic_angles() -> None:
    """Transform must carry the analytic tangents, not re-derive chord angles."""
    path = gf.path.euler(radius=10, angle=90)
    assert (path.start_angle, path.end_angle) == (0, 90)

    # the endpoint chord of the discretized curve is not the tangent, so a chord
    # based angle would drift away from the exact values below
    chord = np.degrees(np.arctan2(*(path.points[1] - path.points[0])[::-1]))
    assert abs(chord) > 1e-6

    moved = path.copy()
    moved.move((5, 5))
    assert moved.start_angle == pytest.approx(0, abs=1e-9)
    assert moved.end_angle == pytest.approx(90, abs=1e-9)

    rotated = path.copy()
    rotated.rotate(30)
    assert rotated.start_angle == pytest.approx(30, abs=1e-9)
    assert rotated.end_angle == pytest.approx(120, abs=1e-9)

    mirrored = path.copy()
    mirrored.mirror_y(3)
    assert mirrored.start_angle == pytest.approx(0, abs=1e-9)
    assert mirrored.end_angle == pytest.approx(270, abs=1e-9)


def test_path_smooth() -> None:
    points = np.array([(-50, 50), (-100, 100), (-100, 200)])

    P = gf.path.smooth(points=points, radius=10, bend=gf.path.euler)
    section = ((1, 0), -10.0, 10.0)
    X = gf.cross_section.strip(width=None, sections=(section,))

    c = P.extrude(cross_section=X)
    assert np.isclose(c.area((1, 0)), 3404.6317885)


@given(
    angle=st.floats(
        min_value=-360, max_value=360, allow_nan=False, allow_infinity=False
    ),
    radius=st.floats(min_value=1, max_value=100, allow_nan=False, allow_infinity=False),
)
def test_euler_angles(angle: float, radius: float) -> None:
    """Test euler at arbitrary angles and radii produces finite points."""
    p = gf.path.euler(radius=radius, angle=angle)
    assert not np.any(np.isnan(p.points)), f"nan at angle={angle}, radius={radius}"
    assert len(p.points) >= 1


@given(
    p_val=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
)
def test_euler_p_values(p_val: float) -> None:
    """Test euler with arbitrary p values in [0, 1]."""
    p = gf.path.euler(radius=10, angle=90, p=p_val)
    assert not np.any(np.isnan(p.points))


@pytest.mark.parametrize("use_eff", [True, False])
def test_euler_use_eff(use_eff: bool) -> None:
    """Test euler with use_eff True and False."""
    p = gf.path.euler(radius=10, angle=90, use_eff=use_eff)
    assert not np.any(np.isnan(p.points))
    assert "Reff" in p.info
    assert "Rmin" in p.info


@pytest.mark.parametrize("euler", [gf.path.euler, _geometry.euler])
@pytest.mark.parametrize(
    "radius, angle, p",
    [(20, 2, 0.5), (3, 10, 0.5), (10, 20, 0.8), (3, 135, 0.9), (5, 20, 0.1)],
)
def test_euler_keeps_both_parts_with_few_points(
    euler: Callable[..., gf.path.Path | list[tuple[float, float]]],
    radius: float,
    angle: float,
    p: float,
) -> None:
    """The bend ends in the same place however few points it is drawn with."""
    coarse = gf.path.Path(euler(radius, angle, p)).points
    fine = gf.path.Path(euler(radius, angle, p, npoints=1000)).points
    assert len(coarse) < 100
    np.testing.assert_allclose(coarse[[0, -1]], fine[[0, -1]], atol=1e-6)


def test_euler_zero_angle_returns_origin() -> None:
    """Test that euler(angle=0) returns 2 points at origin."""
    p = gf.path.euler(radius=10, angle=0)
    assert len(p.points) == 2
    assert np.allclose(p.points, [[0, 0], [0, 0]])
    assert p.start_angle == 0
    assert p.end_angle == 0


@given(
    p_val=st.floats(
        min_value=0.0,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
        exclude_max=True,
    )
)
def test_topic_p_values(p_val: float) -> None:
    """Test topic with arbitrary p values in [0, 0.5)."""
    p = gf.path.topic(radius=10, angle=90, p=p_val)
    assert not np.any(np.isnan(p.points))


def test_topic_zero_angle_raises_error() -> None:
    """Test that topic(angle=0) raises error."""
    with pytest.raises(ValueError):
        gf.path.topic(angle=0)


def test_topic_negative_angle_mirrors_positive() -> None:
    """A negative angle gives the positive bend mirrored about the x axis."""
    left = gf.path.topic(radius=10, angle=90, p=0.1)
    right = gf.path.topic(radius=10, angle=-90, p=0.1)
    np.testing.assert_allclose(right.points, left.points * [1, -1])
    np.testing.assert_allclose(right.points[-1], (10, -10), atol=1e-6)
    assert right.points[1][0] > 0
    assert right.end_angle == 270
    assert gf.path.topic(radius=10, angle=-90, p=0).end_angle == 270


def test_arc_zero_angle_returns_origin() -> None:
    """Test that arc(angle=0) returns 2 points at origin."""
    p = gf.path.arc(radius=10, angle=0)
    assert len(p.points) == 2
    assert np.allclose(p.points, [[0, 0], [0, 0]])


@given(
    radius=st.floats(min_value=1, max_value=100, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=1, max_value=180, allow_nan=False, allow_infinity=False),
)
def test_euler_p0_matches_arc(radius: float, angle: float) -> None:
    """Test that euler with p=0 is equivalent to arc."""
    euler_path = gf.path.euler(radius=radius, angle=angle, p=0)
    arc_path = gf.path.arc(radius=radius, angle=angle)
    assert np.allclose(euler_path.points, arc_path.points, atol=1e-10)


@given(
    radius=st.floats(min_value=5, max_value=100, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=10, max_value=360, allow_nan=False, allow_infinity=False),
)
def test_arc_length_analytical(radius: float, angle: float) -> None:
    """Test arc path length matches analytical value: radius * angle_in_radians."""
    p = gf.path.arc(radius=radius, angle=angle)
    expected_length = radius * np.radians(angle)
    assert np.isclose(p.length(), expected_length, rtol=1e-3)


@given(
    angle=st.floats(
        min_value=0.1, max_value=359, allow_nan=False, allow_infinity=False
    ),
    radius=st.floats(min_value=1, max_value=100, allow_nan=False, allow_infinity=False),
)
def test_euler_angles_preserved(angle: float, radius: float) -> None:
    """Test that euler start/end angles difference matches input."""
    p = gf.path.euler(radius=radius, angle=angle)
    assert np.isclose(p.end_angle - p.start_angle, angle, atol=1e-6)


def test_duplicate_points_warning() -> None:
    """Test that duplicate consecutive points raise a RuntimeWarning."""
    pts = np.array(
        [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 0.0),
            (30.0, 0.0),
        ]
    )
    with pytest.warns(RuntimeWarning, match="Zero-length segments"):
        gf.path.smooth(points=pts, radius=4.0, bend=gf.path.euler)


def test_euler_curvature_continuity() -> None:
    """Test that euler has continuous curvature starting and ending near zero."""
    # Use many points for accurate curvature estimation
    p = gf.path.euler(radius=10, angle=90, npoints=1000)
    pts = p.points

    # Compute curvature: k = (x'*y'' - y'*x') / (x'^2 + y'^2)^(3/2)
    dx = np.gradient(pts[:, 0])
    dy = np.gradient(pts[:, 1])
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    curvature = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5

    # Curvature should start and end near zero (connecting to straights)
    assert abs(curvature[0]) < 0.01, f"Start curvature {curvature[0]} not near zero"
    assert abs(curvature[-1]) < 0.01, f"End curvature {curvature[-1]} not near zero"

    # Curvature should be smooth (no jumps > threshold)
    curvature_diff = np.abs(np.diff(curvature))
    max_jump = np.max(curvature_diff)
    assert max_jump < 0.01, f"Curvature discontinuity detected: max jump = {max_jump}"


@given(
    length1=st.floats(
        min_value=0.01, max_value=100, allow_nan=False, allow_infinity=False
    ),
    length2=st.floats(
        min_value=0.01, max_value=100, allow_nan=False, allow_infinity=False
    ),
)
def test_straight_path_addition_length(length1: float, length2: float) -> None:
    """Concatenating two straight paths should give a path whose length approximates the sum.

    Grid snapping means the result may differ by up to 2x the grid resolution.
    """
    p1 = gf.path.straight(length=length1)
    p2 = gf.path.straight(length=length2)
    p3 = p1 + p2
    # Allow tolerance for grid snapping (default 1nm = 0.001 um per endpoint)
    assert np.isclose(p3.length(), length1 + length2, atol=0.002)


@given(
    angle=st.floats(
        min_value=-360, max_value=360, allow_nan=False, allow_infinity=False
    ),
)
def test_rotation_preserves_path_length(angle: float) -> None:
    """Rotating a path should not change its total length."""
    p = gf.path.euler(radius=10, angle=90)
    original_length = p.length()
    p.rotate(angle)
    assert np.isclose(p.length(), original_length, rtol=1e-6)


@pytest.mark.parametrize("bend", [gf.path.arc, gf.path.euler])
def test_small_radius_bend_stays_curved(bend: Callable[..., gf.Path]) -> None:
    """Small-radius bends must keep enough points to be a curve, not a chord (#4557).

    The arc-length npoints formula underflows for small radii, so before the floor
    a tight bend collapsed to 2-3 points (a straight chord).
    """
    # a tight 90 degree bend should be sampled as a curve
    assert len(bend(radius=0.5, angle=90).points) > 10
    # even a shallow tight bend should not be a bare 2-point chord
    assert len(bend(radius=0.5, angle=10).points) >= 3


@pytest.mark.parametrize("bend", [gf.path.arc, gf.path.euler])
def test_bend_npoints_floor_does_not_change_default_radius(
    bend: Callable[..., gf.Path],
) -> None:
    """The floor must not alter default-radius bends (arc-length count dominates)."""
    # radius=10 is the default; the arc-length count (>50) already dominates the
    # angular floor (19 points for a 90 degree bend), so geometry is unchanged.
    assert len(bend(radius=10, angle=90).points) > 50


@pytest.mark.parametrize("bend", [gf.path.arc, gf.path.euler])
def test_bend_zero_angle_does_not_explode(bend: Callable[..., gf.Path]) -> None:
    """A near-zero angle must not blow up npoints (the #4337 failure mode)."""
    assert len(bend(radius=0.5, angle=0).points) <= 3
    assert len(bend(radius=0.5, angle=1e-4).points) <= 5


def test_bend_explicit_npoints_is_honored() -> None:
    """An explicit npoints must win over the floor, unchanged from prior behavior."""
    assert len(gf.path.arc(radius=0.5, angle=90, npoints=4).points) == 4


def looploop(num_pts: int = 1000) -> npt.NDArray[np.float64]:
    """Simple limacon looping curve."""
    t = np.linspace(-np.pi, 0, num_pts)
    r = 20 + 25 * np.sin(t)
    x = r * np.cos(t)
    y = r * np.sin(t)
    return np.array((x, y)).T


@gf.cell
def double_loop() -> Component:
    # Create the path points
    P = gf.Path()
    P.append(gf.path.arc(radius=10, angle=90))
    P.append(gf.path.straight())
    P.append(gf.path.arc(radius=5, angle=-90))
    P.append(looploop(num_pts=1000))
    P.rotate(-45)

    # Create the crosssection
    s0 = ((2, 0), -0.75, 0.75)
    s1 = ((0, 0), 1.75, 2.25)
    s2 = ((1, 0), 3.75, 4.25)
    s3 = ((3, 0), -0.5, 0.5)
    X = gf.cross_section.cross_section(width=None, sections=(s0, s1, s2, s3))
    return gf.path.extrude(P, X, simplify=0.3)


@gf.cell
def transition() -> Component:
    c = gf.Component()
    s0 = ((2, 0), -0.6, 0.6)
    s1 = ((3, 0), -1.1, 1.1)
    s2 = ((1, 0), 2.45, 3.55)
    X1 = gf.cross_section.cross_section(width=None, sections=(s0, s1, s2))

    # Create the second CrossSection that we want to transition to
    s0 = ((2, 0), -0.5, 0.5)
    s1 = ((3, 0), -1.75, 1.75)
    s2 = ((1, 0), 3.5, 6.5)
    X2 = gf.cross_section.cross_section(width=None, sections=(s0, s1, s2))

    Xtrans = gf.path.transition(cross_section1=X1, cross_section2=X2, width_type="sine")
    # Xtrans = gf.cross_section.strip(port_names=('in1', 'out1'))

    P1 = gf.path.straight(length=5)
    P2 = gf.path.straight(length=5)

    ports = {0: ("in1", "out1", "optical")}
    wg1 = gf.path.extrude(P1, X1, ports=ports)
    wg2 = gf.path.extrude(P2, X2, ports=ports)

    P4 = gf.path.euler(radius=25, angle=90, p=0.5, use_eff=False)
    wg_trans = gf.path.extrude_transition(P4, Xtrans, ports=ports)

    wg1_ref = c << wg1
    wgt_ref = c << wg_trans
    wgt_ref.connect("in1", wg1_ref.ports["out1"])

    wg2_ref = c << wg2
    wg2_ref.connect("in1", wgt_ref.ports["out1"])
    return c


component_factory = dict(
    transition=transition,
)


component_names = component_factory.keys()


@pytest.fixture(params=component_names)
def component(request: pytest.FixtureRequest) -> Component:
    return component_factory[request.param]()


def test_gds(component: Component, gds_ref: Callable[..., None]) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component, dirpath=gds_ref)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    data_regression.check(component.to_dict())


def test_path_extrude_transition() -> None:
    path = Path([(0, 0), (1, 0), (1, 1)])
    transition_xs = gf.path.transition(
        cross_section1="strip",
        cross_section2="strip",
    )
    c = path.extrude_transition(transition_xs)
    assert (c.dxmin, c.dymin, c.dxmax, c.dymax) == pytest.approx((0, -0.25, 1.25, 1))


def test_path_transform_drans() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    # Two integers select (rotation, mirror); doubles select (x, y).
    trans = gf.kdb.DTrans(1.0, 1.0)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )


def test_dynamic_taper_can_end_at_zero_without_a_port() -> None:
    xs = gf.cross_section.cross_section(width=0.5, layer=(831, 0))
    c = gf.path.straight(10, npoints=11).extrude(
        xs, width_function=lambda t: t, ports={}
    )
    assert c.area((831, 0)) == 5
    assert len(c.ports) == 0


@pytest.mark.parametrize(
    "length, spacing, padding, count",
    [(10, 0.4, 0.43, 23), (7, 0.7, 0, 11), (3, 0.1, 0, 31), (10, 0.8, 0.2, 13)],
)
def test_along_path_places_every_copy_that_fits(
    length: float, spacing: float, padding: float, count: int
) -> None:
    via = gf.components.rectangle(size=(0.01, 0.01), centered=True)
    c = gf.path.along_path(
        gf.path.straight(length), via, spacing=spacing, padding=padding
    )
    first = (length - (count - 1) * spacing) / 2
    xs = [reference.x for reference in c.insts]
    assert xs == pytest.approx([first + i * spacing for i in range(count)], abs=1e-3)


def test_along_path_reaches_the_end_of_a_bend() -> None:
    path = gf.path.arc(radius=10, angle=90)
    via = gf.components.rectangle(size=(0.01, 0.01), centered=True)
    c = gf.path.along_path(path, via, spacing=path.length() / 10, padding=0)
    assert [reference.angle for reference in c.insts] == pytest.approx(
        [9 * i for i in range(11)], abs=1
    )
    assert c.insts[-1].origin == pytest.approx((10, 10), abs=1e-3)


def test_along_path_dense_curve_does_not_extrapolate_early() -> None:
    path = gf.path.arc(radius=0.002 / np.pi, angle=180, npoints=100)
    assert np.linalg.norm(np.diff(path.points, axis=0), axis=1).max() < 1e-3
    via = gf.components.rectangle(size=(0.01, 0.01), centered=True)
    c = gf.path.along_path(path, via, spacing=path.length() / 2, padding=0)
    assert len(c.insts) == 3
    assert c.insts[-1].angle == pytest.approx(180, abs=2)
    assert c.insts[-1].origin == pytest.approx(tuple(path.points[-1]), abs=5e-4)


def test_along_path_ignores_trailing_zero_length_segment() -> None:
    arc = gf.path.arc(radius=10, angle=90)
    path = Path(np.vstack([arc.points, arc.points[-1:]]))
    via = gf.components.rectangle(size=(0.01, 0.01), centered=True)
    c = gf.path.along_path(path, via, spacing=path.length() / 10, padding=0)
    assert len(c.insts) == 11
    assert c.insts[-1].origin == pytest.approx((10, 10), abs=1e-3)
