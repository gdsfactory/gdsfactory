from __future__ import annotations

import warnings
from typing import Any

import klayout.db as kdb
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.difftest import difftest
from gdsfactory.gpdk import LAYER
from gdsfactory.path import InferredAngleWarning, Path, _parabolic_transition


def test_path_zero_length() -> None:
    c = gf.components.straight(length=0.5e-3, cross_section="strip")
    assert c.area((1, 0)) == 0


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


def looploop(num_pts: int = 1000) -> npt.NDArray[np.signedinteger[Any]]:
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


def test_gds(component: Component) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    data_regression.check(component.to_dict())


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
    assert p.length() == pytest.approx(56.545, abs=1e-3), p.length()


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

    path = Path([(i, 0) for i in range(10)])
    path.mirror((0, 0), (1, 0))
    np.testing.assert_array_almost_equal(
        path.points, np.array([(i, 0) for i in range(10)], dtype=np.float64)
    )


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


def test_path_hash_geometry() -> None:
    assert (
        Path([(0, 0), (1, 1), (2, 0)]).hash_geometry()
        == Path([(0, 0), (1, 1), (2, 0)]).hash_geometry()
    )


def test_path_extrude_transition() -> None:
    path = Path([(0, 0), (1, 0), (1, 1)])
    transition = gf.path.transition(
        cross_section1="strip",
        cross_section2="strip",
    )
    c = path.extrude_transition(transition)
    assert c.bbox() == kdb.DBox(0, -0.25, 1.25, 1)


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


def test_path_bbox() -> None:
    path = Path([(0, 0), (1, 0), (1, 1)])
    assert path.bbox() == kdb.DBox(0, 0, 1, 1)


def test_path_transform_drans() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    trans = kdb.DTrans(x=1, y=1)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )


def test_path_transform_trans() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    trans = kdb.Trans(x=1000, y=1000)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )


def test_path_transform_icplx() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    trans = kdb.ICplxTrans(x=1000, y=1000)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )
    assert gf.path.Path().kcl is gf.kcl


@pytest.mark.parametrize(
    "trans",
    [
        kdb.DCplxTrans(3, 4),
        kdb.DCplxTrans(1, 45, False, 0, 0),
        kdb.DCplxTrans(1, 0, True, 0, 10),  # what mirror_y(5) builds
        kdb.DCplxTrans(1, 180, True, 8, 0),  # what mirror_x(4) builds
        kdb.DCplxTrans(1, 90, True, 5, 7),
        kdb.DCplxTrans(1, 30, True, -2, 3),
        kdb.DCplxTrans(2.0, 0, False, 0, 0),
        kdb.DCplxTrans(1.5, 45, True, 1, -1),
    ],
)
def test_path_transform_matches_klayout(trans: kdb.DCplxTrans) -> None:
    """Path.transform must compose the transformation the way KLayout does.

    KLayout applies magnification, then mirroring at the x-axis, then rotation,
    then displacement. Applying the mirror last instead negates the displacement,
    which makes mirror_y(y) reflect about y = -y.
    """
    points = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0)]
    path = Path(points)
    path.transform(trans)
    expected = np.array(
        [(p.x, p.y) for p in (trans.trans(kdb.DPoint(*xy)) for xy in points)]
    )
    np.testing.assert_allclose(path.points, expected, atol=1e-12)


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


def test_path_angle() -> None:
    p = gf.path.euler(
        radius=5,
        angle=180,
        p=1,
        use_eff=True,
    )
    p.drotate(-90)
    c = p.extrude(cross_section=gf.cross_section.strip)
    assert np.isclose(c.area("WG"), 11.409315999999999)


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


# ---------------------------------------------------------------------------
# Additional hypothesis property-based tests
# ---------------------------------------------------------------------------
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
def test_small_radius_bend_stays_curved(bend: Any) -> None:
    """Small-radius bends must keep enough points to be a curve, not a chord (#4557).

    The arc-length npoints formula underflows for small radii, so before the floor
    a tight bend collapsed to 2-3 points (a straight chord).
    """
    # a tight 90 degree bend should be sampled as a curve
    assert len(bend(radius=0.5, angle=90).points) > 10
    # even a shallow tight bend should not be a bare 2-point chord
    assert len(bend(radius=0.5, angle=10).points) >= 3


@pytest.mark.parametrize("bend", [gf.path.arc, gf.path.euler])
def test_bend_npoints_floor_does_not_change_default_radius(bend: Any) -> None:
    """The floor must not alter default-radius bends (arc-length count dominates)."""
    # radius=10 is the default; the arc-length count (>50) already dominates the
    # angular floor (19 points for a 90 degree bend), so geometry is unchanged.
    assert len(bend(radius=10, angle=90).points) > 50


@pytest.mark.parametrize("bend", [gf.path.arc, gf.path.euler])
def test_bend_zero_angle_does_not_explode(bend: Any) -> None:
    """A near-zero angle must not blow up npoints (the #4337 failure mode)."""
    assert len(bend(radius=0.5, angle=0).points) <= 3
    assert len(bend(radius=0.5, angle=1e-4).points) <= 5


def test_bend_explicit_npoints_is_honored() -> None:
    """An explicit npoints must win over the floor, unchanged from prior behavior."""
    assert len(gf.path.arc(radius=0.5, angle=90, npoints=4).points) == 4


def _cosine_sbend_points(npoints: int = 101) -> npt.NDArray[np.float64]:
    """Returns a sampled S-bend whose tangent is 0 deg at both ends."""
    t = np.linspace(0, 1, npoints)
    return np.column_stack((20 * t, 5 * (1 - np.cos(np.pi * t)) / 2))


def test_extrude_warns_on_almost_manhattan_inferred_angles() -> None:
    path = Path(_cosine_sbend_points())
    assert path.end_angle == pytest.approx(0.3534, abs=1e-4)

    with pytest.warns(InferredAngleWarning, match="inferred from the") as record:
        c = path.extrude(cross_section="strip")
    assert len(record) == 2
    assert "start_angle=0" in str(record[0].message)
    assert "end_angle=0" in str(record[1].message)
    assert c.ports["o2"].orientation == pytest.approx(0.3534, abs=1e-4)


def test_inferred_angle_warning_can_be_filtered_by_category() -> None:
    path = Path(_cosine_sbend_points())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=InferredAngleWarning)
        path.extrude(cross_section="strip")


def test_extrude_does_not_warn_with_explicit_angles() -> None:
    points = _cosine_sbend_points()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = Path(points, start_angle=0, end_angle=0).extrude(cross_section="strip")
        assert c.ports["o1"].orientation == 180
        assert c.ports["o2"].orientation == 0

        # angles set after the path was created
        path = Path(points)
        path.start_angle = 0
        path.end_angle = 0
        path.extrude(cross_section="strip")

        # keeping the inferred angle on purpose
        inferred = Path(points).end_angle
        Path(points, start_angle=inferred, end_angle=inferred).extrude(
            cross_section="strip"
        )


def test_extrude_does_not_warn_on_exact_angles() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # straight ends are exact, even when they are almost Manhattan
        Path([(0, 0), (10, 0.3)]).extrude(cross_section="strip")
        Path([(0, 0), (5, 0.15), (10, 0.3)]).extrude(cross_section="strip")
        # corners of a polyline are not a sampled curve
        Path([(0, 0), (10, 0), (10.1, 5)]).extrude(cross_section="strip")
        Path([(0, 0), (10, 0), (20, 0.5)]).extrude(cross_section="strip")
        Path([(0, 0), (10, 0), (20, 0.5), (30, 0)]).extrude(cross_section="strip")
        # built-in curves set their angles analytically
        (gf.path.arc(radius=10, angle=30) + gf.path.arc(radius=10, angle=-30)).extrude(
            cross_section="strip"
        )
        gf.path.euler(radius=10, angle=90).extrude(cross_section="strip")
        gf.components.bend_s(size=(20, 5))
        gf.components.bezier(with_manhattan_facing_angles=False)


def _curve_with_straight_start() -> npt.NDArray[np.float64]:
    """Returns a straight lead-in followed by a sampled curve.

    The start angle is exact, so appending the points does not rotate them, and
    only the end angle is inferred from a turning segment.
    """
    return np.vstack(([(-5.0, 0.0)], _cosine_sbend_points()))


@pytest.mark.parametrize(
    "build",
    [
        lambda points: Path(Path(points)),
        lambda points: Path(points).copy(),
        lambda points: gf.path.straight(5).append(Path(points)),
        lambda points: gf.path.straight(5).append(points),
        lambda points: gf.path.straight(5) + Path(points),
        lambda points: Path([gf.path.straight(5), points]),
    ],
    ids=["path", "copy", "append_path", "append_points", "add", "list"],
)
def test_derived_path_keeps_inferred_angles(build: Any) -> None:
    with pytest.warns(UserWarning, match="end_angle was inferred") as record:
        build(_curve_with_straight_start()).extrude(cross_section="strip")
    assert len(record) == 1


def test_appending_a_straight_end_clears_the_inferred_angle() -> None:
    path = Path(_curve_with_straight_start())
    path.append(gf.path.straight(5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path.extrude(cross_section="strip")


@pytest.mark.parametrize("extrude", [Path.extrude, gf.path.extrude])
def test_inferred_angle_warning_points_at_the_caller(extrude: Any) -> None:
    path = Path(_curve_with_straight_start())
    with pytest.warns(UserWarning, match="inferred from the") as record:
        extrude(path, cross_section="strip")
    assert record[0].filename == __file__


def test_inferred_angle_warning_comes_after_argument_checks() -> None:
    path = Path(_curve_with_straight_start())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="exactly one of"):
            gf.path.extrude(path)
