"""Focused tests for the pure-Python geometry helpers."""

from __future__ import annotations

import math

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.tapers.taper_hecken import (
    _G,
    _find_microstrip_wire_width,
    _microstrip_Z_with_Lk,
)


def _polygons(component: gf.Component) -> dict[tuple[int, int], list[np.ndarray]]:
    return {
        layer: [np.asarray(polygon) for polygon in polygons]
        for layer, polygons in component.get_polygons_points(merge=False).items()
    }


def _assert_same_polygons(
    left: dict[tuple[int, int], list[np.ndarray]],
    right: dict[tuple[int, int], list[np.ndarray]],
) -> None:
    assert left.keys() == right.keys()
    for layer in left:
        assert len(left[layer]) == len(right[layer])
        for a, b in zip(left[layer], right[layer]):
            assert a.shape == b.shape
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_sweep_large_path_matches_scalar_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cross_section = gf.CrossSection(
        "stack",
        [((1, 0), -0.25, 0.25), ((2, 0), -0.6, 0.6)],
        domain="optical",
    )
    points = geometry.euler(radius=10.0, angle=90.0, npoints=120)
    assert len(points) >= geometry._VECTORIZE_MIN_POINTS
    extra_ports = {1: ("left", "right")}

    vector = gf.Component("vector")
    geometry.sweep(
        vector,
        points,
        cross_section,
        0,
        90,
        extra_ports=extra_ports,
    )

    monkeypatch.setattr(geometry, "_VECTORIZE_MIN_POINTS", 10**9)
    scalar = gf.Component("scalar")
    geometry.sweep(
        scalar,
        points,
        cross_section,
        0,
        90,
        extra_ports=extra_ports,
    )

    _assert_same_polygons(_polygons(vector), _polygons(scalar))
    for name in ("o1", "o2", "left", "right"):
        assert vector.ports[name].center == pytest.approx(scalar.ports[name].center)
        assert vector.ports[name].width == pytest.approx(scalar.ports[name].width)


def test_sweep_large_path_with_duplicate_and_turn_matches_scalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = [(x * 0.1, 0.0) for x in range(80)]
    points.insert(20, points[20])
    turn = math.radians(200.0)
    last_x, last_y = points[-1]
    points += [
        (last_x + math.cos(turn) * 0.1 * i, last_y + math.sin(turn) * 0.1 * i)
        for i in range(1, 40)
    ]

    cross_section = gf.CrossSection("single", [((1, 0), -0.25, 0.25)], domain="optical")
    vector = gf.Component("vector")
    geometry.sweep(vector, points, cross_section, 0, 200)

    monkeypatch.setattr(geometry, "_VECTORIZE_MIN_POINTS", 10**9)
    scalar = gf.Component("scalar")
    geometry.sweep(scalar, points, cross_section, 0, 200)

    _assert_same_polygons(_polygons(vector), _polygons(scalar))


def test_arc_large_matches_scalar(monkeypatch: pytest.MonkeyPatch) -> None:
    npoints = 97
    vector = geometry.arc(radius=10.0, angle=90.0, npoints=npoints)
    monkeypatch.setattr(geometry, "_VECTORIZE_MIN_POINTS", 10**9)
    scalar = geometry.arc(radius=10.0, angle=90.0, npoints=npoints)

    assert len(vector) == len(scalar) == npoints
    np.testing.assert_allclose(vector, scalar, rtol=0, atol=1e-12)
    assert vector[0] == pytest.approx((0.0, 0.0))
    assert vector[-1] == pytest.approx((10.0, 10.0))


@pytest.mark.parametrize(
    "control_points",
    [
        ((0.0, 0.0), (5.0, 0.0), (5.0, 1.8), (10.0, 1.8)),
        ((0.0, 0.0), (4.0, 3.0), (9.0, 1.0)),
    ],
)
def test_bezier_matches_direct_bernstein_sum(
    control_points: tuple[tuple[float, float], ...],
) -> None:
    npoints = 17
    result = geometry.bezier(control_points, npoints)
    n = len(control_points) - 1
    expected = []
    for t in np.linspace(0, 1, npoints):
        x = y = 0.0
        for k, (px, py) in enumerate(control_points):
            weight = math.comb(n, k) * (1 - t) ** (n - k) * t**k
            x += weight * px
            y += weight * py
        expected.append((x, y))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_nelder_mead_plain_lists_match_quadratics() -> None:
    point, value = _numerics.nelder_mead(
        lambda p: float((p[0] - 3.0) ** 2 + 1.0), [0.0]
    )
    assert point.shape == (1,)
    assert point[0] == pytest.approx(3.0, abs=1e-3)
    assert value == pytest.approx(1.0, abs=1e-6)

    point, value = _numerics.nelder_mead(
        lambda p: float((p[0] - 1.0) ** 2 + (p[1] + 2.0) ** 2), [0.0, 0.0]
    )
    assert point.shape == (2,)
    np.testing.assert_allclose(point, [1.0, -2.0], atol=1e-3)
    assert value == pytest.approx(0.0, abs=1e-6)


def test_curvature_and_angles_match_roll_reference() -> None:
    t = np.linspace(0.0, 1.0, 30)
    points = np.column_stack([10.0 * np.cos(t), 10.0 * np.sin(t)])

    dt = (np.roll(t, -1) - np.roll(t, 1))[1:-1] / 2
    dp = (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0))[1:-1] / 2
    dp2 = (
        (np.roll(points, -1, axis=0) - points) - (points - np.roll(points, 1, axis=0))
    )[1:-1]
    dx, dy = dp[:, 0] / dt, dp[:, 1] / dt
    dx2, dy2 = dp2[:, 0] / dt**2, dp2[:, 1] / dt**2
    expected_curvature = (dx * dy2 - dx2 * dy) / (dx**2 + dy**2) ** 1.5
    np.testing.assert_allclose(
        _numerics.curvature(points, t), expected_curvature, rtol=0, atol=1e-12
    )

    rolled = np.roll(points, -1, axis=0)
    expected_angles = np.degrees(
        np.arctan2(rolled[:, 1] - points[:, 1], rolled[:, 0] - points[:, 0])
    )
    np.testing.assert_allclose(
        _numerics.angles_deg(points), expected_angles, rtol=0, atol=1e-12
    )
    assert _numerics.angles_deg(np.empty((0, 2))).shape == (0,)


def test_taper_hecken_microstrip_and_g_symmetry() -> None:
    width = _find_microstrip_wire_width(50.0, 0.25e-6, 2.0, 0.0)
    assert _microstrip_Z_with_Lk(width, 0.25e-6, 2.0, 0.0) == pytest.approx(
        50.0, rel=1e-4
    )
    assert _G(-0.3, 4.0) == -_G(0.3, 4.0)


def test_fresnel_array_matches_scalar() -> None:
    ts = np.asarray(geometry.linspace(0.0, 0.8, 37))
    cos_values, sin_values = geometry._fresnel_array(ts)
    for t, cos_value, sin_value in zip(ts, cos_values, sin_values):
        expected_cos, expected_sin = geometry._fresnel(float(t))
        assert cos_value == pytest.approx(expected_cos, abs=1e-15)
        assert sin_value == pytest.approx(expected_sin, abs=1e-15)


@pytest.mark.parametrize(
    "args",
    [
        (10.0, 90.0),
        (10.0, 180.0),
        (20.0, 45.0),
        (10.0, -90.0),
        (10.0, 90.0, 0.2, True, 101),
    ],
)
def test_euler_vectorized_matches_scalar(args: tuple[object, ...]) -> None:
    vectorized = geometry.euler(*args)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(geometry, "_EULER_MIN_POINTS", 10**9)
        scalar = geometry.euler(*args)
    assert len(vectorized) == len(scalar)
    np.testing.assert_allclose(vectorized, scalar, rtol=0, atol=1e-12)


def test_path_length_ndarray_matches_list() -> None:
    points = [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (3.0, 4.0), (-1.0, 2.0)]
    array = np.asarray(points, dtype=float)
    assert geometry.path_length(array) == pytest.approx(
        geometry.path_length(points), abs=1e-12
    )
    assert geometry.path_length(np.empty((0, 2))) == 0.0
    assert geometry.path_length(np.zeros((1, 2))) == 0.0


def test_bezier_array_matches_bezier() -> None:
    for control_points in (
        ((0.0, 0.0), (5.0, 0.0), (5.0, 1.8), (10.0, 1.8)),
        ((0.0, 0.0), (4.0, 3.0), (9.0, 1.0)),
    ):
        expected = geometry.bezier(control_points, 17)
        result = geometry._bezier_array(control_points, 17)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("turns", [0.5, 1.0, 2.0])
def test_offset_axes_array_matches_scalar(turns: float) -> None:
    theta = np.linspace(0.0, turns * 2.0 * math.pi, 96)
    points = np.column_stack((10.0 * np.cos(theta), 10.0 * np.sin(theta)))
    cos_mid, sin_mid, sin_half = geometry._offset_axes_array(points)
    expected_cos, expected_sin, expected_half = geometry._offset_axes(points.tolist())
    np.testing.assert_allclose(cos_mid, expected_cos, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sin_mid, expected_sin, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sin_half, expected_half, rtol=0, atol=1e-12)


def test_as_cross_section_keeps_profile_identity() -> None:
    cross_section = gf.cross_section.strip()
    assert geometry._as_cross_section(cross_section) is cross_section


def test_taper_hecken_g_values_match_scalar() -> None:
    from gdsfactory.component_functions.tapers.taper_hecken import _G_values

    xis = np.array([-0.75, -0.2, 0.0, 0.35, 0.9])
    values = _G_values(xis, 4.0)
    expected = [_G(float(xi), 4.0) for xi in xis]
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)


def test_nelder_mead_one_dimension_long_trajectory() -> None:
    def error(p: np.ndarray) -> float:
        return float(((p[0] - 3.7e-5) * 1e3) ** 2 * 1e12 + 0.5)

    point, value = _numerics.nelder_mead(error, 2.5e-7)
    assert point.shape == (1,)
    assert point[0] == pytest.approx(3.7e-5, abs=1e-7)
    assert value == pytest.approx(error(point), rel=1e-12)
