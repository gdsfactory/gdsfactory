"""Focused tests for the pure-Python geometry helpers."""

from __future__ import annotations

import math
from collections.abc import Callable

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.bends._helpers import (
    find_min_curv_bezier_control_points,
)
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


@pytest.mark.parametrize("nb_pts", [1, 2, 3])
def test_bend_optimizer_samples(monkeypatch: pytest.MonkeyPatch, nb_pts: int) -> None:
    start, end = (1.3, -2.7), (40.0, 20.0)
    curvature = _numerics.curvature

    def check_samples(path: np.ndarray, t: np.ndarray) -> np.ndarray:
        controls = [start, *zip(vertex[::2], vertex[1::2]), end]
        expected = np.asarray(geometry.bezier(controls, len(t)))
        np.testing.assert_array_equal(path, expected)
        return curvature(path, t)

    vertex = np.array([3.1, 4.7, 12.9, -9.1, 13.8, 8.2])[: 2 * nb_pts]

    def sample_once(
        func: Callable[[np.ndarray], float], _x0: list[float]
    ) -> tuple[np.ndarray, float]:
        return vertex, func(vertex)

    monkeypatch.setattr(_numerics, "curvature", check_samples)
    monkeypatch.setattr(_numerics, "nelder_mead", sample_once)
    find_min_curv_bezier_control_points(start, end, 45.0, 0.0, nb_pts=nb_pts)
