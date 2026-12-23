"""A path sampled near the grid keeps smooth edges."""

from __future__ import annotations

import gdsfactory as gf
import numpy as np
import pytest


def _edges(component: gf.Component, count: int) -> tuple[np.ndarray, np.ndarray]:
    (outline,) = component.get_polygons()[1, 0]
    points = np.asarray(outline)
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    half = len(points) // 2
    assert len(points) == 2 * half <= 2 * count
    return points[:half], points[half:][::-1]


@pytest.mark.parametrize("npoints", [200, 2000, 5000])
@pytest.mark.parametrize("width", [0.5, 2.0])
def test_dense_bend_edges_stay_on_their_radius(npoints: int, width: float) -> None:
    radius = 10.0
    path = gf.path.arc(radius=radius, angle=90, npoints=npoints)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    for edge in _edges(component, npoints):
        distance = np.hypot(edge[:, 0], edge[:, 1] - radius)
        side = np.sign(distance.mean() - radius)
        assert distance == pytest.approx(radius + side * width / 2, abs=1e-3)
        # A quarter turn only moves right and up.
        assert (np.diff(edge, axis=0) >= -1e-9).all()


def test_mismatched_or_empty_exact_is_ignored_with_insets() -> None:
    path = gf.path.arc(radius=10, angle=90, npoints=50)
    cross_section = gf.cross_section.strip(width=2)
    angles = (path.start_angle, path.end_angle)

    def area(exact: np.ndarray | None) -> float:
        component = gf.Component()
        gf.extrude(
            component,
            cross_section,
            path.points,
            angles=angles,
            insets={0: (1.0, 0.0)},
            exact=exact,
        )
        return component.area((1, 0))

    expected = area(None)
    grid = area(np.empty((0, 2)))
    assert area(path.points[:3]) == pytest.approx(grid)
    assert grid == pytest.approx(expected, rel=1e-4)


def test_extrude_rejects_non_finite_exact_and_angles() -> None:
    path = gf.path.arc(radius=10, angle=90, npoints=10)
    cross_section = gf.cross_section.strip(width=2)
    with pytest.raises(ValueError, match="shape"):
        gf.extrude(gf.Component(), cross_section, path.points, exact=np.ones((10, 1)))
    with pytest.raises(ValueError):
        gf.extrude(
            gf.Component(),
            cross_section,
            path.points,
            exact=[(0, 0), (float("nan"), 0)],
        )
    with pytest.raises(ValueError):
        gf.extrude(
            gf.Component(),
            cross_section,
            path.points,
            angles=(float("nan"), 0.0),
        )
