"""A sweep tighter than half its width is drawn as the area it covers."""

from __future__ import annotations

import math

import gdsfactory as gf
import numpy as np
import pytest
from shapely.geometry import Polygon


def _outline_area(component: gf.Component) -> float:
    """The summed area enclosed by the outlines, where crossing lobes cancel."""
    total = 0.0
    for polygon in component.get_polygons()[1, 0]:
        x, y = np.asarray(polygon).T
        total += abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return total


@pytest.mark.parametrize("angle", [30, 90, 180])
@pytest.mark.parametrize("width", [2.2, 3.0, 5.0])
def test_tight_arc_does_not_cross_itself(angle: float, width: float) -> None:
    path = gf.path.arc(radius=1, angle=angle, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    assert _outline_area(component) == pytest.approx(component.area((1, 0)), abs=1e-3)


@pytest.mark.parametrize("width", [3.0, 5.0])
def test_full_tight_turn_is_the_disk_it_covers(width: float) -> None:
    path = gf.path.arc(radius=1, angle=360, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    radius = 1 + width / 2
    assert component.area((1, 0)) == pytest.approx(math.pi * radius**2, rel=2e-3)


def test_three_quarter_tight_turn_keeps_the_overlap() -> None:
    width = 5.0
    path = gf.path.arc(radius=1, angle=270, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    outer, inner = 1 + width / 2, width / 2 - 1
    expected = 0.75 * math.pi * outer**2 + 0.25 * math.pi * inner**2
    assert component.area((1, 0)) == pytest.approx(expected, rel=3e-3)


def test_a_self_crossing_path_is_written_as_simple_polygons() -> None:
    path = gf.Path([(0, 0), (10, 10), (10, 0), (0, 10)])
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=1))
    contours = component.polygon_contours((1, 0))
    assert contours
    for contour in contours:
        assert Polygon(contour.exterior, contour.holes).is_valid


def test_a_wide_enough_bend_stays_one_polygon() -> None:
    path = gf.path.arc(radius=10, angle=90, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=3))
    (outline,) = component.get_polygons()[1, 0]
    assert len(outline) == 201
