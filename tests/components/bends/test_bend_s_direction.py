"""The S-bend follows the direction of its path, including a negative x size."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

import gdsfactory as gf


@pytest.mark.parametrize("size", [(-10.0, 2.0), (-10.0, -2.0)])
def test_bend_s_negative_x_sweeps_a_simple_polygon(size: tuple[float, float]) -> None:
    component = gf.components.bend_s(size=size)
    (outline,) = next(iter(component.get_polygons_points().values()))
    assert Polygon(outline).is_valid
    mirror = gf.components.bend_s(size=(abs(size[0]), size[1]))
    assert component.area((1, 0)) == pytest.approx(mirror.area((1, 0)), rel=1e-4)
    assert component.ports["o1"].center == (0.0, 0.0)
    assert component.ports["o2"].center == size
    assert component.ports["o1"].orientation == 0.0
    assert component.ports["o2"].orientation == 180.0
