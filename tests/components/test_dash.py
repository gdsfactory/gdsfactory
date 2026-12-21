"""The dash tip Beziers stay simple for the default and long tips."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

import gdsfactory as gf


@pytest.mark.parametrize(
    ("width", "width_end", "tip_length"),
    [
        (10.0, 1.0, 2.0),
        (10.0, 0.5, 5.0),
        (6.0, 1.0, 3.0),
        (10.0, 1.0, 0.5),
        (1.0, 10.0, 5.0),
        (10.0, 1.0, 10.0),
    ],
)
def test_dash_tips_do_not_cross(
    width: float, width_end: float, tip_length: float
) -> None:
    component = gf.components.dash(
        width=width, width_end=width_end, tip_length=tip_length
    )
    (outline,) = next(iter(component.get_polygons_points().values()))
    polygon = Polygon(outline)
    assert polygon.is_valid, polygon
    assert polygon.area > 0


def test_a_longer_tip_arcs_farther_until_it_caps() -> None:
    def tip_top(tip_length: float) -> float:
        component = gf.components.dash(width=10.0, width_end=1.0, tip_length=tip_length)
        (outline,) = next(iter(component.get_polygons_points().values()))
        return Polygon(outline).bounds[3]

    assert tip_top(0.5) < tip_top(1.0) < tip_top(5.0)
    assert tip_top(5.0) == pytest.approx(tip_top(10.0))
