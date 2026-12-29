"""Short legs keep their full width even when an inside miter folds."""

from __future__ import annotations

import gdsfactory as gf
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


@pytest.mark.parametrize(
    ("points", "rectangles"),
    [
        (
            [(0, 0), (100, 0), (100, 1), (100, -7)],
            [(0, -5, 100, 5), (95, -7, 105, 1)],
        ),
        (
            [(0, 0), (40, 0), (40, 3), (0, 3)],
            [(0, -5, 45, 8)],
        ),
        (
            [(0, 0), (40, 0), (40, 6), (34, 6), (34, -40)],
            [(0, -5, 45, 5), (29, -5, 45, 11), (29, -40, 39, 11)],
        ),
    ],
    ids=["retrace", "u-turn", "square"],
)
def test_short_legs_cover_the_wire(
    points: list[tuple[int, int]], rectangles: list[tuple[int, int, int, int]]
) -> None:
    expected = unary_union([box(*rect) for rect in rectangles])
    for path in (points, points[::-1]):
        component = gf.Component()
        gf.extrude(component, gf.rect((1, 0), 10), path, ports=None)
        outlines = [Polygon(p) for p in component.get_polygons(merge=False)[1, 0]]
        assert all(p.is_valid for p in outlines)
        assert unary_union(outlines).equals(expected)
