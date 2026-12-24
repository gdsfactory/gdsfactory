"""A leg shorter than its wire is wide keeps the wire's width."""

from __future__ import annotations

from itertools import pairwise

import gdsfactory as gf
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

WIDTH = 10.0


def _wire(points: list[tuple[float, float]]) -> list[Polygon]:
    c = gf.Component()
    gf.extrude(c, gf.rect((1, 0), WIDTH), points, ports=None)
    return [Polygon(points) for points in c.get_polygons(merge=False)[1, 0]]


def _leg(start: tuple[float, float], end: tuple[float, float]) -> Polygon:
    (x0, x1), (y0, y1) = (sorted(ends) for ends in zip(start, end))
    half = WIDTH / 2
    if y0 == y1:
        return box(x0, y0 - half, x1, y1 + half)
    return box(x0 - half, y0, x1 + half, y1)


@pytest.mark.parametrize(
    "points",
    [
        # Up past the port and back down to it.
        [(0, 0), (100, 0), (100, 1), (100, -7)],
        # Back past itself over a leg of a third of the width.
        [(0, 0), (40, 0), (40, 3), (0, 3)],
        # Around a square smaller than the width.
        [(0, 0), (40, 0), (40, 6), (34, 6), (34, -40)],
    ],
    ids=["port", "u-turn", "square"],
)
def test_every_leg_of_a_folded_wire_has_the_full_width(
    points: list[tuple[float, float]],
) -> None:
    outlines = _wire(points)
    assert all(outline.is_valid for outline in outlines)
    drawn = unary_union(outlines)
    for start, end in pairwise(points):
        leg = _leg(start, end)
        assert leg.difference(drawn).area == pytest.approx(0)
    ends = [_leg(start, end).buffer(WIDTH / 2) for start, end in pairwise(points)]
    assert drawn.difference(unary_union(ends)).area == pytest.approx(0)


def test_a_wire_with_long_legs_stays_one_mitered_outline() -> None:
    (outline,) = _wire([(0, 0), (40, 0), (40, 40), (80, 40)])
    assert len(outline.exterior.coords) == 9


def test_a_bundle_to_ports_near_its_last_corner_does_not_pinch() -> None:
    c = gf.Component()
    c.add_port("a", center=(0, 0), width=10, orientation=0, layer=(49, 0))
    c.add_port("b", center=(3, 3), width=10, orientation=270, layer=(49, 0))
    gf.routing.route_bundle_electrical(
        c, [c["a"]], [c["b"]], cross_section=gf.cross_section.metal3(width=10)
    )
    assert all(
        Polygon(points).is_valid for points in c.get_polygons(merge=False)[49, 0]
    )
