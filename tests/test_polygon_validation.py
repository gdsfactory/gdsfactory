"""Authored polygons must have at least three distinct points before storage or export."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    "points",
    [[(0, 0), (1, 1)], [(0, 0), (1, 1), (0, 0)], [(0, 0)]],
)
def test_add_polygon_rejects_fewer_than_three_distinct_points(
    points: list[tuple[float, float]],
) -> None:
    component = gf.Component("p")
    with pytest.raises(ValueError, match="three distinct"):
        component.add_polygon(points, layer=(1, 0))
    assert component.element_count() == 0


@pytest.mark.parametrize(
    "points",
    [[(0, 0), (2, 2), (2, 0), (0, 2)], [(0, 0), (1, 0), (2, 0)]],
)
def test_add_polygon_still_accepts_three_or_more_distinct_points(
    points: list[tuple[float, float]],
) -> None:
    component = gf.Component("p")
    component.add_polygon(points, layer=(1, 0))
    assert component.element_count() == 1


@pytest.mark.parametrize("factory", ["ring", "torus", "rectangle_with_slits"])
def test_a_self_touching_outline_still_builds(factory: str) -> None:
    component = getattr(gf.components, factory)()
    assert component.element_count() > 0


@pytest.mark.parametrize("factory", ["bent_beam", "spiral_inductor"])
def test_an_existing_self_touching_cell_still_builds(factory: str) -> None:
    component = getattr(gf.components, factory)()
    assert component.element_count() > 0
