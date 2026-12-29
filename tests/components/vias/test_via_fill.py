"""A via array keeps its last row and column when they fit exactly."""

from collections.abc import Callable
from functools import partial

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("stack", [gf.c.via_stack, gf.c.via_stack_with_offset])
@pytest.mark.parametrize(
    ("size", "pitch", "columns", "rows"),
    [
        ((1.4, 1.4), 0.2, 7, 7),
        ((1.4, 1.0), 0.2, 7, 5),
        ((1.4, 1.4), 0.3, 5, 5),
        # One grid step short of the exact fit.
        ((1.399, 1.4), 0.2, 6, 7),
        ((0.2, 0.2), 0.2, 1, 1),
    ],
)
def test_exact_fit(
    stack: Callable[..., gf.Component],
    size: tuple[float, float],
    pitch: float,
    columns: int,
    rows: int,
) -> None:
    via = partial(gf.c.via, size=(0.1, 0.1), enclosure=0.05, pitch=pitch)
    c = stack(size=size, layers=("M1", "M2"), vias=(None, via))
    (polygons,) = c.get_polygons(layers=("VIAC",)).values()
    corners = {
        (round(min(x for x, _ in points), 3), round(min(y for _, y in points), 3))
        for points in polygons
    }
    assert len({x for x, _ in corners}) == columns
    assert len({y for _, y in corners}) == rows
    assert len(polygons) == len(corners) == columns * rows
