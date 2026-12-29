"""An outline with more points than a GDS polygon holds is written in few pieces."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import gdsfactory as gf
import numpy as np
import pytest

LAYER = (1, 0)
MAX_POINTS = 4094


def _spiral() -> gf.Component:
    angle = np.linspace(0, 100 * np.pi, 20_001)
    radius = 5 + 0.4 * angle
    c = gf.Component()
    c.add_polygon(
        np.concatenate(
            [
                np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)[::step]
                for r, step in ((radius, 1), (radius + 0.5, -1))
            ]
        ),
        layer=LAYER,
    )
    return c


def _plate_with_holes() -> gf.Component:
    plate = gf.components.rectangle(size=(310, 310), layer=LAYER)
    holes = gf.Component()
    for index in range(900):
        hole = holes.add_ref(gf.components.circle(radius=3 + index % 3, layer=LAYER))
        hole.move((10 + 10.007 * (index % 30), 10 + 10.003 * (index // 30)))
    return gf.boolean(plate, holes, operation="not", layer=LAYER)


@pytest.mark.parametrize("build", [_spiral, _plate_with_holes])
def test_large_outline_is_written_whole_in_few_pieces(
    build: Callable[[], gf.Component], tmp_path: pathlib.Path
) -> None:
    c = build()
    points = sum(len(p) for p in c.get_polygons(by="tuple")[LAYER])
    assert points > MAX_POINTS
    read = gf.import_gds(c.write_gds(tmp_path / "outline.gds"))
    pieces = read.get_polygons(by="tuple")[LAYER]
    assert max(len(p) for p in pieces) <= MAX_POINTS
    assert len(pieces) <= 4 * points / MAX_POINTS + 1
    difference = gf.boolean(c, read, operation="xor", layer=LAYER)
    assert difference.area(LAYER) == 0
    # Pieces that overlapped would add up to more than the outline.
    total = 0.0
    for points_of_piece in pieces:
        piece = gf.Component()
        piece.add_polygon(points_of_piece, layer=LAYER)
        total += piece.area(LAYER)
    assert total == pytest.approx(c.area(LAYER), abs=1e-6)
