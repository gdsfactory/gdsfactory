"""Clipping a hierarchy preserves placements inside the box."""

from __future__ import annotations

import gdsfactory as gf
import pytest

LAYER = (1, 0)
BOX = {"left": 0, "bottom": 0, "right": 10, "top": 10}


def _bar(size: tuple[float, float]) -> gf.Component:
    return gf.components.rectangle(layer=LAYER, port_type=None, size=size)


def _placed_at(*origins: tuple[float, float]) -> gf.Component:
    c = gf.Component()
    for origin in origins:
        c.add_ref(_bar(size=(4, 4))).move(origin)
    return c


def test_a_cell_inside_stays_placed_and_one_outside_goes() -> None:
    c = _placed_at((1, 1), (20, 1))
    c.trim(**BOX)
    assert len(c.insts) == 1
    assert c.bbox == ((1, 1), (5, 5))


def test_a_cell_across_the_edge_is_cut() -> None:
    c = _placed_at((1, 1), (8, 1))
    c.trim(**BOX)
    assert len(c.insts) == 1
    assert c.area(LAYER) == 16 + 8
    assert c.bbox == ((1, 1), (10, 5))
    assert _bar(size=(4, 4)).area(LAYER) == 16


def test_only_the_cells_on_the_edge_are_opened() -> None:
    row = _placed_at((0, 0), (5, 0), (9, 0), (15, 0))
    c = gf.Component()
    c.add_ref(row)
    c.trim(**BOX)
    assert len(c.insts) == 2
    assert c.area(LAYER) == 16 + 16 + 4


@pytest.mark.parametrize("angle", [0, 90, 30])
def test_trim_matches_a_flat_trim(angle: float) -> None:
    def build() -> gf.Component:
        c = gf.Component()
        inner = _placed_at((0, 0), (5, 3), (9, 9))
        c.add_ref_off_grid(inner).rotate(angle)
        c.add_ref(_bar(size=(1, 1)), columns=8, rows=2, column_pitch=2, row_pitch=9.5)
        c.add_label(LAYER, 90, 90, "outside")
        return c

    placed, flat = build(), build()
    placed.trim(**BOX)
    flat.trim(**BOX, flatten=True)
    assert gf.boolean(placed, flat, "xor", layer=LAYER).area(LAYER) == pytest.approx(
        0, abs=0.02
    )
    assert placed.bbox == flat.bbox
    assert placed.get_labels() == []


def test_a_placement_can_move_after_a_trim() -> None:
    c = _placed_at((20, 1), (1, 1))
    kept = list(c.insts)[1]
    c.trim(**BOX)
    kept.move((2, 0))
    c.flatten()
    assert c.bbox == ((3, 1), (7, 5))


def test_only_the_copies_of_an_array_that_meet_the_box_are_kept() -> None:
    row = gf.Component()
    row.add_ref(_bar(size=(4, 4)), columns=500, rows=500, column_pitch=5, row_pitch=5)
    nested = gf.Component()
    nested.add_ref(row).move((-1000, -1000))
    for parent in (row, nested):
        c = gf.Component()
        c.add_ref(parent)
        c.trim(**BOX)
        assert c.area(LAYER) == 4 * 16
        assert len(c.insts) == 4
