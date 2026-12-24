"""Region edits read and replace the shapes of placed cells, as in gdsfactory9."""

from __future__ import annotations

import gdsfactory as gf
import pytest

LAYER = (1, 0)
OTHER = (2, 0)


@gf.cell
def _bar(width: float = 5.0) -> gf.Component:
    c = gf.Component()
    c.add_polygon([(0, 0), (width, 0), (width, 5), (0, 5)], layer=LAYER)
    c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=OTHER)
    c.add_label(text="bar", position=(1, 1), layer=LAYER)
    return c


def _pair(gap: float) -> gf.Component:
    c = gf.Component()
    c.add_ref(_bar())
    c.add_ref(_bar()).movex(5 + gap)
    return c


def _merged(c: gf.Component) -> list[list[tuple[float, float]]]:
    polygons = c.get_polygons_points(merge=True, by="tuple").get(LAYER, [])
    return [sorted({(round(x, 3), round(y, 3)) for x, y in p}) for p in polygons]


@pytest.mark.parametrize("remove_old_layer", [True, False])
def test_over_under_closes_a_gap_between_placed_cells(remove_old_layer: bool) -> None:
    c = _pair(0.001)
    c.over_under(LAYER, distance=0.001, remove_old_layer=remove_old_layer)
    assert _merged(c) == [[(0, 0), (0, 5), (10.001, 0), (10.001, 5)]]
    assert len(c.insts) == 2
    assert all((inst.cell.area(LAYER) == 0) is remove_old_layer for inst in c.insts)


@pytest.mark.parametrize("distance, area", [(1.0, 7 * 7), (-1.0, 3 * 3)])
def test_offset_replaces_the_shapes_of_placed_cells(
    distance: float, area: float
) -> None:
    c = gf.Component()
    c.add_ref(_bar())
    c.offset(LAYER, distance=distance)
    assert c.area(LAYER) == pytest.approx(area)
    assert c.area(OTHER) == pytest.approx(1)


def test_fix_width_drops_a_narrow_placed_cell() -> None:
    c = gf.Component()
    c.add_ref(_bar())
    c.add_ref(_bar(width=0.1)).movex(20)
    c.fix_width(LAYER, min_width=1)
    assert c.area(LAYER) == pytest.approx(25)


def test_placed_cells_themselves_stay_as_they_are() -> None:
    bar = _bar()
    c = _pair(1)
    c.offset(LAYER, distance=-1)
    assert bar.area(LAYER) == _bar().area(LAYER) == pytest.approx(25)


def test_labels_of_placed_cells_are_kept() -> None:
    c = _pair(1)
    c.offset(LAYER, distance=1)
    assert len(c.get_labels(LAYER, recursive=True)) == 2


def test_non_recursive_edits_leave_placed_cells_alone() -> None:
    c = _pair(0.001)
    c.add_polygon([(20, 0), (25, 0), (25, 5), (20, 5)], layer=LAYER)
    c.offset(LAYER, distance=1, recursive=False)
    assert c.area(LAYER) == pytest.approx(2 * 25 + 7 * 7)


def test_two_levels_down() -> None:
    c = gf.Component()
    c.add_ref(_pair(0.001))
    c.over_under(LAYER)
    assert len(_merged(c)) == 1
