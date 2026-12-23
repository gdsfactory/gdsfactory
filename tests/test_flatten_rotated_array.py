"""An array keeps its place when the cell that holds it is flattened."""

from __future__ import annotations

import gdsfactory as gf
import pytest

LAYER = (1, 0)


def _corners(component: gf.Component) -> list[tuple[float, float]]:
    """The lower left corner of every polygon."""
    return sorted(
        (round(min(x for x, _ in polygon), 3), round(min(y for _, y in polygon), 3))
        for polygon in component.get_polygons()[LAYER]
    )


def _array(angle: float, mirror: bool) -> gf.Component:
    unit = gf.Component()
    unit.add_polygon([(0, 0), (3, 0), (3, 1), (0, 1)], layer=LAYER)
    holder = gf.Component()
    array = holder.add_ref(unit, columns=2, rows=2, column_pitch=5, row_pitch=7)
    if mirror:
        array.mirror()
    array.rotate(angle)
    return holder


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_nested_array_reads_as_the_array_itself(angle: float, mirror: bool) -> None:
    holder = _array(angle, mirror)
    top = gf.Component()
    top << holder
    assert _corners(top) == _corners(holder)
    top.flatten()
    assert _corners(top) == _corners(holder)


def test_nested_array_turns_with_its_parent() -> None:
    top = gf.Component()
    (top << _array(90, mirror=False)).rotate(90)
    # Copies step 5 along -x and 7 along -y, each 3 by 1 rectangle turned twice.
    assert _corners(top) == [(-8, -8), (-8, -1), (-3, -8), (-3, -1)]


def test_absorbed_array_keeps_its_place() -> None:
    holder = _array(90, mirror=True)
    top = gf.Component()
    top.absorb(top << holder, levels=1)
    assert _corners(top) == _corners(holder)
