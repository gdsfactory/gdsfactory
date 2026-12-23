"""An array turned off the quarter turns is baked on export, nested or not."""

from __future__ import annotations

from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest

LAYER = (1, 0)


def _tilted_array() -> gf.Component:
    unit = gf.Component()
    unit.add_polygon([(0, 0), (3, 0), (3, 1), (0, 1)], layer=LAYER)
    holder = gf.Component()
    holder.add_ref(unit, columns=3, rows=2, column_pitch=10, row_pitch=5).rotate(30)
    return holder


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("angle", [0, 90])
def test_nested_tilted_array_is_written_as_polygons(
    tmp_path: Path, suffix: str, angle: float
) -> None:
    top = gf.Component("top")
    (top << _tilted_array()).rotate(angle)
    path = tmp_path / f"top.{suffix}"
    top.write(str(path), with_metadata=False)

    turn = np.exp(1j * np.radians(30 + angle))
    expected = [
        (10 * column + 1.5 + 1j * (5 * row + 0.5)) * turn
        for column in range(3)
        for row in range(2)
    ]
    read = gf.Component.read(path)
    assert all(not ref.cell.insts for ref in read.insts)
    written = [
        np.mean([x + 1j * y for x, y in np.asarray(polygon)[:4]])
        for polygon in read.get_polygons()[LAYER]
    ]
    assert len(written) == len(expected)
    for centre in expected:
        assert min(abs(np.asarray(written) - centre)) < 0.002
