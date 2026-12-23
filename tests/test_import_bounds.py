"""An imported cell is as large as what it draws, however its cells are turned."""

from __future__ import annotations

from pathlib import Path

import gdsfactory as gf
import pytest

LAYER = (1, 0)


def _turned(angle: int, mirror: bool, count: int) -> gf.Component:
    unit = gf.Component()
    unit.add_polygon([(0, 0), (0.27, 0), (0.27, 150), (0, 150)], layer=LAYER)
    c = gf.Component()
    ref = c.add_ref(unit, columns=count, rows=count, column_pitch=20, row_pitch=200)
    if mirror:
        ref.mirror_x()
    ref.rotate(angle)
    return c


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_imported_cell_keeps_its_bounds(
    tmp_path: Path, angle: int, mirror: bool, count: int, suffix: str
) -> None:
    path = tmp_path / f"turned.{suffix}"
    _turned(angle, mirror, count).write(path, with_metadata=False)
    imported = gf.Component.read(path)

    drawn = [
        point
        for polygons in imported.get_polygons_points(by="tuple").values()
        for polygon in polygons
        for point in polygon
    ]
    xs, ys = zip(*drawn, strict=True)
    assert (imported.xmin, imported.ymin) == pytest.approx(
        (min(xs), min(ys)), abs=0.0005
    )
    assert (imported.xmax, imported.ymax) == pytest.approx(
        (max(xs), max(ys)), abs=0.0005
    )
