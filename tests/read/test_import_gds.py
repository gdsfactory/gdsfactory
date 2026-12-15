from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import gdsfactory as gf
from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.read.import_gds import import_gds, import_gds_multiple_top_cells


def test_import_gds_hierarchy() -> None:
    """Import a GDS with hierarchy."""
    c0 = gf.components.mzi(delta_length=11)
    gdspath = c0.write_gds()

    c = import_gds(gdspath)
    assert c.name == c0.name, c.name


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_read_error(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    gdspath = tmp_path / "missing.gds"

    with pytest.raises(RuntimeError):
        reader(gdspath)


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_post_process_error(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    gdspath = gf.components.straight().write_gds(tmp_path / "straight.gds")

    def fail_post_process(component: gf.Component) -> None:
        raise RuntimeError("post process failed")

    with pytest.raises(RuntimeError, match="post process failed"):
        reader(gdspath, post_process=(fail_post_process,))


def test_import_gds_multiple_top_cells_cellname_error(tmp_path: Path) -> None:
    gdspath = gf.components.straight().write_gds(tmp_path / "straight.gds")

    with pytest.raises(ValueError, match="Unknown cellnames requested"):
        import_gds_multiple_top_cells(gdspath, cellnames=["missing"])


def test_import_gds_array() -> None:
    """Import a GDS with InstanceArray."""
    c0 = gf.components.array(
        gf.components.compass(layer="WG"),
        rows=2,
        columns=2,
        column_pitch=10,
        row_pitch=10,
    )
    gdspath = c0.write_gds()

    c1 = import_gds(gdspath)
    assert len(c1.get_polygons()[LAYER.WG]) == 4, len(c1.get_polygons()[LAYER.WG])
