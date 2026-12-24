from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory.write_cells import (
    get_import_gds_script,
    get_script,
    write_cells,
    write_cells_recursively,
)

_GDS_DIR = Path(__file__).parent / "gds"


def test_write_cells_recursively(tmp_path: Path) -> None:
    gdspath = _GDS_DIR / "mzi2x2.gds"
    gf.clear_cache()
    gdspaths = write_cells_recursively(gdspath=gdspath, dirpath=tmp_path)
    assert len(gdspaths) == 10, len(gdspaths)


def test_write_cells(tmp_path: Path) -> None:
    gdspath = _GDS_DIR / "alphabet_3top_cells.gds"
    gf.clear_cache()
    gdspaths = write_cells(gdspath=gdspath, dirpath=tmp_path)
    assert len(gdspaths) == 3, len(gdspaths)


@pytest.mark.parametrize("writer", [write_cells, write_cells_recursively])
def test_write_cells_read_error(
    tmp_path: Path, writer: Callable[..., dict[str, Path]]
) -> None:
    gdspath = tmp_path / "missing.gds"

    with pytest.raises(RuntimeError):
        writer(gdspath=gdspath, dirpath=tmp_path / "out")


@pytest.mark.parametrize("writer", [write_cells, write_cells_recursively])
def test_write_cells_output_dir_error(
    tmp_path: Path, writer: Callable[..., dict[str, Path]]
) -> None:
    gdspath = gf.components.straight().write_gds(tmp_path / "straight.gds")
    dirpath = tmp_path / "not_a_directory"
    dirpath.write_text("file blocks directory creation")

    with pytest.raises(FileExistsError):
        writer(gdspath=gdspath, dirpath=dirpath)


def test_get_import_gds_script(tmp_path: Path) -> None:
    path = tmp_path / "test.gds"
    gf.components.mzi().write_gds(path)
    script = get_import_gds_script(tmp_path)
    assert script, "Script should not be empty"

    script = get_script(path, module="test_module")
    assert "test_module.test()" in script


def test_get_import_gds_script_no_dir() -> None:
    with pytest.raises(ValueError, match="does not exist"):
        get_import_gds_script("nonexistent_dir")


def test_get_import_gds_script_empty_dir(tmp_path: Path) -> None:
    dirpath = tmp_path / "empty_dir"
    dirpath.mkdir(exist_ok=True)
    with pytest.raises(ValueError, match=r"No GDS files found at .*"):
        get_import_gds_script(dirpath)


def test_write_cells_writes_only_top_cells(tmp_path: Path) -> None:
    leaf = gf.Component("write_leaf")
    leaf.add_polygon([(0, 0), (1, 0), (1, 1)], (1, 0))
    mid = gf.Component("write_mid")
    mid << leaf
    top = gf.Component("write_top")
    top << mid
    gdspath = top.write_gds(tmp_path / "nested.gds")

    gdspaths = write_cells(gdspath, tmp_path / "top")
    assert list(gdspaths) == ["write_top"]
    # The written file still holds the cells below the top cell.
    assert len(write_cells_recursively(gdspaths["write_top"], tmp_path / "all")) == 3
