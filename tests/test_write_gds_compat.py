"""Component.write_gds honors the gdsfactory9 options it can translate."""

from __future__ import annotations

import pathlib
import re
import warnings

import pytest
from gdsfactory._migration import GdsfDivergenceWarning

import gdsfactory as gf


def _component() -> gf.Component:
    component = gf.Component("compat_long_cell_name")
    component.add_polygon([(0, 0), (2, 0), (2, 1), (0, 1)], layer=(1, 0))
    component.add_port("o1", center=(0, 0), orientation=180, width=0.5, layer=(1, 0))
    return component


def test_save_options_translate_length_and_context(tmp_path: pathlib.Path) -> None:
    class Options:
        gds2_max_cellname_length = 10
        write_context_info = False

    component = _component()
    path = component.write_gds(tmp_path / "options.gds", save_options=Options())
    data = path.read_bytes()
    assert b"$$$CONTEXT_INFO$$$" not in data
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert names and all(re.fullmatch(r"[A-Za-z0-9_]{1,10}", name) for name in names)
    assert len(gf.Component.read(path).ports) == 0


def test_with_metadata_false_wins_over_save_options(tmp_path: pathlib.Path) -> None:
    class Options:
        write_context_info = True

    path = _component().write_gds(
        tmp_path / "metadata.gds", save_options=Options(), with_metadata=False
    )
    assert b"$$$CONTEXT_INFO$$$" not in path.read_bytes()


def test_max_name_length_argument_is_accepted(tmp_path: pathlib.Path) -> None:
    path = _component().write_gds(tmp_path / "length.gds", max_name_length=12)
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert all(len(name) <= 12 for name in names)


@pytest.mark.parametrize(
    "option", ["exclude_layers", "no_empty_cells", "deduplicate_cell_names"]
)
def test_unimplemented_write_gds_options_warn(
    tmp_path: pathlib.Path, option: str
) -> None:
    component = _component()
    path = tmp_path / f"{option}.gds"
    with pytest.warns(GdsfDivergenceWarning, match=option):
        if option == "exclude_layers":
            component.write_gds(path, exclude_layers=[(2, 0)])
        elif option == "no_empty_cells":
            component.write_gds(path, no_empty_cells=True)
        else:
            component.write_gds(path, deduplicate_cell_names=False)


def test_a_small_save_options_length_warns_and_is_ignored(
    tmp_path: pathlib.Path,
) -> None:
    class Options:
        gds2_max_cellname_length = 8

    with pytest.warns(GdsfDivergenceWarning, match="gds2_max_cellname_length"):
        path = _component().write_gds(tmp_path / "small.gds", save_options=Options())
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert "compat_long_cell_name" in names


def test_write_oas_forwards_naming_options(tmp_path: pathlib.Path) -> None:
    path = _component().write_oas(
        tmp_path / "options.oas", max_name_length=10, with_metadata=False
    )
    names = [cell.cell_name() for cell in gf.read_gds(str(path))]
    assert names and all(len(name) <= 10 for name in names)
    assert b"KLAYOUT_CONTEXT" not in path.read_bytes()
    assert len(gf.Component.read(path).ports) == 0


def test_default_write_gds_does_not_warn(tmp_path: pathlib.Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _component().write_gds(tmp_path / "quiet.gds")
