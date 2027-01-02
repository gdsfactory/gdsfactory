"""Calls that work on a temporary directory leave nothing there."""

import tempfile
from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory._kcl import temporary_kcl
from gdsfactory.write_cells import write_cells


def _read_netlist(out: Path) -> None:
    straight = {"component": "straight"}
    gf.read.from_yaml(
        {
            "instances": {"a": straight, "b": straight},
            "placements": {"a": {"x": 0, "y": 0}, "b": {"x": 50, "y": 30}},
            "routes": {"r": {"links": {"a,o2": "b,o1"}, "settings": {}}},
        }
    )


def _write_cells(out: Path) -> None:
    gds = gf.components.straight().write_gds(out / "in.gds")
    assert list(write_cells(gds, dirpath=out / "cells").values())[0].exists()


@pytest.mark.parametrize("call", [_read_netlist, _write_cells])
def test_no_directory_is_left_behind(
    call: Callable[[Path], None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temporary, out = tmp_path / "tmp", tmp_path / "out"
    temporary.mkdir()
    out.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    call(out)
    assert not list(temporary.iterdir())


def test_temporary_kcl_closes_before_removing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with temporary_kcl("closed") as session:
        assert Path(session.path).exists()
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="closed"):
        session.revision()
