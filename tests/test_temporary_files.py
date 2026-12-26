"""Calls that work on a temporary directory leave nothing there."""

import tempfile
from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest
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
