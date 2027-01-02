from __future__ import annotations

from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory.read.from_gdspaths import from_gdsdir, from_gdspaths


def test_from_gdspaths_with_paths(tmp_path: Path) -> None:
    p1 = gf.components.straight(length=5).write_gds(tmp_path / "a.gds")
    p2 = gf.components.bend_euler().write_gds(tmp_path / "b.gds")

    c = from_gdspaths([p1, str(p2)])
    assert len(c.insts) == 2


def test_from_gdspaths_with_hierarchy(tmp_path: Path) -> None:
    gdspath = gf.components.mzi(delta_length=11).write_gds(tmp_path / "mzi.gds")

    c = from_gdspaths([gdspath])
    assert len(c.insts) == 1


def test_from_gdspaths_components_and_empty() -> None:
    empty = from_gdspaths([])
    assert len(empty.insts) == 0

    c = from_gdspaths([gf.components.straight(length=5)])
    assert len(c.insts) == 1


def test_from_gdsdir(tmp_path: Path) -> None:
    gf.components.straight(length=5).write_gds(tmp_path / "a.gds")
    gf.components.bend_euler().write_gds(tmp_path / "b.gds")

    c = from_gdsdir(tmp_path)
    assert len(c.insts) == 2

    with pytest.raises(ValueError, match="does not exist"):
        from_gdsdir(tmp_path / "missing")
