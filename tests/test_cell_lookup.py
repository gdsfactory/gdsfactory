"""Bare cell names belong to the caller, not to the first factory built."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("first", ["project", "library", "lazy"])
def test_caller_selects_cell_across_store_states(tmp_path: Path, first: str) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tiles"\nversion = "0.1"\n'
    )
    package = tmp_path / "tiles"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
import gdsfactory as gf

@gf.cell
def compass(size=(3, 5), layer=(7, 0), port_orientations=(), port_inclusion=0):
    c = gf.Component()
    c.add_rectangle(layer, 0, 0, *size)
    return c

@gf.cell
def tile(width=12):
    c = gf.Component()
    ref = c << gf.get_component("compass", size=(width, 5), layer=(7, 0))
    c.add_ports(ref.ports)
    return c
"""
    )
    script = """
import sys
import gdsfactory as gf

gf.open_store(".gdsf/store")
import tiles
if sys.argv[1] == "project":
    tiles.compass()
elif sys.argv[1] == "library":
    gf.c.compass()
for size in map(int, sys.argv[2:]):
    pad = gf.c.pad(size=(size, 12), layer=(7, 0))
    assert set(pad.ports.names()) == {"e1", "e2", "e3", "e4", "pad"}, pad.ports.names()
    assert not list(tiles.tile(width=size).ports)
"""
    for order in ([first, "31", "32"], ["lazy", "32", "31", "33"]):
        subprocess.run([sys.executable, "-c", script, *order], cwd=tmp_path, check=True)
