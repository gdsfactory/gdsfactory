"""A lookup inside a cached parent depends on which factory won."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("restart", [False, True])
def test_nearer_declaration_invalidates_cached_ancestors(
    tmp_path: Path, restart: bool
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tiles"\nversion = "0.1"\n'
    )
    package = tmp_path / "tiles"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "local.py").write_text("""
import gdsfactory as gf

@gf.cell
def rectangle(size=(6, 2)):
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, 2 * size[0], size[1])
    return c
""")
    (package / "design.py").write_text("""
import gdsfactory as gf

runs = []

@gf.cell
def tile(n=6):
    runs.append(n)
    # Even inspecting the selected factory can affect geometry without
    # producing any child artifact whose revision could invalidate us.
    fn = gf.get_cell("rectangle")
    width = n if fn.__module__.startswith("gdsfactory.") else 2 * n
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, width, 1)
    return c

@gf.cell
def panel(n=6):
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, tile(n).dxsize, 1)
    return c
""")
    setup = """
import gdsfactory as gf
gf.open_store(".gdsf/store")
from tiles.design import tile, panel, runs
"""
    before = """
assert tile().dxsize == 6
assert panel().dxsize == 6
with open("keys", "w") as out:
    print(tile().key, panel().key, file=out)
"""
    after = """
import tiles.local
assert panel(7).dxsize == 14
assert panel().dxsize == 12
assert tile().dxsize == 12
with open("keys") as inp:
    old_tile, old_panel = map(int, inp.read().split())
assert tile().key != old_tile
assert panel().key != old_panel
count = len(runs)
assert panel().dxsize == 12
assert tile().dxsize == 12
assert len(runs) == count
"""
    for body in [before, after] if restart else [before + after]:
        subprocess.run([sys.executable, "-c", setup + body], cwd=tmp_path, check=True)
