"""Short profile choices are inputs even when the consumer draws its own shapes."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("restart", [False, True])
def test_cached_profile_choice(tmp_path: Path, restart: bool) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="fabric"\n')
    (tmp_path / "fabric.py").write_text("""
import gdsfactory as gf

@gf.xsection
def strip():
    return gf.rect((71, 2), 0.56)
""")
    (tmp_path / "design.py").write_text("""
import gdsfactory as gf

@gf.cell
def trace(n=3):
    xs = gf.get_cross_section("strip")
    c = gf.Component()
    c.add_rectangle(xs.layer, 0, 0, n, xs.width)
    return c

@gf.cell
def marked():
    strip = gf.get_active_pdk().cross_section_factory("strip")
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, 1, 3 if strip.__module__ == "fabric" else 1)
    return c
""")
    setup = """
import gdsfactory as gf
gf.open_store("store")
from design import marked, trace
"""
    before = """
assert trace().dysize == 0.5
assert marked().dysize == 1
"""
    after = """
import fabric
assert trace(4).dysize == 0.56
assert marked().dysize == 3
assert trace().dysize == 0.56
assert set(trace().get_polygons_points(by="tuple")) == {(71, 2)}
"""
    for body in [before, after] if restart else [before + after]:
        subprocess.run([sys.executable, "-c", setup + body], cwd=tmp_path, check=True)
