"""A lookup inside a cached parent depends on which factory won."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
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


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("ambiguous", [False, True])
def test_caught_lookup_depends_on_absence_or_ambiguity(
    tmp_path: Path, restart: bool, ambiguous: bool
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tiles"\nversion = "0.1"\n'
    )
    package = tmp_path / "tiles"
    package.mkdir()
    (package / "__init__.py").touch()
    for path in (tmp_path / "one.py", tmp_path / "two.py", package / "local.py"):
        path.write_text("""
import gdsfactory as gf

@gf.cell
def optional_trace():
    return gf.Component()
""")
    (package / "design.py").write_text("""
import gdsfactory as gf

runs = []

@gf.cell
def tile():
    runs.append(1)
    try:
        gf.get_cell("optional_trace")
    except ValueError as error:
        length = 6 if "ambiguous" in str(error) else 3
    else:
        length = 12
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, length, 1)
    return c

@gf.cell
def panel():
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, tile().dxsize, 1)
    return c
""")
    setup = """
import gdsfactory as gf
gf.open_store(".gdsf/store")
from tiles.design import panel, runs
"""
    if ambiguous:
        setup += "import one, two\n"
    before = f"""
assert panel().dxsize == {6 if ambiguous else 3}
assert panel().dxsize == {6 if ambiguous else 3}
assert len(runs) == 1
with open("key", "w") as out:
    print(panel().key, file=out)
"""
    after = """
import tiles.local
assert panel().dxsize == 12
with open("key") as inp:
    assert panel().key != int(inp.read())
count = len(runs)
assert panel().dxsize == 12
assert len(runs) == count
"""
    for body in [before, after] if restart else [before + after]:
        subprocess.run([sys.executable, "-c", setup + body], cwd=tmp_path, check=True)


@pytest.mark.parametrize("restart", [False, True])
def test_qualified_miss_precedes_the_leaf_fallback(
    tmp_path: Path, restart: bool
) -> None:
    (tmp_path / "provider.py").write_text("""
import gdsfactory as gf

@gf.cell
def variant():
    return gf.Component()
""")
    (tmp_path / "consumer.py").write_text("""
import gdsfactory as gf

@gf.cell
def variant():
    return gf.Component()

@gf.cell
def probe():
    # The closest leaf remains consumer.variant even after an exact
    # match for the original dotted name becomes available.
    factory = gf.get_cell("provider.variant")
    width = 12 if factory.__module__ == "provider" else 3
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, width, 1)
    return c
""")
    setup = """
import gdsfactory as gf
gf.open_store("store")
from consumer import probe
"""
    before = """
assert probe().dxsize == 3
with open("key", "w") as out:
    print(probe().key, file=out)
"""
    after = """
import provider
assert probe().dxsize == 12
with open("key") as inp:
    assert probe().key != int(inp.read())
"""
    for body in [before, after] if restart else [before + after]:
        subprocess.run([sys.executable, "-c", setup + body], cwd=tmp_path, check=True)


_TILE_RUNS: list[int] = []


def test_bound_hits_are_cached_without_rerunning_the_body(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    _TILE_RUNS.clear()

    @gf.cell
    def tile() -> gf.Component:
        _TILE_RUNS.append(1)
        cross_section = gf.get_cross_section("strip")
        component = gf.Component()
        component.add_rectangle(cross_section.layer, 0, 0, 1, cross_section.width)
        return component

    first = tile()
    second = tile()
    third = tile()
    assert len(_TILE_RUNS) == 1
    assert second.key == first.key
    assert third is second
