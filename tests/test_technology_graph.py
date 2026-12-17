"""Python execution against the native import graph, with fresh interpreters."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


def write(root: Path, path: str, source: str = "") -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(textwrap.dedent(source))


def run(root: Path, program: str) -> None:
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)], cwd=root, check=True
    )


@pytest.fixture
def design(tmp_path: Path) -> Path:
    for package in ["fab", "fab/blue", "fab/red", "bridge", "chip", "optional"]:
        write(tmp_path, f"{package}/__init__.py")
    write(tmp_path, "pyproject.toml", '[project]\nname="chip"\n')
    write(
        tmp_path, "optional/__init__.py", "raise RuntimeError('optional initializer')"
    )
    write(tmp_path, "chip/other.py", "import optional.plugin")
    write(
        tmp_path,
        "fab/blue/tech.py",
        """
        import gdsfactory as gf
        from gdsfactory.technology import LayerMap
        def make():
            return gf.Technology(layers=LayerMap("blue",WG=(31,0)),dbu=0.0005)
        TECH = make()
    """,
    )
    write(tmp_path, "fab/blue/other.py", "TECH = 1\nraise RuntimeError('not selected')")
    write(
        tmp_path,
        "fab/red/process.py",
        """
        from fab.blue.tech import TECH as BASE
        from gdsfactory.technology import LayerMap
        TECH = BASE.copy(layers=LayerMap("red",WG=(41,0)),dbu=0.001)
    """,
    )
    write(
        tmp_path,
        "fab/blue/draw.py",
        """
        import gdsfactory as gf
        @gf.cell
        def rectangle():
            c = gf.Component()
            c.add_rectangle("WG",0,0,1,3)
            return c
    """,
    )
    write(tmp_path, "bridge/__init__.py", "from .wrapper import part")
    write(
        tmp_path,
        "bridge/wrapper.py",
        """
        import gdsfactory as gf
        from fab.blue.draw import rectangle as device
        @gf.cell
        def part():
            c = gf.Component()
            c << device()
            return c
    """,
    )
    write(
        tmp_path,
        "chip/layout.py",
        """
        import gdsfactory as gf
        from bridge import part
        @gf.cell
        def top():
            c = gf.Component()
            c.add_rectangle("WG",2,0,3,3)
            c << part()
            return c
    """,
    )
    return tmp_path


def test_concurrent_notebook_builds_keep_their_store_and_grid(tmp_path: Path) -> None:
    # No project, no active kit. Enter both builds before either one draws.
    run(
        tmp_path,
        """
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import tempfile
        import gdsfactory as gf

        tempfile.tempdir = str(__import__("pathlib").Path.cwd())
        generic = gf.c.straight()
        barrier = Barrier(2, timeout=15)
        def build(dbu):
            tech = gf.gpdk.TECH.copy(dbu=dbu)
            with gf.build(tech=tech):
                barrier.wait()
                observed = (gf.kcl.dbu, gf._store().dbu)
                cell = gf.c.straight(length=2.002)
                barrier.wait()
                assert observed == (dbu, dbu), observed
                assert cell.kcl.dbu == dbu and cell.dxmax == 2.002
                return cell.store_path

        with ThreadPoolExecutor(2) as pool:
            paths = list(pool.map(build, [0.0005, 0.002]))
        assert len({*paths, generic.store_path}) == 3
        assert gf.kcl.dbu == gf._store().dbu == 0.001
        """,
    )


def test_explicit_generic_export_is_a_boundary(design: Path) -> None:
    write(design, "chip/tech.py", "from gdsfactory.gpdk.tech import TECH as TECH")
    run(
        design,
        """
        import gdsfactory as gf
        from gdsfactory._context import _resolve
        selected = _resolve("chip.layout")
        assert selected.owner == "gdsfactory"
        assert selected.tech is gf.gpdk.TECH
        """,
    )


def test_transitive_warm_selection_and_explicit_rehosting(design: Path) -> None:
    program = """
        import sys
        from pathlib import Path
        import gdsfactory as gf
        from chip.layout import top
        assert "optional" not in sys.modules
        assert "fab.blue.tech" not in sys.modules
        def verify(cell, owner, layer, dbu):
            assert Path(cell.store_path).name == owner
            assert cell.kcl.dbu == dbu
            assert cell.area(layer) == 6
            copy = cell.copy()
            copy.flatten()
            assert sorted(copy.layers) == [layer]
            assert copy.area(layer) == 6
        a = top()
        verify(a,"fab.blue",(31,0),0.0005)
        from fab.red.process import TECH as red
        with gf.build(tech=red):
            verify(top(),"fab.red",(41,0),0.001)
            verify(a,"fab.blue",(31,0),0.0005)
        verify(top(),"fab.blue",(31,0),0.0005)
        assert "optional" not in sys.modules
        assert "fab.blue.other" not in sys.modules
    """
    run(design, program)
    run(design, program)
    write(design, "bridge/tech.py", "from fab.red.process import TECH")
    run(
        design,
        """
        from chip.layout import top
        c = top()
        assert c.store_path.endswith("fab.red")
        assert c.area((41,0)) == 6
    """,
    )


@pytest.mark.parametrize("src", [False, True])
def test_realize_uses_selected_units_even_on_a_cold_store(
    design: Path, src: bool
) -> None:
    if src:
        (design / "src").mkdir()
        (design / "chip").rename(design / "src" / "chip")
    run(
        design,
        """
        import gdsfactory as gf
        from pathlib import Path
        from gdsfactory._realize import realize
        root = str(Path.cwd())
        store = root + "/.gdsf/stores/fab.blue"
        for _ in range(2):
            name = realize(root, store, "chip.layout.top", {})
            c = gf._store().load_component(name)
            assert c.kcl.dbu == 0.0005, c.kcl.dbu
            assert c.area((31, 0)) == 6
            assert c.tech.get_layer("WG") == (31, 0)
            assert c.copy().area("WG") == 6
        source = Path("fab/blue/tech.py")
        source.write_text(source.read_text().replace("31,0", "32,0"))
        name = realize(root, store, "chip.layout.top", {})
        c = gf._store().load_component(name)
        assert c.area((32, 0)) == 6
        source.write_text(source.read_text().replace("0.0005", "0.002"))
        name = realize(root, store, "chip.layout.top", {})
        c = gf._store().load_component(name)
        assert c.kcl.dbu == 0.002 and c.area((32, 0)) == 6
    """,
    )


def test_selected_declaration_error_precedes_warm_lookup(design: Path) -> None:
    run(design, "from chip.layout import top; top()")
    for source, expected in [
        ("TECH = None", "TypeError"),
        ("raise RuntimeError('broken')\\nTECH = None", "RuntimeError"),
    ]:
        write(design, "fab/blue/tech.py", source.replace("\\n", "\n"))
        run(
            design,
            f"""
            from chip.layout import top
            try:
                top()
            except {expected} as exc:
                assert "TECH" in str(exc) or "broken" in str(exc)
            else:
                raise AssertionError("invalid technology served from cache")
        """,
        )


def test_ambiguity_reports_paths_without_executing_candidates(design: Path) -> None:
    write(
        design,
        "chip/layout.py",
        """
        import gdsfactory as gf
        from bridge import part
        import fab.red
        @gf.cell
        def top():
            raise AssertionError("body executed")
    """,
    )
    run(
        design,
        """
        import sys
        from chip.layout import top
        try:
            top()
        except ValueError as exc:
            for step in ["chip.layout","bridge.wrapper","fab.red","fab.blue"]:
                assert step in str(exc),str(exc)
        else:
            raise AssertionError("absent ambiguity")
        assert "fab.red.process" not in sys.modules
        assert "fab.blue.tech" not in sys.modules
    """,
    )
