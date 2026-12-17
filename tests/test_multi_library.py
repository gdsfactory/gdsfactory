"""Multi-library store routing, sibling packages, and `with gf.build(library=...)`."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def _write(root: Path, rel: str, body: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")


def _run_python(cwd: Path, script: str) -> str:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"script failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc.stdout.strip()


def test_static_context_discovery_does_not_execute_optional_packages(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "pyproject.toml", '[project]\nname="suite"\nversion="0.0.1"')
    _write(tmp_path, "suite/__init__.py", "")
    _write(tmp_path, "suite/optional.py", "from reports.plugins import utility")
    _write(
        tmp_path,
        "suite/layout.py",
        """
        import gdsfactory as gf

        @gf.cell
        def tile():
            c = gf.Component()
            c.add_rectangle((1, 0), 0, 0, 7, 2)
            return c
        """,
    )
    _write(tmp_path, "reports/__init__.py", 'raise RuntimeError("optional import")')
    _write(tmp_path, "reports/plugins/__init__.py", "")
    _run_python(
        tmp_path,
        """
        import sys
        import gdsfactory as gf

        gf.open_store("store")
        from suite.layout import tile

        assert tile().dxsize == 7
        assert "reports" not in sys.modules
        """,
    )


def test_discover_nested_tech_without_importing_its_ancestors(tmp_path: Path) -> None:
    _write(tmp_path, "vendorlib/__init__.py", 'raise RuntimeError("unexpected import")')
    _write(tmp_path, "vendorlib/band/__init__.py", "")
    _write(
        tmp_path,
        "vendorlib/band/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class Layers(LayerMap):
            WG = (31, 0)
        """,
    )
    _run_python(
        tmp_path,
        """
        import sys
        from pathlib import Path
        from gdsfactory import _context

        assert _context._tech_library_of("vendorlib.band.tech.Layers") == "vendorlib.band"
        assert _context._package_dir("missing", "vendorlib.band") == str(Path("vendorlib/band").resolve())
        assert "vendorlib" not in sys.modules
        """,
    )


def test_subpackage_libraries_route_to_separate_stores(tmp_path: Path) -> None:
    """Two tech-owning subpackages (`cspdk` shape) route to distinct stores under
    `<root>/.gdsf/stores/<lib>/` in the same Python process with isolated layers."""
    _write(
        tmp_path,
        "pyproject.toml",
        """
        [project]
        name = "subpdk"
        """,
    )
    _write(tmp_path, "subpdk/__init__.py", "")
    _write(tmp_path, "subpdk/si220/__init__.py", "")
    _write(tmp_path, "subpdk/si220/cband/__init__.py", "")
    _write(
        tmp_path,
        "subpdk/si220/cband/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (10, 0)
        """,
    )
    _write(
        tmp_path,
        "subpdk/si220/cband/cells.py",
        """
        import gdsfactory as gf

        @gf.cell
        def wg() -> gf.Component:
            c = gf.Component()
            c.add_polygon([(0, 0), (10, 0), (10, 1), (0, 1)], layer="WG")
            return c
        """,
    )
    _write(tmp_path, "subpdk/si500/__init__.py", "")
    _write(
        tmp_path,
        "subpdk/si500/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (20, 0)
        """,
    )
    _write(
        tmp_path,
        "subpdk/si500/cells.py",
        """
        import gdsfactory as gf

        @gf.cell
        def wg() -> gf.Component:
            c = gf.Component()
            c.add_polygon([(0, 0), (10, 0), (10, 1), (0, 1)], layer="WG")
            return c
        """,
    )

    out = _run_python(
        tmp_path,
        """
        import json
        from subpdk.si220.cband.cells import wg as wg_220
        from subpdk.si500.cells import wg as wg_500

        c1 = wg_220()
        c2 = wg_500()
        print(json.dumps({
            "l1": sorted(c1.layers),
            "l2": sorted(c2.layers),
        }))
        """,
    )
    import json

    data = json.loads(out)
    assert data["l1"] == [[10, 0]]
    assert data["l2"] == [[20, 0]]
    assert (tmp_path / ".gdsf" / "stores" / "subpdk.si220.cband" / "data.mdb").is_file()
    assert (tmp_path / ".gdsf" / "stores" / "subpdk.si500" / "data.mdb").is_file()


def test_sibling_packages_and_build_library_override(tmp_path: Path) -> None:
    """Sibling top-level packages (`ph18da` shape) get separate stores; a call to
    `sib_a`'s cell from `sib_b` (or under `with gf.build(library='sib_b')`)
    builds self-contained into `sib_b`'s store using `sib_b`'s layers."""
    _write(
        tmp_path,
        "pyproject.toml",
        """
        [project]
        name = "sibpdk"

        [tool.hatch.build.targets.wheel]
        packages = ["sib_a", "sib_b"]
        """,
    )
    _write(tmp_path, "sib_a/__init__.py", "")
    _write(
        tmp_path,
        "sib_a/layers.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (11, 0)
        """,
    )
    _write(
        tmp_path,
        "sib_a/cells.py",
        """
        import gdsfactory as gf

        @gf.cell
        def base_wg() -> gf.Component:
            c = gf.Component()
            c.add_polygon([(0, 0), (5, 0), (5, 1), (0, 1)], layer="WG")
            return c
        """,
    )
    _write(tmp_path, "sib_b/__init__.py", "")
    _write(
        tmp_path,
        "sib_b/layers.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (22, 0)
        """,
    )
    _write(
        tmp_path,
        "sib_b/cells.py",
        """
        import gdsfactory as gf
        from sib_a.cells import base_wg

        @gf.cell
        def wrapped() -> gf.Component:
            c = gf.Component()
            c << base_wg()
            return c
        """,
    )

    out = _run_python(
        tmp_path,
        """
        import json
        import gdsfactory as gf
        from sib_a.cells import base_wg
        from sib_b.cells import wrapped

        c_a = base_wg()
        c_b = wrapped().copy()
        c_b.flatten()
        with gf.build(library="sib_b"):
            c_override = base_wg()
        print(json.dumps({
            "a": sorted(c_a.layers),
            "b": sorted(c_b.layers),
            "override": sorted(c_override.layers),
        }))
        """,
    )
    import json

    data = json.loads(out)
    assert data["a"] == [[11, 0]]
    assert data["b"] == [[22, 0]]
    assert data["override"] == [[22, 0]]
    assert (tmp_path / ".gdsf" / "stores" / "sib_a" / "data.mdb").is_file()
    assert (tmp_path / ".gdsf" / "stores" / "sib_b" / "data.mdb").is_file()


def test_tech_inheriting_consumer_shares_venv_pdk_store(tmp_path: Path) -> None:
    """A consumer design library (`mycspdk` shape) with no LayerMap of its own
    inherits the tech and store of the venv PDK library it imports."""
    _write(
        tmp_path,
        "pyproject.toml",
        """
        [project]
        name = "myconsumer"
        dependencies = ["fakepdk"]
        """,
    )
    _write(tmp_path, "myconsumer/__init__.py", "")
    _write(
        tmp_path,
        "myconsumer/design.py",
        """
        import gdsfactory as gf
        from fakepdk.cband.cells import wg

        @gf.cell
        def top() -> gf.Component:
            c = gf.Component()
            c << wg()
            c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer="WG")
            return c
        """,
    )

    sp = ".venv/lib/python3.14/site-packages"
    _write(
        tmp_path,
        f"{sp}/fakepdk-1.0.0.dist-info/METADATA",
        "Metadata-Version: 2.1\nName: fakepdk\nVersion: 1.0.0\n",
    )
    _write(tmp_path, f"{sp}/fakepdk-1.0.0.dist-info/top_level.txt", "fakepdk\n")
    _write(tmp_path, f"{sp}/fakepdk/__init__.py", "")
    _write(tmp_path, f"{sp}/fakepdk/cband/__init__.py", "")
    _write(
        tmp_path,
        f"{sp}/fakepdk/cband/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (33, 0)
        """,
    )
    _write(
        tmp_path,
        f"{sp}/fakepdk/cband/cells.py",
        """
        import gdsfactory as gf

        @gf.cell
        def wg() -> gf.Component:
            c = gf.Component()
            c.add_polygon([(0, 0), (10, 0), (10, 1), (0, 1)], layer="WG")
            return c
        """,
    )
    _write(tmp_path, f"{sp}/fakepdk/oband/__init__.py", "")
    _write(
        tmp_path,
        f"{sp}/fakepdk/oband/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (44, 0)
        """,
    )

    env_path = str(tmp_path) + os.pathsep + str(tmp_path / sp)
    env = os.environ.copy()
    env["PYTHONPATH"] = env_path + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    script = textwrap.dedent(
        """
        import json
        from myconsumer.design import top
        from fakepdk.cband.cells import wg

        c_top = top().copy()
        c_top.flatten()
        c_wg = wg()
        print(json.dumps({
            "top_layers": sorted(c_top.layers),
            "wg_layers": sorted(c_wg.layers),
        }))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    import json

    data = json.loads(proc.stdout.strip())
    assert data["top_layers"] == [[33, 0]]
    assert data["wg_layers"] == [[33, 0]]
    # Both `myconsumer` and `fakepdk.cband` share one store under `.gdsf/stores/fakepdk.cband/`.
    stores_dir = tmp_path / ".gdsf" / "stores"
    store_names = sorted(p.name for p in stores_dir.iterdir() if p.is_dir())
    assert store_names == ["fakepdk.cband"]


def test_import_resolves_no_store_and_the_default_follows_the_package(
    tmp_path: Path,
) -> None:
    """Importing gdsfactory10 picks no store (choosing one must not scan the project or
    its `.venv`); the default, resolved on first use, is the library the
    project's own package declares."""
    _write(tmp_path, "pyproject.toml", '[project]\nname = "ownpdk"\n')
    _write(tmp_path, "ownpdk/__init__.py", "")
    _write(
        tmp_path,
        "ownpdk/tech.py",
        """
        from gdsfactory.technology.layer_map import LayerMap

        class LAYER(LayerMap):
            WG = (1, 0)
        """,
    )
    out = _run_python(
        tmp_path,
        """
        import gdsfactory as gf
        from gdsfactory import _session

        print(_session._STORE_PATH)
        print(gf.store_path())
        """,
    )
    unresolved, default = out.splitlines()
    assert unresolved == "None"
    assert default == str(tmp_path / ".gdsf" / "stores" / "ownpdk")


def test_open_store_releases_previous_session(tmp_path: Path) -> None:
    """Explicit `open_store(new)` drops the previous LMDB environment rather
    than keeping every temporary store pinned in the multi-library pool."""
    store_a = tmp_path / "a.gdsf"
    store_b = tmp_path / "b.gdsf"
    out = _run_python(
        tmp_path,
        f"""
        import gdsfactory as gf
        from gdsfactory._gdsf import Session

        gf.open_store({str(store_a)!r})
        gf.open_store({str(store_b)!r})
        # If `a.gdsf` were still held open in the pool, opening a fresh Session
        # on the same path would fail with AlreadyOpen.
        s = Session({str(store_a)!r})
        del s
        print("ok")
        """,
    )
    assert out == "ok"
