"""The build's context is a **process**, not a project.

A PDK project may ship several flavors (cspdk's `si220`, `si500`, ...), each its
own process with its own layer map. A build's names resolve in the flavor of the
module that **declares** its artifact, found by the nearest declaring module in
that module's package ancestry — not in whichever flavor's map is shallowest
project-wide.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass
import os
import pathlib
import sys
import types

import gdsfactory.typings as gt
import pytest
from gdsfactory import _context


def _project(tmp_path: pathlib.Path, *flavors: str) -> pathlib.Path:
    """A project whose package declares one layer map per flavor."""
    root = tmp_path
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    for flavor in flavors:
        flavor_dir = tmp_path / "pkg" / flavor
        flavor_dir.mkdir(parents=True)
        (flavor_dir / "__init__.py").write_text("")
        (flavor_dir / "layers.py").write_text(
            "from gdsfactory.technology.layer_map import LayerMap\n"
            f"LAYER = LayerMap('{flavor}', WG=(1, 0))\n"
            "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
        )
    return root


def _register(module_name: str, file: str | pathlib.Path) -> types.ModuleType:
    """A module in `sys.modules` named `module_name` and living at `file`."""
    module = types.ModuleType(module_name)
    module.__file__ = str(file)
    sys.modules[module_name] = module
    return module


def _clear() -> None:
    """Forget every context cache, so a fresh temp project is seen."""
    _context._declared_contexts.cache_clear()
    for name in list(sys.modules):
        if name == "pkg" or name.startswith("pkg."):
            del sys.modules[name]


def test_a_flavor_resolves_in_its_own_package(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "si220", "si500")
    cells = root / "pkg" / "si220" / "cells"
    cells.mkdir()
    (cells / "__init__.py").write_text("")
    _register("pkg.si220.cells.mzi", cells / "mzi.py")
    _clear()

    assert _context._gdsf.resolve_technology(
        "pkg.si220.cells.mzi", lambda top: str(root)
    ) == ("pkg.si220", "pkg.si220.layers")


def test_the_other_flavor_resolves_in_its_own_package(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path, "si220", "si500")
    cells = root / "pkg" / "si500" / "cells"
    cells.mkdir()
    (cells / "__init__.py").write_text("")
    _register("pkg.si500.cells.mzi", cells / "mzi.py")
    _clear()

    # The project-wide shallowest map is `pkg.si220.layers` (same depth, broken
    # by module name); the ancestry rule answers `si500` for an `si500` cell.
    assert _context._gdsf.resolve_technology(
        "pkg.si500.cells.mzi", lambda top: str(root)
    ) == ("pkg.si500", "pkg.si500.layers")


def test_a_project_with_one_map_at_the_root_still_resolves(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path)
    (root / "pkg" / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\nLAYER = LayerMap('pkg', WG=(1, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
    )
    _register("pkg.deep.mzi", root / "pkg" / "deep.py")
    _clear()

    assert _context._gdsf.resolve_technology("pkg.deep.mzi", lambda top: str(root)) == (
        "pkg",
        "pkg.layers",
    )


def test_gdsf_itself_has_no_flavor(tmp_path: pathlib.Path) -> None:
    _clear()
    assert _context._resolve("gdsfactory.components.straight").owner == "gdsfactory"


def test_a_class_form_layer_map_is_found_by_the_scan(tmp_path: pathlib.Path) -> None:
    """The scan names a module declaring `class LAYER(LayerMap):` too."""
    root = tmp_path
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "tech.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "class LAYER(LayerMap):\n"
        "    WG = (1, 0)\n"
    )
    _clear()

    assert _context._gdsf.resolve_technology("pkg", lambda top: str(root)) is None
    with (package / "tech.py").open("a") as f:
        f.write("TECH = Technology(layers=LAYER)\n")
    assert _context._gdsf.resolve_technology("pkg", lambda top: str(root)) == (
        "pkg",
        "pkg.tech",
    )


def test_the_process_encoding_is_data_only() -> None:
    """A structure's value is data, and a non-data value is named loudly.

    A callable is no longer accepted (materials are data now),
    so it reaches `json.dumps` and raises instead of being stringified into an
    address.

    """
    import dataclasses
    import json

    import pytest

    @dataclasses.dataclass
    class Level:
        name: str
        thickness: float

    value = {"levels": [Level(name="a", thickness=0.22)], "nested": {"x": (1, 2)}}
    encoded = json.dumps(_context._process_data(value), sort_keys=True)
    assert '"a"' in encoded and "0.22" in encoded
    with pytest.raises(TypeError):
        json.dumps(_context._process_data({"fn": _context._resolve}))


def test_two_flavors_of_one_library_call_do_not_collide(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same factory at the same params in two flavors is two artifacts.

    A shared library cell resolves the layer name in the build's process, so
    with the context out of the key the second build would be served the
    first's geometry.

    """
    import importlib

    import gdsfactory as gf

    def flavor(name: str, layer: gt.LayerSpec) -> None:
        directory = tmp_path / "pkg" / name
        directory.mkdir()
        (directory / "__init__.py").write_text("")
        (directory / "layers.py").write_text(
            "from gdsfactory.technology.layer_map import LayerMap\n"
            f"LAYER = LayerMap('{name}', WG={layer!r})\n"
            "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
        )
        (directory / "cells.py").write_text(
            "import gdsfactory\n\n"
            "@gdsfactory.cell\n"
            "def box(n=1):\n"
            "    c = gdsfactory.Component('box')\n"
            "    c.add_rectangle(gdsfactory.get_layer('WG'), 0, 0, n, 1)\n"
            "    return c\n"
        )

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    flavor("a", (1, 0))
    flavor("b", (2, 0))
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    _clear()
    gf.open_store(str(tmp_path / ".gdsf"))

    a = importlib.import_module("pkg.a.cells").box()
    b = importlib.import_module("pkg.b.cells").box()

    # One library call (`box` draws `WG`), one parameter, two processes: the
    # layer resolves differently, so the keys must differ.
    assert a.cell_name() != b.cell_name()


def _shared_flavor_project(tmp_path: pathlib.Path) -> None:
    """Two flavors and one library cell both call, declared once.

    `sharedflavors.lib.cells.shared` lives in a single module, so the two
    flavors' calls share a qualified name: only the build's process can
    separate them. The package name is unique to these tests, so a module
    cached from a sibling test's temp project cannot leak in.
    """
    package = "sharedflavors"
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "sharedflavors"\n')
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    for flavor, layer in (("a", (11, 0)), ("b", (22, 0))):
        directory = tmp_path / package / flavor
        directory.mkdir()
        (directory / "__init__.py").write_text("")
        (directory / "layers.py").write_text(
            "from gdsfactory.technology.layer_map import LayerMap\n"
            f"LAYER = LayerMap('{flavor}', WG={layer!r})\n"
            "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
        )
        (directory / "cells.py").write_text(
            "import gdsfactory\n"
            f"from {package}.lib.cells import shared\n\n"
            "@gdsfactory.cell\n"
            "def wrap():\n"
            "    c = gdsfactory.Component('wrap')\n"
            "    c << shared()\n"
            "    return c\n"
        )
    library = tmp_path / package / "lib"
    library.mkdir()
    (library / "__init__.py").write_text("")
    (library / "cells.py").write_text(
        "import gdsfactory\n\n"
        "@gdsfactory.cell\n"
        "def shared(n=1):\n"
        "    c = gdsfactory.Component('shared')\n"
        "    c.add_rectangle(gdsfactory.get_layer('WG'), 0, 0, n, 1)\n"
        "    return c\n"
    )


def test_a_shared_library_cell_does_not_collide_across_flavors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One factory, one call, two flavors, one store: two artifacts.

    The sibling two-flavor test calls two *differently named* factories, which
    a context-blind cache separates by name alone. The collision it causes is
    one shared factory at the same parameters, called in two processes: here `shared` is declared once and nested inside each
    flavor's own cell, so the flavor's process, not the library module's,
    decides the layer it draws, and the build order cannot matter.

    """
    import importlib

    import gdsfactory as gf

    _shared_flavor_project(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    gf.open_store(str(tmp_path / ".gdsf"))
    cells = {
        "a": importlib.import_module("sharedflavors.a.cells"),
        "b": importlib.import_module("sharedflavors.b.cells"),
    }
    expected = {"a": [(11, 0)], "b": [(22, 0)]}

    for first, second in (("a", "b"), ("b", "a")):
        one, two = cells[first].wrap(), cells[second].wrap()
        assert one.key != two.key
        # The geometry follows the build's process, not the first build's.
        assert sorted(one.get_polygons()) == expected[first]
        assert sorted(two.get_polygons()) == expected[second]


def test_a_shared_library_cell_survives_a_store_reopen(tmp_path: pathlib.Path) -> None:
    """The same shared call, built by a later process, is that process's own.

    A context-blind cache serves the first process's artifact after reopen; the
    context is in the key, so the second process realizes its own geometry. Both build orders, each against a fresh store.

    """
    import subprocess
    import textwrap

    _shared_flavor_project(tmp_path)
    (tmp_path / "build_one.py").write_text(
        textwrap.dedent("""\
        import importlib
        import sys

        import gdsfactory

        gdsfactory.open_store(sys.argv[1])
        component = importlib.import_module("sharedflavors.%s.cells" % sys.argv[2]).wrap()
        print(sorted(component.get_polygons()))
    """)
    )
    expected = {"a": "[(11, 0)]", "b": "[(22, 0)]"}
    for order, store in ((("a", "b"), ".gdsf"), (("b", "a"), ".gdsf2")):
        for flavor in order:
            result = subprocess.run(
                [
                    sys.executable,
                    str(tmp_path / "build_one.py"),
                    str(tmp_path / store),
                    flavor,
                ],
                cwd=tmp_path,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            assert result.stdout.strip() == expected[flavor], (flavor, result.stdout)


def test_a_library_cells_own_call_does_not_leak_into_a_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorded finding, in one store, either build order.

    A top-level call of a library cell is a build of its own, and enters the
    library's declaring process (gdsfactory10's generic one, so `straight` draws gdsfactory10's
    `WG`); nested in a project cell it inherits that project's process and
    draws the project's `WG`. With the context in the key the first is not
    served to the second.

    """
    import importlib

    import gdsfactory as gf

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "leakproject"\n')
    (tmp_path / "leakproject").mkdir()
    (tmp_path / "leakproject" / "__init__.py").write_text("")
    (tmp_path / "leakproject" / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "LAYER = LayerMap('leakproject', WG=(17, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
    )
    (tmp_path / "leakproject" / "cells.py").write_text(
        "import gdsfactory\n\n"
        "@gdsfactory.cell\n"
        "def wrap():\n"
        "    c = gdsfactory.Component('wrap')\n"
        "    c << gdsfactory.components.straight(length=5)\n"
        "    return c\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    gf.open_store(str(tmp_path / ".gdsf"))
    for order in ("nested-first", "library-first"):
        if order == "nested-first":
            nested = importlib.import_module("leakproject.cells").wrap()
            alone = gf.components.straight(length=5)
        else:
            alone = gf.components.straight(length=5)
            nested = importlib.import_module("leakproject.cells").wrap()
        assert (17, 0) in nested.get_polygons()
        assert (17, 0) not in alone.get_polygons()
        assert nested.key != alone.key


def test_a_build_stores_its_process_and_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build writes its process and Context to the store."""
    import importlib

    import gdsfactory as gf

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    directory = tmp_path / "pkg" / "a"
    directory.mkdir()
    (directory / "__init__.py").write_text("")
    (directory / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "LAYER = LayerMap('a', WG=(1, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
    )
    (directory / "cells.py").write_text(
        "import gdsfactory\n\n"
        "@gdsfactory.cell\n"
        "def box(n=1):\n"
        "    c = gdsfactory.Component('box')\n"
        "    c.add_rectangle(gdsfactory.get_layer('WG'), 0, 0, n, 1)\n"
        "    return c\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    _clear()
    _clear()
    gf.open_store(str(tmp_path / ".gdsf"))
    importlib.import_module("pkg.a.cells").box()

    contexts = gf._store().contexts()
    assert len(contexts) == 1
    id, name, entries = contexts[0]
    assert name == "pkg.a"
    kinds = dict(entries)
    assert "layer_map" in kinds
    stored = gf._store().process("layer_map", kinds["layer_map"])
    assert stored is not None and '"WG"' in stored
    # A callable in the process (a material) is named by where it lives, never
    # by a memory address: an address would make every build a new context.
    for kind, fingerprint in contexts[0][2]:
        text = gf._store().process(kind, fingerprint) or ""
        assert " 0x" not in text, kind


def test_a_flavors_own_stack_and_views_are_stored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process holds the flavor's own declarations, not only the map."""
    import importlib

    import gdsfactory as gf

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    directory = tmp_path / "pkg" / "a"
    directory.mkdir()
    (directory / "__init__.py").write_text("")
    (directory / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "LAYER = LayerMap('a', WG=(1, 0))\n"
    )
    (directory / "tech.py").write_text(
        "from gdsfactory.technology.layer_stack import LayerStack, LayerLevel\n"
        "from gdsfactory.technology.layer_views import LayerViews\n"
        "LAYER_STACK = LayerStack(layers={'core': LayerLevel("
        "name='core', layer=(1, 0), thickness=0.22, zmin=0.15)})\n"
        "LAYER_VIEWS = LayerViews()\n"
        "from .layers import LAYER\nfrom gdsfactory import Technology\n"
        "TECH = Technology(layers=LAYER,layer_stack=LAYER_STACK,layer_views=LAYER_VIEWS)\n"
    )
    (directory / "cells.py").write_text(
        "import gdsfactory\n\n"
        "@gdsfactory.cell\n"
        "def box(n=1):\n"
        "    c = gdsfactory.Component('box')\n"
        "    c.add_rectangle(gdsfactory.get_layer('WG'), 0, 0, n, 1)\n"
        "    return c\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    gf.open_store(str(tmp_path / ".gdsf"))
    importlib.import_module("pkg.a.cells").box()

    contexts = gf._store().contexts()
    assert len(contexts) == 1
    kinds = dict(contexts[0][2])
    stack = gf._store().process("layer_stack", kinds["layer_stack"])
    assert stack is not None and "core" in stack


def test_a_distribution_name_maps_to_its_declared_package(
    tmp_path: pathlib.Path,
) -> None:
    """`[project] name` is a distribution name; the shipped package is what
    counts, and a hyphen is not an import name.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "my-pdk"\n'
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["my_pdk"]\n'
    )
    (tmp_path / "my_pdk").mkdir()
    (tmp_path / "my_pdk" / "__init__.py").write_text("")
    assert _context._package_of(str(tmp_path)) == "my_pdk"


def test_a_src_layout_declared_package_is_found(tmp_path: pathlib.Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "my-pdk"\n'
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["src/my_pdk"]\n'
    )
    package = tmp_path / "src" / "my_pdk"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    assert _context._package_of(str(tmp_path)) == "my_pdk"


def test_a_declared_package_wins_over_other_directories(tmp_path: pathlib.Path) -> None:
    """The declared package is the project's, not whichever directory sorts
    first.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "my-pdk"\n'
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["my_pdk"]\n'
    )
    for name in ("aaa", "my_pdk"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("")
    assert _context._package_of(str(tmp_path)) == "my_pdk"


def test_a_package_is_found_by_structure_when_the_name_differs(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "My PDK"\n')
    (tmp_path / "the_pdk").mkdir()
    (tmp_path / "the_pdk" / "__init__.py").write_text("")
    assert _context._package_of(str(tmp_path)) == "the_pdk"


def test_a_workspace_root_has_no_package(tmp_path: pathlib.Path) -> None:
    """A root with no package of its own is `""` — the generic PDK."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "my-pdk"\n')
    (tmp_path / "crates").mkdir()
    assert _context._package_of(str(tmp_path)) == ""


def test_the_first_package_wins_when_there_are_several(tmp_path: pathlib.Path) -> None:
    """Several top-level packages: pick the first (for now)."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "my-pdk"\n')
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("")
    assert _context._package_of(str(tmp_path)) == "alpha"


def test_a_map_is_found_through_a_hyphenated_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole path: a hyphenated distribution name still declares its tech."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "my-pdk"\n'
        "[tool.hatch.build.targets.wheel]\n"
        'packages = ["my_pdk"]\n'
    )
    (tmp_path / "my_pdk").mkdir()
    (tmp_path / "my_pdk" / "__init__.py").write_text("")
    (tmp_path / "my_pdk" / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "LAYER = LayerMap('my_pdk', MYWG=(7, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _clear()
    _context._package_of.cache_clear()
    layers = _context._resolve(_context._package_of(str(tmp_path))).tech._layer_map()
    assert layers["MYWG"] == (7, 0)


def test_cached_ports_resolve_profiles_in_the_build_context(
    tmp_path: pathlib.Path,
) -> None:
    """A cold process connects a cached cell without re-running its profile.

    Resolving against the generic context loses the named profile; looking
    only in the process's profile registry also loses it after a cache hit.
    Width mismatches must still be rejected after resolving the stored profile.
    """
    import subprocess
    import textwrap

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "cachedprofiles"\n')
    package = tmp_path / "cachedprofiles"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        "LAYER = LayerMap('cachedprofiles', WG=(17, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
    )
    (package / "cells.py").write_text(
        textwrap.dedent("""\
        import os
        import gdsfactory

        @gdsfactory.xsection
        def profile():
            if os.environ.get('GDSF_TEST_COLD_PROFILE'):
                raise AssertionError('a cached profile must not run again')
            return gdsfactory.CrossSection('profile', [((17, 0), -0.25, 0.25)])

        @gdsfactory.cell
        def child():
            c = gdsfactory.Component('child')
            c.add_port('o1', 0, 0, 180, profile())
            return c

        @gdsfactory.cell
        def joined():
            c = gdsfactory.Component('joined')
            cached = c << child()
            c.add_port('target', 0, 0, 0, gdsfactory.rect((17, 0), 0.5))
            cached.connect('o1', c.ports['target'])
            c.add_port('wide', 0, 0, 0, gdsfactory.rect((17, 0), 0.7))
            try:
                cached.connect('o1', c.ports['wide'])
            except ValueError as error:
                assert 'width' in str(error), error
            else:
                raise AssertionError('a resolved profile must still reject a width mismatch')
            return c
        """)
    )
    setup = "import gdsfactory; gdsfactory.open_store('.gdsf'); from cachedprofiles.cells import child, joined; "
    for call in (
        "child()",
        "import os; os.environ['GDSF_TEST_COLD_PROFILE'] = '1'; joined()",
    ):
        result = subprocess.run(
            [sys.executable, "-c", setup + call],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def test_the_gdsf_project_walk_does_not_leave_the_install_environment(
    tmp_path: pathlib.Path,
) -> None:
    """A `gdsfactory` wheel installed into a project's own `.venv` sits under that
    project's `pyproject.toml`; the walk must stop at the environment, or the
    **consuming** project is mistaken for gdsfactory10's own and every module of it is
    pinned to gdsfactory10's generic process."""
    project = tmp_path / "consumer"
    venv = project / ".venv"
    package = venv / "lib" / "python3.12" / "site-packages" / "gdsf"
    package.mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "consumer"\n')
    # Unbounded, the walk finds the consuming project's manifest...
    assert _context._nearest_pyproject(str(package)) == str(project)
    # ...bounded at the environment it finds nothing, so gdsfactory10's own project
    # stays inside the environment rather than the consuming project.
    assert _context._nearest_pyproject(str(package), str(venv)) is None


def test_gdsf_project_stays_inside_the_install_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`gdsf_project()` returns a directory under the install environment, never
    the consuming project above it."""
    project = tmp_path / "consumer"
    venv = project / ".venv"
    package = venv / "lib" / "python3.12" / "site-packages" / "gdsf"
    package.mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "consumer"\n')
    monkeypatch.setattr(_context, "_GDSF_DIR", str(package))
    monkeypatch.setattr(_context, "_install_prefix", lambda: str(venv))
    _context.gdsf_project.cache_clear()
    try:
        assert _context.gdsf_project() == str(package)
    finally:
        _context.gdsf_project.cache_clear()


def test_a_symlinked_project_root_resolves_to_its_real_path(
    tmp_path: pathlib.Path,
) -> None:
    """The scanner canonicalizes a symlinked project root; Python must too, or
    the context (and the cache key) differs between the scan and the SDK."""
    from gdsfactory import _session

    real = tmp_path / "real"
    real.mkdir()
    (real / "pyproject.toml").write_text('[project]\nname = "linked"\n')
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available here")
    resolved = os.path.realpath(real)
    assert _context._nearest_pyproject(str(link)) == resolved
    assert _session._project_root_of(str(link / ".gdsf" / "store")) == resolved


def test_generic_selection_tracks_the_gpdk_tech_attribute() -> None:
    """The cached generic selection follows a replaced `gpdk.TECH`."""
    import gdsfactory.gpdk as gpdk
    from gdsfactory import _context

    original = _context._resolve("gdsfactory.components.straight")
    assert original.tech is gpdk.TECH
    other = gpdk.TECH.copy(dbu=0.002)
    gpdk.TECH = other
    try:
        assert _context._resolve("gdsfactory.components.straight").tech is other
    finally:
        del gpdk.TECH
    assert _context._resolve("gdsfactory.components.straight").tech is original.tech


def test_component_technology_provider_paths(tmp_path: pathlib.Path) -> None:
    import gdsfactory as gf
    from gdsfactory import _context

    gf.open_store(str(tmp_path / "store.gdsf"))
    with gf.build():
        assert _context._component_technology(None) is gf.gpdk.TECH
        with pytest.raises(ValueError, match="cannot switch technology"):
            _context._component_technology(gf.gpdk.TECH.copy(dbu=0.0005))
    with pytest.raises(TypeError, match="tech must be a gf.Technology"):
        _context._component_technology(object())


def test_clearing_declared_contexts_forgets_the_last_context(
    tmp_path: pathlib.Path,
) -> None:
    import gdsfactory as gf
    from gdsfactory import _context

    gf.open_store(str(tmp_path / "store.gdsf"))
    with gf.build():
        first = _context.context_id()
    assert isinstance(first, int)
    assert _context._declared_contexts
    _context._declared_contexts.cache_clear()
    assert not _context._declared_contexts
    with gf.build():
        assert isinstance(_context.context_id(), int)
    assert _context._declared_contexts
