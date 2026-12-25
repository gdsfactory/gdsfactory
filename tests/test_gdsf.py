"""End-to-end tests for the gdsfactory10 Python SDK.

Runs under `just python-test` (uv + maturin + pytest) and as a plain script
(`python tests/test_gdsf.py`), for which it needs no pytest.

Every length is in microns; the store's grid is 1 nm.
"""

import io
import json
import math
import os
import pathlib
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import gdsfactory as gf
import gdsfactory.typings as gt
import numpy as np
import pytest

if TYPE_CHECKING:
    from gdsfactory._routes import _RouteSpec


class _LocalCell(Protocol):
    code_hash: int

    def __call__(self, n: int = 1) -> gf.Component: ...


def _cli_command(operation: str, *args: str | os.PathLike[str]) -> list[str]:
    """The command that runs an open SDK operation in a fresh interpreter.

    The `gdsf` command line ships in a separate distribution, so these tests drive the open Python functions the command line
    wraps, printing what it printed.

    """
    import sys

    snippets = {
        "realize": (
            "import gdsfactory, json, sys\n"
            "print(gdsfactory.realize(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])))"
        ),
        "declare": (
            "import gdsfactory, importlib, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "gdsfactory.open_store(sys.argv[2])\n"
            "[importlib.import_module(m) for m in sys.argv[3:]]\n"
            "gdsfactory._flush()"
        ),
        "materialize-routes": (
            "import gdsfactory, json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "gdsfactory._refresh_project(sys.argv[1])\n"
            "gdsfactory.open_store(sys.argv[2])\n"
            "print(json.dumps(gdsfactory.materialize_routes(json.loads(sys.argv[3]))))\n"
            "gdsfactory._flush()"
        ),
        "cleanup": (
            "import gdsfactory, sys\n"
            "a, c, r = gdsfactory.cleanup(sys.argv[1])\n"
            "print(f'removed {a} artifact(s), {c} route cell(s) and {r} revision(s)')"
        ),
        "compact": (
            "import gdsfactory, sys\n"
            "s, d = gdsfactory.compact(sys.argv[1], sys.argv[2])\n"
            "print(f'{s} KiB -> {d} KiB')"
        ),
    }
    return [sys.executable, "-c", snippets[operation], *map(str, args)]


@gf.cell
def demo_straight(length: "float" = 1.0, width: "float" = 0.5) -> gf.Component:
    component = gf.Component("demo_straight")
    component.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
    xs = gf.CrossSection("box", [((1, 0), -width / 2, width / 2)])
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", length, 0, 0, xs)
    return component


@gf.xsection
def demo_strip(width: "float" = 0.5, radius: "float" = 10.0) -> gf.CrossSection:
    """A single-layer waveguide profile, for the router tests."""
    return gf.CrossSection("box", [((1, 0), -width / 2, width / 2)], radius_min=radius)


@gf.cell
def sbend(length: "float" = 2.0, width: "float" = 0.5) -> gf.Component:
    component = gf.Component("sbend")
    component.add_ref(demo_straight(length=length, width=width), 0, 0)
    return component


@gf.cell(schematic="circuits/demo.json")
def derived_demo(length: "float" = 1.0) -> gf.Component:
    """A parameterless-in-spirit cell whose circuit it realizes is hand-authored."""
    component = gf.Component("derived_demo")
    component.add_ref(demo_straight(length=length), 0, 0)
    return component


@gf.cell
def _tile(length: "float" = 1.0) -> gf.Component:
    """A rectangle with a west and an east port, for the off-grid tests."""
    component = gf.Component("_tile")
    component.add_rectangle((1, 0), 0, 0, length, 0.5)
    xs = gf.CrossSection("box", [((1, 0), -0.25, 0.25)])
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", length, 0, 0, xs)
    return component


@gf.cell
def _off_grid_chain() -> gf.Component:
    """Two `_tile`s joined at an unrounded origin."""
    c = gf.Component("_off_grid_chain")
    t = _tile()
    first = c.add_ref_off_grid(t, 0.0004, 0)
    second = c.add_ref_off_grid(t, 0, 0)
    second.connect("o1", first["o2"])
    return c


@gf.cell
def _on_grid_holder() -> gf.Component:
    """`_off_grid_chain` placed on the grid (issue #29)."""
    c = gf.Component("_on_grid_holder")
    c.add_ref(_off_grid_chain(), 0, 2)
    return c


def _run() -> None:
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)

    # A cell registers its schema when it is defined, not only when it is
    # realized -- the body must not run.
    @gf.cell
    def defined_but_never_called(
        length: "float" = 1.0, width: "float" = 0.5
    ) -> gf.Component:
        raise AssertionError("the body must not run")

    registered = gf.definition(defined_but_never_called.cell_name)
    assert registered is not None, (
        "a defined cell has a definition before it is realized"
    )
    assert dict(registered[1]) == {"length": "float", "width": "float"}

    # Same arguments reuse the realized cell; a different argument is a new one.
    first = demo_straight(length=1.0)
    assert first.key == demo_straight(length=1.0).key
    assert "$" in first.cell_name()
    # A port's inline profile is an identity, so its band extents stay in
    # database units: 0.5 µm is -250..250 nm.
    assert _port_specs(first) == [
        ("o1", "box"),
        ("o2", "box"),
    ]
    assert demo_straight(length=3.0).key != first.key

    # The contract registered in the store carries the parameter schema (built
    # from the signature), the ports, and the source location.
    stored = gf.definition(demo_straight.cell_name)
    assert stored is not None
    assert dict(stored[1]) == {"length": "float", "width": "float"}
    # The recorded line is the decorator's, so the assertion tracks the source
    # rather than a hard-coded number that every edit above it shifts.
    with open(__file__) as source:
        decorator = (
            next(
                number
                for number, line in enumerate(source, 1)
                if line.startswith("def demo_straight(")
            )
            - 1
        )
    assert stored[2] == ("tests/test_gdsf.py", decorator)

    # A reference records its child's content key.
    bend = sbend(length=1.0, width=0.5)
    assert bend.dependency_keys() == [first.key]
    # Different parameters reference a different child, so the parent key moves.
    other = sbend(length=2.0, width=0.5)
    assert other.dependency_keys() != bend.dependency_keys()
    assert other.key != bend.key

    # Each distinct parameter set is a recorded realization of the definition.
    assert gf._store().realization_count(demo_straight.cell_name) == 3

    # write_gds pulls the referenced hierarchy from the store.
    out = os.path.join(tempfile.gettempdir(), "gdsf-python-test.gds")
    gf.write_gds([bend], out, parameterized_names=False)
    names = {component.cell_name() for component in gf.read_gds(out)}
    assert names == {bend.cell_name(), first.cell_name()}

    # `Component.write` is the canonical writer and picks GDSII or OASIS from
    # the extension; `write_gds`/`write_oas` pin the format.
    written_gds = os.path.join(tempfile.gettempdir(), "gdsf-python-test-write.gds")
    bend.write(written_gds, parameterized_names=False)
    with open(written_gds, "rb") as handle:
        assert handle.read(13) != b"%SEMI-OASIS\r\n"
    oas = os.path.join(tempfile.gettempdir(), "gdsf-python-test.oas")
    bend.write(oas, parameterized_names=False)
    with open(oas, "rb") as handle:
        assert handle.read(13) == b"%SEMI-OASIS\r\n"
    oas_names = {component.cell_name() for component in gf.read_gds(oas)}
    assert oas_names == names

    # `Component.read` is the canonical reader, format-agnostic.
    assert gf.Component.read(oas).cell_name() == bend.cell_name()
    assert gf.Component.read(oas, first.cell_name()).cell_name() == first.cell_name()
    # `import_oas` (a gdsfactory10 addition) is the matching named entry point.
    assert gf.import_oas(oas).cell_name() == bend.cell_name()

    # Reading an OASIS file through the GDS-named path still works, but warns
    # so the caller moves to the canonical route.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert gf.import_gds(oas).cell_name() == bend.cell_name()
    assert any(issubclass(item.category, DeprecationWarning) for item in caught)

    # Writing an OASIS path through `write_gds` warns too, and (pinned to GDS)
    # writes GDSII regardless of the name.
    warned = os.path.join(tempfile.gettempdir(), "gdsf-python-warned.oas")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gf.write_gds([bend], warned, parameterized_names=False)
    assert any(issubclass(item.category, DeprecationWarning) for item in caught)
    with open(warned, "rb") as handle:
        assert handle.read(13) != b"%SEMI-OASIS\r\n"

    # `write_gds` and `write_oas` pin the format regardless of the extension.
    gf.write_oas(
        [bend],
        os.path.join(tempfile.gettempdir(), "gdsf-python-pinned.oas"),
        parameterized_names=False,
    )
    bend.write_oas(
        os.path.join(tempfile.gettempdir(), "gdsf-python-pinned2.oas"),
        parameterized_names=False,
    )

    # A KLayout-written OASIS stream reads too (a foreign file, not our own).
    foreign = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "crates",
        "gdsf-types",
        "tests",
        "fixtures",
        "oasis",
        "mzi.klayout.oas",
    )
    foreign_names = {component.cell_name() for component in gf.read_gds(foreign)}
    assert any(name.startswith("mzi") for name in foreign_names), foreign_names

    # A repeat call is answered by the store: there is no in-process cache.
    assert demo_straight(length=1.0).key == first.key

    # And the store the SDK builds through its normal path is consistent: no
    # orphan cells, no stale or duplicate realizations.
    found = gf._store().verify()
    assert found == [], f"the store the SDK builds is inconsistent: {found}"

    _circuit_checks()


def _port_specs(component: gf.Component) -> list[tuple[str, str]]:
    """A component's ports as `(name, cross-section summary)` pairs."""
    return [(port.name, port.cross_section_name) for port in component.ports]


def test_version() -> None:
    # `gdsfactory.__version__` re-exports `_version.__version__`, the string
    # every other version file (`pyproject.toml`, `Cargo.toml`) mirrors.
    from gdsfactory import _version

    assert gf.__version__ == _version.__version__


def test_sdk() -> None:
    _run()


def _circuit_checks() -> None:
    """A component records its circuit — instances, nets and the interface
    link — and projects it as a `CircuitFile`-shaped dict."""
    top = gf.Component("top")
    a = top.add_ref(demo_straight(length=1.0, width=0.5), 0, 0, name="a")
    b = top.add_ref(demo_straight(length=1.0, width=0.5), 1.0, 0, name="b")
    a.connect("o2", b.ports["o1"])
    top.add_port("in", port=a.ports["o1"])

    circuit = top.get_circuit()
    assert circuit["gdsf"] == "circuit"
    assert [port["name"] for port in circuit["interface"]] == ["in"]
    definitions = {item["name"]: item["definition"] for item in circuit["instances"]}
    assert set(definitions) == {"a", "b"}
    assert all(name.endswith(".demo_straight") for name in definitions.values())
    # The connect and the interface link are two nets; neither is stale.
    assert len(circuit["nets"]) == 2
    assert top.circuit_report()["stale_nets"] == []

    # A port copied from *another* component's reference names nothing here.
    other = gf.Component("other")
    other_ref = other.add_ref(demo_straight(length=1.0, width=0.5), 0, 0, name="a")
    here = gf.Component("here")
    here.add_port("x", port=other_ref["o1"])
    assert here.get_circuit().get("nets", []) == []

    # `write_circuit` writes the same JSON.
    handle = io.StringIO()
    top.write_circuit(handle)
    assert io.StringIO(handle.getvalue()).readline().startswith("{")

    # `@cell(schematic=…)` marks the circuit a cell realizes.
    derived = derived_demo()
    projected = derived.get_circuit()
    assert projected["derived_from"]["definition"] == "circuits/demo.json"
    stored = gf._store().load_component(derived.cell_name())
    assert stored.get_circuit()["derived_from"] == projected["derived_from"]
    assert derived_demo.schematic == "circuits/demo.json"

    # `schematic` also accepts a `pathlib.Path`.
    @gf.cell(schematic=Path("circuits/demo_path.json"))
    def derived_from_path() -> gf.Component:
        component = gf.Component("derived_from_path")
        component.add_ref(demo_straight(length=1.0), 0, 0)
        return component

    from_path = derived_from_path()
    assert (
        from_path.get_circuit()["derived_from"]["definition"]
        == "circuits/demo_path.json"
    )
    assert derived_from_path.schematic == "circuits/demo_path.json"

    # A plain `@cell` derives from its own definition and concrete parameters.
    plain = demo_straight(length=2.0, width=0.5).get_circuit()["derived_from"]
    assert plain["definition"].endswith(".demo_straight")
    assert plain["params"] == {"length": 2.0, "width": 0.5}

    # A connect followed by a move keeps the net and reports it stale.
    moved = gf.Component("moved")
    first = moved.add_ref(demo_straight(length=1.0, width=0.5), 0, 0, name="a")
    second = moved.add_ref(demo_straight(length=1.0, width=0.5), 1.0, 0, name="b")
    first.connect("o2", second.ports["o1"])
    first.movex(3.0)
    assert moved.circuit_report()["stale_nets"] == ["a,o2"]
    assert len(moved.get_circuit()["nets"]) == 1


def test_a_nested_store_finds_its_project_root(tmp_path: pathlib.Path) -> None:
    """A store one level below the project (a host's `.gdsf/store`) resolves
    the project above it, not its own directory."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "probe"\nversion = "0"\n'
    )
    nested = tmp_path / ".gdsf" / "store"
    nested.parent.mkdir()
    gf.open_store(str(nested))
    assert gf._PROJECT_ROOT == str(tmp_path)

    top = tmp_path / "store.gdsf"
    gf.open_store(str(top))
    assert gf._PROJECT_ROOT == str(tmp_path)

    # A store under no project falls back to its own directory.
    loose = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(loose)
    # macOS may spell the same temp root /var or /private/var.
    assert gf._PROJECT_ROOT == os.path.realpath(os.path.dirname(loose))


def test_a_project_symbol_validates_against_its_layout(tmp_path: pathlib.Path) -> None:
    """A path-valued `symbol=` is read from the definition's package and
    checked like a bundled symbol."""
    import subprocess
    import sys

    package = tmp_path / "artwork"
    (package / "symbols").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "symbols" / "wire.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"'
        ' fill="none" stroke="black">'
        '<line class="port" data-name="o1" data-angle="180"'
        ' x1="0" y1="50" x2="-4" y2="50"/>'
        '<line class="port" data-name="o2" data-angle="0"'
        ' x1="100" y1="50" x2="104" y2="50"/>'
        "</svg>"
    )
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "@gdsfactory.cell(symbol='symbols/wire.svg')\n"
        "def wire(length: float = 10.0):\n"
        "    component = gdsfactory.Component()\n"
        "    component.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))\n"
        "    component.add_port('o1', center=(0, 0.5), width=1.0, layer=(1, 0), orientation=180)\n"
        "    component.add_port('o2', center=(length, 0.5), width=1.0, layer=(1, 0), orientation=0)\n"
        "    return component\n"
    )
    code = (
        "import sys\n"
        "import gdsfactory\n"
        "root = sys.argv[1]\n"
        "sys.path.insert(0, root)\n"
        "gdsfactory._refresh_project(root)\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "from artwork.cells import wire\n"
        "gdsfactory.validate_layout_vs_symbol_port_order(wire)\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "store.gdsf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_compose_circuit_builds_in_the_placing_projects_context(
    tmp_path: pathlib.Path,
) -> None:
    """A circuit is a parameter-less pcell: composing it enters the context of
    the project it is placed in, so that project's own realizations resolve."""
    import subprocess
    import sys

    package = tmp_path / "layered"
    package.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "layered"\nversion = "0"\n'
    )
    (package / "__init__.py").write_text("from . import tech\n")
    (package / "tech.py").write_text(
        "from gdsfactory.technology import LayerMap\n"
        "LAYERS = LayerMap('layered', WG=(1, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYERS)\n"
    )
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "from . import tech\n"
        "@gdsfactory.cell\n"
        "def pair(length: float = 10.0):\n"
        "    component = gdsfactory.Component()\n"
        "    component.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))\n"
        "    return component\n"
    )
    # The circuit is composed from inside the project, the way a placement
    # composes it, so the build context is the placing project's.
    (package / "runner.py").write_text(
        "import json, os, gdsfactory\n"
        "def compose(root):\n"
        "    circuit = {'gdsf': 'circuit', 'schema_version': 1, 'instances': [{'name': 'p1',"
        " 'definition': 'layered.cells.pair', 'params': {'length': 10.0}}], 'nets': []}\n"
        "    open(os.path.join(root, 'probe.json'), 'w').write(json.dumps(circuit))\n"
        "    from gdsfactory._context import compose_context\n"
        "    context = compose_context(root)\n"
        "    return len(gdsfactory._store().compose_circuit(root, 'probe', context).insts)\n"
    )
    code = (
        "import sys\n"
        "import gdsfactory\n"
        "root = sys.argv[1]\n"
        "sys.path.insert(0, root)\n"
        "gdsfactory._refresh_project(root)\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "gdsfactory.realize(root, sys.argv[2], 'layered.cells.pair', {'length': 10.0})\n"
        "from layered import runner\n"
        "print(runner.compose(root))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "store.gdsf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_from_yaml_composes_inside_a_cell_build(tmp_path: pathlib.Path) -> None:
    """A cell body may read a `.pic.yml`: the instances realize in the enclosing
    build and the composition reads its staged cells, so it finds them."""
    import subprocess
    import sys

    package = tmp_path / "chips"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "@gdsfactory.cell\n"
        "def part(length: float = 10.0):\n"
        "    component = gdsfactory.Component()\n"
        "    component.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))\n"
        "    return component\n"
        "@gdsfactory.cell\n"
        "def chip():\n"
        "    netlist = 'instances:\\n  p1:\\n    component: part\\n    settings: {length: 10}\\n'\n"
        "    return gdsfactory.read.from_yaml(netlist, name='chip')\n"
    )
    code = (
        "import sys\n"
        "import gdsfactory\n"
        "root = sys.argv[1]\n"
        "sys.path.insert(0, root)\n"
        "gdsfactory._refresh_project(root)\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "from chips.cells import chip\n"
        "print(len(chip().insts))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "store.gdsf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_from_yaml_instance_inherits_the_enclosing_projects_context(
    tmp_path: pathlib.Path,
) -> None:
    """A `.pic.yml` instance from another project resolves in the **enclosing**
    build's process, not its own: the composed chip draws the
    placing project's layers."""
    import subprocess
    import sys

    library = tmp_path / "libproj"
    (library / "libpkg").mkdir(parents=True)
    (library / "pyproject.toml").write_text(
        '[project]\nname = "libproj"\nversion = "0"\n'
    )
    (library / "libpkg" / "__init__.py").write_text("from . import tech\n")
    (library / "libpkg" / "tech.py").write_text(
        "from gdsfactory.technology import LayerMap\n"
        "LAYERS = LayerMap('libproj', WG=(2, 0))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYERS)\n"
    )
    (library / "libpkg" / "cells.py").write_text(
        "import gdsfactory\n"
        "from . import tech\n"
        "@gdsfactory.cell\n"
        "def part(length: float = 10.0):\n"
        "    component = gdsfactory.Component()\n"
        "    component.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)],"
        " layer=gdsfactory.get_layer('WG'))\n"
        "    return component\n"
    )

    host = tmp_path / "hostproj"
    (host / "hostpkg").mkdir(parents=True)
    (host / "pyproject.toml").write_text(
        '[project]\nname = "hostproj"\nversion = "0"\n'
    )
    (host / "hostpkg" / "__init__.py").write_text("from . import tech\n")
    (host / "hostpkg" / "tech.py").write_text(
        "from gdsfactory.technology import LayerMap\n"
        "LAYERS = LayerMap('hostproj', WG=(9, 9))\n"
        "from gdsfactory import Technology\nTECH = Technology(layers=LAYERS)\n"
    )
    (host / "hostpkg" / "cells.py").write_text(
        "import gdsfactory\n"
        "from . import tech\n"
        "@gdsfactory.cell\n"
        "def chip():\n"
        "    netlist = 'instances:\\n  p1:\\n    component: libpkg.cells.part\\n    settings: {length: 10}\\n'\n"
        "    return gdsfactory.read.from_yaml(netlist, name='board')\n"
    )

    code = (
        "import sys\n"
        "import gdsfactory\n"
        "host, library = sys.argv[1], sys.argv[2]\n"
        "sys.path.insert(0, library)\n"
        "sys.path.insert(0, host)\n"
        "gdsfactory._refresh_project(host)\n"
        "gdsfactory.open_store(sys.argv[3])\n"
        "import libpkg.cells\n"
        "from hostpkg.cells import chip\n"
        "component = chip().copy()\n"
        "component.flatten()\n"
        "print(sorted(component.layers()))\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(host),
            str(library),
            str(tmp_path / "store.gdsf"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "(9, 9)" in result.stdout, result.stdout
    assert "(2, 0)" not in result.stdout, result.stdout


def test_pic_yml_route_takes_its_cross_section_from_the_ports(
    tmp_path: pathlib.Path,
) -> None:
    """A route bundle that names no cross-section routes with the ports'
    profile; gdsfactory routes with those too."""
    import subprocess
    import sys

    netlist = (
        "instances:\n"
        "  a: {component: straight, settings: {length: 10}}\n"
        "  b: {component: straight, settings: {length: 10}}\n"
        "placements:\n"
        "  a: {x: 0, y: 0}\n"
        "  b: {x: 100, y: 50}\n"
        "routes:\n"
        "  link:\n"
        "    links:\n"
        "      a,o2: b,o1\n"
        "    routing_strategy: route_bundle\n"
    )
    code = (
        "import sys\n"
        "import gdsfactory\n"
        "root = sys.argv[1]\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "chip = gdsfactory.read.from_yaml(sys.argv[3], name='chip')\n"
        "print(len(chip.routes or {}))\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tmp_path),
            str(tmp_path / "store.gdsf"),
            netlist,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"


def test_from_yaml_honours_its_routing_strategies(tmp_path: pathlib.Path) -> None:
    """A caller's `routing_strategies` map names the strategy a bundle runs,
    before the PDK's and gdsfactory10's own."""
    import subprocess
    import sys

    netlist = (
        "instances:\n"
        "  a: {component: straight, settings: {length: 10}}\n"
        "  b: {component: straight, settings: {length: 10}}\n"
        "placements:\n"
        "  a: {x: 0, y: 0}\n"
        "  b: {x: 100, y: 50}\n"
        "routes:\n"
        "  link:\n"
        "    links:\n"
        "      a,o2: b,o1\n"
        "    routing_strategy: route_bundle\n"
    )
    code = (
        "import sys\n"
        "import gdsfactory\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "called = []\n"
        "def mine(component, ports1, ports2, **settings):\n"
        "    called.append(True)\n"
        "    return gdsfactory.routing.route_bundle(component, ports1, ports2, **settings)\n"
        "chip = gdsfactory.read.from_yaml(sys.argv[3], name='chip',"
        " routing_strategies={'route_bundle': mine})\n"
        "print(called, len(chip.routes or {}))\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tmp_path),
            str(tmp_path / "store.gdsf"),
            netlist,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[True] 1"


def test_a_component_records_its_circuit() -> None:
    _circuit_checks()


def test_an_mzi_records_the_combiner_lower_port() -> None:
    """The combiner is placed by its top port. Its lower port still meets the
    bottom arm, and the recorded circuit keeps both joints on the bottom bend
    without moving it."""
    import pytest
    from gdsfactory.component_functions.mzis.mzi import mzi

    component = mzi()
    circuit = component.get_circuit()
    mmis = [
        instance["name"]
        for instance in circuit["instances"]
        if "mmi1x2" in instance["name"]
    ]
    assert len(mmis) == 2

    def ports_in_nets(instance_name: str) -> set[str]:
        return {
            terminal["Port"]["port"]
            for net in circuit["nets"]
            for terminal in net["terminals"]
            if "Port" in terminal and terminal["Port"]["instance"] == instance_name
        }

    for name in mmis:
        assert ports_in_nets(name) == {"o1", "o2", "o3"}, name

    # Identify the combiner (the rightmost mmi1x2) and the bottom bend joined
    # to its lower port (`o3`).
    by_name = {inst.name: inst for inst in component.insts}
    combiner_name = max(mmis, key=lambda name: by_name[name].x)
    combiner_o3_net = next(
        net
        for net in circuit["nets"]
        if {"Port": {"instance": combiner_name, "port": "o3"}} in net["terminals"]
    )
    bottom_terminal = next(
        t["Port"]
        for t in combiner_o3_net["terminals"]
        if "Port" in t and t["Port"]["instance"] != combiner_name
    )
    bottom_name = bottom_terminal["instance"]
    assert bottom_terminal["port"] == "o1"
    assert ports_in_nets(bottom_name) == {"o1", "o2"}, bottom_name

    # Its `o2` port must still be joined to the lower-right straight (`sybr`).
    bottom_o2_net = next(
        net
        for net in circuit["nets"]
        if {"Port": {"instance": bottom_name, "port": "o2"}} in net["terminals"]
    )
    sybr_terminal = next(
        t["Port"]
        for t in bottom_o2_net["terminals"]
        if "Port" in t and t["Port"]["instance"] != bottom_name
    )
    assert "straight" in sybr_terminal["instance"]
    assert sybr_terminal["port"] == "o2"

    # The second `bottom.connect("o1", cp2[port_e0_combiner])` leaves the bend
    # at its exact pre-#712 position, meeting both `sybr["o2"]` and `cp2["o3"]`.
    bottom = by_name[bottom_name]
    sybr = by_name[sybr_terminal["instance"]]
    combiner = by_name[combiner_name]
    assert bottom.dcenter == pytest.approx((50.475, -5.5))
    assert (bottom["o1"].x, bottom["o1"].y) == pytest.approx((55.6, -0.625))
    assert bottom["o1"].orientation == pytest.approx(0.0)
    assert (bottom["o2"].x, bottom["o2"].y) == pytest.approx((45.6, -10.625))
    assert bottom["o2"].orientation == pytest.approx(270.0)
    assert (bottom["o1"].x, bottom["o1"].y) == pytest.approx(
        (combiner["o3"].x, combiner["o3"].y)
    )
    assert (bottom["o2"].x, bottom["o2"].y) == pytest.approx(
        (sybr["o2"].x, sybr["o2"].y)
    )


def test_a_composed_circuit_keeps_its_instance_ports(tmp_path: pathlib.Path) -> None:
    """An instance of a composed circuit reports its child's ports, as
    gdsfactory's does, without opening a nested store read."""
    import json
    import subprocess
    import sys

    package = tmp_path / "layered"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "@gdsfactory.cell\n"
        "def wire(length: float = 10.0):\n"
        "    component = gdsfactory.Component()\n"
        "    component.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))\n"
        "    component.add_port('o1', center=(0, 0.5), width=1.0, layer=(1, 0), orientation=180)\n"
        "    component.add_port('o2', center=(length, 0.5), width=1.0, layer=(1, 0), orientation=0)\n"
        "    return component\n"
    )
    code = (
        "import json, sys\n"
        "import gdsfactory\n"
        "root = sys.argv[1]\n"
        "sys.path.insert(0, root)\n"
        "gdsfactory._refresh_project(root)\n"
        "gdsfactory.open_store(sys.argv[2])\n"
        "gdsfactory.realize(root, sys.argv[2], 'layered.cells.wire', {'length': 10.0})\n"
        "placement = lambda x: {'origin': [x, 0], 'strans': None}\n"
        "circuit = {'gdsf': 'circuit', 'schema_version': 1, 'interface': [],"
        " 'instances': [{'name': 'a', 'definition': 'layered.cells.wire',"
        " 'params': {'length': 10.0}, 'layout': placement(0)}, {'name': 'b',"
        " 'definition': 'layered.cells.wire', 'params': {'length': 10.0},"
        " 'layout': placement(10000)}],"
        " 'nets': [{'name': 'n', 'terminals': [{'Port': {'instance': 'a', 'port': 'o2'}},"
        " {'Port': {'instance': 'b', 'port': 'o1'}}]}],"
        " 'layout': {}}\n"
        "open(root + '/probe.json', 'w').write(json.dumps(circuit))\n"
        "from gdsfactory._context import compose_context\n"
        "component = gdsfactory._store().compose_circuit(root, 'probe', compose_context(root))\n"
        "print(json.dumps([instance.ports.names() for instance in component.insts]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(tmp_path / "store.gdsf")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [["o1", "o2"], ["o1", "o2"]]


def test_a_stored_realization_projects_its_circuit() -> None:
    """A realization read back from the store projects the circuit it recorded,
    with no re-run."""
    store = os.path.join(tempfile.mkdtemp(), "circuit.gdsf")
    gf.open_store(store)

    @gf.cell
    def composed(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("composed")
        a = component.add_ref(demo_straight(length=length, width=0.5), 0, 0, name="a")
        b = component.add_ref(
            demo_straight(length=length, width=0.5), length, 0, name="b"
        )
        a.connect("o2", b.ports["o1"])
        component.add_port("in", port=a.ports["o1"])
        return component

    fresh = composed(length=2.0).get_circuit()
    # A second call is a store read: the artifact carries the circuit.
    stored = composed(length=2.0).get_circuit()
    assert stored == fresh
    assert len(stored["instances"]) == 2
    assert len(stored["nets"]) == 2
    assert [port["name"] for port in stored["interface"]] == ["in"]
    assert stored["derived_from"]["params"] == {"length": 2.0}


def test_a_component_exports_flat_netlists() -> None:
    """A component's circuit projects flat to `.pic.yml` and kfnetlist."""
    store = os.path.join(tempfile.mkdtemp(), "netlist.gdsf")
    gf.open_store(store)
    top = gf.Component("top")
    a = top.add_ref(demo_straight(length=2.0, width=0.5), 0, 0, name="a")
    b = top.add_ref(demo_straight(length=2.0, width=0.5), 2.0, 0, name="b")
    a.connect("o2", b.ports["o1"])
    top.add_port("in", port=a.ports["o1"])

    # `.pic.yml`: instances with settings, the net as a connection, the
    # interface port.
    netlist = top.get_netlist()
    assert netlist["instances"]["a"]["component"].endswith(".demo_straight")
    assert netlist["instances"]["a"]["settings"] == {"length": 2.0, "width": 0.5}
    assert netlist["connections"]["a,o2"] == "b,o1"
    assert netlist["ports"]["in"] == "a,o1"
    handle = io.StringIO()
    top.write_netlist(handle)
    assert handle.getvalue().startswith("instances:")

    # kfnetlist: the structural shape, and the same through the module function.
    kfnetlist = top.get_kfnetlist()
    assert kfnetlist["instances"]["a"]["component"] == "demo_straight"
    assert kfnetlist["instances"]["a"]["array"] == {"na": 1, "nb": 1}
    assert kfnetlist["ports"] == [{"name": "in"}]
    assert any(member == {"name": "in"} for net in kfnetlist["nets"] for member in net)
    assert gf.get_kfnetlist(top) == kfnetlist

    # DSchematic: kfactory's schematic, in microns, with a Ref port.
    dschematic = top.get_dschematic()
    assert dschematic["unit"] == "um"
    assert dschematic["instances"]["a"]["component"].endswith(".demo_straight")
    assert dschematic["ports"]["in"] == {"instance": "a", "port": "o1"}
    handle2 = io.StringIO()
    top.write_dschematic(handle2)
    assert "unit: um" in handle2.getvalue()
    assert gf.get_dschematic(top) == dschematic


def test_read_circuit_projects_the_file() -> None:
    """A project circuit file is a source for the flat exports, not only a
    component's recorded circuit."""
    root = tempfile.mkdtemp()
    gf.open_store(os.path.join(root, ".gdsf"))
    top = gf.Component("top")
    a = top.add_ref(demo_straight(length=2.0, width=0.5), 0, 0, name="a")
    top.add_port("in", port=a.ports["o1"])
    os.makedirs(os.path.join(root, "circuits"), exist_ok=True)
    with open(os.path.join(root, "circuits", "demo.json"), "w") as handle:
        top.write_circuit(handle)

    circuit = gf.read_circuit("circuits.demo")
    assert circuit.name == "circuits.demo"
    assert circuit.get_netlist() == top.get_netlist()
    assert circuit.get_kfnetlist() == top.get_kfnetlist()
    assert circuit.get_dschematic() == top.get_dschematic()
    assert circuit.get_circuit()["instances"][0]["name"] == "a"
    handle = io.StringIO()
    circuit.write_netlist(handle)
    assert handle.getvalue().startswith("instances:")


def test_grid_helpers() -> None:
    """The mirrored `gdsfactory.snap` module rounds and checks on the store's grids; the rounder is the module's `snap_to_grid`, not a
    top-level function."""
    store = os.path.join(tempfile.mkdtemp(), "snap.gdsf")
    gf.open_store(store)
    assert gf.snap.snap_to_grid(0.5006) == 0.501
    assert gf.snap.snap_to_grid2x(1.001) == 1.0
    assert gf.snap.is_on_grid(1.0)
    assert not gf.snap.is_on_grid(0.5005)
    gf.snap.assert_on_grid(1.0)
    gf.snap.assert_on_2nm_grid(1.0)
    gf.snap.assert_on_2x_grid(2.0)
    for check in (
        lambda: gf.snap.assert_on_grid(0.5005),
        lambda: gf.snap.assert_on_2nm_grid(1.001),
        lambda: gf.snap.assert_on_2x_grid(1.001),
    ):
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("an off-grid length was accepted")


def test_port_helpers() -> None:
    """The port helpers derive a view rather than mutating."""
    store = os.path.join(tempfile.mkdtemp(), "port.gdsf")
    gf.open_store(store)
    top = gf.Component("top")
    xs = gf.CrossSection("box", [((1, 0), -0.25, 0.25)])
    top.add_port("o1", 0, 0, 180, xs)
    top.add_port("o2", 1.0, 0, 0, xs)
    o1 = top.ports["o1"]
    assert gf.port.flipped(o1).orientation == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        moved = gf.port.move_copy(o1, 1.0, 2.0)
    assert moved.center == (1.0, 2.0)
    assert gf.port.valid_error_types == ["error", "warn", "ignore"]
    assert gf.port.map_ports_to_orientation_cw(top.ports) == {"E0": "o2", "W0": "o1"}
    assert [p.name for p in gf.port.select_ports(top.ports, sort_ports=True)] == [
        "o1",
        "o2",
    ]


def test_named_instances() -> None:
    # An instance can be named at placement or afterwards, is written as a
    # `PROPATTR 0` on the reference and is reachable by name.
    child = gf.Component("child")
    child.add_rectangle((1, 0), 0, 0, 1, 1)

    parent = gf.Component("parent")
    first = parent.add_ref(child, 0, 0, name="A1")
    assert first.name == "A1"
    assert parent.insts["A1"].name == "A1"
    assert parent.instance("A1") is not None
    assert parent.instance("missing") is None

    # An unnamed reference reads back under its derived name, and assigning a
    # name renames it.
    second = parent.add_ref(child, 2, 0)
    assert second.name.startswith("child")
    second.name = "B1"
    assert list(parent.insts.keys()) == ["A1", "B1"]


def test_instances_and_settings_survive_gds() -> None:
    """Names, child ports and settings round-trip."""
    store = os.path.join(tempfile.mkdtemp(), "meta.gdsf")
    gf.open_store(store)

    @gf.cell
    def stamped(width: "float" = 2.0) -> gf.Component:
        component = gf.Component("stamped")
        component.add_rectangle((1, 0), 0, 0, width, 1)
        xs = gf.CrossSection("box", [((1, 0), -0.5, 0.5)])
        component.add_port("o1", 0, 0, 180, xs)
        return component

    @gf.cell
    def stamped_parent(width: "float" = 2.0) -> gf.Component:
        component = gf.Component("stamped_parent")
        component.add_ref(stamped(width=width), 0, 0, name="A1")
        return component

    parent = stamped_parent(width=2.0)

    # A component's frozen settings are written to the GDS by default.
    out = os.path.join(tempfile.gettempdir(), "gdsf-meta-test.gds")
    gf.write_gds([stamped(width=2.5)], out, parameterized_names=False)
    with open(out, "rb") as handle:
        assert b"kfactory:settings" in handle.read()

    # `read_gds` exposes named instances, resolving the child's ports from the
    # same file so `ref["o1"]` works.
    gf.write_gds([parent], out, parameterized_names=False)
    read = {component.name: component for component in gf.read_gds(out)}
    # The written name is the store identity (`parameterized_names=False`), and
    # `.name` is the gdsfactory name.
    reloaded = read[parent.factory_name]
    assert list(reloaded.insts.keys()) == ["A1"]
    assert reloaded.insts["A1"].name == "A1"
    assert "o1" in reloaded.insts["A1"].ports
    assert reloaded.insts["A1"]["o1"].name == "o1"

    # A component read back from the store resolves its instances too.
    loaded = gf._store().load_component(parent.cell_name())
    assert list(loaded.insts.keys()) == ["A1"]
    assert "o1" in loaded.insts["A1"].ports


def test_show_writes_a_layout_and_launches_the_viewer() -> None:
    """`show` writes the layout and runs `$GDSF_VIEWER` on it."""
    store = os.path.join(tempfile.mkdtemp(), "show.gdsf")
    gf.open_store(store)

    @gf.cell
    def shown(width: "float" = 1.0) -> gf.Component:
        component = gf.Component("shown")
        component.add_rectangle((1, 0), 0, 0, width, 1)
        return component

    viewer_dir = tempfile.mkdtemp()
    if os.name == "nt":
        # A shebang script is not executable by `CreateProcess`; a `.cmd` is.
        viewer = os.path.join(viewer_dir, "viewer.cmd")
        with open(viewer, "w") as handle:
            handle.write("@echo off\r\nexit /b 0\r\n")
    else:
        viewer = os.path.join(viewer_dir, "viewer.sh")
        with open(viewer, "w") as handle:
            handle.write("#!/bin/sh\nexit 0\n")
        os.chmod(viewer, 0o755)

    previous = os.environ.get("GDSF_VIEWER")
    os.environ["GDSF_VIEWER"] = viewer
    try:
        layout = gf.show(shown(width=2.0), wait=True)
    finally:
        if previous is None:
            del os.environ["GDSF_VIEWER"]
        else:
            os.environ["GDSF_VIEWER"] = previous

    assert isinstance(layout, str)
    assert layout.endswith(".gds") and os.path.isfile(layout)
    written = {component.cell_name() for component in gf.read_gds(layout)}
    # `show` writes a parameterized name by default; there is
    # no `pyproject.toml` here, so there is no project prefix.
    assert "shown_W2" in written, written


def test_klayout_sync_streams_a_layout_to_a_listener() -> None:
    """`klayout_sync` writes a temp GDS and sends the Klive message."""
    import json
    import socket

    store = os.path.join(tempfile.mkdtemp(), "klive.gdsf")
    gf.open_store(store)

    @gf.cell
    def streamed(width: "float" = 1.0) -> gf.Component:
        component = gf.Component("streamed")
        component.add_rectangle((1, 0), 0, 0, width, 1)
        return component

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 8082))
    except OSError:
        # KLayout (or another test) already holds the port; there is nothing
        # deterministic to assert.
        listener.close()
        return
    listener.listen(1)
    try:
        layout = gf.klayout_sync(streamed(width=2.0))
        connection, _ = listener.accept()
        with connection:
            message = json.loads(connection.makefile("r").readline())
    finally:
        listener.close()

    assert message["keep_position"] is True
    assert message["gds"] == os.path.realpath(layout)
    assert isinstance(layout, str)
    assert layout.endswith(".gds") and os.path.isfile(layout)
    assert "lyrdb" not in message and "technology" not in message

    # The KLayout options ride along in the same message, as gdsfactory's
    # Klive message: report database, technology, and an OASIS stream.
    rdb = os.path.join(tempfile.mkdtemp(), "drc.lyrdb")
    with open(rdb, "w") as handle:
        handle.write("<report-database/>")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 8082))
    except OSError:
        listener.close()
        return
    listener.listen(1)
    try:
        layout = gf.klayout_sync(
            streamed(width=3.0), lyrdb=rdb, technology="tech", file_format="oas"
        )
        connection, _ = listener.accept()
        with connection:
            message = json.loads(connection.makefile("r").readline())
    finally:
        listener.close()

    assert message["lyrdb"] == os.path.realpath(rdb)
    assert message["technology"] == "tech"
    assert layout.endswith(".oas") and os.path.isfile(layout)


def test_cli_realize() -> None:
    """`gdsf realize` realizes a pcell from its module path."""
    import json
    import subprocess

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "proj_mod.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n"
            "@gdsfactory.cell\n"
            "def thing(length=10):\n"
            "    component = gdsfactory.Component('thing')\n"
            "    component.add_rectangle((1, 0), 0, 0, length, 10)\n"
            "    return component\n"
        )
    store = os.path.join(root, "store.gdsf")
    result = subprocess.run(
        _cli_command(
            "realize", root, store, "proj_mod.thing", json.dumps({"length": 20})
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    session = gf.Session(store)
    assert session.realization_count("proj_mod.thing") == 1


def test_cli_realize_cross_section() -> None:
    """`gdsf realize` also accepts a cross-section factory."""
    import json
    import subprocess
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "xs_cli_mod.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n"
            "@gdsfactory.xsection\n"
            "def demo_strip(width=0.5):\n"
            "    return gdsfactory.CrossSection('demo_strip', [((1, 0), -width / 2, width / 2)])\n"
        )
    store = os.path.join(root, "store.gdsf")
    result = subprocess.run(
        _cli_command(
            "realize", root, store, "xs_cli_mod.demo_strip", json.dumps({"width": 2})
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "xs_cli_mod.demo_strip"
    # A fresh process that opens the store has no declarations, and
    # `cross_sections` filters to the current revision; import the module here
    # too, so the factory is declared in this process before reading back.
    import importlib

    if root not in sys.path:
        sys.path.insert(0, root)
    gf.open_store(store)
    importlib.import_module("xs_cli_mod")
    gf._flush()
    summaries = [
        summary for summary, *_ in gf._store().cross_sections("xs_cli_mod.demo_strip")
    ]
    # The import realized the default (width=0.5); the call added width=2.
    assert "width=2" in summaries, summaries


def test_cli_realize_materializer() -> None:
    """`gdsf realize` accepts a materializer factory too, staging its
    realization at the given parameters."""
    import json
    import subprocess

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "mat_cli_mod.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n"
            "@gdsfactory.materializer\n"
            "def sweep(c, spines, width=0.5):\n"
            "    for spine in spines:\n"
            "        gdsfactory.extrude(c, spine.start.cross_section, spine.points)\n"
        )
    store = os.path.join(root, "store.gdsf")
    result = subprocess.run(
        _cli_command(
            "realize", root, store, "mat_cli_mod.sweep", json.dumps({"width": 0.8})
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "mat_cli_mod.sweep"


def test_cli_declare_then_realize_with_an_imported_materializer(
    tmp_path: pathlib.Path,
) -> None:
    """Host startup and cell evaluation share a project that imports its
    materializer. Exercise the compiled lookup signature on both paths."""
    import subprocess

    package = tmp_path / "startup_project"
    package.mkdir()
    (package / "__init__.py").write_text("from . import materializer\n")
    (package / "materializer.py").write_text(
        "import gdsfactory\n"
        "@gdsfactory.materializer(domain='optical', handles_junctions=True,\n"
        "    bend=(gdsfactory.expr('width'), gdsfactory.expr('width + 1')),\n"
        "    custom={'tag': 'width'})\n"
        "def sweep(c, spines, width=0.5):\n"
        "    for spine in spines:\n"
        "        gdsfactory.extrude(c, spine.start.cross_section, spine.points)\n"
    )
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "from .materializer import sweep\n"
        "@gdsfactory.cell\n"
        "def straight():\n"
        "    mat = sweep.configure(width=0.8)\n"
        "    assert mat.properties['bend'] == [0.8, 1.8]\n"
        "    assert mat.properties['custom'] == {'tag': 'width'}\n"
        "    return gdsfactory.components.straight(length=10)\n"
    )
    store = str(tmp_path / ".gdsf")
    declared = subprocess.run(
        _cli_command("declare", tmp_path, store, "startup_project.cells"),
        capture_output=True,
        text=True,
    )
    assert declared.returncode == 0, declared.stderr
    result = subprocess.run(
        _cli_command(
            "realize", tmp_path, store, "startup_project.cells.straight", "{}"
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith("startup_project.cells.straight")


def test_a_cross_section_name_imports_its_module(tmp_path: pathlib.Path) -> None:
    """A cross-section name resolves by importing its module, as a cell name
    does: a materializer's default config is built at import, before the
    project's cross-sections have necessarily loaded, so the PDK's declaration
    view alone is not enough.

    """
    import subprocess
    import sys

    package = tmp_path / "pkg_xs"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "xsections.py").write_text(
        "import gdsfactory\n"
        "@gdsfactory.xsection\n"
        "def strip(width=0.5):\n"
        "    return gdsfactory.CrossSection('strip', [((1, 0), -width / 2, width / 2)])\n"
    )
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "from gdsfactory.pdk import get_cross_section\n"
        "cs = get_cross_section('pkg_xs.xsections.strip')\n"
        "print('RESULT', cs.name)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "RESULT pkg_xs.xsections.strip" in result.stdout, result.stdout


def test_a_materializer_declared_before_its_cross_section_still_resolves_it(
    tmp_path: pathlib.Path,
) -> None:
    """A declaration default is realized after the whole project import, with
    cross-sections first: a materializer imported before the
    cross-section module still resolves its bare `strip` to the project's
    factory, not gdsfactory10's reference-less generic library.

    A materializer's default build realizes a cell on `strip`, so without the
    ordering the straight at that call's parameters enters the store with a
    `gdsf.builtin.rect` port, and a later call is a poisoned cache hit.

    """
    import subprocess
    import sys

    package = tmp_path / "order_pkg"
    package.mkdir()
    # The materializer (whose default builds a straight on `strip`) is
    # imported before the cross-section module, on purpose.
    (package / "__init__.py").write_text(
        "from . import materializer  # noqa: F401\nfrom . import xsections  # noqa: F401\n"
    )
    (package / "cells.py").write_text(
        "import gdsfactory\n"
        "\n"
        "@gdsfactory.cell\n"
        "def straight(length=10.0, cross_section='strip'):\n"
        "    c = gdsfactory.Component('straight')\n"
        "    c.add_rectangle((1, 0), 0, 0, length, 0.5)\n"
        "    c.add_port('o1', 0, 0, 180, cross_section)\n"
        "    return c\n"
    )
    (package / "xsections.py").write_text(
        "import gdsfactory\n"
        "\n"
        "@gdsfactory.xsection\n"
        "def strip(width=0.5):\n"
        "    return gdsfactory.CrossSection('strip', [((1, 0), -width / 2, width / 2)])\n"
    )
    (package / "materializer.py").write_text(
        "import gdsfactory\n"
        "from order_pkg.cells import straight\n"
        "\n"
        "@gdsfactory.materializer\n"
        "def bends(c, spines, radius=1.0):\n"
        "    straight(length=10.0, cross_section='strip')\n"
        "    for spine in spines:\n"
        "        gdsfactory.extrude(c, spine.start.cross_section, spine.points)\n"
    )
    store = str(tmp_path / "order.gdsf")
    code = (
        "import sys, gdsfactory\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"gdsfactory.open_store({store!r})\n"
        "import order_pkg\n"
        "from order_pkg.cells import straight\n"
        "c = straight(cross_section='strip', length=10.0)\n"
        "print('RESULT', c.ports[0].cross_section_origin.split('$')[0])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "RESULT order_pkg.xsections.strip" in result.stdout, result.stdout


def test_select_ports_filters_by_name_and_orientation() -> None:
    """`gdsfactory.port.select_ports` filters a port list."""

    component = gf.Component("selected")
    xs = gf.CrossSection("box", [((1, 0), -0.25, 0.25)])
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", 5, 0, 0, xs)
    component.add_port("e1", 0, -5, 90, xs)

    selected = gf.port.select_ports(component.ports)
    assert [port.name for port in selected] == ["o1", "o2", "e1"]
    assert [p.name for p in gf.port.select_ports(component.ports, orientation=0)] == [
        "o2"
    ]
    assert [p.name for p in gf.port.select_ports(component.ports, prefix="o")] == [
        "o1",
        "o2",
    ]
    assert [p.name for p in gf.port.select_ports(component.ports, names=["e1"])] == [
        "e1"
    ]


if __name__ == "__main__":
    _run()
    print("OK")


_evaluations = 0


@gf.cell
def leaf(n: "int" = 1) -> gf.Component:
    global _evaluations
    _evaluations += 1
    component = gf.Component("leaf")
    component.add_rectangle((1, 0), 0, 0, n, 10)
    return component


@gf.cell
def pair(n: "int" = 1) -> gf.Component:
    component = gf.Component("pair")
    component.add_ref(leaf(n=n), 0, 0)
    component.add_ref(leaf(n=n), 10, 0)
    return component


def test_a_result_records_what_it_consumed_and_a_hit_runs_nothing() -> None:
    """A nested call is consumed; calling again is one lookup, no body runs."""
    global _evaluations
    store = os.path.join(tempfile.mkdtemp(), "dep.gdsf")
    gf.open_store(store)
    _evaluations = 0

    realized = pair(n=3)
    assert _evaluations == 1, (
        "the second reference is a hit in the build, not a second evaluation"
    )

    factory, revision, consumed, inputs = gf._store().artifact(realized.key)
    assert factory == pair.cell_name
    assert revision == pair.code_hash
    child = leaf(n=3).key
    assert consumed == [child], "both placements consume the one leaf artifact"
    assert sorted(inputs) == sorted(
        [(pair.cell_name, pair.code_hash), (leaf.cell_name, leaf.code_hash)]
    )

    # Call again: a lookup, which neither runs a body nor writes.
    _evaluations = 0
    before = gf.revision()
    again = pair(n=3)
    assert again.key == realized.key
    assert _evaluations == 0, "no body ran"
    assert gf.revision() == before, "a hit writes nothing"


@gf.cell
def annotated(width: "float" = 1.0) -> gf.Component:
    component = gf.Component("annotated")
    component.add_rectangle((1, 0), 0, 0, width, 1)
    component.info["polarization"] = "te"
    component.info["count"] = 2
    component.info["simulation_settings"] = {"grid": 20, "wavelengths": [1.5, 1.55]}
    return component


@gf.cell
def consumer(width: "float" = 1.0) -> gf.Component:
    child = annotated(width=width)
    component = gf.Component("consumer")
    component.add_ref(child, 0, 0)
    component.copy_child_info(child)
    component.info["derived"] = True
    return component


def test_info_and_settings() -> None:
    """`info` is a live, stored map; `settings` is a frozen view."""
    store = os.path.join(tempfile.mkdtemp(), "info.gdsf")
    gf.open_store(store)

    component = annotated(width=2.0)

    # `settings` is the canonical call, read-only.
    assert component.settings["width"] == 2.0
    assert "width" in component.settings
    assert component.settings.get("missing", 7) == 7
    # gdsfactory's pydantic settings also answer by attribute, and a missing
    # one is an `AttributeError`.
    assert component.settings.width == 2.0
    try:
        component.settings.missing
    except AttributeError:
        pass
    else:
        raise AssertionError("a missing setting is an AttributeError")
    try:
        component.settings["width"] = 3.0  # ty: ignore[invalid-assignment] - verify runtime immutability
    except TypeError:
        pass
    else:
        raise AssertionError("settings is read-only")

    # `info` behaves like a dict, nested maps included (a live view).
    assert component.info["polarization"] == "te"
    assert component.info["simulation_settings"]["grid"] == 20
    assert dict(component.info) == {
        "count": 2,
        "polarization": "te",
        "simulation_settings": {"grid": 20, "wavelengths": [1.5, 1.55]},
    }
    with pytest.raises(ValueError, match="copy"):
        component.info["simulation_settings"]["grid"] = 30
    editable = component.copy()
    editable.info["simulation_settings"]["grid"] = 30
    assert editable.info["simulation_settings"]["grid"] == 30
    editable.info.update({"extra": [1, 2, 3]})
    assert editable.info["extra"] == [1, 2, 3]
    assert component.info["simulation_settings"]["grid"] == 20

    # A store hit carries the `info` that was stored: the in-memory mutation
    # above is not published, so a later consumer sees the build's value.
    again = annotated(width=2.0)
    assert again.key == component.key
    assert again.info["simulation_settings"]["grid"] == 20
    assert again.settings["width"] == 2.0

    # A child's `info` flows to its parent.
    parent = consumer(width=2.0)
    assert parent.info["polarization"] == "te"
    assert parent.info["derived"] is True
    assert parent.info["simulation_settings"] == {
        "grid": 20,
        "wavelengths": [1.5, 1.55],
    }

    # A value outside the model is refused, not coerced.
    try:
        again.info["bad"] = object()
    except TypeError:
        pass
    else:
        raise AssertionError("an unsupported info value must be refused")

    # A hand-built cell has no settings and no info.
    hand = gf.Component("hand")
    assert dict(hand.settings) == {}
    assert dict(hand.info) == {}


def test_a_none_parameter_is_a_value() -> None:
    """A `None` default is recorded as a value, not a missing parameter."""
    store = os.path.join(tempfile.mkdtemp(), "none.gdsf")
    gf.open_store(store)

    @gf.cell
    def nullable(x: "float | None" = None, width: "float" = 1.0) -> gf.Component:
        component = gf.Component("nullable")
        # The body branches on `None`, so `None` must reach it as `None`, and a
        # number must not be turned into one.
        component.add_rectangle((1, 0), 0, 0, width, 1.0 if x is None else x)
        return component

    default = nullable()
    # Omitting the argument and passing `None` are the same call, recorded as
    # the value `None` (not as a missing parameter).
    assert default.key == nullable(x=None).key
    assert default.settings["x"] is None
    assert default.settings["width"] == 1.0
    # `None` is not `0.0`: a different value is a different realization, and
    # the value round-trips.
    zero = nullable(x=0.0)
    assert zero.key != default.key
    assert zero.settings["x"] == 0.0

    # The store the SDK builds stays consistent with an unset parameter.
    assert gf._store().verify() == []


def test_an_unannotated_none_default_is_unconstrained() -> None:
    """A parameter with no annotation and a `None` default declares no type, so
    it accepts anything — a cross-section reference included.
    Inferring `float` from `None` rejected the reference and emptied a placed
    pcell's whole contract."""
    import inspect

    def factory(
        radius: float = 10.0,
        cross_section=None,  # noqa: ANN001 - test inference without an annotation
        width: float = 1.0,
    ) -> None:
        pass

    specs = {name: ty for name, ty, *_ in gf._param_specs(inspect.signature(factory))}
    assert specs["radius"] == "float"
    assert specs["width"] == "float"
    assert specs["cross_section"] == "any", (
        "an unannotated None default is unconstrained"
    )


def test_a_layer_spec_annotation_declares_a_layer_parameter() -> None:
    """`LayerSpec` declares a `layer` parameter whatever its default, so the editor can offer the layer map's names."""
    import inspect
    from typing import Annotated

    from gdsfactory.typings import LayerSpec

    def factory(
        layer: LayerSpec = "WG",
        index: int = 3,
        pair: LayerSpec = (1, 0),
        optional: LayerSpec | None = None,
        bounded: Annotated[LayerSpec, "doc"] = "SLAB",
        name: str = "WG",
    ) -> None:
        pass

    specs = {
        name: (ty, default)
        for name, ty, _, default in gf._param_specs(inspect.signature(factory))
    }
    assert specs["layer"] == ("layer", "WG")
    assert specs["index"] == ("int", 3), (
        "a bare int is gdsfactory's KLayout layer index, not a layer"
    )
    assert specs["pair"] == ("layer", (1, 0))
    assert specs["optional"] == ("layer", None)
    assert specs["bounded"] == ("layer", "SLAB")
    assert specs["name"] == ("str", "WG"), "a plain string is not a layer"


def test_dependencies_are_reused_across_processes() -> None:
    """A process that did not realize re-keys from the store's record."""
    import importlib
    import json
    import subprocess
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "dep_mod.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                evaluations = 0

                @gdsfactory.cell
                def leaf(n=1):
                    global evaluations
                    evaluations += 1
                    c = gdsfactory.Component("leaf")
                    c.add_rectangle((1, 0), 0, 0, n, 10)
                    return c

                @gdsfactory.cell
                def pair(n=1):
                    global evaluations
                    evaluations += 1
                    c = gdsfactory.Component("pair")
                    c.add_ref(leaf(n=n), 0, 0)
                    c.add_ref(leaf(n=n), 10, 0)
                    return c
                """
            )
        )
    store = os.path.join(root, "dep.gdsf")

    # Process 1: realize pair(n=3) (and leaf) through `gdsf realize`.
    result = subprocess.run(
        _cli_command("realize", root, store, "dep_mod.pair", json.dumps({"n": 3})),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    realized_name = result.stdout.strip()

    # Process 2 (this one): import the module and call again. The stored
    # artifact's inputs are this process's revisions; no body runs.
    sys.path.insert(0, root)
    try:
        module = importlib.import_module("dep_mod")
    finally:
        sys.path.remove(root)
    gf.open_store(store)

    assert module.evaluations == 0, "importing does not evaluate"
    again = module.pair(n=3)
    assert again.cell_name() == realized_name
    assert module.evaluations == 0, "no body ran in this process"


def test_editing_a_child_rebuilds_its_parent_and_a_revert_hits_again() -> None:
    """A changed child revision invalidates every result that consumed it; the
    old results stay stored, so reverting the edit is a hit."""
    import json
    import subprocess
    import textwrap

    root = tempfile.mkdtemp()
    source = textwrap.dedent(
        """
        import gdsfactory

        @gdsfactory.cell
        def leaf(n=1):
            c = gdsfactory.Component("leaf")
            c.add_rectangle((1, 0), 0, 0, n, WIDTH)
            return c

        @gdsfactory.cell
        def pair(n=1):
            c = gdsfactory.Component("pair")
            c.add_ref(leaf(n=n), 0, 0)
            return c
        """
    )
    store = os.path.join(root, "edit.gdsf")

    def realize(width: float) -> str:
        with open(os.path.join(root, "edit_mod.py"), "w") as handle:
            # The edit is inside `leaf`'s body, so only its fingerprint moves.
            handle.write(source.replace("WIDTH", str(width)))
        result = subprocess.run(
            _cli_command("realize", root, store, "edit_mod.pair", json.dumps({"n": 3})),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    first = realize(10)
    second = realize(20)
    assert first != second, "the parent was rebuilt on the edited child"
    assert realize(10) == first, "reverting the edit resolves the stored result"


def test_cross_section() -> None:
    """A cross-section registers in the store and extrudes a path."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)

    @gf.xsection(name="demo.demo_strip")
    def demo_xs(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection(
            "demo_strip", [((1, 0), -width / 2, width / 2), ((2, 0), -3.0, 3.0)]
        )

    profile = demo_xs()
    assert profile.name == "demo.demo_strip"
    assert profile.bands() == [((1, 0), -0.25, 0.25), ((2, 0), -3.0, 3.0)]
    assert profile.core_bands == [0]
    # The factory is a registered definition, and its default profile is a
    # realization.
    assert gf.definition("demo.demo_strip") is not None
    assert gf._store().cross_sections("demo.demo_strip") == [
        ("width=0.5", [((1, 0), -0.25, 0.25), ((2, 0), -3.0, 3.0)], 0.0, [0])
    ]
    # A width-parameterized call records its own realization.
    assert demo_xs(width=0.3).bands() == [((1, 0), -0.15, 0.15), ((2, 0), -3.0, 3.0)]
    assert sorted(gf._store().cross_sections("demo.demo_strip")) == sorted(
        [
            ("width=0.5", [((1, 0), -0.25, 0.25), ((2, 0), -3.0, 3.0)], 0.0, [0]),
            ("width=0.3", [((1, 0), -0.15, 0.15), ((2, 0), -3.0, 3.0)], 0.0, [0]),
        ]
    )

    component = gf.Component("waveguide")
    gf.extrude(component, profile, [(0, 0), (10.0, 0)])
    # One polygon per band, and a core port at each end.
    assert component.element_count() == 2
    assert _port_specs(component) == [
        ("o1", "demo.demo_strip"),
        ("o2", "demo.demo_strip"),
    ]


def test_extrude_extra_ports() -> None:
    """`extrude` puts a built-in-rect port on each band in `extra_ports`."""
    store = os.path.join(tempfile.mkdtemp(), "extra.gdsf")
    gf.open_store(store)

    @gf.xsection(name="demo.doped")
    def doped(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection(
            "doped",
            [
                ((1, 0), -width / 2, width / 2),
                ((2, 0), -2.0, -1.0),
                ((2, 0), 1.0, 2.0),
            ],
        )

    component = gf.Component("doped_straight")
    gf.extrude(
        component,
        doped(),
        [(0, 0), (10.0, 0)],
        ports=("o1", "o2"),
        extra_ports={1: ("e1_top", "e2_top"), 2: ("e1_bot", "e2_bot")},
    )
    # The core group's ports name the profile; each extra band's names a
    # built-in rect, offset to the band's own centre and facing along the path.
    assert _port_specs(component) == [
        ("o1", "demo.doped"),
        ("o2", "demo.doped"),
        ("e1_top", "gdsf.builtin.rect(datatype=0, layer=2, width=1000)"),
        ("e2_top", "gdsf.builtin.rect(datatype=0, layer=2, width=1000)"),
        ("e1_bot", "gdsf.builtin.rect(datatype=0, layer=2, width=1000)"),
        ("e2_bot", "gdsf.builtin.rect(datatype=0, layer=2, width=1000)"),
    ]
    by_name = {port.name: port for port in component.ports}
    # A band's signed bounds run along the path's right-hand normal, so
    # `(-2, -1)` sits at +y and `(1, 2)` at -y.
    assert by_name["e1_top"].y == 1.5
    assert by_name["e1_bot"].y == -1.5
    assert by_name["e1_top"].orientation == 180.0


def test_reference_parameter() -> None:
    """A cross-section is a typed parameter value, serialized as a reference."""
    store = os.path.join(tempfile.mkdtemp(), "refs.gdsf")
    gf.open_store(store)

    @gf.xsection(name="refs.demo_strip")
    def refs_xs(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection("demo_strip", [((1, 0), -width / 2, width / 2)])

    @gf.cell
    def waveguide(
        length: "float" = 1.0,
        xs: "gf.cross_section.CrossSectionSpec" = refs_xs(width=0.5),
    ) -> gf.Component:
        component = gf.Component("waveguide")
        gf.extrude(component, xs, [(0, 0), (length, 0)])
        return component

    # The bound profile carries its kind-tagged reference.
    assert refs_xs(width=0.5).reference == {
        "kind": "cross_section",
        "definition": "refs.demo_strip",
        "params": {"width": 0.5},
    }

    default = waveguide(length=1.0)
    # The parameter is typed `cross_section` in the stored schema.
    stored = gf.definition(waveguide.cell_name)
    assert stored is not None
    assert dict(stored[1]) == {"length": "float", "xs": "cross_section"}
    assert _port_specs(default) == [
        ("o1", "refs.demo_strip"),
        ("o2", "refs.demo_strip"),
    ]
    # Physical descriptors are standalone. Inspect the origin separately.
    for port, descriptor in zip(
        default.ports, default.port_cross_sections(), strict=True
    ):
        assert descriptor == {
            "kind": "cross_section",
            "definition": "gdsf.builtin.cross_section",
            "params": {
                "bands": ((1, 0, -250, 250),),
                "name": "refs.demo_strip",
                "origin": port.cross_section_origin,
            },
        }
        record = gf._store().profile_origin(port)
        assert record is not None
        assert record["call"] == refs_xs(width=0.5).reference
    # A boundary-form reference dict (what `realize` passes as JSON) is
    # rehydrated into the object before the body runs.
    from_dict = waveguide(
        length=1.0,
        xs={
            "kind": "cross_section",
            "definition": "refs.demo_strip",
            "params": {"width": 0.5},
        },
    )
    assert from_dict.key == default.key

    # A different bound profile is a different parameter, so a different cell.
    narrower = waveguide(length=1.0, xs=refs_xs(width=0.3))
    assert narrower.key != default.key
    assert narrower.ports[0].cross_section_name == "refs.demo_strip"
    assert narrower.ports[0].width == pytest.approx(0.3)


def test_cross_section_change_moves_the_dependent_key() -> None:
    """Editing a used cross-section re-keys the cell that uses it."""
    import importlib
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    source = textwrap.dedent(
        """
        import gdsfactory

        @gdsfactory.xsection
        def demo_strip(width=0.5):
            return gdsfactory.CrossSection("demo_strip", [((1, 0), -width / 2, width / 2)])

        @gdsfactory.cell
        def waveguide(length=1.0, xs=demo_strip(width=0.5)):
            c = gdsfactory.Component("waveguide")
            gdsfactory.extrude(c, xs, [(0, 0), (length, 0)])
            return c
        """
    )
    module_path = os.path.join(root, "xs_mod.py")
    with open(module_path, "w") as handle:
        handle.write(source)

    store = os.path.join(root, "xs.gdsf")
    gf.open_store(store)
    sys.path.insert(0, root)
    try:
        module = importlib.import_module("xs_mod")
        key_a = module.waveguide(length=1.0).key

        # Same source: the recorded cross-section dependency re-keys to the same.
        assert module.waveguide(length=1.0).key == key_a

        # Edit the cross-section body. Its code hash changes, so the profile
        # key changes, so the cell that extrudes it re-keys.
        with open(module_path, "w") as handle:
            handle.write(
                source.replace(
                    "((1, 0), -width / 2, width / 2)",
                    "((1, 0), -width / 2, width / 2 + 0.001)",
                )
            )
        importlib.reload(module)
        assert module.waveguide(length=1.0).key != key_a
    finally:
        sys.path.remove(root)


def test_rect_builtin() -> None:
    """`gdsfactory.rect((layer, datatype), width)` is the built-in one-band profile."""
    store = os.path.join(tempfile.mkdtemp(), "rect.gdsf")
    gf.open_store(store)

    xs = gf.rect((2, 0), 0.4)
    assert xs.bands() == [((2, 0), -0.2, 0.2)]
    # The reference is an identity, not a coordinate: its width stays in
    # database units.
    assert xs.reference == {
        "kind": "cross_section",
        "definition": "gdsf.builtin.rect",
        "params": {"layer": 2, "datatype": 0, "width": 400},
    }
    # A port using it names the built-in profile.
    component = gf.Component("rect_test")
    component.add_port("o1", 0, 0, 180, xs)
    assert _port_specs(component) == [
        ("o1", "gdsf.builtin.rect(datatype=0, layer=2, width=400)"),
    ]


def test_python_is_microns() -> None:
    """Lengths cross the boundary in microns and snap to the 1 nm grid."""
    store = os.path.join(tempfile.mkdtemp(), "um.gdsf")
    gf.open_store(store)

    # 0.5 µm is 500 database units: the built-in identity shows the grid value.
    assert gf.rect((1, 0), 0.5).reference["params"]["width"] == 500
    # Off-grid values snap to the nearest nanometre, on the way in and as read
    # back, and `snap` is that same rule.
    assert gf.snap.snap_to_grid(0.5004) == 0.5
    assert gf.snap.snap_to_grid(0.5006) == 0.501
    snapped = gf.CrossSection("s", [((1, 0), -0.2504, 0.2506)], radius_min=5.0004)
    assert snapped.bands() == [((1, 0), -0.25, 0.251)]
    assert snapped.radius_min == 5.0

    # A length with no grid value is refused, naming the argument.
    component = gf.Component("um_test")
    refused = [
        (
            lambda: component.add_rectangle((1, 0), 0, 0, float("nan"), 1),
            "rectangle corner",
        ),
        (lambda: gf.rect((1, 0), float("inf")), "width"),
        (
            lambda: gf.extrude(component, gf.rect((1, 0), 0.5), [(0, 0), (3e6, 0)]),
            "extrusion point",
        ),
    ]
    for call, what in refused:
        try:
            call()
        except ValueError as error:
            assert what in str(error), error
        else:
            raise AssertionError(f"{what}: a length with no grid value was accepted")


def test_a_layer_is_a_pair() -> None:
    """A layer is a `(layer, datatype)` pair everywhere."""
    store = os.path.join(tempfile.mkdtemp(), "pair.gdsf")
    gf.open_store(store)

    # A nonzero datatype survives a band, the store and the built-in profile.
    @gf.xsection(name="demo.cladded")
    def cladded(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection("cladded", [((1, 5), -width / 2, width / 2)])

    assert cladded().bands() == [((1, 5), -0.25, 0.25)]
    assert gf._store().cross_sections("demo.cladded") == [
        ("width=0.5", [((1, 5), -0.25, 0.25)], 0.0, [0])
    ]
    anonymous = gf.CrossSection("anon", [((3, 7), -0.1, 0.1)])
    component = gf.Component("pair_test")
    component.add_port("o1", 0, 0, 180, anonymous)
    assert _port_specs(component) == [
        ("o1", "anon"),
    ]
    assert component.ports["o1"].cross_section == anonymous

    # A bare layer number is gdsfactory's datatype 0.
    component.add_rectangle(1, 0, 0, 10, 10)
    component.add_polygon([(0, 0), (10, 0), (0, 10)], 1)
    component.add_path(1, 10, [(0, 0), (10, 0)])
    gf.rect(1, 0.5)
    assert (1, 0) in component.layers()


@gf.cell
def quarter(radius: "float" = 0.5, width: "float" = 0.5) -> gf.Component:
    """A quarter turn with a port at each end (for routing tests)."""
    component = gf.Component("quarter")
    component.add_rectangle((1, 0), 0, 0, radius, radius)
    xs = gf.CrossSection("box", [((1, 0), -width / 2, width / 2)])
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", radius, radius, 90, xs)
    return component


def _bends_and_straights_config(
    straight: "gt.ComponentSpecOrComponent",
    bend: "gt.ComponentSpecOrComponent",
    radius: float,
    transition: gt.ComponentSpecOrComponent | None = None,
) -> dict[str, dict[str, dict[str, str]]]:
    """An encoded `gdsf.builtin.bends_and_straights` config, for the tests."""
    import json

    params = {
        "straight": json.dumps(gf._param(straight)),
        "bend": json.dumps(gf._param(bend)),
        "radius": radius,
    }
    if transition is not None:
        params["transition"] = json.dumps(gf._param(transition))
    return {
        "kind": {
            "function": {
                "name": "gdsf.builtin.bends_and_straights",
                "params": json.dumps(params),
            }
        }
    }


def test_materialize_bends_and_straights() -> None:
    """The component materializer places a straight/bend per run and corner."""
    store = os.path.join(tempfile.mkdtemp(), "route.gdsf")
    gf.open_store(store)

    config = _bends_and_straights_config(demo_straight, quarter, 0.5)
    component = gf.Component("routed")
    gf._materialize_config(component, config, [(0, 0), (2.0, 0), (2.0, 2.0)])

    # Two straight runs (1.5 µm each, so one cell) and one bend.
    assert len(component.dependency_keys()) == 3
    assert len(set(component.dependency_keys())) == 2
    assert config["kind"]["function"]["name"] == "gdsf.builtin.bends_and_straights"


def test_materialize_polygons() -> None:
    """The polygon materializer sweeps the config's profile along the spine."""
    store = os.path.join(tempfile.mkdtemp(), "route2.gdsf")
    gf.open_store(store)

    @gf.xsection(name="route.demo_strip")
    def route_xs(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection("demo_strip", [((1, 0), -width / 2, width / 2)])

    component = gf.Component("routed")
    gf.extrude(component, route_xs(width=0.5), [(0, 0), (2.0, 0)])

    assert component.element_count() == 1
    assert _port_specs(component) == [
        ("o1", "route.demo_strip"),
        ("o2", "route.demo_strip"),
    ]


def test_route_spine() -> None:
    """`gdsfactory.route_spine` derives the manhattan spine from two ports (draft)."""
    store = os.path.join(tempfile.mkdtemp(), "spine.gdsf")
    gf.open_store(store)
    # Two ports on the same axis facing opposite ways take a Z, so the route
    # leaves and arrives along each port's own direction.
    horizontal = gf.route_spine((0, 0, 0.0), (100, 50, 180.0))
    assert isinstance(horizontal, np.ndarray)
    np.testing.assert_array_equal(horizontal, [(0, 0), (50, 0), (50, 50), (100, 50)])
    np.testing.assert_array_equal(
        gf.route_spine((0, 0, 90.0), (100, 50, 270.0)),
        [(0, 0), (0, 25), (100, 25), (100, 50)],
    )
    # A free route — a diagonal between its own waypoints — is left as authored.
    np.testing.assert_array_equal(
        gf.route_spine(
            (0, 0, 0.0),
            (100, 100, 180.0),
            np.asarray([(20, 20), (40, 60)], dtype=np.float32),
        ),
        [(0, 0), (20, 20), (40, 60), (100, 100)],
    )


def test_qr_matrix_is_a_boolean_array() -> None:
    matrix = gf.qr_matrix("gdsf")
    assert isinstance(matrix, np.ndarray)
    assert matrix.ndim == 2
    assert matrix.dtype == np.bool_


def test_route_materializes_between_ports() -> None:
    """`gdsfactory.route` materializes a spine planned between two anchors."""
    store = os.path.join(tempfile.mkdtemp(), "route-helper.gdsf")
    gf.open_store(store)
    config = _bends_and_straights_config(demo_straight, quarter, 0.5)
    component = gf.Component("routed")
    # A Z between the two diagonal ports: a straight run on each side, a bend at
    # each interior corner, and the spacers between, as five references over
    # three cells.
    profile = gf.rect((1, 0), 0.5)
    spine = gf.route_spine((0, 0, 0.0), (2.0, 2.0, 180.0))
    gf.route(component, gf.Spine(spine, profile, profile), config)
    assert len(component.dependency_keys()) == 5
    assert len(set(component.dependency_keys())) == 3


def test_route_manhattan_matches_kfactory() -> None:
    """`gdsfactory.routing.route_manhattan` is kfactory's backbone (golden)."""
    store = os.path.join(tempfile.mkdtemp(), "router.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    # A loop mirror: two east-facing ports a little apart. This is exactly the
    # backbone gdsfactory's `route_single` computes for `loop_mirror`.
    spine = routing.route_manhattan((15.5, -0.625, 0.0), (15.5, 0.625, 0.0), 10.0)
    assert isinstance(spine, np.ndarray)
    assert spine.dtype == np.float64
    np.testing.assert_array_equal(
        spine,
        [
            (15.5, -0.625),
            (25.5, -0.625),
            (25.5, -20.625),
            (45.5, -20.625),
            (45.5, 0.625),
            (15.5, 0.625),
        ],
    )


def test_rust_point_boundary_accepts_and_returns_numpy() -> None:
    """Rust geometry calls consume array-likes and return `(N, 2)` arrays."""
    component = gf.Component("numpy-points")
    points = np.asarray([(0, 0), (5, 0), (5, 5)], dtype=np.float32)
    component.add_polygon(points, (1, 0))
    component.add_path((2, 0), 0.5, points)
    gf.extrude(component, gf.rect((3, 0), 0.5), points)

    simplified = gf.simplify([(0, 0), (1, 0.01), (2, 0)], 0.1)
    assert isinstance(simplified, np.ndarray)
    assert simplified.dtype == np.float64
    np.testing.assert_array_equal(simplified, [(0, 0), (2, 0)])


def test_route_single_places_through_the_materializer() -> None:
    """`gdsfactory.routing.route_single` derives the spine and materializes it."""
    store = os.path.join(tempfile.mkdtemp(), "single.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = gf.Component("routed")
    routing.route_single(
        component,
        (0, 0, 0.0),
        (2.0, 2.0, 180.0),
        bend=quarter,
        straight=demo_straight,
        radius=0.5,
    )
    # Three straight runs (two the same length) and two mirrored bends: four
    # references, two distinct cells.
    assert len(component.dependency_keys()) == 4
    assert len(set(component.dependency_keys())) == 2


def test_route_bundle_returns_spines() -> None:
    """Each spine in a ragged route bundle is its own point array."""
    store = os.path.join(tempfile.mkdtemp(), "bundle-arrays.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = gf.Component("bundle")
    spines = routing.route_bundle(
        component,
        [(0, 0, 0.0), (0, 5, 0.0)],
        [(20, 0, 180.0), (20, 5, 180.0)],
        bend=quarter,
        straight=demo_straight,
        radius=0.5,
        separation=1.0,
    )
    assert len(spines) == 2
    assert all(
        isinstance(spine.spine, gf.Spine) and spine.points.shape[1] == 2
        for spine in spines
    )


@gf.cell
def _fiber_straight(length: "float" = 10.0) -> gf.Component:
    """A straight whose ports carry `demo_strip()`, for the fiber-array test."""
    component = gf.Component("_fiber_straight")
    component.add_rectangle((1, 0), 0, -0.25, length, 0.25)
    xs = demo_strip()
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", length, 0, 0, xs)
    return component


@gf.cell
def _grating_coupler_te() -> gf.Component:
    """A placeholder grating coupler: a west input and a south fiber port."""
    component = gf.Component("_grating_coupler_te")
    component.add_rectangle((1, 0), -0.5, -20.0, 0.5, 0.0)
    xs = demo_strip()
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", 0, -20.0, 270, xs)
    return component


@gf.cell
def _fanout_mmi() -> gf.Component:
    """A 2x2 with a west and an east pair of ports."""
    component = gf.Component("_fanout_mmi")
    component.add_rectangle((1, 0), 0, -0.5, 1.0, 0.5)
    xs = gf.CrossSection("box", [((1, 0), -0.25, 0.25)])
    component.add_port("o1", 0, -0.25, 180, xs)
    component.add_port("o2", 0, 0.25, 180, xs)
    component.add_port("o3", 1.0, 0.25, 0, xs)
    component.add_port("o4", 1.0, -0.25, 0, xs)
    return component


def test_route_single_electrical_adds_no_ports() -> None:
    """A metal route draws its polygon but adds no ports to the component."""
    store = os.path.join(tempfile.mkdtemp(), "electrical.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = gf.Component("routed")
    component.add_port("o1", 0, 0, 180, gf.rect((41, 0), 10.0))
    routing.route_single_electrical(
        component, (0, 0, 0.0), (50, 0, 180.0), layer=(41, 0), width=10.0
    )
    assert [port.name for port in component.ports] == ["o1"]
    assert component.element_count() == 1


def test_fanout2x2_places_sbends() -> None:
    """`gdsfactory.routing.fanout2x2` fans a 2x2 out with four S-bends."""
    store = os.path.join(tempfile.mkdtemp(), "fanout.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = routing.fanout2x2(component=_fanout_mmi, port_spacing=20.0)
    assert sorted(port.name for port in component.ports) == ["o1", "o2", "o3", "o4"]
    # The four S-bends and the fanout cell.
    assert len(component.dependency_keys()) >= 4


def test_route_ports_to_side_fans_to_north() -> None:
    """`gdsfactory.routing.route_ports_to_side` routes every port to one side."""
    store = os.path.join(tempfile.mkdtemp(), "side.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = gf.Component("routed")
    ref = component << _fanout_mmi()
    routes, ports = routing.route_ports_to_side(
        component,
        gf.CrossSection("box", [((1, 0), -0.25, 0.25)]),
        ports=list(ref.ports),
        side="north",
    )
    assert len(routes) == 4
    assert isinstance(ports, np.ndarray)
    assert ports.shape == (4, 3)
    assert all(angle == 90 for _, _, angle in ports)
    assert len(component.dependency_keys()) >= 4


def test_route_single_electrical_matches_route_smart() -> None:
    """`route_single_electrical` is kfactory's `route_smart` backbone (golden)."""
    store = os.path.join(tempfile.mkdtemp(), "electrical-smart.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = gf.Component("routed")
    # The backbone kfactory's `route_smart` computes for one metal pair (a
    # `greek_cross_with_pads` route).
    spine = routing.route_single_electrical(
        component,
        (249.0, 0.0, 180.0),
        (50.0, -50.0, 90.0),
        layer=(41, 0),
        width=11.0,
        start_straight_length=5.0,
        end_straight_length=5.0,
    )
    np.testing.assert_array_equal(spine, [(249.0, 0.0), (50.0, 0.0), (50.0, -50.0)])


def test_add_fiber_array_routes_to_gratings() -> None:
    """`gdsfactory.routing.add_fiber_array` places gratings and routes the ports to them."""
    store = os.path.join(tempfile.mkdtemp(), "fiber.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    xs = demo_strip()
    component = routing.add_fiber_array(
        component=_fiber_straight(),
        grating_coupler=_grating_coupler_te(),
        cross_section=xs,
        with_loopback=False,
    )
    assert sorted(port.name for port in component.ports) == ["o1", "o2"]
    assert len(component.dependency_keys()) >= 2


def test_add_fiber_single_routes_both_ways() -> None:
    """`gdsfactory.routing.add_fiber_single` places a grating coupler at each side."""
    store = os.path.join(tempfile.mkdtemp(), "single_fiber.gdsf")
    gf.open_store(store)
    from gdsfactory import routing

    component = routing.add_fiber_single(
        component=_fiber_straight(),
        grating_coupler=_grating_coupler_te(),
        cross_section=demo_strip(),
        with_loopback=False,
    )
    assert sorted(port.name for port in component.ports) == ["o1", "o2"]
    assert len(component.dependency_keys()) >= 3


def test_materializer_declaration() -> None:
    """`@gdsfactory.materializer` declares a factory; a **call** stages its routing
    config (a declaration realizes nothing at import).

    """
    store = os.path.join(tempfile.mkdtemp(), "mat.gdsf")
    gf.open_store(store)

    @gf.materializer(name="route.polygons")
    def polygons(
        c: "gf.Component", spines: "list[gf.Spine]", width: "float" = 0.5
    ) -> None:
        for spine in spines:
            gf.extrude(c, spine.start.cross_section, spine.points)

    polygons.configure()
    configs = dict(gf._store().materializers())
    assert "route.polygons" in configs
    assert configs["route.polygons"]["kind"]["function"]["name"] == "route.polygons"
    assert "applies_to" not in configs["route.polygons"]


def test_a_materializer_factory_is_parameterized() -> None:
    """`@gdsfactory.materializer` mirrors `@gdsfactory.xsection`: the factory takes
    arguments, `applies_to` is declared on the definition, and a call is a
    realization carrying a reference."""
    store = os.path.join(tempfile.mkdtemp(), "mat_param.gdsf")
    gf.open_store(store)

    @gf.materializer(name="route.parameterized")
    def parameterized(
        c: "gf.Component", spines: "list[gf.Spine]", width: "float" = 0.5
    ) -> None:
        for spine in spines:
            gf.extrude(c, spine.start.cross_section, spine.points)

    # A call at the defaults realizes the config the declared `applies_to` is
    # injected into (a declaration realizes nothing at import).
    parameterized.configure()
    configs = dict(gf._store().materializers())
    assert "route.parameterized" in configs
    assert "applies_to" not in configs["route.parameterized"]

    # A call at another width is its own realization, with a reference that
    # names the factory and its arguments.
    wide = parameterized.configure(width=1.0)
    assert isinstance(wide, gf.ConfiguredMaterializer)
    assert wide.reference == {
        "kind": "materializer",
        "definition": "route.parameterized",
        "params": {"width": 1.0},
    }
    assert wide.revision == parameterized.code_hash


def test_a_declared_factory_requires_defaults() -> None:
    """A cross-section or materializer factory must be callable with no
    arguments: its default realization is listed and selected before any call."""
    import pytest

    store = os.path.join(tempfile.mkdtemp(), "defaults.gdsf")
    gf.open_store(store)

    with pytest.raises(TypeError, match="no default"):

        @gf.xsection
        def xs_without_defaults(width: "float") -> gf.CrossSection:
            return gf.CrossSection("bad", [((1, 0), -width / 2, width / 2)])

    with pytest.raises(TypeError, match="no default"):

        @gf.materializer
        def mat_without_defaults(
            c: "gf.Component", spines: "list[gf.Spine]", width: "float"
        ) -> None:
            pass


def test_a_materializer_accepts_realized_components() -> None:
    """A `BendsAndStraights` built from realized `components.*` (the template's
    shape) carries their references, so the factory stages and declares.

    `_named_reference` used to assume a `@cell` wrapper's `.cell_name` string;
    a realized `Component`'s is a method, which staged a garbage definition."""
    store = os.path.join(tempfile.mkdtemp(), "component_ref.gdsf")
    gf.open_store(store)

    @gf.materializer(name="e2e.component_ref")
    def component_ref(
        c: "gf.Component", spines: "list[gf.Spine]", radius: "float" = 10.0
    ) -> None:
        for spine in spines:
            c << gf.components.bend_euler(
                radius=radius, cross_section=spine.start.cross_section
            )

    component_ref.configure()
    config = dict(gf._store().materializers())["e2e.component_ref"]
    assert config["kind"]["function"]["name"] == "e2e.component_ref"


def test_a_polygons_materializer_keeps_its_own_profile_first() -> None:
    """A `Polygons`'s own profile — the swept one — stays first in
    `applies_to`, with the declared specs added for matching, so a parametrized
    profile is what the materializer sweeps and previews."""
    store = os.path.join(tempfile.mkdtemp(), "mat_profile.gdsf")
    gf.open_store(store)

    @gf.materializer(name="e2e.wide", domain="optical")
    def wide(
        c: "gf.Component", spines: "list[gf.Spine]", width: "float" = 10.0
    ) -> None:
        for spine in spines:
            gf.extrude(c, spine.start.cross_section, spine.points)

    wide.configure()
    config = dict(gf._store().materializers())["e2e.wide"]
    assert "applies_to" not in config, "applies_to is retired"
    assert config["domain"] == "optical"


def test_materialize_routes() -> None:
    """`gdsfactory.materialize_routes` returns each route's cells, placed in its host.

    A route materializes **inside** the component that hosts it, so the batch returns `(cell, (x, y, angle, mirror))`
    placements rather than one cell per route. A **polygon** route places no
    cells at all: the composer draws its spine itself.
    """
    store = os.path.join(tempfile.mkdtemp(), "batch.gdsf")
    gf.open_store(store)

    config = {
        "applies_to": [],
        "kind": {"polygons": {}},
        "domain": None,
        "handles_junctions": True,
    }
    reference = gf._cross_section_reference(gf.rect((1, 0), 0.5))
    route: _RouteSpec = {
        "name": "route.a",
        "config": config,
        "points": [[0, 0], [2.0, 0]],
        "from": reference,
        "to": reference,
    }
    placed = gf.materialize_routes([route])
    assert placed["route.a"] == [], "a polygon route places no cells"


def test_materialize_routes_keeps_a_materializers_own_polygons() -> None:
    """A declared materializer that sweeps polygons into the route (an
    electrical metal route) rather than placing cells still returns geometry:
    its own shapes come back as one stored cell placed at the origin, which
    the store resolves. Before, the batch dropped them and a host failed the
    route with "materialization produced no geometry"."""
    store = os.path.join(tempfile.mkdtemp(), "own_polygons.gdsf")
    gf.open_store(store)

    @gf.materializer(name="test_gdsf.swept_metal", domain="electrical")
    def swept_metal(c: "gf.Component", spines: "list[gf.Spine]") -> None:
        for spine in spines:
            gf.extrude(c, spine.start.cross_section, spine.points)

    swept_metal.configure()
    config = dict(gf._store().materializers())["test_gdsf.swept_metal"]
    reference = gf._cross_section_reference(gf.rect((49, 0), 10.0))
    route: _RouteSpec = {
        "name": "route.metal",
        "config": config,
        "points": [[0, 0], [0, 100.0], [50.0, 100.0]],
        "from": reference,
        "to": reference,
    }
    placed = gf.materialize_routes([route])["route.metal"]
    assert len(placed) == 1, placed
    cell, transform = placed[0]
    assert transform == (0.0, 0.0, 0.0, False)
    gf._flush()
    shapes = gf._store().load_component(cell)
    assert shapes is not None, f"{cell} is not in the store"
    assert shapes.polygons((49, 0)), "the swept metal is in the stored cell"


def test_cli_materialize_routes() -> None:
    """`gdsf materialize-routes` builds several routes into the store in one call."""
    import json
    import subprocess
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "rt_mod.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                @gdsfactory.xsection
                def strip(width=0.5):
                    return gdsfactory.CrossSection("strip", [((1, 0), -width / 2, width / 2)])

                @gdsfactory.cell
                def straight(length=1.0, xs=strip(width=0.5)):
                    c = gdsfactory.Component("straight")
                    gdsfactory.extrude(c, xs, [(0, 0), (length, 0)])
                    return c

                @gdsfactory.cell
                def bend(radius=0.5, xs=strip(width=0.5)):
                    c = gdsfactory.Component("bend")
                    c.add_rectangle((1, 0), 0, 0, radius, radius)
                    c.add_port("o1", 0, 0, 180, xs)
                    c.add_port("o2", radius, radius, 90, xs)
                    return c
                """
            )
        )
    store = os.path.join(root, "rt.gdsf")
    config = {
        "applies_to": [
            {
                "kind": "cross_section",
                "definition": "rt_mod.strip",
                "params": {"width": 0.5},
            }
        ],
        "kind": {
            "function": {
                "name": "gdsf.builtin.bends_and_straights",
                "params": json.dumps(
                    {
                        "straight": json.dumps(
                            {
                                "kind": "cell",
                                "definition": "rt_mod.straight",
                                "params": {},
                            }
                        ),
                        "bend": json.dumps(
                            {"kind": "cell", "definition": "rt_mod.bend", "params": {}}
                        ),
                        "radius": 0.5,
                    }
                ),
            }
        },
    }
    end = config["applies_to"][0]
    routes = [
        {
            "name": "route.r1",
            "config": config,
            "points": [[0, 0], [2.0, 0], [2.0, 2.0]],
            "from": end,
            "to": end,
        },
        {
            "name": "route.r2",
            "config": config,
            "points": [[0, 0], [4.0, 0]],
            "from": end,
            "to": end,
        },
    ]
    result = subprocess.run(
        _cli_command("materialize-routes", root, store, json.dumps(routes)),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    names = json.loads(result.stdout)
    assert set(names) == {"route.r1", "route.r2"}
    for key in ("route.r1", "route.r2"):
        assert names[key], "a route places its cells in the host"
        for cell, _ in names[key]:
            assert gf.Session(store).load_component(cell) is not None
    # Materializing the batch again (a host re-materializes on every circuit
    # realize) writes the same cells again: no replacement, no error.
    again = subprocess.run(result.args, capture_output=True, text=True)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout) == names
    session = gf.Session(store)
    assert session.load_component(names["route.r1"][0][0]) is not None
    assert session.load_component(names["route.r2"][0][0]) is not None


@gf.cell
def demo_taper(length: "float" = 0.5, width: "float" = 0.5) -> gf.Component:
    """A short transition segment (for routing tests)."""
    component = gf.Component("demo_taper")
    component.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
    xs = gf.CrossSection("box", [((1, 0), -width / 2, width / 2)])
    component.add_port("o1", 0, 0, 180, xs)
    component.add_port("o2", length, 0, 0, xs)
    return component


def test_materialize_transition() -> None:
    """A route whose ends differ places the transition at the spine's midpoint."""
    store = os.path.join(tempfile.mkdtemp(), "trans.gdsf")
    gf.open_store(store)

    config = _bends_and_straights_config(
        demo_straight, quarter, 0.5, transition=demo_taper
    )
    wide = gf.CrossSection("wide", [((1, 0), -1.0, 1.0)])
    narrow = gf.CrossSection("narrow", [((1, 0), -0.25, 0.25)])

    component = gf.Component("routed")
    gf._materialize_config(component, config, [(0, 0), (4.0, 0)], from_=wide, to=narrow)
    # A straight run, the transition, and a second straight run.
    assert len(component.dependency_keys()) == 3

    # A cornered spine with a profile change is refused for now.
    try:
        gf._materialize_config(
            component, config, [(0, 0), (2.0, 0), (2.0, 2.0)], from_=wide, to=narrow
        )
    except ValueError as error:
        assert "straight spine" in str(error), error
    else:
        raise AssertionError("expected a straight-spine error")


def test_a_store_hit_leaves_the_store_consistent() -> None:
    """A store hit is a lookup: it writes nothing and leaves the store as it
    was."""
    store = os.path.join(tempfile.mkdtemp(), "hit.gdsf")
    gf.open_store(store)

    @gf.cell
    def thing(length: "float" = 10) -> gf.Component:
        component = gf.Component("thing")
        component.add_rectangle((1, 0), 0, 0, length, 10)
        return component

    first = thing(length=10)
    assert gf._store().realization_count(thing.cell_name) == 1
    assert gf._store().verify() == []

    # Call again: the store serves the cell (every call resolves through the
    # store), writing nothing.
    before = gf.revision()
    served = thing(length=10)
    assert gf.revision() == before
    assert served.key == first.key
    assert gf._store().realization_count(thing.cell_name) == 1
    assert gf._store().verify() == [], "a cache hit must leave the store consistent"


def test_a_build_block_publishes_once() -> None:
    """Everything built inside `gdsfactory.build()`, and the declarations before it,
    is written in one transaction when the block ends."""
    store = os.path.join(tempfile.mkdtemp(), "block.gdsf")
    gf.open_store(store)

    @gf.cell
    def block_a(n: "int" = 1) -> gf.Component:
        component = gf.Component("block_a")
        component.add_rectangle((1, 0), 0, 0, n, 1)
        return component

    @gf.cell
    def block_b(n: "int" = 1) -> gf.Component:
        component = gf.Component("block_b")
        component.add_ref(block_a(n=n), 0, 0)
        return component

    before = gf.revision()
    with gf.build():
        block_a()
        block_b(n=2)
        block_b(n=3)
        assert gf.revision() == before, "nothing is written inside the block"
    assert gf.revision() == before + 1
    assert gf._store().realization_count(block_a.cell_name) == 3
    assert gf._store().verify() == []


def test_a_declaration_is_written_when_the_process_exits() -> None:
    """A process that only declares still records its factories, once, at exit."""
    import subprocess
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "declared_mod.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                @gdsfactory.cell
                def only_declared(n=1):
                    return gdsfactory.Component("only_declared")
                """
            )
        )
    store = os.path.join(root, "declared.gdsf")
    script = f"import sys, gdsfactory; gdsfactory.open_store({store!r}); sys.path.insert(0, {root!r}); import declared_mod"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    gf.open_store(store)
    assert gf.definition("declared_mod.only_declared") is not None


def test_the_fingerprint_matches_the_scanner() -> None:
    """The SDK's fingerprint of the golden fixture is the scanner's
    (`crates/gdsf-scan/tests/fingerprint.rs`)."""
    root = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "crates",
        "gdsf-scan",
        "tests",
        "fixtures",
        "fingerprint",
    )
    root = os.path.abspath(root)
    assert (
        gf._fingerprint(os.path.join(root, "fp", "cells.py"))
        == 17_091_483_018_092_108_343
    )
    assert (
        gf._fingerprint(os.path.join(root, "fp", "helpers.py"))
        == 14_286_114_926_550_479_645
    )
    assert (
        gf._fingerprint(os.path.join(root, "fp", "dotted.py"))
        == 14_645_520_337_210_194_038
    )


def test_editing_a_helper_module_rebuilds_its_importers() -> None:
    """A factory's fingerprint covers the project modules its module imports:
    editing a helper constant rebuilds the cells that import it, and nothing
    else."""
    import json
    import subprocess

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "helped"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "helpers_mod.py"), "w") as handle:
        handle.write("WIDTH = 1\n")
    with open(os.path.join(root, "user_mod.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nfrom helpers_mod import WIDTH\n\n"
            "@gdsfactory.cell\ndef user(n=1):\n    c = gdsfactory.Component('user')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, WIDTH)\n    return c\n"
        )
    with open(os.path.join(root, "other_mod.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.cell\ndef other(n=1):\n    c = gdsfactory.Component('other')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, 1)\n    return c\n"
        )
    store = os.path.join(root, "helped.gdsf")

    def realize(name: str) -> str:
        result = subprocess.run(
            _cli_command("realize", root, store, name, json.dumps({"n": 2})),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    user, other = realize("user_mod.user"), realize("other_mod.other")
    with open(os.path.join(root, "helpers_mod.py"), "w") as handle:
        handle.write("WIDTH = 2\n")
    assert realize("user_mod.user") != user, "the importer is rebuilt"
    assert realize("other_mod.other") == other, "an unrelated module is not"


def test_builtin_component_fingerprints_cover_their_routing_modules() -> None:
    """Every built-in component that calls a `routing.<name>` symbol has the
    module defining that symbol in its fingerprint closure, so editing the
    routing code rebuilds the component."""
    import ast
    import sys

    component_functions = Path(gf.__file__).parent / "component_functions"
    checked = 0
    for path in sorted(component_functions.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        used = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "routing"
        }
        if not used:
            continue
        checked += 1
        gf._fingerprint(os.path.abspath(path))
        closure = {
            os.path.realpath(name)
            for name, _ in (gf._gdsf.closure_digests(os.path.abspath(path)) or [])
        }
        for name in sorted(used):
            target = getattr(gf.routing, name)
            module = sys.modules[target.__module__]
            assert module.__file__ is not None
            assert os.path.realpath(module.__file__) in closure, (
                f"{path.relative_to(component_functions)} calls routing.{name} "
                f"from {target.__module__}, which its fingerprint does not include"
            )
    assert checked >= 14


def test_concurrent_processes_share_a_store() -> None:
    """Several processes building overlapping trees into one store at once
    publish side by side: the store stays consistent and they agree on every
    key."""
    import json
    import subprocess
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "shared"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "shared_mod.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                @gdsfactory.cell
                def leaf(n=1):
                    c = gdsfactory.Component("leaf")
                    c.add_rectangle((1, 0), 0, 0, n, 1)
                    return c

                @gdsfactory.cell
                def row(n=1, count=8):
                    c = gdsfactory.Component("row")
                    for index in range(count):
                        c.add_ref(leaf(n=n + index % 3), 10 * index, 0)
                    return c

                @gdsfactory.cell
                def grid(n=1):
                    c = gdsfactory.Component("grid")
                    for index in range(4):
                        c.add_ref(row(n=n, count=4 + index), 0, 10 * index)
                    return c
                """
            )
        )
    store = os.path.join(root, "shared.gdsf")
    calls = [("shared_mod.grid", {"n": n % 3}) for n in range(8)]
    processes = [
        subprocess.Popen(
            _cli_command("realize", root, store, name, json.dumps(params)),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name, params in calls
    ]
    names = []
    for process in processes:
        out, err = process.communicate(timeout=120)
        assert process.returncode == 0, err
        names.append(out.strip())
    for (_, params), name in zip(calls, names):
        assert name == names[params["n"]], "every process agrees on the key of one call"
    gf.open_store(store)
    assert gf._store().verify() == []
    assert gf._store().realization_count("shared_mod.grid") == 3


def test_cli_cleanup_removes_what_no_current_result_reaches() -> None:
    """`gdsf cleanup` drops the artifacts of superseded code and keeps the
    current ones."""
    import json
    import subprocess

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "kept"\nversion = "0.0.0"\n')
    module = os.path.join(root, "kept_mod.py")
    store = os.path.join(root, "kept.gdsf")

    def realize(width: float) -> str:
        with open(module, "w") as handle:
            handle.write(
                "import gdsfactory\n\n@gdsfactory.cell\ndef kept(n=1):\n    c = gdsfactory.Component('kept')\n"
                f"    c.add_rectangle((1, 0), 0, 0, n, {width})\n    return c\n"
            )
        result = subprocess.run(
            _cli_command("realize", root, store, "kept_mod.kept", json.dumps({"n": 2})),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    old = realize(1)
    new = realize(2)
    result = subprocess.run(
        _cli_command("cleanup", store), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip()
        == "removed 1 artifact(s), 0 route cell(s) and 1 revision(s)"
    )
    gf.open_store(store)
    assert gf._store().load_component(old) is None
    assert gf._store().load_component(new) is not None
    assert gf._store().verify() == []


def test_write_gds_inside_a_build_sees_the_staged_cells() -> None:
    """Inside `gdsfactory.build()` nothing is published yet, but the process reads its
    own staged cells, so writing GDS there is complete."""
    store = os.path.join(tempfile.mkdtemp(), "staged.gdsf")
    gf.open_store(store)

    @gf.cell
    def staged_leaf(n: "int" = 1) -> gf.Component:
        component = gf.Component("staged_leaf")
        component.add_rectangle((1, 0), 0, 0, n, 1)
        return component

    @gf.cell
    def staged_top(n: "int" = 1) -> gf.Component:
        component = gf.Component("staged_top")
        component.add_ref(staged_leaf(n=n), 0, 0)
        return component

    out = os.path.join(tempfile.mkdtemp(), "staged.gds")
    with gf.build():
        top = staged_top(n=2)
        gf.write_gds([top], out, parameterized_names=False)
    names = {component.cell_name() for component in gf.read_gds(out)}
    assert names == {top.cell_name(), staged_leaf(n=2).cell_name()}


def test_write_gds_parameterizes_names(tmp_path: pathlib.Path) -> None:
    """`write_gds` names a realization after its factory and parameters."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    gf.open_store(str(root / "store.gdsf"))

    @gf.cell
    def named(length: "float" = 10.0) -> gf.Component:
        component = gf.Component("named")
        component.add_rectangle((1, 0), 0, -0.25, length, 0.25)
        return component

    component = named(length=20.0)
    out = tmp_path / "named.gds"

    # Default: project-prefixed, parameterized names.
    gf.write_gds([component], str(out))
    names = {read.cell_name() for read in gf.read_gds(str(out))}
    assert "demo.named_L20" in names, names

    # The prefix is optional.
    gf.write_gds([component], str(out), project_prefix=False)
    names = {read.cell_name() for read in gf.read_gds(str(out))}
    assert "named_L20" in names, names

    # And so is the whole scheme: the content-addressed name is the opt-out.
    gf.write_gds([component], str(out), parameterized_names=False)
    names = {read.cell_name() for read in gf.read_gds(str(out))}
    assert component.cell_name() in names, names


def test_a_lazily_imported_child_is_observed_not_rebuilt() -> None:
    """A body that imports its child's module lazily: a new process has not
    declared the child yet, but observes its revision from the source file,
    so the stored result is a hit."""
    import importlib
    import json
    import subprocess
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "lazy"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "lazy_child.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.cell\ndef child(n=1):\n    c = gdsfactory.Component('child')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, 1)\n    return c\n"
        )
    with open(os.path.join(root, "lazy_parent.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                evaluations = 0

                @gdsfactory.cell
                def parent(n=1):
                    global evaluations
                    evaluations += 1
                    from lazy_child import child

                    c = gdsfactory.Component("parent")
                    c.add_ref(child(n=n), 0, 0)
                    return c
                """
            )
        )
    store = os.path.join(root, "lazy.gdsf")
    result = subprocess.run(
        _cli_command(
            "realize", root, store, "lazy_parent.parent", json.dumps({"n": 2})
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    sys.path.insert(0, root)
    try:
        gf.open_store(store)
        module = importlib.import_module("lazy_parent")
        assert "lazy_child" not in sys.modules
        again = module.parent(n=2)
        assert again.cell_name() == result.stdout.strip()
        assert module.evaluations == 0, "the stored result was a hit"
    finally:
        sys.path.remove(root)


def test_a_function_object_from_before_a_reload_is_refused() -> None:
    """A wrapper held across a reload of its module would run old code against
    the new module globals, which no revision describes: calling it is an
    error, never a lookup or a publish."""
    import importlib
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "held"\nversion = "0.0.0"\n')
    module = os.path.join(root, "held_mod.py")
    source = (
        "import gdsfactory\n\n@gdsfactory.cell\ndef wire(n=1):\n    c = gdsfactory.Component('wire')\n"
        "    c.add_rectangle((1, 0), 0, 0, n, WIDTH)\n    return c\n"
    )
    with open(module, "w") as handle:
        handle.write("WIDTH = 1\n" + source)
    gf.open_store(os.path.join(root, "held.gdsf"))
    sys.path.insert(0, root)
    try:
        held = importlib.import_module("held_mod")
        old = held.wire
        time.sleep(0.01)
        with open(module, "w") as handle:
            handle.write("WIDTH = 42\n" + source)
        importlib.reload(held)
        before = gf.revision()
        try:
            old(n=3)
        except RuntimeError as error:
            assert "reloaded" in str(error)
        else:
            raise AssertionError("a pre-reload wrapper must be refused")
        assert gf.revision() == before, "nothing was published"
        assert held.wire(n=3).key
        assert gf._store().verify() == []
    finally:
        sys.path.remove(root)


def test_a_closure_over_an_unfingerprintable_value_is_refused() -> None:
    """A captured value whose `repr` is not a deterministic identity cannot be
    part of a fingerprint."""

    class Settings:
        width = 1

    settings = Settings()
    try:

        @gf.cell
        def configured(n: "int" = 1) -> gf.Component:
            c = gf.Component("configured")
            c.add_rectangle((1, 0), 0, 0, n, settings.width)
            return c

    except TypeError as error:
        assert "settings" in str(error)
    else:
        raise AssertionError("an object closure must be refused")


def test_without_a_pyproject_imports_resolve_from_the_project_directory() -> None:
    """A package project with no `pyproject.toml`, importing a sibling module
    by its top-level name, still tracks it."""
    root = tempfile.mkdtemp()
    project = os.path.join(root, "proj")
    os.makedirs(project)
    with open(os.path.join(project, "__init__.py"), "w") as handle:
        handle.write("")
    with open(os.path.join(project, "helpers.py"), "w") as handle:
        handle.write("W = 1\n")
    cells = os.path.join(project, "cells.py")
    with open(cells, "w") as handle:
        handle.write("from helpers import W\nX = W\n")
    before = gf._fingerprint(cells)
    with open(os.path.join(project, "helpers.py"), "w") as handle:
        handle.write("W = 22\n")
    gf._forget_fingerprints()
    assert gf._fingerprint(cells) != before


def test_a_bom_does_not_hide_a_modules_imports() -> None:
    """A module saved with a UTF-8 byte-order mark still names its imports."""
    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "bom"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "helpers.py"), "w") as handle:
        handle.write("WIDTH = 1\n")
    cells = os.path.join(root, "cells.py")
    with open(cells, "wb") as handle:
        handle.write(b"\xef\xbb\xbffrom helpers import WIDTH\nX = WIDTH\n")
    before = gf._fingerprint(cells)
    with open(os.path.join(root, "helpers.py"), "w") as handle:
        handle.write("WIDTH = 2\n")
    gf._forget_fingerprints()
    assert gf._fingerprint(cells) != before


def test_closures_over_different_values_are_different_revisions() -> None:
    """Two factories made by one function, closing over different values, do
    not share results."""
    gf.open_store(os.path.join(tempfile.mkdtemp(), "closure.gdsf"))

    def make(width: float) -> _LocalCell:
        @gf.cell
        def made(n: "int" = 1) -> gf.Component:
            c = gf.Component("made")
            c.add_rectangle((1, 0), 0, 0, n, width)
            return c

        return made

    narrow, wide = make(1), make(2)
    assert narrow.code_hash != wide.code_hash
    assert narrow(n=2).key != wide(n=2).key
    assert make(1).code_hash == narrow.code_hash, "the same value is the same revision"


def test_an_int_and_a_float_name_the_same_call() -> None:
    """`10` for a float parameter is `10.0`."""
    gf.open_store(os.path.join(tempfile.mkdtemp(), "numbers.gdsf"))

    @gf.cell
    def numbered(length: "float" = 1.0) -> gf.Component:
        c = gf.Component("numbered")
        c.add_rectangle((1, 0), 0, 0, length, 1)
        return c

    assert numbered(length=10).key == numbered(length=10.0).key
    assert gf._store().realization_count(numbered.cell_name) == 1


def test_a_new_module_shadowing_an_import_moves_the_fingerprint() -> None:
    """The per-process cache notices a module appearing where an import used to
    resolve elsewhere: a new package `helpers/` shadows `helpers.py`.

    Windows reads the watched directory's entries rather than trusting its
    lazily-updated modification time, so the cache still notices the new
    package.

    """
    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "shadow"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "helpers.py"), "w") as handle:
        handle.write("W = 1\n")
    cells = os.path.join(root, "cells.py")
    with open(cells, "w") as handle:
        handle.write("from helpers import W\nX = W\n")
    before = gf._fingerprint(cells)
    # Let the directory's time leave the tick the first fingerprint read it in:
    # off Windows the stamp is trusted, and Linux stamps in coarse ticks.
    time.sleep(0.05)
    os.makedirs(os.path.join(root, "helpers"))
    with open(os.path.join(root, "helpers", "__init__.py"), "w") as handle:
        handle.write("W = 2\n")
    assert gf._fingerprint(cells) != before, "no cache reset needed"


def test_an_observation_is_withdrawn_when_its_source_changes() -> None:
    """A revision observed from a file stops vouching for stored results once
    the file changes, in the same process."""
    import importlib
    import json
    import subprocess
    import sys
    import textwrap
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "watch"\nversion = "0.0.0"\n')
    child = os.path.join(root, "watch_child.py")
    with open(child, "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.cell\ndef child(n=1):\n    c = gdsfactory.Component('child')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, 1)\n    return c\n"
        )
    with open(os.path.join(root, "watch_parent.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import importlib

                import gdsfactory

                evaluations = 0

                @gdsfactory.cell
                def parent(n=1):
                    global evaluations
                    evaluations += 1
                    # Loaded by name, not imported: outside parent's closure,
                    # so only the observation vouches for the child.
                    child = importlib.import_module("watch_child").child

                    c = gdsfactory.Component("parent")
                    c.add_ref(child(n=n), 0, 0)
                    return c
                """
            )
        )
    store = os.path.join(root, "watch.gdsf")
    result = subprocess.run(
        _cli_command(
            "realize", root, store, "watch_parent.parent", json.dumps({"n": 2})
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    sys.path.insert(0, root)
    try:
        gf.open_store(store)
        module = importlib.import_module("watch_parent")
        module.parent(n=2)
        assert module.evaluations == 0, "observed: a hit"
        time.sleep(0.01)
        with open(child, "a") as handle:
            handle.write("# edited\n")
        module.parent(n=3 - 1)
        assert module.evaluations == 1, "the edited child's observation was withdrawn"
    finally:
        sys.path.remove(root)


def test_threads_build_separately() -> None:
    """Factory calls on several threads are separate builds: each result
    consumes exactly its own children."""
    import threading
    import time

    gf.open_store(os.path.join(tempfile.mkdtemp(), "threads.gdsf"))

    @gf.cell
    def strand(n: "int" = 1) -> gf.Component:
        time.sleep(0.001)
        c = gf.Component("strand")
        c.add_rectangle((1, 0), 0, 0, n, 1)
        return c

    @gf.cell
    def rope(n: "int" = 1) -> gf.Component:
        c = gf.Component("rope")
        for index in range(3):
            time.sleep(0.001)
            c.add_ref(strand(n=n * 10 + index), 0, 2 * index)
        return c

    results = {}

    def work(n: int) -> None:
        results[n] = rope(n=n)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(1, 5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for n, top in results.items():
        _, _, consumed, _ = gf._store().artifact(top.key)
        expected = sorted(strand(n=n * 10 + index).key for index in range(3))
        assert sorted(consumed) == expected, n
    assert gf._store().verify() == []


def test_a_long_lived_interpreter_realizes_the_edited_code() -> None:
    """`gdsf realize` run twice in one interpreter (as under Pyodide) uses the
    edited file the second time."""
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "pyo"\nversion = "0.0.0"\n')
    module = os.path.join(root, "pyo_mod.py")

    def write(width: float) -> None:
        with open(module, "w") as handle:
            handle.write(
                "import gdsfactory\n\n@gdsfactory.cell\ndef wire(n=1):\n    c = gdsfactory.Component('wire')\n"
                f"    c.add_rectangle((1, 0), 0, 0, n, {width})\n    return c\n"
            )

    store = os.path.join(root, "pyo.gdsf")

    def realize() -> str:
        return gf.realize(root, store, "pyo_mod.wire", {"n": 2})

    try:
        write(1)
        first = realize()
        time.sleep(0.01)
        write(5)
        assert realize() != first, "the edited code was realized"
    finally:
        if root in sys.path:
            sys.path.remove(root)
        sys.modules.pop("pyo_mod", None)


def test_a_lazy_import_does_not_consume_declaration_builds() -> None:
    """A module imported lazily inside a body brings its declaration-time
    builds with it (a cross-section's default profile); they are the
    declaration's, so the body's result is the same artifact as with an eager
    import."""
    import subprocess
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "order"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "order_xs.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                @gdsfactory.xsection
                def wide(width=2.0):
                    return gdsfactory.CrossSection("wide", [((1, 0), -width / 2, width / 2)])
                """
            )
        )
    with open(os.path.join(root, "order_parent.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                @gdsfactory.cell
                def parent(n=1):
                    import order_xs  # noqa: F401

                    c = gdsfactory.Component("parent")
                    c.add_rectangle((1, 0), 0, 0, n, 1)
                    return c
                """
            )
        )

    def key(eager: bool) -> str:
        store = os.path.join(tempfile.mkdtemp(), "order.gdsf")
        script = (
            f"import sys, gdsfactory; sys.path.insert(0, {root!r}); gdsfactory.open_store({store!r}); "
            + ("import order_xs; " if eager else "")
            + "import order_parent; print(order_parent.parent(n=2).cell_name())"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    assert key(eager=False) == key(eager=True)


def test_a_body_reading_another_modules_default_is_not_stale() -> None:
    """A body that reads a project module's module-level result (`DEFAULT =
    straight()`), imported at the top of the file, is rebuilt when that module
    changes: the fingerprint's import closure covers it. An
    out-of-project module would be environment, which is not tracked."""
    import json
    import subprocess
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "reader"\nversion = "0.0.0"\n')

    def write_pdk(count: int) -> None:
        with open(os.path.join(root, "readpdk.py"), "w") as handle:
            handle.write(
                "import gdsfactory\n\n@gdsfactory.cell\ndef straight(n=1):\n    c = gdsfactory.Component('straight')\n"
                f"    for i in range({count}):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n\n"
                "DEFAULT = straight()\n"
            )

    with open(os.path.join(root, "reader.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nimport readpdk\n\n@gdsfactory.cell\ndef top(n=1):\n    c = gdsfactory.Component('top')\n"
            "    c.add_rectangle((1, 0), 0, 0, readpdk.DEFAULT.element_count(), n)\n    return c\n"
        )
    store = os.path.join(root, "reader.gdsf")

    def realize(n: int) -> str:
        result = subprocess.run(
            _cli_command("realize", root, store, "reader.top", json.dumps({"n": n})),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    write_pdk(1)
    first, second = realize(1), realize(2)
    time.sleep(0.01)
    write_pdk(3)
    assert realize(1) != first
    assert realize(2) != second


def test_a_failing_cross_section_call_does_not_break_the_store(
    tmp_path: pathlib.Path,
) -> None:
    """A cross-section factory whose body raises fails its own call, not the
    declaration, and the store is left usable.

    """
    import importlib
    import sys

    import pytest

    root = str(tmp_path.resolve())
    with open(os.path.join(root, "broken_xs.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.xsection\ndef broken(width=0.5):\n    raise ValueError('no profile')\n"
        )
    gf.open_store(os.path.join(root, "a.gdsf"))
    sys.path.insert(0, root)
    try:
        # Declaring is fine; realizing raises.
        importlib.import_module("broken_xs")
        with pytest.raises(ValueError, match="no profile"):
            gf.get_cross_section("broken_xs.broken")
        gf.open_store(os.path.join(root, "b.gdsf"))
        assert gf.store_path() == os.path.join(root, "b.gdsf")
    finally:
        sys.path.remove(root)
        sys.modules.pop("broken_xs", None)


def test_a_refresh_forgets_the_project_when_its_code_changed() -> None:
    """`_refresh_project` forgets every project module once a declaring file's
    fingerprint moved, and keeps `gdsfactory`."""
    import importlib
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "fresh"\nversion = "0.0.0"\n')
    files = {
        "fresh_helper": "W = 1\n",
        "fresh_user": "import gdsfactory\nfrom fresh_helper import W\n\n@gdsfactory.cell\ndef user(n=1):\n    c = gdsfactory.Component('user')\n    c.add_rectangle((1, 0), 0, 0, n, W)\n    return c\n",
        "fresh_other": "import gdsfactory\n\n@gdsfactory.cell\ndef other(n=1):\n    return gdsfactory.Component('other')\n",
    }
    for name, text in files.items():
        with open(os.path.join(root, f"{name}.py"), "w") as handle:
            handle.write(text)
    gf.open_store(os.path.join(root, "fresh.gdsf"))
    sys.path.insert(0, root)
    try:
        for name in files:
            importlib.import_module(name)
        assert not gf._refresh_project(root), "nothing changed yet"
        time.sleep(0.01)
        with open(os.path.join(root, "fresh_helper.py"), "w") as handle:
            handle.write("W = 2\n")
        assert gf._refresh_project(root)
        assert "fresh_helper" not in sys.modules
        assert "fresh_user" not in sys.modules
        assert "fresh_other" not in sys.modules
        assert "gdsfactory" in sys.modules
        importlib.import_module("fresh_user")
        assert not gf._refresh_project(root), "nothing changed since"
    finally:
        sys.path.remove(root)
        for name in files:
            sys.modules.pop(name, None)


@pytest.mark.parametrize("store", [r"D:\chip", r"\\server\layouts\chip"])
def test_source_on_a_different_windows_volume(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use Windows path semantics on every host, without requiring two drives."""
    import ntpath
    from types import SimpleNamespace

    from gdsfactory import _fingerprints, _session

    monkeypatch.setattr(_session, "os", SimpleNamespace(path=ntpath, sep="\\"))
    monkeypatch.setattr(_session, "_project_root", lambda path: store)
    monkeypatch.setattr(_fingerprints, "_import_root", lambda path: r"C:\deps")
    assert _session._relative_source(r"C:\deps\kit\strip.py") == "kit/strip.py"
    assert _session._relative_source(store + r"\src\top.py") == "src/top.py"


def test_core_count_with_and_without_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    from gdsfactory.config import get_number_of_cores

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 3}, raising=False)
    assert get_number_of_cores() == 2
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert get_number_of_cores() == 4
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert get_number_of_cores() == 1


def test_windows_path_case_differences_do_not_hide_project_code() -> None:
    """Windows compares paths case-insensitively: a lowercase root still
    refreshes the project and recognizes gdsfactory/library frames."""
    if os.name != "nt":
        return
    import importlib
    import sys

    from gdsfactory import _context, _fingerprints

    root = tempfile.mkdtemp(prefix="fresh-case-")
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "fresh-case"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "case_module.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n"
            "@gdsfactory.cell\n"
            "def cell(n=1):\n"
            "    c = gdsfactory.Component('case')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, 1)\n"
            "    return c\n"
        )
    gf.open_store(os.path.join(root, "case.gdsf"))
    sys.path.insert(0, root)
    try:
        importlib.import_module("case_module")
        lower = root.lower()
        snapshot = _fingerprints._snapshot(os.path.join(lower, "case_module.py"))
        assert snapshot is not None
        assert all(runs for _, _, runs in snapshot[1]), snapshot
        assert not gf._refresh_project(lower), "nothing changed yet"
        time.sleep(0.02)
        with open(os.path.join(root, "case_module.py"), "w") as handle:
            handle.write(
                "import gdsfactory\n\n"
                "@gdsfactory.cell\n"
                "def cell(n=1):\n"
                "    c = gdsfactory.Component('case')\n"
                "    c.add_rectangle((1, 0), 0, 0, n, 2)\n"
                "    return c\n"
            )
        assert gf._refresh_project(lower)
        assert "case_module" not in sys.modules
        assert _context._is_gdsf(os.path.join(_context._GDSF_DIR, "context.py").lower())
        assert _context._is_dependency(
            os.path.join(os.path.abspath(sys.base_prefix), "Lib", "os.py").lower()
        )
        assert not _fingerprints._in_project(
            root, os.path.join(root, "Target", "module.py")
        )
    finally:
        sys.path.remove(root)
        sys.modules.pop("case_module", None)


def test_cleanup_refuses_while_a_build_runs() -> None:
    """A build holds the store's shared lock until it has published, so a
    cleanup cannot remove what it consumed."""
    gf.open_store(os.path.join(tempfile.mkdtemp(), "locked.gdsf"))
    with gf.build():
        try:
            gf._store().cleanup()
        except RuntimeError as error:
            assert "build is running" in str(error)
        else:
            raise AssertionError("cleanup must refuse during a build")
    assert gf._store().cleanup() == (0, 0, 0)


def test_cli_compact_writes_a_smaller_copy() -> None:
    """After a cleanup the file keeps its size; `gdsf compact` writes a copy
    that is smaller and holds the same store."""
    import subprocess

    root = tempfile.mkdtemp()
    store = os.path.join(root, "big.gdsf")
    gf.open_store(store)

    @gf.cell
    def bulky(n: "int" = 1) -> gf.Component:
        c = gf.Component("bulky")
        for i in range(200):
            c.add_rectangle((1, 0), i, n, i + 1, n + 1)
        return c

    with gf.build():
        for n in range(30):
            bulky(n=n)
    keep = bulky(n=0).key
    gf._store().cleanup([keep])
    gf.open_store(os.path.join(root, "idle.gdsf"))
    destination = os.path.join(root, "small.gdsf")
    result = subprocess.run(
        _cli_command("compact", store, destination), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    before, after = [int(part.split()[0]) for part in result.stdout.split("->")]
    assert after < before, result.stdout
    gf.open_store(destination)
    assert gf._store().verify() == []


def test_importing_a_project_does_not_hold_the_build_lock() -> None:
    """A project import that realizes nothing holds no build lock, so an idle
    process that only imported a project does not block cleanup; the profile is realized on demand, not at import.

    """
    import importlib
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "idle_xs.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.xsection\ndef idle_strip(width=0.5):\n"
            "    return gdsfactory.CrossSection('idle_strip', [((1, 0), -width / 2, width / 2)])\n"
        )
    gf.open_store(os.path.join(root, "idle.gdsf"))
    sys.path.insert(0, root)
    try:
        importlib.import_module("idle_xs")
        assert not gf._store().holds_build_lock()
        gf.get_cross_section("idle_xs.idle_strip")
        assert gf._store().cross_sections("idle_xs.idle_strip"), "realized on demand"
        assert gf._store().cleanup() == (0, 0, 0)
    finally:
        sys.path.remove(root)
        sys.modules.pop("idle_xs", None)


def test_a_stale_declaration_leftover_does_not_fail_the_next_build() -> None:
    """A declaration's leftover whose dependency another process's cleanup
    removed is dropped; the next, unrelated build succeeds and the pending
    registrations are written."""
    import importlib
    import subprocess
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "left"\nversion = "0.0.0"\n')

    def write_strip(width: float, root: str = root) -> None:
        with open(os.path.join(root, "left_s.py"), "w") as handle:
            handle.write(
                "import gdsfactory\n\n@gdsfactory.xsection\ndef demo_strip(width=0.5):\n"
                f"    return gdsfactory.CrossSection('demo_strip', [((1, 0), -{width} / 2, {width} / 2)])\n"
            )

    write_strip(0.5)
    with open(os.path.join(root, "left_rib.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nimport left_s\n\n@gdsfactory.xsection\ndef demo_rib(width=0.5):\n"
            "    core = left_s.demo_strip(width=width)\n"
            "    return gdsfactory.CrossSection('demo_rib', [((1, 0), -width / 2, width / 2), ((2, 0), -2.0, 2.0)])\n"
        )
    with open(os.path.join(root, "left_u.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nimport left_rib\n\n@gdsfactory.cell\ndef thing(n=1):\n    return gdsfactory.Component('thing')\n\n"
            "@gdsfactory.cell\ndef uses(n=1):\n    profile = left_rib.demo_rib()\n    c = gdsfactory.Component('uses')\n"
            "    c.add_rectangle((1, 0), 0, 0, n, 1)\n    return c\n"
        )
    store = os.path.join(root, "left.gdsf")
    declare = _cli_command("declare", root, store)
    assert subprocess.run(declare + ["left_s"], capture_output=True).returncode == 0

    gf.open_store(store)
    sys.path.insert(0, root)
    try:
        importlib.import_module("left_rib")  # rib's default: a leftover consuming strip
        importlib.import_module("left_u")
        # Another checkout declares a changed strip into the store, and a
        # cleanup runs; this process's files are unchanged.
        other = tempfile.mkdtemp()
        with open(os.path.join(other, "pyproject.toml"), "w") as handle:
            handle.write('[project]\nname = "left"\nversion = "0.0.0"\n')
        write_strip(0.7, other)
        declare_other = _cli_command("declare", other, store, "left_s")
        declared = subprocess.run(declare_other, capture_output=True, text=True)
        assert declared.returncode == 0, declared.stderr
        cleaned = subprocess.run(
            _cli_command("cleanup", store), capture_output=True, text=True
        )
        assert cleaned.returncode == 0, cleaned.stderr
        # The first build after the cleanup uses the profile a stale leftover
        # held: it is dropped as the build starts, and the body rebuilds it.
        used = sys.modules["left_u"].uses(n=2)
        assert used.key, "a build using the stale leftover's profile succeeded"
        thing = sys.modules["left_u"].thing(n=2)
        assert thing.key, "an unrelated build succeeded too"
        assert gf.definition("left_u.thing") is not None, "registrations were written"
        assert gf._store().verify() == []
    finally:
        sys.path.remove(root)
        for name in ("left_s", "left_rib", "left_u"):
            sys.modules.pop(name, None)


def test_importing_a_module_is_one_build() -> None:
    """A top-level import of a project module is one build: its declarations
    and the profiles they build are published in one transaction when the
    import returns, and a later build is another."""
    import importlib
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "many_xs.py"), "w") as handle:
        for index in range(3):
            handle.write(
                f"import gdsfactory\n\n@gdsfactory.xsection\ndef xs{index}(width=0.5):\n"
                f"    return gdsfactory.CrossSection('xs{index}', [(({index + 1}, 0), -width / 2, width / 2)])\n\n"
            )
        handle.write(
            "@gdsfactory.cell\ndef thing(n=1):\n    return gdsfactory.Component('thing')\n\n"
            "DEFAULT = thing()\n"
        )
    gf.open_store(os.path.join(root, "many.gdsf"))
    sys.path.insert(0, root)
    try:
        before = gf.revision()
        module = importlib.import_module("many_xs")
        assert gf.revision() == before + 1, "the import's calls are one transaction"
        module.thing(n=2)
        assert gf.revision() == before + 2, "a later build is another"
        # The xsections are declared; a declaration realizes nothing at import.
        assert gf.definition("many_xs.xs2") is not None
    finally:
        sys.path.remove(root)
        sys.modules.pop("many_xs", None)


def test_factories_sharing_a_name_do_not_share_results() -> None:
    """Lambdas, decorators without `functools.wraps`, and closures over
    different module-level functions are different code: no shared results."""
    import importlib
    import sys
    import textwrap

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "same"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "same_mod.py"), "w") as handle:
        handle.write(
            textwrap.dedent(
                """
                import gdsfactory

                def _rects(count):
                    c = gdsfactory.Component("r")
                    for i in range(count):
                        c.add_rectangle((1, 0), i, 0, i + 1, 1)
                    return c

                one = gdsfactory.cell(lambda: _rects(1))
                three = gdsfactory.cell(lambda: _rects(3))

                def logged(f):
                    def g(n=1):
                        return f(n=n)
                    return g

                @gdsfactory.cell
                @logged
                def single(n=1):
                    return _rects(1)

                @gdsfactory.cell
                @logged
                def double(n=1):
                    return _rects(2)

                def small():
                    return 1

                def big():
                    return 4

                def make(size):
                    @gdsfactory.cell
                    def sized(n=1):
                        return _rects(size())
                    return sized

                tiny, large = make(small), make(big)
                """
            )
        )
    gf.open_store(os.path.join(root, "same.gdsf"))
    sys.path.insert(0, root)
    try:
        module = importlib.import_module("same_mod")
        assert module.one().element_count() == 1
        assert module.three().element_count() == 3
        assert module.single().element_count() == 1
        assert module.double().element_count() == 2
        assert module.tiny().element_count() == 1
        assert module.large().element_count() == 4
    finally:
        sys.path.remove(root)
        sys.modules.pop("same_mod", None)


def test_a_module_edited_after_import_rebuilds_new_factories_locally() -> None:
    """A factory declared against a project module that was edited after it was
    loaded (and not reloaded) runs old loaded code, which the new file's
    fingerprint does not describe: it gets a revision of this process only and
    is rebuilt here."""
    import importlib
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "edited"\nversion = "0.0.0"\n')
    with open(os.path.join(root, "edited_geo.py"), "w") as handle:
        handle.write("COUNT = 1\n")
    with open(os.path.join(root, "edited_a.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nimport edited_geo\n\n@gdsfactory.cell\ndef a(n=1):\n    return gdsfactory.Component('a')\n"
        )
    with open(os.path.join(root, "edited_b.py"), "w") as handle:
        handle.write(
            "import gdsfactory\nimport edited_geo\n\n@gdsfactory.cell\ndef b(n=1):\n    c = gdsfactory.Component('b')\n"
            "    for i in range(edited_geo.COUNT):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
        )
    gf.open_store(os.path.join(root, "edited.gdsf"))
    sys.path.insert(0, root)
    try:
        importlib.import_module("edited_a")
        time.sleep(0.01)
        with open(os.path.join(root, "edited_geo.py"), "w") as handle:
            handle.write("COUNT = 3\n")
        b = importlib.import_module("edited_b")
        _rebuilt_locally(b.b, os.path.join(root, "edited_b.py"), elements=1)
    finally:
        sys.path.remove(root)
        for name in ("edited_geo", "edited_a", "edited_b"):
            sys.modules.pop(name, None)


def test_a_local_factory_from_before_a_reload_is_refused() -> None:
    """A factory made inside a function keeps running old code after its module
    is reloaded; it is refused like a module-level one."""
    import importlib
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "locals"\nversion = "0.0.0"\n')
    module = os.path.join(root, "local_mod.py")
    source = (
        "import gdsfactory\n\ndef make(n):\n    @gdsfactory.cell\n    def made(k=1):\n"
        "        c = gdsfactory.Component('made')\n        for i in range(COUNT):\n"
        "            c.add_rectangle((1, 0), i, 0, i + 1, 1)\n        return c\n    return made\n"
    )
    with open(module, "w") as handle:
        handle.write("COUNT = 1\n" + source)
    gf.open_store(os.path.join(root, "locals.gdsf"))
    sys.path.insert(0, root)
    try:
        local = importlib.import_module("local_mod")
        made = local.make(1)
        time.sleep(0.01)
        with open(module, "w") as handle:
            handle.write("COUNT = 3\n" + source)
        importlib.reload(local)
        try:
            made()
        except RuntimeError as error:
            assert "reloaded" in str(error)
        else:
            raise AssertionError("a pre-reload local factory must be refused")
    finally:
        sys.path.remove(root)
        sys.modules.pop("local_mod", None)


def test_the_body_gets_the_canonical_values() -> None:
    """`10` and `10.0` name one call for a float parameter, and the body sees
    `10.0` either way, so the result does not depend on which came first."""
    gf.open_store(os.path.join(tempfile.mkdtemp(), "canon.gdsf"))

    @gf.cell
    def label(value: "float" = 1.0) -> gf.Component:
        c = gf.Component("label")
        for i, _ in enumerate(str(value)):
            c.add_rectangle((1, 0), i, 0, i + 1, 1)
        return c

    assert label(value=1).element_count() == len("1.0")
    assert label(value=1.0).element_count() == len("1.0")


def _code_project(name: str, files: dict) -> str:
    """A project directory on `sys.path` with `files`, its store open."""
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write(f'[project]\nname = "{name}"\nversion = "0.0.0"\n')
    for file, text in files.items():
        with open(os.path.join(root, file), "w") as handle:
            handle.write(text)
    gf.open_store(os.path.join(root, f"{name}.gdsf"))
    sys.path.insert(0, root)
    return root


def _drop_project(root: str, modules: Iterable[str]) -> None:
    import sys

    sys.path.remove(root)
    for name in modules:
        sys.modules.pop(name, None)


def _rebuilt_locally(factory: _LocalCell, file: str, elements: int) -> None:
    """The factory runs the code loaded (`elements` rectangles) under a
    revision of this process, not under the file's fingerprint."""
    assert factory.code_hash != gf._fingerprint(os.path.abspath(file)), (
        "not filed under the file"
    )
    assert factory().element_count() == elements


def _refused(call: Callable[[], object], phrase: str) -> None:
    try:
        call()
    except RuntimeError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("the call must be refused")


_COUNTED = (
    "import gdsfactory\nimport {helper}\n\n@gdsfactory.cell\ndef box(n=1):\n    c = gdsfactory.Component('box')\n"
    "    for i in range({helper}.N):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
)


def _edit_source(path: str, source: str) -> None:
    """Make a same-size edit observable even within one filesystem clock tick."""
    before = os.stat(path)
    Path(path).write_text(source, encoding="utf-8")
    # The scanner compares (mtime, size); Python bytecode uses whole seconds.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))


def test_a_helper_edited_between_its_import_and_the_declaration_is_rebuilt_locally() -> (
    None
):
    """The baseline is the bytes a module ran from, not the file when gdsfactory10
    first noticed it."""
    import importlib

    root = _code_project(
        "cbase",
        {"cbase_h.py": "N = 1\n", "cbase_c.py": _COUNTED.format(helper="cbase_h")},
    )
    try:
        importlib.import_module("cbase_h")
        _edit_source(os.path.join(root, "cbase_h.py"), "N = 3\n")
        cells = importlib.import_module("cbase_c")
        _rebuilt_locally(cells.box, os.path.join(root, "cbase_c.py"), elements=1)
    finally:
        _drop_project(root, ("cbase_h", "cbase_c"))


def test_a_lazily_imported_helper_edited_after_the_declaration_is_refused() -> None:
    """A module the body imports later is checked against the declaration's
    fingerprint at the call."""
    import importlib

    lazy = (
        "import gdsfactory\n\n@gdsfactory.cell\ndef box(n=1):\n    import clazy_h\n    c = gdsfactory.Component('box')\n"
        "    for i in range(clazy_h.N):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
    )
    root = _code_project("clazy", {"clazy_h.py": "N = 1\n", "clazy_c.py": lazy})
    try:
        cells = importlib.import_module("clazy_c")
        _edit_source(os.path.join(root, "clazy_h.py"), "N = 3\n")
        _refused(cells.box, "changed on disk since it was declared")
    finally:
        _drop_project(root, ("clazy_h", "clazy_c"))


def test_a_local_factory_declared_after_its_own_file_changed_is_rebuilt_locally() -> (
    None
):
    """The factory's own file counts like any other: a local factory made after an edit would run the old module."""
    import importlib

    maker = (
        "import gdsfactory\nN = 1\n\ndef make(k):\n    @gdsfactory.cell\n    def made(n=1):\n"
        "        c = gdsfactory.Component('made')\n        for i in range(N):\n"
        "            c.add_rectangle((1, 0), i, 0, i + 1, 1)\n        return c\n    return made\n"
    )
    root = _code_project("cown", {"cown_m.py": maker})
    try:
        module = importlib.import_module("cown_m")
        _edit_source(os.path.join(root, "cown_m.py"), maker.replace("N = 1", "N = 3"))
        _rebuilt_locally(module.make(1), os.path.join(root, "cown_m.py"), elements=1)
    finally:
        _drop_project(root, ("cown_m",))


def test_touching_a_file_without_changing_it_refuses_nothing() -> None:
    """Content is compared, not stamps."""
    import importlib
    import time

    root = _code_project(
        "ctouch",
        {"ctouch_h.py": "N = 1\n", "ctouch_c.py": _COUNTED.format(helper="ctouch_h")},
    )
    try:
        cells = importlib.import_module("ctouch_c")
        time.sleep(0.01)
        os.utime(os.path.join(root, "ctouch_h.py"))
        assert cells.box().key
    finally:
        _drop_project(root, ("ctouch_h", "ctouch_c"))


def test_code_replaced_in_place_is_refused() -> None:
    """An autoreload that swaps a function's code keeps the wrapper and its
    revision; the call is refused."""

    def body(n: int = 1) -> gf.Component:
        return gf.Component("swapped")

    wrapped = gf.cell(body)

    def other(n: int = 1) -> gf.Component:
        component = gf.Component("swapped")
        component.add_rectangle((1, 0), 0, 0, 1, 1)
        return component

    body.__code__ = other.__code__
    _refused(wrapped, "replaced in place")


def test_two_lambdas_on_one_line_are_two_revisions() -> None:
    """Lambdas are told apart by their code."""
    one, two = gf.cell(lambda n=1: _lambda_box(1)), gf.cell(lambda n=1: _lambda_box(2))
    assert one.code_hash != two.code_hash
    assert one().key != two().key


def _lambda_box(count: int) -> gf.Component:
    component = gf.Component("lam")
    for i in range(count):
        component.add_rectangle((1, 0), i, 0, i + 1, 1)
    return component


def test_a_captured_list_is_refused() -> None:
    """A list could change after it was folded."""
    sizes = [1]

    def make() -> _LocalCell:
        @gf.cell
        def listed(n: "int" = 1) -> gf.Component:
            return _lambda_box(len(sizes))

        return listed

    try:
        make()
    except TypeError as error:
        assert "cannot be fingerprinted" in str(error)
    else:
        raise AssertionError("a captured list must be refused")


def test_an_integer_beyond_64_bits_is_refused() -> None:
    """Call keys hold 64-bit integers; a larger one is refused, not wrapped."""

    @gf.cell
    def big(n: int = 1) -> gf.Component:
        return gf.Component("big")

    try:
        big(n=2**63)
    except OverflowError:
        pass
    else:
        raise AssertionError("2**63 does not fit")


def test_an_argument_from_a_redeclared_factory_is_refused() -> None:
    """The store resolves a reference at the declared revision; an object
    from another one is refused rather than used."""

    def strip_factory(width: float) -> Callable[[], gf.CrossSection]:
        @gf.xsection(name="cstale.demo_strip")
        def stale_xs(w: "float" = 0.5) -> gf.CrossSection:
            return gf.CrossSection("demo_strip", [((1, 0), -width / 2, width / 2)])

        return stale_xs

    old = strip_factory(0.5)()
    strip_factory(1.0)  # redeclared: another revision is current

    @gf.cell
    def guide(xs: "gf.cross_section.CrossSectionSpec" = old) -> gf.Component:
        return gf.Component("guide")

    _refused(lambda: guide(xs=old), "another revision")


def test_a_factory_with_no_project_file_gets_a_revision_per_declaration() -> None:
    """Code no project file describes (a notebook, `exec`) is never shared
    under one revision."""
    source = (
        "import gdsfactory\nN = {n}\n@gdsfactory.cell\ndef exec_box(k=1):\n    c = gdsfactory.Component('e')\n"
        "    for i in range(N):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
    )
    first, second = {}, {}
    exec(compile(source.format(n=1), "<cell-1>", "exec"), first)
    exec(compile(source.format(n=4), "<cell-1>", "exec"), second)
    assert first["exec_box"].code_hash != second["exec_box"].code_hash
    assert first["exec_box"]().key != second["exec_box"]().key


def test_a_namespace_package_without_pyproject_resolves_absolute_imports() -> None:
    """With no `pyproject.toml`, the root is the directory the module was
    imported from, so `from mylib import geo` inside a namespace package is in
    the closure."""
    import importlib
    import sys

    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, "nslib"))
    geo = os.path.join(root, "nslib", "nsgeo.py")
    with open(geo, "w") as handle:
        handle.write("N = 1\n")
    with open(os.path.join(root, "nslib", "nscells.py"), "w") as handle:
        handle.write("from nslib import nsgeo\nN = nsgeo.N\n")
    sys.path.insert(0, root)
    try:
        importlib.import_module("nslib.nscells")
        cells = os.path.join(root, "nslib", "nscells.py")
        assert gf._fingerprint_root(cells) == root
        before = gf._fingerprint(cells)
        _edit_source(geo, "N = 3\n")
        assert gf._fingerprint(cells) != before, "the helper is in the closure"
    finally:
        sys.path.remove(root)
        for name in ("nslib", "nslib.nscells", "nslib.nsgeo"):
            sys.modules.pop(name, None)


def test_a_script_run_right_after_it_is_written_keeps_its_file_revision() -> None:
    """`cat > s.py && python s.py`: the script's `<module>` frame is compared
    with a compile of the file, so no timestamp makes it unknown."""
    import subprocess
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "fresh"\nversion = "0.0.0"\n')
    script = os.path.join(root, "s.py")
    for width in range(1, 6):
        with open(script, "w") as handle:
            handle.write(
                "import os, gdsfactory\n"
                "gdsfactory.open_store(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's.gdsf'))\n"
                f"@gdsfactory.cell\ndef box(n=1):\n    c = gdsfactory.Component('box')\n    c.add_rectangle((1, 0), 0, 0, {width}, 1)\n"
                "    return c\n"
                "print(box.code_hash == gdsfactory._fingerprint(os.path.abspath(__file__)), box().element_count())\n"
            )
        result = subprocess.run(
            [sys.executable, script], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["True", "1"], result.stdout


def test_modules_saved_after_the_session_started_work_when_first_imported() -> None:
    """A module first imported after it was saved, in a session that started
    before: one that imports gdsfactory10 first keeps its file revision (checked by
    its frame); one depending on a module loaded before gdsfactory10, which cannot be
    checked, is rebuilt in the session."""
    import subprocess
    import sys
    import time

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "late"\nversion = "0.0.0"\n')
    flag = os.path.join(root, "go")
    child = (
        "import os, sys, time\n"
        f"root = {root!r}\n"
        "sys.path.insert(0, root)\n"
        "while not os.path.exists(os.path.join(root, 'go')):\n    time.sleep(0.01)\n"
        "import late_pre\n"
        "import late_cells, late_dep\n"
        "import gdsfactory\n"
        "fp = lambda name: gdsfactory._fingerprint(os.path.join(root, name))\n"
        "print(late_cells.box.code_hash == fp('late_cells.py'), late_cells.box().element_count())\n"
        "print(late_dep.dep.code_hash == fp('late_dep.py'), late_dep.dep().element_count())\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", child],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.3)
    files = {
        "late_pre.py": "N = 2\n",
        "late_cells.py": "import os, gdsfactory\n"
        "gdsfactory.open_store(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'late.gdsf'))\n"
        + _COUNTED.format(helper="late_x")
        .replace("import late_x\n", "")
        .replace("late_x.N", "1"),
        "late_dep.py": "import gdsfactory\nimport late_pre\n\n@gdsfactory.cell\ndef dep(n=1):\n    c = gdsfactory.Component('dep')\n"
        "    for i in range(late_pre.N):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n",
    }
    for name, text in files.items():
        with open(os.path.join(root, name), "w") as handle:
            handle.write(text)
    open(flag, "w").close()
    out, err = process.communicate(timeout=60)
    assert process.returncode == 0, err
    assert out.split() == ["True", "1", "False", "2"], out


def test_a_notebook_factory_is_refused_after_a_helper_it_reads_is_reloaded() -> None:
    """A factory declared without a file checks the modules its code reads
    from its globals."""
    import importlib

    root = _code_project("nbr", {"nbr_h.py": "W = 1\n"})
    try:
        helper = importlib.import_module("nbr_h")
        namespace: dict[str, ModuleType | _LocalCell] = {
            "gdsfactory": gf,
            "nbr_h": helper,
        }
        source = (
            "@gdsfactory.cell\ndef nb_box(n=1):\n    c = gdsfactory.Component('nb')\n"
            "    for i in range(nbr_h.W):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
        )
        exec(compile(source, "<cell-7>", "exec"), namespace)
        box = namespace["nb_box"]
        assert not isinstance(box, ModuleType)
        assert box().element_count() == 1
        _edit_source(os.path.join(root, "nbr_h.py"), "W = 2\n")
        importlib.reload(helper)
        _refused(box, "since it was declared")
    finally:
        _drop_project(root, ("nbr_h",))


def test_a_captured_module_edited_after_import_is_rebuilt_then_refused() -> None:
    """A captured module that ran other bytes than its file gives the factory
    a revision of this process; reloading it then refuses that factory."""
    import importlib

    root = _code_project("capm", {"capm_s.py": "def size():\n    return 1\n"})
    try:
        sizes = importlib.import_module("capm_s")
        with open(os.path.join(root, "capm_s.py"), "w") as handle:
            # Another size too: CPython would otherwise reuse the `.pyc` of a
            # same-size edit made within the same second (Python's limit).
            handle.write("def size():\n    return 3  # edited\n")

        def make(fn: Callable[[], int]) -> _LocalCell:
            @gf.cell
            def capt(n: "int" = 1) -> gf.Component:
                return _lambda_box(fn())

            return capt

        stale = make(sizes.size)
        assert stale().element_count() == 1, "it runs the loaded code"
        importlib.reload(sizes)
        fresh = make(sizes.size)
        assert fresh.code_hash != stale.code_hash
        assert fresh().element_count() == 3
        _refused(stale, "since it was declared")
    finally:
        _drop_project(root, ("capm_s",))


def test_a_package_in_the_projects_venv_keeps_its_revision_across_processes() -> None:
    """A file in a hidden directory under the project (its `.venv`) is rooted
    where it is imported from, like an installed package."""
    import subprocess
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "venvd"\nversion = "0.0.0"\n')
    packages = os.path.join(root, ".venv", "lib", "site-packages")
    os.makedirs(os.path.join(packages, "vpkg"))
    open(os.path.join(packages, "vpkg", "__init__.py"), "w").close()
    with open(os.path.join(packages, "vpkg", "cells.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n\n@gdsfactory.cell\ndef pad(n=1):\n    return gdsfactory.Component('pad')\n"
        )
    child = (
        "import os, sys\n"
        f"sys.path.insert(0, {packages!r})\n"
        "import gdsfactory\n"
        f"gdsfactory.open_store({os.path.join(root, 'v.gdsf')!r})\n"
        "import vpkg.cells\n"
        "print(vpkg.cells.pad.code_hash, gdsfactory._fingerprint_root(vpkg.cells.__file__))\n"
    )
    runs = [
        subprocess.run([sys.executable, "-c", child], capture_output=True, text=True)
        for _ in range(2)
    ]
    for run in runs:
        assert run.returncode == 0, run.stderr
    first, second = (run.stdout.split() for run in runs)
    assert first == second, (first, second)
    assert first[1] == packages


def test_a_package_in_site_packages_scopes_to_its_own_package_and_still_catches_reload() -> (
    None
):
    """An installed package in `site-packages` hashes only its own files (not
    sibling packages like `numpy`), and still refuses pre-reload wrappers."""
    import subprocess
    import sys

    root = tempfile.mkdtemp()
    with open(os.path.join(root, "pyproject.toml"), "w") as handle:
        handle.write('[project]\nname = "sp_scope"\nversion = "0.0.0"\n')
    packages = os.path.join(root, ".venv", "lib", "site-packages")
    os.makedirs(os.path.join(packages, "vpkg"))
    os.makedirs(os.path.join(packages, "otherpkg"))
    open(os.path.join(packages, "vpkg", "__init__.py"), "w").close()
    open(os.path.join(packages, "otherpkg", "__init__.py"), "w").close()
    with open(os.path.join(packages, "vpkg", "helpers.py"), "w") as handle:
        handle.write("W = 1\n")
    with open(os.path.join(packages, "otherpkg", "mod.py"), "w") as handle:
        handle.write("N = 1\n")
    with open(os.path.join(packages, "vpkg", "cells.py"), "w") as handle:
        handle.write(
            "import gdsfactory\n"
            "import otherpkg.mod\n"
            "from vpkg.helpers import W\n"
            "@gdsfactory.cell\n"
            "def pad(n=1):\n"
            "    _ = (W, otherpkg.mod.N)\n"
            "    return gdsfactory.Component('pad')\n"
        )

    probe = (
        "import importlib, os, sys\n"
        f"sys.path.insert(0, {packages!r})\n"
        "import gdsfactory as gf\n"
        f"gf.open_store({os.path.join(root, 'v.gdsf')!r})\n"
        "import vpkg.cells\n"
        "c = vpkg.cells.pad()\n"
        "digests = [os.path.relpath(p, "
        + repr(packages)
        + ").replace(os.sep, '/') for p, _ in (gf._gdsf.closure_digests(vpkg.cells.__file__) or [])]\n"
        "old = vpkg.cells.pad\n"
        "importlib.reload(vpkg.cells)\n"
        "try:\n"
        "    old()\n"
        "    reloaded_refused = False\n"
        "except RuntimeError:\n"
        "    reloaded_refused = True\n"
        "print(vpkg.cells.pad.code_hash, reloaded_refused, ','.join(digests))\n"
    )
    run1 = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run1.returncode == 0, run1.stderr
    h1, refused1, digests1 = run1.stdout.strip().split()
    assert refused1 == "True"
    assert digests1 == "vpkg/cells.py,vpkg/helpers.py", digests1

    # Editing a sibling package in site-packages does not move vpkg's revision.
    with open(os.path.join(packages, "otherpkg", "mod.py"), "w") as handle:
        handle.write("N = 9999\n")
    run2 = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run2.returncode == 0, run2.stderr
    h2, _, _ = run2.stdout.strip().split()
    assert h2 == h1

    # Editing vpkg's own helper DOES move vpkg's revision.
    with open(os.path.join(packages, "vpkg", "helpers.py"), "w") as handle:
        handle.write("W = 2222\n")
    run3 = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert run3.returncode == 0, run3.stderr
    h3, _, _ = run3.stdout.strip().split()
    assert h3 != h1


def test_an_ide_run_cell_is_rebuilt_locally_not_filed_under_the_file() -> None:
    """An IDE "run cell" compiles the editor's unsaved buffer under the file's
    real path, into `__main__` (VS Code, PyCharm) or into the module's own
    namespace (Spyder): either way its factories get a revision of this
    process."""
    import importlib

    on_disk = (
        "import gdsfactory\n\n@gdsfactory.cell\ndef rc_box(n=1):\n    c = gdsfactory.Component('rc')\n"
        "    for i in range(1):\n        c.add_rectangle((1, 0), i, 0, i + 1, 1)\n    return c\n"
    )
    root = _code_project("runcell", {"rc_cells.py": on_disk})
    path = os.path.join(root, "rc_cells.py")
    buffer = on_disk.replace("range(1)", "range(5)")  # edited, not saved
    try:
        module = importlib.import_module("rc_cells")
        assert module.rc_box.code_hash == gf._fingerprint(path), (
            "the saved file's revision"
        )
        main = {"__name__": "__main__"}
        exec(compile(buffer, path, "exec"), main)
        exec(compile(buffer, path, "exec"), vars(module))
        for factory in (main["rc_box"], module.rc_box):
            _rebuilt_locally(factory, path, elements=5)
    finally:
        _drop_project(root, ("rc_cells",))


def _child() -> gf.Component:
    """The child gdsf-sdk's reference tests use, with gdsfactory's numbers:
    a 10 x 6 um box from (0, -1), o1 at the origin facing 180, o2 at (10, 5)
    facing 90."""
    child = gf.Component("child")
    child.add_polygon([(0, -1), (10, -1), (10, 5), (0, 5)], (1, 0))
    xs = gf.rect((1, 0), 0.5)
    child.add_port("o1", 0, 0, 180, xs)
    child.add_port("o2", 10, 5, 90, xs)
    return child


def _placed(reference: gf.Instance) -> list[tuple[str, float, float, float]]:
    return [(p.name, round(p.x, 3), round(p.y, 3), p.angle) for p in reference.ports]


def test_a_reference_reads_and_moves_like_gdsfactory() -> None:
    """`add_ref` returns a reference whose ports, bounds and moves match
    gdsfactory's, quirks included."""
    top = gf.Component("top")
    ref = top.add_ref(_child())
    assert isinstance(ref, gf.Instance)
    assert ref.move((5, 3)).rotate(90) is ref, "moves chain"
    assert _placed(ref) == [("o1", -3.0, 5.0, 270.0), ("o2", -8.0, 15.0, 180.0)]
    assert ref.bbox == ((-8.0, 5.0), (-2.0, 15.0))
    assert (ref.origin, ref.angle, ref.mirrored) == ((-3.0, 5.0), 90.0, False)

    ref = (top << _child()).move((5, 3)).mirror()
    assert _placed(ref) == [("o1", -15.0, 3.0, 0.0), ("o2", -25.0, 8.0, 90.0)], (
        "kfactory's displacement"
    )
    ref = (top << _child()).rotate(30, center=(2, 2))
    assert ref.origin == (1.268, -0.732), "the origin snaps to the grid"
    assert ref.bbox == ((-1.232, -1.598), (10.428, 8.598))
    ref = (top << _child()).move((1, 1)).mirror_y(-2)
    assert _placed(ref) == [("o1", 1.0, -5.0, 180.0), ("o2", 11.0, -10.0, 270.0)]
    ref = (top << _child()).move(origin=(0, 0), destination=(4, 4))
    assert ref.origin == (4.0, 4.0)


def test_connect_puts_a_port_on_another_like_gdsfactory() -> None:
    """`connect` replaces the transform and keeps the mirror; it checks the
    ports' profiles unless allowed."""
    top = gf.Component("top")
    a = top.add_ref(_child()).move((20, 10)).rotate(90)
    b = top.add_ref(_child()).rotate(45).mirror_y().connect("o1", a.ports["o2"])
    assert _placed(b) == [("o1", -15.0, 30.0, 0.0), ("o2", -25.0, 35.0, 90.0)]
    assert b.mirrored
    c = top.add_ref(_child()).connect("o1", a, "o2")
    assert _placed(c) == [("o1", -15.0, 30.0, 0.0), ("o2", -25.0, 25.0, 270.0)]
    d = top.add_ref(_child()).connect(c.ports["o2"], a.ports["o2"], mirror=True)
    assert d.mirrored and d.ports["o2"].center == (-15.0, 30.0)

    wide = gf.Component("wide")
    wide.add_port("o1", 0, 0, 180, gf.rect((1, 0), 0.9))
    w = top.add_ref(wide)
    for refused in (
        lambda: w.connect("o1", a.ports["o2"]),
        lambda: w.connect("nope", a.ports["o2"]),
    ):
        try:
            refused()
        except (ValueError, KeyError) as error:
            assert "width" in str(error) or "nope" in str(error), error
        else:
            raise AssertionError("connect must refuse")
    w.connect("o1", a.ports["o2"], allow_width_mismatch=True)
    assert w.ports["o1"].center == a.ports["o2"].center


def test_ports_bounds_and_re_exported_ports() -> None:
    """A component's ports are a mapping by name; its bounds cover its shapes
    and placed children; `add_port(port=...)` re-exports a child's port; a
    stored cell keeps its bounds."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)

    @gf.cell
    def pair(gap: "float" = 2.0) -> gf.Component:
        c = gf.Component("pair")
        first = c << demo_straight(length=10)
        second = (c << demo_straight(length=10)).connect("o1", first.ports["o2"])
        second.move((gap, 0))
        c.add_port("o1", port=first.ports["o1"])
        c.add_port("o2", port=second.ports["o2"])
        return c

    built = pair()
    assert (
        built.ports.names() == ["o1", "o2"]
        and "o2" in built.ports
        and len(built.ports) == 2
    )
    assert built.ports["o2"].center == (22.0, 0.0) and built.ports[-1].name == "o2"
    assert [port.name for port in built.ports] == ["o1", "o2"]
    assert built.bbox == ((0.0, -0.25), (22.0, 0.25))
    assert (built.xsize, built.ysize, built.xmin, built.ymax) == (22.0, 0.5, 0.0, 0.25)
    hit = pair()
    assert hit.key == built.key and hit.bbox == built.bbox, (
        "a stored cell keeps its bounds"
    )
    try:
        built.ports["nope"]
    except KeyError as error:
        assert "o1" in str(error)
    else:
        raise AssertionError("a missing port is a KeyError")
    try:
        gf.Component("x").add_port("o1", 0, 0)
    except TypeError as error:
        assert "port=" in str(error)
    else:
        raise AssertionError("a port needs an angle or port=")


def test_gdsfactory_conveniences_on_references() -> None:
    """`movex`/`movey`, the bound setters, `ref[name]` and `add_ports` work as
    in gdsfactory."""
    top = gf.Component("top")
    a = top << _child()
    b = (top << _child()).movex(3).movey(origin=1, destination=4)
    assert b.origin == (3.0, 3.0)
    b.xmin = a.xmax
    b.ymax = 0
    assert (b.xmin, b.ymax) == (10.0, 0.0) and b.origin == (10.0, -5.0)
    assert b["o2"].center == b.ports["o2"].center == (20.0, 0.0) and b[0].name == "o1"
    top.add_ports(a.ports, prefix="a_")
    top.add_ports([b["o2"]], suffix="_b")
    assert top.ports.names() == ["a_o1", "a_o2", "o2_b"]
    c = top << _child()
    c.center = (-0.125, 0)
    assert c.center == (-0.125, 0.0) and c.origin == (-5.125, -2.0)
    c.x = 0
    assert (c.x, c.y) == (0.0, 0.0)
    assert _child().center == (5.0, 2.0)


def test_merge_and_flatten_merge() -> None:
    """`gdsfactory.merge` and `flatten(merge=)` union boundaries per layer: touching
    pieces weld and overlaps vanish."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)

    # Two touching rectangles on (1, 0) weld; the lone one on (2, 0) is copied.
    two = gf.Component("two")
    two.add_rectangle((1, 0), 0, 0, 1, 1)
    two.add_rectangle((1, 0), 1, 0, 2, 1)
    two.add_rectangle((2, 0), 0, 0, 1, 1)
    assert two.element_count() == 3
    assert gf.merge(two).element_count() == 2

    # `flatten` keeps the baked children separate by default; only
    # `merge=True` welds the touching ones.
    child = demo_straight(length=1.0)
    parent = gf.Component("parent")
    parent.add_ref(child, 0, -0.25)
    parent.add_ref(child, 1, -0.25)
    parent.flatten()
    assert parent.element_count() == 2

    merged = gf.Component("merged")
    merged.add_ref(child, 0, -0.25)
    merged.add_ref(child, 1, -0.25)
    merged.flatten(merge=True)
    assert merged.element_count() == 1


def test_off_grid_flattens_to_grid_on_stage() -> None:
    """An off-grid build keeps its ports and placements unrounded, connects
    exactly, and flattens to the grid (flatten, no union) before it is stored."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)

    tile = _tile()
    chain = gf.Component("chain")
    # 0.4 dbu: off grid, so `off_grid` (derived, issue #29) turns on.
    first = chain.add_ref_off_grid(tile, 0.0004, 0)
    second = chain.add_ref_off_grid(tile, 0, 0)
    assert chain.off_grid
    assert round(first["o2"].center[0], 7) == 1.0004 and first["o2"].center[1] == 0.0
    second.connect("o1", first["o2"])
    assert round(second["o1"].center[0], 7) == 1.0004
    chain.flatten_to_grid()
    assert not chain.off_grid
    # Two abutting tiles stay two boundaries: flatten no longer unions.
    assert chain.element_count() == 2

    # A `@cell` returning exact references keeps them live, so the returned
    # component stays off grid (issue #29); baking flattens it to the grid.
    returned = _off_grid_chain()
    assert returned.off_grid
    baked = returned.copy()
    baked.flatten_to_grid()
    assert not baked.off_grid
    assert baked.element_count() == 2

    # Placed on the grid by a holder, it is baked on the holder's return.
    holder = _on_grid_holder()
    assert not holder.off_grid


def test_add_ref_decides_off_grid_from_the_transform() -> None:
    """Plain `add_ref` needs no off-grid variant (issue #29):
    a Manhattan transform snaps to the grid as gdsfactory does, an all-angle
    one places exactly, and a reference joined to an exact port stays exact."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)
    tile = _tile()

    manhattan = gf.Component("manhattan")
    ref = manhattan.add_ref(tile, 0.0004, 0)
    assert ref["o1"].center == (0.0, 0.0), "a Manhattan origin snaps"
    ref.movex(0.0004)
    assert ref["o1"].center == (0.0, 0.0), "a Manhattan move snaps"
    assert not manhattan.off_grid

    turned = gf.Component("turned")
    first = turned.add_ref(tile, angle=30)
    assert not turned.off_grid, "a plain all-angle reference is baked at return"
    assert turned.has_settled_off_grid_placements
    end = first["o2"].center
    assert abs(end[0] - math.cos(math.radians(30))) < 1e-9
    assert abs(end[1] - 0.5) < 1e-9
    second = turned.add_ref(tile)
    second.connect("o1", first["o2"])
    joined = second["o1"].center
    assert all(abs(a - b) < 1e-9 for a, b in zip(joined, end)), (
        "joined exactly, no crack"
    )
    assert turned.off_grid, "a reference joined to an exact port stays exact"

    rotated = gf.Component("rotated")
    later = rotated.add_ref(tile)
    assert not rotated.off_grid
    later.rotate(45)
    assert not rotated.off_grid, "a plain all-angle rotation is baked at return"
    assert rotated.has_settled_off_grid_placements


def test_flatten_to_grid_bakes_only_off_grid_references() -> None:
    """Baking to the grid inlines only the references placed off grid; an
    on-grid sibling stays a reference, and an off-grid port alone bakes
    nothing (issue #29)."""
    store = os.path.join(tempfile.mkdtemp(), "store.gdsf")
    gf.open_store(store)
    tile = _tile()

    mixed = gf.Component("mixed")
    kept = mixed.add_ref(tile, 0, 2)
    mixed.add_ref(tile, angle=30)
    assert mixed.has_off_grid_placements
    mixed.flatten_to_grid()
    assert not mixed.has_off_grid_placements
    assert [i.name for i in mixed.insts] == [kept.name], (
        "the on-grid tile stays a reference"
    )

    reexport = gf.Component("reexport")
    bend = reexport.add_ref(gf.components.bend_euler_all_angle(angle=37))
    reexport.add_port("o2", port=bend["o2"])
    assert reexport.off_grid and not reexport.has_off_grid_placements
    reexport.flatten_to_grid()
    assert len(reexport.insts) == 1, "an off-grid port alone bakes nothing"


def test_plot_renders_png_bytes(tmp_path: pathlib.Path) -> None:
    """`plot` rasterizes a component in-process."""
    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("plot_me")
    component.add_rectangle((1, 0), -5.0, -3.0, 5.0, 3.0)
    out = tmp_path / "plot.png"
    png = gf.plot(component, out=out, show=False)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert out.read_bytes() == png
    assert png[16:20] == (800).to_bytes(4, "big"), "the default width"
    assert png[20:24] == (600).to_bytes(4, "big"), "the default height"


def test_plot_bytes_carry_a_compact_repr(tmp_path: pathlib.Path) -> None:
    """The PNG is still `bytes`, but its `repr` is a size label.

    A notebook cell ending in `c.plot()` would otherwise render the whole image
    again as a Python bytes literal under the inline picture.
    """
    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("plot_repr")
    component.add_rectangle((1, 0), -5.0, -3.0, 5.0, 3.0)
    png = gf.plot(component, width=64, height=48, show=False)
    assert isinstance(png, bytes)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert repr(png) == "<PNG 64x48>"


def test_plot_displays_through_a_rich_repr(tmp_path: pathlib.Path) -> None:
    """A displaying `plot` returns a rich `_Png`.

    The notebook shows the picture through `_repr_png_`/`_repr_html_` rather
    than an eager `display()`; `show=False` (or `out=`) gives the plain bytes.
    """
    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("plot_repr_display")
    component.add_rectangle((1, 0), -5.0, -3.0, 5.0, 3.0)
    shown = gf.plot(component)
    assert isinstance(shown, bytes)
    assert shown._repr_png_() == bytes(shown)
    assert shown._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "data:image/png;base64," in shown._repr_html_()


def test_a_plot_carries_its_layout_for_the_layer_selector(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A displaying `plot` carries its layout and render options.

    The gdsfactory10 notebook pane draws `application/vnd.gdsf.layout+json` with a
    layer selector; the PNG and `<img>` stay for every other front end, and a
    layout over the cap rides as a picture only.
    """
    import base64

    from gdsfactory import _show

    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("plot_layout_bundle")
    component.add_rectangle((1, 0), -5.0, -3.0, 5.0, 3.0)
    component.add_rectangle((2, 0), -1.0, -1.0, 1.0, 1.0)
    shown = gf.plot(component, width=320, height=200, theme="light")
    mime = shown._repr_mimebundle_()
    assert mime is not None
    layout = mime["application/vnd.gdsf.layout+json"]
    # The active PDK's layer stack rides along for the `mesh_order` draw order.
    options = dict(layout["options"])
    layer_stack = options.pop("layer_stack")
    assert isinstance(layer_stack, str)
    assert json.loads(layer_stack)["layers"]
    # So do its layer views, naming every layer its layer map names, so the
    # pane's chips read names rather than `L1/0`.
    layer_views = options.pop("layer_views")
    assert isinstance(layer_views, str)
    views = json.loads(layer_views)["layer_views"]
    named = {tuple(view["layer"]) for view in views.values() if "layer" in view}
    assert {(1, 0), (2, 0)} <= named
    assert options == {"theme": "light", "width": 320, "height": 200}
    gds = base64.b64decode(layout["gds"])
    assert gds[2:4] == b"\x00\x02", "a GDS HEADER record"
    bundle = shown._bundle()
    assert base64.b64decode(bundle["image/png"]) == bytes(shown)
    assert "data:image/png;base64," in bundle["text/html"]
    assert gf.plot(component, show=False).__class__ is _show._Png

    monkeypatch.setattr(_show, "_LAYOUT_LIMIT", 10)
    assert gf.plot(component)._repr_mimebundle_() is None


def test_plot_resolves_the_technology_once_per_plot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gdsfactory import _show, pdk
    from gdsfactory.technology import LayerLevel, LayerMap, LayerStack

    c = gf.Component()
    c.add_rectangle((31, 0), 0, 0, 2, 1)
    stack = LayerStack(
        layers={"core": LayerLevel(layer="WG"), "metal": LayerLevel(layer="M1")}
    )
    calls = 0
    rendered = []

    def select() -> gf.Technology:
        nonlocal calls
        calls += 1
        return gf.Technology(
            layers=LayerMap("kit", WG=(30 + calls, 0), M1=(40 + calls, 1)),
            layer_stack=stack,
        )

    def render(session: object, component: object, options: str) -> bytes:
        rendered.append(json.loads(json.loads(options)["layer_stack"])["layers"])
        return b"png"

    monkeypatch.setattr(pdk, "get_technology", select)
    monkeypatch.setattr(_show, "_render_png", render)
    gf.plot(c, show=False)
    gf.plot(c, layer_stack=stack, show=False)
    assert calls == len(rendered) == 2
    for i, layers in enumerate(rendered, start=1):
        assert layers["core"]["layer"] == [30 + i, 0]
        assert layers["metal"]["layer"] == [40 + i, 1]


def test_plot_keeps_unresolved_stack_names() -> None:
    from gdsfactory import _show
    from gdsfactory.technology import LayerMap

    tech = gf.Technology(layers=LayerMap("kit", WG=(31, 0)))
    layer = {"layer1": {"layer": "WG"}, "layer2": "UNKNOWN"}
    stack = {"layers": {"core": {"derived_layer": layer}}}
    assert json.loads(_show._layer_stack_json(stack, None)) == stack
    data = json.loads(_show._layer_stack_json(stack, tech))
    assert data["layers"]["core"]["derived_layer"] == {
        "layer1": {"layer": [31, 0]},
        "layer2": "UNKNOWN",
    }


def test_plot_names_layers_from_the_layer_map() -> None:
    """A layer the views do not style is named after the technology's layer map."""
    from gdsfactory import _show

    class Layers:
        def items(self) -> list[tuple[str, tuple[int, int]]]:
            return [("WG", (1, 0)), ("SLAB", (2, 0)), ("CORE", (1, 0))]

    views = {"layer_views": {"Waveguide": {"layer": [1, 0], "fill_color": "red"}}}
    named_views = _show._named_layer_views(json.dumps(views), Layers())
    assert named_views is not None
    doc = json.loads(named_views)
    assert doc["layer_views"] == {
        "Waveguide": {"layer": [1, 0], "fill_color": "red"},
        "SLAB": {"layer": [2, 0]},
    }, "a view's name wins, and an alias of a named layer adds nothing"
    map_views = _show._named_layer_views(None, Layers())
    assert map_views is not None
    doc = json.loads(map_views)
    assert doc["layer_views"] == {"WG": {"layer": [1, 0]}, "SLAB": {"layer": [2, 0]}}
    assert _show._named_layer_views(None, None) is None


def test_a_bare_component_displays_as_its_plot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cell ending in a bare `c` shows the plot's bundle."""
    from gdsfactory import _show

    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("bare_repr")
    component.add_rectangle((1, 0), 0, 0, 2.0, 1.0)
    bundle = component._repr_mimebundle_()
    assert bundle is not None
    assert set(bundle) == {"image/png", "text/html", "application/vnd.gdsf.layout+json"}

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no renderer")

    monkeypatch.setattr(_show, "_render_png", broken)
    assert component._repr_mimebundle_() is None, "a failed render falls back to repr"


def test_show_targets_dispatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`show` dispatches on `target`."""
    import pytest

    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("show_targets")
    component.add_rectangle((1, 0), 0, 0, 2.0, 1.0)

    synced = []
    # `show` lives in `gdsfactory._show`; patch it there.
    from gdsfactory import _show

    monkeypatch.setattr(
        _show,
        "klayout_sync",
        lambda value, **options: synced.append(options) or "synced",
    )
    assert gf.show(component, target="klayout") == "synced"
    assert synced[-1]["keep_position"] is True

    with pytest.raises(ValueError):
        gf.show(component, target="nope")

    # The host path is taken when the store holds the component and a running
    # host answers; otherwise the standalone viewer is used.
    monkeypatch.setattr(_show, "_app_show_realization", lambda cell, **kw: True)
    monkeypatch.setattr(_show, "_stored_cell_name", lambda value: "show_targets$1")
    assert gf.show(component) == "show_targets$1"

    monkeypatch.setattr(_show, "_app_show_realization", lambda cell, **kw: False)
    monkeypatch.setattr(
        _show,
        "_show_standalone",
        lambda value, *, layer_stack=None, wait=False, connectivity=None: "standalone",
    )
    assert gf.show(component) == "standalone"


def test_show_passes_klayout_options_as_gdsfactory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`show` and `Component.show` take gdsfactory's KLayout options for the
    `"klayout"` target, warn when another target is asked to use them, and
    drop the options with no gdsfactory10 counterpart with a `GdsfDivergenceWarning`."""
    import json
    import warnings

    import pytest
    from gdsfactory import _show
    from gdsfactory._migration import GdsfDivergenceWarning

    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("show_options")
    component.add_rectangle((1, 0), 0, 0, 2.0, 1.0)
    rdb = tmp_path / "drc.lyrdb"
    rdb.write_text("<report-database/>")

    sent = []
    monkeypatch.setattr(_show, "_klayout_sync", lambda *args: sent.append(args))

    layout = component.show(
        target="klayout",
        lyrdb=rdb,
        technology="tech",
        keep_position=False,
        file_format="oas",
    )
    path, keep_position, extra = sent[-1]
    assert isinstance(layout, str)
    assert path == layout and layout.endswith(".oas") and os.path.isfile(layout)
    assert keep_position is False
    assert json.loads(extra) == {"lyrdb": os.path.realpath(rdb), "technology": "tech"}

    # set_technology=False keeps the technology out of the message, as
    # gdsfactory's.
    gf.show(component, target="klayout", technology="tech", set_technology=False)
    assert len(sent[-1]) == 2

    # A missing report database is gdsfactory's ValueError.
    with pytest.raises(ValueError, match="is not a File"):
        gf.show(component, target="klayout", lyrdb=tmp_path / "missing.lyrdb")

    monkeypatch.setattr(_show, "_show_matplotlib", lambda value: "plotted")
    with pytest.warns(GdsfDivergenceWarning, match="ignores technology"):
        assert gf.show(component, target="matplotlib", technology="tech") == "plotted"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert gf.show(component, target="matplotlib") == "plotted"

    for name in ("markers", "save_options", "library_save_options", "use_libraries"):
        with pytest.warns(GdsfDivergenceWarning, match=name):
            gf.show(component, target="klayout", **{name: None})


def test_a_stored_component_is_named_by_its_real_key(tmp_path: pathlib.Path) -> None:
    """`_stored_cell_name` reads `Component.key` as the property it is.

    `Component.key` is a property returning an `int`, not a method, so a
    `callable(key)` test would return `None` for every store-backed component
    and `show()` could never reach a running host.
    """
    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = demo_straight(length=1.0)
    assert not callable(component.key)
    assert gf._stored_cell_name(component) == component.cell_name()

    # A hand-built component is not in the store, so it cannot be named in it.
    hand_built = gf.Component("hand_built")
    hand_built.add_rectangle((1, 0), 0, 0, 2.0, 1.0)
    assert gf._stored_cell_name(hand_built) is None
    assert gf._stored_cell_name("layout.gds") is None


def test_a_component_in_another_library_store_is_named(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A component realized into another library's store is still showable.

    In a project, `gf.c.*` realizes into `.gdsf/stores/gdsfactory` while the
    current store is the project's own library; `show()` must
    check the component's store, or it never reaches the running host.
    """
    from gdsfactory import _session

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    monkeypatch.chdir(project)
    gf.open_store(os.path.join(project, ".gdsf", "stores", "mine"))
    token = _session._activate_library_store("other", str(project), force=True)
    try:
        component = demo_straight(length=1.25)
    finally:
        _session._restore_library_store(token)
    assert component.store_path is not None
    assert component.store_path.endswith(os.path.join("stores", "other"))
    assert not _session._store().path.endswith("other")
    assert gf._stored_cell_name(component) == component.cell_name()
    assert _session._store().path.endswith("mine"), "the current store is restored"


def test_the_default_store_is_the_project_store(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before `open_store`, the SDK uses the project's default library store
    under `.gdsf/stores/<default_library>`.
    """
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    monkeypatch.chdir(project)
    assert gf._default_store_path() == os.path.join(
        str(project), ".gdsf", "stores", "gdsfactory"
    )

    nested = project / "pkg" / "sub"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    assert gf._default_store_path() == os.path.join(
        str(project), ".gdsf", "stores", "gdsfactory"
    )

    # Outside any project there is nothing to share, so a temporary store.
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    assert gf._default_store_path() == os.path.join(
        tempfile.gettempdir(), "gdsf-python-store.gdsf"
    )


def test_the_app_show_channel_speaks_mcp(tmp_path: pathlib.Path) -> None:
    """The show channel sends the MCP handshake and the tool call."""
    import json
    import socket
    import threading

    store = os.path.join(tmp_path, "store.gdsf")
    gf.open_store(store)
    os.makedirs(store, exist_ok=True)
    received = []

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    with open(os.path.join(store, "app.json"), "w") as handle:
        json.dump({"port": port, "pid": os.getpid()}, handle)

    def serve() -> None:
        connection, _ = server.accept()
        reader = connection.makefile("rb")
        initialize = json.loads(reader.readline())
        received.append(initialize)
        connection.sendall(
            (
                json.dumps({"jsonrpc": "2.0", "id": initialize["id"], "result": {}})
                + "\n"
            ).encode()
        )
        initialized = json.loads(reader.readline())
        received.append(initialized)
        call = json.loads(reader.readline())
        received.append(call)
        connection.sendall(
            (
                json.dumps(
                    {"jsonrpc": "2.0", "id": call["id"], "result": {"content": []}}
                )
                + "\n"
            ).encode()
        )
        connection.close()
        server.close()

    worker = threading.Thread(target=serve)
    worker.start()
    assert gf._app_show_realization("probe$1") is True
    worker.join()

    assert received[0]["method"] == "initialize"
    assert received[1]["method"] == "notifications/initialized"
    assert received[2]["method"] == "tools/call"
    assert received[2]["params"] == {
        "name": "show_realization",
        "arguments": {"realization": "probe$1"},
    }


def test_a_refused_tool_call_falls_back(tmp_path: pathlib.Path) -> None:
    """An MCP tool error is a refusal, so `show` must fall back.

    A host reports a failed command as `isError: true` on the *result*, not a
    JSON-RPC error; treating that as success would report a host that refused
    the cell as having shown it, and the standalone viewer would never open.
    """
    import json
    import socket
    import threading

    store = os.path.join(tmp_path, "store.gdsf")
    gf.open_store(store)
    os.makedirs(store, exist_ok=True)

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    with open(os.path.join(store, "app.json"), "w") as handle:
        json.dump({"port": port, "pid": os.getpid()}, handle)

    def serve() -> None:
        connection, _ = server.accept()
        reader = connection.makefile("rb")
        initialize = json.loads(reader.readline())
        connection.sendall(
            (
                json.dumps({"jsonrpc": "2.0", "id": initialize["id"], "result": {}})
                + "\n"
            ).encode()
        )
        reader.readline()
        call = json.loads(reader.readline())
        connection.sendall(
            (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": call["id"],
                        "result": {
                            "content": [
                                {"type": "text", "text": "no such realization"}
                            ],
                            "isError": True,
                        },
                    }
                )
                + "\n"
            ).encode()
        )
        connection.close()
        server.close()

    worker = threading.Thread(target=serve)
    worker.start()
    assert gf._app_show_realization("probe$1") is False
    worker.join()


def test_matplotlib_target_needs_matplotlib(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`target='matplotlib'` imports matplotlib lazily."""
    import pytest

    gf.open_store(os.path.join(tmp_path, "store.gdsf"))
    component = gf.Component("show_matplotlib")
    component.add_rectangle((1, 0), 0, 0, 2.0, 1.0)

    import builtins

    real_import = builtins.__import__

    def refuse(
        name: str,
        globals: dict[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match="matplotlib"):
        gf.show(component, target="matplotlib")


def test_the_spec_resolvers_match_gdsfactory() -> None:
    """The spec resolvers take gdsfactory's dict spec, not a flat one.

    `get_component`, `get_cell` and `get_cross_section` read the name under
    `component`/`function`/`cross_section` and the spec's own settings **nested**
    under `settings`, as gdsfactory's do ([gdsfactory/pdk.py]); they reject a key
    gdsfactory does not know, `kwargs` override the spec's settings and the
    `settings` argument overrides both. A `gdsfactory.`-namespaced name falls
    back to its leaf, which is all gdsfactory keeps of a dotted path.
    """
    import pytest

    def length(component: gf.Component) -> float:
        return component.settings.model_dump()["length"]

    # a cross-section spec: the name is required, and the settings are nested
    spec_xs = {"cross_section": "strip", "settings": {"width": 2}}
    assert gf.get_cross_section(spec_xs).width == 2.0
    with pytest.raises(ValueError, match="cross_section name is required"):
        gf.get_cross_section({"settings": {"width": 1}})
    with pytest.raises(ValueError, match="expects a CrossSectionSpec"):
        gf.get_cross_section(42)  # ty: ignore[invalid-argument-type] - exercise runtime rejection

    # a profile replaces its width and nothing else
    profile = gf.cross_section.cross_section(width=1.0, layer=999)
    assert gf.get_cross_section(profile, width=2.0).width == 2.0
    with pytest.raises(ValueError, match="Only width"):
        gf.get_cross_section(profile, radius=20)

    # a component spec: `kwargs` beat the spec's settings, the `settings`
    # argument beats both, and the spec is not written back into
    spec: dict[str, object] = {"component": "straight", "settings": {"length": 5}}
    assert length(gf.get_component(spec)) == 5
    assert length(gf.get_component(spec, length=20)) == 20
    assert length(gf.get_component(spec, settings={"length": 7}, length=20)) == 7
    assert spec == {"component": "straight", "settings": {"length": 5}}
    with pytest.raises(ValueError, match="Invalid setting 'bogus'"):
        gf.get_component({"component": "straight", "bogus": 1})
    # neither "component" nor "function" is given
    with pytest.raises(ValueError):
        gf.get_component({"settings": {"length": 1}})

    # a dotted path resolves, and a foreign namespace falls back to its leaf
    dotted: dict[str, object] = {
        "function": "gdsfactory.components.waveguides.straight.straight",
        "settings": {"length": 3},
    }
    assert length(gf.get_component(dotted, length=9)) == 9
    assert gf.get_cell({"function": "gdsfactory.components.straight"})() is not None

    # a cell spec binds its settings onto the factory it returns
    cell_spec = {"function": "straight", "settings": {"length": 5}}
    assert length(gf.get_cell(cell_spec)()) == 5
    assert length(gf.get_cell(cell_spec, length=20)()) == 20
    assert cell_spec == {"function": "straight", "settings": {"length": 5}}
    with pytest.raises(ValueError, match="Invalid setting 'bogus'"):
        gf.get_cell({"function": "straight", "bogus": 1})
    # only "function" names a cell, as gdsfactory's does
    with pytest.raises(ValueError):
        gf.get_cell({"component": "straight"})


def test_get_cell_resolves_references_and_components() -> None:
    """A cell setting read back is a reference or a built cell; both name a factory."""
    pad = gf.components.pad(size=(20, 30))
    reference = dict(pad.reference or {})
    for spec in (reference, pad):
        assert gf.get_cell(spec)().bbox == pad.bbox
        assert gf.get_cell(spec, size=(5, 5))().xsize == 5
    drawn = gf.Component()
    drawn.add_polygon([(0, 0), (3, 0), (3, 2)], layer=(1, 0))
    assert gf.get_cell(drawn)() is drawn
    with pytest.raises(ValueError, match="not a cell reference"):
        gf.get_cell(gf.cross_section.strip().port_reference())


@pytest.mark.parametrize("name", ["pad_array", "via_stack", "via_stack_with_offset"])
def test_a_netlist_keeps_the_settings_of_a_nested_cell(name: str) -> None:
    from functools import partial

    via = partial(gf.components.via, layer=(44, 0), size=(1, 1), pitch=3, enclosure=0.5)
    settings: dict[str, dict[str, object]] = {
        "pad_array": {"pad": partial(gf.components.pad, size=(20, 20)), "columns": 2},
        "via_stack": {"layers": ("M1", "M2"), "vias": (via, None), "size": (20, 20)},
        "via_stack_with_offset": {
            "layers": ("M1", "M2"),
            "vias": (via, None),
            "size": (20, 20),
        },
    }
    parent = gf.Component()
    parent.add_ref(getattr(gf.components, name)(**settings[name]))
    read = gf.read.from_yaml(parent.get_netlist(on_dangling_port="ignore"))
    assert {layer: read.area(layer) for layer in read.layers} == {
        layer: parent.area(layer) for layer in parent.layers
    }


def test_get_component_resolves_a_recorded_cell_reference() -> None:
    """gdsfactory10's own serialized cell reference resolves, as a name does.

    A cell setting or a circuit records a cell as `{kind: cell, definition,
    params}`; `get_component` accepts it, at the recorded
    parameters, with `kwargs` and `settings=` overriding them in turn.
    """
    import pytest

    store = os.path.join(tempfile.mkdtemp(), "cell_ref.gdsf")
    gf.open_store(store)

    @gf.cell
    def child(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("child")
        component.add_rectangle((1, 0), 0, -0.25, length, 0.25)
        return component

    def length(component: gf.Component) -> float:
        return component.settings.model_dump()["length"]

    reference: dict[str, object] = {
        "kind": "cell",
        "definition": child.cell_name,
        "params": {"length": 2.0},
    }
    assert length(gf.get_component(reference)) == 2.0
    assert length(gf.get_component(reference, length=3.0)) == 3.0
    assert (
        length(gf.get_component(reference, settings={"length": 4.0}, length=3.0)) == 4.0
    )
    # the PDK's own resolver accepts it too
    assert length(gf.pdk.get_component(reference, length=5.0)) == 5.0

    # an anonymous, content-addressed cell is its parameters: the store holds
    # it, and an override is a `ValueError` rather than a silent drop
    anonymous = gf.Component("anonymous")
    anonymous.add_rectangle((2, 0), 0, -1.0, 1.0, 1.0)
    bare = gf._param(anonymous)
    assert isinstance(bare["definition"], str)
    assert bare["kind"] == "cell" and bare["definition"].count("@") == 1
    assert gf.get_component(bare).area() == anonymous.area()
    with pytest.raises(ValueError, match="anonymous cell"):
        gf.get_component(bare, length=1.0)

    # a cross-section reference is not a cell reference
    with pytest.raises(ValueError, match="not a cell reference"):
        gf.get_component(
            {"kind": "cross_section", "definition": "refs.demo_strip", "params": {}}
        )


def test_a_cross_section_spec_reaches_the_drawing() -> None:
    """gdsfactory's dict spec draws where a name does.

    `extrude` and the geometry helpers route every `CrossSectionSpec` through
    `get_cross_section`, so a spec dict is not passed to the Rust binding (which
    takes a `CrossSection`).
    """
    named = gf.components.straight(length=5, cross_section="strip")
    spec = gf.components.straight(
        length=5, cross_section={"cross_section": "strip", "settings": {"width": 1.0}}
    )
    assert [port.width for port in spec.ports] == [1.0, 1.0]
    assert (
        spec.area()
        == gf.components.straight(length=5, cross_section="strip", width=1.0).area()
    )
    assert named.area() == 2.5, "the spec really widened it"


def test_the_netlist_writes_fqns_and_a_lossy_leaf() -> None:
    """An instance's `component` is the factory's fully qualified name.

    `component_names="leaf"` writes its leaf instead and warns: a leaf is
    resolved against the open project, so that export is lossy
    and reading it back can land on a different cell. A value that is neither is
    a `ValueError`.
    """
    import pytest
    from gdsfactory._migration import GdsfDivergenceWarning

    component = gf.components.add_termination()
    fqn = component.get_netlist()
    first = next(iter(fqn["instances"].values()))["component"]
    assert first.startswith("gdsfactory."), first

    with pytest.warns(GdsfDivergenceWarning):
        leaf = component.get_netlist(component_names="leaf")
    assert (
        next(iter(leaf["instances"].values()))["component"] == first.rsplit(".", 1)[-1]
    )

    # the default is the fully qualified name, and the module function forwards
    from gdsfactory.get_netlist import get_netlist

    assert get_netlist(component)["instances"] == fqn["instances"]
    with pytest.raises(ValueError, match="component_names expects"):
        component.get_netlist(component_names="bogus")


def _canonical_netlist(netlist: dict[str, object]) -> dict[str, object]:
    """A netlist with each net unordered, and the net list sorted.

    The two ends of a net are a **set**, and the list of nets is not ordered: a
    rebuild may walk the same connectivity in another order and name each pair
    from the other end. Both are normalised away here; everything else is
    compared as it is.
    """
    import copy

    canonical = copy.deepcopy(netlist)
    nets = canonical.get("nets")
    if nets is not None:
        assert isinstance(nets, (tuple, list))
        # A net is a **set** of instance terminals, and the list is not ordered:
        # order each pair's two ends and sort the list, so the same connectivity
        # written in another walk order compares equal.
        ordered = [
            {
                **entry,
                "p1": min(str(entry.get("p1")), str(entry.get("p2"))),
                "p2": max(str(entry.get("p1")), str(entry.get("p2"))),
            }
            for entry in nets
        ]
        canonical["nets"] = tuple(
            sorted(ordered, key=lambda entry: (entry["p1"], entry["p2"]))
        )
    connections = canonical.get("connections")
    if isinstance(connections, dict):
        canonical["connections"] = {
            min(str(key), str(value)): max(str(key), str(value))
            for key, value in connections.items()
        }
    return canonical


def test_the_netlist_round_trips() -> None:
    """A factory-composed cell's netlist round-trips.

    `get_netlist -> from_yaml -> get_netlist` is an identity for every cell whose
    instances are **factory references**.

    A cell that places an anonymous realization is not in this test:
    `compass@29dbb4cc4d76ec90` is what an impl the factory body called directly
    leaves behind, so no factory is recorded and the content address is the only
    name it has. That part of the hierarchy is the factory's own business — the
    recursive netlist leaves it out too — and the factory it belongs to builds
    itself without it.

    The seven named below are the known exceptions: their `nets`/`connections`
    pairs come back in the other orientation, which the two-terminal case of
    `gdsf-schematic-adapters` canonicalises and a longer chain does not.
    """
    from gdsfactory.get_factories import get_cells

    # A longer chain's net pairs are a chain, not a set, and its orientation is
    # whatever the circuit recorded; the net is the same either way.
    composed, identical = set(), set()
    for name, factory in sorted(get_cells([gf.components]).items()):
        try:
            first = factory().get_netlist()
        except Exception:
            continue
        components = [
            str(instance.get("component", ""))
            for instance in (first.get("instances") or {}).values()
        ]
        # A content address (`taper@e21…`) and a `component_functions.` name are
        # both *not* `gdsfactory.components` factories: the first has no factory
        # recorded, the second names an implementation that a netlist cannot
        # resolve. Only a factory reference is this test's subject.
        if any(
            "@" in component or "component_functions." in component
            for component in components
        ):
            continue
        composed.add(name)
        try:
            if _canonical_netlist(
                gf.read.from_yaml(first).get_netlist()
            ) == _canonical_netlist(first):
                identical.add(name)
        except Exception:
            pass
    assert composed, "no factory-composed cell found"
    # Every one of them, with no exception list: 324 of 324 when this was
    # written, up from 127 composed before the composition sweep. The three that used to
    # fail were a parameter parsed one ulp off (serde_json without
    # `float_roundtrip`, so `1.8499999999999999` came back as `1.85` and the
    # artifact's key differed), an instance with no module path, and five whose
    # interface ports depended on the order a net was walked.
    assert composed == identical, sorted(composed - identical)
    print(f"factory-composed {len(composed)}, round-tripping {len(identical)}")


def test_a_factory_reference_round_trips() -> None:
    """A netlist that *references* a factory round-trips, whatever its interior.

    This is what the format is for. A reference is a factory name and its
    settings — a closed expression — so the child's own body never has to be
    representable: `via_stack` is built from anonymous compasses and round-trips
    through a parent that places it, which is how every factory here is checked.

    Two bugs were found here rather than by reasoning: a cell that is already its
    own content address had the hash appended again on each round trip
    (`rectangle@15d2…` -> `rectangle@15d2…@15d2…`), and a factory's `**kwargs`
    bag was recorded as a setting - written as the list of its keys, read back as
    `kwargs: ["kwargs"]`. Both are fixed, and no factory is known to fail.
    """
    from gdsfactory.get_factories import get_cells

    failures, checked = set(), 0
    for name, factory in sorted(get_cells([gf.components]).items()):
        try:
            child = factory()
        except Exception:
            continue
        parent = gf.Component("parent")
        parent << child
        try:
            first = parent.get_netlist()
            checked += 1
            if _canonical_netlist(
                gf.read.from_yaml(first).get_netlist()
            ) != _canonical_netlist(first):
                failures.add(name)
        except Exception:
            failures.add(name)
    assert checked > 300, checked
    assert not failures, sorted(failures)


def test_mapping_parameter_declarations_are_distinct_from_sequences() -> None:
    import inspect
    from typing import Annotated

    from gdsfactory._params import _canonical_arguments

    def factory(
        symbols: dict[str, float] = {"a": 1.0},
        aliases: dict[str, str] = None,
        points: tuple[float, float] = (1.0, 2.0),
    ) -> None:
        pass

    specs = gf._param_specs(inspect.signature(factory))
    types = {name: ty for name, ty, *_ in specs}
    assert types == {"symbols": "map", "aliases": "map", "points": "sequence"}
    assert specs[0][3] == {"a": 1.0}
    annotated = inspect.Signature(
        [
            inspect.Parameter(
                "settings",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=Annotated[dict[str, float], (0, 1)],
            )
        ]
    )
    assert gf._param_specs(annotated)[0][1] == "map"
    bound = inspect.signature(factory).bind(symbols={"a": 2.0})
    _canonical_arguments(bound, specs)
    assert bound.arguments["symbols"] == {"a": 2.0}
    bound = inspect.signature(factory).bind(symbols=(1.0, 2.0))
    import pytest

    with pytest.raises(TypeError, match="mapping parameter"):
        _canonical_arguments(bound, specs)


def test_unknown_parameter_reference_kinds_are_rejected() -> None:
    import pytest

    component = gf.Component()
    with pytest.raises((TypeError, ValueError)):
        component.reference = {
            "kind": "materializer",
            "definition": "test.route",
            "params": {},
        }


def test_a_mapping_parameter_records_its_values() -> None:
    """A dict parameter is keyed by its values, not by its keys.

    It used to extract as a sequence of its keys — a dict is iterable — so two
    calls differing only inside the dict shared a cell key and the second
    returned the first's component (the internal deferred-decisions log entry 18).
    """
    import gdsfactory as gf

    @gf.cell
    def pick(symbols: "dict[str, float]" = {"a": 1.0}) -> gf.Component:
        component = gf.Component()
        component.add_polygon([(0, 0), (0, symbols["a"]), (10, 10)], layer=(1, 0))
        return component

    one = pick(symbols={"a": 1.0})
    two = pick(symbols={"a": 2.0})
    assert one.key != two.key, "two different mappings share a cell key"
    assert one.settings["symbols"] == {"a": 1.0}
    assert two.settings["symbols"] == {"a": 2.0}


def test_add_port_accepts_a_cross_section_dict_spec() -> None:
    """Every dict form of a cross-section spec builds a port.

    gdsfactory's dict spec has no `kind`, and the Rust resolver used to take its
    mapping branch and recurse on what `_rehydrate` handed back — which is the
    dict itself — so the stack overflowed and the process **segfaulted** rather
    than raising (the internal deferred-decisions log entry 14).
    """
    import gdsfactory as gf

    for spec in (
        {"cross_section": "strip"},
        {"cross_section": "strip", "settings": {"width": 0.4}},
        {"cross_section": "metal3", "settings": {"width": 10}},
    ):
        component = gf.Component()
        component.add_port("p", x=0, y=0, angle=0, cross_section=spec)
        assert component.ports["p"].width > 0


def test_a_recursive_region_op_reads_through_but_leaves_the_child_alone() -> None:
    """`fix_spacing` reads a child's region and writes what the repair adds into
    the parent; the child is never touched and nothing is copied out of it.

    gdsfactory's own read resolves through references *and* strips them
    (`remove_layers` recurses by default), so a shared cell is emptied in place
    (the internal deferred-decisions log entry 23). gdsfactory10's realizations are shared and
    immutable, so the recursive read comes from a flattened copy and only the
    parent's own elements are written.
    """
    import gdsfactory as gf

    layer = (1, 0)
    child = gf.components.straight(length=10, width=1)
    before = child.area(layer)

    parent = gf.Component()
    parent << child
    parent.fix_spacing(layer=layer, min_space=1.0)
    assert child.area(layer) == before, "the child was modified"
    assert not parent.polygons(layer), "a legal layer is not rewritten"
    later = gf.Component()
    later << child
    assert later.area(layer) == before, "a later user sees a modified child"

    @gf.cell
    def narrow() -> gf.Component:
        gap = gf.Component()
        gap.add_rectangle(layer, 0, 0, 10, 1)
        gap.add_rectangle(layer, 10.05, 0, 20, 1)
        return gap

    held = narrow().polygons(layer)
    parent = gf.Component()
    parent << narrow()
    parent.fix_spacing(layer=layer, min_space=1.0)
    assert narrow().polygons(layer) == held, "the child was modified"
    # The fill lands on the parent; a flattened copy of the child does not.
    assert len(parent.polygons(layer)) == 1
    assert parent.area(layer) == pytest.approx(20.0)

    plain = gf.Component()
    plain << narrow()
    plain.fix_spacing(layer=layer, min_space=1.0, recursive=False)
    assert not plain.polygons(layer), "the own-shapes read stops at this cell"
    assert plain.area(layer) == pytest.approx(19.95), "the child still draws"


def test_an_instances_ports_follow_its_parameters() -> None:
    """A port set is per **parameter set**, so an array's is its elements'.

    The circuit editor resolves an instance's interface with
    `contract(definition, &instance.params)`, and the store answers that from the
    realized cell (`realized_interface`), so nothing caches a definition's ports:
    `columns=3` and `columns=6` are two different interfaces.
    """
    import gdsfactory as gf

    pad = gf.components.pad()
    three = gf.components.array(pad, columns=3, rows=1, add_ports=True)
    six = gf.components.array(pad, columns=6, rows=1, add_ports=True)
    assert len(three.insts) == len(six.insts) == 1, "an array is one placement"
    assert len(three.ports) == 3 * len(pad.ports)
    assert len(six.ports) == 6 * len(pad.ports)


def test_fill_tiles_a_shared_cell_over_a_region() -> None:
    """`fill` is a **reference tiling**, not region arithmetic.

    It reads the region recursively through a flattened copy — so a layer drawn
    by a placed child counts — and adds a reference to the shared fill cell
    where the cell's bbox fits, one array per row run. It never edits a child;
    `fill_regions` (a KLayout `Region`) is refused.
    """
    import gdsfactory as gf

    @gf.cell
    def tile() -> gf.Component:
        c = gf.Component()
        c << gf.components.rectangle(layer=(2, 0), size=(1, 1))
        return c

    # The filled layer is drawn by a placed **child**: the read is recursive.
    parent = gf.Component()
    parent << gf.components.rectangle(layer=(1, 0), size=(20, 20), centered=False)
    parent.fill(fill_cell=tile, fill_layers=[((1, 0), 0)], x_space=1, y_space=1)
    assert parent.area((2, 0)) == 100, "10x10 tiles of 1x1 in a 20x20 region"
    assert len(parent.insts) < 50, "a row run is one array, not one ref per cell"

    try:
        parent.fill(fill_cell=tile(), fill_layers=[], fill_regions=[(object(), 0)])
    except ValueError as error:
        assert "KLayout Region" in str(error)
    else:
        raise AssertionError("a non-empty fill_regions must be refused")


def _fill_scene(noise: bool) -> tuple[gf.Component, Callable[[], gf.Component]]:
    """A hierarchy of rotated and arrayed children, with optional bulk on an unrelated layer."""
    import gdsfactory as gf

    @gf.cell
    def tile() -> gf.Component:
        c = gf.Component()
        c << gf.components.rectangle(layer=(3, 0), size=(1, 1))
        return c

    @gf.cell
    def leaf() -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (9, 0), (9, 4), (0, 4)], layer=(1, 0))
        c.add_polygon([(3, 1), (4, 1), (4, 2), (3, 2)], layer=(2, 0))
        if noise:
            c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(50, 0))
        return c

    @gf.cell
    def mid() -> gf.Component:
        c = gf.Component()
        ref = c << leaf()
        ref.rotate(90)
        ref.dmove((10, 0))
        if noise:
            c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(51, 0))
        return c

    @gf.cell
    def bulk() -> gf.Component:
        c = gf.Component()
        for i in range(20):
            c.add_polygon([(i, 0), (i + 0.5, 0), (i + 0.5, 1), (i, 1)], layer=(50, 0))
        return c

    top = gf.Component()
    top.add_polygon([(0, 0), (60, 0), (60, 40), (0, 40)], layer=(1, 0))
    arr = top << gf.components.array(
        mid(), rows=2, columns=3, row_pitch=14, column_pitch=20
    )
    arr.rotate(30)
    arr.dmove((25, 5))
    flip = top << mid()
    flip.mirror_x()
    flip.rotate(-90)
    flip.dmove((5, 35))
    if noise:
        top << gf.components.array(
            bulk(), rows=5, columns=5, row_pitch=30, column_pitch=30
        )
    return top, tile


def _fill_cells(component: gf.Component) -> list:
    flat = component.copy()
    flat.flatten()
    return sorted(
        tuple(map(tuple, poly.tolist() if hasattr(poly, "tolist") else poly))
        for poly in flat.get_polygons(merge=False)[(3, 0)]
    )


def test_fill_places_the_same_cells_whatever_other_layers_hold() -> None:
    """With a fixed grid origin, unrelated layers do not change the fill placements."""

    def fill(component: gf.Component, tile: Callable[[], gf.Component]) -> None:
        component.fill(
            fill_cell=tile,
            fill_layers=[((1, 0), 0.5)],
            exclude_layers=[((2, 0), 1.0)],
            x_space=1,
            y_space=1,
        )

    plain, tile = _fill_scene(noise=False)
    fill(plain, tile)
    noisy, tile = _fill_scene(noise=True)
    fill(noisy, tile)
    expected = _fill_cells(plain)
    assert len(expected) > 20, "the scene must take real fill"
    assert _fill_cells(noisy) == expected, "unrelated layers must not move the fill"

    # Bake the hierarchy without filtering before fill reads the same region.
    flat, tile = _fill_scene(noise=False)
    flat.flatten()
    fill(flat, tile)
    assert _fill_cells(flat) == expected


def test_area_measures_the_merged_region() -> None:
    """`Component.area` measures the **merged** region, like gdsfactory's
    `Region.merge`: a shape drawn twice over itself counts once, and
    overlapping shapes count their union."""
    import gdsfactory as gf

    c = gf.Component()
    square = [(0, 0), (0, 10), (10, 10), (10, 0)]
    c.add_polygon(square, layer=(1, 0))
    c.add_polygon(square, layer=(1, 0))
    assert c.area((1, 0)) == 100, "a coincident duplicate counts once"
    c.add_polygon([(5, 0), (5, 10), (15, 10), (15, 0)], layer=(1, 0))
    assert c.area((1, 0)) == 150, "10 x 10 plus a half-overlapping 10 x 10"


def test_a_path_is_geometry_by_its_stroke() -> None:
    """A `PATH` counts by its stroked width, everywhere geometry is read.

    The element stays a `Path` in storage, so export, render and `paths()` are
    unchanged; `area`, `polygons`, `get_polygons` and `boolean` see the region
    KLayout strokes.
    """
    import gdsfactory as gf

    store = os.path.join(tempfile.mkdtemp(), "path.gdsf")
    gf.open_store(store)

    layer = (42, 0)
    component = gf.Component("path_geometry")
    component.add_path(layer, 1.0, [(0, 0), (4.0, 0)])

    assert component.area(layer) == 4.0, "the 4 x 1 flush stroke"
    polygons = component.polygons(layer)
    assert len(polygons) == 1
    xs = [point[0] for point in polygons[0]]
    ys = [point[1] for point in polygons[0]]
    assert (min(xs), max(xs)) == (0.0, 4.0)
    assert (min(ys), max(ys)) == (-0.5, 0.5)
    assert layer in component.get_polygons(), "the dict accessor sees it"
    assert component.paths(layer) == [(1.0, [(0.0, 0.0), (4.0, 0.0)])], (
        "the centreline is kept"
    )

    # boolean sees the stroke: subtract the overlapping left half.
    overlap = gf.Component("overlap")
    overlap.add_rectangle(layer, 0.0, -0.5, 2.0, 0.5)
    cut = gf.boolean(component, overlap, "not", layer=layer)
    assert cut.area(layer) == 2.0

    # Round trip: the PATH itself survives and still strokes to the same area.
    out = os.path.join(tempfile.mkdtemp(), "path.gds")
    gf.write_gds([component], out, parameterized_names=False)
    read = gf.import_gds(out)
    assert read.paths(layer) == [(1.0, [(0.0, 0.0), (4.0, 0.0)])]
    assert read.area(layer) == 4.0


def test_explicit_free_spines_preserve_short_diagonals() -> None:
    import numpy as np

    np.testing.assert_array_equal(
        gf.route_spine((0, 0, 0), (6, 4, None), free=True), [[0, 0], [6, 4]]
    )
    np.testing.assert_array_equal(
        gf.route_spine((0, 0, 0), (6, 4, None), free=False), [[0, 0], [6, 0], [6, 4]]
    )
    np.testing.assert_array_equal(
        gf.route_spine((3, 2, None), (6, 4, 180), free=True), [[3, 2], [6, 4]]
    )


def test_reserved_junction_approaches_survive_free_endpoint_repair() -> None:
    import numpy as np
    import pytest

    points = gf.route_spine((0, 0, 0), (100, 20, None), free=True, to_direction="north")
    assert points[-2, 0] == points[-1, 0]
    assert points[-2, 1] > points[-1, 1]
    interior = [(20, 0), (40, 30), (60, 20)]
    points = gf.route_spine(
        (0, 0, 0), (100, 20, None), interior, free=True, to_direction="north"
    )
    assert points[-2, 0] == points[-1, 0]
    assert points[-2, 1] > points[-1, 1]
    assert any(np.array_equal(point, [40, 30]) for point in points)
    with pytest.raises(ValueError, match="junction direction"):
        gf.route_spine((0, 0, 0), (100, 20, None), to_direction="diagonal")


def test_dictionary_discriminators_remain_literal_parameters() -> None:
    from gdsfactory._params import _param

    @gf.cell
    def dictionary_cell(settings: dict = None) -> gf.Component:
        return gf.Component()

    for kind in ("custom", "cell", "cross_section", "map"):
        literal = {"kind": kind, "definition": "ordinary data", "params": {}}
        encoded = _param(literal)
        assert encoded == {"kind": "map", "entries": literal}
        assert gf._rehydrate(encoded) == literal
        component = dictionary_cell(settings=literal)
        assert component.settings["settings"] == literal
        assert gf._rehydrate([encoded]) == [literal]


def test_recorded_child_keeps_nested_references_and_literal_maps() -> None:
    @gf.xsection
    def nested_profile(width: "float" = 0.5) -> gf.CrossSection:
        return gf.CrossSection("nested_profile", [((1, 0), -width / 2, width / 2)])

    @gf.cell
    def child(xs: gf.CrossSection = None, settings: dict = None) -> gf.Component:
        return gf.Component()

    @gf.cell
    def parent(component: gf.Component = None) -> gf.Component:
        result = gf.Component()
        result.add_ref(component)
        return result

    literal = {"kind": "map", "entries": {"x": 1}}
    component = child(xs=nested_profile(), settings=literal)
    recorded = component.reference
    assert recorded is not None
    assert recorded["params"]["xs"]["kind"] == "cross_section"
    assert recorded["params"]["settings"] == {"kind": "map", "entries": literal}
    result = parent(component=component)
    assert result.reference is not None
    assert result.reference["params"]["component"] == recorded
    rebuilt = gf._rehydrate(result.reference)
    assert rebuilt.key == result.key


def test_profile_dictionary_parameters_are_decoded_once() -> None:
    @gf.xsection
    def dictionary_profile(settings: dict = None) -> gf.CrossSection:
        assert settings == {"kind": "map", "entries": {"x": 1}}
        return gf.CrossSection("dictionary_profile", [((1, 0), -0.25, 0.25)])

    profile = dictionary_profile(settings={"kind": "map", "entries": {"x": 1}})
    assert gf._rehydrate(profile.reference).reference == profile.reference
