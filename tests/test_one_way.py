"""The extension is a one-way layer.

The PyO3 extension imports nothing from `gdsfactory`; it owns the current
session, the factory registry and the wrapper values, and calls Python only
through a callable it was handed. Runs under `just python-test`.

"""

import json
import pathlib
import re

import gdsfactory as gf
from gdsfactory import _gdsf
from gdsfactory._gdsf import Session

SOURCES = pathlib.Path(__file__).resolve().parents[1] / "src"


def test_the_extension_imports_nothing_from_gdsfactory() -> None:
    needle = re.compile(r"""import\(\s*"gdsfactory""")
    offenders = [
        f"{path.relative_to(SOURCES)}:{number}"
        for path in sorted(SOURCES.rglob("*.rs"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if needle.search(line)
    ]
    assert offenders == []


def test_the_extension_owns_the_current_session(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    current = _gdsf.current_session()
    assert current is not None
    assert gf._store() is current
    assert current.path == str(tmp_path / "store.gdsf")


def test_a_directly_constructed_session_is_not_current(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "a.gdsf"))
    current = _gdsf.current_session()
    other = Session(str(tmp_path / "b.gdsf"))
    assert _gdsf.current_session() is current
    assert other is not current
    assert gf.kcl.dbu == 0.001


def test_the_factory_registry_is_the_extensions(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def registered(length: float = 1.0) -> gf.Component:
        component = gf.Component()
        component.add_polygon([(0, 0), (length, 0), (length, 1)], layer=(1, 0))
        return component

    assert _gdsf.factory(registered.cell_name, "cell") is registered
    assert _gdsf.factory(registered.cell_name, "xsection") is None
    assert registered.cell_name in _gdsf.factory_names("cell")


def test_a_stored_reference_rehydrates_in_the_extension(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def rehydrated(length: float = 2.0) -> gf.Component:
        component = gf.Component()
        component.add_polygon([(0, 0), (length, 0), (length, 1)], layer=(1, 0))
        return component

    reference = {
        "kind": "cell",
        "definition": rehydrated.cell_name,
        "params": {"length": 3.0},
    }
    built = gf._rehydrate(reference)
    assert built.xsize == 3.0
    assert gf._rehydrate({"no": "kind"}) == {"no": "kind"}


def test_a_loaded_cell_takes_its_settings_from_its_artifact(
    tmp_path: pathlib.Path,
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def child(length: float = 4.0) -> gf.Component:
        component = gf.Component()
        component.add_polygon([(0, 0), (length, 0), (length, 1)], layer=(1, 0))
        return component

    parent = gf.Component()
    reference = parent << child(length=5.0)
    assert dict(reference.cell.settings) == {"length": 5.0}


def test_the_wrapper_values_are_sequences() -> None:
    component = gf.Component()
    component.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(1, 0))
    port = component.add_port(
        "o1", center=(0, 0), width=0.5, orientation=180, layer=(1, 0)
    )
    assert isinstance(port.layer, tuple) and port.layer.layer == 1
    assert json.dumps(port.layer) == "[1, 0]"
    assert isinstance(component.layers, list) and component.layers() == [(1, 0)]
    section = gf.get_cross_section("strip").get_sections()[0]
    assert isinstance(section, tuple) and section.width == 0.5
    assert component.bbox == ((0.0, 0.0), (1.0, 1.0))
    assert component.kcl.dbu == gf.kcl.dbu
