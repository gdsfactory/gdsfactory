"""A project's material constants as a tech declaration.

`MaterialLibrary` is one of the structures a project's tech declares: these
tests pin its JSON round trip, its name/alias lookup, and that `source.write`
renders it as the call that builds it, with the import it needs.
"""

from __future__ import annotations

import json
import pathlib

import pytest
from gdsfactory.technology import LibraryMaterial, MaterialLibrary, source


def _library() -> MaterialLibrary:
    return MaterialLibrary(
        materials={
            "silicon nitride": LibraryMaterial(
                n=2.0, thermal_conductivity=30.0, aliases=["sin", "nitride"]
            ),
            "silicon dioxide": LibraryMaterial(n=1.45, note="our oxide"),
        }
    )


def test_a_library_round_trips_through_json() -> None:
    library = _library()
    text = json.dumps({"materials": library.to_dict()})
    assert MaterialLibrary.from_json(text) == library


def test_to_json_writes_the_file_from_json_reads(tmp_path: pathlib.Path) -> None:
    library = _library()
    path = tmp_path / "materials.json"
    library.to_json(path)
    written = json.loads(path.read_text())
    assert list(written) == ["materials"]
    assert MaterialLibrary.from_json(path) == library


def test_an_unknown_field_is_an_error() -> None:
    with pytest.raises(ValueError, match="colour"):
        MaterialLibrary.from_dict({"x": {"n": 1.5, "colour": "red"}})


def test_a_malformed_entry_is_an_error() -> None:
    with pytest.raises(ValueError, match="mapping"):
        MaterialLibrary.from_dict({"x": 1.5})
    with pytest.raises(ValueError, match="aliases"):
        MaterialLibrary.from_dict({"x": {"n": 1.5, "aliases": "sin"}})


def test_get_matches_name_or_alias_case_insensitively() -> None:
    library = _library()
    assert library.get("SiN") is library.materials["silicon nitride"]
    assert library.get("Silicon Dioxide") is library.materials["silicon dioxide"]
    assert library.get("gold") is None


def test_write_renders_the_library_and_imports_it(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "tech.py"
    module.write_text('"""tech"""\n')
    source.write(module, "MATERIALS", _library())
    text = module.read_text()
    assert "from gdsfactory.technology.materials import MaterialLibrary" in text
    assert "LibraryMaterial" in text
    assert "MATERIALS = MaterialLibrary(" in text
    # A field at its default is left out.
    assert "wavelength" not in text
    namespace: dict = {}
    exec(compile(text, str(module), "exec"), namespace)
    assert namespace["MATERIALS"] == _library()
