"""Focused coverage for the call-time wrapper fast paths."""

from __future__ import annotations

import importlib
import pathlib
import sys

import gdsfactory as gf
import pytest
from gdsfactory import _cell, _params


@pytest.fixture(autouse=True)
def _store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))


def test_param_encodes_literal_structures_like_references() -> None:
    assert _params._param(5) == 5
    assert _params._param((1, 2.5, "x", None)) == [1, 2.5, "x", None]
    assert _params._param((1, [2, (3, 4)])) == [1, [2, [3, 4]]]
    assert _params._param({"a": 1, "b": (2, 3)}) == {"a": 1, "b": [2, 3]}
    assert _params._param({"kind": "custom", "a": 1}) == {
        "kind": "map",
        "entries": {"kind": "custom", "a": 1},
    }

    class Pair(tuple):
        pass

    assert _params._param(Pair((1, 2))) == [1, 2]


def test_duplicate_port_check_reports_every_duplicate_in_order() -> None:
    c = gf.Component()
    for name in ("o1", "o2", "o1", "o2"):
        c.add_port(name, center=(0, 0), width=1, layer=(1, 0))
    with pytest.raises(ValueError, match="Found duplicate port names: o1: 2, o2: 2"):
        _cell._check_duplicate_ports(c)

    unique = gf.Component()
    unique.add_port("o1", center=(0, 0), width=1, layer=(1, 0))
    unique.add_port("o2", center=(1, 0), width=1, layer=(1, 0))
    _cell._check_duplicate_ports(unique)


def test_named_instance_labels_are_added_once() -> None:
    c = gf.Component()
    _cell._label_named_instances(c)
    child = gf.components.straight(length=2)
    c.add_ref(child, name="named")
    _cell._label_named_instances(c)
    first = [label for label in c.labels() if label[0] == "named"]
    _cell._label_named_instances(c)
    assert len(first) == 1
    assert len([label for label in c.labels() if label[0] == "named"]) == 1


def test_a_deleted_project_file_still_refuses_a_stale_wrapper(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "gone"\n')
    module_file = tmp_path / "gone_cell.py"
    module_file.write_text(
        "import gdsfactory\n\n"
        "@gdsfactory.cell\n"
        "def cell(n=1):\n"
        "    c = gdsfactory.Component('cell')\n"
        "    c.add_rectangle((1, 0), 0, 0, n, 1)\n"
        "    return c\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        module = importlib.import_module("gone_cell")
        module.cell()
        module_file.unlink()
        with pytest.raises(RuntimeError, match="changed on disk since it was declared"):
            module.cell()
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("gone_cell", None)
