"""Factory discovery is owned by the store, not the process.

Every test declares through a **fresh** module (a unique name per call): Python
caches an imported module, so declaring twice under one name would declare once.

"""

from __future__ import annotations

import importlib
import itertools
import os
import pathlib
import sys
import tempfile

import gdsfactory as gf
import pytest

#: One module name per `declare`, so each call really declares.
_counter = itertools.count()

SOURCE = '''"""A module written by this test file: declares a cell and a profile."""

import gdsfactory


@gdsfactory.cell
def probe(length=1.0):
    component = gdsfactory.Component("probe")
    component.add_rectangle((1, 0), 0, -0.25, length, 0.25)
    return component


@gdsfactory.xsection
def probe_profile(width=0.5):
    return gdsfactory.CrossSection("probe_profile", [((1, 0), -width / 2, width / 2)])


@gdsfactory.xsection
def probe_outer(inner=None, width=0.5):
    if inner is None:
        inner = gdsfactory.CrossSection("inner", [((1, 0), -0.25, 0.25)])
    bands = list(inner.bands()) + [((2, 0), -width / 2, width / 2)]
    return gdsfactory.CrossSection("probe_outer", bands)
'''


def store_in(tmp: str) -> None:
    gf.open_store(str(pathlib.Path(tmp) / "store.gdsf"))


def declare(tmp: str) -> str:
    """Write and import a declaring **package**, after the store was opened.

    A package, so a declared name is dotted (`probe_pkg_3.cells.probe`) and a
    PDK's prefix (`probe_pkg_3`) has something to bind to.
    """
    name = f"probe_pkg_{next(_counter)}"
    package = pathlib.Path(tmp) / name
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cells.py").write_text(SOURCE)
    if tmp not in sys.path:
        sys.path.insert(0, tmp)
    # Two packages can appear in the same directory timestamp tick.
    importlib.invalidate_caches()
    importlib.import_module(f"{name}.cells")
    return name


def qualified(module: str, leaf: str) -> str:
    """Where `declare` puts a factory: `<package>.cells.<leaf>`."""
    return f"{module}.cells.{leaf}"


def declarations(prefix: str = "", kind: str = "cell") -> set[str]:
    return {
        name
        for name, k in gf.definitions()
        if k == kind and (not prefix or name.startswith(prefix + "."))
    }


def test_the_stores_declarations() -> None:
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    assert declarations(module) == {qualified(module, "probe")}
    assert declarations(module, "xsection") == {
        qualified(module, "probe_profile"),
        qualified(module, "probe_outer"),
    }


def test_a_declaration_is_current_without_being_refreshed() -> None:
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = f"probe_pkg_{next(_counter)}"
    assert not declarations(module)
    package = pathlib.Path(tmp) / module
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cells.py").write_text(SOURCE)
    sys.path.insert(0, tmp)
    importlib.import_module(f"{module}.cells")
    assert declarations(module) == {qualified(module, "probe")}


def test_a_leaf_resolves_and_a_qualified_name_resolves_alike() -> None:
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    folder = pathlib.Path(tmp) / module
    # Simulate writing the declaration within a directory timestamp tick.
    before = folder.stat()
    (folder / "tech.py").write_text(
        "from gdsfactory.gpdk import TECH as BASE\nTECH = BASE.copy()"
    )
    os.utime(folder, ns=(before.st_atime_ns, before.st_mtime_ns))
    with gf.build(library=module):
        by_leaf = gf.get_cell("probe")
        assert by_leaf is gf.get_cell(qualified(module, "probe"))
        assert by_leaf() is not None
        assert gf.pdk.cross_section_factory("probe_profile") is not None


def test_projects_see_their_own_declarations() -> None:
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    first, second = declare(tmp), declare(tmp)
    assert declarations(first) == {qualified(first, "probe")}
    assert declarations(second) == {qualified(second, "probe")}
    assert {qualified(first, "probe"), qualified(second, "probe")} <= declarations()


def test_an_unknown_name_raises() -> None:
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    declare(tmp)
    with pytest.raises(ValueError, match="not_a_cell"):
        gf.get_cell("not_a_cell")


def test_resolve_a_recorded_cross_section_reference() -> None:
    """A cell setting or port records a profile as gdsfactory10's own reference; the
    same spec resolves back to the profile."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    reference = {
        "kind": "cross_section",
        "definition": qualified(module, "probe_profile"),
        "params": {"width": 0.7},
    }
    assert gf.get_cross_section(reference).width == 0.7

    builtin = gf.get_cross_section(
        {
            "kind": "cross_section",
            "definition": "gdsf.builtin.rect",
            "params": {"layer": 1, "datatype": 0, "width": 2000},
        }
    )
    assert builtin.width == 2.0


def test_a_recorded_reference_rehydrates_a_nested_profile() -> None:
    """The recorded shape is boundary-form all the way down: a profile's own
    parameter may be another recorded profile, and it is rehydrated too."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    outer = gf.get_cross_section(
        {
            "kind": "cross_section",
            "definition": qualified(module, "probe_outer"),
            "params": {
                "inner": {
                    "kind": "cross_section",
                    "definition": qualified(module, "probe_profile"),
                    "params": {"width": 0.8},
                },
                "width": 0.5,
            },
        }
    )
    assert outer.width == 0.8
