"""`Pdk.cells`/`Pdk.cross_sections` are views over the store.

A view is **correct by construction**: it asks the store on every access, so a
declaration made after the Pdk was built is visible without anything being
refreshed, and a Pdk bound to a prefix sees that prefix's declarations and no
other project's.

Every test declares through a **fresh** module (a unique name per call): Python
caches an imported module, so declaring twice under one name would declare once.

"""

from __future__ import annotations

import importlib
import itertools
import pathlib
import sys
import tempfile

import gdsfactory as gf
from gdsfactory.pdk import Pdk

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


def test_a_view_is_the_stores_declarations() -> None:
    """The view is the store's list of that kind, under that prefix."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    pdk = Pdk(name=module, prefix=module)
    assert set(pdk.cells) == {qualified(module, "probe")}
    assert set(pdk.cross_sections) == {
        qualified(module, "probe_profile"),
        qualified(module, "probe_outer"),
    }
    assert len(pdk.cells) == 1 and module in repr(pdk)


def test_a_view_is_current_without_being_refreshed() -> None:
    """A declaration made *after* the Pdk was built is visible at once.

    This is the point of a view over a snapshot: nothing has to notice, and
    nothing can be left behind. It holds because the store's own listing carries
    the declarations this process has staged and not yet written.
    """
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    empty = Pdk(name="nothing.is.declared.here", prefix="nothing")
    assert set(empty.cells) == set()
    module = f"probe_pkg_{next(_counter)}"  # the Pdk is built before it exists
    pdk = Pdk(name=module, prefix=module)
    assert set(pdk.cells) == set()
    package = pathlib.Path(tmp) / module
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "cells.py").write_text(SOURCE)
    if tmp not in sys.path:
        sys.path.insert(0, tmp)
    importlib.import_module(f"{module}.cells")
    assert set(pdk.cells) == {qualified(module, "probe")}


def test_a_leaf_resolves_and_a_qualified_name_resolves_alike() -> None:
    """gdsfactory9's code writes leaves; a store name is qualified."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    pdk = Pdk(name=module, prefix=module)
    by_leaf = pdk.cells["probe"]
    by_name = pdk.cells[qualified(module, "probe")]
    assert by_leaf is by_name
    assert by_leaf is pdk.cells.get("probe")
    assert "probe" in pdk.cells and qualified(module, "probe") in pdk.cells
    assert by_leaf() is not None  # a factory, and the store is open
    assert pdk.cross_sections["probe_profile"] is not None


def test_a_prefix_binds_a_view_to_its_own_declarations() -> None:
    """Two projects in one process: no registry, and no bleed."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    first, second = declare(tmp), declare(tmp)
    assert set(Pdk(name=first, prefix=first).cells) == {qualified(first, "probe")}
    assert set(Pdk(name=second, prefix=second).cells) == {qualified(second, "probe")}
    # A Pdk with no prefix sees the open project's declarations, which is what the
    # generic one is: the store is the project.
    assert {qualified(first, "probe"), qualified(second, "probe")} <= set(Pdk().cells)


def test_an_unknown_name_raises_a_key_error() -> None:
    """A miss is a `KeyError`, as a mapping's is."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    pdk = Pdk(name=module, prefix=module)
    try:
        pdk.cells["not_a_cell"]
    except KeyError:
        pass
    else:  # pragma: no cover - the failure path
        raise AssertionError("a missing name should raise KeyError")


def test_a_pdk_resolves_a_recorded_cross_section_reference() -> None:
    """A cell setting or port records a profile as gdsfactory10's own reference; the
    same spec resolves back to the profile."""
    tmp = tempfile.mkdtemp()
    store_in(tmp)
    module = declare(tmp)
    pdk = Pdk(name=module, prefix=module)
    reference = {
        "kind": "cross_section",
        "definition": qualified(module, "probe_profile"),
        "params": {"width": 0.7},
    }
    assert pdk.get_cross_section(reference).width == 0.7

    builtin = pdk.get_cross_section(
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
    pdk = Pdk(name=module, prefix=module)
    outer = pdk.get_cross_section(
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
