"""Placing a child with no factory reference warns.

A bare in-memory child is a real placement, but it has no
factory, so a netlist can only remember it by content address and a consumer
cannot rebuild it.
gdsfactory10 warns at **every** such placement, however deep in the hierarchy, so the
hole never appears silently; a factory-built child is silent.
"""

from __future__ import annotations

import pathlib
import warnings
from typing import Any

import gdsfactory as gf
import pytest


def _bare_child() -> gf.Component:
    child = gf.Component("anonymous_child")
    child.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(1, 0))
    return child


def test_placing_an_anonymous_child_warns() -> None:
    parent = gf.Component("anonymous_parent")
    with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous component"):
        parent << _bare_child()


def test_a_factory_built_child_does_not_warn() -> None:
    parent = gf.Component("factory_parent")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parent << gf.components.straight()
    anonymous = [w for w in caught if "anonymous component" in str(w.message)]
    assert not anonymous, [str(w.message) for w in anonymous]


def test_the_warning_names_the_child() -> None:
    parent = gf.Component("anonymous_parent_named")
    with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous_child"):
        parent << _bare_child()


def _structure_names(path: Any) -> list[str]:
    return [cell.cell_name() for cell in gf.read_gds(str(path))]


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_a_written_anonymous_child_is_defined(tmp_path: pathlib.Path) -> None:
    """The child's structure is written under the content-addressed name its
    reference uses, so the file reads back (issue #139)."""
    parent = gf.Component("anonymous_written")
    parent << _bare_child()
    path = parent.write_gds(tmp_path / "parent.gds")
    names = _structure_names(path)
    assert any(n.startswith("anonymous_child@") for n in names), names
    assert "anonymous_child" not in names
    read = gf.Component.read(path)
    assert read.area(layer=(1, 0)) == pytest.approx(100.0)


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_a_written_from_yaml_child_is_defined(tmp_path: pathlib.Path) -> None:
    child = gf.read.from_yaml("name: t2\ninstances:\n  s1:\n    component: straight\n")
    top = gf.Component("top_from_yaml")
    top.add_ref(child)
    path = top.write_gds(tmp_path / "top.gds")
    names = _structure_names(path)
    assert any(n.startswith("t2@") for n in names), names
    assert "t2" not in names
    gf.Component.read(path)


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_two_anonymous_children_with_one_name_stay_apart(
    tmp_path: pathlib.Path,
) -> None:
    small = gf.Component("same_name")
    small.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    large = gf.Component("same_name")
    large.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(1, 0))
    parent = gf.Component("two_same_named")
    parent.add_ref(small)
    parent.add_ref(large, 10, 0)
    path = parent.write_gds(tmp_path / "two.gds")
    names = [n for n in _structure_names(path) if n.startswith("same_name")]
    assert len(names) == len(set(names)) == 2, names
    assert gf.Component.read(path).area(layer=(1, 0)) == pytest.approx(5.0)
