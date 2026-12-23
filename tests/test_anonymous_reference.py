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


def _structure_names(path: str | pathlib.Path) -> list[str]:
    return [cell.cell_name() for cell in gf.read_gds(str(path))]


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_a_written_anonymous_child_is_defined(tmp_path: pathlib.Path) -> None:
    """The child's structure and the references to it are written under the name
    its author gave it, so the file reads back (issue #139)."""
    parent = gf.Component("anonymous_written")
    parent << _bare_child()
    path = parent.write_gds(tmp_path / "parent.gds")
    names = _structure_names(path)
    assert sorted(names) == ["anonymous_child", "anonymous_written"]
    read = gf.Component.read(path)
    assert read.area(layer=(1, 0)) == pytest.approx(100.0)


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
def test_a_written_from_yaml_child_is_defined(tmp_path: pathlib.Path) -> None:
    child = gf.read.from_yaml("name: t2\ninstances:\n  s1:\n    component: straight\n")
    top = gf.Component("top_from_yaml")
    top.add_ref(child)
    path = top.write_gds(tmp_path / "top.gds")
    names = _structure_names(path)
    assert "t2" in names
    assert not any("@" in n for n in names), names
    gf.Component.read(path)


@pytest.mark.filterwarnings("ignore::gdsfactory.GdsfDivergenceWarning")
@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("max_name_length", [None, 32])
def test_a_named_child_of_a_built_cell_keeps_its_name(
    tmp_path: pathlib.Path, suffix: str, max_name_length: int | None
) -> None:
    @gf.cell
    def marks() -> gf.Component:
        c = gf.Component()
        for i, name in enumerate(("MARKAA", "MARKBB")):
            mark = gf.Component(name)
            mark.add_polygon([(0, 0), (i + 1, 0), (i + 1, 1), (0, 1)], layer=(1, 0))
            c.add_ref(mark, 10 * i, 0)
        return c

    top = gf.Component("named_top")
    top << marks()
    path = top.write_gds(tmp_path / f"top.{suffix}", max_name_length=max_name_length)
    names = _structure_names(path)
    assert {"MARKAA", "MARKBB"} <= set(names), names
    assert gf.Component.read(path).area(layer=(1, 0)) == pytest.approx(3.0)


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
