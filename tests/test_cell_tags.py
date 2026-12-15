"""Tests for `@cell(tags=...)` and the store's tag query.

Runs under `just python-test`.
"""

import pathlib

import gdsfactory as gf


def test_tags_are_normalized_sorted_and_deduplicated(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell(tags=["bends", "cells", "bends"])
    def tagged_bend(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("tagged_bend")
        component.add_rectangle((1, 0), 0, 0, length, 1.0)
        return component

    assert tagged_bend.tags == ("bends", "cells")


def test_tags_default_to_the_empty_tuple(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def untagged(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("untagged")
        component.add_rectangle((1, 0), 0, 0, length, 1.0)
        return component

    assert untagged.tags == ()


def test_the_store_answers_by_tag(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell(tags=["taper"])
    def tagged_taper(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("tagged_taper")
        component.add_rectangle((1, 0), 0, 0, length, 1.0)
        return component

    @gf.cell(tags=["bend"])
    def tagged_curve(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("tagged_curve")
        component.add_rectangle((1, 0), 0, 0, length, 1.0)
        return component

    # Realize, so the declarations publish and the store can see them.
    tagged_taper()
    tagged_curve()

    tapers = gf.factories_by_tag("taper")
    assert any(name.endswith(".tagged_taper") for name in tapers)
    assert not any(name.endswith(".tagged_curve") for name in tapers)
    assert gf.factories_by_tag("no_such_tag") == []


def test_definition_still_returns_its_schema(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell(tags=["thing"])
    def tagged_thing(length: "float" = 1.0, width: "float" = 0.5) -> gf.Component:
        component = gf.Component("tagged_thing")
        component.add_rectangle((1, 0), 0, 0, length, width)
        return component

    stored = gf.definition(tagged_thing.cell_name)
    assert stored is not None
    assert dict(stored[1]) == {"length": "float", "width": "float"}
