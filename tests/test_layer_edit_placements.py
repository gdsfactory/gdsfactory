"""Dropping shapes leaves every placement with its own cell and position."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest

DRAWN = (9, 0)
FIRST = (1, 0)
SECOND = (2, 0)

EDITS: dict[str, Callable[[gf.Component], object]] = {
    "remove_layers": lambda c: c.remove_layers([DRAWN]),
    "remove_own_layers": lambda c: c.remove_layers([DRAWN], recursive=False),
    "offset": lambda c: c.offset(DRAWN, 1),
    "over_under": lambda c: c.over_under(DRAWN, 1),
    "fix_width": lambda c: c.fix_width(DRAWN, 0.1),
    "fix_spacing": lambda c: c.fix_spacing(DRAWN, 1.5),
    "trim": lambda c: c.trim(-1, -1, 40, 40),
}


def _drawn_before_placed() -> tuple[gf.Component, gf.Instance]:
    """Shapes and a label first, so dropping them moves the placements' elements."""
    c = gf.Component()
    c.add_rectangle(DRAWN, 20, 20, 21, 21)
    c.add_rectangle(DRAWN, 22, 20, 23, 21)
    c.add_label(DRAWN, 90, 90, "outside")
    c.add_ref(gf.components.rectangle(size=(3, 3), layer=FIRST))
    second = c.add_ref(gf.components.rectangle(size=(2, 2), layer=SECOND))
    second.move((5, 0))
    return c, second


def _boxes(c: gf.Component) -> tuple[object, object]:
    flat = c.copy_anonymous()
    flat.flatten()
    return flat.extract([FIRST]).bbox, flat.extract([SECOND]).bbox


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_flatten_after_an_edit(edit: Callable[[gf.Component], object]) -> None:
    c, _ = _drawn_before_placed()
    edit(c)
    assert _boxes(c) == (((0, 0), (3, 3)), ((5, 0), (7, 2)))


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_file_written_after_an_edit(
    edit: Callable[[gf.Component], object], tmp_path: Path
) -> None:
    c, second = _drawn_before_placed()
    edit(c)
    second.move((1, 0))
    read = gf.import_gds(c.write_gds(tmp_path / "edited.gds"))
    assert _boxes(read) == (((0, 0), (3, 3)), ((6, 0), (8, 2)))


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS)
def test_absorb_after_an_edit(edit: Callable[[gf.Component], object]) -> None:
    c, second = _drawn_before_placed()
    edit(c)
    c.absorb(second)
    assert len(c.insts) == 1
    assert c.area(SECOND) == 4
    assert _boxes(c) == (((0, 0), (3, 3)), ((5, 0), (7, 2)))
