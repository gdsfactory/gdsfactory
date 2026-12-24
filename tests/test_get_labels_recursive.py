"""`Component.get_labels` reaches the labels of placed cells at every depth."""

from __future__ import annotations

from collections.abc import Callable

import gdsfactory as gf
import pytest

LAYER = (1, 0)


@gf.cell
def _labelled() -> gf.Component:
    c = gf.Component()
    c.add_polygon([(0, 0), (5, 0), (5, 5)], layer=LAYER)
    c.add_label(text="a", position=(1, 2), layer=LAYER)
    c.add_label(text="other", position=(3, 1), layer=(2, 0))
    return c


@gf.cell
def _only_label() -> gf.Component:
    c = gf.Component()
    c.add_label(text="a", position=(1, 2), layer=LAYER)
    return c


def _positions(c: gf.Component, **kwargs: bool) -> list[tuple[float, float]]:
    labels = c.get_labels(layer=LAYER, **kwargs)
    assert all(label.string == "a" for label in labels)
    return sorted((round(label.x, 3), round(label.y, 3)) for label in labels)


@pytest.mark.parametrize("cell", [_labelled, _only_label])
def test_labels_two_levels_down(cell: Callable[[], gf.Component]) -> None:
    middle = gf.Component()
    middle.add_ref(cell()).move((10, 0))
    top = gf.Component()
    top.add_ref(middle).rotate(90)
    top.add_label(text="a", position=(7, 7), layer=LAYER)
    assert _positions(top) == [(-2, 11), (7, 7)]
    assert _positions(top, recursive=False) == [(7, 7)]


def test_labels_of_an_array() -> None:
    c = gf.Component()
    c.add_ref(_labelled(), columns=2, rows=2, column_pitch=10, row_pitch=20)
    assert _positions(c) == [(1, 2), (1, 22), (11, 2), (11, 22)]


def test_labels_on_every_layer() -> None:
    c = gf.Component()
    c.add_ref(_labelled())
    assert {label.string for label in c.get_labels()} == {"a", "other"}


def test_labels_match_the_flattened_component() -> None:
    c = gf.Component()
    c.add_ref(_labelled()).mirror_x()
    before = _positions(c)
    c.flatten()
    assert _positions(c, recursive=False) == before
