"""Containers given as cell arguments are stored as the plain values they hold."""

import enum

import gdsfactory as gf
import numpy as np
import pytest


class _Number(enum.IntEnum):
    ONE = 1


@gf.cell
def _valued(value: object = None) -> gf.Component:
    return gf.Component()


@pytest.mark.parametrize(
    ("value", "stored"),
    [
        ((1, 2.5, "a", None, True), (1, 2.5, "a", None, True)),
        ([[1, 2], (3, [4.0])], ((1, 2), (3, (4.0,)))),
        ({"b": (1, 2), "a": {"c": [3]}}, {"a": {"c": (3,)}, "b": (1, 2)}),
        ({"kind": "other", "x": [1]}, {"kind": "other", "x": (1,)}),
        ([np.float64(0.5), (np.int64(3), _Number.ONE)], (0.5, (3, 1))),
        ([], ()),
        ({}, {}),
    ],
)
def test_nested_values_are_stored_as_plain_ones(value: object, stored: object) -> None:
    cell = _valued(value=value)
    assert cell.settings["value"] == stored
    assert repr(cell.settings["value"]) == repr(stored)


def test_a_reference_keeps_its_nested_arguments() -> None:
    value = gf.partial(gf.components.text, text="a", layer=(2, 0))
    alone = repr(_valued(value=value).settings["value"])
    assert "(2, 0)" in alone
    assert alone in repr(_valued(value=[value]).settings["value"])


@pytest.mark.parametrize("value", [({1: 2},), [[{1, 2}]], {"a": ("\ud800",)}])
def test_a_nested_value_that_cannot_be_stored_is_refused(value: object) -> None:
    with pytest.raises(TypeError):
        _valued(value=value)


def test_containers_nested_deeply() -> None:
    value: object = 1
    for _ in range(40):
        value = [value]
    assert repr(_valued(value=value).settings["value"]).count("1") == 1
