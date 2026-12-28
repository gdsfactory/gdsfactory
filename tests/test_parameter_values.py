"""How the arguments of a cell reach the store."""

import enum
import functools

import gdsfactory as gf
import numpy as np
import pytest


class _Text(str):
    pass


class _Number(enum.IntEnum):
    ONE = 1


@gf.cell
def _valued(value: object = None) -> gf.Component:
    c = gf.Component()
    c.info["seen"] = repr(value)
    return c


@pytest.mark.parametrize(
    ("value", "stored"),
    [
        (None, None),
        (True, True),
        (3, 3),
        (0.5, 0.5),
        ("a", "a"),
        (_Text("a"), "a"),
        (_Number.ONE, 1),
        (np.float64(0.5), 0.5),
        (np.float32(0.5), 0.5),
        (np.int64(3), 3),
        (np.bool_(True), True),
        ([1, 2.5, "a", None], (1, 2.5, "a", None)),
        ((1, [True, False]), (1, (True, False))),
        ({"b": 1, "a": [2]}, {"a": (2,), "b": 1}),
        ({"kind": "other", "x": 1}, {"kind": "other", "x": 1}),
    ],
)
def test_a_value_is_stored_as_its_plain_type(value: object, stored: object) -> None:
    found = _valued(value=value).settings["value"]
    assert found == stored
    assert type(found) is type(stored)


def test_a_partial_factory_is_stored_as_a_reference() -> None:
    value = functools.partial(gf.components.straight, length=5)
    found = _valued(value=value).settings["value"]
    assert "straight" in repr(found)


@pytest.mark.parametrize("value", [{1: 2}, {1, 2}])
def test_a_value_without_order_or_string_keys_is_refused(value: object) -> None:
    with pytest.raises(TypeError):
        _valued(value=value)
