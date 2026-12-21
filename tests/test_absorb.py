"""A reference is absorbed surgically, and `boolean` takes an instance.

gdsfactory's `Component` is both a definition and a mutable placed object;
gdsfactory10 keeps transforms on `Instance`, so a port composes by wrapping, moving the
reference and absorbing it.

"""

from __future__ import annotations

import pytest
from gdsfactory import Component, boolean

LAYER = (1, 0)


def _rect(width: float, height: float, name: str = "rect") -> Component:
    component = Component(name)
    component.add_rectangle(LAYER, 0, 0, width, height)
    return component


def test_absorb_is_surgical_and_keeps_siblings() -> None:
    leaf = _rect(2, 2, "leaf")
    mid = Component("mid")
    mid.add_ref(leaf)
    parent = Component("parent")
    ref_mid = parent.add_ref(mid)
    ref_leaf = parent.add_ref(leaf)

    parent.absorb(ref_mid)

    assert ref_leaf in parent.insts
    assert ref_leaf == parent.insts[0], "the sibling keeps its handle"
    assert len(parent.insts) == 1


def test_boolean_after_absorb_keeps_each_shape_at_its_own_placement() -> None:
    parent = Component("parent")
    small = parent << _rect(1, 1, "small")
    large = parent << _rect(4, 3, "large")
    large.move((10, 0))
    parent.absorb(small)

    # The large rectangle now occupies the first element slot. A boolean
    # must not also place it at the absorbed rectangle's origin.
    union = boolean(parent, Component("empty"), operation="or", layer=LAYER)
    assert union.area(LAYER) == 13
    assert large in parent.insts


def test_absorb_promotes_one_level() -> None:
    leaf = _rect(2, 2, "leaf")
    mid = Component("mid")
    mid.add_ref(leaf)
    parent = Component("parent")
    ref = parent.add_ref(mid)
    other = parent.add_ref(leaf)

    parent.absorb(ref, levels=1)

    assert other in parent.insts
    # `other` plus the `leaf` promoted out of `mid`.
    assert len(parent.insts) == 2


def test_absorb_refuses_a_foreign_reference() -> None:
    ref = Component("a").add_ref(_rect(1, 1))
    with pytest.raises(ValueError):
        Component("b").absorb(ref)


def test_absorb_refuses_negative_levels() -> None:
    component = Component("a")
    ref = component.add_ref(_rect(1, 1))
    with pytest.raises(ValueError):
        component.absorb(ref, levels=-1)


def test_to_component_leaves_the_parent_untouched() -> None:
    holder = Component("holder")
    ref = holder << _rect(4, 4, "r")
    ref.move((5, 0))

    moved = ref.to_component()

    assert len(holder.insts) == 1
    assert moved.area(LAYER) == 16


def test_boolean_takes_an_instance() -> None:
    pattern = Component("pattern")
    x = pattern << _rect(4, 4, "r1")
    y = pattern << _rect(4, 4, "r2")
    y.move((5, 0))

    over_instances = boolean(x, y, operation="or", layer=LAYER)

    holder = Component("holder")
    other = holder << _rect(4, 4, "r2c")
    other.move((5, 0))
    over_components = boolean(
        _rect(4, 4, "r1c"), other.to_component(), operation="or", layer=LAYER
    )

    assert over_instances.area(LAYER) == over_components.area(LAYER)


def test_boolean_rejects_another_type() -> None:
    with pytest.raises(TypeError):
        boolean("r1", "r2", operation="or", layer=LAYER)


def test_boolean_flattens_an_operand_with_references() -> None:
    """An operand that places children contributes their geometry, not only
    its own (empty) polygons."""
    holder = Component("holder")
    holder << _rect(4, 4, "r")

    result = boolean(holder, Component("empty"), operation="or", layer=LAYER)

    assert result.area(LAYER) == 16
