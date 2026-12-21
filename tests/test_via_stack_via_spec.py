"""`via_stack` resolves each via as a cell spec, not through a private table (gdsfactory10#1073).

A PDK names its vias its own way (`via12`, `via23`, ...). `via_stack` resolves
each entry of `vias` with `gf.get_cell`, so a via cell
under any name, or the cell function itself, fills the stack.
"""

import gdsfactory as gf
import gdsfactory.typings as gt
import pytest


@gf.cell
def via12(size: "tuple[float, float]" = (0.7, 0.7)) -> gf.Component:
    """A foundry-style via name for the generic via1."""
    return gf.c.via1(size=size)


def _via_polygons(component: gf.Component) -> int:
    """The number of via polygons (layer `VIA1`) in the stack."""
    return len(component.get_polygons().get(gf.get_layer_tuple("VIA1"), []))


def _called_leaves(component: gf.Component) -> set[str]:
    """The leaf factory names of the cells this stack calls."""
    return {name.split("$")[0].rsplit(".", 1)[-1] for name in component.called_cells()}


@pytest.mark.parametrize("via", ["via12", via12], ids=["name", "function"])
def test_via_stack_builds_with_a_pdk_named_via(
    via: "gt.ComponentSpecOrComponent",
) -> None:
    stack = gf.c.via_stack(size=(10, 10), layers=("M1", "M2"), vias=(via, None))
    reference = gf.c.via_stack(size=(10, 10), layers=("M1", "M2"), vias=("via1", None))
    # The setting that reached the stack is the `via12` cell, not `via1`: the
    # cell the stack calls says so, where the capped name spells only its
    # prefix.
    assert "via12" in _called_leaves(stack)
    assert "via1" not in _called_leaves(stack)
    assert stack.cell_name() != reference.cell_name()
    assert _via_polygons(stack) == _via_polygons(reference) > 0


@pytest.mark.parametrize("via", ["via12", via12], ids=["name", "function"])
def test_via_stack_with_offset_builds_with_a_pdk_named_via(
    via: "gt.ComponentSpecOrComponent",
) -> None:
    stack = gf.c.via_stack_with_offset(layers=("M1", "M2"), vias=(via, None))
    reference = gf.c.via_stack_with_offset(layers=("M1", "M2"), vias=("via1", None))
    assert _via_polygons(stack) == _via_polygons(reference) > 0
