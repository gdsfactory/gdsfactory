"""A layout's ports must sit where the symbol it declares draws them.

A layout is authored geometry and its symbol is a glyph drawn by hand, so
nothing else keeps the two port numbering schemes in step: a symbol may draw
`o1` on the top edge while the layout puts it on the bottom. The schematic then
labels the wrong anchor, and the symbol editor drags a port that is not the one
it shows.

`gdsfactory.validate_layout_vs_symbol_port_order` is the check a PDK's own suite runs
over its cells; this file runs it over **every** built-in cell that declares a
symbol — no allowlist, because a cell that declares a symbol is claiming the
glyph depicts its entire named interface, including electrical contacts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.components
import pytest
from _pytest.mark.structures import ParameterSet
from gdsfactory.get_factories import is_cell


def _cells_declaring_a_symbol() -> list[ParameterSet]:
    """Every exported `gdsfactory.components` cell with a `symbol=` declaration."""
    cells: list[ParameterSet] = []
    for name in gf.components.__all__:
        cell = getattr(gf.components, name)
        if is_cell(
            cell, ignore_non_decorated=True, ignore_underscored=False
        ) and getattr(cell, "symbol", None):
            cells.append(pytest.param(cell, id=name))
    return cells


@pytest.mark.parametrize("cell", _cells_declaring_a_symbol())
def test_a_layouts_ports_follow_its_declared_symbol(
    cell: Callable[[], gf.Component],
) -> None:
    gf.validate_layout_vs_symbol_port_order(cell)


def test_a_realized_component_resolves_its_declared_symbol() -> None:
    gf.validate_layout_vs_symbol_port_order(gf.components.mmi2x2())


def test_a_port_on_the_wrong_edge_is_reported() -> None:
    component = gf.Component("wrong_edge")
    profile = gf.rect((1, 0), 0.5)
    # The layout puts `o2` on the west edge; the crossing symbol draws it north.
    component.add_port("o2", 0.0, 0.0, 180.0, profile)
    with pytest.raises(ValueError, match="layout faces west, symbol faces north"):
        gf.validate_layout_vs_symbol_port_order(component, symbol="crossing")


@pytest.mark.parametrize(
    ("names", "symbol", "message"),
    [
        (("o1", "o2", "e1"), "straight", "e1: missing from symbol"),
        (("o1",), "straight", "o2: extra symbol anchor"),
        (("e1", "e2"), "straight", "e1: missing from symbol"),
        ((), "straight", "o1: extra symbol anchor"),
        (("e1",), "text", "e1: missing from symbol"),
    ],
)
def test_interfaces_must_match_completely(
    names: Sequence[str], symbol: str, message: str
) -> None:
    component = gf.Component("interface_mismatch")
    profile = gf.rect((1, 0), 0.5)
    for i, name in enumerate(names):
        component.add_port(name, float(i), 0.0, 180.0 if i == 0 else 0.0, profile)
    with pytest.raises(ValueError, match=message):
        gf.validate_layout_vs_symbol_port_order(component, symbol=symbol)


def test_heater_ports_cannot_be_omitted_from_a_ring_symbol() -> None:
    component = gf.components.ring_double_pn()
    with pytest.raises(ValueError) as error:
        gf.validate_layout_vs_symbol_port_order(component, symbol="ring-double")
    for name in ("htr_top_sig", "htr_top_gnd", "htr_bot_sig", "htr_bot_gnd"):
        assert f"{name}: missing from symbol" in str(error.value)
    gf.validate_layout_vs_symbol_port_order(component)


def test_a_cell_without_a_symbol_needs_one_named() -> None:
    component = gf.Component("anonymous")
    with pytest.raises(ValueError, match="no symbol declared"):
        gf.validate_layout_vs_symbol_port_order(component)
