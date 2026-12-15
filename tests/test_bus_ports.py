"""Bus ports in the SDK.

`Component.add_bus_ports(name, ports)` copies ports as `name[0]` … `name[N-1]`
and declares the bus pin `name[N-1:0]` over them; a pin named with an index
range over existing `o1 … oN` ports is a bus pin too, and must group exactly
its width.
"""

from __future__ import annotations

import pytest
from gdsfactory import Component

LAYER = (1, 0)


def _leaf(count: int) -> Component:
    leaf = Component(f"leaf{count}")
    leaf.add_rectangle(LAYER, 0, 0, 10, 10 * count)
    for index in range(count):
        leaf.add_port(
            f"o{index + 1}",
            center=(10, 5 + 10 * index),
            width=0.5,
            orientation=0,
            layer=LAYER,
        )
    return leaf


def test_add_bus_ports_names_indexed_ports_and_declares_a_bus_pin() -> None:
    leaf = _leaf(4)
    bank = Component("bank")
    names = bank.add_bus_ports("q", list(leaf.ports))
    assert names == ["q[0]", "q[1]", "q[2]", "q[3]"]
    assert [port.name for port in bank.ports] == names
    assert bank.ports["q[2]"].center == leaf.ports["o3"].center
    (pin,) = bank.pins
    assert pin.name == "q[3:0]"
    assert [port.name for port in pin.ports] == ["q[3]", "q[2]", "q[1]", "q[0]"]


def test_a_pin_named_like_a_bus_groups_existing_ports_by_position() -> None:
    leaf = _leaf(4)
    leaf.add_pin("o[1:4]", ["o1", "o2", "o3", "o4"])
    (pin,) = leaf.pins
    assert pin.name == "o[1:4]"
    with pytest.raises(ValueError, match="4 wide but groups 3"):
        _leaf(4).add_pin("o[1:4]", ["o1", "o2", "o3"])


def test_add_bus_ports_refuses_an_empty_bus() -> None:
    with pytest.raises(ValueError, match="at least one port"):
        Component("empty").add_bus_ports("q", [])
