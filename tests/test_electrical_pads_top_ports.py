"""`add_electrical_pads_top` hands on the pads, not the ports it wired to them."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("port_names", "pads"), [(None, 8), (["l_e2", "r_e2"], 2)], ids=["all", "two"]
)
def test_the_electrical_ports_are_those_of_the_pads(
    port_names: list[str] | None, pads: int
) -> None:
    heater = gf.components.straight_heater_metal(length=100)
    c = gf.routing.add_electrical_pads_top(heater, port_names=port_names)
    electrical = c.ports.filter(port_type="electrical")
    assert sorted(electrical.names()) == [f"e{i + 1}" for i in range(pads)]
    assert all(port.y > heater.ymax for port in electrical)
    # Clockwise, so from the right along the top.
    xs = [c[f"e{i + 1}"].x for i in range(pads)]
    assert xs == sorted(xs, reverse=True)
    assert c["o1"].center == heater["o1"].center
    assert c["o2"].center == heater["o2"].center


def test_a_second_row_of_pads_is_wired_to_the_first() -> None:
    first = gf.routing.add_electrical_pads_top(gf.components.straight_heater_metal())
    second = gf.routing.add_electrical_pads_top(first)
    assert len(second.ports.filter(port_type="electrical")) == 8
