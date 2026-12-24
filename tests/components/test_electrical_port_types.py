"""Electrical terminals say so in their type, so pads can be routed to them."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("name", "ports"),
    [
        ("bump_pad", 4),
        ("optimal_step", 2),
        ("spiral_inductor", 2),
        ("spiral_racetrack_heater_doped", 4),
        ("via_stack_corner45", 2),
    ],
)
def test_the_terminals_are_electrical(name: str, ports: int) -> None:
    c = gf.get_component(name)
    assert len(c.ports.filter(port_type="electrical")) == ports
    assert gf.routing.add_electrical_pads_top(c).ports


def test_a_bump_pad_without_a_via_has_the_type_asked_for() -> None:
    c = gf.components.bump_pad(add_via=False, port_type="placement")
    assert {port.port_type for port in c.ports} == {"placement"}
