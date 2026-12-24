"""Straights at the edge of what can be drawn."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("length", [0, 1e-15, -1e-15, 0.0004])
def test_a_straight_shorter_than_the_grid_keeps_both_ports(length: float) -> None:
    c = gf.components.straight(length=length)
    assert [port.center for port in c.ports] == [(0, 0), (0, 0)]
    assert [port.orientation for port in c.ports] == [180, 0]


@pytest.mark.parametrize("name", ["disk", "disk_heater"])
def test_a_disk_whose_bus_ends_at_its_bends_builds(name: str) -> None:
    # The straights at both ends of the bus have a length of 1.8e-15 um.
    c = gf.get_component(name, wrap_angle_deg=60)
    assert c["o2"].x - c["o1"].x == pytest.approx(20.9)
