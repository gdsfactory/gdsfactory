"""A coupler90 lays its straight along the start of whatever bend it gets."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@gf.cell
def _shifted_bend(radius: float = 10, cross_section: str = "strip") -> gf.Component:
    c = gf.Component()
    bend = gf.components.bend_circular(radius=radius, cross_section=cross_section)
    ref = c << bend
    ref.rotate(30).move((2, 1.1))
    c.add_ports(ref.ports)
    return c


@pytest.mark.parametrize("bend", ["bend_modified_hermite", _shifted_bend])
def test_the_bend_starts_beside_the_straight(bend: gf.typings.ComponentSpec) -> None:
    c = gf.components.coupler90(bend=bend, gap=0.2, radius=10)
    expected = gf.components.coupler90(bend="bend_circular", gap=0.2, radius=10)
    for port in expected.ports:
        assert c[port.name].center == pytest.approx(port.center, abs=2e-3)
        assert c[port.name].orientation == pytest.approx(port.orientation)
