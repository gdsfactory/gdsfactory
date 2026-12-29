"""Straights at the edge of what can be drawn."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("dbu", [0.001, 0.002, 0.005])
@pytest.mark.parametrize("name", ["straight", "wire_straight", "straight_all_angle"])
def test_straight_collapse_follows_the_build_grid(name: str, dbu: float) -> None:
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=dbu)):
        for length in (0.4 * dbu, -1e-15):
            collapsed = gf.get_component(name, length=length)
            assert [port.center for port in collapsed.ports] == [(0, 0), (0, 0)]
            assert not collapsed.get_polygons()

        tied = gf.get_component(name, length=dbu / 2)
        assert tied.ports[1].x > 0
        assert tied.get_polygons()

        control = gf.get_component(name, length=4 * dbu)
        assert control.ports[1].center == pytest.approx((4 * dbu, 0))


@pytest.mark.parametrize("length", [0, 1e-15, -1e-15, 0.0004])
def test_a_straight_shorter_than_the_grid_keeps_both_ports(length: float) -> None:
    c = gf.components.straight(length=length)
    assert [port.center for port in c.ports] == [(0, 0), (0, 0)]
    assert [port.orientation for port in c.ports] == [180, 0]


@pytest.mark.parametrize("name", ["wire_straight", "straight_all_angle"])
@pytest.mark.parametrize("length", [0, 1e-15, 0.0004])
def test_the_other_straights_do_too(name: str, length: float) -> None:
    c = gf.get_component(name, length=length)
    assert [port.center for port in c.ports] == [(0, 0), (0, 0)]


@pytest.mark.parametrize("name", ["disk", "disk_heater"])
def test_a_disk_whose_bus_ends_at_its_bends_builds(name: str) -> None:
    # The straights at both ends of the bus have a length of 1.8e-15 um.
    c = gf.get_component(name, wrap_angle_deg=60)
    assert c["o2"].x - c["o1"].x == pytest.approx(20.9)


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("straight", {"length": -1}),
        ("wire_straight", {"length": -1}),
        ("coupler", {"length": -1}),
        ("mmi1x2", {"length_mmi": -1}),
    ],
)
def test_a_negative_length_is_refused(name: str, settings: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="needs to be > 0"):
        gf.get_component(name, **settings)
