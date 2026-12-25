"""The ports of a metal heater sit on the band that its straight draws."""

from __future__ import annotations

import gdsfactory as gf


def _widths(c: gf.Component) -> list[float]:
    return [c[name].width for name in ("e1", "e2") if name in c.ports]


def test_the_ports_have_the_width_of_the_drawn_heater() -> None:
    cell = gf.components.straight_heater_metal_simple
    assert _widths(cell()) == [2.5, 2.5]
    narrow = gf.cross_section.heater_metal(width=0.3)
    assert _widths(cell(cross_section_heater=narrow)) == [2.5, 2.5]
    wide = gf.cross_section.strip_heater_metal(heater_width=4)
    assert _widths(cell(cross_section_waveguide_heater=wide)) == [4, 4]


def test_a_straight_without_a_heater_has_no_heater_ports() -> None:
    c = gf.components.straight_heater_metal_simple(cross_section_waveguide_heater="rib")
    assert _widths(c) == []


def test_the_heater_may_be_on_another_layer_than_its_taper() -> None:
    cell = gf.components.straight_heater_metal_simple
    metal3 = gf.cross_section.strip_heater_metal(layer_heater="M3")
    for c in (
        cell(cross_section_waveguide_heater=metal3),
        cell(cross_section_heater="metal3"),
    ):
        assert _widths(c) == [2.5, 2.5]
