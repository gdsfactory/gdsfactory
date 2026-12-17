"""Regression tests for `ring_double_heater` and `coupler90` with non-default bends."""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
import pytest

WG = (1, 0)
HEATER = (47, 0)

BENDS = [
    pytest.param("bend_euler", id="bend_euler"),
    pytest.param("bend_circular", id="bend_circular"),
    pytest.param("bend_topic", id="bend_topic"),
    pytest.param(partial(gf.components.bend_euler, p=0.5), id="bend_euler_p0.5"),
]


@pytest.mark.parametrize("bend", BENDS)
def test_ring_double_heater_bends(bend: object) -> None:
    c = gf.components.ring_double_heater(bend=bend, gap=0.2)

    optical = [p.name for p in c.ports if p.port_type == "optical"]
    electrical = [p.name for p in c.ports if p.port_type == "electrical"]
    assert optical == ["o1", "o2", "o3", "o4"]
    assert electrical == [
        "l_e1",
        "l_e2",
        "l_e3",
        "l_e4",
        "r_e1",
        "r_e2",
        "r_e3",
        "r_e4",
    ]

    # Bottom bus, top bus, and closed ring: 3 merged waveguide polygons means no cracks.
    wg_polys = gf.merge(c, layer=WG).get_polygons(by="tuple").get(WG, [])
    assert len(wg_polys) == 3

    # One continuous heater metal polygon proves the top heater straight connects to
    # the top coupler's bends and joins the vertical risers and via stacks.
    heater_polys = gf.merge(c, layer=HEATER).get_polygons(by="tuple").get(HEATER, [])
    assert len(heater_polys) == 1


def test_ring_double_heater_partial_euler_matches_default() -> None:
    default = gf.components.ring_double_heater(bend="bend_euler", gap=0.2)
    explicit = gf.components.ring_double_heater(
        bend=partial(gf.components.bend_euler, p=0.5), gap=0.2
    )

    assert [p.name for p in explicit.ports] == [p.name for p in default.ports]
    for layer in sorted(set(default.layers) | set(explicit.layers)):
        xor = gf.boolean(default, explicit, operation="xor", layer=layer)
        assert len(xor.get_polygons(by="tuple").get(layer, [])) == 0


@pytest.mark.parametrize(
    "cross_section_bend", ["strip_heater_metal", "strip_heater_doped"]
)
def test_coupler90_non_core_band_ports_match_default_euler(
    cross_section_bend: str,
) -> None:
    default = gf.components.coupler90(
        bend="bend_euler", cross_section_bend=cross_section_bend
    )
    explicit = gf.components.coupler90(
        bend=partial(gf.components.bend_euler, p=0.5),
        cross_section_bend=cross_section_bend,
    )

    def _port_signature(component: gf.Component) -> list[tuple]:
        return [
            (p.name, round(p.x, 6), round(p.y, 6), p.angle, round(p.width, 6), p.layer)
            for p in component.ports
        ]

    assert _port_signature(explicit) == _port_signature(default)


def test_coupler90circular_surfaces_band_ports() -> None:
    c = gf.components.coupler90circular(cross_section_bend="strip_heater_metal")
    # Straight, bend, then the heater ends at the two bend terminals.
    assert [p.name for p in c.ports] == ["o1", "o4", "o2", "o3", "e1", "e2"]
    for contact, terminal in (("e1", "o2"), ("e2", "o3")):
        assert c[contact].center == c[terminal].center
        assert c[contact].orientation == c[terminal].orientation
