"""mzi arms accept straights that take no cross_section (issue #4964)."""

from __future__ import annotations

import pytest

import gdsfactory as gf
from gdsfactory.component_functions._get_component import accepts_setting


@gf.cell
def _heater_fixed(length: float = 10) -> gf.Component:
    """A phase shifter built for one waveguide type, without cross_section."""
    return gf.components.straight(length=length, cross_section="strip")


@pytest.mark.parametrize("arm", ["straight_x_top", "straight_x_bot"])
@pytest.mark.parametrize("length_x", [10.0, None])
def test_mzi_arm_without_cross_section(arm: str, length_x: float | None) -> None:
    c = gf.components.mzi(length_x=length_x, **{arm: _heater_fixed})
    assert {"o1", "o2"} <= {p.name for p in c.ports}


def test_mzi_arm_with_cross_section_still_gets_it() -> None:
    c = gf.components.mzi(
        straight_x_top="straight",
        cross_section_x_top="rib",
        length_x=10,
    )
    assert not c.dbbox(gf.get_layer("SLAB90")).empty()


def test_accepts_setting() -> None:
    assert accepts_setting("straight", "cross_section")
    assert accepts_setting(gf.components.straight, "cross_section")
    assert accepts_setting(
        {"component": "straight", "settings": {"length": 3}}, "cross_section"
    )
    assert accepts_setting("straight_heater_metal", "cross_section")
    assert not accepts_setting(_heater_fixed, "cross_section")
    assert accepts_setting(_heater_fixed(), "cross_section")
