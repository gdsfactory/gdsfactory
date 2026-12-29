"""A preset says so when it drops gdsfactory9's default bend radius."""

from __future__ import annotations

import inspect
import warnings

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDivergenceWarning

PRESETS = sorted(
    name
    for name, factory in vars(gf.cross_section).items()
    if hasattr(factory, "cross_section_name")
    and "radius" in inspect.signature(factory).parameters
)


@pytest.mark.parametrize("name", PRESETS)
def test_a_dropped_radius_warns(name: str) -> None:
    preset = getattr(gf.cross_section, name)
    with pytest.warns(GdsfDivergenceWarning, match="pass it to the bend or the route"):
        preset(radius=33)


def test_a_preset_without_a_radius_does_not_warn() -> None:
    assert {"strip", "gs", "gsg"} <= set(PRESETS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gf.cross_section.strip()
        gf.get_cross_section("rib")


def test_gs_reports_a_setting_it_does_not_take() -> None:
    with pytest.warns(GdsfDivergenceWarning, match="layer_pin"):
        gf.cross_section.gs(layer_pin="M1")


def test_building_a_stored_reference_again_does_not_warn() -> None:
    profile = gf.cross_section.strip(width=0.6)
    straight = gf.components.straight(cross_section=profile)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert gf.get_cross_section(profile.reference).width == 0.6
        assert gf.get_component(straight.reference)["o1"].width == 0.6
    with pytest.warns(gf.GdsfDivergenceWarning, match="radius"):
        gf.get_cross_section(profile.reference, radius=20)
