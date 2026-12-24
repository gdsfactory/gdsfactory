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
    if hasattr(factory, "__gdsf_mirrors__")
    and {"radius", "radius_min"} <= set(inspect.signature(factory).parameters)
)


@pytest.mark.parametrize("name", PRESETS)
def test_a_dropped_radius_warns(name: str) -> None:
    preset = getattr(gf.cross_section, name)
    with pytest.warns(GdsfDivergenceWarning, match="pass it to the bend or the route"):
        preset(radius=33)


def test_a_preset_without_a_radius_does_not_warn() -> None:
    assert "strip" in PRESETS
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gf.cross_section.strip()
        gf.get_cross_section("rib")
