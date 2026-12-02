"""route_fiber_array leaves room for the tapers that auto_taper adds."""

from __future__ import annotations

import pytest

import gdsfactory as gf
from gdsfactory.routing.auto_taper import add_auto_tapers, get_auto_taper_length


def test_get_auto_taper_length_matches_add_auto_tapers() -> None:
    pad = gf.get_component("pad_rectangular")
    port = pad["e1"]
    c = gf.Component()
    (tapered,) = add_auto_tapers(c, [port], "metal_routing")
    expected = ((tapered.x - port.x) ** 2 + (tapered.y - port.y) ** 2) ** 0.5
    assert expected > 0
    assert get_auto_taper_length(port, "metal_routing") == pytest.approx(expected)


def test_get_auto_taper_length_no_taper() -> None:
    xs = gf.get_cross_section("metal_routing")
    c = gf.components.straight(cross_section=xs)
    assert get_auto_taper_length(c["e1"], xs) == 0


@pytest.mark.parametrize("auto_taper", [True, False])
def test_add_pads_bot_default_fanout(auto_taper: bool) -> None:
    """The default fanout_length routes with and without auto tapers."""
    c = gf.components.straight_heater_metal()
    gf.routing.add_pads_bot(c, port_names=("l_e4", "r_e4"), auto_taper=auto_taper)
