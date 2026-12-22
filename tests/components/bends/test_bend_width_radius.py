"""A bend keeps its profile's radius limit and bands when a width is overridden."""

from __future__ import annotations

import gdsfactory as gf
import pytest
from gdsfactory.component_functions._profile import resolve_profile


@pytest.mark.parametrize("width", [0.5, 3.0])
def test_width_override_keeps_the_minimum_radius(width: float) -> None:
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.components.bend_circular(radius=1, width=width)
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.components.bend_euler(radius=1, width=width)


def test_width_override_preserves_profile_properties() -> None:
    base = gf.CrossSection(
        "clad_strip",
        [((1, 0), -0.25, 0.25), ((2, 0), -1.0, 1.0)],
        domain="optical",
        radius_min=5.0,
        simplify=[(0, 0.01)],
    )
    resolved = resolve_profile(None, width=0.8, default=base)
    assert resolved.width == pytest.approx(0.8)
    assert resolved.radius_min == pytest.approx(5.0)
    assert resolved.domain == "optical"
    assert resolved.simplify == [(0, 0.01)]
    assert len(resolved.bands()) == 2


def test_layer_override_returns_a_single_band_rectangle() -> None:
    resolved = resolve_profile(None, layer=(10, 0), width=1.2, default="strip")
    assert resolved.layer == (10, 0)
    assert resolved.width == pytest.approx(1.2)
    assert len(resolved.bands()) == 1
