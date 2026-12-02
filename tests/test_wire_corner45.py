from __future__ import annotations

import klayout.db as kdb
import pytest

import gdsfactory as gf


@pytest.mark.parametrize("width", [None, 2.0, 10.0])
@pytest.mark.parametrize("radius", [5.0, 10.0, 50.0])
def test_wire_corner45_min_width(width: float | None, radius: float) -> None:
    """The corner outline is never narrower than the wire (no acute tips)."""
    c = gf.components.wire_corner45(
        cross_section="metal_routing", width=width, radius=radius
    )
    xs = gf.get_cross_section("metal_routing", **({"width": width} if width else {}))
    assert xs.width is not None
    region = kdb.Region(c.begin_shapes_rec(gf.get_layer(xs.layer)))
    violations = region.width_check(round(xs.width / c.kcl.dbu) - 1)
    assert violations.is_empty(), f"{violations.count()} min-width violations"
