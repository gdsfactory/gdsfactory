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


@pytest.mark.parametrize("width", [None, 2.0, 2.5, 3.333, 0.777])
def test_wire_corner45_ports_on_metal_ends(width: float | None) -> None:
    """Metal ends exactly on each port face: no overhang and no gap."""
    c = gf.components.wire_corner45(cross_section="metal_routing", width=width)
    xs = gf.get_cross_section("metal_routing", **({"width": width} if width else {}))
    assert xs.layer is not None
    metal = kdb.Region(c.begin_shapes_rec(gf.get_layer(xs.layer))).merged()
    dbu = c.kcl.dbu
    for port in c.ports:
        w = port.dwidth / 2
        trans = port.dcplx_trans
        outside = kdb.DBox(0, -w, 2 * dbu, w).transformed(trans)
        inside = kdb.DBox(-2 * dbu, -w + dbu, 0, w - dbu).transformed(trans)
        overhang = metal & kdb.Region(outside.to_itype(dbu))
        gap = kdb.Region(inside.to_itype(dbu)) - metal
        assert overhang.is_empty(), f"metal beyond port {port.name}"
        assert gap.is_empty(), f"gap at port {port.name}"
