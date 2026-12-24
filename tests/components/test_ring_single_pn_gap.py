"""The bus of a PN ring runs at the gap asked for."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("gap", "radius", "doping_angle"),
    [(0.3, 5, 250), (0.2, 5, 250), (0.3, 12, 250), (0.3, 5, 200), (0.3, 5, 300)],
)
def test_the_bus_runs_at_the_gap(
    gap: float, radius: float, doping_angle: float
) -> None:
    c = gf.components.ring_single_pn(gap=gap, radius=radius, doping_angle=doping_angle)
    bus = c["o1"].y + c["o1"].width / 2
    polygons = c.get_polygons(layers=[(1, 0)])[(1, 0)]
    ring = min(y for points in polygons for _, y in points if y > bus)
    assert ring - bus == pytest.approx(gap, abs=0.003)


def test_the_undoped_arc_has_the_given_cross_section() -> None:
    # A strip has no slab, so only the junction draws one.
    strip = gf.components.ring_single_pn(cross_section="strip", doped_heater=False)
    rib = gf.components.ring_single_pn(cross_section="rib", doped_heater=False)
    assert strip.area("SLAB90") < rib.area("SLAB90") - 20
