"""The heaters of the meander cells span their waveguide rows."""

from __future__ import annotations

import gdsfactory as gf
import gdsfactory.component_functions as cf
import pytest


def _span(c: gf.Component, layer: str) -> tuple[float, float]:
    """The west and east ends of the polygons on `layer`."""
    polygons = c.get_polygons(layers=(layer,), merge=True).popitem()[1]
    xs = [x for polygon in polygons for x, _ in polygon]
    return min(xs), max(xs)


@pytest.mark.parametrize("straight_widths", [None, (0.8, 0.9, 0.8)])
@pytest.mark.parametrize("taper_length", [10.0, 20.0])
def test_metal_heater_spans_the_rows(
    straight_widths: tuple[float, ...] | None, taper_length: float
) -> None:
    c = gf.components.straight_heater_meander(
        n=None if straight_widths else 3,
        straight_widths=straight_widths,
        taper_length=taper_length,
        extension_length=15,
        heater_taper_length=0,
        via_stack=None,
    )
    rows = (c.ports["o1"].x + 15, c.ports["o2"].x - 15)
    assert _span(c, "HEATER") == pytest.approx(rows)


@gf.cell
def _centered_straight(
    length: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
) -> gf.Component:
    """A straight with its origin at the center."""
    c = gf.Component()
    ref = c << gf.components.straight(
        length=length, cross_section=cross_section, width=width
    )
    ref.x = 0
    c.add_ports(ref.ports)
    return c


@pytest.mark.parametrize("straight_widths", [None, (0.8, 0.9, 0.8)])
def test_metal_heater_spans_the_rows_of_a_centered_straight(
    straight_widths: tuple[float, ...] | None,
) -> None:
    c = cf.straight_heater_meander(
        n=None if straight_widths else 3,
        straight_widths=straight_widths or (),
        extension_length=15,
        heater_taper_length=0,
        via_stack=None,
        straight=_centered_straight,
        taper=gf.components.taper,
        taper_cross_section_linear=gf.components.taper_cross_section_linear,
        extend_ports=gf.components.extend_ports,
    )
    rows = (c.ports["o1"].x + 15, c.ports["o2"].x - 15)
    assert _span(c, "HEATER") == pytest.approx(rows)


@pytest.mark.parametrize(
    "settings", [{}, {"taper_length": 15}, {"taper_length": 20}, {"radius": 3.5}]
)
def test_doped_heater_spans_the_rows_and_clears_the_waveguide(
    settings: dict[str, float],
) -> None:
    c = gf.components.straight_heater_meander_doped(extension_length=15, **settings)
    rows = (c.ports["o1"].x + 15, c.ports["o2"].x - 15)
    assert _span(c, "P") == pytest.approx(rows)
    # The heater and the waveguide are both silicon, and must not touch.
    assert len(c.get_polygons(layers=("WG",), merge=True).popitem()[1]) == 2
