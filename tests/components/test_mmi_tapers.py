"""An MMI joins the wide end of whatever taper it is given to its body."""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
import pytest


@gf.cell
def _long_shifted_taper(
    length: float = 10,
    width1: float = 0.5,
    width2: float = 1,
    cross_section: str = "strip",
    turn: float = 0,
) -> gf.Component:
    taper = gf.components.taper(
        length=length + 5, width1=width1, width2=width2, cross_section=cross_section
    )
    c = gf.Component()
    ref = c << taper
    ref.move((1.5, 0.4)).rotate(turn)
    c.add_ports(ref.ports)
    return c


@pytest.mark.parametrize("turn", [0, 90])
@pytest.mark.parametrize(("name", "tapers"), [("mmi", 5), ("mmi1x2", 3), ("mmi2x2", 4)])
def test_a_taper_with_its_own_length_and_origin_meets_the_body(
    name: str, tapers: int, turn: float
) -> None:
    default = gf.get_component(name)
    longer = gf.get_component(name, taper=partial(_long_shifted_taper, turn=turn))
    for port in default.ports:
        x, y = port.center
        out = 5 if port.orientation == 0 else -5
        assert longer.ports[port.name].center == pytest.approx((x + out, y))
        assert longer.ports[port.name].orientation == port.orientation
    # The default taper is 0.5 to 1 um wide over 10 um, this one over 15 um.
    assert longer.area((1, 0)) - default.area((1, 0)) == pytest.approx(3.75 * tapers)
