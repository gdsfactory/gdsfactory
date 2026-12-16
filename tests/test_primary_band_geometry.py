"""Reordering a core and its cladding must not swap their roles."""

import gdsfactory as gf
import pytest


def _stack() -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [((72, 1), -2.0, 2.0), ((1, 0), -0.25, 0.25)],
        core_bands=(1,),
        domain="optical",
    )


def test_nxn_body_and_margin_follow_its_ports() -> None:
    c = gf.c.nxn(cross_section=_stack(), west=2, east=2)
    assert c.area((1, 0)) == 64
    assert c.area((72, 1)) == 0
    assert c["o1"].center == (0, 1.25)
    assert c["o2"].center == (0, 6.75)
    assert c["o1"].width == 0.5


def test_sharp_taper_infers_the_input_core_layer() -> None:
    c = gf.Component()
    a = gf.c.straight(length=10, cross_section=_stack())["o2"]
    b = gf.c.straight(width=1)["o1"].moved(60, 0)
    gf.routing.route_sharp(c, a, b, path_type="straight")
    assert c.area((1, 0)) == pytest.approx(37.5)
    assert c.area((72, 1)) == 0
