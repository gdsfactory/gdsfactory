"""Reordering a core and its cladding must not swap their roles."""

from collections.abc import Callable
from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory.components.rings.ring_pn import _ring_arc


def _stack() -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [((72, 1), -2.0, 2.0), ((1, 0), -0.25, 0.25)],
        core_bands=(1,),
        domain="optical",
    )


def test_band_roles_follow_indices_not_layers_or_values() -> None:
    rail = ((1, 0), -1.0, -0.5)
    other = ((1, 0), 0.5, 1.0)
    heater = ((47, 2), -2.0, 2.0)
    xs = gf.CrossSection(
        "rails", [heater, rail, rail, other], core_bands=(3, 1), domain="optical"
    )
    port = gf.c.straight(cross_section=xs)["o2"]
    for profile in (xs, port.cross_section):
        assert profile.core_bands == [1, 3]
        assert profile.core == rail
        assert profile.cores == [rail, other]
        assert profile.auxiliary_bands == [heater, rail]
        profile.cores.clear()
        assert profile.cores == [rail, other]


def test_one_band_is_the_whole_core() -> None:
    xs = gf.rect((42, 3), 0.5)
    assert xs.core == ((42, 3), -0.25, 0.25)
    assert xs.cores == xs.bands()
    assert xs.auxiliary_bands == []


@pytest.mark.parametrize(
    "factory",
    [
        gf.c.coupler_broadband,
        partial(gf.c.mmi1x2_with_sbend, with_sbend=False),
        partial(_ring_arc, slab_simplify=0.05),
    ],
)
def test_reordering_the_slab_preserves_polygons(
    factory: Callable[..., gf.Component],
) -> None:
    core = ((1, 0), -0.25, 0.25)
    slab = (gf.get_layer_tuple("SLAB90"), -2.0, 2.0)
    first = gf.CrossSection("stack", [core, slab], domain="optical")
    second = gf.CrossSection("stack", [slab, core], core_bands=(1,), domain="optical")
    a = factory(cross_section=first)
    b = factory(cross_section=second)
    for layer in (core[0], slab[0]):
        assert a.polygons(layer)
        assert a.polygons(layer) == b.polygons(layer)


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
