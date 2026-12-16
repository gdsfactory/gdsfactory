"""Electrical wire routers use one rectangle on the profile's primary core."""

import gdsfactory as gf
import pytest


def _endpoints() -> tuple[gf.Port, gf.Port]:
    a = gf.Port(
        name="a",
        center=(0, 0),
        orientation=0,
        layer=(49, 0),
        width=2,
        port_type="electrical",
    )
    b = gf.Port(
        name="b",
        center=(50, 0),
        orientation=180,
        layer=(49, 0),
        width=2,
        port_type="electrical",
    )
    return a, b


def test_single_wire_explicit_dimensions_override_profile() -> None:
    c = gf.Component()
    a, b = _endpoints()
    gf.routing.route_single_electrical(
        c, a, b, layer=(49, 0), width=2, cross_section="metal1"
    )
    assert c.area((49, 0)) == pytest.approx(100)


def _metal() -> gf.CrossSection:
    return gf.CrossSection(
        "shielded",
        [((72, 1), -4, 4), ((49, 0), -1, 1)],
        core_bands=(1,),
        domain="electrical",
    )


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("factory", [False, True])
def test_electrical_route_uses_designated_core(bundle: bool, factory: bool) -> None:
    c = gf.Component()
    a, b = _endpoints()
    xs = _metal if factory else _metal()
    if bundle:
        (route,) = gf.routing.route_bundle_electrical(c, [a], [b], cross_section=xs)
    else:
        route = gf.routing.route_single_electrical(c, a, b, cross_section=xs)
    assert c.area((49, 0)) == pytest.approx(100)
    assert c.area((72, 1)) == 0
    assert route.layer == (49, 0)
    assert route.width == 2


@pytest.mark.parametrize("bundle", [False, True])
def test_electrical_route_leaves_existing_ports_in_place(bundle: bool) -> None:
    c = gf.Component()
    c.add_port("o1", 0, 12, 90, gf.rect((1, 0), 0.5), mirror=True)
    a, b = _endpoints()
    if bundle:
        gf.routing.route_bundle_electrical(c, [a], [b], layer=(49, 0), width=2)
    else:
        gf.routing.route_single_electrical(c, a, b, layer=(49, 0), width=2)
    assert [p.name for p in c.ports] == ["o1"]
    assert c["o1"].mirror
    assert c["o1"].center == (0, 12)
