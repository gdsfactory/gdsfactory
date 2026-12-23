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


def test_auto_taper_on_the_layer_path_tapers_on_the_route_layer() -> None:
    """With `layer` and `width` there is no cross-section: the taper uses the layer."""
    c = gf.Component()
    p1 = c << gf.components.pad(size=(20, 20))
    p2 = c << gf.components.pad(size=(60, 60))
    p2.move((0, 200))
    gf.routing.route_bundle_electrical(
        c,
        [p1.ports["e2"]],
        [p2.ports["e4"]],
        layer=(49, 0),
        width=5,
        auto_taper=True,
        taper="taper",
    )
    tapers = [inst for inst in c.insts if inst.cell.name.startswith("taper")]
    assert len(tapers) == 2
    assert all(inst.cell.area((49, 0)) > 0 for inst in tapers)


def _route_pads(**kwargs: object) -> tuple[object, object, float, float, float]:
    c = gf.Component()
    p1 = c << gf.components.pad()
    p2 = c << gf.components.pad()
    p2.move((200, 150))
    route = gf.routing.route_single_electrical(
        c, p1.ports["e3"], p2.ports["e1"], **kwargs
    )
    return route.layer, route.width, route.length, c.area((49, 0)), c.area((72, 1))


def test_single_wire_defaults_to_metal_routing() -> None:
    expected = _route_pads(cross_section="metal_routing")
    assert _route_pads() == expected
    assert _route_pads(layer=(49, 0)) == expected


def test_single_wire_none_straight_lengths_are_zero() -> None:
    assert _route_pads(start_straight_length=None, end_straight_length=None) == (
        _route_pads(start_straight_length=0.0, end_straight_length=0.0)
    )


def test_single_wire_width_alone_uses_metal_routing_layer() -> None:
    layer, width, *_ = _route_pads(width=5)
    assert (layer, width) == ((49, 0), 5)
