"""The two junction arcs and the heaters have separate metal contacts."""

import inspect

import gdsfactory as gf
import pytest
from shapely import Point, Polygon, union_all

PN = ("sig_left", "gnd_left", "sig_right", "gnd_right")
HEATERS = ("htr_top_sig", "htr_top_gnd", "htr_bot_sig", "htr_bot_gnd")


@pytest.mark.parametrize(("radius", "width"), [(5, 3), (10, 2.8)])
def test_pn_contacts_land_on_separate_tracks(radius: float, width: float) -> None:
    bare = gf.c.ring_double_pn(radius=radius, pn_vias=None)
    c = gf.c.ring_double_pn(radius=radius, pn_vias_width=width)
    old = bare.get_polygons(merge=True)
    new = c.get_polygons(merge=True)
    for layer in ("WG", "NPP", "PPP"):
        key = gf.get_layer_tuple(layer)
        assert union_all([Polygon(p) for p in old[key]]).equals(
            union_all([Polygon(p) for p in new[key]])
        )
    for p in bare.ports:
        assert c[p.name].center == p.center
        assert c[p.name].orientation == p.orientation

    # Each old M1 conductor must land on a different M3 terminal. In
    # particular a ground via must not swallow a nearby heater contact.
    tracks = [Polygon(p) for p in old[gf.get_layer_tuple("M1")]]
    metal = [Polygon(p) for p in new[gf.get_layer_tuple("M3")]]
    assert len(metal) == len(tracks) == 8
    for pad in metal:
        assert sum(pad.intersects(track) for track in tracks) == 1
    for track in tracks:
        assert sum(track.intersects(pad) for pad in metal) == 1

    wg = union_all([Polygon(p) for p in new[gf.get_layer_tuple("WG")]])
    for name in PN:
        p = c[name]
        assert p.port_type == "electrical"
        assert p.width == pytest.approx(width)
        assert p.orientation == 90
        (pad,) = [m for m in metal if m.distance(Point(p.center)) < 1e-9]
        assert p.center == pytest.approx((pad.centroid.x, pad.bounds[3]))
        assert pad.disjoint(wg)
        for layer in ("M2", "VIA1", "VIA2"):
            assert any(pad.covers(Polygon(g)) for g in new[gf.get_layer_tuple(layer)])
        assert (p.x < 0) == name.endswith("left")
        assert (abs(p.x) > radius) == name.startswith("sig")
    assert {pin.name for pin in c.pins} == set(PN + HEATERS)


def test_pn_ports_do_not_depend_on_heaters_or_drop_bus() -> None:
    c = gf.c.ring_double_pn(doped_heater=False, with_drop=False)
    assert {p.name for p in c.ports} == {"o1", "o2", *PN}
    assert {pin.name for pin in c.pins} == set(PN)
    assert list(inspect.signature(gf.c.ring_double_pn).parameters)[12] == "with_drop"


def test_oversized_pn_contact_cannot_cover_the_waveguide() -> None:
    with pytest.raises(ValueError, match="waveguide"):
        gf.c.ring_double_pn(pn_vias_width=4)


def test_inner_contacts_must_fit_between_the_heaters() -> None:
    with pytest.raises(ValueError, match="overlaps another contact"):
        gf.c.ring_double_pn(radius=3.5)


def test_pn_contacts_reject_a_short_at_the_other_end_of_the_track() -> None:
    with pytest.raises(ValueError, match="heater contact touches"):
        gf.c.ring_double_pn(radius=4, doping_angle=120)
    assert (
        "sig_left"
        in gf.c.ring_double_pn(radius=4, doping_angle=120, doped_heater=False).ports
    )


def test_pn_via_needs_a_landing_on_m1() -> None:
    with pytest.raises(ValueError, match="exactly one M1 track"):
        gf.c.ring_double_pn(pn_vias="pad")


def test_contactless_profile_keeps_a_bare_ring() -> None:
    c = gf.c.ring_double_pn(pn_cross_section="rib", doped_heater=False)
    assert {p.name for p in c.ports} == {"o1", "o2", "o3", "o4"}
    assert not c.pins
