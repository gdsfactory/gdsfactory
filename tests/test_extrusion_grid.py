"""A sweep realizes even widths without rewriting the requested aperture."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("method", ["direct", "path", "straight", "strip"])
def test_snap_once_when_drawing(method: str) -> None:
    xs = (
        gf.cross_section.strip(width=0.501)
        if method == "strip"
        else gf.rect((1, 0), 0.501)
    )
    if method == "direct":
        c = gf.Component()
        gf.extrude(c, xs, [(0, 0), (10, 0)])
    elif method == "path":
        c = gf.Path([(0, 0), (10, 0)]).extrude(cross_section=xs)
    else:
        c = gf.c.straight(length=10, cross_section=xs)
    assert xs.bands() == [((1, 0), -0.25, 0.251)]
    assert {y for _, y in c.polygons((1, 0))[0]} == {-0.251, 0.251}
    for p in c.ports:
        assert p.cross_section.bands() == [((1, 0), -0.251, 0.251)]
        assert p.width == 0.502
        assert p.y == 0
        assert not p.mirror
        assert p.cross_section.radius_min == xs.radius_min
    again = gf.c.straight(length=10, cross_section=c["o2"].cross_section)
    assert again.polygons((1, 0)) == c.polygons((1, 0))
    assert again["o2"].cross_section == c["o2"].cross_section


def test_all_bands_and_ports_share_the_sweep_edges() -> None:
    xs = gf.CrossSection(
        "offset",
        [((72, 1), -1.1, -0.899), ((42, 3), -0.25, 0.251)],
        core_bands=(1,),
        domain="optical",
        simplify=[(0, 0.01)],
    )
    c = gf.Component()
    gf.extrude(c, xs, [(0, 0), (10, 0)], extra_ports={0: ("a", "b")})
    assert {y for _, y in c.polygons((72, 1))[0]} == {0.899, 1.101}
    assert c["a"].center == (0, 1)
    assert c["b"].width == 0.202
    p = c["o1"].cross_section
    assert p.bands() == [((72, 1), -1.101, -0.899), ((42, 3), -0.251, 0.251)]
    assert p.domain == "optical"
    assert p.core_bands == [1]
    assert p.simplify == xs.simplify


def test_sampled_width_snaps_around_the_band_centre() -> None:
    xs = gf.cross_section.strip(width=0.501, offset=1)
    assert xs.bands() == [((1, 0), 0.75, 1.251)]
    c = gf.Path([(0, 0), (5, 0), (10, 0)]).extrude(
        cross_section=xs, width_function=lambda t: 0.501 + t * 0.2
    )
    assert c["o1"].cross_section.bands() == [((1, 0), 0.749, 1.251)]
    assert c["o2"].cross_section.bands() == [((1, 0), 0.649, 1.351)]
    assert {y for x, y in c.polygons((1, 0))[0] if x == 0} == {-1.251, -0.749}


def test_width_override_keeps_the_offset_and_cladding() -> None:
    xs = gf.cross_section.cross_section(
        width=0.501,
        offset=-1,
        domain="optical",
        cladding_layers=[(72, 1)],
        cladding_offsets=[1.0],
    )
    changed = gf.cross_section.with_width(xs, 0.701)
    assert changed.bands() == [((1, 0), -1.35, -0.649), ((72, 1), -1.25, 1.251)]
    c = gf.c.straight(cross_section=changed)
    assert c["o1"].cross_section.bands() == [
        ((1, 0), -1.351, -0.649),
        ((72, 1), -1.251, 1.251),
    ]


def test_inferred_sharp_route_from_an_odd_port() -> None:
    a = gf.Port(name="a", center=(0, 0), orientation=0, layer=(1, 0), width=0.501)
    b = gf.Port(name="b", center=(10, 0), orientation=180, layer=(1, 0), width=1.001)
    c = gf.Component()
    gf.routing.route_sharp(c, a, b, path_type="straight")
    route = list(c.insts)[0].cell
    assert a.width == 0.501
    assert route["o1"].width == 0.502
    assert route["o2"].width == 1.002
    assert {y for x, y in route.polygons((1, 0))[0] if x == 10} == {-0.501, 0.501}
    assert {y for x, y in route.polygons((1, 0))[0] if x == 0} == {-0.251, 0.251}
