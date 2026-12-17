"""Transition terminals must describe the band actually swept at each end."""

import gdsfactory as gf
import pytest


def _profiles() -> tuple[gf.CrossSection, gf.CrossSection]:
    return (
        gf.CrossSection("a", [((50, 0), -1, 1), ((2, 0), 2, 3)], domain="electrical"),
        gf.CrossSection("b", [((50, 0), -0.5, 0.5), ((2, 0), 2, 4)], domain="optical"),
    )


@pytest.mark.parametrize("asymmetric", [False, True])
def test_transition_endpoints_retain_their_own_profiles(asymmetric: bool) -> None:
    a, b = _profiles()
    transition = gf.path.transition_asymmetric if asymmetric else gf.path.transition
    c = gf.path.extrude_transition(gf.path.straight(length=5), transition(a, b))
    for name, xs in (("o1", a), ("o2", b)):
        assert c[name].domain == xs.domain
        assert c[name].width == xs.width
        assert c[name].cross_section.bands() == xs.bands()
    assert c["o1"].mirror
    assert c["o3"].layer == (2, 0)
    assert c["o4"].width == 2


@pytest.mark.parametrize("api", ["component", "path", "asymmetric"])
@pytest.mark.parametrize("shift", [0.0, 0.1])
@pytest.mark.parametrize("reflected", [False, True])
def test_transition_leads_meet_both_edges_of_every_band(
    api: str, shift: float, reflected: bool
) -> None:
    rail, core = (72, 1), (42, 0)
    a = gf.CrossSection(
        "a",
        [(rail, 1, 2), (core, shift - 0.25, shift + 0.25)],
        [1],
        radius_min=5,
        domain="optical",
        simplify=[(0, 0.01)],
    )
    b = gf.CrossSection(
        "b", [(core, -shift - 0.5, -shift + 0.5), (rail, 1, 2)], domain="optical"
    )
    if api == "component":
        cell = gf.c.taper_cross_section(cross_section1=a, cross_section2=b, length=10)
    else:
        transition = (
            gf.path.transition_asymmetric if api == "asymmetric" else gf.path.transition
        )
        cell = gf.path.extrude_transition(gf.path.straight(length=10), transition(a, b))
    top = gf.Component()
    ref = top.add_ref(cell, angle=90, reflection=reflected)
    for name in ("o1", "o2"):
        p = ref[name]
        lead = top << gf.c.straight(length=3, cross_section=p.cross_section)
        lead.connect("o1", p)
    polygons = top.get_polygons_points(by="tuple")
    for layer in (core, rail):
        for y in (0, 10):
            edges = [{x for x, v in poly if v == y} for poly in polygons[layer]]
            before, after = [edge for edge in edges if edge]
            assert before == after
    face = cell["o1"].cross_section
    assert face.core_bands == a.core_bands
    assert face.simplify == a.simplify
    assert face.radius_min == a.radius_min
    assert face.domain == a.domain
    if api == "component":
        assert face == a
    else:
        assert cell["o1"].center == pytest.approx((0, -shift))
        assert face.auxiliary_bands == [(rail, 1 - shift, 2 - shift)]


def test_each_core_port_can_extend_the_entire_stack() -> None:
    a, b, rail = (1, 0), (2, 0), (3, 0)
    xs = gf.CrossSection(
        "stack",
        [(a, -0.5, -0.3), (rail, 1, 2), (b, 0.2, 0.6)],
        [0, 2],
        domain="optical",
        simplify=[(0, 0.01), (2, 0.02)],
    )
    cell = gf.path.extrude_transition(
        gf.path.straight(length=10), gf.path.transition(xs, xs)
    )
    for name, layer in (("o1", a), ("o3", b)):
        top = gf.Component()
        port = (top << cell)[name]
        profile = port.cross_section
        assert profile.layer == layer
        assert len(profile.cores) == 2
        assert profile.simplify == (
            xs.simplify if layer == a else [(0, 0.02), (2, 0.01)]
        )
        lead = top << gf.c.straight(length=3, cross_section=profile)
        lead.connect("o1", port)
        polygons = top.get_polygons_points(by="tuple")
        for key in (a, b, rail):
            before, after = [{y for x, y in poly if x == 0} for poly in polygons[key]]
            assert before == after
    assert cell["o5"].cross_section.bands() == [(rail, -0.5, 0.5)]


@pytest.mark.parametrize("reverse", [False, True])
def test_odd_multiband_aperture_uses_a_whole_grid_translation(reverse: bool) -> None:
    xs = gf.CrossSection(
        "odd", [((1, 0), -0.15, 0.351), ((2, 0), 1, 2)], domain="optical"
    )
    c = gf.path.extrude_transition(
        gf.path.straight(length=10), gf.path.transition(xs, xs)
    )
    top = gf.Component()
    p = (top << c)["o1"]
    assert p.center == pytest.approx((0, -0.1))
    assert p.width == 0.501
    lead = top << gf.c.straight(length=3, cross_section=p.cross_section)
    # connect uses the destination frame, so reverse the moving strip
    # explicitly when attaching its far end rather than its start.
    lead.connect("o2" if reverse else "o1", p, mirror=reverse)
    for polys in top.get_polygons_points(by="tuple").values():
        before, after = [{y for x, y in poly if x == 0} for poly in polys]
        assert before == after


def test_transition_honours_explicit_section_port_types() -> None:
    a, b = _profiles()
    c = gf.path.extrude_transition(
        gf.path.straight(length=5),
        gf.path.transition(a, b),
        ports={0: ("a", "b", "vertical_te"), 1: ("p", "q", "electrical")},
    )
    assert c["a"].port_type == c["b"].port_type == "vertical_te"
    assert c["a"].domain == c["b"].domain == "optical"
    assert c["p"].domain == c["q"].domain == "electrical"
    assert c["p"].layer == c["q"].layer == (2, 0)


def test_transition_does_not_round_each_half_of_an_odd_band() -> None:
    x = gf.CrossSection("odd", [((50, 0), -0.25, 0.251)], domain="electrical")
    c = gf.path.extrude_transition(gf.path.straight(length=5), gf.path.transition(x, x))
    assert c["o1"].width == c["o2"].width == 0.501
    assert c["o2"].center == pytest.approx((5, -0.0005))
