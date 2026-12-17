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
