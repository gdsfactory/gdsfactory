"""A width override belongs to the requested profile, not a generic strip."""

from functools import partial

import gdsfactory as gf
import pytest

CORE = (26, 0)
CLAD = (27, 0)


@pytest.mark.parametrize("name", ["straight", "straight_all_angle", "wire_straight"])
@pytest.mark.parametrize("resolved", [False, True])
def test_straight_width_respects_the_profile(name: str, resolved: bool) -> None:
    settings = {
        "layer": CORE,
        "width": 0.5,
        "cladding_layers": (CLAD,),
        "cladding_offsets": (1.0,),
    }
    spec = {"cross_section": "strip", "settings": settings}
    profile = gf.get_cross_section(spec) if resolved else spec
    # A realized value has fixed auxiliary bands. Only a factory can
    # recompute a cladding width that depends on the width argument.
    expected = 2.5 if resolved else 3.0
    c = getattr(gf.components, name)(length=10, cross_section=profile, width=1.0)
    assert c.area(layer=CORE) == pytest.approx(10)
    assert c.area(layer=CLAD) == pytest.approx(expected * 10)
    for port in c.ports:
        assert port.width == 1
        assert port.cross_section.bands() == [
            (CORE, -0.5, 0.5),
            (CLAD, -expected / 2, expected / 2),
        ]
    assert settings["width"] == 0.5


@pytest.mark.parametrize("name", ["straight", "straight_all_angle", "wire_straight"])
@pytest.mark.parametrize("factory_first", [False, True])
def test_bound_reference_and_value_have_the_same_fixed_bands(
    name: str,
    factory_first: bool,
) -> None:
    # These inputs have the same canonical reference. They must produce
    # the same geometry even before the first result is cached.
    ref = partial(
        gf.cross_section.strip,
        layer=CORE,
        cladding_layers=(CLAD,),
        cladding_offsets=(1.0,),
    )
    value = ref()
    for spec in (ref, value) if factory_first else (value, ref):
        # Separate lengths prevent a previous test case from supplying a hit.
        length = 8 if factory_first else 9
        c = getattr(gf.c, name)(length=length, cross_section=spec, width=1.0)
        assert c.area(layer=CLAD) == pytest.approx(2.5 * length)


def test_literal_profile_keeps_its_spanning_band() -> None:
    xs = gf.CrossSection(
        "fixed",
        [(CLAD, -1.25, 1.25), (CORE, -0.25, 0.25)],
        core_bands=[1],
        domain="optical",
    )
    c = gf.c.straight(length=8, cross_section=xs, width=1)
    assert c.area(CORE) == pytest.approx(8)
    assert c.area(CLAD) == pytest.approx(20)
    for port in c.ports:
        assert port.cross_section.auxiliary_bands == xs.auxiliary_bands


@pytest.mark.parametrize("name", ["straight", "straight_all_angle"])
def test_zero_length_uses_overridden_profile_for_both_ports(name: str) -> None:
    spec = {
        "cross_section": "strip",
        "settings": {
            "layer": CORE,
            "cladding_layers": (CLAD,),
            "cladding_offsets": (1.0,),
        },
    }
    c = getattr(gf.components, name)(length=0, cross_section=spec, width=2)
    assert len(c.ports) == 2
    for port in c.ports:
        assert port.cross_section.bands() == [(CORE, -1, 1), (CLAD, -2, 2)]
