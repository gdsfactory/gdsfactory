"""A leading auxiliary band must not become the layer of a taper."""

import gdsfactory as gf
import pytest
from gdsfactory.routing.auto_taper import add_auto_tapers, auto_taper_to_cross_section


def _profile(layer: tuple[int, int] = (1, 0)) -> gf.CrossSection:
    return gf.CrossSection(
        "stack",
        [((70, 2), -2, 2), (layer, -0.5, 0.5)],
        core_bands=(1,),
        domain="optical",
    )


def test_linear_taper_preserves_cladding_before_the_core() -> None:
    c = gf.c.taper(length=10, width1=0.5, width2=1, cross_section=_profile())
    assert c.area((1, 0)) == pytest.approx(7.5)
    assert c.area((70, 2)) == pytest.approx(37.5)
    for name, width in (("o1", 0.5), ("o2", 1.0)):
        assert c[name].layer == (1, 0)
        assert c[name].width == width


@pytest.mark.parametrize("registered", [False, True])
def test_auto_taper_targets_the_designated_core(registered: bool) -> None:
    c = gf.Component()
    p = gf.Port(
        name="in",
        center=(10, 0),
        orientation=0,
        width=0.5,
        layer=(42, 0),
        port_type="optical",
    )
    profile = _profile((42, 0))
    if registered:
        far = auto_taper_to_cross_section(
            c, p, profile, layer_transitions={p.cross_section_name: "taper"}
        )
    else:
        (far,) = add_auto_tapers(c, [p], profile)
    assert far.width == 1
    assert far.layer == (42, 0)
    assert far.center == (20, 0)
    assert c.area((42, 0)) == pytest.approx(7.5)
    assert c.area((70, 2)) == pytest.approx(37.5)
