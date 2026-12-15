from collections.abc import Iterator

import gdsfactory as gf
import pytest
from gdsfactory.gpdk import LAYER


def test_get_cross_section() -> None:
    assert gf.pdk.get_cross_section("strip") == gf.cross_section.strip()
    assert (
        gf.pdk.get_cross_section(gf.cross_section.strip()) == gf.cross_section.strip()
    )
    cross_section = {"cross_section": "strip", "settings": {"width": 1}}
    xs = gf.get_cross_section(cross_section)
    assert xs.width == 1


def test_get_layer() -> None:
    assert gf.get_layer(1) == LAYER.WG
    assert gf.get_layer((1, 0)) == LAYER.WG
    assert gf.get_layer("WG") == LAYER.WG


def _make_pdk() -> gf.Pdk:
    return gf.Pdk(
        name="test",
        layers=LAYER,
        cross_sections={"strip": gf.cross_section.strip},
    )


def test_pdk_copy() -> None:
    """Regression test for #4485: copy.copy(pdk) must not raise AttributeError."""
    import copy

    pdk = _make_pdk()
    pdk_copy = copy.copy(pdk)
    assert pdk_copy.name == pdk.name
    assert pdk_copy.cross_sections == pdk.cross_sections


@pytest.fixture
def restore_kcl_state() -> Iterator[None]:
    from gdsfactory.gpdk import PDK

    original_dbu = gf.kcl.dbu
    gf.clear_cache()
    try:
        yield
    finally:
        gf.clear_cache()
        gf.kcl.dbu = original_dbu
        PDK.activate(force=True)


def _registered_layers() -> set[tuple[int, int]]:
    layout = gf.kcl.layout
    return {
        (layout.get_info(i).layer, layout.get_info(i).datatype)
        for i in layout.layer_indexes()
    }


def test_get_cross_section_named_profile_rescales_like_factory() -> None:
    """A profile named after its factory is rebuilt by that factory."""
    xs = gf.get_cross_section("rib")
    wide = gf.get_cross_section(xs, width=2)
    assert wide == gf.get_cross_section("rib", width=2)
    _, slab = wide.get_sections()
    assert (slab.section_min, slab.section_max) == (-4.0, 4.0)

    assert gf.get_cross_section(xs, layer="WGN") == gf.get_cross_section(
        "rib", layer="WGN"
    )


def test_get_cross_section_invalid_spec_raises() -> None:
    with pytest.raises(ValueError, match="cross_section name is required"):
        gf.get_cross_section({"settings": {"width": 1}})

    with pytest.raises(ValueError, match="expects a CrossSectionSpec"):
        gf.get_cross_section(42)  # ty: ignore[invalid-argument-type] - exercise runtime rejection


def test_taper_cross_section_instance_matches_str_spec() -> None:
    """Taper with a resolved CrossSection tapers like the string spec (#4588).

    The instance form is built first: it must not depend on a previously
    cached string-spec cell.
    """
    t_obj = gf.components.taper(width2=10, cross_section=gf.get_cross_section("strip"))
    t_str = gf.components.taper(width2=10, cross_section="strip")
    assert [p.width for p in t_obj.ports] == [0.5, 10.0]
    assert [p.width for p in t_str.ports] == [0.5, 10.0]
