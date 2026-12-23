"""Widths are snapped once; explicit band edges remain physical values."""

from pathlib import Path

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("width", "expected"), [(0.5006, 0.5), (0.501, 0.502), (1.001, 1.002)]
)
def test_width_inputs_snap_directly(width: float, expected: float) -> None:
    layer = (1, 0)
    xs = gf.cross_section.strip(width=width)
    port = gf.Port(name="a", width=width, layer=layer)
    for profile in (
        xs,
        gf.rect(layer, width),
        port.cross_section,
        gf.Component()
        .add_port("b", center=(0, 0), orientation=0, width=width, layer=layer)
        .cross_section,
        gf.Port(port=port, width=width).cross_section,
        gf.cross_section.with_width(gf.rect(layer, 2), width),
        gf.c.straight(width=width)["o1"].cross_section,
        gf.c.taper(width1=width, width2=width)["o1"].cross_section,
    ):
        assert profile.core == (layer, -expected / 2, expected / 2)
        assert profile.width == expected
    reference = gf.rect(layer, width).reference
    assert reference is not None
    assert reference["params"]["width"] == round(expected * 1000)


def test_nxn_and_straight_share_the_same_aperture() -> None:
    xs = gf.cross_section.strip(width=0.501)
    odd = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
    for box, width in (
        (gf.c.nxn(west=2, cross_section=xs), 0.502),
        (gf.c.nxn(west=2, wg_width=0.501), 0.502),
        (gf.c.nxn(west=2, cross_section=odd), 0.501),
    ):
        c = gf.Component()
        ref = c << box
        p = ref["o1"]
        assert p.center == pytest.approx((0, 1 + width / 2), abs=1e-14)
        assert p.width == width
        straight = c << gf.c.straight(cross_section=p.cross_section)
        # Both the box port and o2 are unmirrored. The literal odd band
        # is asymmetric by one grid unit and needs a flip to face the box.
        straight.connect("o2", p, mirror=p.cross_section.is_asymmetric())
        assert straight["o2"].center == p.center


@pytest.mark.parametrize("literal", [True, False])
def test_extrusion_uses_supplied_bands(literal: bool) -> None:
    xs = (
        gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
        if literal
        else gf.cross_section.strip(width=0.501)
    )
    c = gf.Component()
    gf.extrude(c, xs, [(0, 0), (10, 0)])
    for result in (
        c,
        gf.Path([(0, 0), (10, 0)]).extrude(cross_section=xs),
        gf.c.straight(length=10, cross_section=xs),
    ):
        assert {y for _, y in result.polygons((1, 0))[0]} == {
            -0.251,
            0.25 if literal else 0.251,
        }
        assert result["o1"].cross_section == result["o2"].cross_section == xs
        assert result["o1"].width == (0.501 if literal else 0.502)


@pytest.mark.parametrize("suffix", [".gds", ".oas"])
def test_recorded_edges_survive_import(tmp_path: Path, suffix: str) -> None:
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
    c = gf.c.straight(cross_section=xs)
    path = tmp_path / ("odd" + suffix)
    with pytest.warns(UserWarning, match="foreign rectangle"):
        c.write(path)
    p = gf.import_gds(path)["o1"]
    assert p.cross_section == xs
    assert gf.c.straight(cross_section=p.cross_section)["o2"].width == 0.501


def test_width_sections_and_cladding_snap_about_grid_centres() -> None:
    xs = gf.cross_section.cross_section(
        width=0.501,
        offset=0.1006,
        sections=(gf.Section(width=0.201, offset=-1, layer=(2, 0)),),
        cladding_layers=((72, 1),),
        cladding_offsets=(1,),
        domain="optical",
    )
    assert xs.core == ((1, 0), -0.15, 0.352)
    assert xs.auxiliary_bands == [((2, 0), -1.101, -0.899), ((72, 1), -1.251, 1.251)]
    resized = gf.cross_section.with_width(xs, 0.701)
    assert resized.core == ((1, 0), -0.25, 0.452)
    assert resized.auxiliary_bands == xs.auxiliary_bands


def test_auxiliary_band_edges_are_not_width_requests() -> None:
    from gdsfactory.cross_section.utils import section_cross_section

    rail = ((42, 0), 0.25, 0.451)
    xs = gf.CrossSection("rails", [((1, 0), -0.25, 0.25), rail], domain="optical")
    for c in (
        gf.c.coupler90(cross_section_bend=xs),
        gf.c.coupler90circular(cross_section_bend=xs),
    ):
        assert c["e1"].width == c["e2"].width == 0.201
    assert section_cross_section(rail)[0].core == rail


def test_sampled_offset_does_not_resize_width() -> None:
    xs = gf.cross_section.strip(width=0.501)
    c = gf.Path([(0, 0), (10, 0)]).extrude(
        cross_section=xs, offset_function=lambda _: 0.0005
    )
    assert c["o1"].cross_section.core == ((1, 0), -0.25, 0.252)


@pytest.mark.parametrize("width", [-0.0001, float("nan"), float("inf"), 2147483.647])
def test_invalid_width(width: float) -> None:
    with pytest.raises(ValueError, match="width"):
        gf.rect((1, 0), width)


def test_subgrid_width() -> None:
    with pytest.raises(ValueError, match="non-positive"):
        gf.cross_section.strip(width=0.0009)


def test_explicit_samples_are_not_width_requests() -> None:
    xs = gf.rect((1, 0), 1)
    c = gf.Component()
    gf.extrude(c, xs, [(0, 0), (10, 0)], band_offsets={0: ([-0.25] * 2, [0.251] * 2)})
    assert c["o1"].width == 0.501
    assert {y for _, y in c.polygons((1, 0))[0]} == {-0.251, 0.25}


def test_sampled_width_snaps_around_the_band_centre() -> None:
    xs = gf.cross_section.strip(width=0.501, offset=1)
    assert xs.bands() == [((1, 0), 0.749, 1.251)]
    c = gf.Path([(0, 0), (10, 0)]).extrude(
        cross_section=xs, width_function=lambda t: 0.501 + t * 0.2
    )
    assert c["o1"].cross_section == xs
    assert c["o2"].cross_section.bands() == [((1, 0), 0.649, 1.351)]


def test_explicit_width_override_snaps_even_when_equal() -> None:
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251), ((72, 1), -1, 1.001)])
    assert gf.cross_section.with_width(xs, xs.width).bands() == [
        ((1, 0), -0.251, 0.251),
        ((72, 1), -1, 1.001),
    ]
    assert gf.Port(cross_section=xs).width == 0.501


def test_inferred_sharp_route_from_an_odd_port() -> None:
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)])
    a = gf.Port(name="a", center=(0, 0), orientation=0, cross_section=xs)
    b = gf.Port(name="b", center=(10, 0), orientation=180, layer=(1, 0), width=1.001)
    c = gf.Component()
    gf.routing.route_sharp(c, a, b, path_type="straight")
    route = list(c.insts)[0].cell
    assert a.width == 0.501
    assert route["o1"].width == 0.502
    assert route["o2"].width == 1.002
