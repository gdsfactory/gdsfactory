"""Cells draw the cross-section they are given: every band, on its own layers."""

from functools import partial

import gdsfactory as gf
import pytest

SI, SLAB, NITRIDE = (1, 0), (3, 0), (34, 0)

CELLS: list[tuple[str, dict[str, object]]] = [
    ("cdsem_straight", {"widths": (0.4, 1.0), "length": 10, "text": None}),
    ("coupler_bent_half", {}),
    ("coupler_bent", {}),
    ("coupler_straight_asymmetric", {}),
    ("coupler90", {}),
    ("coupler90circular", {}),
    ("coupler_full", {}),
    ("dbr_cell", {}),
    ("dbr", {"n": 3}),
    ("dbr_tapered", {}),
    ("mmi_90degree_hybrid", {}),
    ("mode_converter", {}),
    ("mzit", {}),
    ("polarization_splitter_rotator", {}),
    ("taper_from_csv", {}),
    ("terminator", {}),
    ("terminator_spiral", {}),
    ("straight_heater_meander_doped", {"layers_doping": ()}),
]
IDS = [name for name, _ in CELLS]

# The meander's bends are tighter than the rib allows.
SLAB_CELLS = [cell for cell in CELLS if cell[0] != "straight_heater_meander_doped"]


def _cell(name: str, cross_section: str, kwargs: dict[str, object]) -> gf.Component:
    return getattr(gf.c, name)(cross_section=cross_section, **kwargs)


@pytest.mark.parametrize(("name", "kwargs"), CELLS, ids=IDS)
def test_nitride_draws_no_silicon(name: str, kwargs: dict[str, object]) -> None:
    c = _cell(name, "nitride", kwargs)
    assert c.area(NITRIDE) > 0
    assert c.area(SI) == 0


@pytest.mark.parametrize(
    ("name", "kwargs"), SLAB_CELLS, ids=[name for name, _ in SLAB_CELLS]
)
def test_rib_draws_the_slab(name: str, kwargs: dict[str, object]) -> None:
    c = _cell(name, "rib", kwargs)
    assert c.area(SI) > 0
    assert c.area(SLAB) > c.area(SI)


@pytest.mark.parametrize(("name", "kwargs"), CELLS, ids=IDS)
def test_strip_has_only_the_core(name: str, kwargs: dict[str, object]) -> None:
    c = _cell(name, "strip", kwargs)
    assert c.area(SI) > 0
    assert c.area(SLAB) == 0
    assert c.area(NITRIDE) == 0


def test_default_is_strip() -> None:
    for name, kwargs in CELLS:
        assert getattr(gf.c, name)(**kwargs).area(SI) == pytest.approx(
            _cell(name, "strip", kwargs).area(SI)
        )


def test_slab_follows_the_core_in_cdsem_straight() -> None:
    c = gf.c.cdsem_straight(
        widths=(0.4, 1.0), length=10, text=None, cross_section="rib"
    )
    assert c.area(SLAB) == pytest.approx((0.4 + 6) * 10 + (1.0 + 6) * 10)


def test_slab_follows_the_core_in_dbr_cell() -> None:
    c = gf.c.dbr_cell(w1=0.4, w2=0.6, l1=1, l2=2, cross_section="rib")
    assert c.area(SLAB) == pytest.approx((0.4 + 6) * 1 + (0.6 + 6) * 2)


def test_slab_follows_the_core_in_coupler_straight_asymmetric() -> None:
    c = gf.c.coupler_straight_asymmetric(
        length=10, gap=10, width_top=0.5, width_bot=1.0, cross_section="rib"
    )
    assert c.area(SLAB) == pytest.approx((0.5 + 6) * 10 + (1.0 + 6) * 10)


@pytest.mark.parametrize("name", ["taper_strip_0p5_10_100", "taper_strip_0p5_3_36"])
def test_slab_follows_the_core_in_taper_from_csv(name: str) -> None:
    c = gf.c.taper_from_csv(name=name, cross_section="rib")
    length = c["o2"].x - c["o1"].x
    assert c.area(SLAB) == pytest.approx(c.area(SI) + 6 * length, rel=1e-3)


def test_csv_strip_edges_match_factory_grid_rounding() -> None:
    from gdsfactory.component_functions.tapers.taper_from_csv import _band_edges

    widths = [0.5, 0.501, 0.502, 0.503, 0.501, 0.5]
    assert (
        _band_edges("strip", widths)[0]
        == _band_edges(gf.cross_section.strip, widths)[0]
    )


@pytest.mark.parametrize(
    "name", ["taper_from_csv", "dbr_cell", "coupler_straight_asymmetric"]
)
def test_offset_core_matches_each_drawn_face(name: str) -> None:
    xs = gf.CrossSection("offset", [(SI, 0.75, 1.25)], domain="optical")
    c = getattr(gf.c, name)(cross_section=xs)
    polygons = c.get_polygons()[SI]
    for port in c.ports:
        assert port.mirror == (port.orientation == 180)
        [(layer, low, high)] = port.cross_section.bands()
        assert layer == SI
        assert (low + high) / 2 == pytest.approx(1.0)
        face = {
            round(float(y), 6)
            for polygon in polygons
            for x, y in polygon
            if x == pytest.approx(port.x)
        }
        assert {round(port.y - high, 6), round(port.y - low, 6)} <= face


def test_ports_keep_the_slab() -> None:
    c = gf.c.coupler_straight_asymmetric(cross_section="rib", width_top=0.7)
    assert {layer for layer, *_ in c["o2"].cross_section.bands()} == {SI, SLAB}
    assert c["o2"].width == pytest.approx(0.7)
    assert c["o1"].width == pytest.approx(1.0)
    assert len(c.ports) == 4


@pytest.mark.parametrize("factory_first", [False, True])
def test_dbr_cell_replays_bound_cladding_settings(factory_first: bool) -> None:
    factory = partial(
        gf.cross_section.strip, cladding_layers=(SLAB,), cladding_offsets=(1.0,)
    )
    value = factory()
    # Distinct lengths force a cache miss for each representation first.
    length = 1 if factory_first else 2
    for spec in (factory, value) if factory_first else (value, factory):
        c = gf.c.dbr_cell(w1=0.4, w2=1, l1=length, l2=2, cross_section=spec)
        assert c.area(SLAB) == pytest.approx(2.4 * length + 3 * 2)
        assert c["o1"].cross_section.auxiliary_bands == [(SLAB, -1.2, 1.2)]
        assert c["o2"].cross_section.auxiliary_bands == [(SLAB, -1.5, 1.5)]


def test_fixed_profile_spanning_band_follows_the_core() -> None:
    xs = gf.CrossSection(
        "fixed_rib",
        [(SI, -0.25, 0.25), (SLAB, -3.5, 3.5)],
        core_bands=[0],
    )
    c = gf.c.dbr_cell(w1=0.4, w2=0.6, l1=1, l2=2, cross_section=xs)
    assert c.area(SLAB) == pytest.approx((0.4 + 6.5) * 1 + (0.6 + 6.5) * 2)


@pytest.mark.parametrize(
    "name",
    [
        "dbr_cell",
        "coupler_straight_asymmetric",
        "coupler_full",
        "mmi_90degree_hybrid",
        "taper_from_csv",
        "dbr_tapered",
    ],
)
def test_a_dict_cross_section_spec_is_resolved(name: str) -> None:
    kwargs = dict(CELLS)[name]
    named = _cell(name, "rib", kwargs)
    spec = {"cross_section": "rib", "settings": {}}
    resolved = getattr(gf.c, name)(cross_section=spec, **kwargs)
    assert resolved.area(SI) == pytest.approx(named.area(SI))
    assert resolved.area(SLAB) == pytest.approx(named.area(SLAB))


@pytest.mark.parametrize("cell", ["coupler90", "coupler90circular"])
def test_coupler90_bend_profile_can_differ(cell: str) -> None:
    c = gf.get_component(cell, cross_section="nitride", cross_section_bend="strip")
    assert c.area("WG") > 0
    assert c.area("WGN") > 0


@pytest.mark.parametrize(
    "bend",
    ["bend_s_mode_converter", partial(gf.components.bend_s, size=(25, 3))],
)
def test_mode_converter_bend_matches_sm_width(
    bend: gf.typings.ComponentSpecOrComponent,
) -> None:
    c = gf.c.mode_converter(
        gap=0.3,
        length=10,
        coupler_straight_asymmetric="coupler_straight_asymmetric",
        bend=bend,
        taper="taper",
        mm_width=1.2,
        mc_mm_width=1,
        sm_width=0.55,
        taper_length=25,
        cross_section="strip",
    )
    assert c["o1"].width == pytest.approx(1.2)
    assert c["o3"].width == pytest.approx(1.2)
    assert c["o2"].width == pytest.approx(0.55)
    assert c["o4"].width == pytest.approx(0.55)


def test_mode_converter_bend_preserves_cross_section_bands_and_layer() -> None:
    rib_mc = gf.c.mode_converter(sm_width=0.55, cross_section="rib")
    for name in ("o2", "o4"):
        assert rib_mc[name].width == pytest.approx(0.55)
        assert {layer for layer, *_ in rib_mc[name].cross_section.bands()} == {SI, SLAB}
        assert rib_mc[name].cross_section.auxiliary_bands == [(SLAB, -3.275, 3.275)]

    custom = gf.cross_section.cross_section(width=0.6, layer=(2, 0), domain="optical")
    custom_mc = gf.c.mode_converter(sm_width=0.55, cross_section=custom)
    for name in ("o2", "o4"):
        assert custom_mc[name].width == pytest.approx(0.55)
        assert custom_mc[name].layer == (2, 0)
        assert custom_mc[name].cross_section.domain == "optical"
    assert custom_mc.area(SI) == 0
    assert custom_mc.area((2, 0)) > 0


@pytest.mark.parametrize("cross_section", ["strip", "rib"])
@pytest.mark.parametrize("coupler1", ["coupler", None])
@pytest.mark.parametrize("w0", [0.4, 0.5, 0.6])
def test_mzit_couplers_follow_w0(
    w0: float, coupler1: str | None, cross_section: str
) -> None:
    c = gf.c.mzit(w0=w0, coupler1=coupler1, cross_section=cross_section)
    expected = gf.c.straight(width=w0, cross_section=cross_section)["o1"]
    assert [port.name for port in c.ports] == ["o1", "o2", "o3", "o4"]
    for port in c.ports:
        assert port.width == pytest.approx(w0)
        assert port.cross_section.bands() == expected.cross_section.bands()


def test_mzit_lattice_couplers_follow_w0() -> None:
    c = gf.c.mzit_lattice(
        coupler_lengths=(10, 20, 10),
        coupler_gaps=(0.2, 0.3, 0.2),
        delta_lengths=(10, 10),
        mzi=partial(gf.c.mzit, w0=0.6),
    )
    assert [port.width for port in c.ports] == pytest.approx([0.6] * 4)
