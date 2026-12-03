"""bend_circular radial_offset: geometry, PDK defaults and coupling cells."""

from __future__ import annotations

from collections.abc import Iterator

import kfactory as kf
import pytest

import gdsfactory as gf
from gdsfactory.gpdk import PDK

WG = (1, 0)
OFFSET = 0.05


@pytest.fixture
def restore_pdk() -> Iterator[None]:
    gf.clear_cache()
    try:
        yield
    finally:
        gf.clear_cache()
        PDK.activate(force=True)


def _activate_offsets(offsets: dict[str, object], name: str = "radial_offsets") -> None:
    gf.clear_cache()
    PDK.model_copy(update={"name": name, "bend_radial_offsets": offsets}).activate(
        force=True
    )


def _region(c: gf.Component, layer: tuple[int, int] = WG) -> kf.kdb.Region:
    return kf.kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer))).merged()


def _ports(c: gf.Component) -> list[tuple[str, tuple[float, float], float, float]]:
    return [(p.name, p.center, p.orientation, p.width) for p in c.ports]


def _min_gap(c: gf.Component) -> int:
    """Smallest spacing between different polygons on the core layer (dbu)."""
    pairs = _region(c).isolated_check(1000, False, kf.kdb.Metrics.Projection)
    return min(pair.distance() for pair in pairs.each())


def test_zero_offset_matches_legacy_bend() -> None:
    """A copy of the bend before radial_offset existed: an extruded arc."""
    legacy = gf.path.arc(radius=10, angle=90).extrude("strip")
    for radial_offset in (None, 0):
        bend = gf.components.bend_circular(radius=10, radial_offset=radial_offset)
        assert (_region(bend) ^ _region(legacy)).is_empty()
        assert bend.info.get("radial_offset", 0) == 0


@pytest.mark.parametrize("angle", [90, -90, 180])
def test_offset_is_outward_and_keeps_ports(angle: float) -> None:
    ref = gf.components.bend_circular(radius=10, angle=angle, radial_offset=0)
    bend = gf.components.bend_circular(radius=10, angle=angle, radial_offset=OFFSET)
    assert _ports(bend) == _ports(ref)
    assert bend.info["radial_offset"] == OFFSET
    box, box_ref = bend.dbbox(), ref.dbbox()
    # the outer edge (x max) moves out, the inner edge doesn't reach the center
    assert box.right == pytest.approx(box_ref.right + OFFSET)
    if angle == -90:
        assert box.top == pytest.approx(box_ref.top + OFFSET)
    else:
        assert box.bottom == pytest.approx(box_ref.bottom - OFFSET)
    # the core is still one polygon of the same width, on a larger radius
    assert _region(bend).count() == 1
    assert _region(bend).area() == pytest.approx(
        _region(ref).area() * (10 + OFFSET) / 10, rel=1e-3
    )


def _moved(bend: gf.Component, ref: gf.Component, layer: tuple[int, int]) -> int:
    """How far the outer edge of a layer moved (dbu)."""
    return _region(bend, layer).bbox().right - _region(ref, layer).bbox().right


def test_offset_shifts_core_only_by_default() -> None:
    xs = "strip_heater_metal"
    ref = gf.components.bend_circular(cross_section=xs, radial_offset=0)
    bend = gf.components.bend_circular(cross_section=xs, radial_offset=OFFSET)
    assert _ports(bend) == _ports(ref)
    assert _moved(bend, ref, (1, 0)) == round(OFFSET * 1000)
    assert _moved(bend, ref, (47, 0)) == 0


def test_offset_layers() -> None:
    xs = "strip_heater_metal"
    ref = gf.components.bend_circular(cross_section=xs, radial_offset=0)
    bend = gf.components.bend_circular(
        cross_section=xs, radial_offset=OFFSET, radial_offset_layers=["WG", "HEATER"]
    )
    assert _ports(bend) == _ports(ref)
    assert _moved(bend, ref, (1, 0)) == round(OFFSET * 1000)
    assert _moved(bend, ref, (47, 0)) == round(OFFSET * 1000)


def test_offset_layers_must_match_a_section() -> None:
    with pytest.raises(ValueError, match="match no section"):
        gf.components.bend_circular(
            radial_offset=OFFSET, radial_offset_layers=["HEATER"]
        )


def test_trench_defined_waveguide(restore_pdk: None) -> None:
    """The main section is not on the mask; the trenches define the rib."""
    xs = "rib_with_trenches"
    ref = gf.components.bend_circular(cross_section=xs, radius=10, radial_offset=0)
    main_only = gf.components.bend_circular(
        cross_section=xs, radius=10, radial_offset=OFFSET
    )
    trench = (3, 6)
    assert (_region(main_only, trench) ^ _region(ref, trench)).is_empty()

    _activate_offsets({xs: (OFFSET, ["DEEP_ETCH", "WG_ABSTRACT"])})
    ref = gf.components.bend_circular(cross_section=xs, radius=10, radial_offset=0)
    bend = gf.components.bend_circular(cross_section=xs, radius=10)
    assert bend.info["radial_offset"] == OFFSET
    assert _moved(bend, ref, trench) == round(OFFSET * 1000)
    assert _moved(bend, ref, (1, 5)) == round(OFFSET * 1000)
    assert _moved(bend, ref, (1, 0)) == 0


def test_offset_all_angle() -> None:
    ref = gf.components.bend_circular_all_angle(radius=10, angle=60, radial_offset=0)
    bend = gf.components.bend_circular_all_angle(
        radius=10, angle=60, radial_offset=OFFSET
    )
    assert [p.name for p in bend.ports] == [p.name for p in ref.ports]
    for p, p_ref in zip(bend.ports, ref.ports, strict=True):
        assert p.center == pytest.approx(p_ref.center)
    assert bend.dbbox().bottom == pytest.approx(ref.dbbox().bottom - OFFSET)


def test_pdk_default(restore_pdk: None) -> None:
    _activate_offsets(
        {"strip": OFFSET, "rib": lambda radius: 0.5 / radius, "nitride": (0.1, ["WGN"])}
    )
    assert gf.components.bend_circular(radius=10).info["radial_offset"] == OFFSET
    assert (
        gf.components.bend_circular(radius=10, radial_offset=0).info.get(
            "radial_offset", 0
        )
        == 0
    )
    rib = gf.components.bend_circular(radius=20, cross_section="rib")
    assert rib.info["radial_offset"] == pytest.approx(0.025)
    assert (
        gf.components.bend_circular(cross_section="nitride").info["radial_offset"]
        == 0.1
    )
    assert (
        gf.components.bend_circular(cross_section="rib_bbox").info.get(
            "radial_offset", 0
        )
        == 0
    )


def test_pdk_default_is_inherited() -> None:
    base = PDK.model_copy(update={"bend_radial_offsets": {"strip": OFFSET}})
    child = gf.Pdk(name="child", base_pdks=[base], bend_radial_offsets={"rib": 0.1})
    assert child.bend_radial_offsets == {"strip": OFFSET, "rib": 0.1}


def test_unnamed_cross_section_warns(restore_pdk: None) -> None:
    _activate_offsets({"strip": OFFSET})
    with pytest.warns(UserWarning, match="bend_radial_offsets doesn't apply"):
        bend = gf.components.bend_circular(width=0.6)
    assert bend.info.get("radial_offset", 0) == 0


def test_no_warning_without_defaults(recwarn: pytest.WarningsRecorder) -> None:
    gf.components.bend_circular(width=0.65)
    assert not [w for w in recwarn if "bend_radial_offsets" in str(w.message)]


COUPLING_CELLS = [
    "ring_crow",
    "coupler90circular",
    "coupler_bend",
    "coupler_ring_bend",
    "ring_single_bend_coupler",
    "ring_double_bend_coupler",
]


@pytest.mark.parametrize("name", COUPLING_CELLS)
def test_pdk_default_keeps_coupling_gaps(name: str, restore_pdk: None) -> None:
    gap = _min_gap(gf.get_component(name))
    _activate_offsets({"strip": OFFSET})
    assert _min_gap(gf.get_component(name)) == gap


@pytest.mark.parametrize("name", COUPLING_CELLS)
def test_coupling_cells_unchanged_without_defaults(name: str) -> None:
    """Without PDK defaults the bends keep their specs, names and geometry."""
    c = gf.get_component(name)
    for inst in c.insts:
        assert "radial_offset" not in inst.cell.settings or (
            inst.cell.settings["radial_offset"] is None
        )
