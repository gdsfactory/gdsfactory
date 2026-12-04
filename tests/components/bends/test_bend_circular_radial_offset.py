"""bend_circular radial_offset: geometry, PDK defaults and coupling cells."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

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


def _conformance_params(all_angle: bool) -> list[object]:
    from tests.components.bends import test_bend_conformance as conformance

    uses = conformance.ALL_ANGLE_USES if all_angle else conformance.MANHATTAN_USES
    bend = "bend_circular_all_angle" if all_angle else "bend_circular"
    params = []
    for use in uses:
        issue = conformance.KNOWN_FAILURES.get((bend, use.__name__))
        marks = [pytest.mark.xfail(reason=issue, strict=True)] if issue else []
        params.append(pytest.param(use, bend, id=use.__name__, marks=marks))
    return params


@pytest.mark.parametrize(
    ("use", "bend"), [*_conformance_params(False), *_conformance_params(True)]
)
def test_pdk_default_in_every_use(use: object, bend: str, restore_pdk: None) -> None:
    """Every bend use from the conformance suite, with a PDK default offset."""
    from tests.components.bends import test_bend_conformance as conformance

    _activate_offsets({"strip": OFFSET})
    conformance._check(use, bend)  # type: ignore[arg-type]


# Properties of offset bends over radii, angles, offsets and cross-sections.
PROPERTY_CROSS_SECTIONS = {
    "strip": ("strip", None),
    "rib_core": ("rib", None),
    "rib_all": ("rib", ["WG", "SLAB90"]),
    "heater_both": ("strip_heater_metal", ["WG", "HEATER"]),
    "trenches": ("rib_with_trenches", ["DEEP_ETCH", "WG_ABSTRACT"]),
}
MANHATTAN_ANGLES = [90, -90, 180, -180]
ALL_ANGLE_ANGLES = [30, 120, -45, 179]


def _layer_regions(
    c: gf.Component | gf.ComponentAllAngle,
) -> dict[object, kf.kdb.Region]:
    out = {}
    for li in c.kcl.layer_indexes():
        if isinstance(c, gf.ComponentAllAngle):
            r = kf.kdb.Region()
            for shape in c.shapes(li).each():
                r.insert(shape.to_itype(c.kcl.dbu))
        else:
            r = kf.kdb.Region(c.begin_shapes_rec(li))
        if not r.is_empty():
            out[c.kcl.get_info(li)] = r.merged()
    return out


def _same(a: kf.kdb.Region, b: kf.kdb.Region, tolerance: int = 2) -> bool:
    x = a ^ b
    return x.is_empty() or x.sized(-tolerance).is_empty()


@pytest.mark.parametrize("radius", [5, 37.3])
@pytest.mark.parametrize("radial_offset", [0.05, -0.05, 0.3])
@pytest.mark.parametrize("xs_name", PROPERTY_CROSS_SECTIONS)
@pytest.mark.parametrize(
    ("all_angle", "angle"),
    [(False, a) for a in MANHATTAN_ANGLES] + [(True, a) for a in ALL_ANGLE_ANGLES],
)
def test_offset_properties(
    radius: float, radial_offset: float, xs_name: str, all_angle: bool, angle: float
) -> None:
    """Offset bends keep their ports, polygons and unshifted layers.

    Shifted layers are the arc of radius R + offset, away from the stubs at the
    ends.
    """
    xs, layers = PROPERTY_CROSS_SECTIONS[xs_name]
    fn = (
        gf.components.bend_circular_all_angle
        if all_angle
        else gf.components.bend_circular
    )
    kw = dict(
        radius=radius,
        angle=angle,
        cross_section=xs,
        angular_step=0.5,
        allow_min_radius_violation=True,
    )
    ref = fn(radial_offset=0, **kw)
    bend = fn(radial_offset=radial_offset, radial_offset_layers=layers, **kw)
    bigger = fn(radial_offset=0, **{**kw, "radius": radius + radial_offset})

    for p, p_ref in zip(bend.ports, ref.ports, strict=True):
        assert (p.name, p.width, p.port_type) == (
            p_ref.name,
            p_ref.width,
            p_ref.port_type,
        )
        assert p.center == pytest.approx(p_ref.center)
        assert p.orientation == pytest.approx(p_ref.orientation)

    x = gf.get_cross_section(xs)
    sections = x.get_sections()
    shifted = (
        {sections[0].layer}
        if layers is None
        else {gf.get_layer_info(layer) for layer in layers}
    )
    reach = max(max(abs(s.section_min), abs(s.section_max)) for s in sections)
    ends = kf.kdb.Region()
    for p in ref.ports:
        cx, cy = round(p.center[0] * 1000), round(p.center[1] * 1000)
        r = round((reach + abs(radial_offset) + 0.15) * 1000)
        ends.insert(
            kf.kdb.Polygon.ellipse(kf.kdb.Box(cx - r, cy - r, cx + r, cy + r), 64)
        )
    sign = 1 if angle > 0 else -1
    move = kf.kdb.Trans(0, False, 0, round(-sign * radial_offset * 1000))

    r_ref, r_bend, r_big = (
        _layer_regions(ref),
        _layer_regions(bend),
        _layer_regions(bigger),
    )
    for layer in set(r_ref) | set(r_bend):
        if layer in x.bbox_sections:
            continue
        a = r_ref.get(layer, kf.kdb.Region())
        b = r_bend.get(layer, kf.kdb.Region())
        assert b.count() == a.count(), layer
        if layer in shifted:
            expected = r_big.get(layer, kf.kdb.Region()).transformed(move)
            assert _same(b - ends, expected - ends), layer
        else:
            assert (a ^ b).is_empty(), layer


@pytest.mark.parametrize("angle", MANHATTAN_ANGLES)
@pytest.mark.parametrize("xs_name", ["strip", "rib_all", "trenches"])
def test_offset_off_grid_placement(angle: float, xs_name: str) -> None:
    """Bend and straights placed at off-grid angles stay one polygon per layer."""
    xs, layers = PROPERTY_CROSS_SECTIONS[xs_name]
    bend = gf.components.bend_circular(
        radius=10,
        angle=angle,
        cross_section=xs,
        radial_offset=OFFSET,
        radial_offset_layers=layers,
    )
    inner = gf.Component()
    b = inner << bend
    for name in ("o1", "o2"):
        s = inner << gf.components.straight(length=5, cross_section=xs)
        s.connect("o1", b.ports[name])
    top = gf.Component()
    for k, rotation in enumerate((0, 17.3, 33.1, 61.7)):
        top.create_inst(
            inner, kf.kdb.DCplxTrans(1, rotation, False, 100 * k + 0.1234, 0.4321)
        )
    for layer, region in _layer_regions(inner).items():
        flat = kf.kdb.Region(top.begin_shapes_rec(top.kcl.layer(layer))).merged()
        assert flat.count() == 4 * region.count(), layer
        assert flat.isolated_check(5, False, kf.kdb.Metrics.Projection).is_empty(), (
            layer
        )


@pytest.mark.parametrize("angle", [270, -270])
def test_offset_over_180_degrees_has_no_notch(angle: float) -> None:
    """The lines of the end faces cross the arc again; it stays shifted there.

    The start face is on x = 0 and crosses the arc at (0, +-2R). The end face
    is on y = +-R and crosses the arc at (R, +-R). The core across 1 dbu wide
    cuts through those points is the same on both sides of the line.
    """
    radius = 10_000  # dbu
    sign = 1 if angle > 0 else -1
    core = _region(
        gf.components.bend_circular(radius=10, angle=angle, radial_offset=OFFSET)
    )

    def column(x: int) -> list[tuple[int, int]]:
        box = kf.kdb.Box(x, -3 * radius, x + 1, 3 * radius)
        cut = core & kf.kdb.Region(box) & kf.kdb.Region(_far_side(sign, radius))
        return [(p.bbox().bottom, p.bbox().top) for p in cut.each()]

    def row(y: int) -> list[tuple[int, int]]:
        box = kf.kdb.Box(radius // 2, y, 2 * radius, y + 1)
        return [(p.bbox().left, p.bbox().right) for p in (core & box).each()]

    assert column(-1) == column(0) == column(1) != []
    y = sign * radius
    assert row(y - 1) == row(y) == row(y + 1) != []


def _far_side(sign: int, radius: int) -> kf.kdb.Box:
    """The half plane, away from the start port, with the top of the arc."""
    return (
        kf.kdb.Box(-3 * radius, radius, 3 * radius, 3 * radius)
        if sign > 0
        else kf.kdb.Box(-3 * radius, -3 * radius, 3 * radius, -radius)
    )


@pytest.mark.parametrize("length", [800, 1000, 1400])
def test_spiral_racetrack_fixed_length_keeps_ports_and_length(length: float) -> None:
    ref = gf.components.spiral_racetrack_fixed_length(
        length=length, bend="bend_circular"
    )
    c = gf.components.spiral_racetrack_fixed_length(
        length=length,
        bend=partial(gf.components.bend_circular, radial_offset=OFFSET),
    )
    assert _ports(c) == _ports(ref)
    assert c.info["length"] == pytest.approx(length, abs=0.01)


@pytest.mark.parametrize("layers", [None, ["WG", "SLAB90"]])
def test_spiral_racetrack_fixed_length_wider_unshifted_layer(
    layers: list[str] | None,
) -> None:
    """The slab of a rib is wider than the core; only shifted layers count."""
    ref = gf.components.spiral_racetrack_fixed_length(
        length=1500, cross_section="rib", bend="bend_circular"
    )
    c = gf.components.spiral_racetrack_fixed_length(
        length=1500,
        cross_section="rib",
        bend=partial(
            gf.components.bend_circular,
            radial_offset=OFFSET,
            radial_offset_layers=layers,
        ),
    )
    assert _ports(c) == _ports(ref)
    assert c.info["length"] == pytest.approx(1500, abs=0.01)
