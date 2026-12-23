"""A leading auxiliary band must not become the layer of a taper."""

from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory.routing.auto_taper import add_auto_tapers, auto_taper_to_cross_section
from gdsfactory.typings import ComponentSpec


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
    assert far.cross_section == profile
    assert c.area((42, 0)) == pytest.approx(7.5)
    assert c.area((70, 2)) == pytest.approx(37.5)


@pytest.mark.parametrize("first,last", [(0.5, 1), (1, 0.5), (0.5, 0.8)])
@pytest.mark.parametrize("primary", [0, 1])
def test_reusable_faces(first: float, last: float, primary: int) -> None:
    bands = [((70, 2), -2, 2), ((71, 2), 1, 2)]
    bands.insert(primary, ((42, 0), -0.5, 0.5))
    xs = gf.CrossSection(
        "stack", bands, [primary], 8, domain="optical", simplify=[(2, 0.01)]
    )
    c = gf.c.taper(width1=first, width2=last, cross_section=xs)
    for name, x, width in (("o1", 0, first), ("o2", 10, last)):
        p = c[name]
        face = p.cross_section
        assert face.core_bands == [primary]
        assert face.radius_min == 8
        assert face.simplify == xs.simplify
        assert face.domain == xs.domain
        assert p.mirror == (x == 0)
        if width == 1:
            assert face == xs
        straight = gf.c.straight(length=10, cross_section=face)
        assert straight.area((70, 2)) == pytest.approx(10 * (3 + width))
        for layer, lo, hi in face.bands():
            # Positive offsets are on the right of the +x spine.
            edge = {y for px, y in c.polygons(layer)[0] if px == x}
            assert edge == {-lo, -hi}
            assert edge == {y for _, y in straight.polygons(layer)[0]}


@pytest.mark.parametrize("reflected", [False, True])
def test_placed_taper_and_connected_straights(reflected: bool) -> None:
    xs = gf.CrossSection(
        "off", [((70, 2), 1, 2), ((42, 0), 0, 1)], [1], domain="optical"
    )
    top = gf.Component()
    ref = top.add_ref(
        gf.c.taper(width2=1, cross_section=xs), angle=90, reflection=reflected
    )
    for name in ("o1", "o2"):
        p = ref[name]
        lead = top << gf.c.straight(length=3, cross_section=p.cross_section)
        lead.connect("o1", p, mirror=p.mirror)
    polygons = top.get_polygons_points(by="tuple")
    for layer in ((70, 2), (42, 0)):
        assert len(polygons[layer]) == 3
        for y in (0, 10):
            edges = [{u for u, v in poly if v == y} for poly in polygons[layer]]
            a, b = [edge for edge in edges if edge]
            assert a == b
    assert ref["o2"].cross_section == xs


def test_layer_override_and_odd_input() -> None:
    c = gf.c.taper(width1=0.501, width2=1, layer=(41, 1), cross_section=_profile())
    assert c["o1"].cross_section.bands() == [
        ((70, 2), -1.751, 1.751),
        ((41, 1), -0.251, 0.251),
    ]
    assert {y for x, y in c.polygons((41, 1))[0] if not x} == {-0.251, 0.251}


def test_recorded_taper_input_is_not_a_scalar_request() -> None:
    from gdsfactory.component_functions import taper

    odd = gf.CrossSection("odd", [((41, 1), -0.25, 0.251)], domain="optical")
    c = taper(
        port=gf.Port(cross_section=odd),
        width2=1,
        layer=(41, 1),
        cross_section=_profile(),
    )
    p = c["o1"]
    assert p.width == 0.501
    assert p.layer == (41, 1)
    assert p.cross_section.bands() == [((70, 2), -1.75, 1.751), ((41, 1), -0.25, 0.251)]
    assert {y for x, y in c.polygons(p.layer)[0] if not x} == {-0.251, 0.25}


@pytest.mark.parametrize("layer", [(1, 0), (42, 0)])
@pytest.mark.parametrize(
    "factory",
    [
        "taper",
        gf.c.taper,
        gf.c.taper.cell_name,
        {"component": "taper", "settings": {"length": 8}},
    ],
)
def test_registered_sdk_taper(layer: tuple[int, int], factory: ComponentSpec) -> None:
    p = gf.Port(name="in", width=0.5, layer=layer, port_type="optical")
    xs = _profile(layer)
    top = gf.Component()
    far = auto_taper_to_cross_section(
        top, p, xs, layer_transitions={p.cross_section_name: factory}
    )
    assert far.cross_section == xs
    assert top.area((70, 2)) > 0


def test_width_only_custom_transition() -> None:
    def custom(width1: float, width2: float) -> gf.Component:
        return gf.c.taper(
            length=7, width1=width1, width2=width2, cross_section=_profile()
        )

    p = gf.Port(name="in", width=0.5, layer=(1, 0), port_type="optical")
    top = gf.Component()
    far = auto_taper_to_cross_section(
        top, p, _profile(), layer_transitions={p.cross_section_name: custom}
    )
    assert far.center == (7, 0)
    assert far.cross_section == _profile()


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_reuse_after_round_trip(tmp_path: Path, suffix: str) -> None:
    xs = gf.CrossSection(
        "stack",
        [((70, 1), -2, 2), ((42, 0), -0.5, 0.5), ((43, 1), 1, 2)],
        [1, 2],
        9,
        domain="electrical",
        simplify=[(0, 0.01)],
    )
    c = gf.c.taper_electrical(cross_section=xs, width1=0.5, width2=1)
    restored = gf.Component.read(c.write(tmp_path / f"stack.{suffix}"))
    assert restored["e2"].cross_section == xs
    p = restored["e1"]
    assert p.mirror and p.domain == "electrical"
    assert p.cross_section.core_bands == [1, 2]
    lead = gf.c.straight(length=10, cross_section=p.cross_section)
    for layer in ((70, 1), (42, 0), (43, 1)):
        assert {y for x, y in restored.polygons(layer)[0] if x == 0} == {
            y for _, y in lead.polygons(layer)[0]
        }


def test_derived_face_is_not_the_original_factory_call() -> None:
    xs = gf.get_cross_section("strip", width=1)
    c = gf.c.taper(cross_section=xs, width1=0.5, width2=1)
    assert c["o1"].cross_section_origin is None
    assert (
        c["o2"].cross_section_origin
        == gf.Port(name="p", cross_section=xs).cross_section_origin
        is not None
    )


def test_automatic_taper_rejects_a_missed_source_before_placement() -> None:
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
    source = gf.Port(name="in", cross_section=xs, port_type="optical")
    c = gf.Component()
    with pytest.raises(ValueError, match="no matching width transition"):
        add_auto_tapers(c, [source], gf.cross_section.strip(width=1))
    assert not list(c.insts)


def test_automatic_taper_rejects_a_missed_target_before_placement() -> None:
    source = gf.Port(name="in", width=1, layer=(1, 0), port_type="optical")
    target = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)], domain="optical")
    c = gf.Component()
    with pytest.raises(ValueError, match="no matching width transition"):
        add_auto_tapers(c, [source], target)
    assert not list(c.insts)
