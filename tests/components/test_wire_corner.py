"""Square and sectioned wire corners have different footprints (#5074)."""

import gdsfactory as gf
import pytest
from gdsfactory.routing.utils import get_default_bend
from shapely.geometry import Polygon

CORE = (14, 0)
AUX = (90, 0)


@pytest.mark.parametrize("half_width", [0.5, 2.0])
@pytest.mark.parametrize("sectioned", [False, True])
def test_wire_corner_joins(half_width: float, sectioned: bool) -> None:
    xs = gf.CrossSection(
        "trace",
        [(CORE, -1, 1), (AUX, -half_width, half_width)],
        domain="electrical",
    )
    factory = gf.c.wire_corner_sections if sectioned else gf.c.wire_corner
    corner = factory(cross_section=xs)
    expected = xs.bands() if sectioned else [xs.core]
    extent = max(high for _, _, high in expected)
    assert corner.ports["e1"].center == (-extent, 0)
    assert corner.ports["e2"].center == (0, extent)
    for port in corner.ports:
        assert port.cross_section.bands() == expected
    assert set(corner.layers) == {layer for layer, _, _ in expected}

    c = gf.Component()
    turn = c << corner
    straight = gf.c.straight(length=9, cross_section=xs)
    (c << straight).connect("o2", turn["e1"])
    (c << straight).connect("o1", turn["e2"])

    # The wide auxiliary strips can overlap one another even if the turn
    # draws no metal there. Check each strip against the corner itself.
    polygons = c.get_polygons_points(by="tuple")
    for layer, low, high in expected:
        (outline,) = corner.polygons(layer)
        elbow = Polygon(outline)
        strips = [p for p in map(Polygon, polygons[layer]) if not elbow.equals(p)]
        assert len(strips) == 2
        for strip in strips:
            contact = strip.intersection(elbow)
            assert contact.area == 0
            assert contact.length == pytest.approx(high - low)


def test_square_uses_the_designated_core() -> None:
    xs = gf.CrossSection(
        "stack",
        [(AUX, -2, 2), (CORE, 2, 4)],
        core_bands=[1],
        domain="electrical",
        radius_min=6,
        simplify=[(0, 0.02), (1, 0.04)],
    )
    c = gf.c.wire_corner(cross_section=xs)
    assert c.bbox() == ((-1, -1), (1, 1))
    for port in c.ports:
        profile = port.cross_section
        assert profile.bands() == [(CORE, -1, 1)]
        assert profile.core_bands == [0]
        assert profile.simplify == [(0, 0.04)]
        assert profile.radius_min == 6
        assert profile.domain == "electrical"
        assert get_default_bend(profile.domain, profile) == "wire_corner"
    assert get_default_bend(xs.domain, xs) == "wire_corner_sections"


def test_only_an_unchanged_profile_keeps_its_factory_binding() -> None:
    single = gf.get_cross_section("metal_routing")
    for port in gf.c.wire_corner(cross_section=single).ports:
        assert port.cross_section == single
        assert port.cross_section_origin
    multi = gf.get_cross_section("gsg")
    for port in gf.c.wire_corner(cross_section=multi).ports:
        assert port.cross_section.bands() == [multi.core]
        assert port.cross_section_origin is None
