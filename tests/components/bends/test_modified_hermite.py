"""Modified Hermite bend defaults and their placement in couplers."""

from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
import shapely

WG = (1, 0)


@pytest.mark.parametrize(
    "name", ["bend_modified_hermite", "bend_modified_hermite_all_angle"]
)
@pytest.mark.parametrize("radius", [5.0, 10.0, 15.0, 20.0])
def test_quarter_turn_scales_the_reference(name: str, radius: float) -> None:
    bend = getattr(gf.c, name)
    c = bend(radius=radius, cross_section="strip", width=0.6)
    reference = bend(
        radius=radius,
        width1=0.6,
        width2=0.6,
        inner_tangent_magnitude=26.5 * radius / 15,
        outer_tangent_magnitude=2 * radius,
    )
    assert gf.boolean(c, reference, "xor", layer=WG).area(WG) == 0
    assert c["o1"].center == pytest.approx((radius, 0))
    assert c["o2"].center == pytest.approx((0, radius))
    assert c["o1"].width == c["o2"].width == 0.6
    taper = bend(radius=radius, width=0.6, width1=0.4, width2=0.8)
    assert taper["o1"].width == 0.4
    assert taper["o2"].width == 0.8


def test_real_curvature_still_limits_the_bend() -> None:
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.bend_modified_hermite(radius=1)
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.bend_modified_hermite(
            radius=10, inner_tangent_magnitude=26.5, outer_tangent_magnitude=30
        )


def test_half_turn_reaches_the_wall_radii() -> None:
    c = gf.c.bend_modified_hermite(radius=10, angle=180, npoints=101, width=0.6)
    (contour,) = c.polygon_contours(WG, exact=True)
    assert contour.exterior[50] == pytest.approx((0, 9.7))
    assert contour.exterior[151] == pytest.approx((0, 10.3))


def test_reflex_turn_stays_near_its_radius() -> None:
    c = gf.c.bend_modified_hermite_all_angle(radius=30, angle=350)
    (contour,) = c.polygon_contours(WG, exact=True)
    assert shapely.Polygon(contour.exterior).is_valid
    assert np.max(np.linalg.norm(contour.exterior, axis=1)) < 32
    # Supplying a tangent keeps the single-cubic convention.
    manual = gf.c.bend_modified_hermite(
        radius=15, angle=190, inner_tangent_magnitude=26.5
    )
    original = gf.c.bend_modified_hermite(
        radius=15, angle=190, inner_tangent_magnitude=26.5, outer_tangent_magnitude=30
    )
    assert gf.boolean(manual, original, "xor", layer=WG).area(WG) == 0


def test_coupler_uses_the_bend_entrance_frame() -> None:
    c = gf.c.coupler90(bend="bend_modified_hermite", radius=10, gap=0.2)
    assert c["o1"].angle == c["o2"].angle == 180
    assert c["o1"].center == pytest.approx((0, 0))
    assert c["o2"].center == pytest.approx((0, 0.7))
    assert c["o3"].center == pytest.approx((10, 10.7))
    assert c["o4"].center == pytest.approx((10, 0))
    straight, curved = (shapely.Polygon(p) for p in c.get_polygons_points(layer=WG))
    assert straight.distance(curved) == pytest.approx(0.2, abs=0.002)


@pytest.mark.parametrize("cell", ["coupler90", "coupler90bend", "coupler_bend"])
def test_hermite_gap_uses_the_actual_input_width(cell: str) -> None:
    if cell == "coupler_bend":
        bend = partial(gf.c.bend_modified_hermite_all_angle, width=0.8)
        c = gf.c.coupler_bend(bend=bend, coupler_gap=0.2)
    else:
        bend = partial(gf.c.bend_modified_hermite, width=0.8)
        c = getattr(gf.c, cell)(bend=bend, gap=0.2)
    assert c["o2"].y - c["o1"].y == pytest.approx(0.85)
    merged = gf.boolean(c, gf.Component(), "or", layer=WG)
    a, b = (shapely.Polygon(p) for p in merged.get_polygons_points(layer=WG))
    assert a.distance(b) == pytest.approx(0.2, abs=0.002)


def test_hermite_escape_meets_the_bus() -> None:
    c = gf.c.coupler_bend(
        bend="bend_modified_hermite_all_angle", bend_output="bend_modified_hermite"
    )
    _, bus, escape = c.insts
    assert bus["o2"].center == pytest.approx(escape["o1"].center, abs=1e-9)
    assert (bus["o2"].angle - escape["o1"].angle) % 360 == pytest.approx(180)
    assert c["o3"].angle == pytest.approx(0)
    assert len(c.get_netlist()["nets"]) == 1


def test_hermite_bus_honours_the_radius_override() -> None:
    xs = gf.cross_section.strip(radius_min=9.5)
    bend = partial(gf.c.bend_modified_hermite_all_angle, outer_tangent_magnitude=20.0)
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=xs)
    c = gf.c.coupler_bend(
        bend=partial(bend, allow_min_radius_violation=True), cross_section_outer=xs
    )
    assert c["o3"].width == xs.width


def test_hermite_bus_requires_resolved_geometry() -> None:
    bend = gf.c.bend_modified_hermite_all_angle
    with pytest.raises(ValueError, match="database unit"):
        gf.c.coupler_bend(bend=bend, coupler_gap=0.0005)
    shifted = gf.CrossSection("shifted", [(WG, -0.15, 0.35)], domain="optical")
    with pytest.raises(ValueError, match="centred"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=shifted)
    multi = gf.CrossSection(
        "multi",
        [(WG, -0.25, 0.25), ((2, 0), -0.2, 0.2)],
        core_bands=[0, 1],
        domain="optical",
    )
    with pytest.raises(ValueError, match="single core"):
        gf.c.coupler_bend(bend=bend, cross_section_outer=multi)
    with pytest.raises(ValueError, match="coverage"):
        gf.c.coupler_bend(bend=bend, coupling_angle_coverage=220)
    with pytest.raises(ValueError, match="npoints"):
        gf.c.coupler_bend(bend=partial(bend, npoints=10))
    with pytest.raises(ValueError, match="increasing tangent"):
        gf.c.coupler_bend(
            bend=partial(
                bend, outer_tangent_magnitude=35, allow_min_radius_violation=True
            )
        )
