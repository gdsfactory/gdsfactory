"""Modified Hermite bend routing defaults and tangent scaling."""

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
