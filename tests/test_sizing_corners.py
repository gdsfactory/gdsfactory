"""Sizing modes control how far the offset edges may extend past a vertex."""

import gdsfactory as gf
import pytest

LAYER = (7, 1)


@pytest.mark.parametrize(
    "mode, tip", list(enumerate([16.062, 16.268, 16.558, 17.260, 21.023, 24.031]))
)
def test_acute_tip_clips_at_the_requested_limit(mode: int, tip: float) -> None:
    # Independent grid results from KLayout Region.sized(500, mode)
    # on a 16 x 2 um right triangle. All six limits are distinguishable.
    c = gf.Component()
    c.add_polygon([(0, 0), (16, 0), (0, 2)], layer=LAYER)
    c.offset(LAYER, distance=0.5, corner_mode=mode)
    assert c.dbbox().right == pytest.approx(tip)


@pytest.mark.parametrize("mode, cut", [(0, 1.0), (1, 0.586), (2, 0.0)])
def test_square_corner_cut(mode: int, cut: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 4, 3)
    c.offset(LAYER, distance=1, corner_mode=mode)
    # Each corner removes one right triangle from the 6 x 5 bounding box.
    assert c.area(layer=LAYER) == pytest.approx(30 - 2 * cut**2)


@pytest.mark.parametrize("mode, remaining", [(0, 21.5), (1, 21.171698), (2, 21.0)])
def test_shrink_uses_the_mode_on_reentrant_corners(mode: int, remaining: float) -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (14, 0), (14, 3), (3, 3), (3, 12), (0, 12)], layer=LAYER)
    c.offset(LAYER, distance=-1, corner_mode=mode)
    assert c.area(layer=LAYER) == pytest.approx(remaining)


def test_long_inward_miter_cannot_cut_an_unrelated_island() -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, -5, 1, -1, 5)
    c.add_polygon(
        [(0, 0), (6, 0), (6, 2.75), (1, 3), (6, 3.25), (6, 6), (0, 6)],
        layer=LAYER,
    )
    c.offset(LAYER, distance=-0.5, corner_mode=5)
    left = [ring for ring in c.get_polygons(layer=LAYER) if ring[0][0] < 0]
    assert len(left) == 1
    assert set(left[0]) == {(-4.5, 1.5), (-1.5, 1.5), (-1.5, 4.5), (-4.5, 4.5)}


@pytest.mark.parametrize("mode, area", [(0, 27.424776), (2, 28.0)])
def test_closing_uses_the_mode_on_both_passes(mode: int, area: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 3, 4)
    c.add_rectangle(LAYER, 3.8, 0, 7, 4)
    c.over_under(LAYER, distance=0.5, corner_mode=mode)
    assert c.area(layer=LAYER) == pytest.approx(area)


def test_bad_mode_does_not_flatten_before_failing() -> None:
    c = gf.Component()
    c.add_ref(gf.components.straight())
    with pytest.raises(ValueError, match="corner_mode"):
        c.offset(LAYER, distance=1, flatten=True, corner_mode=6)
    assert len(c.insts) == 1


def test_closed_hole_stays_closed_after_growth() -> None:
    outer, inner = gf.Component(), gf.Component()
    outer.add_rectangle(LAYER, 0, 0, 8, 6)
    inner.add_rectangle(LAYER, 3, 2, 4, 4)
    c = gf.boolean(outer, inner, "not", layer=LAYER)
    c.offset(LAYER, distance=1)
    assert c.area(layer=LAYER) == 80
