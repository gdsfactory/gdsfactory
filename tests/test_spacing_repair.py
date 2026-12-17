"""The requested minimum is a gap, not a morphological radius."""

import gdsfactory as gf
import pytest

LAYER = (31, 0)


@pytest.mark.parametrize("rise", [2.0, 4.0, 8.0])
def test_diverging_slot_opens_only_at_legal_spacing(rise: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, -2, 20, 0)
    c.add_polygon([(0, 0), (20, rise), (20, rise + 2), (0, 2)], layer=LAYER)
    c.fix_spacing(LAYER, min_space=1)
    (outline,) = c.get_polygons(layer=LAYER)
    # The two facing edges must not resume inside the 1 um exclusion
    # zone of the opposite arm. Check both the ramp and the baseline.
    bottom = [x for x, y in outline if y == 0 and x > 0]
    ramp = [y for x, y in outline if x > 0 and abs(y - x * rise / 20) < 0.001]
    assert min(ramp) >= 1
    assert min(bottom) * rise / (400 + rise**2) ** 0.5 >= 1
    # Filling the whole opening is not a repair.
    assert 80 < c.area(layer=LAYER) < 80 + 12 / rise


@pytest.mark.parametrize("gap", [0.999, 1.0, 1.001])
def test_only_strictly_narrower_parallel_gaps_close(gap: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 3, 4)
    c.add_rectangle(LAYER, 3 + gap, 0, 6 + gap, 4)
    c.fix_spacing(LAYER, min_space=1)
    assert c.area(layer=LAYER) == pytest.approx(24 + (gap * 4 if gap < 1 else 0))


@pytest.mark.parametrize("gap", [0.9, 1.0, 1.1])
def test_bridge_in_a_serialized_hole_is_not_a_gap(gap: float) -> None:
    plate, hole = gf.Component(), gf.Component()
    plate.add_rectangle(LAYER, 0, 0, 8, 6)
    hole.add_rectangle(LAYER, 2, 1, 2 + gap, 5)
    c = gf.boolean(plate, hole, "not", layer=LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.area(layer=LAYER) == pytest.approx(48 if gap < 1 else 48 - 4 * gap)
    repaired = c.get_polygons(layer=LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.get_polygons(layer=LAYER) == repaired


def test_exact_diagonal_spacing_is_not_filled() -> None:
    # Direction (3, 4), normal (4, -3). A tangential shift must not
    # change the exactly 1 um gap, even with a fractional projection.
    c = gf.Component()
    c.add_polygon([(0, 0), (9, 12), (8.2, 12.6), (-0.8, 0.6)], layer=LAYER)
    c.add_polygon(
        [(1.397, 0.196), (10.397, 12.196), (11.197, 11.596), (2.197, -0.404)],
        layer=LAYER,
    )
    before = c.get_polygons(layer=LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.get_polygons(layer=LAYER) == before


def test_legal_triangle_is_not_clipped_by_a_spacing_repair() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (14, 2), (0, 4)], layer=LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.area(layer=LAYER) == 28


def test_repair_keeps_labels_and_does_not_rewrite_legal_paths() -> None:
    c = gf.Component()
    c.add_label(text="track", position=(0, 0), layer=LAYER)
    c.add_path(LAYER, 0.6, [(0, 0), (8, 0)])
    labels, paths = c.labels(), c.paths(LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.paths(LAYER) == paths
    c.add_rectangle(LAYER, 0, 0.8, 8, 1.4)
    c.fix_spacing(LAYER, min_space=1)
    assert c.labels() == labels
    assert c.area(layer=LAYER) == pytest.approx(8 * 1.7)


@pytest.mark.parametrize("invalid", [-0.0001, float("nan"), float("inf")])
def test_invalid_spacing_leaves_layer_intact(invalid: float) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 2, 3)
    with pytest.raises(ValueError, match="min_space"):
        c.fix_spacing(LAYER, min_space=invalid)
    assert c.area(layer=LAYER) == 6
