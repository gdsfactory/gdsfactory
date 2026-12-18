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


def _ring_area(points: list[tuple[float, float]]) -> float:
    pairs = zip(points, points[1:])
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairs)) / 2


def test_size_bias_is_accepted_and_leaves_the_span_fill_alone() -> None:
    # gdsfactory9 closed the repair region by this bias. A span fill already
    # meets the material squarely, so the knob has nothing to resize: half the
    # minimum here must not bridge the legal 1 um gap, and the result is the
    # one the default call gives.
    plain = gf.Component()
    for x in (0, 4, 20):
        plain.add_rectangle(LAYER, x, 0, x + 3, 4)
    plain.add_rectangle(LAYER, 23.05, 0, 26, 4)
    plain.fix_spacing(LAYER, min_space=1)
    biased = gf.Component()
    for x in (0, 4, 20):
        biased.add_rectangle(LAYER, x, 0, x + 3, 4)
    biased.add_rectangle(LAYER, 23.05, 0, 26, 4)
    biased.fix_spacing(LAYER, min_space=1, size_bias=0.5)
    assert biased.get_polygons(layer=LAYER) == plain.get_polygons(layer=LAYER)
    assert biased.area(layer=LAYER) == pytest.approx(12 + 12 + 24)
    assert len(biased.get_polygons(layer=LAYER)) == 3, "the legal pair was bridged"


def test_smooth_factor_is_accepted_and_the_repair_is_always_snapped() -> None:
    # 9.x smoothed by at most one database unit, which is where every pass
    # here already lands, so the knob is accepted and changes nothing.
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 3, 4)
    c.add_rectangle(LAYER, 3.05, 0, 6, 4)
    c.fix_spacing(LAYER, min_space=1)
    snapped = c.get_polygons(layer=LAYER)
    plain = gf.Component()
    plain.add_rectangle(LAYER, 0, 0, 3, 4)
    plain.add_rectangle(LAYER, 3.05, 0, 6, 4)
    plain.fix_spacing(LAYER, min_space=1, smooth_factor=0)
    assert plain.get_polygons(layer=LAYER) == snapped
    plain.fix_spacing(LAYER, min_space=1, size_bias=0.0, smooth_factor=0.05)
    assert plain.get_polygons(layer=LAYER) == snapped


@pytest.mark.parametrize(
    "settings",
    [
        {"size_bias": float("nan")},
        {"size_bias": float("inf")},
        {"smooth_factor": -0.1},
        {"smooth_factor": float("nan")},
    ],
)
def test_invalid_bias_and_smoothing_leave_the_layer_intact(settings: dict) -> None:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 2, 3)
    with pytest.raises(ValueError):
        c.fix_spacing(LAYER, min_space=1, **settings)
    assert c.area(layer=LAYER) == 6


@gf.cell
def _narrow_gap_child() -> gf.Component:
    c = gf.Component()
    c.add_rectangle(LAYER, 0, 0, 1, 1)
    c.add_rectangle(LAYER, 1.05, 0, 2, 1)  # 0.05 gap
    return c


def test_nested_geometry_is_repaired_without_flattening_the_child() -> None:
    child = _narrow_gap_child()
    held = child.area(layer=LAYER)

    parent = gf.Component()
    parent << child
    parent.fix_spacing(LAYER, min_space=0.1)
    # The default reads through the placement: the gap closes and the child
    # is not touched, so a second user of it still sees the violation.
    assert parent.area(layer=LAYER) == pytest.approx(2)
    assert child.area(layer=LAYER) == held
    later = gf.Component()
    later << child
    assert later.area(layer=LAYER) == held
    # Only the fill lands in the parent, not a flattened copy of the child.
    assert sum(_ring_area(p) for p in parent.polygons(LAYER)) == pytest.approx(0.05)

    own = gf.Component()
    own << child
    own.fix_spacing(LAYER, min_space=0.1, recursive=False)
    assert not own.polygons(LAYER), "the own-shapes read stops at this cell"
    assert own.area(layer=LAYER) == held
