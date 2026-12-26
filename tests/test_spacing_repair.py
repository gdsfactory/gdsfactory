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


def _thin_trapezoids() -> gf.Component:
    c = gf.Component()
    for points in [
        [(0, 0), (22, 0), (31, 30), (0, 30)],
        [(26, 3), (48, 3), (48, 33), (30, 33)],
    ]:
        c.add_polygon([(x / 1000, y / 1000) for x, y in points], layer=LAYER)
    return c


@gf.cell
def _thin_gap_child() -> gf.Component:
    return _thin_trapezoids()


@pytest.mark.parametrize("place_child", [False, True])
def test_a_thin_fill_is_written_back_as_material(place_child: bool) -> None:
    # Two trapezoids 5 database units apart whose facing edges converge, so the
    # fill is a thin triangle with a sub-unit apex. Taking it out of the read
    # region and unioning it back onto the cell's own shapes rounds the apex
    # away: the gap is left open and a zero-width spike is written instead.
    # The repair has to land as material.
    direct = _thin_trapezoids()
    direct.fix_spacing(LAYER, min_space=0.005, recursive=False)

    c = _thin_trapezoids()
    if place_child:
        # The same geometry one level down: the default call reads through the
        # placement and still has to land the fill in this cell.
        parent = gf.Component()
        parent << _thin_gap_child()
        c = parent
    c.fix_spacing(LAYER, min_space=0.005)
    written = c.get_polygons(by="tuple", layer=LAYER)
    for polygon in written:
        # A repeated vertex is the zero-width spike a collapsed fill leaves.
        # The ring repeats its first point to close itself.
        ring = polygon[:-1] if polygon[0] == polygon[-1] else polygon
        assert len(set(ring)) == len(ring), "the repair wrote a spike"

    read = gf.Component()
    for polygon in written:
        read.add_polygon(polygon, layer=LAYER)
    # Nothing the direct repair keeps may be missing from what the write leaves.
    assert not gf.boolean(direct, read, "not", layer=LAYER).get_polygons(
        by="tuple", layer=LAYER
    )
    # Reading the own shapes through the placements can differ from the direct
    # repair by less than one square database unit in a shared corner.
    assert gf.boolean(read, direct, "not", layer=LAYER).area(layer=LAYER) <= 1e-6, (
        "the write added material the repair did not ask for"
    )
    if not place_child:
        # With no placement in the way the write is the repair itself.
        assert not gf.boolean(read, direct, "xor", layer=LAYER).get_polygons(
            by="tuple", layer=LAYER
        )
    # Nothing is left for a second call to repair.
    c.fix_spacing(LAYER, min_space=0.005)
    assert c.get_polygons(by="tuple", layer=LAYER) == written


@gf.cell
def _two_polygons(points: tuple[tuple[tuple[int, int], ...], ...]) -> gf.Component:
    """The rings `points`, in database units."""
    c = gf.Component()
    for ring in points:
        c.add_polygon([(x / 1000, y / 1000) for x, y in ring], layer=LAYER)
    return c


@pytest.mark.parametrize(
    ("minimum", "points"),
    [
        pytest.param(
            10,
            (
                ((0, 0), (60, 0), (48, 85), (0, 85)),
                ((61, -13), (130, -13), (130, 81), (53, 81)),
            ),
            id="each round snaps again and needs another one",
        ),
        pytest.param(
            5,
            (
                ((0, 0), (60, 0), (48, 23), (0, 23)),
                ((61, -9), (130, -9), (130, 37), (51, 37)),
            ),
            id="what is missing lies outside the first repair",
        ),
        pytest.param(
            5,
            (
                ((0, 0), (60, 0), (58, 40), (0, 40)),
                ((68, -1), (130, -1), (130, 25), (62, 25)),
            ),
            id="what is missing snaps to a contour with no area",
        ),
    ],
)
def test_a_fill_that_the_grid_moves_is_written_until_the_gap_is_closed(
    minimum: int, points: tuple[tuple[tuple[int, int], ...], ...]
) -> None:
    c = gf.Component()
    c << _two_polygons(points=points)
    c.fix_spacing(LAYER, min_space=minimum / 1000)
    written = c.polygons(LAYER)
    assert written
    c.fix_spacing(LAYER, min_space=minimum / 1000)
    assert c.polygons(LAYER) == written, "the first call left a gap open"


def test_a_spiral_with_a_wide_cladding_is_repaired_through_its_placements() -> None:
    """The arcs leave many slivers of less than one database unit (#5333)."""
    xs = gf.cross_section.strip(
        width=0.45, radius=10, cladding_layers=[LAYER], cladding_offsets=[2.0]
    )
    c = gf.components.spiral_racetrack(
        cross_section=xs, min_radius=10, straight_length=20, spacings=(2, 2, 3, 3, 2, 2)
    ).copy()
    direct = gf.Component()
    for polygon in c.get_polygons(by="tuple", layer=LAYER):
        direct.add_polygon(polygon, layer=LAYER)
    direct.fix_spacing(LAYER, min_space=1, recursive=False)

    c.fix_spacing(LAYER, min_space=1)
    assert c.area(layer=LAYER) == pytest.approx(direct.area(layer=LAYER), abs=1e-4)
    written = c.polygons(LAYER)
    c.fix_spacing(LAYER, min_space=1)
    assert c.polygons(LAYER) == written, "the first call left a gap open"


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


_REVERSED_HOLE_POLYGONS = (
    ((-5, -5), (15, -5), (15, 2), (10, 1), (0, 0), (-5, 2)),
    ((-5, 0), (0, 0), (8, 1), (8, 6), (-5, 6)),
    ((-1, 0), (10, 1), (15, 1), (15, 6), (-1, 6)),
)


@pytest.mark.parametrize("place_child", [False, True])
def test_narrow_triangular_hole_winding_reversal_closes_and_is_idempotent(
    place_child: bool,
) -> None:
    # The three polygons leave the CW hole [(0, 0), (8/3, 1/3), (10, 1)] on the
    # fine grid; snapping moves (8/3, 1/3) to (3, 0), reversing the hole's
    # winding on the grid. Keep the gap visible until repair, close it on the
    # first repair, and leave the result unchanged on a second repair.
    c = gf.Component()
    if place_child:
        c << _two_polygons(points=_REVERSED_HOLE_POLYGONS)
    else:
        for ring in _REVERSED_HOLE_POLYGONS:
            c.add_polygon([(x / 1000, y / 1000) for x, y in ring], layer=LAYER)

    full_area = 220 * 1e-6
    assert c.area(layer=LAYER) == pytest.approx((440 - 3) / 2 * 1e-6)
    assert c.area(layer=LAYER) < full_area

    c.fix_spacing(LAYER, min_space=0.002)
    assert c.area(layer=LAYER) == pytest.approx(full_area)

    written = c.polygons(LAYER)
    c.fix_spacing(LAYER, min_space=0.002)
    assert c.polygons(LAYER) == written, "a second repair changed the result"
