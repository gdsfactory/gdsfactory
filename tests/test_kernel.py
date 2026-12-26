"""Tests for the integer geometry kernel exposed at gdsfactory._gdsf.kernel."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from gdsfactory._gdsf import kernel


def box(x0: int, y0: int, x1: int, y1: int) -> kernel.Polygon:
    return kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def test_region_raw_merged_and_boolean_operators() -> None:
    region = kernel.Region([box(0, 0, 10, 10), box(5, 0, 15, 10), box(20, 0, 30, 10)])
    assert region.count() == 3
    assert not region.is_merged()
    assert future_eq(region.area(), 250.0)
    assert len(region.each()) == 3
    assert len(region.each_merged()) == 2
    region.merged_semantics = False
    assert future_eq(region.area(), 300.0)
    region.merged_semantics = True

    left = kernel.Region([box(0, 0, 4, 4)])
    right = kernel.Region([box(2, 0, 6, 4)])
    assert future_eq((left | right).area(), 24.0)
    assert future_eq((left & right).area(), 8.0)
    assert future_eq((left - right).area(), 8.0)
    assert future_eq((left ^ right).area(), 16.0)
    assert (left + right).count() == 2
    combined = left.dup()
    combined |= right
    assert future_eq(combined.area(), 24.0)


def future_eq(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def test_filters_selectors_and_transforms() -> None:
    region = kernel.Region([box(0, 0, 10, 10), box(20, 0, 40, 10)])
    assert region.with_area(200, False).count() == 1
    assert region.with_area(80, 150, False).count() == 1
    fractional = kernel.Region([kernel.Polygon([(0, 0), (1, 0), (0, 7)])])
    assert fractional.with_area(3, False).count() == 1
    assert fractional.with_area(3, True).count() == 0
    assert fractional.with_area(4, False).count() == 0
    assert region.with_bbox_width(10, False).count() == 1
    split_yes, split_no = region.split_with_area(200)
    assert isinstance(region.split_with_area(200), list)
    pc = kernel.Region.IgnoreProperties
    assert isinstance(region.and_(region, pc), kernel.Region)
    assert isinstance(region.not_(region, pc), kernel.Region)
    assert isinstance(region.andnot(region, pc), list)
    assert split_yes.count() == 1 and split_no.count() == 1
    import copy

    original = kernel.Region([box(0, 0, 10, 10)])
    shallow = copy.copy(original)
    deep = copy.deepcopy(original)
    original.insert(box(20, 0, 30, 10))
    assert shallow.count() == 1 and deep.count() == 1
    assert original.count() == 2

    assert str(kernel.Region([box(0, 0, 10, 10)])) == "(0,0;0,10;10,10;10,0)"
    assert repr(kernel.Region([box(0, 0, 10, 10)])) == "(0,0;0,10;10,10;10,0)"
    hole_poly = kernel.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (2, 5), (5, 2)]]
    )
    assert kernel.Region([hole_poly]).to_s() == "(0,0;0,10;10,10;10,0/2,2;5,2;2,5)"
    assert hole_poly.to_s() == "(0,0;0,10;10,10;10,0/2,2;5,2;2,5)"
    assert str(hole_poly) == hole_poly.to_s()
    assert repr(hole_poly) == hole_poly.to_s()

    assert str(kernel.Region([box(0, 0, 10, 20)]).bbox()) == "(0,0;10,20)"
    bb = kernel.Region([box(0, 0, 10, 20)]).bbox()
    assert (bb.left, bb.bottom, bb.right, bb.top) == (0, 0, 10, 20)
    assert bb.p1 == (0, 0) and bb.p2 == (10, 20)

    moved_tuple = kernel.Region([box(0, 0, 10, 10)]).moved((3, -4))
    assert moved_tuple.bbox().min == (3, -4)
    moved_list = kernel.Region([box(0, 0, 10, 10)]).moved([3, -4])
    assert moved_list.bbox().min == (3, -4)
    moved_into = kernel.Region([box(0, 0, 10, 10)])
    moved_into.move((3, -4))
    assert moved_into.bbox().min == (3, -4)
    assert kernel.Region([box(0, 0, 10, 10)]).sized((2, 3)).area() == 224
    assert kernel.Region([box(0, 0, 10, 10)]).sized(0).area() == 100
    assert kernel.Region([box(0, 0, 10, 10)]).sized((0, 2)).area() == 140
    assert kernel.Region([box(0, 0, 10, 10)]).sized((0, -2)).area() == 60
    assert kernel.Region([box(0, 0, 10, 10)]).sized((2, 0)).area() == 140
    assert kernel.Region([box(0, 0, 10, 10)]).sized((0, 0)).area() == 100

    inserted = kernel.Region()
    assert inserted.insert(box(0, 0, 10, 10)) is inserted and inserted.count() == 1
    assert inserted.enable_properties() is inserted
    assert inserted.remove_properties() is inserted
    assert inserted.enable_progress("x") is inserted
    assert inserted.disable_progress() is inserted
    chain = kernel.Region([box(0, 0, 10, 10)])
    op_a = kernel.Region([box(0, 0, 10, 10)])
    op_b = kernel.Region([box(5, 0, 15, 10)])
    op_a &= op_b
    assert op_a.area() == 50
    op_a = kernel.Region([box(0, 0, 10, 10)])
    op_a |= op_b
    assert op_a.area() == 150
    op_a = kernel.Region([box(0, 0, 10, 10)])
    op_a ^= op_b
    assert op_a.area() == 100

    swap_a = kernel.Region([box(0, 0, 10, 10)])
    swap_b = kernel.Region([box(0, 0, 5, 5)])
    assert swap_a.swap(swap_b) is swap_a
    assert swap_a.area() == 25 and swap_b.area() == 100
    assert chain.clear() is chain and chain.count() == 0
    chain.insert(box(0, 0, 10, 10))
    target = kernel.Region([box(0, 0, 5, 5)])
    assert chain.assign(target) is chain and chain.area() == 25
    chain = kernel.Region([box(0, 0, 10, 10)])
    result = chain.not_with(target)
    assert result.area() == 75 and chain.area() == 75 and result is not chain

    count_region = kernel.Region([box(0, 0, 10, 10), box(20, 0, 30, 10)])
    assert count_region.size() == 2
    assert count_region.size(2) is count_region
    sized_into = kernel.Region([box(0, 0, 10, 10)])
    sized_into.size((2, 3))
    assert sized_into.area() == kernel.Region([box(0, 0, 10, 10)]).sized((2, 3)).area()

    donut_a = kernel.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (4, 2), (2, 4)]]
    )
    donut_b = kernel.Polygon(
        [(10, 10), (20, 10), (20, 20), (10, 20)], [[(12, 12), (14, 12), (12, 14)]]
    )
    joined_donuts = kernel.Region([donut_a, donut_b]).merged()
    assert joined_donuts.count() == 1
    assert len(joined_donuts.each_merged()[0].holes) == 2
    assert joined_donuts.area() == 196

    coherent = kernel.Region([box(0, 0, 10, 10), box(10, 10, 20, 20)])
    assert coherent.merged().count() == 1
    coherent.min_coherence = True
    assert coherent.merged().count() == 2
    coherent.min_coherence = False
    assert coherent.merged().count() == 1
    assert coherent.merged(True, 1).count() == 2
    assert coherent.merged(False, 1).count() == 1
    coherent.merge(True, 1)
    assert coherent.count() == 2
    assert coherent.area() == 200

    half_transform = kernel.Region(
        [kernel.Polygon([(1, 1), (3, 1), (1, 3)])]
    ).transformed(kernel.ICplxTrans(0.5, 90, False, 1, 1))
    assert sorted(half_transform.each_merged()[0].outer.points()) == [
        (-1, 2),
        (1, 2),
        (1, 3),
    ]

    corner_touch = kernel.Region([box(0, 0, 10, 10), box(10, 10, 20, 20)]).merged()
    assert corner_touch.count() == 1
    assert corner_touch.area() == 200
    edge_touch = kernel.Region([box(0, 0, 10, 10), box(5, 10, 15, 20)]).merged()
    assert edge_touch.count() == 1

    multi = kernel.Region([box(0, 0, 10, 10), box(20, 0, 30, 10)])
    key = kernel.Region([box(0, 0, 25, 10)])
    assert multi.overlapping(key).count() == 2
    assert multi.overlapping(key, 2, 2).count() == 0
    assert multi.overlapping(key, 1, 1).count() == 2
    assert multi.not_overlapping(key, 2, 2).count() == 2
    assert key.overlapping(multi, 2, 10**9).count() == 1
    assert region.rectangles().count() == 2

    touching = kernel.Region([box(10, 0, 20, 10)])
    left = kernel.Region([box(0, 0, 10, 10)])
    assert left.inside(touching).count() == 0
    assert left.outside(touching).count() == 1
    assert left.overlapping(touching).count() == 0
    assert left.interacting(touching).count() == 1
    partial = kernel.Region([box(2, 2, 4, 4), box(5, 4, 15, 6)])
    assert left.covering(partial).count() == 0
    outside = kernel.Region([box(2, 2, 4, 4), box(20, 20, 22, 22)])
    assert left.covering(outside).count() == 1

    moved = left.moved(3, 4)
    assert moved.bbox().min == (3, 4)
    adapted = kernel.Trans(3, 4)
    assert left.transformed(adapted).bbox() == left.moved(3, 4).bbox()
    assert kernel.Region([box(0, 0, 10, 10)]).snapped(3, 3).bbox().max == (9, 9)
    assert kernel.Region([box(-3, -1, 10, 5)]).snapped(2, 2).bbox() == kernel.Bbox(
        (-2, 0), (10, 6)
    )
    assert kernel.Region([box(-3, -1, 10, 5)]).scaled_and_snapped(
        2, 1, 1, 2, 1, 1
    ).bbox() == kernel.Bbox((-2, 0), (10, 6))
    with pytest.raises(ValueError):
        kernel.Region([box(0, 0, 10, 10)]).snapped(-2, 2)
    with pytest.raises(ValueError):
        kernel.Region([box(0, 0, 10, 10)]).scaled_and_snapped(-2, 1, 1, 2, 1, 1)
    with pytest.raises(ValueError):
        kernel.ICplxTrans(-1, 0, False, 0, 0)
    with pytest.raises(ValueError):
        kernel.ICplxTrans(0, 0, False, 0, 0)


def test_edges_and_drc_checks() -> None:
    region = kernel.Region([box(0, 0, 100, 100)])
    assert region.edges().count() == 4
    assert len(region.edges().each()) == 4
    assert region.edges().length() == 400
    assert ";" in region.edges().to_s()
    assert region.width_check(100).count() == 0
    assert region.width_check(101).count() == 2
    two = kernel.Region([box(0, 0, 100, 100), box(120, 0, 220, 100)])
    assert two.space_check(20).count() == 0
    assert two.space_check(21).count() == 1
    assert two.isolated_check(21).count() == 1
    assert two.notch_check(21).count() == 0
    outer = kernel.Region([box(0, 0, 100, 100)])
    inner = kernel.Region([box(10, 10, 90, 90)])
    assert inner.inside_check(outer, 10).count() == 0
    assert inner.inside_check(outer, 11).count() == 4
    assert region.grid_check(100, 100).count() == 0

    left = kernel.Region([box(0, 0, 100, 100)])
    right = kernel.Region([box(100, 0, 200, 100)])
    assert left.separation_check(right, 10).count() == 1
    far = kernel.Region([box(130, 0, 230, 100)])
    assert left.separation_check(far, 50, negative=True).count() == 3
    assert left.separation_check(far, 10, negative=True).count() == 0
    assert left.separation_check(inner, 10).count() == 0
    never = left.separation_check(
        right, 10, zero_distance_mode=kernel.ZeroDistanceMode.NeverIncludeZeroDistance
    )
    assert never.count() == 0
    corner = kernel.Region([box(100, 100, 200, 200)])
    assert left.separation_check(corner, 10).count() == 2
    assert left.inside_check(left, 10).count() == 4
    assert (
        left.separation_check(
            right, 50, rect_filter=kernel.RectFilter.OneSideAllowed
        ).count()
        == 0
    )
    diagonal = kernel.Region([box(120, 120, 220, 220)])
    assert left.separation_check(diagonal, 50).count() == 2
    inner = kernel.Region([box(20, 20, 80, 80)])
    assert left.overlap_check(inner, 50).count() == 0
    assert left.overlap_check(inner, 99).count() == 4
    identical = kernel.Region([box(0, 0, 10, 10)])
    assert identical.overlap_check(identical, 20).count() == 0
    assert identical.overlap_check(identical, 20, shielded=False).count() == 4
    assert (
        left.separation_check(
            diagonal, 50, rect_filter=kernel.RectFilter.TwoConnectedSidesAllowed
        ).count()
        == 0
    )


def test_sizing_corners_decomposition_minkowski_and_rasterize() -> None:
    region = kernel.Region([box(0, 0, 10, 10)])
    assert future_eq(region.sized(2, 2).area(), 14.0 * 14.0)
    assert region.sized(-1, 2).bbox().min == (1, 1)
    rounded = kernel.Region([box(0, 0, 20, 20)]).rounded_corners(4, 4, 8)
    assert future_eq(rounded.area(), 392.0)
    assert rounded.count() == 1

    diamond = kernel.Region([kernel.Polygon([(0, 5), (5, 0), (10, 5), (5, 10)])])
    assert future_eq(diamond.decompose_trapezoids_to_region().area(), 50.0)
    assert future_eq(diamond.decompose_convex_to_region().area(), 50.0)
    assert future_eq(diamond.delaunay().area(), 50.0)

    swept = region.minkowski_sum(kernel.Edge((0, 0), (5, 0)))
    assert swept.count() == 1
    assert future_eq(swept.area(), 150.0)
    image = region.rasterize((0, 0), (10.0, 10.0), 2, 2)
    assert image[0][0] == 100.0

    corners = kernel.Region(
        [kernel.Polygon([(0, 0), (50, 0), (50, 30), (30, 30), (30, 10), (0, 10)])]
    )
    assert corners.corners(0, 90).count() == 1
    assert corners.with_angle(90, False).count() == 5
    assert corners.with_angle(90, 90, False).count() == 0
    assert corners.with_angle(0, 90, False).count() == 0
    assert corners.with_angle(90, 180, False).count() == 5


def test_merge_wrap_count_and_write(tmp_path: Path) -> None:
    raw = kernel.Region()
    raw.insert(box(0, 0, 10, 10))
    raw.insert(box(0, 0, 10, 10))
    raw.insert(box(5, 0, 15, 10))
    assert future_eq(raw.merged(2).area(), 100.0)
    target = tmp_path / "region.gds"
    raw.merged().write(str(target))
    assert target.exists() and target.stat().st_size > 0


def test_errors_for_out_of_contract_coordinates() -> None:
    polygon = kernel.Polygon([(kernel.COORD_MAX + 1, 0), (0, 0), (0, 1)])
    with pytest.raises(ValueError):
        polygon.validate()


def test_anisotropic_sizing_and_invalid_polygon_resolution() -> None:
    triangle = kernel.Region([kernel.Polygon([(0, 0), (100, 0), (0, 100)])])
    sized = triangle.sized(1, 2, 0)
    # KLayout oracle fixture: Region.sized(1, 2, 0) on the unit-right triangle.
    assert sized.bbox() == kernel.Bbox((-1, -2), (100, 102))
    assert future_eq(sized.area(), 5502.0)

    bowtie = kernel.Region([kernel.Polygon([(0, 0), (100, 100), (100, 0), (0, 100)])])
    assert future_eq(bowtie.area(), 5000.0)
    assert future_eq(bowtie.merged().area(), 5000.0)
    assert future_eq(bowtie.strange_polygon_check().area(), 2500.0)
    asymmetric = kernel.Region(
        [kernel.Polygon([(311, 411), (341, 306), (235, 350), (313, 176)])]
    )
    assert future_eq(asymmetric.area(), 6793.0)
    assert future_eq(asymmetric.strange_polygon_check().area(), 1342.0)


def test_matrices_smoothing_breaking_and_drc_hull() -> None:
    region = kernel.Region([box(0, 0, 3, 3)])
    scaled = region.transformed(kernel.IMatrix2d(2, 0, 0, 3))
    assert scaled.bbox() == kernel.Bbox((0, 0), (6, 9))
    translated = region.transformed(kernel.IMatrix3d(1, 0, 2, 0, 1, 3, 0, 0, 1))
    assert translated.bbox() == kernel.Bbox((2, 3), (5, 6))

    smoothed = kernel.Region(
        [kernel.Polygon([(0, 0), (100, 0), (100, 100), (50, 96), (0, 100)])]
    ).smoothed(5, False)
    assert future_eq(smoothed.area(), 10000.0)
    curve = kernel.Region(
        [
            kernel.Polygon(
                [
                    (
                        round(100 * math.sin(i * math.pi / 12)),
                        round(-100 * math.cos(i * math.pi / 12)),
                    )
                    for i in range(24)
                ]
            )
        ]
    )
    curve20 = curve.smoothed(20, False).merged().each_merged()[0].outer.points()
    assert len(curve20) == 6
    assert (100, 0) in curve20

    l_shape = kernel.Region(
        [kernel.Polygon([(0, 0), (50, 0), (50, 30), (30, 30), (30, 10), (0, 10)])]
    )
    tri = kernel.Region([kernel.Polygon([(0, 0), (100, 0), (0, 100)])])
    assert tri.delaunay().merged_semantics is False
    refined = tri.delaunay(500, 1)
    assert refined.merged_semantics is False
    assert refined.count() == 16
    assert refined.area() == 4992
    square = kernel.Region([box(0, 0, 100, 100)])
    square_refined = square.delaunay(100, 1)
    assert square_refined.count() == 128
    assert square_refined.area() == 9984

    l_shape.break_polygons(3, 0.0)
    assert l_shape.count() == 2
    assert sorted(p.area() for p in l_shape.each()) == [400, 500]
    assert future_eq(l_shape.merged().area(), 900.0)

    hull = l_shape.drc_hull(kernel.Metrics.Square, 5, 8)
    assert hull.count() >= 1
    assert hull.merged().area() > l_shape.merged().area()
    projection = l_shape.drc_hull(kernel.Metrics.Projection, 5, 8)
    assert projection.area() == 1675
    square = l_shape.drc_hull(kernel.Metrics.Square, 5, 8)
    assert square.area() == 1800


def test_flat_recursive_shape_iterator() -> None:
    region = kernel.Region([box(0, 0, 10, 10), box(20, 0, 30, 10)])
    iterator, trans = region.begin_shapes_rec()
    assert trans == kernel.ICplxTrans()
    assert not iterator.at_end()
    assert iterator.shape().polygon.bounding_box() == kernel.Bbox((0, 0), (10, 10))
    assert iterator.trans() == kernel.ICplxTrans()
    iterator.next()
    assert iterator.shape().polygon.bounding_box() == kernel.Bbox((20, 0), (30, 10))
    iterator.next()
    assert iterator.at_end()

    merged_iterator, _ = region.begin_merged_shapes_rec()
    polygons = [item.shape().polygon for item in merged_iterator.each()]
    assert len(polygons) == 2
    assert merged_iterator.at_end()


def test_integer_area_perimeter_length_and_distance() -> None:
    triangle = kernel.Polygon([(0, 0), (1, 0), (0, 7)])
    assert triangle.area() == 3
    assert triangle.perimeter() == 15
    assert kernel.Region([triangle]).area() == 3
    assert kernel.Region([triangle]).perimeter() == 15
    donut = kernel.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (5, 2), (2, 5)]]
    )
    assert donut.area() == 96
    assert donut.perimeter() == 50
    angled_donut = kernel.Polygon(
        [(0, 0), (61, 0), (0, 21)], [[(5, 5), (14, 5), (5, 14)]]
    )
    assert angled_donut.area() == 600
    assert angled_donut.perimeter() == 178
    assert kernel.Region([angled_donut]).with_perimeter(178, False).count() == 1
    donut_region = kernel.Region([donut])
    assert donut_region.with_area(96, False).count() == 1
    assert donut_region.with_area(95, False).count() == 0
    clipped = kernel.Region([kernel.Polygon([(0, 0), (2, 0), (0, 1)])])
    assert clipped.area(kernel.Bbox((0, 0), (1, 1))) == 0
    assert clipped.perimeter(kernel.Bbox((0, 0), (1, 1))) == 3
    assert clipped.area(kernel.Bbox((0, 0), (1, 0))) == 0
    assert clipped.perimeter(kernel.Bbox((0, 0), (1, 0))) == 0

    edge = kernel.Edge((0, 0), (3, 4))
    assert edge.length() == 5
    diagonal = kernel.Edge((0, 0), (1, 1))
    assert diagonal.length() == 1
    assert (
        kernel.EdgePair(
            kernel.Edge((0, 0), (1, 0)), kernel.Edge((3, 2), (4, 2))
        ).distance()
        == 3
    )
    assert (
        kernel.EdgePair(
            kernel.Edge((0, 0), (10, 0)), kernel.Edge((5, -5), (5, 5))
        ).distance()
        == 0
    )


def test_bbox_enlarged_center_and_region_constructor_inputs() -> None:
    bounds = kernel.Bbox((0, 0), (9, 19))
    assert bounds.center() == (4, 9)
    assert kernel.Bbox((-9, -19), (2, 6)).center() == (-4, -7)
    assert bounds.enlarged(1) == kernel.Bbox((-1, -1), (10, 20))
    assert bounds.enlarged(1, 2) == kernel.Bbox((-1, -2), (10, 21))
    assert bounds.enlarged(-3, -3) == kernel.Bbox((3, 3), (6, 16))

    shrunk = kernel.Bbox((0, 0), (10, 10)).enlarged(-6, -2)
    assert shrunk.is_empty()
    assert shrunk.min == (6, 2) and shrunk.max == (4, 8)
    assert shrunk.enlarged(5, 5) == shrunk

    empty = kernel.Bbox((0, 0), (0, 0)).enlarged(-1)
    assert empty.is_empty()
    assert empty.center() == (0, 0)

    contract = kernel.Bbox(
        (kernel.COORD_MIN, kernel.COORD_MIN),
        (kernel.COORD_MAX, kernel.COORD_MAX),
    )
    assert contract.enlarged(kernel.COORD_MAX) == contract

    polygon = box(0, 0, 10, 10)
    contour = kernel.Contour([(0, 0), (10, 0), (10, 10), (0, 10)])
    bbox = kernel.Bbox((0, 0), (10, 10))
    for source in (polygon, contour, bbox):
        region = kernel.Region(source)
        assert region.count() == 1
        assert region.is_merged()
        assert region.area() == 100

    assert kernel.Region().count() == 0
    assert kernel.Region().is_merged()
    assert kernel.Region([]).is_merged()
    for zero_or_empty in (
        kernel.Bbox((0, 0), (0, 10)),
        kernel.Bbox((0, 0), (10, 0)),
        kernel.Bbox((0, 0), (0, 0)),
        kernel.Bbox((0, 0), (0, 0)).enlarged(-1),
    ):
        assert kernel.Region(zero_or_empty).count() == 0
        region_ins = kernel.Region()
        region_ins.insert(zero_or_empty)
        assert region_ins.count() == 0

    two = [box(0, 0, 10, 10), box(20, 0, 30, 10)]
    raw = kernel.Region(two)
    assert raw.count() == 2 and not raw.is_merged()
    copied = kernel.Region(raw)
    assert copied is not raw and copied == raw
    assert copied.count() == 2 and not copied.is_merged()
    assert kernel.Region(raw.merged()).is_merged()

    raw.merged_semantics = False
    assert kernel.Region(raw).merged_semantics is False
    assert kernel.Region((two[0], two[1])).count() == 2
    assert kernel.Region(polygons=polygon).area() == 100

    with pytest.raises(TypeError):
        kernel.Region(None)  # ty: ignore[invalid-argument-type] - reject None at runtime
    with pytest.raises(TypeError):
        kernel.Region([1])  # ty: ignore[invalid-argument-type] - reject non-polygons
    with pytest.raises(TypeError):
        kernel.Region("not a polygon")  # ty: ignore[invalid-argument-type] - reject wrong types
    with pytest.raises(TypeError):
        kernel.Region(two[0], two[1])  # ty: ignore[too-many-positional-arguments] - reject extra args


def test_polygon_bbox_inside_moved_and_is_box() -> None:
    square = box(0, 0, 10, 10)
    assert square.bbox() == square.bounding_box() == kernel.Bbox((0, 0), (10, 10))
    assert square.inside((5, 5))
    assert square.inside((0, 0))
    assert square.inside((0, 5))
    assert square.inside((10, 10))
    assert not square.inside((11, 5))

    moved = square.moved(3, -4)
    assert moved.bbox() == kernel.Bbox((3, -4), (13, 6))
    assert square.bbox() == kernel.Bbox((0, 0), (10, 10))

    hole_poly = kernel.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(2, 2), (6, 2), (6, 6), (2, 6)]],
    )
    assert hole_poly.bbox() == kernel.Bbox((0, 0), (10, 10))
    assert hole_poly.inside((1, 1))
    assert hole_poly.inside((0, 0))
    assert hole_poly.inside((0, 5))
    assert hole_poly.inside((2, 2))
    assert hole_poly.inside((2, 4))
    assert not hole_poly.inside((4, 4))
    assert not hole_poly.inside((11, 5))
    assert not hole_poly.is_box()
    moved_hole = hole_poly.moved(3, -4)
    assert moved_hole.outer.points() == [
        (3, -4),
        (13, -4),
        (13, 6),
        (3, 6),
    ]
    assert moved_hole.holes[0].points() == [
        (5, -2),
        (9, -2),
        (9, 2),
        (5, 2),
    ]
    assert hole_poly.outer.points() == [(0, 0), (10, 0), (10, 10), (0, 10)]

    # Polygon.moved rejects out-of-range translations rather than wrapping.
    near_max = box(kernel.COORD_MAX - 10, 0, kernel.COORD_MAX, 10)
    assert near_max.moved(0, 0) == near_max
    with pytest.raises(ValueError):
        near_max.moved(1, 0)
    with pytest.raises(ValueError):
        near_max.moved(kernel.COORD_MAX, 0)
    near_min = box(kernel.COORD_MIN, 0, kernel.COORD_MIN + 10, 10)
    with pytest.raises(ValueError):
        near_min.moved(-1, 0)
    with pytest.raises(ValueError):
        square.moved(2**63, 0)
    hole_near_max = kernel.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(kernel.COORD_MAX - 2, 0), (kernel.COORD_MAX, 0), (kernel.COORD_MAX, 2)]],
    )
    with pytest.raises(ValueError):
        hole_near_max.moved(1, 0)

    assert square.is_box()
    assert kernel.Polygon([(0, 0), (0, 10), (10, 10), (10, 0)]).is_box()
    assert kernel.Polygon([(0, 0), (5, 0), (10, 0), (10, 10), (0, 10)]).is_box()
    assert not kernel.Polygon([(0, 5), (5, 0), (10, 5), (5, 10)]).is_box()
    assert not kernel.Polygon([(0, 0), (10, 0), (0, 10)]).is_box()
    assert not kernel.Polygon([(0, 0), (10, 0)]).is_box()
    assert not kernel.Polygon([]).is_box()
    assert not kernel.Polygon([(0, 0), (10, 10), (10, 0), (0, 10)]).is_box()


def test_edge_relations_and_intersection_point() -> None:
    disjoint_a = kernel.Edge((0, 0), (2, 0))
    disjoint_b = kernel.Edge((3, 0), (4, 0))
    assert not disjoint_a.intersects(disjoint_b)
    assert disjoint_a.overlap(disjoint_b) is None
    assert disjoint_a.intersection_point(disjoint_b) is None

    touch_a = kernel.Edge((0, 0), (2, 0))
    touch_b = kernel.Edge((2, 0), (2, 2))
    assert touch_a.intersects(touch_b)
    assert touch_a.overlap(touch_b) is None
    assert touch_a.intersection_point(touch_b) == (2, 0)

    tee_a = kernel.Edge((0, 0), (4, 0))
    tee_b = kernel.Edge((2, 0), (2, 4))
    assert tee_a.intersects(tee_b)
    assert tee_a.overlap(tee_b) is None
    assert tee_a.intersection_point(tee_b) == (2, 0)

    cross_a = kernel.Edge((0, 0), (4, 4))
    cross_b = kernel.Edge((0, 4), (4, 0))
    assert cross_a.intersects(cross_b)
    assert cross_a.overlap(cross_b) is None
    assert cross_a.intersection_point(cross_b) == (2, 2)

    frac_a = kernel.Edge((0, 0), (3, 1))
    frac_b = kernel.Edge((0, 1), (3, 0))
    assert frac_a.intersection_point(frac_b) == (1, 0)
    neg_a = kernel.Edge((0, 0), (-3, -1))
    neg_b = kernel.Edge((0, -1), (-3, 0))
    assert neg_a.intersection_point(neg_b) == (-2, -1)
    round_a = kernel.Edge((-6, -11), (-15, -9))
    round_b = kernel.Edge((-11, -6), (-6, -20))
    assert round_a.intersection_point(round_b) == (-9, -10)

    # Full-span coordinate-limit crossing.
    limit_a = kernel.Edge(
        (kernel.COORD_MIN, kernel.COORD_MIN), (kernel.COORD_MAX, kernel.COORD_MAX)
    )
    limit_b = kernel.Edge(
        (kernel.COORD_MIN, kernel.COORD_MAX), (kernel.COORD_MAX, kernel.COORD_MIN)
    )
    assert limit_a.intersection_point(limit_b) == (-1, -1)

    overlap_a = kernel.Edge((0, 0), (4, 0))
    overlap_b = kernel.Edge((2, 0), (6, 0))
    assert overlap_a.intersects(overlap_b)
    assert overlap_a.overlap(overlap_b) == kernel.Edge((2, 0), (4, 0))
    assert overlap_a.intersection_point(overlap_b) == (2, 0)

    reversed_a = kernel.Edge((4, 0), (0, 0))
    reversed_b = kernel.Edge((6, 0), (2, 0))
    assert reversed_a.intersects(reversed_b)
    assert reversed_a.overlap(reversed_b) == kernel.Edge((2, 0), (4, 0))
    assert reversed_a.intersection_point(reversed_b) == (2, 0)

    contained_a = kernel.Edge((0, 0), (10, 0))
    contained_b = kernel.Edge((4, 0), (2, 0))
    assert contained_a.overlap(contained_b) == kernel.Edge((2, 0), (4, 0))
    assert contained_a.intersection_point(contained_b) == (2, 0)

    vertical_a = kernel.Edge((0, 4), (0, 0))
    vertical_b = kernel.Edge((0, 6), (0, 2))
    assert vertical_a.overlap(vertical_b) == kernel.Edge((0, 2), (0, 4))
    assert vertical_a.intersection_point(vertical_b) == (0, 2)

    # Positive diagonal and anti-diagonal overlaps (including reversed/contained).
    diag_a = kernel.Edge((0, 0), (4, 4))
    diag_b = kernel.Edge((2, 2), (6, 6))
    assert diag_a.overlap(diag_b) == kernel.Edge((2, 2), (4, 4))
    assert diag_a.intersection_point(diag_b) == (2, 2)
    assert diag_b.intersection_point(diag_a) == (4, 4)
    assert kernel.Edge((0, 0), (10, 10)).intersection_point(
        kernel.Edge((6, 6), (2, 2))
    ) == (6, 6)
    anti_a = kernel.Edge((0, 6), (4, 2))
    anti_b = kernel.Edge((2, 4), (6, 0))
    assert anti_a.overlap(anti_b) == kernel.Edge((2, 4), (4, 2))
    assert anti_a.intersection_point(anti_b) == (2, 4)
    assert anti_b.intersection_point(anti_a) == (4, 2)
    assert kernel.Edge((0, 10), (10, 0)).intersection_point(
        kernel.Edge((6, 4), (2, 8))
    ) == (6, 4)

    collinear_a = kernel.Edge((0, 0), (2, 0))
    collinear_b = kernel.Edge((2, 0), (4, 0))
    assert collinear_a.intersects(collinear_b)
    assert collinear_a.overlap(collinear_b) is None
    assert collinear_a.intersection_point(collinear_b) == (2, 0)

    degenerate = kernel.Edge((1, 1), (1, 1))
    assert degenerate.intersects(kernel.Edge((0, 0), (2, 2)))
    assert degenerate.overlap(kernel.Edge((0, 0), (2, 2))) is None
    assert degenerate.intersection_point(kernel.Edge((0, 0), (2, 2))) == (1, 1)
    assert not degenerate.intersects(kernel.Edge((0, 0), (2, 0)))
    assert not degenerate.intersects(kernel.Edge((2, 2), (2, 2)))
    assert degenerate.intersection_point(kernel.Edge((2, 2), (2, 2))) is None
    assert kernel.Edge((1, 0), (1, 0)).intersects(kernel.Edge((0, 0), (2, 0)))
    assert kernel.Edge((1, 0), (1, 0)).intersection_point(
        kernel.Edge((0, 0), (2, 0))
    ) == (1, 0)
    # Exact collinearity: near-miss degenerate edge does not intersect.
    assert not kernel.Edge((1, 0), (1, 0)).intersects(kernel.Edge((0, 0), (3, 1)))
    assert (
        kernel.Edge((1, 0), (1, 0)).intersection_point(kernel.Edge((0, 0), (3, 1)))
        is None
    )

    # Edge.moved rejects out-of-range translations rather than wrapping.
    edge_at_max = kernel.Edge((0, 0), (kernel.COORD_MAX, 0))
    assert edge_at_max.moved(0, 0) == edge_at_max
    with pytest.raises(ValueError):
        edge_at_max.moved(1, 0)
    with pytest.raises(ValueError):
        kernel.Edge((kernel.COORD_MIN, 0), (0, 0)).moved(-1, 0)
    with pytest.raises(ValueError):
        edge_at_max.moved(2**63, 0)
