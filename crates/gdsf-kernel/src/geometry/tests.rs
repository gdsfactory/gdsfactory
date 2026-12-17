//! Unit tests for the geometry kernel.

use super::overlay::{from_int_shape, to_int_shape};
use super::*;

fn v(x: Scalar, y: Scalar) -> Vec2 {
    Vec2::new(x, y)
}

fn rect_contour(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Contour {
    Contour(vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)])
}

fn rect(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
    Polygon::from(rect_contour(x0, y0, x1, y1))
}

fn total_area(polygons: &[Polygon]) -> f64 {
    polygons.iter().map(Polygon::area).sum()
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

#[test]
fn scalar_width_follows_feature() {
    assert_eq!(Scalar::BITS, if cfg!(feature = "i64") { 64 } else { 32 });
    assert_eq!(COORD_MIN, Scalar::MIN / 2);
    assert_eq!(COORD_MAX, Scalar::MAX / 2);
}

#[test]
fn vec2_arithmetic_and_box_basics() {
    let a = v(1, 2);
    let b = v(3, 4);
    assert_eq!(a + b, v(4, 6));
    assert_eq!(b - a, v(2, 2));
    assert_eq!(-a, v(-1, -2));
    assert_eq!(a * 3, v(3, 6));
    assert_eq!(a.dot(b), 11);
    assert_eq!(a.cross(b), -2);
    assert_eq!(v(3, 4).length(), 5.0);
    assert_eq!(Vec2::from([1, 2]), a);
    assert_eq!(Vec2::from((1, 2)), a);
    assert_eq!(<[Scalar; 2]>::from(a), [1, 2]);

    assert!(Bbox::EMPTY.is_empty());
    assert_eq!(Bbox::default(), Bbox::EMPTY);
    assert_eq!(Bbox::EMPTY.width(), 0);
    assert_eq!(Bbox::EMPTY.height(), 0);

    let bounds = Bbox::from_points([v(1, -1), v(4, 2), v(-3, 5)]);
    assert_eq!(bounds.min, v(-3, -1));
    assert_eq!(bounds.max, v(4, 5));
    assert_eq!(bounds.width(), 7);
    assert_eq!(bounds.height(), 6);
    assert!(bounds.contains(v(1, 2)));
    assert!(bounds.contains(v(4, 5)));
    assert!(!bounds.contains(v(5, 5)));
    assert!(bounds.overlaps(&Bbox::from_points([v(0, 0), v(1, 1)])));
    assert!(!bounds.overlaps(&Bbox::from_points([v(10, 10), v(11, 11)])));

    let union = bounds.union(Bbox::from_points([v(0, 0), v(10, 10)]));
    assert_eq!(union.min, v(-3, -1));
    assert_eq!(union.max, v(10, 10));
    let collected: Bbox = [v(0, 0), v(-1, 3)].into_iter().collect();
    assert_eq!(collected.min, v(-1, 0));
    assert_eq!(collected.max, v(0, 3));

    let mut grown = Bbox::EMPTY;
    grown.include(v(2, 2));
    assert_eq!(grown.min, v(2, 2));
    assert_eq!(grown.max, v(2, 2));
}

#[test]
fn orientation_is_exact_at_the_contract_limits() {
    assert_eq!(
        Orientation::orient2d(v(0, 0), v(1, 0), v(0, 1)),
        Orientation::CounterClockwise
    );
    assert_eq!(
        Orientation::orient2d(v(0, 0), v(0, 1), v(1, 0)),
        Orientation::Clockwise
    );
    assert_eq!(
        Orientation::orient2d(v(0, 0), v(1, 0), v(2, 0)),
        Orientation::Collinear
    );
    assert!(v(0, 0).is_collinear(v(1, 1), v(2, 2)));

    let low = v(COORD_MIN, COORD_MIN);
    let high_x = v(COORD_MAX, COORD_MIN);
    let high_y = v(COORD_MIN, COORD_MAX);
    assert_eq!(
        Orientation::orient2d(low, high_x, high_y),
        Orientation::CounterClockwise
    );
    assert_eq!(
        Orientation::orient2d(low, high_y, high_x),
        Orientation::Clockwise
    );
    assert_eq!(
        Orientation::orient2d(low, v(0, 0), v(COORD_MAX, COORD_MAX)),
        Orientation::Collinear,
    );
    assert_eq!(
        Orientation::orient2d(low, v(0, 0), v(COORD_MAX, 0)),
        Orientation::Clockwise,
    );
}

#[test]
fn segment_relations_cover_every_outcome() {
    let cross = Edge::new(v(0, 0), v(4, 4)).segments_relation(Edge::new(v(0, 4), v(4, 0)));
    assert_eq!(cross, SegmentRelation::Cross);

    let touch = Edge::new(v(0, 0), v(2, 0)).segments_relation(Edge::new(v(2, 0), v(2, 2)));
    assert_eq!(touch, SegmentRelation::Touch(v(2, 0)));

    let tee = Edge::new(v(0, 0), v(4, 0)).segments_relation(Edge::new(v(2, 0), v(2, 4)));
    assert_eq!(tee, SegmentRelation::Touch(v(2, 0)));

    let overlap = Edge::new(v(0, 0), v(4, 0)).segments_relation(Edge::new(v(2, 0), v(6, 0)));
    assert_eq!(
        overlap,
        SegmentRelation::Overlap(Edge::new(v(2, 0), v(4, 0)))
    );

    let contained = Edge::new(v(0, 0), v(10, 0)).segments_relation(Edge::new(v(2, 0), v(4, 0)));
    assert_eq!(
        contained,
        SegmentRelation::Overlap(Edge::new(v(2, 0), v(4, 0)))
    );

    let collinear_touch =
        Edge::new(v(0, 0), v(2, 0)).segments_relation(Edge::new(v(2, 0), v(4, 0)));
    assert_eq!(collinear_touch, SegmentRelation::Touch(v(2, 0)));

    let collinear_disjoint =
        Edge::new(v(0, 0), v(2, 0)).segments_relation(Edge::new(v(3, 0), v(4, 0)));
    assert_eq!(collinear_disjoint, SegmentRelation::Disjoint);

    let vertical = Edge::new(v(0, 0), v(0, 4)).segments_relation(Edge::new(v(0, 2), v(0, 6)));
    assert_eq!(
        vertical,
        SegmentRelation::Overlap(Edge::new(v(0, 2), v(0, 4)))
    );

    let degenerate = Edge::new(v(1, 1), v(1, 1));
    assert_eq!(
        degenerate.segments_relation(Edge::new(v(0, 0), v(2, 2))),
        SegmentRelation::Touch(v(1, 1))
    );
    assert_eq!(
        degenerate.segments_relation(Edge::new(v(0, 0), v(2, 0))),
        SegmentRelation::Disjoint
    );

    assert_eq!(
        Edge::new(v(0, 0), v(1, 1)).segments_relation(Edge::new(v(2, 2), v(3, 3))),
        SegmentRelation::Disjoint
    );
    assert!(v(2, 0).point_on_segment(Edge::new(v(0, 0), v(4, 0))));
    assert!(!v(5, 0).point_on_segment(Edge::new(v(0, 0), v(4, 0))));
    assert!(!v(1, 1).point_on_segment(Edge::new(v(0, 0), v(4, 0))));
}

#[test]
fn normalization_produces_the_canonical_ring() {
    let messy = Contour(vec![
        v(0, 0),
        v(0, 2),
        v(0, 4),
        v(0, 4),
        v(2, 4),
        v(4, 4),
        v(4, 2),
        v(4, 0),
        v(2, 0),
        v(0, 0),
    ]);
    let normalized = messy.normalized().unwrap();
    assert_eq!(
        normalized,
        Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(0, 4)])
    );
    assert_eq!(normalized, normalized.normalized().unwrap());
    assert_eq!(normalized.signed_area2(), 32);
    assert_eq!(normalized.orientation(), Orientation::CounterClockwise);

    let clockwise = Contour(vec![v(0, 0), v(0, 4), v(4, 4), v(4, 0)]);
    assert_eq!(clockwise.normalized().unwrap(), normalized);

    assert_eq!(Contour(vec![v(0, 0), v(1, 0), v(2, 0)]).normalized(), None);
    assert_eq!(Contour(vec![v(0, 0), v(1, 0)]).normalized(), None);
    assert_eq!(Contour::default().normalized(), None);

    let outer = Contour(vec![v(4, 0), v(4, 4), v(0, 4), v(0, 0)]);
    let hole = Contour(vec![v(1, 1), v(3, 1), v(3, 3), v(1, 3)]);
    let polygon = Polygon::new(outer, vec![hole]);
    let normalized = polygon.normalized().unwrap();
    assert_eq!(
        normalized.outer,
        Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(0, 4)])
    );
    assert_eq!(
        normalized.holes[0],
        Contour(vec![v(1, 1), v(1, 3), v(3, 3), v(3, 1)])
    );
    assert_eq!(normalized.holes[0].orientation(), Orientation::Clockwise);

    let degenerate_hole = Polygon::new(
        normalized.outer.clone(),
        vec![Contour(vec![v(1, 1), v(2, 2)])],
    );
    assert_eq!(degenerate_hole.normalized(), None);
}

#[test]
fn validation_accepts_clean_and_messy_valid_polygons() {
    let square = rect(0, 0, 10, 10);
    assert_eq!(square.validate(), Ok(()));
    assert!(square.is_valid());

    let with_hole = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(2, 2, 8, 8)]);
    assert!(with_hole.is_valid());

    let messy = Polygon::from(Contour(vec![
        v(0, 0),
        v(2, 0),
        v(4, 0),
        v(4, 0),
        v(4, 4),
        v(0, 4),
        v(0, 0),
    ]));
    assert_eq!(messy.validate(), Ok(()));

    let reversed = Polygon::new(
        Contour(vec![v(0, 0), v(0, 10), v(10, 10), v(10, 0)]),
        vec![Contour(vec![v(2, 2), v(8, 2), v(8, 8), v(2, 8)])],
    );
    assert!(reversed.is_valid());
}

#[test]
fn validation_rejects_invalid_polygons() {
    let too_few = Polygon::from(Contour(vec![v(0, 0), v(1, 0)]));
    assert_eq!(
        too_few.validate(),
        Err(ValidationError::DegenerateContour { contour: 0 })
    );

    let collinear = Polygon::from(Contour(vec![v(0, 0), v(1, 0), v(2, 0)]));
    assert_eq!(
        collinear.validate(),
        Err(ValidationError::DegenerateContour { contour: 0 })
    );

    let self_intersecting =
        Polygon::from(Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(2, 0), v(0, 4)]));
    assert!(matches!(
        self_intersecting.validate(),
        Err(ValidationError::SelfIntersection { contour: 0, .. })
    ));

    let hole_outside = Polygon::new(
        rect_contour(0, 0, 10, 10),
        vec![rect_contour(20, 20, 24, 24)],
    );
    assert_eq!(
        hole_outside.validate(),
        Err(ValidationError::HoleNotInsideOuter { hole: 0 })
    );

    let hole_crossing = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(8, 8, 12, 12)]);
    assert_eq!(
        hole_crossing.validate(),
        Err(ValidationError::HoleIntersectsOuter { hole: 0 })
    );

    let holes_intersect = Polygon::new(
        rect_contour(0, 0, 20, 20),
        vec![rect_contour(2, 2, 10, 10), rect_contour(8, 8, 16, 16)],
    );
    assert_eq!(
        holes_intersect.validate(),
        Err(ValidationError::HolesIntersect {
            first: 0,
            second: 1
        })
    );

    let holes_nested = Polygon::new(
        rect_contour(0, 0, 20, 20),
        vec![rect_contour(2, 2, 18, 18), rect_contour(4, 4, 10, 10)],
    );
    assert_eq!(
        holes_nested.validate(),
        Err(ValidationError::HoleInsideHole { outer: 0, inner: 1 })
    );

    let out_of_range_point = v(COORD_MAX + 1, 0);
    let out_of_range = Polygon::from(Contour(vec![out_of_range_point, v(0, 0), v(4, 0), v(4, 4)]));
    assert_eq!(
        out_of_range.validate(),
        Err(ValidationError::CoordinateOutOfRange {
            point: out_of_range_point
        })
    );
}

#[test]
fn measures_are_hole_aware_and_exact() {
    let square = rect_contour(0, 0, 4, 3);
    assert_eq!(square.signed_area2(), 24);
    assert_close(square.area(), 12.0);
    assert_close(square.perimeter(), 14.0);
    assert_eq!(
        square.bounding_box(),
        Bbox {
            min: v(0, 0),
            max: v(4, 3)
        }
    );

    let clockwise = Contour(vec![v(0, 0), v(0, 3), v(4, 3), v(4, 0)]);
    assert_eq!(clockwise.signed_area2(), -24);
    assert_close(clockwise.area(), 12.0);

    let triangle = Contour(vec![v(0, 0), v(3, 0), v(0, 4)]);
    assert_close(triangle.perimeter(), 12.0);

    let with_hole = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(2, 2, 4, 4)]);
    assert_eq!(with_hole.signed_area2(), 192);
    assert_close(with_hole.area(), 96.0);
    assert_close(with_hole.perimeter(), 48.0);
    assert_eq!(
        with_hole.bounding_box(),
        Bbox {
            min: v(0, 0),
            max: v(10, 10)
        }
    );

    let reversed_outer = Polygon::new(
        Contour(vec![v(0, 0), v(0, 10), v(10, 10), v(10, 0)]),
        vec![rect_contour(2, 2, 4, 4)],
    );
    assert_eq!(reversed_outer.signed_area2(), -192);
    assert_close(reversed_outer.area(), 96.0);

    let giant = Polygon::from(rect_contour(COORD_MIN, COORD_MIN, COORD_MAX, COORD_MAX));
    let width = i128::from(COORD_MAX) - i128::from(COORD_MIN);
    assert_eq!(giant.signed_area2(), 2 * width * width);
    assert_eq!(giant.bounding_box().width(), Scalar::MAX);
    assert_eq!(giant.bounding_box().height(), Scalar::MAX);
    assert!(giant.is_valid());
}

#[test]
fn point_location_is_hole_aware_and_boundary_wins() {
    let polygon = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(3, 3, 7, 7)]);
    assert_eq!(polygon.point_in_polygon(v(1, 1)), PointLocation::Inside);
    assert_eq!(polygon.point_in_polygon(v(5, 5)), PointLocation::Outside);
    assert_eq!(polygon.point_in_polygon(v(3, 5)), PointLocation::Boundary);
    assert_eq!(polygon.point_in_polygon(v(0, 0)), PointLocation::Boundary);
    assert_eq!(polygon.point_in_polygon(v(10, 5)), PointLocation::Boundary);
    assert_eq!(polygon.point_in_polygon(v(-1, 0)), PointLocation::Outside);
    assert!(polygon.contains(v(1, 1)));
    assert!(polygon.contains(v(0, 0)));
    assert!(!polygon.contains(v(5, 5)));
    assert!(!polygon.contains(v(11, 5)));

    let concave = Polygon::from(Contour(vec![
        v(0, 0),
        v(4, 0),
        v(4, 2),
        v(2, 2),
        v(2, 4),
        v(0, 4),
    ]));
    assert_eq!(concave.point_in_polygon(v(1, 1)), PointLocation::Inside);
    assert_eq!(concave.point_in_polygon(v(1, 3)), PointLocation::Inside);
    assert_eq!(concave.point_in_polygon(v(3, 3)), PointLocation::Outside);
    assert_eq!(concave.point_in_polygon(v(2, 2)), PointLocation::Boundary);
}

#[test]
fn overlay_conversions_are_lossless() {
    let polygon = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(3, 3, 7, 7)]);
    let shape = to_int_shape(&polygon);
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0].len(), 4);
    assert_eq!(shape[1].len(), 4);
    assert_eq!(from_int_shape(shape), polygon);
}

#[test]
fn boolean_operations_cover_all_rules() {
    let left = rect(0, 0, 4, 4);
    let right = rect(2, 0, 6, 4);
    let subject = [left];
    let clip = [right];

    let united = union(&subject, &clip, FillRule::NonZero);
    assert_eq!(united.len(), 1);
    assert_close(total_area(&united), 24.0);
    assert!(united.iter().all(Polygon::is_valid));
    assert_eq!(united[0], united[0].normalized().unwrap());

    let common = intersection(&subject, &clip, FillRule::NonZero);
    assert_eq!(common.len(), 1);
    assert_close(total_area(&common), 8.0);

    let only_left = difference(&subject, &clip, FillRule::NonZero);
    assert_eq!(only_left.len(), 1);
    assert_close(total_area(&only_left), 8.0);

    let exclusive = xor(&subject, &clip, FillRule::NonZero);
    assert_eq!(exclusive.len(), 2);
    assert_close(total_area(&exclusive), 16.0);

    let same = overlay(
        &subject,
        &clip,
        OverlayRule::Intersection,
        FillRule::NonZero,
    );
    assert_eq!(same, common);

    let none = intersection(&subject, &[rect(100, 100, 110, 110)], FillRule::NonZero);
    assert!(none.is_empty());

    let disjoint = union(
        &[rect(0, 0, 1, 1), rect(3, 0, 4, 1)],
        &[],
        FillRule::NonZero,
    );
    assert_eq!(disjoint.len(), 2);
    assert_close(total_area(&disjoint), 2.0);
    assert_eq!(FillRule::default(), FillRule::NonZero);
}

#[test]
fn overlay_handles_holes_and_unnormalized_winding() {
    let outer = Contour(vec![v(0, 0), v(0, 10), v(10, 10), v(10, 0)]);
    let hole = rect_contour(2, 2, 6, 6);
    let donut = Polygon::new(outer, vec![hole]);
    assert_close(donut.area(), 84.0);

    let united = union(std::slice::from_ref(&donut), &[], FillRule::NonZero);
    assert_close(total_area(&united), 84.0);
    assert!(united.iter().all(Polygon::is_valid));

    let clipped = intersection(&[donut], &[rect(0, 0, 5, 10)], FillRule::NonZero);
    assert_close(total_area(&clipped), 38.0);
    assert!(clipped.iter().all(Polygon::is_valid));
}

#[test]
#[should_panic(expected = "invalid polygon passed to overlay")]
fn overlay_rejects_invalid_input() {
    let degenerate = Polygon::from(Contour(vec![v(0, 0), v(1, 0)]));
    let _ = union(&[degenerate], &[], FillRule::NonZero);
}
