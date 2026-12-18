//! Boolean operations on [`Polygon`]s, backed by `i_overlay`.
//!
//! Inputs are validated and normalized before conversion: valid polygons with
//! counter-clockwise outers and clockwise holes then reach i_overlay with the
//! orientation its fill rules expect. Results are normalized before return.

use bytemuck::{TransparentWrapper, TransparentWrapperAlloc};

use i_overlay::core::fill_rule::FillRule as CoreFillRule;
use i_overlay::core::overlay_rule::OverlayRule as CoreBooleanRule;
use i_overlay::core::single::SingleIntOverlay;
use i_overlay::i_float::int::point::IntPoint;
use i_overlay::i_shape::int::shape::{IntShape, IntShapes};

use super::Scalar;
use super::{Contour, Polygon, Vec2};

/// The winding rule that decides which planar regions are filled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    /// Fill regions with an odd winding number.
    EvenOdd,
    /// Fill regions with a non-zero winding number (the default).
    #[default]
    NonZero,
    /// Fill regions with a positive winding number.
    Positive,
    /// Fill regions with a negative winding number.
    Negative,
}

/// The Boolean operation to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BooleanRule {
    /// The area covered by either operand.
    Union,
    /// The area covered by both operands.
    Intersection,
    /// The area covered by the subject but not the clip.
    Difference,
    /// The area covered by exactly one operand.
    Xor,
}

/// Returns a contour's points as i_overlay points without copying them.
fn int_points(contour: &Contour) -> &[IntPoint<Scalar>] {
    Vec2::peel_slice(&contour.0)
}

/// Borrows every contour of the polygons as an i_overlay path.
fn int_paths(polygons: &[Polygon]) -> Vec<&[IntPoint<Scalar>]> {
    let contours = polygons.iter().map(|polygon| polygon.holes.len() + 1).sum();
    let mut paths = Vec::with_capacity(contours);
    for polygon in polygons {
        paths.push(int_points(&polygon.outer));
        paths.extend(polygon.holes.iter().map(int_points));
    }
    paths
}

/// Converts an i_overlay shape back to a polygon without validation.
///
/// The first contour becomes the outer ring and the rest become holes. The
/// point vectors are reused without copying.
fn from_int_shape(shape: IntShape<Scalar>) -> Polygon {
    let mut contours = shape
        .into_iter()
        .map(|contour| Contour(Vec2::wrap_vec(contour)));
    let outer = contours.next().unwrap_or_default();
    Polygon::new(outer, contours.collect())
}

/// Applies a Boolean operation to two polygon collections.
///
/// Both slices may hold several polygons. Every polygon is validated first;
/// invalid polygons panic with the validation error. Valid inputs are
/// normalized (outer counter-clockwise, holes clockwise) before conversion,
/// and every result shape is normalized before it is returned.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn boolean(
    subject: &[Polygon],
    clip: &[Polygon],
    rule: BooleanRule,
    fill_rule: FillRule,
) -> Vec<Polygon> {
    let subject = normalized_inputs(subject);
    let clip = normalized_inputs(clip);
    let subject_paths = int_paths(&subject);
    let clip_paths = int_paths(&clip);
    let result: IntShapes<Scalar> = subject_paths.overlay(
        &clip_paths,
        core_boolean_rule(rule),
        core_fill_rule(fill_rule),
    );
    from_shapes(result)
}

/// The union of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn union(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Union, fill_rule)
}

/// The intersection of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn intersection(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Intersection, fill_rule)
}

/// The subject minus the clip.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn difference(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Difference, fill_rule)
}

/// The symmetric difference of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn xor(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Xor, fill_rule)
}

fn normalized_inputs(polygons: &[Polygon]) -> Vec<Polygon> {
    polygons
        .iter()
        .map(|polygon| {
            if let Err(error) = polygon.validate() {
                panic!("invalid polygon passed to boolean: {error}");
            }
            polygon
                .normalized()
                .expect("a validated polygon always normalizes")
        })
        .collect()
}

fn from_shapes(shapes: IntShapes<Scalar>) -> Vec<Polygon> {
    shapes
        .into_iter()
        .filter_map(|shape| from_int_shape(shape).normalized())
        .collect()
}

fn core_fill_rule(fill_rule: FillRule) -> CoreFillRule {
    match fill_rule {
        FillRule::EvenOdd => CoreFillRule::EvenOdd,
        FillRule::NonZero => CoreFillRule::NonZero,
        FillRule::Positive => CoreFillRule::Positive,
        FillRule::Negative => CoreFillRule::Negative,
    }
}

fn core_boolean_rule(rule: BooleanRule) -> CoreBooleanRule {
    match rule {
        BooleanRule::Union => CoreBooleanRule::Union,
        BooleanRule::Intersection => CoreBooleanRule::Intersect,
        BooleanRule::Difference => CoreBooleanRule::Difference,
        BooleanRule::Xor => CoreBooleanRule::Xor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;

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
    fn boolean_conversions_are_lossless() {
        let polygon = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(3, 3, 7, 7)]);
        let paths = int_paths(std::slice::from_ref(&polygon));
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0].len(), 4);
        assert_eq!(paths[1].len(), 4);
        assert_eq!(paths[0][0], IntPoint::new(0, 0));
        assert_eq!(
            paths[0].as_ptr(),
            polygon.outer.0.as_ptr() as *const IntPoint<Scalar>
        );
        assert_eq!(
            paths[1].as_ptr(),
            polygon.holes[0].0.as_ptr() as *const IntPoint<Scalar>
        );

        let shape: IntShape<Scalar> = paths.iter().map(|path| path.to_vec()).collect();
        let outer_ptr = shape[0].as_ptr();
        let hole_ptr = shape[1].as_ptr();
        let round_trip = from_int_shape(shape);
        assert_eq!(round_trip, polygon);
        assert_eq!(
            round_trip.outer.0.as_ptr() as *const IntPoint<Scalar>,
            outer_ptr
        );
        assert_eq!(
            round_trip.holes[0].0.as_ptr() as *const IntPoint<Scalar>,
            hole_ptr
        );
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

        let same = boolean(
            &subject,
            &clip,
            BooleanRule::Intersection,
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
    fn boolean_handles_holes_and_unnormalized_winding() {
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
    #[should_panic(expected = "invalid polygon passed to boolean")]
    fn boolean_rejects_invalid_input() {
        let degenerate = Polygon::from(Contour(vec![v(0, 0), v(1, 0)]));
        let _ = union(&[degenerate], &[], FillRule::NonZero);
    }
}
