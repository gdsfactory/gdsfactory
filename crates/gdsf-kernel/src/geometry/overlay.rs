//! Boolean operations on [`Polygon`]s, backed by `i_overlay`.
//!
//! Inputs are validated and normalized before conversion: valid polygons with
//! counter-clockwise outers and clockwise holes then reach i_overlay with the
//! orientation its fill rules expect. Results are normalized before return.

use i_overlay::core::fill_rule::FillRule as CoreFillRule;
use i_overlay::core::overlay_rule::OverlayRule as CoreOverlayRule;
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
pub enum OverlayRule {
    /// The area covered by either operand.
    Union,
    /// The area covered by both operands.
    Intersection,
    /// The area covered by the subject but not the clip.
    Difference,
    /// The area covered by exactly one operand.
    Xor,
}

/// Converts a polygon to i_overlay's shape representation.
///
/// The conversion is lossless: vertices, order, orientation and holes are kept
/// as stored, and no validation or normalization is performed. The first
/// contour is the outer ring and the rest are holes, as i_overlay expects.
pub fn to_int_shape(polygon: &Polygon) -> IntShape<Scalar> {
    let mut shape = Vec::with_capacity(polygon.holes.len() + 1);
    shape.push(to_int_contour(&polygon.outer));
    shape.extend(polygon.holes.iter().map(to_int_contour));
    shape
}

/// Converts an i_overlay shape back to a polygon without validation.
///
/// The first contour becomes the outer ring and the rest become holes.
pub fn from_int_shape(shape: IntShape<Scalar>) -> Polygon {
    let mut contours = shape.into_iter().map(|contour| {
        Contour(
            contour
                .into_iter()
                .map(|point| Vec2::new(point.x, point.y))
                .collect(),
        )
    });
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
pub fn overlay(
    subject: &[Polygon],
    clip: &[Polygon],
    rule: OverlayRule,
    fill_rule: FillRule,
) -> Vec<Polygon> {
    let subject = to_shapes(subject);
    let clip = to_shapes(clip);
    let result: IntShapes<Scalar> =
        subject.overlay(&clip, core_overlay_rule(rule), core_fill_rule(fill_rule));
    from_shapes(result)
}

/// The union of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn union(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Union, fill_rule)
}

/// The intersection of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn intersection(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Intersection, fill_rule)
}

/// The subject minus the clip.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn difference(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Difference, fill_rule)
}

/// The symmetric difference of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`Polygon::validate`].
pub fn xor(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Xor, fill_rule)
}

fn to_int_contour(contour: &Contour) -> Vec<IntPoint<Scalar>> {
    contour
        .points()
        .iter()
        .map(|point| IntPoint::new(point.x, point.y))
        .collect()
}

fn to_shapes(polygons: &[Polygon]) -> Vec<IntShape<Scalar>> {
    polygons
        .iter()
        .map(|polygon| {
            if let Err(error) = polygon.validate() {
                panic!("invalid polygon passed to overlay: {error}");
            }
            let normalized = polygon
                .normalized()
                .expect("a validated polygon always normalizes");
            to_int_shape(&normalized)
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

fn core_overlay_rule(rule: OverlayRule) -> CoreOverlayRule {
    match rule {
        OverlayRule::Union => CoreOverlayRule::Union,
        OverlayRule::Intersection => CoreOverlayRule::Intersect,
        OverlayRule::Difference => CoreOverlayRule::Difference,
        OverlayRule::Xor => CoreOverlayRule::Xor,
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
}
