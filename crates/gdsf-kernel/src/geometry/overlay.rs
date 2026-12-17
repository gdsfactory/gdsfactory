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

use super::scalar::Scalar;
use super::validate::validate;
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
#[must_use]
pub fn to_int_shape(polygon: &Polygon) -> IntShape<Scalar> {
    let mut shape = Vec::with_capacity(polygon.holes.len() + 1);
    shape.push(to_int_contour(&polygon.outer));
    shape.extend(polygon.holes.iter().map(to_int_contour));
    shape
}

/// Converts an i_overlay shape back to a polygon without validation.
///
/// The first contour becomes the outer ring and the rest become holes.
#[must_use]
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
/// Panics if any input polygon fails [`validate`].
#[must_use]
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
/// Panics if any input polygon fails [`validate`].
#[must_use]
pub fn union(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Union, fill_rule)
}

/// The intersection of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`validate`].
#[must_use]
pub fn intersection(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Intersection, fill_rule)
}

/// The subject minus the clip.
///
/// # Panics
///
/// Panics if any input polygon fails [`validate`].
#[must_use]
pub fn difference(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    overlay(subject, clip, OverlayRule::Difference, fill_rule)
}

/// The symmetric difference of two polygon collections.
///
/// # Panics
///
/// Panics if any input polygon fails [`validate`].
#[must_use]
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
            if let Err(error) = validate(polygon) {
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
