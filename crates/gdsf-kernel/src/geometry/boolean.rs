//! Boolean operations on [`Polygon`]s, backed by `i_overlay`.
//!
//! Inputs are assumed valid and normalized before conversion: polygons with
//! counter-clockwise outers and clockwise holes then reach i_overlay with the
//! orientation its fill rules expect. Results are normalized and extracted in
//! OGC-valid mode; a hole may still meet another boundary at a vertex.

use bytemuck::{TransparentWrapper, TransparentWrapperAlloc};

use i_overlay::core::fill_rule::FillRule as CoreFillRule;
use i_overlay::core::overlay::{IntOverlayOptions, Overlay};
use i_overlay::core::overlay_rule::OverlayRule as CoreBooleanRule;
use i_overlay::i_float::int::point::IntPoint;
use i_overlay::i_shape::int::shape::{IntShape, IntShapes};
use i_overlay::i_shape::source::int::resource::IntShapeResource;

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

/// Iterates every contour of a polygon collection as an i_overlay path.
struct PolygonPaths<'a> {
    polygons: &'a [Polygon],
    polygon: usize,
    contour: usize,
}

impl<'a> Iterator for PolygonPaths<'a> {
    type Item = &'a [IntPoint<Scalar>];

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let polygon = self.polygons.get(self.polygon)?;
            if self.contour == 0 {
                self.contour = 1;
                return Some(int_points(&polygon.outer));
            }
            if let Some(hole) = polygon.holes.get(self.contour - 1) {
                self.contour += 1;
                return Some(int_points(hole));
            }
            self.polygon += 1;
            self.contour = 0;
        }
    }
}

/// A polygon slice that i_overlay can traverse as borrowed point paths.
struct PolygonShape<'a>(&'a [Polygon]);

impl<'p> IntShapeResource<Scalar> for PolygonShape<'p> {
    type ResourceIter<'a>
        = PolygonPaths<'a>
    where
        Scalar: 'a,
        Self: 'a;

    fn iter_paths(&self) -> Self::ResourceIter<'_> {
        PolygonPaths {
            polygons: self.0,
            polygon: 0,
            contour: 0,
        }
    }
}

/// Iterates raw boundary walks in their stored winding.
struct WalkPaths<'a> {
    walks: &'a [Contour],
    index: usize,
}

impl<'a> Iterator for WalkPaths<'a> {
    type Item = &'a [IntPoint<Scalar>];

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(walk) = self.walks.get(self.index) {
            self.index += 1;
            if walk.len() >= 3 {
                return Some(int_points(walk));
            }
        }
        None
    }
}

/// A boundary-walk slice that i_overlay can fill without reversing its winding.
struct WalkShape<'a>(&'a [Contour]);

impl<'p> IntShapeResource<Scalar> for WalkShape<'p> {
    type ResourceIter<'a>
        = WalkPaths<'a>
    where
        Scalar: 'a,
        Self: 'a;

    fn iter_paths(&self) -> Self::ResourceIter<'_> {
        WalkPaths {
            walks: self.0,
            index: 0,
        }
    }
}

/// Converts an i_overlay shape back to a polygon without validation.
///
/// Reuse each point buffer separately: Vec2 is transparent over IntPoint,
/// but that does not guarantee matching layouts for the two Vec types.
fn from_int_shape(shape: IntShape<Scalar>) -> Option<Polygon> {
    let mut contours = shape
        .into_iter()
        .map(|points| Contour(Vec2::wrap_vec(points)));
    Some(Polygon::new(contours.next()?, contours.collect()))
}

/// Applies a Boolean operation to two polygon collections.
///
/// Both slices may hold several polygons. Callers must pass valid polygons
/// (see [`Polygon::validate`]); inputs are not revalidated here. Polygons are
/// normalized (outer counter-clockwise, holes clockwise) before conversion,
/// and every result shape is normalized before it is returned.
pub fn boolean(
    subject: &[Polygon],
    clip: &[Polygon],
    rule: BooleanRule,
    fill_rule: FillRule,
) -> Vec<Polygon> {
    let subject = normalized_inputs(subject);
    let clip = normalized_inputs(clip);
    overlay_normalized(&subject, &clip, rule, fill_rule)
}

/// Overlay normalized polygons, including resolved region components whose
/// holes may touch another boundary at a vertex.
pub(crate) fn overlay_normalized(
    subject: &[Polygon],
    clip: &[Polygon],
    rule: BooleanRule,
    fill_rule: FillRule,
) -> Vec<Polygon> {
    let subject = PolygonShape(subject);
    let clip = PolygonShape(clip);
    let mut overlay: Overlay<Scalar> = Overlay::from_subj_and_clip_custom(
        &subject,
        &clip,
        IntOverlayOptions::ogc(),
        Default::default(),
    );
    let result: IntShapes<Scalar> =
        overlay.overlay(core_boolean_rule(rule), core_fill_rule(fill_rule));
    from_shapes(result)
}

/// The union of two polygon collections.
pub fn union(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Union, fill_rule)
}

/// The intersection of two polygon collections.
pub fn intersection(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Intersection, fill_rule)
}

/// The subject minus the clip.
pub fn difference(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Difference, fill_rule)
}

/// The symmetric difference of two polygon collections.
pub fn xor(subject: &[Polygon], clip: &[Polygon], fill_rule: FillRule) -> Vec<Polygon> {
    boolean(subject, clip, BooleanRule::Xor, fill_rule)
}

/// Normalizes every input polygon; validation is the caller's responsibility.
fn normalized_inputs(polygons: &[Polygon]) -> Vec<Polygon> {
    polygons
        .iter()
        .map(|polygon| {
            polygon
                .normalized()
                .expect("a polygon passed to a boolean operation must normalize")
        })
        .collect()
}

fn from_shapes(shapes: IntShapes<Scalar>) -> Vec<Polygon> {
    shapes
        .into_iter()
        .filter_map(|shape| from_int_shape(shape)?.normalized())
        .collect()
}

/// Resolves arbitrary boundary walks into filled polygon shapes.
///
/// Unlike [`boolean`], this does not normalize the input contours first:
/// their winding is what [`FillRule::Positive`] and [`FillRule::Negative`]
/// classify. Walks with fewer than three vertices are ignored.
pub(crate) fn fill_walks(walks: &[Contour], fill_rule: FillRule) -> Vec<Polygon> {
    if walks.iter().all(|walk| walk.len() < 3) {
        return Vec::new();
    }
    let subject = WalkShape(walks);
    let empty: [Polygon; 0] = [];
    let clip = PolygonShape(&empty);
    let mut overlay: Overlay<Scalar> = Overlay::from_subj_and_clip_custom(
        &subject,
        &clip,
        IntOverlayOptions::ogc(),
        Default::default(),
    );
    let result = overlay.overlay(CoreBooleanRule::Union, core_fill_rule(fill_rule));
    from_shapes(result)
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
        let slice = std::slice::from_ref(&polygon);
        let shape = PolygonShape(slice);
        let mut paths = shape.iter_paths();
        let outer_path = paths.next().unwrap();
        let hole_path = paths.next().unwrap();
        assert!(paths.next().is_none());
        assert_eq!(outer_path.len(), 4);
        assert_eq!(hole_path.len(), 4);
        assert_eq!(outer_path[0], IntPoint::new(0, 0));
        assert_eq!(
            outer_path.as_ptr(),
            polygon.outer.0.as_ptr() as *const IntPoint<Scalar>
        );
        assert_eq!(
            hole_path.as_ptr(),
            polygon.holes[0].0.as_ptr() as *const IntPoint<Scalar>
        );

        let shape: IntShape<Scalar> = vec![outer_path.to_vec(), hole_path.to_vec()];
        let outer_ptr = shape[0].as_ptr();
        let hole_ptr = shape[1].as_ptr();
        let round_trip = from_int_shape(shape).unwrap();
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
}
