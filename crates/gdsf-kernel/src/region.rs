//! Canonical planar regions and a builder for assembling them.
//!
//! [`Region`] is a finished area: a deterministically ordered collection of
//! normalized polygons whose contours are simple. Their interiors do not
//! overlap and no boundaries share an edge. Boundaries may touch at isolated
//! vertices, including a hole touching its outer contour. [`RegionBuilder`] is
//! the editable form for accumulating polygons before merging them into a
//! `Region`.

use std::cmp::Ordering;

use crate::geometry::boolean;
use crate::geometry::boolean::FillRule;
use crate::geometry::in_range;
use crate::geometry::{Bbox, Contour, PointLocation, Polygon, ValidationError, Vec2};

/// A canonical planar area.
///
/// The polygons are normalized and deterministically ordered, their contours
/// are simple, their interiors are pairwise disjoint, and they share no
/// boundary edge. A hole lies inside its outer contour, possibly touching it (or
/// another hole) at vertices; components may also touch at vertices. An empty
/// region is valid.
///
/// [`Polygon::validate`] is stricter: it rejects every boundary contact by a
/// hole. A canonical region component therefore need not pass that standalone
/// polygon validity predicate.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Region {
    polygons: Vec<Polygon>,
}

impl Region {
    /// The empty region.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a region from raw boundary walks.
    ///
    /// The walks may overlap or self-intersect and need not use consistent
    /// winding. `fill_rule` decides which points are in the resulting area,
    /// using each walk's stored orientation; the rule is not retained. Walks
    /// with fewer than three vertices contribute no area. Coordinates outside
    /// the kernel's arithmetic contract are rejected.
    pub fn from_walks(walks: &[Contour], fill_rule: FillRule) -> Result<Self, ValidationError> {
        for walk in walks {
            for point in walk.iter().copied() {
                if !in_range(point.x) || !in_range(point.y) {
                    return Err(ValidationError::CoordinateOutOfRange { point });
                }
            }
        }
        Ok(Self::from_shapes(boolean::fill_walks(walks, fill_rule)))
    }

    /// Builds a region from polygon components.
    ///
    /// Every input polygon is validated first. Valid polygons may overlap or
    /// share edges; they are unioned in a balanced fold and then put in
    /// canonical form. Returns a validation error if an input polygon is
    /// invalid.
    pub fn from_polygons(polygons: Vec<Polygon>) -> Result<Self, ValidationError> {
        for polygon in &polygons {
            polygon.validate()?;
        }
        if polygons.is_empty() {
            return Ok(Self::empty());
        }
        let normalized = polygons
            .into_iter()
            .map(|polygon| {
                polygon
                    .normalized()
                    .expect("a validated polygon must normalize")
            })
            .collect();
        Ok(Self::from_shapes(union_all(normalized)))
    }

    /// The canonical polygon components in their deterministic order.
    pub fn components(&self) -> &[Polygon] {
        &self.polygons
    }

    /// Consumes the region and returns its polygon components.
    pub fn into_polygons(self) -> Vec<Polygon> {
        self.polygons
    }

    /// The number of polygon components.
    pub fn len(&self) -> usize {
        self.polygons.len()
    }

    /// Whether the region contains no area.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Iterates over the polygon components.
    pub fn iter(&self) -> std::slice::Iter<'_, Polygon> {
        self.polygons.iter()
    }

    /// Twice the signed area, accumulated from the components.
    pub fn signed_area2(&self) -> i128 {
        self.polygons.iter().map(Polygon::signed_area2).sum()
    }

    /// The unsigned area as an `f64`.
    pub fn area(&self) -> f64 {
        self.polygons.iter().map(Polygon::area).sum()
    }

    /// The Euclidean boundary length of all components.
    pub fn perimeter(&self) -> f64 {
        self.polygons.iter().map(Polygon::perimeter).sum()
    }

    /// The smallest box containing every component; empty for an empty region.
    pub fn bounding_box(&self) -> Bbox {
        self.polygons.iter().fold(Bbox::EMPTY, |bounds, polygon| {
            bounds.union(polygon.bounding_box())
        })
    }

    /// Classifies a point against the whole region.
    ///
    /// A point on any boundary is [`PointLocation::Boundary`]. Otherwise the
    /// point is inside when it is inside any component.
    pub fn point_in_region(&self, point: Vec2) -> PointLocation {
        let mut inside = false;
        for polygon in &self.polygons {
            match polygon.point_in_polygon(point) {
                PointLocation::Boundary => return PointLocation::Boundary,
                PointLocation::Inside => inside = true,
                PointLocation::Outside => {}
            }
        }
        if inside {
            PointLocation::Inside
        } else {
            PointLocation::Outside
        }
    }

    /// Whether `point` is inside the region or on its boundary.
    pub fn contains(&self, point: Vec2) -> bool {
        self.point_in_region(point) != PointLocation::Outside
    }

    /// Canonicalizes resolved overlay shapes.
    fn from_shapes(mut polygons: Vec<Polygon>) -> Self {
        for polygon in &mut polygons {
            polygon.holes.sort_by(compare_contours);
        }
        polygons.sort_by(compare_polygons);
        Self { polygons }
    }
}

impl AsRef<[Polygon]> for Region {
    fn as_ref(&self) -> &[Polygon] {
        self.components()
    }
}

impl From<Region> for Vec<Polygon> {
    fn from(region: Region) -> Self {
        region.into_polygons()
    }
}

impl TryFrom<Vec<Polygon>> for Region {
    type Error = ValidationError;

    fn try_from(polygons: Vec<Polygon>) -> Result<Self, Self::Error> {
        Self::from_polygons(polygons)
    }
}

impl TryFrom<Polygon> for Region {
    type Error = ValidationError;

    fn try_from(polygon: Polygon) -> Result<Self, Self::Error> {
        Self::from_polygons(vec![polygon])
    }
}

impl<'a> IntoIterator for &'a Region {
    type Item = &'a Polygon;
    type IntoIter = std::slice::Iter<'a, Polygon>;

    fn into_iter(self) -> Self::IntoIter {
        self.polygons.iter()
    }
}

impl IntoIterator for Region {
    type Item = Polygon;
    type IntoIter = std::vec::IntoIter<Polygon>;

    fn into_iter(self) -> Self::IntoIter {
        self.polygons.into_iter()
    }
}

/// Union many polygons in balanced pairs before canonicalizing them.
///
/// A single overlay over a large set can need much more memory than a series
/// of small overlays over already-simple intermediates.
fn union_all(mut polygons: Vec<Polygon>) -> Vec<Polygon> {
    if polygons.len() <= 1 {
        return polygons;
    }
    let right = polygons.split_off(polygons.len() / 2);
    let left = union_all(polygons);
    let right = union_all(right);
    boolean::union(&left, &right, FillRule::NonZero)
}

fn compare_contours(a: &Contour, b: &Contour) -> Ordering {
    a.iter()
        .map(|point| (point.x, point.y))
        .cmp(b.iter().map(|point| (point.x, point.y)))
}

fn compare_holes(a: &[Contour], b: &[Contour]) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(left, right)| compare_contours(left, right))
        .find(|ordering| *ordering != Ordering::Equal)
        .unwrap_or_else(|| a.len().cmp(&b.len()))
}

fn compare_polygons(a: &Polygon, b: &Polygon) -> Ordering {
    compare_contours(&a.outer, &b.outer).then_with(|| compare_holes(&a.holes, &b.holes))
}

/// An editable accumulator for polygons that will become a [`Region`].
///
/// Insertion is infallible and does not validate or merge. [`Self::build`]
/// performs validation and one balanced union, so a sequence of inserts does
/// not re-normalize after each one.
#[derive(Clone, Debug, Default)]
pub struct RegionBuilder {
    polygons: Vec<Polygon>,
}

impl RegionBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with room for `capacity` polygons.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            polygons: Vec::with_capacity(capacity),
        }
    }

    /// Adds a polygon to be validated and merged by [`Self::build`].
    pub fn insert(&mut self, polygon: Polygon) -> &mut Self {
        self.polygons.push(polygon);
        self
    }

    /// Adds several polygons to be validated and merged by [`Self::build`].
    pub fn extend<I: IntoIterator<Item = Polygon>>(&mut self, polygons: I) -> &mut Self {
        self.polygons.extend(polygons);
        self
    }

    /// The number of polygons accumulated.
    pub fn len(&self) -> usize {
        self.polygons.len()
    }

    /// Whether no polygons have been accumulated.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Validates and merges every inserted polygon into a canonical region.
    pub fn build(self) -> Result<Region, ValidationError> {
        Region::from_polygons(self.polygons)
    }
}

impl Extend<Polygon> for RegionBuilder {
    fn extend<I: IntoIterator<Item = Polygon>>(&mut self, iter: I) {
        self.polygons.extend(iter);
    }
}

impl FromIterator<Polygon> for RegionBuilder {
    fn from_iter<T: IntoIterator<Item = Polygon>>(iter: T) -> Self {
        Self {
            polygons: iter.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::boolean::FillRule;
    use crate::geometry::{Scalar, SegmentRelation, COORD_MAX};

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    fn square(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Contour {
        Contour(vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)])
    }

    fn square_polygon(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
        square(x0, y0, x1, y1).into()
    }

    fn reversed(contour: &Contour) -> Contour {
        let mut contour = contour.clone();
        contour.0.reverse();
        contour
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    fn assert_canonical(region: &Region) {
        for polygon in region.iter() {
            assert_eq!(polygon.normalized().as_ref(), Some(polygon));
            let outer = Polygon::from(polygon.outer.clone());
            assert!(outer.is_valid(), "{polygon:?}");
            for hole in &polygon.holes {
                assert!(Polygon::from(hole.clone()).is_valid(), "{polygon:?}");
                for point in hole.iter() {
                    assert_ne!(
                        outer.point_in_polygon(*point),
                        PointLocation::Outside,
                        "{polygon:?}"
                    );
                }
                for edge_outer in polygon.outer.edges() {
                    for edge_hole in hole.edges() {
                        assert!(matches!(
                            edge_outer.segments_relation(edge_hole),
                            SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                        ));
                    }
                }
            }
            for (index, hole) in polygon.holes.iter().enumerate() {
                let hole_polygon = Polygon::from(hole.clone());
                for other in &polygon.holes[index + 1..] {
                    for point in other.iter() {
                        assert_ne!(hole_polygon.point_in_polygon(*point), PointLocation::Inside);
                    }
                    for edge_a in hole.edges() {
                        for edge_b in other.edges() {
                            assert!(matches!(
                                edge_a.segments_relation(edge_b),
                                SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                            ));
                        }
                    }
                }
            }
            let mut holes = polygon.holes.clone();
            holes.sort_by(compare_contours);
            assert_eq!(polygon.holes, holes);
        }
        for pair in region.components().windows(2) {
            assert_eq!(compare_polygons(&pair[0], &pair[1]), Ordering::Less);
        }
        for (index, a) in region.iter().enumerate() {
            for b in &region.components()[index + 1..] {
                for point in a.contours().flat_map(|contour| contour.iter()) {
                    assert_ne!(b.point_in_polygon(*point), PointLocation::Inside);
                }
                for point in b.contours().flat_map(|contour| contour.iter()) {
                    assert_ne!(a.point_in_polygon(*point), PointLocation::Inside);
                }
                for edge_a in a.contours().flat_map(Contour::edges) {
                    for edge_b in b.contours().flat_map(Contour::edges) {
                        let relation = edge_a.segments_relation(edge_b);
                        assert!(
                            matches!(
                                relation,
                                SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                            ),
                            "components overlap or share an edge: {relation:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn from_walks_canonicalizes_and_answers_queries() {
        let left = square(0, 0, 10, 10);
        let right = square(20, 0, 30, 10);
        let first = Region::from_walks(&[left.clone(), right.clone()], FillRule::NonZero).unwrap();
        let second = Region::from_walks(&[right, left], FillRule::NonZero).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 2);
        assert!(!first.is_empty());
        assert_eq!(
            first.components()[0].bounding_box(),
            Bbox {
                min: v(0, 0),
                max: v(10, 10)
            }
        );
        assert_eq!(first.area(), 200.0);
        assert_eq!(first.perimeter(), 80.0);
        assert_eq!(
            first.bounding_box(),
            Bbox {
                min: v(0, 0),
                max: v(30, 10)
            }
        );
        assert_eq!(first.point_in_region(v(5, 5)), PointLocation::Inside);
        assert_eq!(first.point_in_region(v(10, 5)), PointLocation::Boundary);
        assert_eq!(first.point_in_region(v(15, 5)), PointLocation::Outside);
        assert!(first.contains(v(10, 5)));
        assert!(!first.contains(v(15, 5)));
        assert_canonical(&first);

        let polygons = first.clone().into_polygons();
        assert_eq!(polygons.len(), 2);
        assert_eq!(Region::try_from(polygons).unwrap(), first);
        assert_eq!(first.iter().count(), 2);
        assert_eq!((&first).into_iter().count(), 2);
        assert_eq!(first.into_iter().count(), 2);
        assert!(Region::empty().is_empty());
        assert_eq!(Region::empty().bounding_box(), Bbox::EMPTY);
    }

    #[test]
    fn walks_use_the_requested_fill_rule_and_winding() {
        let left = square(0, 0, 4, 4);
        let right = square(2, 0, 6, 4);
        let union = Region::from_walks(&[left.clone(), right.clone()], FillRule::NonZero).unwrap();
        let even_odd = Region::from_walks(&[left, right], FillRule::EvenOdd).unwrap();
        assert_eq!(union.len(), 1);
        assert_close(union.area(), 24.0);
        assert_eq!(even_odd.len(), 2);
        assert_close(even_odd.area(), 16.0);
        assert_eq!(even_odd.point_in_region(v(3, 2)), PointLocation::Outside);
        assert_eq!(even_odd.point_in_region(v(1, 2)), PointLocation::Inside);
        assert_canonical(&union);
        assert_canonical(&even_odd);

        let bow_tie = Contour(vec![v(0, 0), v(4, 4), v(0, 4), v(4, 0)]);
        let resolved = Region::from_walks(&[bow_tie], FillRule::EvenOdd).unwrap();
        assert_close(resolved.area(), 8.0);
        assert_eq!(resolved.point_in_region(v(2, 3)), PointLocation::Inside);
        assert_eq!(resolved.point_in_region(v(2, 1)), PointLocation::Inside);
        assert_canonical(&resolved);

        let counter_clockwise = square(0, 0, 10, 10);
        let clockwise = reversed(&counter_clockwise);
        let positives =
            Region::from_walks(std::slice::from_ref(&counter_clockwise), FillRule::Positive)
                .unwrap();
        let negatives = Region::from_walks(&[counter_clockwise], FillRule::Negative).unwrap();
        let positive_clockwise =
            Region::from_walks(std::slice::from_ref(&clockwise), FillRule::Positive).unwrap();
        let negative_clockwise = Region::from_walks(&[clockwise], FillRule::Negative).unwrap();
        assert_close(positives.area(), 100.0);
        assert!(negatives.is_empty());
        assert!(positive_clockwise.is_empty());
        assert_close(negative_clockwise.area(), 100.0);
    }

    #[test]
    fn winding_creates_holes_and_holes_are_sorted() {
        let outer = square(0, 0, 20, 20);
        let first_hole = reversed(&square(2, 2, 6, 6));
        let second_hole = reversed(&square(10, 10, 16, 16));
        let a = Region::from_walks(
            &[outer.clone(), first_hole.clone(), second_hole.clone()],
            FillRule::NonZero,
        )
        .unwrap();
        let b = Region::from_walks(&[outer, second_hole, first_hole], FillRule::NonZero).unwrap();

        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
        assert_eq!(a.components()[0].holes.len(), 2);
        assert_close(a.area(), 400.0 - 16.0 - 36.0);
        assert_eq!(a.point_in_region(v(12, 12)), PointLocation::Outside);
        assert_eq!(a.point_in_region(v(10, 10)), PointLocation::Boundary);
        assert_canonical(&a);
    }

    #[test]
    fn from_polygons_validates_then_merges_canonically() {
        let overlapping =
            Region::from_polygons(vec![square_polygon(0, 0, 4, 4), square_polygon(2, 0, 6, 4)])
                .unwrap();
        assert_eq!(overlapping.len(), 1);
        assert_close(overlapping.area(), 24.0);
        assert_canonical(&overlapping);

        let edge_touching =
            Region::from_polygons(vec![square_polygon(0, 0, 4, 4), square_polygon(4, 0, 8, 4)])
                .unwrap();
        assert_eq!(edge_touching.len(), 1);
        assert_close(edge_touching.area(), 32.0);

        let point_touching =
            Region::from_polygons(vec![square_polygon(0, 0, 4, 4), square_polygon(4, 4, 8, 8)])
                .unwrap();
        assert_eq!(point_touching.len(), 2);
        assert_close(point_touching.area(), 32.0);
        assert_canonical(&point_touching);

        let clockwise =
            Region::from_polygons(vec![Polygon::from(reversed(&square(0, 0, 4, 4)))]).unwrap();
        assert_eq!(
            clockwise,
            Region::from_polygons(vec![square_polygon(0, 0, 4, 4)]).unwrap()
        );
        assert_eq!(
            clockwise.components()[0].outer.orientation(),
            crate::geometry::Orientation::CounterClockwise
        );
    }

    #[test]
    fn invalid_polygons_and_bad_coordinates_are_errors() {
        let bow_tie = self_intersecting();
        assert!(matches!(
            Region::from_polygons(vec![bow_tie.clone()]),
            Err(ValidationError::SelfIntersection { .. })
        ));
        assert!(matches!(
            Region::from_polygons(vec![Polygon::from(Contour(vec![v(0, 0), v(1, 0)]))]),
            Err(ValidationError::DegenerateContour { .. })
        ));

        let outside = Contour(vec![v(COORD_MAX + 1, 0), v(0, 0), v(0, 1)]);
        assert_eq!(
            Region::from_walks(&[outside], FillRule::NonZero).unwrap_err(),
            ValidationError::CoordinateOutOfRange {
                point: v(COORD_MAX + 1, 0)
            }
        );
        assert_eq!(
            Region::from_polygons(vec![Polygon::from(Contour(vec![
                v(COORD_MAX + 1, 0),
                v(0, 0),
                v(0, 1)
            ]))])
            .unwrap_err(),
            ValidationError::CoordinateOutOfRange {
                point: v(COORD_MAX + 1, 0)
            }
        );
    }

    #[test]
    fn degenerate_and_empty_walks_produce_an_empty_region() {
        let none = Region::from_walks(&[], FillRule::NonZero).unwrap();
        let short = Region::from_walks(
            &[
                Contour::default(),
                Contour(vec![v(0, 0), v(1, 1)]),
                Contour(vec![v(2, 2); 3]),
                Contour(vec![v(0, 0), v(1, 0), v(2, 0)]),
            ],
            FillRule::EvenOdd,
        )
        .unwrap();
        assert!(none.is_empty());
        assert_eq!(none, short);
        assert_eq!(none.area(), 0.0);
        assert_eq!(none.point_in_region(v(0, 0)), PointLocation::Outside);
    }

    #[test]
    fn builder_accumulates_and_merges_in_one_batch() {
        let a = square_polygon(0, 0, 4, 4);
        let b = square_polygon(2, 0, 6, 4);
        let c = square_polygon(20, 0, 24, 4);
        let mut builder = RegionBuilder::with_capacity(3);
        assert!(builder.is_empty());
        builder.insert(a.clone()).insert(b.clone());
        builder.extend([c.clone()]);
        assert_eq!(builder.len(), 3);
        let built = builder.build().unwrap();
        let expected = Region::from_polygons(vec![a, b, c]).unwrap();
        assert_eq!(built, expected);
        assert_eq!(built.len(), 2);
        assert_close(built.area(), 40.0);
        assert_canonical(&built);

        assert!(RegionBuilder::new().build().unwrap().is_empty());
        let collected: RegionBuilder = built.components().iter().cloned().collect();
        assert_eq!(collected.build().unwrap(), built);
        let collected: RegionBuilder = built.components().iter().cloned().collect();
        assert_eq!(collected.len(), 2);
        assert!(RegionBuilder::new().is_empty());
    }

    #[test]
    fn builder_reports_invalid_input_at_build_time() {
        let bow_tie = self_intersecting();
        let mut builder = RegionBuilder::new();
        builder.insert(bow_tie);
        assert!(matches!(
            builder.build(),
            Err(ValidationError::SelfIntersection { .. })
        ));
    }

    fn self_intersecting() -> Polygon {
        Polygon::from(Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(2, 0), v(0, 4)]))
    }

    #[test]
    fn merged_components_stay_valid_when_they_pinch_at_a_vertex() {
        let notched = Polygon::from(Contour(vec![
            v(0, 0),
            v(7, 0),
            v(7, 2),
            v(5, 2),
            v(5, 1),
            v(4, 1),
            v(4, 2),
            v(0, 2),
        ]));
        let cover = Polygon::from(Contour(vec![v(2, 2), v(5, 2), v(5, 5), v(2, 5)]));
        assert!(notched.is_valid());
        assert!(cover.is_valid());

        let region = Region::from_polygons(vec![notched, cover]).unwrap();
        assert_canonical(&region);
    }

    #[test]
    fn walk_fills_stay_valid_when_a_hole_touches_an_outer_boundary() {
        let touching = Contour(vec![v(5, 0), v(4, 4), v(6, 4)]);
        let touching_region =
            Region::from_walks(&[square(0, 0, 10, 10), touching], FillRule::NonZero).unwrap();
        let first = Contour(vec![v(2, 2), v(2, 9), v(9, 9), v(9, 2)]);
        let second = Contour(vec![v(9, 9), v(9, 16), v(16, 16), v(16, 9)]);
        let holes_region =
            Region::from_walks(&[square(0, 0, 10, 10), first, second], FillRule::NonZero).unwrap();
        assert_canonical(&touching_region);
        assert_canonical(&holes_region);
    }
}
