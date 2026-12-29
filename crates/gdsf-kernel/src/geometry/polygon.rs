//! Polygons as one outer contour with zero or more holes.

use core::fmt;

use super::edge::SegmentRelation;
use super::index::BoxTree;
use super::predicates::Orientation;
use super::{in_range, Bbox, Contour, Edge, Scalar, Vec2, COORD_MAX, COORD_MIN};

/// Where a point lies relative to a polygon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointLocation {
    /// Strictly inside the polygon.
    Inside,
    /// Strictly outside the polygon, including inside a hole.
    Outside,
    /// On a boundary edge or vertex.
    Boundary,
}

/// A polygon: an outer boundary and any number of hole boundaries.
///
/// Holes are represented explicitly rather than by winding: [`Polygon::normalized`]
/// makes the outer contour counter-clockwise and every hole clockwise.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Polygon {
    /// The outer boundary.
    pub outer: Contour,
    /// Boundaries excluded from the polygon's interior.
    pub holes: Vec<Contour>,
}

impl Polygon {
    /// Builds a polygon from its outer contour and holes.
    pub fn new(outer: Contour, holes: Vec<Contour>) -> Self {
        Self { outer, holes }
    }

    /// Iterates the outer contour followed by every hole.
    pub fn contours(&self) -> impl Iterator<Item = &Contour> + '_ {
        core::iter::once(&self.outer).chain(self.holes.iter())
    }

    /// Twice the signed area of the polygon, holes subtracted.
    ///
    /// The sign follows the outer contour: a counter-clockwise outer contour
    /// gives a positive result. Hole magnitudes are subtracted regardless of
    /// the stored hole direction.
    pub fn signed_area2(&self) -> i128 {
        let outer = self.outer.signed_area2();
        let holes: i128 = self
            .holes
            .iter()
            .map(|hole| hole.signed_area2().unsigned_abs() as i128)
            .sum();
        if outer < 0 {
            outer + holes
        } else {
            outer - holes
        }
    }

    /// The unsigned area as an `f64`.
    pub fn area(&self) -> f64 {
        (self.signed_area2().unsigned_abs() as f64) / 2.0
    }

    /// The Euclidean boundary length of the outer contour and all holes.
    pub fn perimeter(&self) -> f64 {
        self.contours().map(Contour::perimeter).sum()
    }

    /// The smallest box containing every vertex of the polygon and its holes.
    pub fn bounding_box(&self) -> Bbox {
        self.contours()
            .flat_map(|contour| contour.iter().copied())
            .collect()
    }

    /// Classifies `point` against this polygon.
    ///
    /// The outer contour and all holes are considered: a point inside a hole is
    /// [`PointLocation::Outside`], and a point on a hole boundary is
    /// [`PointLocation::Boundary`]. Boundary wins over inside or outside.
    pub fn point_in_polygon(&self, point: Vec2) -> PointLocation {
        match point_in_ring(&self.outer.0, point) {
            PointLocation::Inside => {}
            other => return other,
        }
        for hole in &self.holes {
            match point_in_ring(&hole.0, point) {
                PointLocation::Inside => return PointLocation::Outside,
                PointLocation::Boundary => return PointLocation::Boundary,
                PointLocation::Outside => {}
            }
        }
        PointLocation::Inside
    }

    /// Whether `point` is inside the polygon or on its boundary.
    pub fn contains(&self, point: Vec2) -> bool {
        self.point_in_polygon(point) != PointLocation::Outside
    }

    /// Whether the polygon is one axis-aligned rectangle without holes.
    pub fn is_box(&self) -> bool {
        if !self.holes.is_empty() {
            return false;
        }
        let Some(normalized) = self.normalized() else {
            return false;
        };
        if normalized.outer.len() != 4 {
            return false;
        }
        let rectilinear = normalized
            .outer
            .edges()
            .all(|edge| edge.start.x == edge.end.x || edge.start.y == edge.end.y);
        let bbox = normalized.bounding_box();
        let area2 = 2
            * (i128::from(bbox.max.0.x) - i128::from(bbox.min.0.x))
            * (i128::from(bbox.max.0.y) - i128::from(bbox.min.0.y));
        rectilinear && area2 == normalized.signed_area2().unsigned_abs() as i128
    }

    /// Returns a translated copy, or `None` if any vertex of the outer contour
    /// or any hole overflows `Scalar` or leaves the kernel's arithmetic
    /// contract (`COORD_MIN..=COORD_MAX`).
    pub fn moved(&self, dx: Scalar, dy: Scalar) -> Option<Self> {
        let outer = self.outer.moved(dx, dy)?;
        let holes = self
            .holes
            .iter()
            .map(|hole| hole.moved(dx, dy))
            .collect::<Option<Vec<_>>>()?;
        Some(Self::new(outer, holes))
    }
}

impl From<Contour> for Polygon {
    fn from(outer: Contour) -> Self {
        Self::new(outer, Vec::new())
    }
}

/// Classifies a point against one ring, using an exact winding-number walk.
pub(crate) fn point_in_ring(ring: &[Vec2], point: Vec2) -> PointLocation {
    let count = ring.len();
    if count < 3 {
        return PointLocation::Outside;
    }

    for i in 0..count {
        let edge = Edge::new(ring[i], ring[(i + 1) % count]);
        if point.point_on_segment(edge) {
            return PointLocation::Boundary;
        }
    }

    let mut winding = 0_i32;
    for i in 0..count {
        let a = ring[i];
        let b = ring[(i + 1) % count];
        let orientation = Orientation::orient2d(a, b, point);
        if a.y <= point.y {
            if b.y > point.y && orientation == Orientation::CounterClockwise {
                winding += 1;
            }
        } else if b.y <= point.y && orientation == Orientation::Clockwise {
            winding -= 1;
        }
    }
    if winding == 0 {
        PointLocation::Outside
    } else {
        PointLocation::Inside
    }
}

/// Why a polygon is not valid.
///
/// `contour` indices follow [`Polygon::contours`]: 0 is the outer contour and
/// `i + 1` is `holes[i]`. Hole indices are zero-based. Edge indices refer to
/// the canonical contour after duplicate and collinear vertices have been
/// removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValidationError {
    /// A vertex coordinate lies outside the kernel's arithmetic contract.
    CoordinateOutOfRange {
        /// The offending vertex.
        point: Vec2,
    },
    /// The contour has fewer than three distinct vertices or zero area.
    DegenerateContour {
        /// Index into [`Polygon::contours`].
        contour: usize,
    },
    /// Two non-adjacent edges of a contour meet, or adjacent edges overlap.
    SelfIntersection {
        /// Index into [`Polygon::contours`].
        contour: usize,
        /// First edge index.
        edge_a: usize,
        /// Second edge index.
        edge_b: usize,
    },
    /// A hole is not strictly inside the outer contour.
    HoleNotInsideOuter {
        /// Index into [`Polygon::holes`].
        hole: usize,
    },
    /// A hole boundary touches or crosses the outer contour.
    HoleIntersectsOuter {
        /// Index into [`Polygon::holes`].
        hole: usize,
    },
    /// Two hole boundaries touch or cross.
    HolesIntersect {
        /// Index into [`Polygon::holes`].
        first: usize,
        /// Index into [`Polygon::holes`].
        second: usize,
    },
    /// One hole contains another hole.
    HoleInsideHole {
        /// Index of the containing hole.
        outer: usize,
        /// Index of the contained hole.
        inner: usize,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOutOfRange { point } => write!(
                f,
                "coordinate ({}, {}) is outside the kernel's contract [{}, {}]",
                point.x, point.y, COORD_MIN, COORD_MAX
            ),
            Self::DegenerateContour { contour } => {
                write!(f, "contour {contour} is degenerate or zero-area")
            }
            Self::SelfIntersection {
                contour,
                edge_a,
                edge_b,
            } => write!(
                f,
                "contour {contour} intersects itself between edges {edge_a} and {edge_b}"
            ),
            Self::HoleNotInsideOuter { hole } => {
                write!(f, "hole {hole} is not strictly inside the outer contour")
            }
            Self::HoleIntersectsOuter { hole } => {
                write!(f, "hole {hole} intersects the outer contour")
            }
            Self::HolesIntersect { first, second } => {
                write!(f, "holes {first} and {second} intersect")
            }
            Self::HoleInsideHole { outer, inner } => {
                write!(f, "hole {inner} is inside hole {outer}")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Rings with fewer edges than this are checked pairwise, since building an
/// index costs more than it saves.
const INDEX_MIN_EDGES: usize = 32;

impl Polygon {
    /// Checks a polygon's coordinates, contours, self-intersections and holes.
    ///
    /// The check accepts repeated and collinear vertices (normalization removes
    /// them) and checks winding only where it matters for hole containment; the
    /// stored direction of a contour is not an error. Everything is evaluated
    /// after the same cleanup [`Contour::normalized`] performs.
    ///
    /// Candidate edge and hole pairs come from bounding-box indexes, so the
    /// pair search costs O((E + H) log (E + H) + K) for E edges, H holes and
    /// K pairs of overlapping boxes. Each hole also scans the outer contour
    /// once for point location, and a nesting check scans a ring's edges. The
    /// first error found is the same as in a pairwise check.
    pub fn validate(&self) -> Result<(), ValidationError> {
        self.validate_with(INDEX_MIN_EDGES)
    }

    fn validate_with(&self, index_min_edges: usize) -> Result<(), ValidationError> {
        for point in self.contours().flat_map(|c| c.iter().copied()) {
            if !in_range(point.x) || !in_range(point.y) {
                return Err(ValidationError::CoordinateOutOfRange { point });
            }
        }

        let outer = cleaned(&self.outer, 0)?;
        let mut holes = Vec::with_capacity(self.holes.len());
        for (index, hole) in self.holes.iter().enumerate() {
            holes.push(cleaned(hole, index + 1)?);
        }

        let outer_edges = RingEdges::new(&outer, index_min_edges);
        check_self_intersection(&outer, 0, outer_edges.tree.as_ref())?;
        let mut hole_edges = Vec::with_capacity(holes.len());
        for (index, hole) in holes.iter().enumerate() {
            let ring = RingEdges::new(hole, index_min_edges);
            check_self_intersection(hole, index + 1, ring.tree.as_ref())?;
            hole_edges.push(ring);
        }

        for (index, hole) in holes.iter().enumerate() {
            if outer_edges.intersects(hole) {
                return Err(ValidationError::HoleIntersectsOuter { hole: index });
            }
            if point_in_ring(&outer, hole[0]) != PointLocation::Inside {
                return Err(ValidationError::HoleNotInsideOuter { hole: index });
            }
        }

        // Rings whose boxes are disjoint cannot touch, and a point inside or
        // on a ring lies in its box, so only overlapping boxes need a look.
        let hole_tree = BoxTree::new(hole_edges.iter().map(|ring| ring.bbox));
        let mut candidates = Vec::new();
        for first in 0..holes.len() {
            candidates.clear();
            hole_tree.query(hole_edges[first].bbox, |id| {
                if id as usize > first {
                    candidates.push(id as usize);
                }
            });
            candidates.sort_unstable();
            for &second in &candidates {
                if hole_edges[first].intersects(&holes[second]) {
                    return Err(ValidationError::HolesIntersect { first, second });
                }
                if point_in_ring(&holes[second], holes[first][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: second,
                        inner: first,
                    });
                }
                if point_in_ring(&holes[first], holes[second][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: first,
                        inner: second,
                    });
                }
            }
        }

        Ok(())
    }

    /// Whether the polygon passes [`Polygon::validate`].
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

fn cleaned(contour: &Contour, contour_index: usize) -> Result<Vec<Vec2>, ValidationError> {
    contour
        .normalized()
        .map(|normalized| normalized.0)
        .ok_or(ValidationError::DegenerateContour {
            contour: contour_index,
        })
}

fn edge_boxes(ring: &[Vec2]) -> impl Iterator<Item = Bbox> + '_ {
    (0..ring.len()).map(|index| edge_at(ring, index).bounding_box())
}

fn check_self_intersection(
    ring: &[Vec2],
    contour: usize,
    tree: Option<&BoxTree>,
) -> Result<(), ValidationError> {
    let count = ring.len();
    let mut candidates = Vec::new();
    for first in 0..count {
        let a = edge_at(ring, first);
        candidates.clear();
        match tree {
            Some(tree) => {
                tree.query(a.bounding_box(), |id| {
                    if id as usize > first {
                        candidates.push(id as usize);
                    }
                });
                candidates.sort_unstable();
            }
            None => candidates.extend((first + 1)..count),
        }
        for &second in &candidates {
            let relation = a.segments_relation(edge_at(ring, second));
            if relation == SegmentRelation::Disjoint {
                continue;
            }
            let adjacent = second == first + 1 || (first == 0 && second == count - 1);
            if adjacent && matches!(relation, SegmentRelation::Touch(_)) {
                continue;
            }
            return Err(ValidationError::SelfIntersection {
                contour,
                edge_a: first,
                edge_b: second,
            });
        }
    }
    Ok(())
}

/// A ring with its box and, for long rings, an index of its edge boxes.
pub(crate) struct RingEdges<'a> {
    ring: &'a [Vec2],
    bbox: Bbox,
    tree: Option<BoxTree>,
}

impl<'a> RingEdges<'a> {
    pub(crate) fn for_contour(contour: &'a Contour) -> Self {
        Self::new(contour.points(), INDEX_MIN_EDGES)
    }

    pub(crate) fn contains_point(&self, point: Vec2) -> bool {
        if !self.bbox.contains(point) {
            return false;
        }
        let on_edge = |i| point.point_on_segment(edge_at(self.ring, i));
        match &self.tree {
            Some(tree) => tree.query_while(Bbox::from_points([point]), |id| on_edge(id as usize)),
            None => (0..self.ring.len()).any(on_edge),
        }
    }

    fn new(ring: &'a [Vec2], index_min_edges: usize) -> Self {
        Self {
            ring,
            bbox: Bbox::from_points(ring.iter().copied()),
            tree: (ring.len() >= index_min_edges).then(|| BoxTree::new(edge_boxes(ring))),
        }
    }

    /// Whether any edge of `other` is not disjoint from an edge of this ring.
    fn intersects(&self, other: &[Vec2]) -> bool {
        let other_box = Bbox::from_points(other.iter().copied());
        if !self.bbox.overlaps(&other_box) {
            return false;
        }
        for first in 0..other.len() {
            let edge = edge_at(other, first);
            let touches = |second: usize| {
                edge.segments_relation(edge_at(self.ring, second)) != SegmentRelation::Disjoint
            };
            match &self.tree {
                Some(tree) => {
                    if tree.query_while(edge.bounding_box(), |id| touches(id as usize)) {
                        return true;
                    }
                }
                None => {
                    if (0..self.ring.len()).any(touches) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

fn edge_at(ring: &[Vec2], index: usize) -> Edge {
    Edge::new(ring[index], ring[(index + 1) % ring.len()])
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

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn polygon_measures_are_hole_aware() {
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

        let hole_crossing =
            Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(8, 8, 12, 12)]);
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
        let out_of_range =
            Polygon::from(Contour(vec![out_of_range_point, v(0, 0), v(4, 0), v(4, 4)]));
        assert_eq!(
            out_of_range.validate(),
            Err(ValidationError::CoordinateOutOfRange {
                point: out_of_range_point
            })
        );
    }

    /// The straightforward pairwise validation, kept as the oracle.
    fn validate_pairwise(polygon: &Polygon) -> Result<(), ValidationError> {
        for point in polygon.contours().flat_map(|c| c.iter().copied()) {
            if !in_range(point.x) || !in_range(point.y) {
                return Err(ValidationError::CoordinateOutOfRange { point });
            }
        }
        let outer = cleaned(&polygon.outer, 0)?;
        let mut holes = Vec::new();
        for (index, hole) in polygon.holes.iter().enumerate() {
            holes.push(cleaned(hole, index + 1)?);
        }
        let intersect = |a: &[Vec2], b: &[Vec2]| {
            (0..a.len()).any(|i| {
                (0..b.len()).any(|j| {
                    edge_at(a, i).segments_relation(edge_at(b, j)) != SegmentRelation::Disjoint
                })
            })
        };
        let self_check = |ring: &[Vec2], contour: usize| {
            let count = ring.len();
            for first in 0..count {
                for second in (first + 1)..count {
                    let relation = edge_at(ring, first).segments_relation(edge_at(ring, second));
                    let adjacent = second == first + 1 || (first == 0 && second == count - 1);
                    if relation == SegmentRelation::Disjoint
                        || (adjacent && matches!(relation, SegmentRelation::Touch(_)))
                    {
                        continue;
                    }
                    return Err(ValidationError::SelfIntersection {
                        contour,
                        edge_a: first,
                        edge_b: second,
                    });
                }
            }
            Ok(())
        };
        self_check(&outer, 0)?;
        for (index, hole) in holes.iter().enumerate() {
            self_check(hole, index + 1)?;
        }
        for (index, hole) in holes.iter().enumerate() {
            if intersect(&outer, hole) {
                return Err(ValidationError::HoleIntersectsOuter { hole: index });
            }
            if point_in_ring(&outer, hole[0]) != PointLocation::Inside {
                return Err(ValidationError::HoleNotInsideOuter { hole: index });
            }
        }
        for first in 0..holes.len() {
            for second in (first + 1)..holes.len() {
                if intersect(&holes[first], &holes[second]) {
                    return Err(ValidationError::HolesIntersect { first, second });
                }
                if point_in_ring(&holes[second], holes[first][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: second,
                        inner: first,
                    });
                }
                if point_in_ring(&holes[first], holes[second][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: first,
                        inner: second,
                    });
                }
            }
        }
        Ok(())
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, modulus: u64) -> Scalar {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % modulus) as Scalar
        }
    }

    fn random_ring(rng: &mut Rng, grid: u64, max_points: u64) -> Contour {
        if rng.below(2) == 0 {
            let (x, y) = (rng.below(grid), rng.below(grid));
            return rect_contour(x, y, x + 1 + rng.below(grid), y + 1 + rng.below(grid));
        }
        let count = 3 + rng.below(max_points - 2) as usize;
        Contour(
            (0..count)
                .map(|_| v(rng.below(grid), rng.below(grid)))
                .collect(),
        )
    }

    /// A rectilinear comb: a long valid ring that tests can poke a defect into.
    fn comb(teeth: Scalar) -> Vec<Vec2> {
        let mut ring = vec![v(0, 0), v(teeth * 4, 0)];
        for tooth in (0..teeth).rev() {
            let x = tooth * 4;
            ring.extend([
                v(x + 4, 10),
                v(x + 3, 10),
                v(x + 3, 2),
                v(x + 1, 2),
                v(x + 1, 10),
            ]);
            if tooth == 0 {
                ring.push(v(0, 10));
            }
        }
        ring
    }

    #[test]
    fn indexed_validation_matches_the_pairwise_check_on_random_polygons() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut valid = 0;
        for _ in 0..30_000 {
            let outer = if rng.below(3) == 0 {
                random_ring(&mut rng, 8, 8)
            } else {
                rect_contour(0, 0, 8, 8)
            };
            let holes = (0..rng.below(6))
                .map(|_| random_ring(&mut rng, 8, 6))
                .collect();
            let polygon = Polygon::new(outer, holes);
            let expected = validate_pairwise(&polygon);
            valid += usize::from(expected.is_ok());
            assert_eq!(polygon.validate_with(0), expected, "{polygon:?}");
            assert_eq!(polygon.validate(), expected, "{polygon:?}");
        }
        assert!(valid > 100, "only {valid} valid polygons were generated");
    }

    #[test]
    fn indexed_validation_matches_the_pairwise_check_on_long_rings() {
        let base = comb(40);
        assert_eq!(Polygon::from(Contour(base.clone())).validate(), Ok(()));
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for _ in 0..300 {
            let mut ring = base.clone();
            let slot = rng.below(ring.len() as u64) as usize;
            ring[slot] = v(rng.below(165), rng.below(12));
            let holes = (0..rng.below(4))
                .map(|_| {
                    let (x, y) = (rng.below(160), rng.below(10));
                    rect_contour(x, y, x + 1 + rng.below(6), y + 1 + rng.below(6))
                })
                .collect();
            let polygon = Polygon::new(Contour(ring), holes);
            assert_eq!(
                polygon.validate(),
                validate_pairwise(&polygon),
                "{polygon:?}"
            );
        }
    }

    #[test]
    fn many_holes_are_valid() {
        let pitch = 10;
        let side = 80;
        let outer = rect_contour(0, 0, side * pitch, side * pitch);
        let holes = (0..side * side)
            .map(|i| {
                rect_contour(
                    i % side * pitch + 2,
                    i / side * pitch + 2,
                    i % side * pitch + 8,
                    i / side * pitch + 8,
                )
            })
            .collect();
        assert_eq!(Polygon::new(outer, holes).validate(), Ok(()));
    }

    #[test]
    fn is_box_accepts_rectangles_after_normalization() {
        assert!(rect(0, 0, 10, 10).is_box());
        let clockwise = Polygon::from(Contour(vec![v(0, 0), v(0, 10), v(10, 10), v(10, 0)]));
        assert!(clockwise.is_box());
        let messy = Polygon::from(Contour(vec![
            v(0, 0),
            v(5, 0),
            v(10, 0),
            v(10, 10),
            v(0, 10),
            v(0, 0),
        ]));
        assert!(messy.is_box());
    }

    #[test]
    fn is_box_rejects_holes_diagonals_and_degenerate_shapes() {
        let with_hole = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(2, 2, 4, 4)]);
        assert!(!with_hole.is_box());
        let diamond = Polygon::from(Contour(vec![v(0, 5), v(5, 0), v(10, 5), v(5, 10)]));
        assert!(!diamond.is_box());
        let triangle = Polygon::from(Contour(vec![v(0, 0), v(10, 0), v(0, 10)]));
        assert!(!triangle.is_box());
        assert!(!Polygon::default().is_box());
        let line = Polygon::from(Contour(vec![v(0, 0), v(10, 0)]));
        assert!(!line.is_box());
        let bowtie = Polygon::from(Contour(vec![v(0, 0), v(10, 10), v(10, 0), v(0, 10)]));
        assert!(!bowtie.is_box());
    }

    #[test]
    fn moved_translates_outer_and_holes_and_rejects_out_of_range() {
        let with_hole = Polygon::new(rect_contour(0, 0, 10, 10), vec![rect_contour(2, 2, 6, 6)]);
        assert_eq!(
            with_hole.moved(3, -4),
            Some(Polygon::new(
                rect_contour(3, -4, 13, 6),
                vec![rect_contour(5, -2, 9, 2)]
            ))
        );

        let at_min = rect(COORD_MIN, COORD_MIN, COORD_MIN + 10, COORD_MIN + 10);
        assert!(at_min.moved(COORD_MAX - (COORD_MIN + 10), 0).is_some());
        assert_eq!(at_min.moved(-1, 0), None);
        assert_eq!(at_min.moved(0, -1), None);
        assert_eq!(at_min.moved(Scalar::MIN, 0), None);

        let at_max = rect(COORD_MAX - 10, COORD_MAX - 10, COORD_MAX, COORD_MAX);
        assert_eq!(at_max.moved(1, 0), None);
        assert_eq!(at_max.moved(0, 1), None);
        assert_eq!(at_max.moved(Scalar::MAX, 0), None);

        let hole_near_max = Polygon::new(
            rect_contour(0, 0, 10, 10),
            vec![rect_contour(COORD_MAX - 2, 0, COORD_MAX, 2)],
        );
        assert_eq!(hole_near_max.moved(1, 0), None);
        assert_eq!(Polygon::default().moved(10, -10), Some(Polygon::default()));
    }
}
