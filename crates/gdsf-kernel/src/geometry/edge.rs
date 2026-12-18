//! Directed straight-line segments and their exact intersection relations.

use super::predicates::Orientation;
use super::{Bbox, Vec2};

/// A directed segment from `start` to `end`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Edge {
    /// First endpoint.
    pub start: Vec2,
    /// Second endpoint.
    pub end: Vec2,
}

impl Edge {
    /// Creates a directed edge.
    pub const fn new(start: Vec2, end: Vec2) -> Self {
        Self { start, end }
    }

    /// The same segment with its endpoints swapped.
    pub const fn reversed(self) -> Self {
        Self::new(self.end, self.start)
    }

    /// The smallest box containing both endpoints.
    pub fn bounding_box(self) -> Bbox {
        Bbox::from_points([self.start, self.end])
    }

    /// The Euclidean length of the segment.
    pub fn length(self) -> f64 {
        let dx = (i128::from(self.end.x) - i128::from(self.start.x)) as f64;
        let dy = (i128::from(self.end.y) - i128::from(self.start.y)) as f64;
        dx.hypot(dy)
    }
}

impl From<[Vec2; 2]> for Edge {
    fn from(value: [Vec2; 2]) -> Self {
        Self::new(value[0], value[1])
    }
}

impl From<Edge> for [Vec2; 2] {
    fn from(value: Edge) -> Self {
        [value.start, value.end]
    }
}

/// How two segments meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SegmentRelation {
    /// The segments share no point.
    Disjoint,
    /// The segments share exactly one point: a common endpoint or a T-junction.
    Touch(Vec2),
    /// The segments cross at one point that is interior to both.
    ///
    /// The crossing point is not returned: it need not have integer coordinates.
    Cross,
    /// The segments are collinear and share a positive-length interval.
    ///
    /// The edge's endpoints are the ends of that interval in increasing
    /// lexicographic order.
    Overlap(Edge),
}

impl Edge {
    /// Classifies the intersection of two closed segments.
    ///
    /// The result is exact for coordinates inside the kernel's contract. Degenerate
    /// segments (a zero-length edge) are treated as points and are classified as
    /// [`SegmentRelation::Touch`] when that point lies on the other segment.
    pub fn segments_relation(self, other: Edge) -> SegmentRelation {
        let a = self;
        let b = other;
        if a.start == a.end {
            return if a.start.point_on_segment(b) {
                SegmentRelation::Touch(a.start)
            } else {
                SegmentRelation::Disjoint
            };
        }
        if b.start == b.end {
            return if b.start.point_on_segment(a) {
                SegmentRelation::Touch(b.start)
            } else {
                SegmentRelation::Disjoint
            };
        }

        let o1 = Orientation::orient2d(a.start, a.end, b.start);
        let o2 = Orientation::orient2d(a.start, a.end, b.end);
        let o3 = Orientation::orient2d(b.start, b.end, a.start);
        let o4 = Orientation::orient2d(b.start, b.end, a.end);

        if o1 == Orientation::Collinear
            && o2 == Orientation::Collinear
            && o3 == Orientation::Collinear
            && o4 == Orientation::Collinear
        {
            return a.collinear_relation(b);
        }

        if o1 != Orientation::Collinear
            && o2 != Orientation::Collinear
            && o3 != Orientation::Collinear
            && o4 != Orientation::Collinear
            && o1 != o2
            && o3 != o4
        {
            return SegmentRelation::Cross;
        }

        for point in [a.start, a.end] {
            if point.point_on_segment(b) {
                return SegmentRelation::Touch(point);
            }
        }
        for point in [b.start, b.end] {
            if point.point_on_segment(a) {
                return SegmentRelation::Touch(point);
            }
        }
        SegmentRelation::Disjoint
    }

    fn collinear_relation(self, other: Edge) -> SegmentRelation {
        let a = self;
        let b = other;
        let vertical = a.start.x == a.end.x && b.start.x == b.end.x;
        let key = |point: Vec2| if vertical { point.y } else { point.x };

        let (a_low, a_high) = if key(a.start) <= key(a.end) {
            (a.start, a.end)
        } else {
            (a.end, a.start)
        };
        let (b_low, b_high) = if key(b.start) <= key(b.end) {
            (b.start, b.end)
        } else {
            (b.end, b.start)
        };

        if key(a_high) < key(b_low) || key(b_high) < key(a_low) {
            return SegmentRelation::Disjoint;
        }

        let low = if key(a_low) >= key(b_low) {
            a_low
        } else {
            b_low
        };
        let high = if key(a_high) <= key(b_high) {
            a_high
        } else {
            b_high
        };

        if key(low) == key(high) {
            SegmentRelation::Touch(low)
        } else {
            SegmentRelation::Overlap(Edge::new(low, high))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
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
}
