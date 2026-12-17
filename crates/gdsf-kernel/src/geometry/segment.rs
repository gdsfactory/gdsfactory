//! Exact relations between two integer segments.

use super::predicates::{orient2d, point_on_segment, Orientation};
use super::{Edge, Vec2};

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

/// Classifies the intersection of two closed segments.
///
/// The result is exact for coordinates inside the kernel's contract. Degenerate
/// segments (a zero-length edge) are treated as points and are classified as
/// [`SegmentRelation::Touch`] when that point lies on the other segment.
#[must_use]
pub fn segments_relation(a: Edge, b: Edge) -> SegmentRelation {
    if a.start == a.end {
        return if point_on_segment(a.start, b) {
            SegmentRelation::Touch(a.start)
        } else {
            SegmentRelation::Disjoint
        };
    }
    if b.start == b.end {
        return if point_on_segment(b.start, a) {
            SegmentRelation::Touch(b.start)
        } else {
            SegmentRelation::Disjoint
        };
    }

    let o1 = orient2d(a.start, a.end, b.start);
    let o2 = orient2d(a.start, a.end, b.end);
    let o3 = orient2d(b.start, b.end, a.start);
    let o4 = orient2d(b.start, b.end, a.end);

    if o1 == Orientation::Collinear
        && o2 == Orientation::Collinear
        && o3 == Orientation::Collinear
        && o4 == Orientation::Collinear
    {
        return collinear_relation(a, b);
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
        if point_on_segment(point, b) {
            return SegmentRelation::Touch(point);
        }
    }
    for point in [b.start, b.end] {
        if point_on_segment(point, a) {
            return SegmentRelation::Touch(point);
        }
    }
    SegmentRelation::Disjoint
}

fn collinear_relation(a: Edge, b: Edge) -> SegmentRelation {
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
