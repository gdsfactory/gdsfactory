//! Directed straight-line segments and their exact intersection relations.

use super::predicates::Orientation;
use super::{Bbox, Scalar, Vec2, COORD_MAX, COORD_MIN};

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

    /// Returns the edge translated by `(dx, dy)`, or `None` if either endpoint
    /// overflows `Scalar` or leaves the kernel's arithmetic contract
    /// (`COORD_MIN..=COORD_MAX`).
    pub fn moved(self, dx: Scalar, dy: Scalar) -> Option<Self> {
        Some(Self::new(
            self.start.checked_moved(dx, dy)?,
            self.end.checked_moved(dx, dy)?,
        ))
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

    /// Whether the two closed segments share at least one point.
    ///
    /// Uses exact integer predicates (`segments_relation`), so a degenerate
    /// (zero-length) edge intersects another segment only when its point lies
    /// mathematically on that segment.
    pub fn intersects(self, other: Edge) -> bool {
        self.segments_relation(other) != SegmentRelation::Disjoint
    }

    /// The collinear positive-length overlap in increasing lexicographic
    /// endpoint order, or `None` when the segments do not overlap along a
    /// positive-length interval.
    pub fn overlap(self, other: Edge) -> Option<Edge> {
        match self.segments_relation(other) {
            SegmentRelation::Overlap(edge) => Some(edge),
            _ => None,
        }
    }

    /// The intersection point of two segments, or `None` if they are disjoint.
    ///
    /// - Single-point touches return the exact shared point.
    /// - Collinear positive-length overlaps return the minimum-x (horizontal)
    ///   or minimum-y (vertical) overlap endpoint, and for non-axis-aligned
    ///   overlaps check `other`'s endpoints on `self` then `self`'s endpoints
    ///   on `other`, matching KLayout's endpoint choice.
    /// - Interior crossings are evaluated with exact widened integer arithmetic
    ///   (256-bit numerator over 128-bit denominator) across the full
    ///   `COORD_MIN..=COORD_MAX` contract and rounded to the nearest integer
    ///   with half-way ties rounded down (toward negative infinity).
    pub fn intersection_point(self, other: Edge) -> Option<Vec2> {
        match self.segments_relation(other) {
            SegmentRelation::Disjoint => None,
            SegmentRelation::Touch(point) => Some(point),
            SegmentRelation::Overlap(edge) => Some(overlap_intersection_point(self, other, edge)),
            SegmentRelation::Cross => Some(crossing_point_round(self, other)),
        }
    }
}

fn clamp_coord(value: i128) -> Scalar {
    value.clamp(i128::from(COORD_MIN), i128::from(COORD_MAX)) as Scalar
}

fn overlap_intersection_point(first: Edge, second: Edge, overlap: Edge) -> Vec2 {
    if first.start.y == first.end.y || first.start.x == first.end.x {
        // Horizontal or vertical collinear overlap: `overlap.start` is the
        // minimum-x (horizontal) or minimum-y (vertical) overlap endpoint.
        return overlap.start;
    }
    // Non-axis-aligned collinear overlap: check `second`'s endpoints on `first`,
    // then `first`'s endpoints on `second`, matching KLayout.
    if second.start.point_on_segment(first) {
        second.start
    } else if second.end.point_on_segment(first) {
        second.end
    } else if first.start.point_on_segment(second) {
        first.start
    } else {
        first.end
    }
}

/// The interior crossing of two segments, rounded to the nearest integer with
/// ties rounded down (toward negative infinity) like KLayout.
///
/// The product `num * |delta|` can exceed `i128` for `i64` coordinates (up to
/// ~2^190 inside `COORD_MIN..=COORD_MAX`), so it is formed in 256 bits before
/// dividing by the 128-bit cross product.
fn crossing_point_round(first: Edge, second: Edge) -> Vec2 {
    let dx1 = i128::from(first.end.x) - i128::from(first.start.x);
    let dy1 = i128::from(first.end.y) - i128::from(first.start.y);
    let dx2 = i128::from(second.end.x) - i128::from(second.start.x);
    let dy2 = i128::from(second.end.y) - i128::from(second.start.y);
    let denom = dx1 * dy2 - dy1 * dx2;
    let qpx = i128::from(second.start.x) - i128::from(first.start.x);
    let qpy = i128::from(second.start.y) - i128::from(first.start.y);
    let num = qpx * dy2 - qpy * dx2;
    let (num, denom) = if denom < 0 {
        (-num, -denom)
    } else {
        (num, denom)
    };
    debug_assert!(num > 0 && num < denom);
    let divisor = denom as u128;
    let axis = |start: Scalar, delta: i128| -> Scalar {
        let magnitude = delta.unsigned_abs();
        let (high, low) = mul_u128(num as u128, magnitude);
        let (quotient, remainder) = div_u256_by_u128(high, low, divisor);
        let round_up = if delta < 0 {
            remainder >= divisor - remainder
        } else {
            remainder > divisor - remainder
        };
        let offset = if delta < 0 {
            -(quotient as i128) - i128::from(round_up)
        } else {
            quotient as i128 + i128::from(round_up)
        };
        clamp_coord(i128::from(start) + offset)
    };
    Vec2::new(axis(first.start.x, dx1), axis(first.start.y, dy1))
}

fn mul_u128(a: u128, b: u128) -> (u128, u128) {
    let mask = u128::from(u64::MAX);
    let (a_lo, a_hi) = (a & mask, a >> 64);
    let (b_lo, b_hi) = (b & mask, b >> 64);
    let low_low = a_lo * b_lo;
    let low_high = a_lo * b_hi;
    let high_low = a_hi * b_lo;
    let high_high = a_hi * b_hi;
    let mid = (low_low >> 64) + (low_high & mask) + (high_low & mask);
    let low = (low_low & mask) | (mid << 64);
    let high = high_high + (low_high >> 64) + (high_low >> 64) + (mid >> 64);
    (high, low)
}

fn div_u256_by_u128(high: u128, low: u128, divisor: u128) -> (u128, u128) {
    debug_assert!(divisor > 0);
    debug_assert!(high < divisor);
    let bits = 256 - high.leading_zeros() as usize;
    let mut remainder = 0_u128;
    let mut quotient = 0_u128;
    for bit in (0..bits).rev() {
        let value = if bit >= 128 {
            (high >> (bit - 128)) & 1
        } else {
            (low >> bit) & 1
        };
        let carry = remainder >> 127;
        remainder = (remainder << 1) | value;
        quotient <<= 1;
        if carry != 0 || remainder >= divisor {
            remainder = remainder.wrapping_sub(divisor);
            quotient |= 1;
        }
    }
    (quotient, remainder)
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

    #[test]
    fn edge_moved_enforces_contract_and_overflow() {
        let e = Edge::new(v(0, 0), v(10, -5));
        assert_eq!(e.moved(3, -4), Some(Edge::new(v(3, -4), v(13, -9))));

        let at_min = Edge::new(v(COORD_MIN, COORD_MIN), v(COORD_MIN + 1, COORD_MIN + 1));
        assert_eq!(
            at_min.moved(COORD_MAX - (COORD_MIN + 1), 0),
            Some(Edge::new(
                v(COORD_MAX - 1, COORD_MIN),
                v(COORD_MAX, COORD_MIN + 1)
            ))
        );
        assert_eq!(at_min.moved(-1, 0), None);
        assert_eq!(at_min.moved(0, -1), None);
        assert_eq!(at_min.moved(Scalar::MIN, 0), None);

        let at_max = Edge::new(v(COORD_MAX - 1, 0), v(COORD_MAX, COORD_MAX));
        assert_eq!(at_max.moved(1, 0), None);
        assert_eq!(at_max.moved(0, 1), None);
        assert_eq!(at_max.moved(Scalar::MAX, 0), None);
    }

    #[test]
    fn edge_intersects_overlap_and_intersection_point_for_overlaps_and_touches() {
        // Horizontal overlaps always return min-x overlap endpoint.
        let h_a = Edge::new(v(0, 0), v(4, 0));
        let h_b = Edge::new(v(2, 0), v(6, 0));
        assert!(h_a.intersects(h_b));
        assert_eq!(h_a.overlap(h_b), Some(Edge::new(v(2, 0), v(4, 0))));
        assert_eq!(h_a.intersection_point(h_b), Some(v(2, 0)));
        assert_eq!(
            h_a.reversed().intersection_point(h_b.reversed()),
            Some(v(2, 0))
        );
        assert_eq!(
            Edge::new(v(0, 0), v(10, 0)).intersection_point(Edge::new(v(4, 0), v(2, 0))),
            Some(v(2, 0))
        );

        // Vertical overlaps always return min-y overlap endpoint.
        let v_a = Edge::new(v(0, 4), v(0, 0));
        let v_b = Edge::new(v(0, 6), v(0, 2));
        assert_eq!(v_a.overlap(v_b), Some(Edge::new(v(0, 2), v(0, 4))));
        assert_eq!(v_a.intersection_point(v_b), Some(v(0, 2)));

        // Positive diagonal overlaps follow KLayout endpoint selection.
        let dp_a = Edge::new(v(0, 0), v(4, 4));
        let dp_b = Edge::new(v(2, 2), v(6, 6));
        assert_eq!(dp_a.overlap(dp_b), Some(Edge::new(v(2, 2), v(4, 4))));
        assert_eq!(dp_a.intersection_point(dp_b), Some(v(2, 2)));
        assert_eq!(dp_b.intersection_point(dp_a), Some(v(4, 4)));
        assert_eq!(
            dp_a.reversed().intersection_point(dp_b.reversed()),
            Some(v(2, 2))
        );
        assert_eq!(
            dp_b.reversed().intersection_point(dp_a.reversed()),
            Some(v(4, 4))
        );
        assert_eq!(
            Edge::new(v(0, 0), v(10, 10)).intersection_point(Edge::new(v(6, 6), v(2, 2))),
            Some(v(6, 6))
        );
        assert_eq!(
            Edge::new(v(6, 6), v(2, 2)).intersection_point(Edge::new(v(0, 0), v(10, 10))),
            Some(v(6, 6))
        );

        // Anti-diagonal overlaps.
        let dn_a = Edge::new(v(0, 6), v(4, 2));
        let dn_b = Edge::new(v(2, 4), v(6, 0));
        assert_eq!(dn_a.overlap(dn_b), Some(Edge::new(v(2, 4), v(4, 2))));
        assert_eq!(dn_a.intersection_point(dn_b), Some(v(2, 4)));
        assert_eq!(dn_b.intersection_point(dn_a), Some(v(4, 2)));
        assert_eq!(
            Edge::new(v(0, 10), v(10, 0)).intersection_point(Edge::new(v(6, 4), v(2, 8))),
            Some(v(6, 4))
        );

        // Touching and degenerate edges (exact collinearity).
        let touch_a = Edge::new(v(0, 0), v(2, 0));
        let touch_b = Edge::new(v(2, 0), v(4, 0));
        assert!(touch_a.intersects(touch_b));
        assert_eq!(touch_a.overlap(touch_b), None);
        assert_eq!(touch_a.intersection_point(touch_b), Some(v(2, 0)));

        let deg_on = Edge::new(v(1, 1), v(1, 1));
        assert!(deg_on.intersects(Edge::new(v(0, 0), v(2, 2))));
        assert_eq!(
            deg_on.intersection_point(Edge::new(v(0, 0), v(2, 2))),
            Some(v(1, 1))
        );
        // Near-miss degenerate edge: not mathematically collinear.
        let deg_near = Edge::new(v(1, 0), v(1, 0));
        assert!(!deg_near.intersects(Edge::new(v(0, 0), v(3, 1))));
        assert_eq!(
            deg_near.intersection_point(Edge::new(v(0, 0), v(3, 1))),
            None
        );
    }

    #[test]
    fn edge_intersection_point_rounding_and_tie_breaking() {
        // Exact half-way ties round down (toward -infinity) regardless of edge direction.
        for (a, b, expected) in [
            (
                Edge::new(v(0, 0), v(1, 1)),
                Edge::new(v(0, 1), v(1, 0)),
                v(0, 0),
            ),
            (
                Edge::new(v(1, 1), v(0, 0)),
                Edge::new(v(1, 0), v(0, 1)),
                v(0, 0),
            ),
            (
                Edge::new(v(0, 0), v(-1, -1)),
                Edge::new(v(0, -1), v(-1, 0)),
                v(-1, -1),
            ),
            (
                Edge::new(v(-1, -1), v(0, 0)),
                Edge::new(v(-1, 0), v(0, -1)),
                v(-1, -1),
            ),
            (
                Edge::new(v(0, 0), v(3, 1)),
                Edge::new(v(0, 1), v(3, 0)),
                v(1, 0),
            ),
            (
                Edge::new(v(0, 0), v(-3, -1)),
                Edge::new(v(0, -1), v(-3, 0)),
                v(-2, -1),
            ),
            (
                Edge::new(v(-6, -11), v(-15, -9)),
                Edge::new(v(-11, -6), v(-6, -20)),
                v(-9, -10),
            ),
        ] {
            assert_eq!(a.intersection_point(b), Some(expected));
        }
    }

    #[test]
    fn edge_intersection_point_at_coord_limits() {
        // Full-span crossing across COORD_MIN..=COORD_MAX:
        // Exact intersection is (-0.5, -0.5); ties round down to (-1, -1).
        // Under `--features 64bit`, `num * |dx|` is ~2^189, overflowing i128/u128.
        let diag1 = Edge::new(v(COORD_MIN, COORD_MIN), v(COORD_MAX, COORD_MAX));
        let diag2 = Edge::new(v(COORD_MIN, COORD_MAX), v(COORD_MAX, COORD_MIN));
        assert!(diag1.intersects(diag2));
        assert_eq!(diag1.intersection_point(diag2), Some(v(-1, -1)));
        assert_eq!(
            diag1.reversed().intersection_point(diag2.reversed()),
            Some(v(-1, -1))
        );

        // Non-tie full-span crossing:
        // Exact x = -0.25 + eps (rounds to 0), y = -0.75 - eps (rounds to -1).
        let skewed = Edge::new(v(COORD_MIN, COORD_MIN), v(COORD_MAX, COORD_MAX - 1));
        assert_eq!(skewed.intersection_point(diag2), Some(v(0, -1)));
        assert_eq!(
            skewed.reversed().intersection_point(diag2.reversed()),
            Some(v(0, -1))
        );

        // Crossings near the COORD_MAX and COORD_MIN corners.
        let near_max = Edge::new(v(COORD_MAX - 1, COORD_MAX), v(COORD_MAX, COORD_MAX - 1));
        assert_eq!(
            diag1.intersection_point(near_max),
            Some(v(COORD_MAX - 1, COORD_MAX - 1))
        );
        let near_min = Edge::new(v(COORD_MIN, COORD_MIN + 1), v(COORD_MIN + 1, COORD_MIN));
        assert_eq!(
            diag1.intersection_point(near_min),
            Some(v(COORD_MIN, COORD_MIN))
        );

        // Shallow full-span crossing (x = -0.5, y = 0.5 -> (-1, 0)).
        let shallow_a = Edge::new(v(COORD_MIN, 0), v(COORD_MAX, 1));
        let shallow_b = Edge::new(v(COORD_MIN, 1), v(COORD_MAX, 0));
        assert_eq!(shallow_a.intersection_point(shallow_b), Some(v(-1, 0)));
        assert_eq!(
            shallow_a
                .reversed()
                .intersection_point(shallow_b.reversed()),
            Some(v(-1, 0))
        );
    }

    #[test]
    fn wide_mul_and_div_handle_full_256_bit_operands() {
        // (2^128 - 1) * (2^128 - 1) = (2^128 - 2) * 2^128 + 1
        assert_eq!(mul_u128(u128::MAX, u128::MAX), (u128::MAX - 1, 1));

        // Round-trip: ((q * d + r) / d) == (q, r) with d > 2^127 (exercises carry bit).
        let divisor = (1_u128 << 127) + 12345;
        let quotient = (1_u128 << 100) + 987654321;
        let remainder = divisor - 1;
        let (mut hi, lo) = mul_u128(quotient, divisor);
        let (lo, carry) = lo.overflowing_add(remainder);
        hi += u128::from(carry);
        assert_eq!(div_u256_by_u128(hi, lo, divisor), (quotient, remainder));

        // High = 0 fast path.
        assert_eq!(div_u256_by_u128(0, 100, 7), (14, 2));
    }
}
