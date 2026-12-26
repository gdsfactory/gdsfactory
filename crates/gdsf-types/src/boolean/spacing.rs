//! Local spacing repair on the merged region. A grow/shrink operation
//! rounds or cuts the ends of acute slots and can erase legal tips. Instead
//! fill the span of each facing pair that is actually too close.

use super::{grid, Op};
use crate::Contours;
use i_overlay::{
    i_float::{float::point::FloatPoint, int::point::IntPoint},
    i_shape::int::shape::IntShape,
};
use rstar::{
    primitives::{GeomWithData, Rectangle},
    RTree, AABB,
};

type Coord = FloatPoint<f64>;

#[derive(Clone, Copy)]
struct Line {
    start: Coord,
    end: Coord,
}
impl Line {
    fn new(start: Coord, end: Coord) -> Self {
        Self { start, end }
    }
    fn delta(self) -> Coord {
        self.end - self.start
    }
}

/// Fill opposing boundary spans less than `minimum` database units apart.
/// Check again on the output grid: a patch can introduce a new nearby edge.
/// Do not return a partial repair when a grid-scale violation persists.
///
/// Returns the input unchanged when it has no violation.
pub fn fix_spacing(polys: &[Contours], minimum: f64) -> Result<Vec<Contours>, &'static str> {
    if !minimum.is_finite() || minimum < 0.0 {
        return Err("min_space must be finite and non-negative");
    }
    let mut result = polys.to_vec();
    const MAX_PATCHES: usize = 16;
    for pass in 0..=MAX_PATCHES {
        // Merge into polygons with real interiors before looking for
        // edges. Material is on the left of every oriented contour.
        // Not `union_polygons`: it may settle a gap below one DBU as material.
        let region = grid::material(
            grid::union(&grid::operand(&result)),
            result.iter().flat_map(grid::runs),
        );
        let patches = gaps(&region, minimum);
        if patches.is_empty() {
            return Ok(result);
        }
        if pass == MAX_PATCHES {
            break;
        }
        // Snap to the database grid before the next check.
        let next = grid::material(
            grid::overlay(grid::operand(&region), patches, Op::Or),
            region.iter().flat_map(grid::runs),
        );
        if next == result {
            break;
        }
        result = next;
    }
    Err("fix_spacing could not resolve all facing gaps on the database grid")
}

fn gaps(region: &[Contours], minimum: f64) -> Vec<IntShape<i64>> {
    let edges: Vec<_> = region
        .iter()
        .flat_map(Contours::real_edges)
        .filter(|(a, b)| a != b)
        .map(|(a, b)| Line::new(a.map(f64::from).into(), b.map(f64::from).into()))
        .collect();
    let index = RTree::bulk_load(
        edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                GeomWithData::new(
                    Rectangle::from_corners(<[f64; 2]>::from(e.start), e.end.into()),
                    i,
                )
            })
            .collect(),
    );
    let mut patches = Vec::new();
    for (i, &a) in edges.iter().enumerate() {
        let lo = [
            a.start.x.min(a.end.x) - minimum,
            a.start.y.min(a.end.y) - minimum,
        ];
        let hi = [
            a.start.x.max(a.end.x) + minimum,
            a.start.y.max(a.end.y) + minimum,
        ];
        for nearby in index.locate_in_envelope_intersecting(AABB::from_corners(lo, hi)) {
            let b = edges[nearby.data];
            if nearby.data <= i || dot(a.delta(), b.delta()) >= 0. {
                continue;
            }
            let (Some(a), Some(b)) = (outside(a, b), outside(b, a)) else {
                continue;
            };
            // With parallel sides the common projection can be filled
            // squarely. A diagonal end cap here would create an acute
            // notch against a nearby step and propagate down a legal slot.
            if a.delta().cross_product(b.delta()) == 0. {
                let left = project(b.end, a);
                let right = project(b.start, a);
                if left < right {
                    let p = a.start + a.delta() * left;
                    let q = a.start + a.delta() * right;
                    let r = b.start + b.delta() * project(q, b);
                    let s = b.start + b.delta() * project(p, b);
                    // Measure against the original support line, not
                    // rounded projections. At exact spacing a projection
                    // error could otherwise fill the entire legal slot.
                    let v = b.start - a.start;
                    let area = a.delta().cross_product(v).abs();
                    if area < minimum * a.delta().length() {
                        patches.push(patch(p, q, r, s));
                    }
                    continue;
                }
            }
            if let (Some([p, q]), Some([r, s])) = (span(a, b, minimum), span(b, a, minimum)) {
                patches.push(patch(p, q, r, s));
            }
        }
    }
    patches
}

fn patch(p: Coord, q: Coord, r: Coord, s: Coord) -> IntShape<i64> {
    // Overlap the material below each contact by a fraction of a dbu.
    // Coincident sloping segments otherwise round independently in the
    // overlay and leave a narrow sliver after snapping the new vertices.
    let overlap = |u: Coord, v: Coord| {
        let d = v - u;
        (u + v) * 0.5 + Coord { x: -d.y, y: d.x } * (0.25 / d.x.hypot(d.y).max(1.0))
    };
    // Monotone chain on six fixed-point vertices. Keep the sub-grid
    // overlap through the union rather than rounding each patch first.
    let scaled = |v: f64| {
        (v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) * grid::UNIT as f64).round() as i64
    };
    let mut pts =
        [p, q, r, s, overlap(p, q), overlap(r, s)].map(|v| IntPoint::new(scaled(v.x), scaled(v.y)));
    pts.sort_unstable_by_key(|v| (v.x, v.y));
    let mut hull: Vec<IntPoint<i64>> = Vec::with_capacity(7);
    for _ in 0..2 {
        let start = hull.len();
        for v in pts {
            while hull.len() >= start + 2 {
                let a = hull[hull.len() - 2];
                let b = hull[hull.len() - 1];
                if i128::from(b.x - a.x) * i128::from(v.y - a.y)
                    > i128::from(b.y - a.y) * i128::from(v.x - a.x)
                {
                    break;
                }
                hull.pop();
            }
            hull.push(v);
        }
        hull.pop();
        pts.reverse();
    }
    vec![hull]
}

fn dot(a: Coord, b: Coord) -> f64 {
    a.x * b.x + a.y * b.y
}

/// Only the part of a that faces the empty half-plane of b is relevant.
/// This excludes a narrow *solid*, even when its sides are antiparallel.
fn outside(a: Line, b: Line) -> Option<Line> {
    let normal = Coord {
        x: b.delta().y,
        y: -b.delta().x,
    };
    let start = dot(a.start - b.start, normal);
    let end = dot(a.end - b.start, normal);
    if start.max(end) <= 0.0 {
        return None;
    }
    if start.min(end) >= 0.0 {
        return Some(a);
    }
    let cut = a.start + a.delta() * (start / (start - end));
    Some(if start > 0.0 {
        Line::new(a.start, cut)
    } else {
        Line::new(cut, a.end)
    })
}

fn project(p: Coord, e: Line) -> f64 {
    (dot(p - e.start, e.delta()) / dot(e.delta(), e.delta())).clamp(0.0, 1.0)
}

/// Intersection of a segment with the open capsule around the other.
/// Squared distance is convex along a. The contours do not cross, so a
/// minimum is attained at an endpoint or the projection of one.
fn span(a: Line, b: Line, minimum: f64) -> Option<[Coord; 2]> {
    let point = |t| a.start + a.delta() * t;
    let distance2 = |t| {
        let p = point(t);
        let v = (p - b.start) - b.delta() * project(p, b);
        dot(v, v)
    };
    let inside = [0.0, 1.0, project(b.start, a), project(b.end, a)]
        .into_iter()
        .find(|&t| distance2(t) < minimum * minimum)?;
    let limit = |mut far| {
        // Allow one dbu of runout for snapping the new join, but never
        // widen the test for whether there is a violation in the first place.
        let limit2 = (minimum + 1.0).powi(2);
        if distance2(far) >= limit2 {
            let mut near = inside;
            for _ in 0..40 {
                let mid = (near + far) / 2.0;
                if distance2(mid) < limit2 {
                    near = mid;
                } else {
                    far = mid;
                }
            }
        }
        point(far)
    };
    Some([limit(0.0), limit(1.0)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staggered_rectangles() {
        let rect =
            |x: i32, y: i32, u: i32, v: i32| Contours::from(vec![x, y, u, y, u, v, x, v, x, y]);
        let polys = vec![
            rect(0, 0, 5000, 1000),
            rect(0, 2100, 4000, 3500),
            rect(3000, 1700, 8000, 5000),
        ];
        let repaired = fix_spacing(&polys, 1000.).unwrap();
        assert_eq!(repaired.len(), 1);
        assert_eq!(repaired[0].hole_count(), 0);
        let mut points = repaired[0].exterior().points().to_vec();
        if points.first() == points.last() {
            points.pop();
        }
        let start = points.iter().position(|p| *p == [0, 1000]).unwrap();
        points.rotate_left(start);
        assert_eq!(
            points,
            vec![
                [0, 1000],
                [0, 0],
                [5000, 0],
                [5000, 1700],
                [8000, 1700],
                [8000, 5000],
                [3000, 5000],
                [3000, 3500],
                [0, 3500],
                [0, 2100],
                [3000, 2100],
                [3000, 1000]
            ]
        );
    }
}
