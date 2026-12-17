//! A rational cut can be slightly above half a DBU but land *on*
//! half in fixed point. Only then do we need the original segments.
//! Keep the index lazy: rectilinear layouts never build one.
use super::UNIT;
use rstar::{primitives::Line, RTree, AABB};

type Point = [i128; 2];
type Edge = Line<Point>;

pub(super) fn index<'a>(runs: impl Iterator<Item = &'a [[i32; 2]]>) -> RTree<Edge> {
    RTree::bulk_load(
        runs.flat_map(|r| r.iter().zip(r.iter().cycle().skip(1)))
            .filter(|(a, b)| a != b)
            .map(|(a, b)| Edge::new(a.map(i128::from), b.map(i128::from)))
            .collect(),
    )
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}
fn cross(a: Point, b: Point) -> i128 {
    a[0] * b[1] - a[1] * b[0]
}

/// Solve a+t*r = b+u*s using original DBU endpoints. Differences
/// need 33 signed bits, determinants at most 66, and multiplying by
/// a coordinate difference still leaves ample headroom in i128.
fn intersection(a: &Edge, b: &Edge, p: [i64; 2]) -> Option<[i32; 2]> {
    let r = sub(a.to, a.from);
    let s = sub(b.to, b.from);
    let d = sub(b.from, a.from);
    let det = cross(r, s);
    let den = det.abs();
    let t = cross(d, s) * det.signum();
    let u = cross(d, r) * det.signum();
    if den == 0 || !(0..=den).contains(&t) || !(0..=den).contains(&u) {
        return None;
    }
    let mut rounded = [0; 2];
    for i in 0..2 {
        let num = r[i] * t;
        let base = a.from[i] + num.div_euclid(den);
        let frac = num.rem_euclid(den);
        // Match the same fixed-point vertex, not just a nearby crossing
        // in the same DBU. Split off the whole part before rescaling.
        let unit = i128::from(UNIT);
        let delta = i128::from(p[i]) - base * unit;
        if !(0..=unit).contains(&delta) || (delta * den - frac * unit).abs() * 2 > den {
            return None;
        }
        rounded[i] = i32::try_from(base + i128::from(2 * frac > den)).ok()?;
    }
    Some(rounded)
}

pub(super) fn refine(tree: &RTree<Edge>, p: [i64; 2]) -> Option<[i32; 2]> {
    let lo = p.map(|x| i128::from(x.div_euclid(UNIT)));
    let hi = p.map(|x| i128::from(-(-x).div_euclid(UNIT)));
    let edges: Vec<_> = tree
        .locate_in_envelope_intersecting(AABB::from_corners(lo, hi))
        .collect();
    let mut result = None;
    for (i, a) in edges.iter().enumerate() {
        for b in &edges[..i] {
            if let Some(q) = intersection(a, b, p) {
                // If distinct crossings coalesced, the overlay has only
                // one vertex. Keep its lower tie rather than pick an edge
                // based on traversal order.
                if result.is_some_and(|old| old != q) {
                    return None;
                }
                result = Some(q);
            }
        }
    }
    result
}
