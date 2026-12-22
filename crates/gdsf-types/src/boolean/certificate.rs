//! Exact grid check for lossless projection and fracture.
//!
//! For every supporting line, record where the directed edge multiplicity
//! changes. A line is identified by a primitive direction and a point on it:
//! at a given vertex only the direction is needed. Subdividing an edge adds
//! two opposite events at the cut; retraced bridges and internal seams cancel
//! as well. Equal event maps therefore imply equal winding everywhere off the
//! boundary, without a second floating-point overlay or an area tolerance.

use super::{Contours, Ring};
use std::collections::HashMap;

type Point = [i32; 2];
type Events = HashMap<(Point, [i64; 2]), i64>;

fn accumulate(events: &mut Events, points: &[Point], weight: i64) {
    let contour = crate::Contour {
        xy: points.as_flattened(),
        exact: None,
    };
    let sign = if contour.twice_area() < 0 {
        -weight
    } else {
        weight
    };
    for (&a, &b) in points.iter().zip(points.iter().cycle().skip(1)) {
        if a == b {
            continue;
        }
        let dx = i64::from(b[0]) - i64::from(a[0]);
        let dy = i64::from(b[1]) - i64::from(a[1]);
        let (mut u, mut v) = (dx.abs(), dy.abs());
        while v != 0 {
            (u, v) = (v, u % v)
        }
        if a > b {
            u = -u
        }
        let direction = [dx / u, dy / u];
        *events.entry((a, direction)).or_default() += sign;
        *events.entry((b, direction)).or_default() -= sign;
    }
}

pub(crate) fn preserves(g: &Contours, pieces: &[Ring]) -> bool {
    let mut events = Events::new();
    accumulate(&mut events, g.exterior().points(), 1);
    for hole in g.holes() {
        accumulate(&mut events, hole.points(), -1)
    }
    for piece in pieces {
        accumulate(&mut events, piece, -1)
    }
    events.values().all(|&n| n == 0)
}

/// Whether two regions have the same winding everywhere off their boundaries.
pub(super) fn same_region(a: &Contours, b: &[Contours]) -> bool {
    let mut events = Events::new();
    for (g, weight) in std::iter::once((a, 1)).chain(b.iter().map(|g| (g, -1))) {
        accumulate(&mut events, g.exterior().points(), weight);
        for hole in g.holes() {
            accumulate(&mut events, hole.points(), -weight)
        }
    }
    events.values().all(|&n| n == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_reversed_and_subdivided_edges_but_not_an_equal_area_shift() {
        let g = Contours::from(vec![0, 0, 6, 0, 6, 4, 0, 4, 0, 0]);
        let mut pieces = vec![
            vec![[0, 0], [2, 0], [2, 4], [0, 4]],
            vec![[2, 0], [2, 4], [6, 4], [6, 0]],
        ];
        assert!(preserves(&g, &pieces));
        for point in &mut pieces[1] {
            point[0] += 1
        }
        assert!(!preserves(&g, &pieces));
    }
}
