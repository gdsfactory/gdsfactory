//! Fracturing a polygon too large for one GDS `XY` record.
//!
//! A GDS `XY` record holds at most [`PORTABLE_XY_POINTS_PER_RECORD`] points
//! that every reader takes (see that constant: the format allows more, a
//! signed-16-bit reader does not), and
//! GDSII has no standard way to carry one boundary across several records. A
//! boundary with more points is therefore written as several boundaries that
//! each fit (gdsfactory10#1070): the
//! ring is cut along a vertical or horizontal line, each side clipped to its
//! half-plane, and a side still too large is cut again.
//!
//! The clip is exact on the cut line: a vertex on the line goes to both sides,
//! an edge that crosses it is split at one point both sides share (the crossing
//! rounded to the database grid once, from the edge's endpoints in a fixed
//! order), and each side is closed along the line. So the pieces tile the
//! original region with no gap and no overlap, and every point keeps its
//! winding number: the covered area is the original's, within the half a
//! database unit a rounded crossing can move an edge.

use gdsii::PORTABLE_XY_POINTS_PER_RECORD;

/// A point in database units.
type Point = [i32; 2];

/// The clipped rings on the two sides of a cut, the `low` side first.
type Sides = (Option<Vec<Point>>, Option<Vec<Point>>);

/// How deep the cuts may nest before a ring is given up on (left whole, so the
/// writer reports it as too large). Each cut roughly halves a ring, so a ring
/// that fits a GDS file never comes near it.
const MAX_DEPTH: u32 = 48;

/// Splits an open ring (no closing point) into open rings that each have at
/// most `max_points` points once closed. A ring that already fits comes back
/// as the only piece. A pathological ring no cut makes smaller comes back whole.
#[must_use]
pub fn fracture(ring: &[Point], max_points: usize) -> Vec<Vec<Point>> {
    let limit = max_points.saturating_sub(1).max(3);
    let mut out = Vec::new();
    fracture_into(ring.to_vec(), limit, 0, &mut out);
    out
}

/// [`fracture`] at the portable record limit,
/// [`PORTABLE_XY_POINTS_PER_RECORD`].
#[must_use]
pub fn fracture_for_gds(ring: &[Point]) -> Vec<Vec<Point>> {
    fracture(ring, PORTABLE_XY_POINTS_PER_RECORD)
}

fn fracture_into(ring: Vec<Point>, limit: usize, depth: u32, out: &mut Vec<Vec<Point>>) {
    if ring.len() <= limit || depth >= MAX_DEPTH {
        out.push(ring);
        return;
    }
    let Some((low, high)) = best_cut(&ring) else {
        out.push(ring);
        return;
    };
    for side in [low, high].into_iter().flatten() {
        fracture_into(side, limit, depth + 1, out);
    }
}

/// The cut that leaves the smaller larger side: along either axis, at the
/// median vertex coordinate or a quartile. `None` when no cut makes both sides
/// smaller than the ring.
fn best_cut(ring: &[Point]) -> Option<Sides> {
    // finish_clip removes adjacent duplicates, including across the closing edge.
    // Only use input vertex counts as lower bounds when those counts survive.
    let can_prune = ring.first() != ring.last() && ring.windows(2).all(|pair| pair[0] != pair[1]);
    let mut best: Option<(usize, Sides)> = None;
    for axis in 0..2 {
        let mut coords: Vec<i32> = ring.iter().map(|point| point[axis]).collect();
        coords.sort_unstable();
        coords.dedup();
        if coords.len() < 3 {
            continue;
        }
        for at in [coords.len() / 2, coords.len() / 4, 3 * coords.len() / 4] {
            // A cut strictly inside the extent, so each side loses vertices.
            let cut = coords[at.clamp(1, coords.len() - 2)];
            if can_prune
                && best
                    .as_ref()
                    .is_some_and(|(size, _)| cut_lower_bound(ring, axis, cut) >= *size)
            {
                continue;
            }
            let (low, high) = clip_both(ring, axis, cut);
            let size = low
                .as_ref()
                .map_or(0, Vec::len)
                .max(high.as_ref().map_or(0, Vec::len));
            if size < ring.len() && best.as_ref().is_none_or(|(best, _)| size < *best) {
                best = Some((size, (low, high)));
            }
        }
    }
    best.map(|(_, sides)| sides)
}

/// On a ring without adjacent duplicates, strict vertices survive clipping:
/// any new neighbours introduced by the cut lie on the line. Two strict
/// vertices plus a point on the cut suffice for a ring; a lone vertex can
/// disappear when both crossings round to the same point.
fn cut_lower_bound(ring: &[Point], axis: usize, cut: i32) -> usize {
    let mut below = 0usize;
    let mut above = 0usize;
    for point in ring {
        below += usize::from(point[axis] < cut);
        above += usize::from(point[axis] > cut);
    }
    match below.max(above) {
        0 | 1 => 0,
        count => count,
    }
}

/// Clips `ring` along `point[axis] == cut`, returning the closed rings on the
/// `<= cut` and `>= cut` sides. A side on the line or with fewer than three
/// points is `None`.
fn clip_both(ring: &[Point], axis: usize, cut: i32) -> Sides {
    let capacity = ring.len() / 2 + 8;
    let mut low = Vec::with_capacity(capacity);
    let mut high = Vec::with_capacity(capacity);
    let ends = ring.iter().skip(1).chain(ring.first());
    for (start, end) in ring.iter().zip(ends) {
        let start_coord = start[axis];
        if start_coord <= cut {
            low.push(*start);
        }
        if start_coord >= cut {
            high.push(*start);
        }
        let crosses =
            (start_coord < cut && end[axis] > cut) || (start_coord > cut && end[axis] < cut);
        if crosses {
            let point = crossing(*start, *end, axis, cut);
            low.push(point);
            high.push(point);
        }
    }
    (finish_clip(low, axis, cut), finish_clip(high, axis, cut))
}

fn finish_clip(mut out: Vec<Point>, axis: usize, cut: i32) -> Option<Vec<Point>> {
    // Drop repeated points (a vertex on the line next to a crossing, say).
    out.dedup();
    while out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    if out.len() < 3 || out.iter().all(|point| point[axis] == cut) {
        return None;
    }
    Some(out)
}

/// Where the edge `a`–`b` crosses `point[axis] == cut`, on the database grid.
/// The endpoints are ordered first, so both sides of a cut compute the same
/// point from the same edge.
fn crossing(a: Point, b: Point, axis: usize, cut: i32) -> Point {
    let (a, b) = if a[axis] <= b[axis] { (a, b) } else { (b, a) };
    let other = 1 - axis;
    let span = i128::from(b[axis]) - i128::from(a[axis]);
    let rise =
        (i128::from(b[other]) - i128::from(a[other])) * (i128::from(cut) - i128::from(a[axis]));
    // Round half away from zero.
    let step = if rise >= 0 {
        (2 * rise + span) / (2 * span)
    } else {
        -((-2 * rise + span) / (2 * span))
    };
    let value =
        i32::try_from(i128::from(a[other]) + step).expect("a crossing lies between its endpoints");
    let mut point = [0; 2];
    point[axis] = cut;
    point[other] = value;
    point
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area2(ring: &[Point]) -> i128 {
        let mut sum = 0i128;
        for (index, a) in ring.iter().enumerate() {
            let b = ring[(index + 1) % ring.len()];
            sum += i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1]);
        }
        sum
    }

    #[test]
    fn a_fitting_ring_is_one_piece() {
        let square = vec![[0, 0], [10, 0], [10, 10], [0, 10]];
        assert_eq!(fracture(&square, 8190), vec![square]);
    }

    #[test]
    fn a_comb_splits_into_pieces_that_fit_and_keep_the_area() {
        // A comb: a spine along x with 300 teeth along y, 1204 points.
        let mut ring = vec![[0, 0]];
        for tooth in 0..300 {
            let x = tooth * 20;
            ring.extend([[x, 10], [x + 10, 10], [x + 10, 0]]);
            ring.push([x + 20, 0]);
        }
        ring.pop();
        ring.extend([[6000, -10], [0, -10]]);
        let pieces = fracture(&ring, 100);
        assert!(pieces.len() > 1);
        for piece in &pieces {
            assert!(piece.len() < 100, "{} points", piece.len());
        }
        let total: i128 = pieces.iter().map(|piece| area2(piece)).sum();
        assert_eq!(total, area2(&ring), "axis-aligned cuts are exact");
    }

    #[test]
    fn duplicate_vertices_must_not_rule_out_a_better_cut() {
        // The x cut leaves five points. Five input vertices above y=2
        // collapse to a four-point ring, so the y cut actually wins.
        let ring = [[3, 3], [0, 2], [3, 1], [2, 3], [3, 3], [3, 3], [3, 3]];
        assert_eq!(best_cut(&ring), Some(clip_both(&ring, 1, 2)));
    }

    #[test]
    fn a_lone_vertex_on_each_side_can_clip_away() {
        let ring = [[0, 0], [1, 0], [2, 0], [1, 0]];
        assert_eq!(clip_both(&ring, 0, 1), (None, None));
        assert_eq!(cut_lower_bound(&ring, 0, 1), 0);
    }

    #[test]
    fn a_crossing_is_the_same_from_either_end() {
        let a = [0, 0];
        let b = [7, 3];
        assert_eq!(crossing(a, b, 0, 4), crossing(b, a, 0, 4));
        assert_eq!(crossing(a, b, 0, 4), [4, 2]);
        assert_eq!(crossing([0, 0], [7, -3], 0, 4), [4, -2]);
    }
}
