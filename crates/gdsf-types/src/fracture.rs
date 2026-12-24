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
//! winding number.
//!
//! A cut that crosses a sloped edge between grid points would move that edge, so
//! such a line is not used. Where every line does that, as on a spiral, the ring
//! is cut along a diagonal between two of its own vertices instead.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use gdsii::PORTABLE_XY_POINTS_PER_RECORD;
use rstar::{RTree, AABB};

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
    let straight = fracture_with(ring, limit, &best_cut);
    if straight.iter().all(|piece| piece.len() <= limit) {
        return straight;
    }
    // A side of a straight cut joins its parts along the line, and at those
    // corners the ring no longer tells inside from outside. So the diagonals
    // start over from the ring as it was given.
    let diagonal: Vec<_> = uncrossed(ring)
        .iter()
        .flat_map(|ring| fracture_with(ring, limit, &cut_along_diagonal))
        .collect();
    let fits = diagonal.iter().all(|piece| piece.len() <= limit);
    let is_sound = || match excess_area(&diagonal) {
        0 => true,
        excess => excess <= excess_area(&[ring.to_vec()]),
    };
    if fits && is_sound() {
        diagonal
    } else {
        straight
    }
}

/// Twice the area that single `rings` cover more than once or the wrong way
/// round. Zero when each of them is a proper outline.
fn excess_area(rings: &[Vec<Point>]) -> i128 {
    let excess = |ring: &Vec<Point>| {
        let union = crate::boolean::union_rings(std::slice::from_ref(ring));
        let covered: i128 = union.iter().map(|ring| doubled_area(ring).abs()).sum();
        (covered - doubled_area(ring).abs()).abs()
    };
    rings.iter().map(excess).sum()
}

/// `ring` walked so that it never crosses itself at a point it visits twice.
///
/// Slits from several holes can end at one vertex, run through one or share a
/// line, and the ring may take them in an order that crosses. This traces the
/// inside anew from the edges alone. The walk comes back as several rings where
/// the outline only touches itself. A ring that covers a place twice comes back
/// as it is.
fn uncrossed(ring: &[Point]) -> Vec<Vec<Point>> {
    if doubled_area(ring) < 0 {
        let reversed: Vec<Point> = ring.iter().rev().copied().collect();
        let mut rings = uncrossed(&reversed);
        rings.iter_mut().for_each(|ring| ring.reverse());
        return rings;
    }
    trace_inside(&with_touching_vertices(ring)).unwrap_or_else(|| vec![ring.to_vec()])
}

/// The rings around the inside of a counterclockwise `ring`, each edge walked
/// once with the inside on its left.
fn trace_inside(ring: &[Point]) -> Option<Vec<Vec<Point>>> {
    let ends = ring.iter().skip(1).chain(ring.first());
    let edges: Vec<(Point, Point)> = ring
        .iter()
        .copied()
        .zip(ends.copied())
        .filter(|(a, b)| a != b)
        .collect();
    // How often each edge is walked upwards less how often downwards. Zero is a
    // slit, with the inside on both sides.
    let mut net: HashMap<(Point, Point), i32> = HashMap::with_capacity(edges.len());
    for &(a, b) in &edges {
        *net.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
    }
    let mut seen = HashSet::with_capacity(edges.len());
    let mut kept = Vec::with_capacity(edges.len());
    let mut leaves: HashMap<Point, Vec<Point>> = HashMap::with_capacity(edges.len());
    for &(a, b) in &edges {
        let count = net[&(a.min(b), a.max(b))] * if a < b { 1 } else { -1 };
        if count > 1 {
            return None;
        }
        if count >= 0 && seen.insert((a, b)) {
            kept.push((a, b));
            leaves.entry(a).or_default().push(b);
        }
    }
    // As many edges leave a corner as arrive, so every walk below closes.
    let mut next = HashMap::with_capacity(kept.len());
    for &(from, corner) in &kept {
        let free = leaves.get_mut(&corner)?;
        let slot = (0..free.len()).reduce(|best, other| {
            if is_clockwise_first(corner, from, free[other], free[best]) {
                other
            } else {
                best
            }
        })?;
        next.insert((from, corner), free.swap_remove(slot));
    }
    let mut rings = Vec::new();
    for &(mut from, mut corner) in &kept {
        let mut walk = Vec::new();
        while let Some(end) = next.remove(&(from, corner)) {
            walk.push(from);
            (from, corner) = (corner, end);
        }
        match doubled_area(&walk).signum() {
            1 => rings.push(walk),
            0 => {}
            _ => return None,
        }
    }
    Some(rings)
}

/// `ring` with every vertex that lies on another of its edges added to that edge.
fn with_touching_vertices(ring: &[Point]) -> Vec<Point> {
    let wide = |p: &Point| p.map(i64::from);
    let vertices = RTree::bulk_load(ring.iter().map(wide).collect());
    let mut out = Vec::with_capacity(ring.len());
    let mut touching = Vec::new();
    let ends = ring.iter().skip(1).chain(ring.first());
    for (&u, &v) in ring.iter().zip(ends) {
        out.push(u);
        let extent = AABB::from_corners(wide(&u), wide(&v));
        touching.extend(
            vertices
                .locate_in_envelope(extent)
                .map(|p| p.map(|value| value as i32))
                .filter(|p| *p != u && *p != v && on_segment(u, v, *p)),
        );
        touching.sort_unstable_by_key(|p| (p[0].abs_diff(u[0]), p[1].abs_diff(u[1])));
        touching.dedup();
        out.append(&mut touching);
    }
    out
}

/// Whether, turning clockwise about `corner` from the direction of `from`, the
/// direction of `a` comes before that of `b`. The direction of `from` itself
/// comes last.
fn is_clockwise_first(corner: Point, from: Point, a: Point, b: Point) -> bool {
    // 0 for the half turn right after `from`, 1 for the way back, 2 for the rest,
    // 3 for `from` itself.
    let part = |p: Point| match turn_of(corner, from, p) {
        -1 => 0,
        1 => 2,
        _ if points_the_same_way(corner, from, p) => 3,
        _ => 1,
    };
    match part(a).cmp(&part(b)) {
        Ordering::Equal => turn_of(corner, a, b) < 0,
        order => order.is_lt(),
    }
}

fn points_the_same_way(corner: Point, a: Point, b: Point) -> bool {
    let diff = |p: Point, axis: usize| i128::from(p[axis]) - i128::from(corner[axis]);
    diff(a, 0) * diff(b, 0) + diff(a, 1) * diff(b, 1) > 0
}

/// [`fracture`] at the portable record limit,
/// [`PORTABLE_XY_POINTS_PER_RECORD`].
#[must_use]
pub fn fracture_for_gds(ring: &[Point]) -> Vec<Vec<Point>> {
    fracture(ring, PORTABLE_XY_POINTS_PER_RECORD)
}

/// Cuts `ring` until every piece has at most `limit` points or `cut` finds none.
fn fracture_with(
    ring: &[Point],
    limit: usize,
    cut: &dyn Fn(&[Point]) -> Option<Sides>,
) -> Vec<Vec<Point>> {
    let mut pieces = Vec::new();
    let mut open = vec![(ring.to_vec(), 0)];
    while let Some((ring, depth)) = open.pop() {
        let sides = (ring.len() > limit && depth < MAX_DEPTH)
            .then(|| cut(&ring))
            .flatten();
        let Some((low, high)) = sides else {
            pieces.push(ring);
            continue;
        };
        open.extend(
            [high, low]
                .into_iter()
                .flatten()
                .map(|side| (side, depth + 1)),
        );
    }
    pieces
}

/// The cut that leaves the smaller larger side: along either axis, at the
/// median vertex coordinate or a quartile. `None` when no cut makes both sides
/// smaller than the ring without rounding a crossing.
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
            let Some((low, high)) = clip_both(ring, axis, cut) else {
                continue;
            };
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
/// points is `None`. The whole result is `None` when an edge crosses the line
/// between two grid points.
fn clip_both(ring: &[Point], axis: usize, cut: i32) -> Option<Sides> {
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
            let point = crossing(*start, *end, axis, cut)?;
            low.push(point);
            high.push(point);
        }
    }
    Some((finish_clip(low, axis, cut), finish_clip(high, axis, cut)))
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

/// Where the edge `a` to `b` crosses `point[axis] == cut`, or `None` when that is
/// between two grid points.
fn crossing(a: Point, b: Point, axis: usize, cut: i32) -> Option<Point> {
    let other = 1 - axis;
    let span = i128::from(b[axis]) - i128::from(a[axis]);
    let rise =
        (i128::from(b[other]) - i128::from(a[other])) * (i128::from(cut) - i128::from(a[axis]));
    if rise % span != 0 {
        return None;
    }
    let mut point = [0; 2];
    point[axis] = cut;
    point[other] = i32::try_from(i128::from(a[other]) + rise / span)
        .expect("a crossing lies between its endpoints");
    Some(point)
}

/// Vertices tried as the start of a diagonal, spread over the ring.
const DIAGONAL_STARTS: usize = 32;

/// Vertices tried as the end of a diagonal from each start.
const DIAGONAL_ENDS: usize = 8;

/// Cuts `ring` along a diagonal: a segment inside it between two of its vertices.
/// Both sides keep the ring's own points, so the cut is exact on any outline.
///
/// From each start the nearest vertices that leave a fair share of the ring on
/// both sides are tried. On a wire that is the vertex across it. `None` when none
/// of them can be seen from its start.
fn cut_along_diagonal(ring: &[Point]) -> Option<Sides> {
    let n = ring.len();
    let turn = doubled_area(ring).signum();
    if turn == 0 {
        return None;
    }
    for share in [4, 8, 16, 32, 64] {
        let least = (n / share).max(2);
        for start in (0..DIAGONAL_STARTS).map(|k| k * n / DIAGONAL_STARTS) {
            let from = ring[start];
            let mut nearest: BinaryHeap<_> = (least..=n - least)
                .map(|step| (start + step) % n)
                .map(|end| {
                    let [dx, dy] =
                        [0, 1].map(|axis| i128::from(ring[end][axis].abs_diff(from[axis])));
                    Reverse((dx * dx + dy * dy, end))
                })
                .collect();
            let end = std::iter::from_fn(|| nearest.pop())
                .map(|Reverse((_, end))| end)
                .filter(|&end| {
                    ring[end] != from
                        && points_inside(ring, turn, start, end)
                        && points_inside(ring, turn, end, start)
                })
                .take(DIAGONAL_ENDS)
                .find(|&end| is_clear(ring, from, ring[end]));
            let Some(end) = end else {
                continue;
            };
            let (first, last) = (start.min(end), start.max(end));
            let inner = ring[first..=last].to_vec();
            let outer = [&ring[last..], &ring[..=first]].concat();
            if doubled_area(&inner).signum() == turn && doubled_area(&outer).signum() == turn {
                return Some((Some(inner), Some(outer)));
            }
        }
    }
    None
}

fn doubled_area(ring: &[Point]) -> i128 {
    let ends = ring.iter().skip(1).chain(ring.first());
    ring.iter()
        .zip(ends)
        .map(|(a, b)| i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1]))
        .sum()
}

/// The turn from `a`-`b` to `a`-`c`: 1 to the left, -1 to the right, 0 when the
/// three are on one line.
fn turn_of(a: Point, b: Point, c: Point) -> i128 {
    let diff = |p: Point, axis: usize| i128::from(p[axis]) - i128::from(a[axis]);
    (diff(b, 0) * diff(c, 1) - diff(b, 1) * diff(c, 0)).signum()
}

/// Whether the segment from vertex `at` to vertex `to` leaves `at` into the ring.
/// At a vertex where the outline folds back on itself none does.
fn points_inside(ring: &[Point], turn: i128, at: usize, to: usize) -> bool {
    let n = ring.len();
    let (previous, corner, next) = (ring[(at + n - 1) % n], ring[at], ring[(at + 1) % n]);
    let left_of_next = turn * turn_of(corner, next, ring[to]) > 0;
    let right_of_previous = turn * turn_of(corner, previous, ring[to]) < 0;
    if turn * turn_of(previous, corner, next) < 0 {
        left_of_next || right_of_previous
    } else {
        left_of_next && right_of_previous
    }
}

/// Whether nothing but its own ends touches the segment `a`-`b`.
fn is_clear(ring: &[Point], a: Point, b: Point) -> bool {
    let low = [a[0].min(b[0]), a[1].min(b[1])];
    let high = [a[0].max(b[0]), a[1].max(b[1])];
    let ends = ring.iter().skip(1).chain(ring.first());
    ring.iter().zip(ends).all(|(&u, &v)| {
        if (0..2).any(|i| u[i].max(v[i]) < low[i] || high[i] < u[i].min(v[i])) {
            return true;
        }
        let shares_an_end = [a, b].iter().any(|end| [u, v].contains(end));
        if shares_an_end {
            return [u, v]
                .iter()
                .all(|p| [a, b].contains(p) || !on_segment(a, b, *p))
                && [a, b]
                    .iter()
                    .all(|p| [u, v].contains(p) || !on_segment(u, v, *p));
        }
        turn_of(a, b, u) * turn_of(a, b, v) > 0 || turn_of(u, v, a) * turn_of(u, v, b) > 0
    })
}

/// Whether `p` is on the closed segment `a`-`b`.
fn on_segment(a: Point, b: Point, p: Point) -> bool {
    turn_of(a, b, p) == 0 && (0..2).all(|i| (a[i].min(b[i])..=a[i].max(b[i])).contains(&p[i]))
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
        assert_eq!(best_cut(&ring), clip_both(&ring, 1, 2));
    }

    #[test]
    fn a_lone_vertex_on_each_side_can_clip_away() {
        let ring = [[0, 0], [1, 0], [2, 0], [1, 0]];
        assert_eq!(clip_both(&ring, 0, 1), Some((None, None)));
        assert_eq!(cut_lower_bound(&ring, 0, 1), 0);
    }

    #[test]
    fn a_crossing_between_grid_points_is_refused() {
        assert_eq!(crossing([0, 0], [7, 3], 0, 4), None);
        for (a, b) in [([0, 0], [8, -6]), ([8, -6], [0, 0])] {
            assert_eq!(crossing(a, b, 0, 4), Some([4, -3]));
        }
    }

    /// Both sides of a spiral of width 500 with `turns` turns.
    fn spiral(turns: u32) -> Vec<Point> {
        let side = |offset: f64| {
            (0..=turns * 100).map(move |step| {
                let angle = f64::from(step) * std::f64::consts::TAU / 100.0;
                let radius = 5000.0 + offset + 300.0 * angle;
                [radius * angle.cos(), radius * angle.sin()].map(|v| v.round() as i32)
            })
        };
        side(0.0).chain(side(500.0).rev()).collect()
    }

    fn assert_exact(ring: &[Point], max_points: usize) -> usize {
        let pieces = fracture(ring, max_points);
        let shape = crate::Contours::from(
            ring.iter()
                .chain(&ring[..1])
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        );
        assert!(crate::boolean::certificate::preserves(&shape, &pieces));
        let covered: i128 = crate::boolean::union_rings(&pieces)
            .iter()
            .map(|ring| area2(ring).abs())
            .sum();
        assert_eq!(covered, area2(ring).abs(), "the pieces do not overlap");
        for piece in &pieces {
            assert!(piece.len() < max_points, "{} points", piece.len());
            assert_eq!(area2(piece).signum(), area2(ring).signum());
        }
        pieces.len()
    }

    #[test]
    fn a_spiral_splits_into_few_exact_pieces() {
        let ring = spiral(100);
        assert_eq!(ring.len(), 20_002);
        assert!(assert_exact(&ring, 1000) <= 60);
        let reversed: Vec<Point> = ring.into_iter().rev().collect();
        assert!(assert_exact(&reversed, 1000) <= 60);
    }

    #[test]
    fn a_ring_with_a_slit_to_its_hole_splits_exactly() {
        let circle = |radius: f64| {
            (0..=400).map(move |step| {
                let angle = f64::from(step) * std::f64::consts::TAU / 400.0;
                [radius * angle.cos(), radius * angle.sin()].map(|v| v.round() as i32)
            })
        };
        let ring: Vec<Point> = circle(9001.0).chain(circle(7003.0).rev()).collect();
        assert!(assert_exact(&ring, 100) <= 24);
    }

    #[test]
    fn a_disc_splits_along_its_chords() {
        let ring: Vec<Point> = (0..3000)
            .map(|step| {
                let angle = f64::from(step) * std::f64::consts::TAU / 3000.0;
                [90_001.0 * angle.cos(), 90_001.0 * angle.sin()].map(|v| v.round() as i32)
            })
            .collect();
        assert!(assert_exact(&ring, 500) <= 24);
    }

    #[test]
    fn slits_that_cross_where_they_meet_are_put_in_order() {
        let plate = [[0, 0], [12, 0], [12, 12], [0, 12], [0, 6]];
        let low = [[4, 4], [6, 3], [4, 2], [4, 4], [0, 6]];
        let high = [[4, 8], [4, 10], [6, 9], [4, 8], [0, 6]];
        let crossed = [plate, low, high].concat();
        let ordered = [plate, high, low].concat();
        assert_eq!(uncrossed(&crossed), std::slice::from_ref(&ordered));
        assert_eq!(uncrossed(&ordered), std::slice::from_ref(&ordered));
        let reversed = |ring: &[Point]| ring.iter().rev().copied().collect::<Vec<_>>();
        assert_eq!(uncrossed(&reversed(&crossed)), [reversed(&ordered)]);
    }

    #[test]
    fn slits_that_share_a_line_are_joined() {
        let mut ring = vec![[0, 0], [12, 0], [12, 12], [0, 12], [0, 6]];
        ring.extend([[8, 6], [9, 8], [10, 5], [8, 6], [0, 6]]);
        ring.extend([[4, 6], [6, 3], [3, 3], [4, 6], [0, 6]]);
        let mut joined = vec![[0, 0], [12, 0], [12, 12], [0, 12], [0, 6]];
        joined.extend([[4, 6], [8, 6], [9, 8], [10, 5], [8, 6]]);
        joined.extend([[4, 6], [6, 3], [3, 3], [4, 6], [0, 6]]);
        assert_eq!(uncrossed(&ring), [joined]);
    }

    #[test]
    fn an_outline_that_touches_itself_comes_apart() {
        let ring = [[0, 0], [4, 4], [8, 0], [8, 8], [4, 4], [0, 8]];
        let parts = [vec![[0, 0], [4, 4], [0, 8]], vec![[4, 4], [8, 0], [8, 8]]];
        assert_eq!(uncrossed(&ring), parts);
    }

    #[test]
    fn a_ring_that_covers_a_place_twice_stays_as_it_is() {
        let square = [[0, 0], [4, 0], [4, 4], [0, 4]];
        let twice = [square, square].concat();
        assert_eq!(uncrossed(&twice), std::slice::from_ref(&twice));
    }
}
