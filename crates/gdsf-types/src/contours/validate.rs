//! Validate authored rings in their original coordinates. An overlay would
//! *repair* crossings or swallow invalid holes instead of rejecting them.
use robust::{orient2d, Coord};
use rstar::{primitives::GeomWithData, RTree, AABB};

type Point = [f64; 2];
type Bounds = AABB<Point>;
type Entry = GeomWithData<rstar::primitives::Rectangle<Point>, usize>;

fn turn(a: Point, b: Point, c: Point) -> f64 {
    let p = |[x, y]: Point| Coord { x, y };
    orient2d(p(a), p(b), p(c))
}

fn crosses([a, b]: [Point; 2], [c, d]: [Point; 2]) -> bool {
    // Callers have already checked that the closed bounding boxes overlap.
    let straddles = |x: f64, y: f64| x == 0. || y == 0. || (x < 0.) != (y < 0.);
    straddles(turn(a, b, c), turn(a, b, d)) && straddles(turn(c, d, a), turn(c, d, b))
}

fn edges(ring: &[Point]) -> impl Iterator<Item = [Point; 2]> + '_ {
    ring.windows(2).map(|w| [w[0], w[1]])
}

fn bounds([a, b]: [Point; 2]) -> Bounds {
    Bounds::from_corners(a, b)
}

fn entry(bounds: Bounds, i: usize) -> Entry {
    GeomWithData::new(rstar::primitives::Rectangle::from_aabb(bounds), i)
}

/// A closed ring may have straight continuations, but no reversals,
/// non-adjacent contacts or zero-length edges. Imported walks use the same
/// test to decide whether they need non-zero fill normalization.
pub(crate) fn simple(points: &[Point]) -> bool {
    use rstar::Envelope;
    if points.len() < 4 || points.first() != points.last() {
        return false;
    }
    let n = points.len() - 1;
    let mut tree = RTree::<Entry>::new();
    for (i, [a, b]) in edges(points).enumerate() {
        let c = points[(i + 2) % n];
        if a == b || (turn(a, b, c) == 0. && !((a < b && b < c) || (c < b && b < a))) {
            return false;
        }
        let rect = bounds([a, b]);
        let conflict = |j: usize| {
            j + 1 != i && !(i == n - 1 && j == 0) && crosses([a, b], [points[j], points[j + 1]])
        };
        if n <= 16 {
            if (0..i).any(|j| rect.intersects(&bounds([points[j], points[j + 1]])) && conflict(j)) {
                return false;
            }
        } else {
            if tree
                .locate_in_envelope_intersecting(rect)
                .any(|e| conflict(e.data))
            {
                return false;
            }
            tree.insert(entry(rect, i));
        }
    }
    true
}

trait GridCoord:
    Copy + Ord + From<i32> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self>
{
}
impl GridCoord for i64 {}
impl GridCoord for i128 {}

fn orient<T: GridCoord>(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> T {
    let abx = T::from(b[0]) - T::from(a[0]);
    let aby = T::from(b[1]) - T::from(a[1]);
    let acx = T::from(c[0]) - T::from(a[0]);
    let acy = T::from(c[1]) - T::from(a[1]);
    abx * acy - aby * acx
}

fn crosses_grid<T: GridCoord>([a, b]: [[i32; 2]; 2], [c, d]: [[i32; 2]; 2]) -> bool {
    let zero = T::from(0);
    let straddles = |x: T, y: T| x == zero || y == zero || (x < zero) != (y < zero);
    straddles(orient(a, b, c), orient(a, b, d)) && straddles(orient(c, d, a), orient(c, d, b))
}

pub(crate) fn edges_meet(e: [[i32; 2]; 2], f: [[i32; 2]; 2]) -> bool {
    let [low, high] = [i32::min, i32::max].map(|pick| {
        [0, 1].map(|axis| {
            e.iter()
                .chain(&f)
                .map(|p| p[axis])
                .reduce(pick)
                .unwrap_or(0)
        })
    });
    if (0..2).all(|axis| high[axis].abs_diff(low[axis]) <= 1_000_000_000) {
        crosses_grid::<i64>(e, f)
    } else {
        crosses_grid::<i128>(e, f)
    }
}

pub(crate) fn rectangle_grid<T: Eq>([p0, p1, p2, p3]: [[T; 2]; 4]) -> bool {
    (p0[0] == p1[0]
        && p1[1] == p2[1]
        && p2[0] == p3[0]
        && p3[1] == p0[1]
        && p0[0] != p2[0]
        && p0[1] != p1[1])
        || (p0[1] == p1[1]
            && p1[0] == p2[0]
            && p2[1] == p3[1]
            && p3[0] == p0[0]
            && p0[1] != p2[1]
            && p0[0] != p1[0])
}

#[test]
fn integer_simplicity_matches_robust_predicates() {
    let check = |ring: &[[i32; 2]]| {
        let floats: Vec<_> = ring.iter().map(|p| p.map(f64::from)).collect();
        assert_eq!(simple_grid(ring), simple(&floats), "{ring:?}");
    };
    check(&[[0, 0], [2, 1], [3, 3], [1, 2], [0, 0]]);
    check(&[[i32::MIN, 0], [i32::MAX, 1], [0, 1], [1, 0], [i32::MIN, 0]]);
    // Long rings: both sweep axes, extreme coordinates, distant crossings,
    // repeated vertices, and a comb that exhausts the linear scan budget.
    for n in [8, 16, 80, 512] {
        let mut strip: Vec<_> = (0..n).map(|i| [i, i % 3]).collect();
        strip.extend((0..n).rev().map(|i| [i, 6 + i % 3]));
        strip.push(strip[0]);
        check(&strip);
        check(&strip.iter().map(|&[x, y]| [y, x]).collect::<Vec<_>>());
        strip[3][1] = 12;
        check(&strip);
        strip[3][1] = 0;
        strip[1][1] = i32::MIN;
        strip[n as usize][1] = i32::MAX;
        check(&strip);
        strip[3] = strip[n as usize + 2];
        check(&strip);
        let mut comb: Vec<_> = (0..n)
            .flat_map(|i| {
                [
                    [i * 2, 0],
                    [i * 2, 3 * n],
                    [i * 2 + 1, 3 * n],
                    [i * 2 + 1, 0],
                ]
            })
            .collect();
        comb.extend([[2 * n - 1, -1], [0, -1], [0, 0]]);
        check(&comb);
        comb[2][0] = 4;
        check(&comb);
    }
    // All ordered quads on a small grid, including contacts and reversals.
    for mut code in 0..9_i32.pow(4) {
        let mut ring = [[0; 2]; 5];
        for p in &mut ring[..4] {
            *p = [code % 3, code / 3 % 3];
            code /= 9;
        }
        ring[4] = ring[0];
        check(&ring);
    }
}

/// Adjacent edges already share a vertex; only a zero-length edge or
/// a collinear reversal makes that contact invalid.
fn continues<T: GridCoord>(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> bool {
    a != b && (orient::<T>(a, b, c) != T::from(0) || (a < b && b < c) || (c < b && b < a))
}

fn simple_grid_impl<T: GridCoord>(points: &[[i32; 2]]) -> bool {
    let n = points.len() - 1;
    let mut boxes = [(0_i32, 0_i32, 0_i32, 0_i32); 16];
    for i in 0..n {
        let a = points[i];
        let b = points[i + 1];
        let c = points[(i + 2) % n];
        if !continues::<T>(a, b, c) {
            return false;
        }
        let bounds = (
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[0].max(b[0]),
            a[1].max(b[1]),
        );
        let end = i.saturating_sub(1);
        let start = usize::from(i == n - 1 && end > 0);
        for j in start..end {
            let (x0, y0, x1, y1) = boxes[j];
            if bounds.0 <= x1
                && x0 <= bounds.2
                && bounds.1 <= y1
                && y0 <= bounds.3
                && crosses_grid::<T>([a, b], [points[j], points[j + 1]])
            {
                return false;
            }
        }
        boxes[i] = bounds;
    }
    true
}

/// A sweep of closed edge boxes for long sampled outlines. Most edges on
/// a bend span just a few samples along the longer axis. If many boxes span
/// that axis (e.g. a comb), switch to the general spatial index instead of
/// scanning a quadratic number of pairs.
fn simple_long_grid<T: GridCoord>(points: &[[i32; 2]], axis: usize) -> bool {
    let n = points.len() - 1;
    let mut edges = Vec::with_capacity(n);
    for i in 0..n {
        let [a, b] = [points[i], points[i + 1]];
        let c = points[(i + 2) % n];
        if !continues::<T>(a, b, c) {
            return false;
        }
        let (x, y) = (axis, 1 - axis);
        edges.push((
            a[x].min(b[x]),
            a[x].max(b[x]),
            a[y].min(b[y]),
            a[y].max(b[y]),
            i,
        ));
    }
    edges.sort_unstable_by_key(|e| e.0);
    let mut budget = n.saturating_mul(32);
    for (k, &(_, end, low, high, i)) in edges.iter().enumerate() {
        for &(start, _, lo, hi, j) in &edges[k + 1..] {
            if start > end {
                break;
            }
            if budget == 0 {
                let floats: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
                return simple(&floats);
            }
            budget -= 1;
            let gap = i.abs_diff(j);
            if lo <= high
                && low <= hi
                && gap != 1
                && gap != n - 1
                && crosses_grid::<T>([points[i], points[i + 1]], [points[j], points[j + 1]])
            {
                return false;
            }
        }
    }
    true
}

/// Integer mirror of `simple` for snapped rings. i32 coordinates are
/// exact in f64, so i128 orientations match robust's signs.
pub(crate) fn simple_grid(points: &[[i32; 2]]) -> bool {
    if points.len() < 4 || points.first() != points.last() {
        return false;
    }
    if let &[a, b, c, d, _] = points {
        if rectangle_grid([a, b, c, d]) {
            return true;
        }
    }
    let mut min = points[0];
    let mut max = points[0];
    for &p in points {
        min[0] = min[0].min(p[0]);
        min[1] = min[1].min(p[1]);
        max[0] = max[0].max(p[0]);
        max[1] = max[1].max(p[1]);
    }
    let [dx, dy] = [0, 1].map(|axis| max[axis].abs_diff(min[axis]));
    let narrow = dx.max(dy) <= 1_000_000_000;
    match (points.len() <= 17, narrow) {
        (true, true) => simple_grid_impl::<i64>(points),
        (true, false) => simple_grid_impl::<i128>(points),
        (false, true) => simple_long_grid::<i64>(points, usize::from(dy > dx)),
        (false, false) => simple_long_grid::<i128>(points, usize::from(dy > dx)),
    }
}

// Only used after excluding boundary contact. Half-open y intervals count
// a ray through a vertex once, without computing a rounded intersection.
fn inside(ring: &[Point], p: Point) -> bool {
    edges(ring)
        .filter(|&[a, b]| (a[1] > p[1]) != (b[1] > p[1]) && (turn(a, b, p) > 0.) == (b[1] > a[1]))
        .count()
        % 2
        == 1
}

fn touch(a: &[Point], b: &[Point]) -> bool {
    use rstar::Envelope;
    edges(a).any(|e| edges(b).any(|f| bounds(e).intersects(&bounds(f)) && crosses(e, f)))
}

pub(super) fn check(rings: &mut [Vec<Point>]) -> Result<(), String> {
    for (index, ring) in rings.iter_mut().enumerate() {
        if ring.len() < 3
            || ring.iter().flatten().any(|x| {
                !x.is_finite() || x.round() < f64::from(i32::MIN) || x.round() > f64::from(i32::MAX)
            })
        {
            return Err(format!(
                "invalid polygon contour {index}: need three finite vertices in range"
            ));
        }
        if ring.first() != ring.last() {
            ring.push(ring[0]);
        }
        if !simple(ring) {
            return Err(format!(
                "invalid polygon contour {index}: degenerate or self-intersecting"
            ));
        }
        // At the leftmost, lowest vertex of a simple ring the turn gives
        // its winding, even when a floating shoelace sum would cancel.
        let n = ring.len() - 1;
        let i = (0..n)
            .min_by(|&a, &b| ring[a].partial_cmp(&ring[b]).unwrap())
            .unwrap();
        let ccw = turn(ring[(i + n - 1) % n], ring[i], ring[i + 1]) > 0.;
        if ccw != (index == 0) {
            ring.reverse();
        }
    }
    let (shell, holes) = rings.split_first().ok_or("missing polygon exterior")?;
    // Tens of thousands of holes are common. Only overlapping envelopes
    // need pairwise edge and containment tests.
    let mut tree = RTree::<Entry>::new();
    for (i, h) in holes.iter().enumerate() {
        let rect = Bounds::from_points(h);
        if !inside(shell, h[0])
            || touch(shell, h)
            || tree.locate_in_envelope_intersecting(rect).any(|candidate| {
                let other = &holes[candidate.data];
                touch(h, other) || inside(h, other[0]) || inside(other, h[0])
            })
        {
            return Err(format!("invalid polygon contour {}: holes must lie strictly inside the exterior and be disjoint",i+1));
        }
        tree.insert(entry(rect, i));
    }
    Ok(())
}
