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

fn orient(a: [i32; 2], b: [i32; 2], c: [i32; 2]) -> i128 {
    let abx = i128::from(b[0]) - i128::from(a[0]);
    let aby = i128::from(b[1]) - i128::from(a[1]);
    let acx = i128::from(c[0]) - i128::from(a[0]);
    let acy = i128::from(c[1]) - i128::from(a[1]);
    abx * acy - aby * acx
}

fn crosses_grid([a, b]: [[i32; 2]; 2], [c, d]: [[i32; 2]; 2]) -> bool {
    let straddles = |x: i128, y: i128| x == 0 || y == 0 || (x < 0) != (y < 0);
    straddles(orient(a, b, c), orient(a, b, d)) && straddles(orient(c, d, a), orient(c, d, b))
}

fn overlap_grid([a, b]: [[i32; 2]; 2], [c, d]: [[i32; 2]; 2]) -> bool {
    let (ax0, ax1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (ay0, ay1) = (a[1].min(b[1]), a[1].max(b[1]));
    let (cx0, cx1) = (c[0].min(d[0]), c[0].max(d[0]));
    let (cy0, cy1) = (c[1].min(d[1]), c[1].max(d[1]));
    ax0 <= cx1 && cx0 <= ax1 && ay0 <= cy1 && cy0 <= ay1
}

/// Integer mirror of `simple` for small imported rings. i32 coordinates are
/// exact in f64, so i128 orientations match robust's signs.
pub(crate) fn simple_grid(points: &[[i32; 2]]) -> bool {
    if points.len() < 4 || points.first() != points.last() {
        return false;
    }
    let n = points.len() - 1;
    for i in 0..n {
        let a = points[i];
        let b = points[i + 1];
        let c = points[(i + 2) % n];
        if a == b || (orient(a, b, c) == 0 && !((a < b && b < c) || (c < b && b < a))) {
            return false;
        }
        let conflict = |j: usize| {
            j + 1 != i
                && !(i == n - 1 && j == 0)
                && overlap_grid([a, b], [points[j], points[j + 1]])
                && crosses_grid([a, b], [points[j], points[j + 1]])
        };
        if (0..i).any(conflict) {
            return false;
        }
    }
    true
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
