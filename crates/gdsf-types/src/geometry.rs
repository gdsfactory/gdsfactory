//! Geometric predicates on integer database-unit geometry.
//!
//! Polygons are flat coordinate runs `[x0, y0, x1, y1, ...]`, implicitly
//! closed. All arithmetic is done in `i64` to avoid overflow.

use crate::bbox::Bbox;
use crate::model::Port;

/// True if two bounding boxes overlap or touch.
#[must_use]
pub fn bboxes_overlap(a: Bbox, b: Bbox) -> bool {
    a.min[0] <= b.max[0] && b.min[0] <= a.max[0] && a.min[1] <= b.max[1] && b.min[1] <= a.max[1]
}

/// The bounding box of a flat coordinate run.
#[must_use]
pub fn polygon_bbox(xy: &[i32]) -> Bbox {
    let mut bbox = Bbox::EMPTY;
    for chunk in xy.as_chunks::<2>().0 {
        bbox.include([chunk[0], chunk[1]]);
    }
    bbox
}

/// True if two polygons overlap or touch.
///
/// Two polygons qualify when any of their edges intersect (including touching
/// at a point or along an edge) or when one polygon contains a vertex of the
/// other. Degenerate runs (fewer than two points) never overlap.
#[must_use]
pub fn polygons_overlap(a: &[i32], b: &[i32]) -> bool {
    if a.len() / 2 < 2 || b.len() / 2 < 2 {
        return false;
    }
    let a_bbox = polygon_bbox(a);
    let b_bbox = polygon_bbox(b);
    if !bboxes_overlap(a_bbox, b_bbox) {
        return false;
    }
    let pa = points(a);
    let pb = points(b);
    let min_x = i64::from(a_bbox.min[0].min(b_bbox.min[0]));
    let max_x = i64::from(a_bbox.max[0].max(b_bbox.max[0]));
    let min_y = i64::from(a_bbox.min[1].min(b_bbox.min[1]));
    let max_y = i64::from(a_bbox.max[1].max(b_bbox.max[1]));
    let max_span = i64::from(i32::MAX);
    // Orientation products can overflow i64 beyond an i32 span; keep those pairs unpruned.
    let prune = max_x - min_x <= max_span && max_y - min_y <= max_span;
    for i in 0..pa.len() {
        let a0 = pa[i];
        let a1 = pa[(i + 1) % pa.len()];
        for j in 0..pb.len() {
            let b0 = pb[j];
            let b1 = pb[(j + 1) % pb.len()];
            if prune && !segment_bounds_overlap(a0, a1, b0, b1) {
                continue;
            }
            if segments_intersect(a0, a1, b0, b1) {
                return true;
            }
        }
    }
    point_in_polygon_i64(pa[0], &pb) || point_in_polygon_i64(pb[0], &pa)
}

/// True if `point` lies inside `polygon` (boundary counts as inside).
#[must_use]
pub fn point_in_polygon(point: [i32; 2], polygon: &[i32]) -> bool {
    let poly = points(polygon);
    if poly.len() < 3 {
        return false;
    }
    let p = [i64::from(point[0]), i64::from(point[1])];
    // On-boundary counts as inside.
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if orient(a, b, p) == 0 && on_segment(a, b, p) {
            return true;
        }
    }
    point_in_polygon_i64(p, &poly)
}

/// True if two ports coincide within `tolerance` database units.
#[must_use]
pub fn port_touch(a: &Port, b: &Port, tolerance: i32) -> bool {
    let dx = i64::from(a.position[0] - b.position[0]);
    let dy = i64::from(a.position[1] - b.position[1]);
    let radius = i64::from(tolerance);
    dx * dx + dy * dy <= radius * radius
}

fn points(xy: &[i32]) -> Vec<[i64; 2]> {
    xy.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| [i64::from(chunk[0]), i64::from(chunk[1])])
        .collect()
}

fn orient(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn on_segment(a: [i64; 2], b: [i64; 2], p: [i64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Cheap rejection before the orientation math.
fn segment_bounds_overlap(p1: [i64; 2], p2: [i64; 2], q1: [i64; 2], q2: [i64; 2]) -> bool {
    p1[0].min(p2[0]) <= q1[0].max(q2[0])
        && q1[0].min(q2[0]) <= p1[0].max(p2[0])
        && p1[1].min(p2[1]) <= q1[1].max(q2[1])
        && q1[1].min(q2[1]) <= p1[1].max(p2[1])
}

fn segments_intersect(p1: [i64; 2], p2: [i64; 2], p3: [i64; 2], p4: [i64; 2]) -> bool {
    let d1 = orient(p3, p4, p1);
    let d2 = orient(p3, p4, p2);
    let d3 = orient(p1, p2, p3);
    let d4 = orient(p1, p2, p4);

    if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)) {
        return true;
    }
    (d1 == 0 && on_segment(p3, p4, p1))
        || (d2 == 0 && on_segment(p3, p4, p2))
        || (d3 == 0 && on_segment(p1, p2, p3))
        || (d4 == 0 && on_segment(p1, p2, p4))
}

fn point_in_polygon_i64(p: [i64; 2], poly: &[[i64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let straddles = (yi > p[1]) != (yj > p[1]);
        if straddles {
            let x = (xj - xi) as f64 * (p[1] - yi) as f64 / (yj - yi) as f64 + xi as f64;
            if (p[0] as f64) < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}
