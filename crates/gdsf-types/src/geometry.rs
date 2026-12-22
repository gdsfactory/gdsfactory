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
    let pa = points(a);
    let pb = points(b);
    if pa.len() < 2 || pb.len() < 2 {
        return false;
    }
    if !bboxes_overlap(polygon_bbox(a), polygon_bbox(b)) {
        return false;
    }
    for i in 0..pa.len() {
        let a0 = pa[i];
        let a1 = pa[(i + 1) % pa.len()];
        for j in 0..pb.len() {
            let b0 = pb[j];
            let b1 = pb[(j + 1) % pb.len()];
            if segments_intersect(a0, a1, b0, b1) {
                return true;
            }
        }
    }
    point_in_polygon_i64(pa[0], &pb) || point_in_polygon_i64(pb[0], &pa)
}

/// Why a polygon outline is too short to form a boundary, or `None` when it
/// has at least three distinct vertices.
///
/// A repeated closing point is ignored. Zero-area and self-touching outlines
/// remain allowed to match gdsfactory9 and existing cells.
#[must_use]
pub fn polygon_outline_error(points: &[[i32; 2]]) -> Option<&'static str> {
    let mut ring = points;
    if ring.len() > 1 && ring.first() == ring.last() {
        ring = &ring[..ring.len() - 1];
    }
    let mut distinct = [[0_i32; 2]; 3];
    let mut distinct_count = 0;
    for &point in ring {
        if distinct[..distinct_count].contains(&point) {
            continue;
        }
        let Some(slot) = distinct.get_mut(distinct_count) else {
            break;
        };
        *slot = point;
        distinct_count += 1;
    }
    if distinct_count < 3 {
        return Some("polygon needs at least three distinct points");
    }
    None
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_outlines_have_no_outline_error() {
        assert!(polygon_outline_error(&[[0, 0], [10, 0], [10, 10], [0, 10]]).is_none());
        assert!(polygon_outline_error(&[[0, 0], [10, 0], [0, 10], [0, 0]]).is_none());
        assert!(polygon_outline_error(&[[0, 0], [1, 0], [2, 0]]).is_none());
        assert!(polygon_outline_error(&[[0, 0], [2, 2], [2, 0], [0, 2]]).is_none());
    }

    #[test]
    fn fewer_than_three_distinct_points_is_reported() {
        assert_eq!(
            polygon_outline_error(&[[0, 0], [1, 1]]),
            Some("polygon needs at least three distinct points")
        );
        assert_eq!(
            polygon_outline_error(&[[0, 0], [1, 1], [0, 0]]),
            Some("polygon needs at least three distinct points")
        );
        assert_eq!(
            polygon_outline_error(&[]),
            Some("polygon needs at least three distinct points")
        );
    }
}
