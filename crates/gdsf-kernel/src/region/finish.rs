//! Corner rounding and polygon smoothing.

use crate::geometry::{Contour, Polygon, Scalar, Vec2};

use super::Region;

fn unit(a: Vec2, b: Vec2) -> (f64, f64) {
    let dx = b.x as f64 - a.x as f64;
    let dy = b.y as f64 - a.y as f64;
    let len = dx.hypot(dy);
    if len == 0.0 {
        (0.0, 0.0)
    } else {
        (dx / len, dy / len)
    }
}

fn round_contour(
    contour: &Contour,
    r_inner: f64,
    r_outer: f64,
    n: u32,
    out: &mut Vec<Vec2>,
) -> bool {
    let points = contour.points();
    let count = points.len();
    if count < 3 {
        return false;
    }
    let mut any = false;
    for i in 0..count {
        let prev = points[(i + count - 1) % count];
        let curr = points[i];
        let next = points[(i + 1) % count];
        let (ux, uy) = unit(prev, curr);
        let (vx, vy) = unit(curr, next);
        let cross = ux * vy - uy * vx;
        if cross.abs() < 1e-12 {
            out.push(curr);
            continue;
        }
        let radius = if cross > 0.0 { r_outer } else { r_inner };
        if radius <= 0.0 {
            out.push(curr);
            continue;
        }
        // Left normals of the incoming and outgoing unit directions.
        let n_in = (-uy, ux);
        let n_out = (-vy, vx);
        let sign = if cross > 0.0 { 1.0 } else { -1.0 };
        // Intersect the two offset lines to find the fillet centre.
        let px = curr.x as f64 + sign * radius * n_in.0;
        let py = curr.y as f64 + sign * radius * n_in.1;
        let qx = curr.x as f64 + sign * radius * n_out.0;
        let qy = curr.y as f64 + sign * radius * n_out.1;
        let det = ux * vy - uy * vx;
        if det.abs() < 1e-12 {
            out.push(curr);
            continue;
        }
        let dx = qx - px;
        let dy = qy - py;
        let t = (dx * vy - dy * vx) / det;
        let cx = px + ux * t;
        let cy = py + uy * t;
        // Normals pointing from the centre to the two adjacent edge tangents.
        let start_n = (-sign * n_in.0, -sign * n_in.1);
        let end_n = (-sign * n_out.0, -sign * n_out.1);
        let start = start_n.1.atan2(start_n.0);
        let end = end_n.1.atan2(end_n.0);
        let mut delta = end - start;
        while delta > std::f64::consts::PI {
            delta -= 2.0 * std::f64::consts::PI;
        }
        while delta < -std::f64::consts::PI {
            delta += 2.0 * std::f64::consts::PI;
        }
        let m = (n as f64 * delta.abs() / (2.0 * std::f64::consts::PI)).round() as usize;
        if m < 2 {
            out.push(curr);
            continue;
        }
        // Intersection of consecutive tangent lines to the fillet circle.
        let tangent_line = |angle: f64| -> (f64, f64, f64) {
            let nx = angle.cos();
            let ny = angle.sin();
            (nx, ny, nx * cx + ny * cy + radius)
        };
        let mut lines = Vec::with_capacity(m + 1);
        for k in 0..=m {
            let angle = start + delta * (k as f64 / m as f64);
            lines.push(tangent_line(angle));
        }
        for pair in lines.windows(2) {
            let (a1, b1, c1) = pair[0];
            let (a2, b2, c2) = pair[1];
            let det = a1 * b2 - a2 * b1;
            if det.abs() < 1e-12 {
                out.push(curr);
                continue;
            }
            let x = (c1 * b2 - c2 * b1) / det;
            let y = (a1 * c2 - a2 * c1) / det;
            out.push(Vec2::new(
                (x + x.signum() * 1e-9).round() as Scalar,
                (y + y.signum() * 1e-9).round() as Scalar,
            ));
        }
        any = true;
    }
    any
}

fn round_polygon(polygon: &Polygon, r_inner: f64, r_outer: f64, n: u32) -> Option<Polygon> {
    let mut outer = Vec::new();
    round_contour(&polygon.outer, r_inner, r_outer, n, &mut outer);
    let mut holes = Vec::new();
    for hole in &polygon.holes {
        let mut rounded = Vec::new();
        round_contour(hole, r_inner, r_outer, n, &mut rounded);
        if rounded.len() >= 3 {
            holes.push(Contour(rounded));
        }
    }
    Polygon::new(Contour(outer), holes).normalized()
}

impl Region {
    /// Rounds inner and outer corners, returning a new region.
    pub fn rounded_corners(&self, r_inner: f64, r_outer: f64, n: u32) -> Region {
        let mut polygons = Vec::new();
        for polygon in self.each_merged() {
            if let Some(rounded) = round_polygon(polygon, r_inner, r_outer, n) {
                polygons.push(rounded);
            }
        }
        Region::from_raw(polygons)
    }

    /// Rounds corners in place.
    pub fn round_corners(&mut self, r_inner: f64, r_outer: f64, n: u32) -> &mut Self {
        let result = self.rounded_corners(r_inner, r_outer, n);
        *self = result;
        self
    }
}

fn distance_to_segment(point: Vec2, a: Vec2, b: Vec2) -> f64 {
    let px = point.x as f64;
    let py = point.y as f64;
    let ax = a.x as f64;
    let ay = a.y as f64;
    let bx = b.x as f64;
    let by = b.y as f64;
    let dx = bx - ax;
    let dy = by - ay;
    let len2 = dx * dx + dy * dy;
    if len2 == 0.0 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
    (px - (ax + t * dx)).hypot(py - (ay + t * dy))
}

fn is_hv(a: Vec2, b: Vec2) -> bool {
    a.x == b.x || a.y == b.y
}

fn smooth_points(points: &[Vec2], d: f64, keep_hv: bool) -> Vec<Vec2> {
    // Canonicalize the contour like KLayout's polygon storage: clockwise
    // orientation starting at the lowest-y (then lowest-x) vertex. Smoothing
    // processes this order, so the result matches KLayout's vertex selection.
    let mut ordered = points.to_vec();
    if ordered.len() > 1 && ordered.first() == ordered.last() {
        ordered.pop();
    }
    let mut deduped = Vec::with_capacity(ordered.len());
    for point in ordered {
        if deduped.last().copied() != Some(point) {
            deduped.push(point);
        }
    }
    if deduped.len() < 4 {
        return deduped;
    }
    let signed_area2: i128 = (0..deduped.len())
        .map(|i| {
            let a = deduped[i];
            let b = deduped[(i + 1) % deduped.len()];
            i128::from(a.x) * i128::from(b.y) - i128::from(b.x) * i128::from(a.y)
        })
        .sum();
    if signed_area2 > 0 {
        deduped.reverse();
    }
    if let Some(start) = deduped
        .iter()
        .enumerate()
        .min_by_key(|(_, p)| (p.y, p.x))
        .map(|(index, _)| index)
    {
        deduped.rotate_left(start);
    }
    let points = deduped;
    let n = points.len();
    let mut ring: Vec<usize> = (0..n).collect();
    while ring.len() > 3 {
        let mut changed = false;
        let mut pos = 1;
        let mut steps = 0;
        while ring.len() > 3 && steps < ring.len() * 2 + 2 {
            if pos >= ring.len() {
                pos = 0;
            }
            let i = pos;
            let prev_index = ring[(i + ring.len() - 1) % ring.len()];
            let curr_index = ring[i];
            let next_index = ring[(i + 1) % ring.len()];
            let prev = points[prev_index];
            let curr = points[curr_index];
            let next = points[next_index];
            let mut removable = distance_to_segment(curr, prev, next) <= d + 1e-9
                && !(keep_hv && (is_hv(prev, curr) || is_hv(curr, next)));
            if removable {
                let mut index = prev_index;
                while index != next_index {
                    index = (index + 1) % n;
                    if index == next_index {
                        break;
                    }
                    if distance_to_segment(points[index], prev, next) > d + 1e-9 {
                        removable = false;
                        break;
                    }
                }
            }
            if removable {
                ring.remove(i);
                changed = true;
                steps += 1;
                pos = i + 1;
                if pos >= ring.len() {
                    pos = 0;
                }
            } else {
                steps += 1;
                pos += 1;
                if pos >= ring.len() {
                    pos = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    ring.into_iter().map(|index| points[index]).collect()
}

impl Region {
    /// Simplifies effective polygons, removing vertices whose deviation from
    /// their neighbours' chord is at most `d`.
    pub fn smoothed(&self, d: f64, keep_hv: bool) -> Region {
        let mut polygons = Vec::new();
        for polygon in self.each_merged() {
            let outer = Contour(smooth_points(polygon.outer.points(), d, keep_hv));
            let holes: Vec<Contour> = polygon
                .holes
                .iter()
                .map(|hole| Contour(smooth_points(hole.points(), d, keep_hv)))
                .collect();
            if let Some(normalized) = Polygon::new(outer, holes).normalized() {
                polygons.push(normalized);
            }
        }
        Region::from_raw(polygons)
    }

    /// Simplifies the region in place.
    pub fn smooth(&mut self, d: f64, keep_hv: bool) -> &mut Self {
        let result = self.smoothed(d, keep_hv);
        *self = result;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_corners_produce_expected_box_arcs() {
        let box_region = Region::from_shapes(vec![Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(20, 0),
                Vec2::new(20, 20),
                Vec2::new(0, 20),
            ]),
            Vec::new(),
        )]);
        let rounded = box_region.rounded_corners(4.0, 4.0, 8);
        assert_eq!(rounded.count(), 1);
        assert_eq!(rounded.area(), 392.0);
        assert_eq!(box_region.rounded_corners(4.0, 4.0, 4).area(), 400.0);
    }
}

#[cfg(test)]
mod smooth_tests {
    use super::*;

    #[test]
    fn smooth_matches_klayout_curve_vertex_selection() {
        let points: Vec<Vec2> = (0..24)
            .map(|i| {
                let angle = i as f64 * std::f64::consts::PI / 12.0;
                Vec2::new(
                    (100.0 * angle.sin()).round() as Scalar,
                    (-100.0 * angle.cos()).round() as Scalar,
                )
            })
            .collect();
        let region = Region::from_raw(vec![Polygon::new(Contour(points), Vec::new())]);
        let five = region.smoothed(5.0, false).merged();
        let five_pts = five.iter().next().unwrap().outer.points();
        assert_eq!(five_pts.len(), 12);
        let twenty = region.smoothed(20.0, false).merged();
        let twenty_pts = twenty.iter().next().unwrap().outer.points();
        assert_eq!(twenty_pts.len(), 6);
        for (x, y) in [
            (-50, -87),
            (-100, 0),
            (-50, 87),
            (50, 87),
            (100, 0),
            (50, -87),
        ] {
            assert!(twenty_pts.contains(&Vec2::new(x, y)));
        }
    }

    #[test]
    fn smooth_stays_within_the_deviation_bound() {
        let points = vec![
            Vec2::new(0, 0),
            Vec2::new(100, 0),
            Vec2::new(100, 100),
            Vec2::new(50, 98),
            Vec2::new(0, 100),
        ];
        let region = Region::from_shapes(vec![Polygon::new(Contour(points), Vec::new())]);
        let smoothed = region.smoothed(2.0, false);
        assert_eq!(smoothed.area(), 10000.0);
        assert_eq!(smoothed.count(), 1);
    }
}
