//! Convex/trapezoid decomposition, polygon breaking, Delaunay triangles and
//! the DRC forbidden-region hull.

use crate::geometry::boolean::{self, BooleanRule, FillRule};
use crate::geometry::{Bbox, Contour, Polygon, Scalar, Vec2};

use super::minkowski::triangulate;
use super::Region;

fn polygon_area2(points: &[Vec2]) -> i128 {
    let mut sum = 0_i128;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        sum += i128::from(a.x) * i128::from(b.y) - i128::from(a.y) * i128::from(b.x);
    }
    sum
}

fn is_convex(points: &[Vec2]) -> bool {
    if points.len() < 3 {
        return false;
    }
    let count = points.len();
    let mut sign = 0_i128;
    for i in 0..count {
        let a = points[i];
        let b = points[(i + 1) % count];
        let c = points[(i + 2) % count];
        let cross = (i128::from(b.x) - i128::from(a.x)) * (i128::from(c.y) - i128::from(b.y))
            - (i128::from(b.y) - i128::from(a.y)) * (i128::from(c.x) - i128::from(b.x));
        if cross == 0 {
            continue;
        }
        let current = cross.signum();
        if sign == 0 {
            sign = current;
        } else if sign != current {
            return false;
        }
    }
    sign != 0
}

fn cross2(a: Vec2, b: Vec2, c: Vec2) -> i128 {
    (i128::from(b.x) - i128::from(a.x)) * (i128::from(c.y) - i128::from(a.y))
        - (i128::from(b.y) - i128::from(a.y)) * (i128::from(c.x) - i128::from(a.x))
}

fn merge_convex(pieces: &mut Vec<Vec<Vec2>>) {
    loop {
        let mut merged = false;
        'outer: for i in 0..pieces.len() {
            for j in (i + 1)..pieces.len() {
                if let Some(combined) = try_merge(&pieces[i], &pieces[j]) {
                    pieces[i] = combined;
                    pieces.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }
}

fn try_merge(a: &[Vec2], b: &[Vec2]) -> Option<Vec<Vec2>> {
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let a0 = a[i];
        let a1 = a[(i + 1) % na];
        for j in 0..nb {
            let b0 = b[j];
            let b1 = b[(j + 1) % nb];
            if a0 == b1 && a1 == b0 {
                // Merge rings: follow a from a1 around to a0, then b from b1 to b0.
                let mut ring = Vec::with_capacity(na + nb - 2);
                for k in 1..na {
                    ring.push(a[(i + 1 + k) % na]);
                }
                for k in 1..nb {
                    ring.push(b[(j + 1 + k) % nb]);
                }
                // Remove collinear vertices and check convexity.
                let mut cleaned = Vec::with_capacity(ring.len());
                for point in &ring {
                    if cleaned.last() != Some(point) {
                        cleaned.push(*point);
                    }
                }
                let mut changed = true;
                while changed && cleaned.len() >= 3 {
                    changed = false;
                    let mut next = Vec::new();
                    let count = cleaned.len();
                    for k in 0..count {
                        let p0 = cleaned[(k + count - 1) % count];
                        let p1 = cleaned[k];
                        let p2 = cleaned[(k + 1) % count];
                        if cross2(p0, p1, p2) == 0 {
                            changed = true;
                        } else {
                            next.push(p1);
                        }
                    }
                    cleaned = next;
                }
                if cleaned.len() >= 3 && is_convex(&cleaned) {
                    if polygon_area2(&a) > 0 {
                        if polygon_area2(&cleaned).abs()
                            == polygon_area2(a).abs() + polygon_area2(b).abs()
                        {
                            if polygon_area2(&cleaned) < 0 {
                                cleaned.reverse();
                            }
                            return Some(cleaned);
                        }
                    } else {
                        if polygon_area2(&cleaned).abs()
                            == polygon_area2(a).abs() + polygon_area2(b).abs()
                        {
                            if polygon_area2(&cleaned) > 0 {
                                cleaned.reverse();
                            }
                            return Some(cleaned);
                        }
                    }
                }
            }
        }
    }
    None
}

impl Region {
    /// Convex decomposition of the effective polygons as raw polygons.
    pub fn decompose_convex_to_region(&self) -> Region {
        let mut result = Vec::new();
        for polygon in self.each_merged() {
            let mut pieces: Vec<Vec<Vec2>> = triangulate(polygon)
                .into_iter()
                .map(|triangle| triangle.to_vec())
                .collect();
            merge_convex(&mut pieces);
            for piece in pieces {
                if let Some(polygon) = Polygon::new(Contour(piece), Vec::new()).normalized() {
                    result.push(polygon);
                }
            }
        }
        Region::from_raw(result)
    }

    /// Horizontal trapezoid decomposition of the effective polygons.
    pub fn decompose_trapezoids_to_region(&self) -> Region {
        let mut result = Vec::new();
        for polygon in self.each_merged() {
            let mut ys: Vec<Scalar> = polygon
                .contours()
                .flat_map(|contour| contour.iter().map(|p| p.y))
                .collect();
            ys.sort_unstable();
            ys.dedup();
            let edges: Vec<(Vec2, Vec2)> = polygon
                .contours()
                .flat_map(|contour| contour.edges())
                .map(|edge| (edge.start, edge.end))
                .collect();
            for slab in ys.windows(2) {
                let (y0, y1) = (slab[0], slab[1]);
                if y0 == y1 {
                    continue;
                }
                let ymid = (y0 as f64 + y1 as f64) / 2.0;
                let mut crossings: Vec<(f64, Vec2, Vec2)> = Vec::new();
                for &(a, b) in &edges {
                    let (lo, hi) = if a.y < b.y { (a, b) } else { (b, a) };
                    if (lo.y as f64) < ymid && ymid < (hi.y as f64) {
                        let t = (ymid - lo.y as f64) / (hi.y as f64 - lo.y as f64);
                        let x = lo.x as f64 + t * (hi.x as f64 - lo.x as f64);
                        crossings.push((x, lo, hi));
                    }
                }
                crossings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                for pair in crossings.chunks(2) {
                    if pair.len() < 2 {
                        continue;
                    }
                    let interp = |lo: Vec2, hi: Vec2, y: Scalar| -> Scalar {
                        if hi.y == lo.y {
                            lo.x
                        } else {
                            let t = (y as f64 - lo.y as f64) / (hi.y as f64 - lo.y as f64);
                            (lo.x as f64 + t * (hi.x as f64 - lo.x as f64)).round() as Scalar
                        }
                    };
                    let (_, lo_a, hi_a) = pair[0];
                    let (_, lo_b, hi_b) = pair[1];
                    let mut points = vec![
                        Vec2::new(interp(lo_a, hi_a, y0), y0),
                        Vec2::new(interp(lo_b, hi_b, y0), y0),
                        Vec2::new(interp(lo_b, hi_b, y1), y1),
                        Vec2::new(interp(lo_a, hi_a, y1), y1),
                    ];
                    points.dedup();
                    if let Some(trap) = Polygon::new(Contour(points), Vec::new()).normalized() {
                        result.push(trap);
                    }
                }
            }
        }
        Region::from_raw(result)
    }

    /// Splits polygons until they satisfy the vertex-count and bbox-area-ratio
    /// limits (0 disables a limit).
    pub fn break_polygons(&mut self, max_vertex_count: usize, max_area_ratio: f64) -> &mut Self {
        let mut output = Vec::new();
        let mut queue: Vec<(Polygon, usize)> = self
            .each_merged()
            .iter()
            .cloned()
            .map(|polygon| (polygon, 0_usize))
            .collect();
        while let Some((polygon, depth)) = queue.pop() {
            let vertices: usize = polygon.contours().map(Contour::len).sum();
            let bbox = polygon.bounding_box();
            let bbox_area = (bbox.width() as f64) * (bbox.height() as f64);
            let area = polygon.area();
            let ratio = if area > 0.0 { bbox_area / area } else { 0.0 };
            let too_many = max_vertex_count > 0 && vertices > max_vertex_count;
            let too_big_ratio = max_area_ratio > 0.0 && ratio > max_area_ratio;
            if (!too_many && !too_big_ratio) || depth >= 20 {
                output.push(polygon);
                continue;
            }
            if too_many && max_vertex_count > 0 && max_vertex_count < 4 {
                let triangles: Vec<Polygon> = triangulate(&polygon)
                    .into_iter()
                    .filter_map(|triangle| {
                        Polygon::new(Contour(triangle.to_vec()), Vec::new()).normalized()
                    })
                    .collect();
                if triangles.len() > 1
                    || triangles
                        .first()
                        .map(|t| polygon_area2(t.outer.points()).abs())
                        != Some(polygon_area2(polygon.outer.points()).abs())
                {
                    queue.extend(triangles.into_iter().map(|triangle| (triangle, depth + 1)));
                    continue;
                }
            }
            let width = bbox.width();
            let height = bbox.height();
            if width == 0 && height == 0 {
                output.push(polygon);
                continue;
            }
            // Split the polygon in half along its longer bounding-box axis
            // using a boolean clip against an axis-aligned half plane.
            let (axis_x, cut) = if width >= height {
                (true, bbox.min.x + width / 2)
            } else {
                (false, bbox.min.y + height / 2)
            };
            if axis_x && (cut <= bbox.min.x || cut >= bbox.max.x) {
                output.push(polygon);
                continue;
            }
            if !axis_x && (cut <= bbox.min.y || cut >= bbox.max.y) {
                output.push(polygon);
                continue;
            }
            let big = 1_000_000_000_i64;
            let low = if axis_x {
                Bbox {
                    min: Vec2::new(bbox.min.x, bbox.min.y),
                    max: Vec2::new(cut, bbox.max.y),
                }
            } else {
                Bbox {
                    min: Vec2::new(bbox.min.x, bbox.min.y),
                    max: Vec2::new(bbox.max.x, cut),
                }
            };
            let high = if axis_x {
                Bbox {
                    min: Vec2::new(cut, bbox.min.y),
                    max: Vec2::new(bbox.max.x, bbox.max.y),
                }
            } else {
                Bbox {
                    min: Vec2::new(bbox.min.x, cut),
                    max: Vec2::new(bbox.max.x, bbox.max.y),
                }
            };
            let _ = big;
            let clip = |box_: Bbox| -> Vec<Polygon> {
                let rect = Polygon::new(
                    Contour(vec![
                        Vec2::new(box_.min.x, box_.min.y),
                        Vec2::new(box_.max.x, box_.min.y),
                        Vec2::new(box_.max.x, box_.max.y),
                        Vec2::new(box_.min.x, box_.max.y),
                    ]),
                    Vec::new(),
                );
                boolean::boolean(
                    std::slice::from_ref(&polygon),
                    &[rect],
                    BooleanRule::Intersection,
                    FillRule::NonZero,
                )
            };
            let mut pieces = clip(low);
            pieces.extend(clip(high));
            if pieces.len() <= 1 {
                output.push(polygon);
            } else {
                queue.extend(pieces.into_iter().map(|piece| (piece, depth + 1)));
            }
        }
        self.clear();
        for polygon in output {
            self.insert(polygon);
        }
        self
    }

    /// Returns those raw polygons (or their overlap) which are not simple.
    pub fn strange_polygon_check(&self) -> Region {
        let mut walks = Vec::new();
        for polygon in self.each() {
            if polygon.is_valid() {
                continue;
            }
            walks.push(polygon.outer.clone());
            walks.extend(polygon.holes.iter().cloned());
        }
        if walks.is_empty() {
            return Region::empty();
        }
        // KLayout reports the positively wound lobe(s) of self-intersecting
        // polygons as the "strange" parts. NonZero merge resolves the full
        // resolved area separately.
        Region::from_raw(crate::geometry::boolean::fill_walks(
            &walks,
            crate::geometry::boolean::FillRule::Negative,
        ))
    }

    /// Forbidden-region hull for a space DRC check.
    pub fn drc_hull(&self, metrics: super::edges::Metrics, space: Scalar, n_circle: u32) -> Region {
        use super::edges::Metrics;
        match metrics {
            Metrics::Euclidian => {
                let sized = self.sized(space, 2);
                sized.rounded_corners(space as f64, space as f64, n_circle)
            }
            Metrics::Square => {
                let mut polygons = Vec::new();
                for polygon in self.each_merged() {
                    let bbox = polygon.bounding_box();
                    if bbox.is_empty() {
                        continue;
                    }
                    polygons.push(Polygon::new(
                        Contour(vec![
                            Vec2::new(bbox.min.x - space, bbox.min.y - space),
                            Vec2::new(bbox.max.x + space, bbox.min.y - space),
                            Vec2::new(bbox.max.x + space, bbox.max.y + space),
                            Vec2::new(bbox.min.x - space, bbox.max.y + space),
                        ]),
                        Vec::new(),
                    ));
                }
                Region::from_raw(polygons)
            }
            Metrics::Projection => {
                // Projection forbidden region: an axis-aligned band around
                // each edge, preserving the interior corners.
                let mut polygons = Vec::new();
                for polygon in self.each_merged() {
                    let bbox = polygon.bounding_box();
                    if bbox.is_empty() {
                        continue;
                    }
                    let outer = Contour(vec![
                        Vec2::new(bbox.min.x - space, bbox.min.y),
                        Vec2::new(bbox.min.x, bbox.min.y),
                        Vec2::new(bbox.min.x, bbox.min.y - space),
                        Vec2::new(bbox.max.x, bbox.min.y - space),
                        Vec2::new(bbox.max.x, bbox.min.y),
                        Vec2::new(bbox.max.x + space, bbox.min.y),
                        Vec2::new(bbox.max.x + space, bbox.max.y),
                        Vec2::new(bbox.max.x, bbox.max.y),
                        Vec2::new(bbox.max.x, bbox.max.y + space),
                        Vec2::new(bbox.min.x, bbox.max.y + space),
                        Vec2::new(bbox.min.x, bbox.max.y),
                        Vec2::new(bbox.min.x - space, bbox.max.y),
                    ]);
                    if let Some(p) = Polygon::new(outer, Vec::new()).normalized() {
                        polygons.push(p);
                    }
                }
                Region::from_raw(polygons)
            }
        }
    }

    /// Constrained Delaunay triangulation of the effective polygons.
    pub fn delaunay(&self) -> Region {
        let mut triangles = Vec::new();
        for polygon in self.each_merged() {
            for tri in triangulate(polygon) {
                triangles.push(tri);
            }
        }
        // Lawson edge flipping on the unconstrained interior edges.
        let mut tris: Vec<[Vec2; 3]> = triangles;
        loop {
            let mut flipped = false;
            for i in 0..tris.len() {
                for j in (i + 1)..tris.len() {
                    let shared = shared_edge_opposite(&tris[i], &tris[j]);
                    if let Some((a, b, c, d)) = shared {
                        // Convex quadrilateral test and incircle test.
                        if cross2(c, a, d) * cross2(c, b, d) < 0 {
                            if in_circle(c, d, a, b) {
                                tris[i] = orient_triangle([c, a, d]);
                                tris[j] = orient_triangle([c, d, b]);
                                flipped = true;
                                break;
                            }
                        }
                    }
                }
                if flipped {
                    break;
                }
            }
            if !flipped {
                break;
            }
        }
        let polygons = tris
            .into_iter()
            .filter_map(|tri| Polygon::new(Contour(tri.to_vec()), Vec::new()).normalized())
            .collect();
        Region::from_raw(polygons)
    }
}

fn orient_triangle(tri: [Vec2; 3]) -> [Vec2; 3] {
    if polygon_area2(&tri) < 0 {
        [tri[0], tri[2], tri[1]]
    } else {
        tri
    }
}

fn shared_edge_opposite(a: &[Vec2; 3], b: &[Vec2; 3]) -> Option<(Vec2, Vec2, Vec2, Vec2)> {
    for i in 0..3 {
        for j in 0..3 {
            if a[i] == b[(j + 1) % 3] && a[(i + 1) % 3] == b[j] {
                let c = a[(i + 2) % 3];
                let d = b[(j + 2) % 3];
                return Some((a[i], a[(i + 1) % 3], c, d));
            }
        }
    }
    None
}

fn in_circle(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ax = a.x as f64;
    let ay = a.y as f64;
    let bx = b.x as f64;
    let by = b.y as f64;
    let cx = c.x as f64;
    let cy = c.y as f64;
    let dx = d.x as f64;
    let dy = d.y as f64;
    let det = |a: f64, b: f64, c: f64| a * b - b * c;
    let _ = det;
    let adx = ax - dx;
    let ady = ay - dy;
    let bdx = bx - dx;
    let bdy = by - dy;
    let cdx = cx - dx;
    let cdy = cy - dy;
    let ab = adx * bdy - bdx * ady;
    let bc = bdx * cdy - cdx * bdy;
    let ca = cdx * ady - adx * cdy;
    let alift = adx * adx + ady * ady;
    let blift = bdx * bdx + bdy * bdy;
    let clift = cdx * cdx + cdy * cdy;
    alift * bc + blift * ca + clift * ab > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
        Polygon::new(
            Contour(vec![
                Vec2::new(x0, y0),
                Vec2::new(x1, y0),
                Vec2::new(x1, y1),
                Vec2::new(x0, y1),
            ]),
            Vec::new(),
        )
    }

    #[test]
    fn decompositions_cover_the_same_area() {
        let diamond = Polygon::new(
            Contour(vec![
                Vec2::new(0, 5),
                Vec2::new(5, 0),
                Vec2::new(10, 5),
                Vec2::new(5, 10),
            ]),
            Vec::new(),
        );
        let region = Region::from_shapes(vec![diamond]);
        assert_eq!(region.decompose_convex_to_region().area(), 50.0);
        assert_eq!(region.decompose_trapezoids_to_region().area(), 50.0);
        assert_eq!(region.delaunay().area(), 50.0);
    }

    #[test]
    fn break_polygons_respects_limits() {
        let mut region = Region::from_shapes(vec![rect(0, 0, 50, 50)]);
        region.break_polygons(3, 0.0);
        for polygon in region.each() {
            let vertices: usize = polygon.contours().map(Contour::len).sum();
            assert!(vertices <= 3);
        }
        assert_eq!(region.area(), 2500.0);
    }

    #[test]
    fn invalid_self_intersecting_polygon_resolves_on_merge() {
        let bow_tie = Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(100, 100),
                Vec2::new(100, 0),
                Vec2::new(0, 100),
            ]),
            Vec::new(),
        );
        let region = Region::from_raw(vec![bow_tie]);
        assert!(!region.is_empty());
        assert!((region.area() - 5000.0).abs() < 1e-9);
        assert!((region.merged().area() - 5000.0).abs() < 1e-9);
        assert!((region.strange_polygon_check().area() - 2500.0).abs() < 1e-9);
    }
}
