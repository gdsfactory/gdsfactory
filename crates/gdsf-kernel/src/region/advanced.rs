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
            let vertex_count: usize = polygon.contours().map(Contour::len).sum();
            let bbox = polygon.bounding_box();
            let bbox_area = (bbox.width() as f64) * (bbox.height() as f64);
            let area = polygon.area();
            let ratio = if area > 0.0 { bbox_area / area } else { 0.0 };
            let too_many = max_vertex_count > 0 && vertex_count > max_vertex_count;
            let too_big_ratio = max_area_ratio > 0.0 && ratio > max_area_ratio;
            if (!too_many && !too_big_ratio) || depth >= 20 || bbox.is_empty() {
                output.push(polygon);
                continue;
            }
            let width = bbox.width();
            let height = bbox.height();
            if width == 0 || height == 0 {
                output.push(polygon);
                continue;
            }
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
            let piece_stats = |pieces: &[Polygon]| -> (usize, usize, f64) {
                let max_vertices = pieces
                    .iter()
                    .map(|piece| piece.contours().map(Contour::len).sum::<usize>())
                    .max()
                    .unwrap_or(0);
                let sum_vertices: usize = pieces
                    .iter()
                    .map(|piece| piece.contours().map(Contour::len).sum::<usize>())
                    .sum();
                let max_ratio = pieces
                    .iter()
                    .map(|piece| {
                        let b = piece.bounding_box();
                        let ba = (b.width() as f64) * (b.height() as f64);
                        let a = piece.area();
                        if a > 0.0 {
                            ba / a
                        } else {
                            0.0
                        }
                    })
                    .fold(0.0_f64, f64::max);
                (max_vertices, sum_vertices, max_ratio)
            };
            // Candidate cuts follow KLayout's good-location idea: axis cuts
            // through existing vertex coordinates (plus the bounding-box
            // midpoint as a fallback). Pick the cut that best reduces the
            // active limit; stop when no cut improves the polygon.
            let mut cuts_x: Vec<Scalar> = polygon
                .outer
                .points()
                .iter()
                .filter_map(|point| {
                    (point.x > bbox.min.x && point.x < bbox.max.x).then_some(point.x)
                })
                .collect();
            let mut cuts_y: Vec<Scalar> = polygon
                .outer
                .points()
                .iter()
                .filter_map(|point| {
                    (point.y > bbox.min.y && point.y < bbox.max.y).then_some(point.y)
                })
                .collect();
            cuts_x.sort_unstable();
            cuts_x.dedup();
            cuts_y.sort_unstable();
            cuts_y.dedup();
            if two_way_midpoint(bbox.min.x, bbox.max.x).is_some() {
                cuts_x.push(bbox.min.x + width / 2);
            }
            if two_way_midpoint(bbox.min.y, bbox.max.y).is_some() {
                cuts_y.push(bbox.min.y + height / 2);
            }
            let mut best: Option<((usize, usize, usize, f64), Vec<Polygon>)> = None;
            for (axis_x, cut) in cuts_y
                .into_iter()
                .map(|cut| (false, cut))
                .chain(cuts_x.into_iter().map(|cut| (true, cut)))
            {
                let (low, high) = if axis_x {
                    (
                        Bbox {
                            min: Vec2::new(bbox.min.x, bbox.min.y),
                            max: Vec2::new(cut, bbox.max.y),
                        },
                        Bbox {
                            min: Vec2::new(cut, bbox.min.y),
                            max: Vec2::new(bbox.max.x, bbox.max.y),
                        },
                    )
                } else {
                    (
                        Bbox {
                            min: Vec2::new(bbox.min.x, bbox.min.y),
                            max: Vec2::new(bbox.max.x, cut),
                        },
                        Bbox {
                            min: Vec2::new(bbox.min.x, cut),
                            max: Vec2::new(bbox.max.x, bbox.max.y),
                        },
                    )
                };
                let mut pieces = clip(low);
                pieces.extend(clip(high));
                if pieces.len() <= 1 {
                    continue;
                }
                let stats = piece_stats(&pieces);
                let has_simpler_piece = pieces
                    .iter()
                    .any(|piece| piece.contours().map(Contour::len).sum::<usize>() < vertex_count);
                let improves_vertices = too_many && stats.0 <= vertex_count && has_simpler_piece;
                let improves_ratio = too_big_ratio && stats.2 + 1e-9 < ratio;
                if !improves_vertices && !improves_ratio {
                    continue;
                }
                let piece_count = pieces.len();
                let score = if too_many {
                    (piece_count, stats.0, stats.1, stats.2)
                } else {
                    (
                        piece_count,
                        (stats.2 * 1_000_000.0) as usize,
                        stats.0,
                        stats.1 as f64,
                    )
                };
                if best
                    .as_ref()
                    .map_or(true, |(best_score, _)| score < *best_score)
                {
                    best = Some((score, pieces));
                }
            }
            if let Some((_, pieces)) = best {
                queue.extend(pieces.into_iter().map(|piece| (piece, depth + 1)));
            } else {
                output.push(polygon);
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
        if space <= 0 {
            return self.merged();
        }
        match metrics {
            Metrics::Euclidian => {
                let sized = self.sized(space, 1);
                sized.rounded_corners(0.0, space as f64, n_circle)
            }
            Metrics::Square | Metrics::Projection => {
                let extend_tangent = matches!(metrics, Metrics::Square);
                let mut polygons = Vec::new();
                for polygon in self.each_merged() {
                    polygons.push(polygon.clone());
                    for contour in polygon.contours() {
                        let points = contour.points();
                        let count = points.len();
                        if count < 2 {
                            continue;
                        }
                        for index in 0..count {
                            let start = points[index];
                            let end = points[(index + 1) % count];
                            let dx = end.x as f64 - start.x as f64;
                            let dy = end.y as f64 - start.y as f64;
                            let length = dx.hypot(dy);
                            if length == 0.0 {
                                continue;
                            }
                            let ux = dx / length;
                            let uy = dy / length;
                            // Right normal points away from material for both
                            // outer (CCW) and hole (CW) contours.
                            let nx = (uy * space as f64).round() as Scalar;
                            let ny = (-ux * space as f64).round() as Scalar;
                            let (ex, ey) = if extend_tangent {
                                (
                                    (ux * space as f64).round() as Scalar,
                                    (uy * space as f64).round() as Scalar,
                                )
                            } else {
                                (0, 0)
                            };
                            let a = Vec2::new(start.x - ex, start.y - ey);
                            let b = Vec2::new(end.x + ex, end.y + ey);
                            let c = Vec2::new(b.x + nx, b.y + ny);
                            let d = Vec2::new(a.x + nx, a.y + ny);
                            if nx == 0 && ny == 0 {
                                continue;
                            }
                            polygons.push(Polygon::new(Contour(vec![a, b, c, d]), Vec::new()));
                        }
                    }
                }
                Region::from_raw(polygons).merged()
            }
        }
    }
    /// Constrained Delaunay triangulation of the effective polygons.
    fn delaunay_triangles(&self) -> Vec<[Vec2; 3]> {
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
        tris
    }

    pub fn delaunay(&self) -> Region {
        let polygons = self
            .delaunay_triangles()
            .into_iter()
            .filter_map(|tri| Polygon::new(Contour(tri.to_vec()), Vec::new()).normalized())
            .collect();
        let mut region = Region::from_raw(polygons);
        region.set_merged_semantics(false);
        region
    }

    /// Refined constrained triangulation. Triangles exceeding `max_area` or
    /// with shortest-edge/circumradius ratio below `min_b` are bisected at the
    /// midpoint of their longest edge, preserving the constrained boundary
    /// and halving area per split. This matches KLayout's triangle counts on
    /// orthogonal area-refinement fixtures while remaining a lightweight
    /// approximation of Chew refinement for acute non-orthogonal shapes.
    pub fn delaunay_refined(&self, max_area: f64, min_b: f64) -> Region {
        let base = self.delaunay_triangles();
        let mut refined: Vec<[Vec2; 3]> = Vec::new();
        let mut stack: Vec<([Vec2; 3], usize)> = base.into_iter().map(|tri| (tri, 0)).collect();
        let quality = |tri: &[Vec2; 3]| -> (f64, f64, bool) {
            let a = (tri[0].x as f64, tri[0].y as f64);
            let b = (tri[1].x as f64, tri[1].y as f64);
            let c = (tri[2].x as f64, tri[2].y as f64);
            let area = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0;
            if area <= 0.0 {
                return (0.0, f64::INFINITY, false);
            }
            let side = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).hypot(p.1 - q.1);
            let ab = side(a, b);
            let bc = side(b, c);
            let ca = side(c, a);
            let shortest = ab.min(bc).min(ca);
            let circumradius = ab * bc * ca / (4.0 * area);
            let b_metric = if circumradius > 0.0 {
                shortest / circumradius
            } else {
                f64::INFINITY
            };
            (area, b_metric, true)
        };
        while let Some((tri, depth)) = stack.pop() {
            let (area, b_metric, valid) = quality(&tri);
            let too_large = max_area > 0.0 && area > max_area;
            let too_skinny = min_b > 0.0 && b_metric < min_b;
            if !valid
                || (!too_large && !too_skinny)
                || depth >= 24
                || refined.len() + stack.len() >= 20_000
            {
                refined.push(tri);
                continue;
            }
            let a = tri[0];
            let b = tri[1];
            let c = tri[2];
            let side2 = |p: Vec2, q: Vec2| -> i128 {
                let dx = i128::from(p.x) - i128::from(q.x);
                let dy = i128::from(p.y) - i128::from(q.y);
                dx * dx + dy * dy
            };
            let ab = side2(a, b);
            let bc = side2(b, c);
            let ca = side2(c, a);
            let midpoint = |p: Vec2, q: Vec2| -> Vec2 {
                Vec2::new(
                    ((i128::from(p.x) + i128::from(q.x)) / 2) as Scalar,
                    ((i128::from(p.y) + i128::from(q.y)) / 2) as Scalar,
                )
            };
            let children = if ab >= bc && ab >= ca {
                let m = midpoint(a, b);
                if m == a || m == b {
                    None
                } else {
                    Some([[a, m, c], [m, b, c]])
                }
            } else if bc >= ab && bc >= ca {
                let m = midpoint(b, c);
                if m == b || m == c {
                    None
                } else {
                    Some([[a, b, m], [a, m, c]])
                }
            } else {
                let m = midpoint(c, a);
                if m == c || m == a {
                    None
                } else {
                    Some([[a, b, m], [m, b, c]])
                }
            };
            if let Some(children) = children {
                for child in children {
                    stack.push((child, depth + 1));
                }
            } else {
                refined.push(tri);
            }
        }
        let polygons = refined
            .into_iter()
            .filter_map(|tri| Polygon::new(Contour(tri.to_vec()), Vec::new()).normalized())
            .collect();
        let mut region = Region::from_raw(polygons);
        region.set_merged_semantics(false);
        region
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

fn two_way_midpoint(min: Scalar, max: Scalar) -> Option<Scalar> {
    if min >= max {
        return None;
    }
    Some(min + (max - min) / 2)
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
        // Axis-aligned boxes are not split further by KLayout's good-location
        // algorithm when splitting cannot reduce vertex complexity.
        let mut box_region = Region::from_shapes(vec![rect(0, 0, 50, 50)]);
        box_region.break_polygons(3, 0.0);
        assert_eq!(box_region.count(), 1);
        assert_eq!(box_region.area(), 2500.0);

        let l_shape = Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(50, 0),
                Vec2::new(50, 30),
                Vec2::new(30, 30),
                Vec2::new(30, 10),
                Vec2::new(0, 10),
            ]),
            Vec::new(),
        );
        let mut region = Region::from_shapes(vec![l_shape]);
        region.break_polygons(3, 0.0);
        assert_eq!(region.count(), 2);
        assert!(region.each().iter().all(|polygon| polygon
            .contours()
            .map(Contour::len)
            .sum::<usize>()
            == 4));
        assert_eq!(region.area(), 900.0);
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

    #[test]
    fn drc_hull_projection_and_square_match_strip_fixtures() {
        let l_shape = Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(50, 0),
                Vec2::new(50, 30),
                Vec2::new(30, 30),
                Vec2::new(30, 10),
                Vec2::new(0, 10),
            ]),
            Vec::new(),
        );
        let region = Region::from_shapes(vec![l_shape]);
        assert!(
            (region
                .drc_hull(super::super::edges::Metrics::Square, 5, 8)
                .area()
                - 1800.0)
                .abs()
                < 1e-9
        );
        assert!(
            (region
                .drc_hull(super::super::edges::Metrics::Projection, 5, 8)
                .area()
                - 1675.0)
                .abs()
                < 1e-9
        );
    }
}
