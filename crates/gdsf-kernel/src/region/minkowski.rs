//! Minkowski sum of a region with an edge, polygon, box or trace.

use crate::geometry::{Bbox, Contour, Edge, Polygon, Scalar, Vec2};

use super::Region;

pub(crate) fn triangulate(polygon: &Polygon) -> Vec<[Vec2; 3]> {
    let Some(polygon) = polygon.normalized() else {
        return Vec::new();
    };
    let mut vertices: Vec<f64> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    for (index, contour) in polygon.contours().enumerate() {
        if index > 0 {
            starts.push(vertices.len() / 2);
        }
        for point in contour.iter() {
            vertices.push(point.x as f64);
            vertices.push(point.y as f64);
        }
    }
    let Ok(indices) = earcutr::earcut(&vertices, &starts, 2) else {
        return Vec::new();
    };
    let mut triangles = Vec::with_capacity(indices.len() / 3);
    for triangle in indices.as_chunks::<3>().0 {
        let mut points = [Vec2::ZERO; 3];
        for (slot, &index) in triangle.iter().enumerate() {
            let x = vertices[2 * index].round() as Scalar;
            let y = vertices[2 * index + 1].round() as Scalar;
            points[slot] = Vec2::new(x, y);
        }
        if points[0] != points[1] && points[1] != points[2] && points[0] != points[2] {
            triangles.push(points);
        }
    }
    triangles
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn convex_hull(mut points: Vec<[f64; 2]>) -> Vec<Vec2> {
    points.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    points.dedup();
    if points.len() < 3 {
        return points
            .into_iter()
            .map(|p| Vec2::new(p[0].round() as Scalar, p[1].round() as Scalar))
            .collect();
    }
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for point in &points {
        while lower.len() >= 2
            && cross(lower[lower.len() - 2], lower[lower.len() - 1], *point) <= 0.0
        {
            lower.pop();
        }
        lower.push(*point);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for point in points.iter().rev() {
        while upper.len() >= 2
            && cross(upper[upper.len() - 2], upper[upper.len() - 1], *point) <= 0.0
        {
            upper.pop();
        }
        upper.push(*point);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
        .into_iter()
        .map(|p| Vec2::new(p[0].round() as Scalar, p[1].round() as Scalar))
        .collect()
}

fn sum_pieces(a: &[Vec2], b: &[Vec2]) -> Option<Polygon> {
    let mut sums = Vec::with_capacity(a.len().max(1) * b.len().max(1));
    for pa in a {
        for pb in b {
            sums.push([pa.x as f64 + pb.x as f64, pa.y as f64 + pb.y as f64]);
        }
    }
    let hull = convex_hull(sums);
    if hull.len() < 3 {
        return None;
    }
    Some(Polygon::new(Contour(hull), Vec::new()))
}

fn convex_pieces(polygon: &Polygon) -> Vec<Vec<Vec2>> {
    triangulate(polygon)
        .into_iter()
        .map(|triangle| triangle.to_vec())
        .collect()
}

impl Region {
    /// Minkowski sum with an edge.
    pub fn minkowski_edge(&self, edge: Edge) -> Region {
        self.minkowski_pieces(vec![vec![edge.start, edge.end]])
    }

    /// Minkowski sum with a polygon.
    pub fn minkowski_polygon(&self, polygon: &Polygon) -> Region {
        self.minkowski_pieces(convex_pieces(polygon))
    }

    /// Minkowski sum with a box.
    pub fn minkowski_box(&self, bbox: Bbox) -> Region {
        if bbox.is_empty() {
            return Region::empty();
        }
        self.minkowski_pieces(vec![vec![
            Vec2::new(bbox.min.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.max.y),
            Vec2::new(bbox.min.x, bbox.max.y),
        ]])
    }

    /// Minkowski sum with a point trace (open polyline of segments).
    pub fn minkowski_trace(&self, points: &[Vec2]) -> Region {
        let mut pieces = Vec::new();
        if points.len() == 1 {
            pieces.push(vec![points[0]]);
        }
        for pair in points.windows(2) {
            if pair[0] == pair[1] {
                pieces.push(vec![pair[0]]);
            } else {
                pieces.push(vec![pair[0], pair[1]]);
            }
        }
        self.minkowski_pieces(pieces)
    }

    fn minkowski_pieces(&self, operands: Vec<Vec<Vec2>>) -> Region {
        let mut result = Vec::new();
        for source in self.each_merged() {
            let mut source_pieces = Vec::new();
            let source_points = source.outer.points();
            let convex_source = source.holes.is_empty() && source_points.len() >= 3 && {
                let mut sign = 0_i128;
                let mut convex = true;
                for index in 0..source_points.len() {
                    let a = source_points[index];
                    let b = source_points[(index + 1) % source_points.len()];
                    let c = source_points[(index + 2) % source_points.len()];
                    let cross = (i128::from(b.x) - i128::from(a.x))
                        * (i128::from(c.y) - i128::from(b.y))
                        - (i128::from(b.y) - i128::from(a.y)) * (i128::from(c.x) - i128::from(b.x));
                    if cross == 0 {
                        continue;
                    }
                    let current = cross.signum();
                    if sign == 0 {
                        sign = current;
                    } else if sign != current {
                        convex = false;
                        break;
                    }
                }
                convex && sign != 0
            };
            if convex_source {
                let vertices: Vec<Vec2> = source_points.to_vec();
                for operand in &operands {
                    if let Some(polygon) = sum_pieces(&vertices, operand) {
                        source_pieces.push(polygon);
                    }
                }
            } else {
                for triangle in triangulate(source) {
                    let triangle = [triangle[0], triangle[1], triangle[2]];
                    for operand in &operands {
                        if let Some(polygon) = sum_pieces(&triangle, operand) {
                            source_pieces.push(polygon);
                        }
                    }
                }
            }
            if source_pieces.len() == 1 {
                result.push(source_pieces.remove(0));
            } else if !source_pieces.is_empty() {
                result.extend(super::merge_polygons(&source_pieces, false));
            }
        }
        Region::from_raw(result)
    }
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
    fn minkowski_with_edge_and_box() {
        let region = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let edge = region.minkowski_edge(Edge::new(Vec2::new(0, 0), Vec2::new(5, 0)));
        assert_eq!(edge.area(), 150.0);
        assert_eq!(edge.bounding_box().min, Vec2::new(0, 0));
        assert_eq!(edge.bounding_box().max, Vec2::new(15, 10));

        let boxed = region.minkowski_box(Bbox {
            min: Vec2::new(0, 0),
            max: Vec2::new(2, 3),
        });
        assert_eq!(boxed.area(), 156.0);
        assert_eq!(boxed.bounding_box().max, Vec2::new(12, 13));
    }
}
