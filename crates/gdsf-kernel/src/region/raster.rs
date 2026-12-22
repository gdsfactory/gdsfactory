//! Area-coverage rasterizer.

use crate::geometry::{Polygon, Vec2};

use super::Region;

fn clip_ring(ring: &[Vec2], x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<(f64, f64)> {
    let mut points: Vec<(f64, f64)> = ring.iter().map(|p| (p.x as f64, p.y as f64)).collect();
    let clip = |points: Vec<(f64, f64)>,
                inside: &dyn Fn((f64, f64)) -> bool,
                intersect: &dyn Fn((f64, f64), (f64, f64)) -> (f64, f64)|
     -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        if points.is_empty() {
            return out;
        }
        let mut prev = *points.last().unwrap();
        let mut prev_inside = inside(prev);
        for point in points {
            let point_inside = inside(point);
            if point_inside {
                if !prev_inside {
                    out.push(intersect(prev, point));
                }
                out.push(point);
            } else if prev_inside {
                out.push(intersect(prev, point));
            }
            prev = point;
            prev_inside = point_inside;
        }
        out
    };
    points = clip(points, &|p| p.0 >= x0, &|a, b| {
        let t = (x0 - a.0) / (b.0 - a.0);
        (x0, a.1 + t * (b.1 - a.1))
    });
    points = clip(points, &|p| p.0 <= x1, &|a, b| {
        let t = (x1 - a.0) / (b.0 - a.0);
        (x1, a.1 + t * (b.1 - a.1))
    });
    points = clip(points, &|p| p.1 >= y0, &|a, b| {
        let t = (y0 - a.1) / (b.1 - a.1);
        (a.0 + t * (b.0 - a.0), y0)
    });
    clip(points, &|p| p.1 <= y1, &|a, b| {
        let t = (y1 - a.1) / (b.1 - a.1);
        (a.0 + t * (b.0 - a.0), y1)
    })
}

fn ring_area(points: &[(f64, f64)]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        sum += a.0 * b.1 - a.1 * b.0;
    }
    sum.abs() / 2.0
}

fn polygon_clipped_area(polygon: &Polygon, x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let outer = ring_area(&clip_ring(polygon.outer.points(), x0, y0, x1, y1));
    let holes: f64 = polygon
        .holes
        .iter()
        .map(|hole| ring_area(&clip_ring(hole.points(), x0, y0, x1, y1)))
        .sum();
    (outer - holes).max(0.0)
}

impl Region {
    /// Rasterizes the raw polygons into an `ny x nx` grid of covered areas.
    ///
    /// Row 0 is the bottom row.
    pub fn rasterize(
        &self,
        origin: Vec2,
        pixel_size: (f64, f64),
        nx: usize,
        ny: usize,
    ) -> Vec<Vec<f64>> {
        self.rasterize_with_distance(origin, pixel_size, pixel_size, nx, ny)
    }

    /// Rasterizes with separate pixel size and pixel step distance.
    pub fn rasterize_with_distance(
        &self,
        origin: Vec2,
        pixel_distance: (f64, f64),
        pixel_size: (f64, f64),
        nx: usize,
        ny: usize,
    ) -> Vec<Vec<f64>> {
        let mut result = vec![vec![0.0_f64; nx]; ny];
        let ox = origin.x as f64;
        let oy = origin.y as f64;
        let (sx, sy) = pixel_size;
        let (dx, dy) = pixel_distance;
        if nx == 0 || ny == 0 || sx <= 0.0 || sy <= 0.0 || dx <= 0.0 || dy <= 0.0 {
            return result;
        }
        for polygon in self.each() {
            let bbox = polygon.bounding_box();
            if bbox.is_empty() {
                continue;
            }
            let i0 = (((bbox.min.x as f64 - ox) / dx).floor() as i64).max(0) as usize;
            let i1 = (((bbox.max.x as f64 - ox) / dx).ceil() as i64).min(nx as i64) as usize;
            let j0 = (((bbox.min.y as f64 - oy) / dy).floor() as i64).max(0) as usize;
            let j1 = (((bbox.max.y as f64 - oy) / dy).ceil() as i64).min(ny as i64) as usize;
            for j in j0..j1 {
                let y0 = oy + j as f64 * dy;
                let y1 = y0 + sy;
                for i in i0..i1 {
                    let x0 = ox + i as f64 * dx;
                    let x1 = x0 + sx;
                    let area = polygon_clipped_area(polygon, x0, y0, x1, y1);
                    if area > 0.0 {
                        result[j][i] += area;
                    }
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Contour;

    #[test]
    fn rasterize_counts_half_open_pixels() {
        let region = Region::from_raw(vec![Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(10, 0),
                Vec2::new(10, 10),
                Vec2::new(0, 10),
            ]),
            Vec::new(),
        )]);
        let image = region.rasterize(Vec2::ZERO, (10.0, 10.0), 2, 2);
        assert_eq!(image[0][0], 100.0);
        assert_eq!(image[0][1], 0.0);
    }
}
