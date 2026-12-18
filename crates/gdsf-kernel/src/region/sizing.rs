//! Region sizing (biasing) with KLayout's six corner cutoff modes.
//!
//! The offset is built at a fixed-point scale so diagonal corners keep
//! sub-DBU precision until the final snap. Concave/reflex corners carry the
//! original vertex through the overlay; i_overlay's positive fill resolves the
//! self-intersections per owner.

use i_overlay::core::fill_rule::FillRule as CoreFillRule;
use i_overlay::core::overlay::{IntOverlayOptions, Overlay, ShapeType};
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::i_float::int::point::IntPoint;

use crate::geometry::{Contour, Polygon, Scalar, Vec2};

use super::Region;

const MODE_LIMITS: [f64; 6] = [
    0.0,
    std::f64::consts::SQRT_2 - 1.0,
    1.0,
    std::f64::consts::SQRT_2 + 1.0,
    10.0,
    100.0,
];

fn limit_for(mode: u32) -> f64 {
    MODE_LIMITS.get(mode as usize).copied().unwrap_or(100.0)
}

fn choose_scale(region: &Region, distance: i128) -> i64 {
    let mut max_abs = distance.abs().max(1);
    for polygon in region.each_merged() {
        for contour in polygon.contours() {
            for point in contour.iter() {
                max_abs = max_abs.max(i128::from(point.x).abs());
                max_abs = max_abs.max(i128::from(point.y).abs());
            }
        }
    }
    // Keep generous room for offset construction and i_overlay's internal
    // cross products.
    let budget = i128::from(i64::MAX / 32);
    let mut scale = 1_i128 << 30;
    while scale > 1 && max_abs.saturating_mul(scale) > budget {
        scale >>= 1;
    }
    scale as i64
}

fn unit(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let length = dx.hypot(dy);
    if length == 0.0 {
        [0.0, 0.0]
    } else {
        [dx / length, dy / length]
    }
}

fn offset_contour(
    contour: &Contour,
    distance_x: f64,
    distance_y: f64,
    mode: u32,
    scale: f64,
) -> Vec<[i64; 2]> {
    let points = contour.points();
    let count = points.len();
    if count < 3 {
        return Vec::new();
    }
    let p: Vec<[f64; 2]> = points
        .iter()
        .map(|point| [point.x as f64 * scale, point.y as f64 * scale])
        .collect();
    let isotropic = distance_x == distance_y;
    let limit = limit_for(mode);
    let dx = distance_x * scale;
    let dy = distance_y * scale;
    let d = if isotropic { dx } else { (dx + dy) / 2.0 };
    let mut out: Vec<[i64; 2]> = Vec::with_capacity(count * 3);
    for i in 0..count {
        let prev = p[(i + count - 1) % count];
        let curr = p[i];
        let next = p[(i + 1) % count];
        let incoming = unit(prev, curr);
        let outgoing = unit(curr, next);
        let dot = incoming[0] * outgoing[0] + incoming[1] * outgoing[1];
        let cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
        // KLayout offsets integer edges by the rounded normal vector, not by
        // the exact perpendicular: a 45-degree edge moves by two integer
        // units per DBU of bias.
        let shift_in_dbu = [
            (distance_x * incoming[1]).round(),
            (-distance_y * incoming[0]).round(),
        ];
        let shift_out_dbu = [
            (distance_x * outgoing[1]).round(),
            (-distance_y * outgoing[0]).round(),
        ];
        let shift_in = [shift_in_dbu[0] * scale, shift_in_dbu[1] * scale];
        let shift_out = [shift_out_dbu[0] * scale, shift_out_dbu[1] * scale];
        let normal_in = [incoming[1], -incoming[0]];
        let normal_out = [outgoing[1], -outgoing[0]];
        let offset_in = (shift_in_dbu[0] * normal_in[0] + shift_in_dbu[1] * normal_in[1]).abs();
        let offset_out =
            (shift_out_dbu[0] * normal_out[0] + shift_out_dbu[1] * normal_out[1]).abs();
        let a = [curr[0] + shift_in[0], curr[1] + shift_in[1]];
        let b = [curr[0] + shift_out[0], curr[1] + shift_out[1]];
        let diff = [b[0] - a[0], b[1] - a[1]];
        let extent = if cross.abs() < 1e-12 {
            d
        } else {
            (diff[0] * outgoing[1] - diff[1] * outgoing[0]) / cross
        };
        let intersection = [a[0] + incoming[0] * extent, a[1] + incoming[1] * extent];
        let outer = cross * (dx + dy) > 0.0;
        let cutoff_degrees = match mode {
            0 => 0.0,
            1 => 45.0,
            2 => 90.0,
            3 => 135.0,
            4 => 168.0,
            _ => 179.0,
        };
        let turn_degrees = dot.clamp(-1.0, 1.0).acos().to_degrees();
        let cut = outer && turn_degrees > cutoff_degrees;
        if cut {
            let cap_in = offset_in * limit * scale;
            let cap_out = offset_out * limit * scale;
            out.push(round_point([
                a[0] + incoming[0] * cap_in,
                a[1] + incoming[1] * cap_in,
            ]));
            out.push(round_point([
                b[0] - outgoing[0] * cap_out,
                b[1] - outgoing[1] * cap_out,
            ]));
        } else {
            out.push(round_point(intersection));
        }
    }
    out
}

fn round_point(point: [f64; 2]) -> [i64; 2] {
    [point[0].round() as i64, point[1].round() as i64]
}

fn positive(paths: &[Vec<[i64; 2]>]) -> Vec<Vec<Vec<[i64; 2]>>> {
    let capacity: usize = paths.iter().map(Vec::len).sum();
    let mut overlay =
        Overlay::<i64>::new_custom(capacity, IntOverlayOptions::ogc(), Default::default());
    for path in paths {
        if path.len() < 3 {
            continue;
        }
        overlay.add_path_iter(
            path.iter().map(|point| IntPoint::new(point[0], point[1])),
            ShapeType::Subject,
        );
    }
    overlay
        .overlay(OverlayRule::Subject, CoreFillRule::Positive)
        .into_iter()
        .map(|shape| {
            shape
                .into_iter()
                .map(|ring| ring.into_iter().map(|point| [point.x, point.y]).collect())
                .collect()
        })
        .collect()
}

fn union_shapes(shapes: &[Vec<Vec<[i64; 2]>>]) -> Vec<Vec<Vec<[i64; 2]>>> {
    if shapes.len() <= 1 {
        return shapes.to_vec();
    }
    let mut overlay = Overlay::<i64>::new_custom(0, IntOverlayOptions::ogc(), Default::default());
    for shape in shapes {
        overlay.add_source(&to_shape(shape), ShapeType::Subject);
    }
    overlay
        .overlay(OverlayRule::Union, CoreFillRule::NonZero)
        .into_iter()
        .map(|shape| {
            shape
                .into_iter()
                .map(|ring| ring.into_iter().map(|p| [p.x, p.y]).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn to_shape(shape: &[Vec<[i64; 2]>]) -> Vec<Vec<IntPoint<i64>>> {
    shape
        .iter()
        .map(|ring| ring.iter().map(|p| IntPoint::new(p[0], p[1])).collect())
        .collect()
}

fn snap(value: i64, scale: i64) -> Scalar {
    let unit = i128::from(scale);
    let v = i128::from(value);
    let half = unit / 2;
    let snapped = if v >= 0 {
        (v + half).div_euclid(unit)
    } else {
        -((-v + half).div_euclid(unit))
    };
    snapped as Scalar
}

fn materialize(shapes: &[Vec<Vec<[i64; 2]>>], scale: i64) -> Vec<Polygon> {
    let mut result = Vec::new();
    for shape in shapes {
        let mut contours = shape.iter().map(|ring| {
            let mut points: Vec<Vec2> = ring
                .iter()
                .map(|p| Vec2::new(snap(p[0], scale), snap(p[1], scale)))
                .collect();
            points.dedup();
            if points.first() == points.last() {
                points.pop();
            }
            Contour(points)
        });
        let Some(outer) = contours.next() else {
            continue;
        };
        if outer.len() < 3 {
            continue;
        }
        let holes: Vec<Contour> = contours.filter(|hole| hole.len() >= 3).collect();
        let polygon = Polygon::new(outer, holes);
        if let Some(polygon) = polygon.normalized() {
            result.push(polygon);
        }
    }
    result
}

fn size_region(region: &Region, dx: Scalar, dy: Scalar, mode: u32) -> Region {
    let scale = choose_scale(region, i128::from(dx).abs() + i128::from(dy).abs());
    let scale_f = scale as f64;
    let mut shapes = Vec::new();
    for polygon in region.each_merged() {
        let mut paths = Vec::with_capacity(1 + polygon.holes.len());
        paths.push(offset_contour(
            &polygon.outer,
            dx as f64,
            dy as f64,
            mode,
            scale_f,
        ));
        for hole in &polygon.holes {
            paths.push(offset_contour(hole, dx as f64, dy as f64, mode, scale_f));
        }
        let mut owner_shapes = positive(&paths);
        if dx >= 0 && dy >= 0 && owner_shapes.len() > 1 {
            owner_shapes = union_shapes(&owner_shapes);
        }
        shapes.extend(owner_shapes);
    }
    let polygons = materialize(&shapes, scale);
    let mut result = Region::from_raw(polygons);
    result.set_merged_semantics(true);
    result.merged_state_reset(false);
    result
}

impl Region {
    /// Applies KLayout-style isotropic sizing in place.
    pub fn size(&mut self, d: Scalar, mode: u32) -> &mut Self {
        let result = size_region(self, d, d, mode);
        *self = result;
        self
    }

    /// Returns an isotropically sized copy.
    pub fn sized(&self, d: Scalar, mode: u32) -> Self {
        size_region(self, d, d, mode)
    }

    /// Applies KLayout-style anisotropic sizing in place.
    pub fn size_xy(&mut self, dx: Scalar, dy: Scalar, mode: u32) -> &mut Self {
        let result = size_region(self, dx, dy, mode);
        *self = result;
        self
    }

    /// Returns an anisotropically sized copy.
    pub fn sized_xy(&self, dx: Scalar, dy: Scalar, mode: u32) -> Self {
        size_region(self, dx, dy, mode)
    }

    /// Incremental sizing clipped inside `inside`.
    pub fn sized_inside(
        &self,
        inside: &Region,
        dx: Scalar,
        dy: Scalar,
        steps: usize,
        mode: u32,
    ) -> Result<Self, &'static str> {
        if dx < 0 || dy < 0 {
            return Err("sized_inside does not make sense with negative sizing");
        }
        let steps = steps.max(1);
        let mut current = self.clone();
        let mut applied_x = 0_i64;
        let mut applied_y = 0_i64;
        for step in 1..=steps {
            let target_x = i64::from(dx) * step as i64 / steps as i64;
            let target_y = i64::from(dy) * step as i64 / steps as i64;
            let step_dx = (target_x - applied_x) as Scalar;
            let step_dy = (target_y - applied_y) as Scalar;
            applied_x = target_x;
            applied_y = target_y;
            current = current
                .sized_xy(step_dx, step_dy, mode)
                .intersection(inside);
        }
        Ok(current)
    }

    /// Incremental sizing clipped outside `outside`.
    pub fn sized_outside(
        &self,
        outside: &Region,
        dx: Scalar,
        dy: Scalar,
        steps: usize,
        mode: u32,
    ) -> Result<Self, &'static str> {
        if dx < 0 || dy < 0 {
            return Err("sized_outside does not make sense with negative sizing");
        }
        let steps = steps.max(1);
        let mut current = self.clone();
        let mut applied_x = 0_i64;
        let mut applied_y = 0_i64;
        for step in 1..=steps {
            let target_x = i64::from(dx) * step as i64 / steps as i64;
            let target_y = i64::from(dy) * step as i64 / steps as i64;
            let step_dx = (target_x - applied_x) as Scalar;
            let step_dy = (target_y - applied_y) as Scalar;
            applied_x = target_x;
            applied_y = target_y;
            current = current.sized_xy(step_dx, step_dy, mode).difference(outside);
        }
        Ok(current)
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
    fn isotropic_sizing_handles_growth_and_shrink_on_a_box() {
        let region = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let grown = region.sized(2, 2);
        assert_eq!(grown.bounding_box().min, Vec2::new(-2, -2));
        assert_eq!(grown.bounding_box().max, Vec2::new(12, 12));
        assert!((grown.area() - 196.0).abs() < 1e-9);
        let shrunk = region.sized(-1, 2);
        assert_eq!(shrunk.bounding_box().min, Vec2::new(1, 1));
        assert_eq!(shrunk.bounding_box().max, Vec2::new(9, 9));
    }

    #[test]
    fn sizing_keeps_a_hole_inside_its_outer() {
        let outer = Contour(vec![
            Vec2::new(0, 0),
            Vec2::new(20, 0),
            Vec2::new(20, 20),
            Vec2::new(0, 20),
        ]);
        let hole = Contour(vec![
            Vec2::new(5, 5),
            Vec2::new(5, 15),
            Vec2::new(15, 15),
            Vec2::new(15, 5),
        ]);
        let region = Region::from_shapes(vec![Polygon::new(outer, vec![hole])]);
        let grown = region.sized(1, 2);
        assert_eq!(grown.bounding_box().min, Vec2::new(-1, -1));
        assert!(grown.area() > 300.0);
        let shrunk = region.sized(-1, 2);
        assert_eq!(shrunk.bounding_box().min, Vec2::new(1, 1));
    }
}
