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

use crate::geometry::{Contour, Edge, Polygon, Scalar, Vec2};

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
    let sx = distance_x.abs().max(1.0);
    let sy = distance_y.abs().max(1.0);
    // Anisotropic sizing is isotropic sizing in coordinates normalized by
    // (|dx|, |dy|), followed by scaling back. This yields the exact edge
    // shift `(nx*dx^2, ny*dy^2) / hypot(nx*dx, ny*dy)`. A zero axis scale is
    // clamped to one DBU, which approximates KLayout's one-axis degenerate
    // sizing without dividing by zero.
    let sign = if distance_x + distance_y >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let p: Vec<[f64; 2]> = points
        .iter()
        .map(|point| [point.x as f64 * scale / sx, point.y as f64 * scale / sy])
        .collect();
    let limit = limit_for(mode);
    let d = sign * scale;
    let mut out: Vec<[i64; 2]> = Vec::with_capacity(count * 3);
    for i in 0..count {
        let prev = p[(i + count - 1) % count];
        let curr = p[i];
        let next = p[(i + 1) % count];
        let incoming = unit(prev, curr);
        let outgoing = unit(curr, next);
        let dot = incoming[0] * outgoing[0] + incoming[1] * outgoing[1];
        let cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0];
        let shift_in = [d * incoming[1], -d * incoming[0]];
        let shift_out = [d * outgoing[1], -d * outgoing[0]];
        let a = [curr[0] + shift_in[0], curr[1] + shift_in[1]];
        let b = [curr[0] + shift_out[0], curr[1] + shift_out[1]];
        let diff = [b[0] - a[0], b[1] - a[1]];
        let extent = if cross.abs() < 1e-12 {
            d
        } else {
            (diff[0] * outgoing[1] - diff[1] * outgoing[0]) / cross
        };
        let intersection = [a[0] + incoming[0] * extent, a[1] + incoming[1] * extent];
        let outer = cross * d > 0.0;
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
        let emit =
            |point: [f64; 2]| -> [i64; 2] { round_point([point[0] * sx, point[1] * sy], scale) };
        if cut && distance_x == distance_y {
            // Isotropic caps extend the exact shifted edge endpoint by the
            // perpendicular offset times the miter limit before the final
            // DBU snap.
            let cap = d.abs() * limit;
            let pa = [a[0] + incoming[0] * cap, a[1] + incoming[1] * cap];
            let pb = [b[0] - outgoing[0] * cap, b[1] - outgoing[1] * cap];
            out.push(emit(pa));
            out.push(emit(pb));
        } else if cut {
            let prev_orig = points[(i + count - 1) % count];
            let curr_orig = points[i];
            let next_orig = points[(i + 1) % count];
            let incoming_orig = unit(
                [prev_orig.x as f64, prev_orig.y as f64],
                [curr_orig.x as f64, curr_orig.y as f64],
            );
            let outgoing_orig = unit(
                [curr_orig.x as f64, curr_orig.y as f64],
                [next_orig.x as f64, next_orig.y as f64],
            );
            let normal_in_orig = [incoming_orig[1], -incoming_orig[0]];
            let normal_out_orig = [outgoing_orig[1], -outgoing_orig[0]];
            let a_int = emit(a);
            let b_int = emit(b);
            // Cap extension uses the exact perpendicular offset distance
            // applied to the integer shifted edge endpoints (KLayout's raw
            // contour is integer before the region overlay).
            let curr_fixed = [curr_orig.x as f64 * scale, curr_orig.y as f64 * scale];
            let shift_in_exact = [
                (a[0] * sx - curr_fixed[0]) / scale,
                (a[1] * sy - curr_fixed[1]) / scale,
            ];
            let shift_out_exact = [
                (b[0] * sx - curr_fixed[0]) / scale,
                (b[1] * sy - curr_fixed[1]) / scale,
            ];
            let offset_in = (shift_in_exact[0] * normal_in_orig[0]
                + shift_in_exact[1] * normal_in_orig[1])
                .abs();
            let offset_out = (shift_out_exact[0] * normal_out_orig[0]
                + shift_out_exact[1] * normal_out_orig[1])
                .abs();
            let a_dbu = [a_int[0] as f64 / scale, a_int[1] as f64 / scale];
            let b_dbu = [b_int[0] as f64 / scale, b_int[1] as f64 / scale];
            let pa = [
                a_dbu[0] + incoming_orig[0] * offset_in * limit,
                a_dbu[1] + incoming_orig[1] * offset_in * limit,
            ];
            let pb = [
                b_dbu[0] - outgoing_orig[0] * offset_out * limit,
                b_dbu[1] - outgoing_orig[1] * offset_out * limit,
            ];
            out.push(round_point([pa[0] * scale, pa[1] * scale], scale));
            out.push(round_point([pb[0] * scale, pb[1] * scale], scale));
        } else if outer || cross.abs() < 1e-12 {
            out.push(emit(intersection));
        } else {
            // At a reflex corner the offset edges diverge. KLayout keeps the
            // two shifted edge endpoints and the original corner in the raw
            // offset contour; the positive overlay then resolves the
            // self-overlap to the outer boundary.
            out.push(emit(a));
            out.push(emit(curr));
            out.push(emit(b));
        }
    }
    out
}

/// Rounds a fixed-point contour point back to the integer DBU lattice (and
/// returns it in fixed-point units). KLayout's raw `Polygon.sized` output is
/// already integer DBU before the region overlay resolves self-overlaps.
fn round_point(point: [f64; 2], scale: f64) -> [i64; 2] {
    let scale_i = scale as i64;
    let snap_coord = |value: f64| {
        let fixed = value.round() as i64;
        i64::from(snap(fixed, scale_i)).saturating_mul(scale_i)
    };
    [snap_coord(point[0]), snap_coord(point[1])]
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

fn offset_contour_zero_axis(
    contour: &Contour,
    dx: Scalar,
    dy: Scalar,
    scale: f64,
) -> Vec<[i64; 2]> {
    let points = contour.points();
    let count = points.len();
    if count < 3 {
        return Vec::new();
    }
    let dxf = dx as f64;
    let dyf = dy as f64;
    let shifted_point = |index: usize| -> ([f64; 2], [f64; 2]) {
        let a = points[index];
        let b = points[(index + 1) % count];
        let ux = b.x as f64 - a.x as f64;
        let uy = b.y as f64 - a.y as f64;
        let len = ux.hypot(uy);
        let (ux, uy) = if len == 0.0 {
            (0.0, 0.0)
        } else {
            (ux / len, uy / len)
        };
        let nx = uy;
        let ny = -ux;
        let denom = (nx * dxf).hypot(ny * dyf);
        let (sx, sy) = if denom == 0.0 {
            (0.0, 0.0)
        } else {
            (nx * dxf * dxf.abs() / denom, ny * dyf * dyf.abs() / denom)
        };
        ([a.x as f64 + sx, a.y as f64 + sy], [ux, uy])
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let prev = (i + count - 1) % count;
        let (a, u) = shifted_point(prev);
        let (b, v) = shifted_point(i);
        let cross = u[0] * v[1] - u[1] * v[0];
        let p = if cross.abs() < 1e-12 {
            b
        } else {
            let d = [b[0] - a[0], b[1] - a[1]];
            let t = (d[0] * v[1] - d[1] * v[0]) / cross;
            [a[0] + u[0] * t, a[1] + u[1] * t]
        };
        let scale_i = scale as i64;
        out.push([p[0].round() as i64 * scale_i, p[1].round() as i64 * scale_i]);
    }
    out
}

fn size_region(region: &Region, dx: Scalar, dy: Scalar, mode: u32) -> Region {
    if dx == 0 && dy == 0 {
        return region.clone();
    }
    if dx == 0 && dy > 0 {
        // One-axis growth is a Minkowski sum with a vertical segment; this
        // preserves convex corners and projects slanted edges exactly.
        let grown = region
            .minkowski_edge(Edge::new(Vec2::new(0, -dy), Vec2::new(0, dy)))
            .merged();
        let mut grown = grown;
        grown.set_merged_semantics(true);
        return grown;
    }
    if dy == 0 && dx > 0 {
        let grown = region
            .minkowski_edge(Edge::new(Vec2::new(-dx, 0), Vec2::new(dx, 0)))
            .merged();
        let mut grown = grown;
        grown.set_merged_semantics(true);
        return grown;
    }
    let scale = choose_scale(region, i128::from(dx).abs() + i128::from(dy).abs());
    let scale_f = scale as f64;
    let mut shapes = Vec::new();
    let zero_axis = dx == 0 || dy == 0;
    for polygon in region.each_merged() {
        let mut paths = Vec::with_capacity(1 + polygon.holes.len());
        if zero_axis {
            paths.push(offset_contour_zero_axis(&polygon.outer, dx, dy, scale_f));
            for hole in &polygon.holes {
                paths.push(offset_contour_zero_axis(hole, dx, dy, scale_f));
            }
        } else {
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
        let mut applied_x = 0_i128;
        let mut applied_y = 0_i128;
        for step in 1..=steps {
            let target_x = (i128::from(dx) * step as i128 + steps as i128 - 1) / steps as i128;
            let target_y = (i128::from(dy) * step as i128 + steps as i128 - 1) / steps as i128;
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
        let mut applied_x = 0_i128;
        let mut applied_y = 0_i128;
        for step in 1..=steps {
            let target_x = (i128::from(dx) * step as i128 + steps as i128 - 1) / steps as i128;
            let target_y = (i128::from(dy) * step as i128 + steps as i128 - 1) / steps as i128;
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
    fn one_axis_zero_sizing_matches_klayout() {
        let box_region = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let grown_x = box_region.sized_xy(0, 2, 2);
        assert_eq!(grown_x.bounding_box().min, Vec2::new(0, -2));
        assert_eq!(grown_x.bounding_box().max, Vec2::new(10, 12));
        assert_eq!(grown_x.area(), 140.0);
        let shrunk_y = box_region.sized_xy(0, -2, 2);
        assert_eq!(shrunk_y.bounding_box().min, Vec2::new(0, 2));
        assert_eq!(shrunk_y.bounding_box().max, Vec2::new(10, 8));
        assert_eq!(shrunk_y.area(), 60.0);
        let triangle = Region::from_shapes(vec![Polygon::new(
            Contour(vec![Vec2::new(0, 0), Vec2::new(10, 0), Vec2::new(0, 10)]),
            Vec::new(),
        )]);
        assert_eq!(triangle.sized_xy(0, 2, 2).area(), 90.0);
    }

    #[test]
    fn zero_sizing_is_a_noop() {
        let region = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let unchanged = region.sized(0, 0);
        assert_eq!(unchanged.bounding_box(), region.bounding_box());
        assert_eq!(unchanged.area(), 100.0);
        let internal = Region::from_shapes(vec![rect(0, 0, 20, 20), rect(10, 10, 30, 30)]);
        let stepped = internal.sized_outside(&region, 2, 2, 3, 0).unwrap();
        assert!(stepped.area() >= 0.0);
    }

    #[test]
    fn incremental_sizing_uses_ceiling_step_targets() {
        let outer = Region::from_shapes(vec![rect(0, 0, 100, 100)]);
        let inner = Region::from_shapes(vec![rect(20, 20, 80, 80)]);
        let stepped = outer.sized_outside(&inner, 5, 5, 2, 0).unwrap();
        assert_eq!(stepped.area(), 8450.0);
        let stepped3 = outer.sized_outside(&inner, 5, 5, 3, 0).unwrap();
        assert_eq!(stepped3.area(), 8468.0);
        let stepped5 = outer.sized_outside(&inner, 5, 5, 5, 0).unwrap();
        assert_eq!(stepped5.area(), 8498.0);
    }

    #[test]
    fn anisotropic_sizing_uses_normalized_offsets() {
        let triangle = Polygon::new(
            Contour(vec![Vec2::new(0, 0), Vec2::new(100, 0), Vec2::new(0, 100)]),
            Vec::new(),
        );
        let region = Region::from_shapes(vec![triangle]);
        let grown = region.sized_xy(1, 2, 0);
        // KLayout oracle fixture: triangle (0,0;100,0;0,100) sized(1,2,0).
        assert_eq!(grown.bounding_box().min, Vec2::new(-1, -2));
        assert_eq!(grown.bounding_box().max, Vec2::new(100, 102));
        assert!((grown.area() - 5502.0).abs() < 1e-9);
    }

    #[test]
    fn isotropic_sizing_corner_modes_match_klayout_fixtures() {
        let trap = Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(10, 0),
                Vec2::new(8, 4),
                Vec2::new(0, 4),
            ]),
            Vec::new(),
        );
        let region = Region::from_shapes(vec![trap]);
        let sized = region.sized(1, 3);
        assert_eq!(sized.bounding_box().min, Vec2::new(-1, -1));
        assert_eq!(sized.bounding_box().max, Vec2::new(12, 5));
        assert!((sized.area() - 69.0).abs() < 1e-9);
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
