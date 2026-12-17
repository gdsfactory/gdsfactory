//! Grid sizing with a limit on each offset edge's tangential extension.
//! Unlike a limit on the radial miter length, this produces two distinct
//! endpoints (and a flat cut between them) once the limit is exceeded.

use super::{grid, union_polygons, Ring};
use crate::{Contour, Contours};
use i_overlay::i_float::float::point::FloatPoint;
type Coord = FloatPoint<f64>;

/// Offset the merged region by a signed distance in database units.
/// Modes 0 through 5 cap how far each edge extends beyond the vertex.
///
/// The operand is merged like the other polygon operations, so each
/// polygon keeps its real interiors and every hole is sized as a contour
/// of its own owner.
pub fn sized(polys: &[Contours], distance: f64, mode: u8) -> Result<Vec<Contours>, &'static str> {
    let limit = match mode {
        0 => 0.,
        1 => std::f64::consts::SQRT_2 - 1.,
        2 => 1.,
        3 => std::f64::consts::SQRT_2 + 1.,
        4 => 10.,
        5 => 100.,
        _ => return Err("corner_mode must be between 0 and 5"),
    };
    if !distance.is_finite() {
        return Err("offset distance must be finite");
    }
    let region = union_polygons(polys, false);
    if distance == 0. {
        return Ok(region);
    }
    let mut sources = Vec::new();
    let mut result = Vec::new();
    for polygon in &region {
        let start = sources.len();
        for ring in polygon.contours() {
            sources.push(offset(ring, distance, limit)?);
        }
        // Shrinking can invert part of a contour. Resolve positive winding
        // per owner so a negative loop cannot erase a neighboring island.
        result.extend(grid::positive(&sources[start..]));
    }
    if distance > 0. && result.len() > 1 {
        result = grid::union(&result);
    }
    Ok(grid::material(result, sources.iter().map(Vec::as_slice)))
}

fn offset(ring: Contour<'_>, d: f64, limit: f64) -> Result<Ring, &'static str> {
    let points = ring.points();
    let unit = |a: [i32; 2], b: [i32; 2]| {
        let delta = Coord::from(b.map(f64::from)) - Coord::from(a.map(f64::from));
        delta * delta.x.hypot(delta.y).recip()
    };
    let normal = |v: Coord| Coord::new(v.y, -v.x);
    let mut out = Vec::with_capacity(points.len());
    let mut incoming = unit(points[points.len() - 2], points[0]);
    for edge in points.windows(2) {
        let p = Coord::from(edge[0].map(f64::from));
        let mut push = |delta: Coord| {
            // Round displacements in the vertex frame so a translation
            // cannot change which way a half-unit corner is snapped.
            let x = p.x + delta.x.round();
            let y = p.y + delta.y.round();
            let valid = f64::from(i32::MIN)..=f64::from(i32::MAX);
            if !valid.contains(&x) || !valid.contains(&y) {
                return Err("sized polygon exceeds the coordinate range");
            }
            out.push([x as i32, y as i32]);
            Ok(())
        };
        let outgoing = unit(edge[0], edge[1]);
        let cross = incoming.cross_product(outgoing);
        let dot = incoming.dot_product(outgoing);
        let a = normal(incoming) * d;
        let b = normal(outgoing) * d;
        if cross * d > 0. {
            // The two shifted lines meet at |d| tan(turn/2) along
            // each tangent. Use the stable form near a reversal.
            let extent = if dot < 0. {
                d * (1. - dot) / cross
            } else {
                d * cross / (1. + dot)
            };
            let cap = d.abs() * limit;
            push(a + incoming * extent.min(cap))?;
            if extent > cap {
                push(b - outgoing * cap)?;
            }
        } else {
            // Let the overlay intersect the shifted segments. Connecting
            // through the old vertex also works when a short edge disappears.
            push(a)?;
            push(Coord::zero())?;
            push(b)?;
        }
        incoming = outgoing;
    }
    Ok(out)
}
