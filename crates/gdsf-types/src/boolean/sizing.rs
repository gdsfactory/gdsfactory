//! Grid sizing with a limit on each offset edge's tangential extension.
//! Unlike a limit on the radial miter length, this produces two distinct
//! endpoints (and a flat cut between them) once the limit is exceeded.

use super::{material, operand, union_all, FillRule};
use crate::Contours;
use geo::orient::Direction;
use geo::{BooleanOps, Coord, LineString, MultiPolygon, Orient, Polygon};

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
    let empty = MultiPolygon::new(Vec::new());
    let region = operand(polys, false).orient(Direction::Default);
    if distance == 0. {
        return Ok(material(region, false));
    }
    let mut result = Vec::new();
    for poly in &region {
        let mut paths = Vec::new();
        for ring in std::iter::once(poly.exterior()).chain(poly.interiors()) {
            paths.push(Polygon::new(offset(ring, distance, limit)?, Vec::new()));
        }
        // An inward turn can invert part of the path. Remove negative
        // windings per polygon so they cannot erase a neighboring island.
        result.extend(MultiPolygon(paths).union_with_fill_rule(&empty, FillRule::Positive));
    }
    Ok(material(
        if distance > 0. && result.len() > 1 {
            union_all(&result)
        } else {
            MultiPolygon(result)
        },
        false,
    ))
}

fn offset(ring: &LineString, d: f64, limit: f64) -> Result<LineString, &'static str> {
    // Merge intersections can be fractional. Size the grid contour,
    // discarding edges that collapse to a single database point.
    let mut points: Vec<_> = ring
        .0
        .iter()
        .map(|p| Coord {
            x: p.x.round(),
            y: p.y.round(),
        })
        .collect();
    points.dedup();
    let ring = LineString::new(points);
    if ring.0.len() < 4 {
        return Ok(LineString::new(Vec::new()));
    }
    let unit = |delta: Coord| delta / delta.x.hypot(delta.y);
    let normal = |v: Coord| Coord { x: v.y, y: -v.x };
    let mut out = Vec::with_capacity(ring.0.len());
    let mut push = |p: Coord| {
        let snapped = Coord {
            x: p.x.round(),
            y: p.y.round(),
        };
        let valid = f64::from(i32::MIN)..=f64::from(i32::MAX);
        if !valid.contains(&snapped.x) || !valid.contains(&snapped.y) {
            return Err("sized polygon exceeds the coordinate range");
        }
        out.push(snapped);
        Ok(())
    };
    let last = ring.lines().last().ok_or("empty sizing contour")?;
    let mut incoming = unit(last.delta());
    for edge in ring.lines() {
        let p = edge.start;
        let outgoing = unit(edge.delta());
        let cross = incoming.x * outgoing.y - incoming.y * outgoing.x;
        let dot = incoming.x * outgoing.x + incoming.y * outgoing.y;
        let a = p + normal(incoming) * d;
        let b = p + normal(outgoing) * d;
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
            push(p)?;
            push(b)?;
        }
        incoming = outgoing;
    }
    Ok(LineString::new(out))
}
