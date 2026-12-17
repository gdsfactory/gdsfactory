//! Point-in-polygon classification.

use super::predicates::{orient2d, point_on_segment, Orientation};
use super::{Edge, Polygon, Vec2};

/// Where a point lies relative to a polygon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointLocation {
    /// Strictly inside the polygon.
    Inside,
    /// On the boundary of the outer contour or a hole, or outside entirely.
    Outside,
    /// On a boundary edge or vertex.
    Boundary,
}

/// Classifies `point` against `polygon`.
///
/// The outer contour and all holes are considered: a point inside a hole is
/// [`PointLocation::Outside`], and a point on a hole boundary is
/// [`PointLocation::Boundary`]. Boundary wins over inside or outside.
#[must_use]
pub fn point_in_polygon(polygon: &Polygon, point: Vec2) -> PointLocation {
    match point_in_ring(&polygon.outer.0, point) {
        PointLocation::Inside => {}
        other => return other,
    }
    for hole in &polygon.holes {
        match point_in_ring(&hole.0, point) {
            PointLocation::Inside => return PointLocation::Outside,
            PointLocation::Boundary => return PointLocation::Boundary,
            PointLocation::Outside => {}
        }
    }
    PointLocation::Inside
}

/// Whether `point` is inside the polygon or on its boundary.
#[must_use]
pub fn contains(polygon: &Polygon, point: Vec2) -> bool {
    point_in_polygon(polygon, point) != PointLocation::Outside
}

/// Classifies a point against one ring, using an exact winding-number walk.
pub(crate) fn point_in_ring(ring: &[Vec2], point: Vec2) -> PointLocation {
    let count = ring.len();
    if count < 3 {
        return PointLocation::Outside;
    }

    for i in 0..count {
        let edge = Edge::new(ring[i], ring[(i + 1) % count]);
        if point_on_segment(point, edge) {
            return PointLocation::Boundary;
        }
    }

    let mut winding = 0_i32;
    for i in 0..count {
        let a = ring[i];
        let b = ring[(i + 1) % count];
        let orientation = orient2d(a, b, point);
        if a.y <= point.y {
            if b.y > point.y && orientation == Orientation::CounterClockwise {
                winding += 1;
            }
        } else if b.y <= point.y && orientation == Orientation::Clockwise {
            winding -= 1;
        }
    }
    if winding == 0 {
        PointLocation::Outside
    } else {
        PointLocation::Inside
    }
}
