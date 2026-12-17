//! Polygons as one outer contour with zero or more holes.

use super::predicates::{orient2d, point_on_segment, Orientation};
use super::{Bbox, Contour, Edge, Vec2};

/// Where a point lies relative to a polygon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointLocation {
    /// Strictly inside the polygon.
    Inside,
    /// Strictly outside the polygon, including inside a hole.
    Outside,
    /// On a boundary edge or vertex.
    Boundary,
}

/// A polygon: an outer boundary and any number of hole boundaries.
///
/// Holes are represented explicitly rather than by winding: [`Polygon::normalized`]
/// makes the outer contour counter-clockwise and every hole clockwise.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Polygon {
    /// The outer boundary.
    pub outer: Contour,
    /// Boundaries excluded from the polygon's interior.
    pub holes: Vec<Contour>,
}

impl Polygon {
    /// Builds a polygon from its outer contour and holes.
    pub fn new(outer: Contour, holes: Vec<Contour>) -> Self {
        Self { outer, holes }
    }

    /// Iterates the outer contour followed by every hole.
    pub fn contours(&self) -> impl Iterator<Item = &Contour> + '_ {
        core::iter::once(&self.outer).chain(self.holes.iter())
    }

    /// Twice the signed area of the polygon, holes subtracted.
    ///
    /// The sign follows the outer contour: a counter-clockwise outer contour
    /// gives a positive result. Hole magnitudes are subtracted regardless of
    /// the stored hole direction.
    pub fn signed_area2(&self) -> i128 {
        let outer = self.outer.signed_area2();
        let holes: i128 = self
            .holes
            .iter()
            .map(|hole| hole.signed_area2().unsigned_abs() as i128)
            .sum();
        if outer < 0 {
            outer + holes
        } else {
            outer - holes
        }
    }

    /// The unsigned area as an `f64`.
    pub fn area(&self) -> f64 {
        (self.signed_area2().unsigned_abs() as f64) / 2.0
    }

    /// The Euclidean boundary length of the outer contour and all holes.
    pub fn perimeter(&self) -> f64 {
        self.contours().map(Contour::perimeter).sum()
    }

    /// The smallest box containing every vertex of the polygon and its holes.
    pub fn bounding_box(&self) -> Bbox {
        self.contours()
            .flat_map(|contour| contour.iter().copied())
            .collect()
    }

    /// Classifies `point` against this polygon.
    ///
    /// The outer contour and all holes are considered: a point inside a hole is
    /// [`PointLocation::Outside`], and a point on a hole boundary is
    /// [`PointLocation::Boundary`]. Boundary wins over inside or outside.
    pub fn point_in_polygon(&self, point: Vec2) -> PointLocation {
        match point_in_ring(&self.outer.0, point) {
            PointLocation::Inside => {}
            other => return other,
        }
        for hole in &self.holes {
            match point_in_ring(&hole.0, point) {
                PointLocation::Inside => return PointLocation::Outside,
                PointLocation::Boundary => return PointLocation::Boundary,
                PointLocation::Outside => {}
            }
        }
        PointLocation::Inside
    }

    /// Whether `point` is inside the polygon or on its boundary.
    pub fn contains(&self, point: Vec2) -> bool {
        self.point_in_polygon(point) != PointLocation::Outside
    }
}

impl From<Contour> for Polygon {
    fn from(outer: Contour) -> Self {
        Self::new(outer, Vec::new())
    }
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
