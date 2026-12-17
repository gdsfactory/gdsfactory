//! Polygons as one outer contour with zero or more holes.

use super::{Box, Contour};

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
    #[must_use]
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
    #[must_use]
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
    #[must_use]
    pub fn area(&self) -> f64 {
        (self.signed_area2().unsigned_abs() as f64) / 2.0
    }

    /// The Euclidean boundary length of the outer contour and all holes.
    #[must_use]
    pub fn perimeter(&self) -> f64 {
        self.contours().map(Contour::perimeter).sum()
    }

    /// The smallest box containing every vertex of the polygon and its holes.
    #[must_use]
    pub fn bounding_box(&self) -> Box {
        self.contours()
            .flat_map(|contour| contour.iter().copied())
            .collect()
    }
}

impl From<Contour> for Polygon {
    fn from(outer: Contour) -> Self {
        Self::new(outer, Vec::new())
    }
}
