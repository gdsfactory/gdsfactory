//! Polygon boundary contours.

use super::{Box, Edge, Orientation, Vec2};

/// The ordered vertex cycle of one boundary.
///
/// The closing edge from the last vertex back to the first is implicit; a
/// contour may therefore be stored without a repeated first point. It is
/// allowed to contain repeated or collinear vertices until
/// [`Contour::normalized`] produces its canonical form.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Contour(pub Vec<Vec2>);

impl Contour {
    /// Wraps the given vertex cycle.
    #[must_use]
    pub fn new(points: Vec<Vec2>) -> Self {
        Self(points)
    }

    /// Builds a contour from an iterator of vertices.
    #[must_use]
    pub fn from_points(points: impl IntoIterator<Item = Vec2>) -> Self {
        Self(points.into_iter().collect())
    }

    /// The vertices, in boundary order.
    #[must_use]
    pub fn points(&self) -> &[Vec2] {
        &self.0
    }

    /// Mutable access to the vertices.
    #[must_use]
    pub fn points_mut(&mut self) -> &mut Vec<Vec2> {
        &mut self.0
    }

    /// The number of stored vertices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the contour stores no vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates the vertices in boundary order.
    pub fn iter(&self) -> impl Iterator<Item = &Vec2> + '_ {
        self.0.iter()
    }

    /// Iterates the edges, including the implicit closing edge.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        let count = self.0.len();
        (0..count).map(move |i| Edge::new(self.0[i], self.0[(i + 1) % count]))
    }

    /// Twice the signed area, from the shoelace sum.
    ///
    /// A counter-clockwise contour is positive and a clockwise contour is
    /// negative. The sum is accumulated with wrapping `i128` arithmetic: for
    /// a valid simple contour the final value always fits, although a partial
    /// sum can wrap.
    #[must_use]
    pub fn signed_area2(&self) -> i128 {
        let count = self.0.len();
        if count < 3 {
            return 0;
        }
        let mut sum = 0_i128;
        for i in 0..count {
            let a = self.0[i];
            let b = self.0[(i + 1) % count];
            sum = sum.wrapping_add(i128::from(a.x) * i128::from(b.y));
            sum = sum.wrapping_sub(i128::from(a.y) * i128::from(b.x));
        }
        sum
    }

    /// The unsigned area as an `f64`.
    #[must_use]
    pub fn area(&self) -> f64 {
        (self.signed_area2().unsigned_abs() as f64) / 2.0
    }

    /// The Euclidean boundary length as an `f64`.
    #[must_use]
    pub fn perimeter(&self) -> f64 {
        self.edges().map(Edge::length).sum()
    }

    /// The smallest box containing every vertex; empty for an empty contour.
    #[must_use]
    pub fn bounding_box(&self) -> Box {
        Box::from_points(self.0.iter().copied())
    }

    /// The winding direction of the contour.
    #[must_use]
    pub fn orientation(&self) -> Orientation {
        let area2 = self.signed_area2();
        if area2 > 0 {
            Orientation::CounterClockwise
        } else if area2 < 0 {
            Orientation::Clockwise
        } else {
            Orientation::Collinear
        }
    }
}

impl From<Vec<Vec2>> for Contour {
    fn from(value: Vec<Vec2>) -> Self {
        Self(value)
    }
}

impl From<Contour> for Vec<Vec2> {
    fn from(value: Contour) -> Self {
        value.0
    }
}

impl AsRef<[Vec2]> for Contour {
    fn as_ref(&self) -> &[Vec2] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Contour {
    type Item = &'a Vec2;
    type IntoIter = core::slice::Iter<'a, Vec2>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl IntoIterator for Contour {
    type Item = Vec2;
    type IntoIter = std::vec::IntoIter<Vec2>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}
