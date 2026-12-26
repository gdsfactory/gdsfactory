//! Polygon boundary contours.

use super::{Bbox, Edge, Orientation, Scalar, Vec2};

/// The ordered vertex cycle of one boundary.
///
/// The closing edge from the last vertex back to the first is implicit; a
/// contour may therefore be stored without a repeated first point. It is
/// allowed to contain repeated or collinear vertices until
/// [`Contour::normalized`] produces its canonical form.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Contour(pub Vec<Vec2>);

impl Contour {
    /// Wraps the given vertex cycle.
    pub fn new(points: Vec<Vec2>) -> Self {
        Self(points)
    }

    /// Builds a contour from an iterator of vertices.
    pub fn from_points(points: impl IntoIterator<Item = Vec2>) -> Self {
        Self(points.into_iter().collect())
    }

    /// The vertices, in boundary order.
    pub fn points(&self) -> &[Vec2] {
        &self.0
    }

    /// Mutable access to the vertices.
    pub fn points_mut(&mut self) -> &mut Vec<Vec2> {
        &mut self.0
    }

    /// The number of stored vertices.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the contour stores no vertices.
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
    pub fn area(&self) -> f64 {
        (self.signed_area2().unsigned_abs() as f64) / 2.0
    }

    /// The Euclidean boundary length as an `f64`.
    pub fn perimeter(&self) -> f64 {
        self.edges().map(Edge::length).sum()
    }

    /// The smallest box containing every vertex; empty for an empty contour.
    pub fn bounding_box(&self) -> Bbox {
        Bbox::from_points(self.0.iter().copied())
    }

    /// The winding direction of the contour.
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

    /// Returns a translated copy, or `None` if any vertex overflows `Scalar`
    /// or leaves the kernel's arithmetic contract (`COORD_MIN..=COORD_MAX`).
    pub fn moved(&self, dx: Scalar, dy: Scalar) -> Option<Self> {
        let points = self
            .0
            .iter()
            .map(|point| point.checked_moved(dx, dy))
            .collect::<Option<Vec<_>>>()?;
        Some(Self(points))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    fn rect_contour(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Contour {
        Contour(vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)])
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn contour_measures_are_exact() {
        let square = rect_contour(0, 0, 4, 3);
        assert_eq!(square.signed_area2(), 24);
        assert_close(square.area(), 12.0);
        assert_close(square.perimeter(), 14.0);
        assert_eq!(
            square.bounding_box(),
            Bbox {
                min: v(0, 0),
                max: v(4, 3)
            }
        );

        let clockwise = Contour(vec![v(0, 0), v(0, 3), v(4, 3), v(4, 0)]);
        assert_eq!(clockwise.signed_area2(), -24);
        assert_close(clockwise.area(), 12.0);

        let triangle = Contour(vec![v(0, 0), v(3, 0), v(0, 4)]);
        assert_close(triangle.perimeter(), 12.0);
    }
}
