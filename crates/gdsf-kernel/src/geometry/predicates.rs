//! Exact orientation predicates on integer geometry.

use super::wide;
use super::Vec2;

/// The turn made by the ordered triple `a -> b -> c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Orientation {
    /// A right turn: `c` lies to the right of the directed line `a -> b`.
    Clockwise,
    /// The three points lie on one line.
    Collinear,
    /// A left turn: `c` lies to the left of the directed line `a -> b`.
    CounterClockwise,
}

impl Orientation {
    /// The orientation of the ordered triple `a -> b -> c`.
    ///
    /// This is the sign of the cross product `(b - a) x (c - a)`. It is exact
    /// for every coordinate inside the kernel's contract: the differences and
    /// their products are evaluated in a widened integer type.
    ///
    /// ```
    /// use gdsf_kernel::geometry::{Orientation, Vec2};
    ///
    /// let a = Vec2::new(0, 0);
    /// let b = Vec2::new(1, 0);
    /// let c = Vec2::new(0, 1);
    /// assert_eq!(Orientation::orient2d(a, b, c), Orientation::CounterClockwise);
    /// assert_eq!(Orientation::orient2d(a, c, b), Orientation::Clockwise);
    /// assert_eq!(
    ///     Orientation::orient2d(a, b, Vec2::new(2, 0)),
    ///     Orientation::Collinear
    /// );
    /// ```
    pub fn orient2d(a: Vec2, b: Vec2, c: Vec2) -> Self {
        let abx = wide(b.x) - wide(a.x);
        let aby = wide(b.y) - wide(a.y);
        let acx = wide(c.x) - wide(a.x);
        let acy = wide(c.y) - wide(a.y);
        let cross = abx * acy - aby * acx;
        if cross > 0 {
            Self::CounterClockwise
        } else if cross < 0 {
            Self::Clockwise
        } else {
            Self::Collinear
        }
    }

    /// Whether the three points are on one line.
    pub const fn is_collinear(self) -> bool {
        matches!(self, Self::Collinear)
    }

    /// The opposite turn, keeping [`Orientation::Collinear`] unchanged.
    pub const fn reversed(self) -> Self {
        match self {
            Self::Clockwise => Self::CounterClockwise,
            Self::Collinear => Self::Collinear,
            Self::CounterClockwise => Self::Clockwise,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;
    use crate::geometry::{COORD_MAX, COORD_MIN};

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn orientation_is_exact_at_the_contract_limits() {
        assert_eq!(
            Orientation::orient2d(v(0, 0), v(1, 0), v(0, 1)),
            Orientation::CounterClockwise
        );
        assert_eq!(
            Orientation::orient2d(v(0, 0), v(0, 1), v(1, 0)),
            Orientation::Clockwise
        );
        assert_eq!(
            Orientation::orient2d(v(0, 0), v(1, 0), v(2, 0)),
            Orientation::Collinear
        );
        assert!(v(0, 0).is_collinear(v(1, 1), v(2, 2)));

        let low = v(COORD_MIN, COORD_MIN);
        let high_x = v(COORD_MAX, COORD_MIN);
        let high_y = v(COORD_MIN, COORD_MAX);
        assert_eq!(
            Orientation::orient2d(low, high_x, high_y),
            Orientation::CounterClockwise
        );
        assert_eq!(
            Orientation::orient2d(low, high_y, high_x),
            Orientation::Clockwise
        );
        assert_eq!(
            Orientation::orient2d(low, v(0, 0), v(COORD_MAX, COORD_MAX)),
            Orientation::Collinear,
        );
        assert_eq!(
            Orientation::orient2d(low, v(0, 0), v(COORD_MAX, 0)),
            Orientation::Clockwise,
        );
    }
}
