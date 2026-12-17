//! Exact orientation predicates on integer geometry.

use super::scalar::wide;
use super::{Edge, Vec2};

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
    /// Whether the three points are on one line.
    #[must_use]
    pub const fn is_collinear(self) -> bool {
        matches!(self, Self::Collinear)
    }

    /// The opposite turn, keeping [`Orientation::Collinear`] unchanged.
    #[must_use]
    pub const fn reversed(self) -> Self {
        match self {
            Self::Clockwise => Self::CounterClockwise,
            Self::Collinear => Self::Collinear,
            Self::CounterClockwise => Self::Clockwise,
        }
    }
}

/// The orientation of the ordered triple `a -> b -> c`.
///
/// This is the sign of the cross product `(b - a) x (c - a)`. It is exact for
/// every coordinate inside the kernel's contract: the differences and their
/// products are evaluated in a widened integer type.
///
/// ```
/// use gdsf_kernel::geometry::{orient2d, Orientation, Vec2};
///
/// let a = Vec2::new(0, 0);
/// let b = Vec2::new(1, 0);
/// let c = Vec2::new(0, 1);
/// assert_eq!(orient2d(a, b, c), Orientation::CounterClockwise);
/// assert_eq!(orient2d(a, c, b), Orientation::Clockwise);
/// assert_eq!(orient2d(a, b, Vec2::new(2, 0)), Orientation::Collinear);
/// ```
#[must_use]
pub fn orient2d(a: Vec2, b: Vec2, c: Vec2) -> Orientation {
    let abx = wide(b.x) - wide(a.x);
    let aby = wide(b.y) - wide(a.y);
    let acx = wide(c.x) - wide(a.x);
    let acy = wide(c.y) - wide(a.y);
    let cross = abx * acy - aby * acx;
    if cross > 0 {
        Orientation::CounterClockwise
    } else if cross < 0 {
        Orientation::Clockwise
    } else {
        Orientation::Collinear
    }
}

/// Whether the ordered triple `a -> b -> c` is collinear.
#[must_use]
pub fn is_collinear(a: Vec2, b: Vec2, c: Vec2) -> bool {
    orient2d(a, b, c).is_collinear()
}

/// Whether `point` lies on the closed segment `edge`.
#[must_use]
pub fn point_on_segment(point: Vec2, edge: Edge) -> bool {
    orient2d(edge.start, edge.end, point).is_collinear() && edge.bounding_box().contains(point)
}
