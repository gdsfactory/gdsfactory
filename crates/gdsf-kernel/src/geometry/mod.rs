//! Planar integer geometry: value types, predicates, normalization, validation
//! and Boolean operations.
//!
//! Coordinates are database units with no implied physical scale. Every
//! coordinate must lie in the kernel's arithmetic contract, exposed as
//! [`COORD_MIN`] and [`COORD_MAX`]: `Scalar::MIN / 2 ..= Scalar::MAX / 2`.
//! [`Polygon::validate`] checks that contract (and polygon topology). Inside it,
//! predicates use widened integer arithmetic and are exact.
//!
//! The `64bit` Cargo feature switches every coordinate from `i32` to `i64`.
//! Cargo features are additive and unified across a build graph, so the choice
//! is process-wide: one build has exactly one `Scalar` width.
//!
//! Coordinates must stay in the i_overlay arithmetic contract:
//! `Scalar::MIN / 2 ..= Scalar::MAX / 2`. Within that range a coordinate
//! difference and the sum or difference of two products fit the next integer
//! width, which is what makes [`Orientation::orient2d`] exact without
//! arbitrary-precision arithmetic.

use core::ops::{Add, AddAssign, Deref, DerefMut, Mul, MulAssign, Neg, Sub, SubAssign};

use i_overlay::i_float::int::point::IntPoint;

/// The integer type of a coordinate component.
///
/// It is `i32` by default and `i64` with the `64bit` Cargo feature. The same
/// width is used for every `Vec2` field and every area calculation.
#[cfg(not(feature = "64bit"))]
pub type Scalar = i32;

/// The integer type of a coordinate component.
///
/// It is `i32` by default and `i64` with the `64bit` Cargo feature. The same
/// width is used for every `Vec2` field and every area calculation.
#[cfg(feature = "64bit")]
pub type Scalar = i64;

/// Smallest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MIN: Scalar = Scalar::MIN / 2;

/// Largest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MAX: Scalar = Scalar::MAX / 2;

/// The next integer width, used for exact products and differences.
#[cfg(not(feature = "64bit"))]
pub(crate) type Wide = i64;

/// The next integer width, used for exact products and differences.
#[cfg(feature = "64bit")]
pub(crate) type Wide = i128;

/// Widen a scalar for exact arithmetic.
#[inline]
pub(crate) const fn wide(value: Scalar) -> Wide {
    value as Wide
}

/// Whether a coordinate lies in the shared arithmetic contract.
#[inline]
pub(crate) const fn in_range(value: Scalar) -> bool {
    value >= COORD_MIN && value <= COORD_MAX
}

/// A point or a displacement in the plane.
///
/// The same type is used for both: a point is an origin, a vector is a
/// displacement, and neither carries a unit. Construct one with
/// [`Vec2::new`]. The `x` and `y` fields are available through [`Deref`].
/// The transparent point representation lets boolean operations borrow a
/// contour's points instead of copying and rebuilding them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, bytemuck::TransparentWrapper)]
#[repr(transparent)]
pub struct Vec2(IntPoint<Scalar>);

impl Vec2 {
    /// The origin.
    pub const ZERO: Self = Self::new(0, 0);

    /// Creates a vector from its components.
    pub const fn new(x: Scalar, y: Scalar) -> Self {
        Self(IntPoint { x, y })
    }

    /// Creates a vector from `[x, y]`.
    pub const fn from_array([x, y]: [Scalar; 2]) -> Self {
        Self::new(x, y)
    }

    /// Returns `[x, y]`.
    pub const fn to_array(self) -> [Scalar; 2] {
        [self.0.x, self.0.y]
    }

    /// The dot product, accumulated in `i128` so it cannot overflow for
    /// coordinates inside the kernel's contract.
    pub fn dot(self, other: Self) -> i128 {
        i128::from(self.x) * i128::from(other.x) + i128::from(self.y) * i128::from(other.y)
    }

    /// The z component of the 3-D cross product, accumulated in `i128`.
    pub fn cross(self, other: Self) -> i128 {
        i128::from(self.x) * i128::from(other.y) - i128::from(self.y) * i128::from(other.x)
    }

    /// The Euclidean length as an `f64`.
    pub fn length(self) -> f64 {
        (self.x as f64).hypot(self.y as f64)
    }
}

impl Deref for Vec2 {
    type Target = IntPoint<Scalar>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Vec2 {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Add for Vec2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Vec2 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl Mul<Scalar> for Vec2 {
    type Output = Self;

    fn mul(self, rhs: Scalar) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl MulAssign<Scalar> for Vec2 {
    fn mul_assign(&mut self, rhs: Scalar) {
        *self = *self * rhs;
    }
}

impl From<[Scalar; 2]> for Vec2 {
    fn from(value: [Scalar; 2]) -> Self {
        Self::from_array(value)
    }
}

impl From<(Scalar, Scalar)> for Vec2 {
    fn from(value: (Scalar, Scalar)) -> Self {
        Self::new(value.0, value.1)
    }
}

impl From<Vec2> for [Scalar; 2] {
    fn from(value: Vec2) -> Self {
        value.to_array()
    }
}

impl Vec2 {
    /// Translates the point by `(dx, dy)`, returning `None` if either
    /// coordinate overflows `Scalar` or leaves the kernel's arithmetic
    /// contract (`COORD_MIN..=COORD_MAX`).
    pub fn checked_moved(self, dx: Scalar, dy: Scalar) -> Option<Self> {
        let x = self.x.checked_add(dx)?;
        let y = self.y.checked_add(dy)?;
        if in_range(x) && in_range(y) {
            Some(Self::new(x, y))
        } else {
            None
        }
    }

    /// Whether this point and `b` and `c` are collinear.
    pub fn is_collinear(self, b: Vec2, c: Vec2) -> bool {
        Orientation::orient2d(self, b, c).is_collinear()
    }

    /// Whether this point lies on the closed segment `edge`.
    pub fn point_on_segment(self, edge: Edge) -> bool {
        Orientation::orient2d(edge.start, edge.end, self).is_collinear()
            && edge.bounding_box().contains(self)
    }
}

mod bbox;
pub mod boolean;
mod contour;
mod edge;
pub(crate) mod index;
mod normalize;
mod polygon;
mod predicates;

pub use bbox::Bbox;
pub use contour::Contour;
pub use edge::{Edge, SegmentRelation};
pub(crate) use polygon::{point_in_ring, RingEdges};
pub use polygon::{PointLocation, Polygon, ValidationError};
pub use predicates::Orientation;

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn scalar_width_follows_feature() {
        assert_eq!(Scalar::BITS, if cfg!(feature = "64bit") { 64 } else { 32 });
        assert_eq!(COORD_MIN, Scalar::MIN / 2);
        assert_eq!(COORD_MAX, Scalar::MAX / 2);
    }

    #[test]
    fn vec2_arithmetic() {
        let a = v(1, 2);
        let b = v(3, 4);
        assert_eq!(a + b, v(4, 6));
        assert_eq!(b - a, v(2, 2));
        assert_eq!(-a, v(-1, -2));
        assert_eq!(a * 3, v(3, 6));
        assert_eq!(a.dot(b), 11);
        assert_eq!(a.cross(b), -2);
        assert_eq!(v(3, 4).length(), 5.0);
        assert_eq!(Vec2::from([1, 2]), a);
        assert_eq!(Vec2::from((1, 2)), a);
        assert_eq!(<[Scalar; 2]>::from(a), [1, 2]);
    }

    #[test]
    fn vec2_checked_moved_enforces_contract_and_overflow() {
        assert_eq!(v(1, -2).checked_moved(3, 5), Some(v(4, 3)));
        assert_eq!(
            v(COORD_MIN, COORD_MAX).checked_moved(COORD_MAX - COORD_MIN, COORD_MIN - COORD_MAX),
            Some(v(COORD_MAX, COORD_MIN))
        );
        assert_eq!(v(COORD_MAX, 0).checked_moved(1, 0), None);
        assert_eq!(v(0, COORD_MAX).checked_moved(0, 1), None);
        assert_eq!(v(COORD_MIN, 0).checked_moved(-1, 0), None);
        assert_eq!(v(0, COORD_MIN).checked_moved(0, -1), None);
        assert_eq!(v(COORD_MAX, 0).checked_moved(Scalar::MAX, 0), None);
        assert_eq!(v(COORD_MIN, 0).checked_moved(Scalar::MIN, 0), None);
    }
}
