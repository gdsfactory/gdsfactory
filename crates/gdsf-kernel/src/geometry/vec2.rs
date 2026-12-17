//! The two-dimensional integer vector type used for points and vectors.

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::Scalar;

/// A point or a displacement in the plane.
///
/// The same type is used for both: a point is an origin, a vector is a
/// displacement, and neither carries a unit. Construct one with
/// [`Vec2::new`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Vec2 {
    /// X coordinate.
    pub x: Scalar,
    /// Y coordinate.
    pub y: Scalar,
}

impl Vec2 {
    /// The origin.
    pub const ZERO: Self = Self::new(0, 0);

    /// Creates a vector from its components.
    #[must_use]
    pub const fn new(x: Scalar, y: Scalar) -> Self {
        Self { x, y }
    }

    /// Creates a vector from `[x, y]`.
    #[must_use]
    pub const fn from_array([x, y]: [Scalar; 2]) -> Self {
        Self { x, y }
    }

    /// Returns `[x, y]`.
    #[must_use]
    pub const fn to_array(self) -> [Scalar; 2] {
        [self.x, self.y]
    }

    /// The dot product, accumulated in `i128` so it cannot overflow for
    /// coordinates inside the kernel's contract.
    #[must_use]
    pub fn dot(self, other: Self) -> i128 {
        i128::from(self.x) * i128::from(other.x) + i128::from(self.y) * i128::from(other.y)
    }

    /// The z component of the 3-D cross product, accumulated in `i128`.
    #[must_use]
    pub fn cross(self, other: Self) -> i128 {
        i128::from(self.x) * i128::from(other.y) - i128::from(self.y) * i128::from(other.x)
    }

    /// The Euclidean length as an `f64`.
    #[must_use]
    pub fn length(self) -> f64 {
        (self.x as f64).hypot(self.y as f64)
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
