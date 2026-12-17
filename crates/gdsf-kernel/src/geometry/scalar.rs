//! The coordinate scalar and the integer-range contract.
//!
//! The `i64` Cargo feature switches every coordinate from `i32` to `i64`.
//! Cargo features are additive and unified across a build graph, so the choice
//! is process-wide: one build has exactly one `Scalar` width.
//!
//! Coordinates must stay in the i_overlay arithmetic contract:
//! `Scalar::MIN / 2 ..= Scalar::MAX / 2`. Within that range a coordinate
//! difference and the sum or difference of two products fit the next integer
//! width, which is what makes [`crate::geometry::orient2d`] exact without
//! arbitrary-precision arithmetic.

/// The integer type of a coordinate component.
///
/// It is `i32` by default and `i64` with the `i64` Cargo feature. The same
/// width is used for every `Vec2` field and every area calculation.
#[cfg(not(feature = "i64"))]
pub type Scalar = i32;

/// The integer type of a coordinate component.
///
/// It is `i32` by default and `i64` with the `i64` Cargo feature. The same
/// width is used for every `Vec2` field and every area calculation.
#[cfg(feature = "i64")]
pub type Scalar = i64;

/// Smallest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MIN: Scalar = Scalar::MIN / 2;

/// Largest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MAX: Scalar = Scalar::MAX / 2;

/// The next integer width, used for exact products and differences.
#[cfg(not(feature = "i64"))]
pub(crate) type Wide = i64;

/// The next integer width, used for exact products and differences.
#[cfg(feature = "i64")]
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
