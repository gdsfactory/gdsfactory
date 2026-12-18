//! An integer geometry kernel for polygon operations.
//!
//! [`geometry`] holds the coordinate scalar, the planar value types, exact
//! orientation and segment predicates, contour normalization, polygon
//! validation, measurements, point location, and `i_overlay`-backed Boolean
//! operations.
//!
//! The `64bit` Cargo feature switches [`geometry::Scalar`] from `i32` to `i64`.
//!
//! [`region`] adds a canonical planar area and a builder for assembling it
//! before merging.

#![forbid(unsafe_code)]

pub mod geometry;
pub mod region;
