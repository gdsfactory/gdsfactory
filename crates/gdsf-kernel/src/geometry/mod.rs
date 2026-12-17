//! Planar integer geometry: value types, predicates, normalization, validation
//! and Boolean operations.
//!
//! Coordinates are database units with no implied physical scale. Every
//! coordinate must lie in the kernel's arithmetic contract, exposed as
//! [`COORD_MIN`] and [`COORD_MAX`]: `Scalar::MIN / 2 ..= Scalar::MAX / 2`.
//! [`validate`] checks that contract (and polygon topology). Inside it,
//! predicates use widened integer arithmetic and are exact.

mod bbox;
mod contour;
mod edge;
mod normalize;
pub mod overlay;
mod polygon;
mod predicates;
mod scalar;
mod segment;
mod validate;
mod vec2;

pub use bbox::Bbox;
pub use contour::Contour;
pub use edge::Edge;
pub use polygon::{PointLocation, Polygon};
pub use predicates::{is_collinear, orient2d, point_on_segment, Orientation};
pub use scalar::{Scalar, COORD_MAX, COORD_MIN};
pub use segment::{segments_relation, SegmentRelation};
pub use validate::{is_valid, validate, ValidationError};
pub use vec2::Vec2;

pub use overlay::{difference, intersection, overlay, union, xor, FillRule, OverlayRule};

#[cfg(test)]
mod tests;
