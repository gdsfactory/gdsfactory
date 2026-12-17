//! Polygon validation against the kernel's geometric contract.

use core::fmt;

use super::polygon::point_in_ring;
use super::segment::SegmentRelation;
use super::{in_range, COORD_MAX, COORD_MIN};
use super::{Contour, Edge, PointLocation, Polygon, Vec2};

/// Why a polygon is not valid.
///
/// `contour` indices follow [`Polygon::contours`]: 0 is the outer contour and
/// `i + 1` is `holes[i]`. Hole indices are zero-based. Edge indices refer to
/// the canonical contour after duplicate and collinear vertices have been
/// removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValidationError {
    /// A vertex coordinate lies outside the kernel's arithmetic contract.
    CoordinateOutOfRange {
        /// The offending vertex.
        point: Vec2,
    },
    /// The contour has fewer than three distinct vertices or zero area.
    DegenerateContour {
        /// Index into [`Polygon::contours`].
        contour: usize,
    },
    /// Two non-adjacent edges of a contour meet, or adjacent edges overlap.
    SelfIntersection {
        /// Index into [`Polygon::contours`].
        contour: usize,
        /// First edge index.
        edge_a: usize,
        /// Second edge index.
        edge_b: usize,
    },
    /// A hole is not strictly inside the outer contour.
    HoleNotInsideOuter {
        /// Index into [`Polygon::holes`].
        hole: usize,
    },
    /// A hole boundary touches or crosses the outer contour.
    HoleIntersectsOuter {
        /// Index into [`Polygon::holes`].
        hole: usize,
    },
    /// Two hole boundaries touch or cross.
    HolesIntersect {
        /// Index into [`Polygon::holes`].
        first: usize,
        /// Index into [`Polygon::holes`].
        second: usize,
    },
    /// One hole contains another hole.
    HoleInsideHole {
        /// Index of the containing hole.
        outer: usize,
        /// Index of the contained hole.
        inner: usize,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOutOfRange { point } => write!(
                f,
                "coordinate ({}, {}) is outside the kernel's contract [{}, {}]",
                point.x, point.y, COORD_MIN, COORD_MAX
            ),
            Self::DegenerateContour { contour } => {
                write!(f, "contour {contour} is degenerate or zero-area")
            }
            Self::SelfIntersection {
                contour,
                edge_a,
                edge_b,
            } => write!(
                f,
                "contour {contour} intersects itself between edges {edge_a} and {edge_b}"
            ),
            Self::HoleNotInsideOuter { hole } => {
                write!(f, "hole {hole} is not strictly inside the outer contour")
            }
            Self::HoleIntersectsOuter { hole } => {
                write!(f, "hole {hole} intersects the outer contour")
            }
            Self::HolesIntersect { first, second } => {
                write!(f, "holes {first} and {second} intersect")
            }
            Self::HoleInsideHole { outer, inner } => {
                write!(f, "hole {inner} is inside hole {outer}")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

impl Polygon {
    /// Checks a polygon's coordinates, contours, self-intersections and holes.
    ///
    /// The check accepts repeated and collinear vertices (normalization removes
    /// them) and checks winding only where it matters for hole containment; the
    /// stored direction of a contour is not an error. Everything is evaluated
    /// after the same cleanup [`Contour::normalized`] performs.
    pub fn validate(&self) -> Result<(), ValidationError> {
        for point in self.contours().flat_map(|c| c.iter().copied()) {
            if !in_range(point.x) || !in_range(point.y) {
                return Err(ValidationError::CoordinateOutOfRange { point });
            }
        }

        let outer = cleaned(&self.outer, 0)?;
        let mut holes = Vec::with_capacity(self.holes.len());
        for (index, hole) in self.holes.iter().enumerate() {
            holes.push(cleaned(hole, index + 1)?);
        }

        check_self_intersection(&outer, 0)?;
        for (index, hole) in holes.iter().enumerate() {
            check_self_intersection(hole, index + 1)?;
        }

        for (index, hole) in holes.iter().enumerate() {
            if rings_intersect(&outer, hole) {
                return Err(ValidationError::HoleIntersectsOuter { hole: index });
            }
            if point_in_ring(&outer, hole[0]) != PointLocation::Inside {
                return Err(ValidationError::HoleNotInsideOuter { hole: index });
            }
        }

        for first in 0..holes.len() {
            for second in (first + 1)..holes.len() {
                if rings_intersect(&holes[first], &holes[second]) {
                    return Err(ValidationError::HolesIntersect { first, second });
                }
                if point_in_ring(&holes[second], holes[first][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: second,
                        inner: first,
                    });
                }
                if point_in_ring(&holes[first], holes[second][0]) != PointLocation::Outside {
                    return Err(ValidationError::HoleInsideHole {
                        outer: first,
                        inner: second,
                    });
                }
            }
        }

        Ok(())
    }

    /// Whether the polygon passes [`Polygon::validate`].
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

fn cleaned(contour: &Contour, contour_index: usize) -> Result<Vec<Vec2>, ValidationError> {
    contour
        .normalized()
        .map(|normalized| normalized.0)
        .ok_or(ValidationError::DegenerateContour {
            contour: contour_index,
        })
}

fn check_self_intersection(ring: &[Vec2], contour: usize) -> Result<(), ValidationError> {
    let count = ring.len();
    for first in 0..count {
        let a = edge_at(ring, first);
        for second in (first + 1)..count {
            let relation = a.segments_relation(edge_at(ring, second));
            if relation == SegmentRelation::Disjoint {
                continue;
            }
            let adjacent = second == first + 1 || (first == 0 && second == count - 1);
            if adjacent && matches!(relation, SegmentRelation::Touch(_)) {
                continue;
            }
            return Err(ValidationError::SelfIntersection {
                contour,
                edge_a: first,
                edge_b: second,
            });
        }
    }
    Ok(())
}

fn rings_intersect(a: &[Vec2], b: &[Vec2]) -> bool {
    for first in 0..a.len() {
        for second in 0..b.len() {
            if edge_at(a, first).segments_relation(edge_at(b, second)) != SegmentRelation::Disjoint
            {
                return true;
            }
        }
    }
    false
}

fn edge_at(ring: &[Vec2], index: usize) -> Edge {
    Edge::new(ring[index], ring[(index + 1) % ring.len()])
}
