//! Directed straight-line segments.

use super::{Box, Vec2};

/// A directed segment from `start` to `end`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Edge {
    /// First endpoint.
    pub start: Vec2,
    /// Second endpoint.
    pub end: Vec2,
}

impl Edge {
    /// Creates a directed edge.
    #[must_use]
    pub const fn new(start: Vec2, end: Vec2) -> Self {
        Self { start, end }
    }

    /// The same segment with its endpoints swapped.
    #[must_use]
    pub const fn reversed(self) -> Self {
        Self::new(self.end, self.start)
    }

    /// The smallest box containing both endpoints.
    #[must_use]
    pub fn bounding_box(self) -> Box {
        Box::from_points([self.start, self.end])
    }

    /// The Euclidean length of the segment.
    #[must_use]
    pub fn length(self) -> f64 {
        let dx = (i128::from(self.end.x) - i128::from(self.start.x)) as f64;
        let dy = (i128::from(self.end.y) - i128::from(self.start.y)) as f64;
        dx.hypot(dy)
    }
}

impl From<[Vec2; 2]> for Edge {
    fn from(value: [Vec2; 2]) -> Self {
        Self::new(value[0], value[1])
    }
}

impl From<Edge> for [Vec2; 2] {
    fn from(value: Edge) -> Self {
        [value.start, value.end]
    }
}
