//! Axis-aligned integer bounding boxes.

use super::{Scalar, Vec2};

/// An inclusive, axis-aligned bounding box.
///
/// The name avoids shadowing the standard library's `Box` and matches the
/// workspace's existing bounding-box name. An empty box is represented by
/// [`Bbox::EMPTY`] (its minimum lies above its maximum) and has zero width and
/// height.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bbox {
    /// Lower corner, inclusive on both axes.
    pub min: Vec2,
    /// Upper corner, inclusive on both axes.
    pub max: Vec2,
}

impl Bbox {
    /// The box containing no points.
    pub const EMPTY: Self = Self {
        min: Vec2::new(Scalar::MAX, Scalar::MAX),
        max: Vec2::new(Scalar::MIN, Scalar::MIN),
    };

    /// Returns `true` if the box contains no points.
    pub const fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }

    /// Builds the smallest box containing every point.
    pub fn from_points(points: impl IntoIterator<Item = Vec2>) -> Self {
        let mut bounds = Self::EMPTY;
        for point in points {
            bounds.include(point);
        }
        bounds
    }

    /// Grows the box to include `point`.
    pub fn include(&mut self, point: Vec2) {
        if point.x < self.min.x {
            self.min.x = point.x;
        }
        if point.y < self.min.y {
            self.min.y = point.y;
        }
        if point.x > self.max.x {
            self.max.x = point.x;
        }
        if point.y > self.max.y {
            self.max.y = point.y;
        }
    }

    /// The smallest box containing both boxes.
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            min: Vec2::new(self.min.x.min(other.min.x), self.min.y.min(other.min.y)),
            max: Vec2::new(self.max.x.max(other.max.x), self.max.y.max(other.max.y)),
        }
    }

    /// Whether `point` lies inside or on the boundary of the box.
    pub const fn contains(&self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }

    /// Whether the two boxes share at least one point.
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.y <= other.max.y
            && other.min.y <= self.max.y
    }

    /// Width along x, or zero for an empty box.
    pub const fn width(&self) -> Scalar {
        if self.is_empty() {
            0
        } else {
            self.max.x - self.min.x
        }
    }

    /// Height along y, or zero for an empty box.
    pub const fn height(&self) -> Scalar {
        if self.is_empty() {
            0
        } else {
            self.max.y - self.min.y
        }
    }
}

impl Default for Bbox {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl FromIterator<Vec2> for Bbox {
    fn from_iter<T: IntoIterator<Item = Vec2>>(iter: T) -> Self {
        Self::from_points(iter)
    }
}
