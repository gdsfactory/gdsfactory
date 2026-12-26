//! Axis-aligned integer bounding boxes.

use super::{Scalar, Vec2, COORD_MAX, COORD_MIN};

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
        self.min.0.x > self.max.0.x || self.min.0.y > self.max.0.y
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
        if self.is_empty() {
            *self = Self {
                min: point,
                max: point,
            };
            return;
        }
        if point.0.x < self.min.0.x {
            self.min.0.x = point.0.x;
        }
        if point.0.y < self.min.0.y {
            self.min.0.y = point.0.y;
        }
        if point.0.x > self.max.0.x {
            self.max.0.x = point.0.x;
        }
        if point.0.y > self.max.0.y {
            self.max.0.y = point.0.y;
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
            min: Vec2::new(
                self.min.0.x.min(other.min.0.x),
                self.min.0.y.min(other.min.0.y),
            ),
            max: Vec2::new(
                self.max.0.x.max(other.max.0.x),
                self.max.0.y.max(other.max.0.y),
            ),
        }
    }

    /// Whether `point` lies inside or on the boundary of the box.
    pub const fn contains(&self, point: Vec2) -> bool {
        point.0.x >= self.min.0.x
            && point.0.x <= self.max.0.x
            && point.0.y >= self.min.0.y
            && point.0.y <= self.max.0.y
    }

    /// Whether the two boxes share at least one point.
    pub const fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.min.0.x <= other.max.0.x
            && other.min.0.x <= self.max.0.x
            && self.min.0.y <= other.max.0.y
            && other.min.0.y <= self.max.0.y
    }

    /// Width along x, or zero for an empty box.
    pub const fn width(&self) -> Scalar {
        if self.is_empty() {
            0
        } else {
            self.max.0.x - self.min.0.x
        }
    }

    /// Height along y, or zero for an empty box.
    pub const fn height(&self) -> Scalar {
        if self.is_empty() {
            0
        } else {
            self.max.0.y - self.min.0.y
        }
    }

    /// Grows the box by `dx` horizontally and `dy` vertically.
    ///
    /// Each side moves out by the matching distance, so a negative distance
    /// shrinks the box and shrinking past the opposite side leaves it empty.
    /// An empty box stays empty. Coordinates are clamped to the kernel's
    /// arithmetic contract.
    pub fn enlarged(self, dx: Scalar, dy: Scalar) -> Self {
        if self.is_empty() {
            return self;
        }
        Self {
            min: Vec2::new(
                clamp_coord(i128::from(self.min.0.x) - i128::from(dx)),
                clamp_coord(i128::from(self.min.0.y) - i128::from(dy)),
            ),
            max: Vec2::new(
                clamp_coord(i128::from(self.max.0.x) + i128::from(dx)),
                clamp_coord(i128::from(self.max.0.y) + i128::from(dy)),
            ),
        }
    }

    /// The center point rounded down on each axis, or the origin if empty.
    pub fn center(&self) -> Vec2 {
        if self.is_empty() {
            return Vec2::ZERO;
        }
        let axis = |min: Scalar, max: Scalar| -> Scalar {
            clamp_coord((i128::from(min) + i128::from(max)).div_euclid(2))
        };
        Vec2::new(
            axis(self.min.0.x, self.max.0.x),
            axis(self.min.0.y, self.max.0.y),
        )
    }
}

fn clamp_coord(value: i128) -> Scalar {
    value.clamp(i128::from(COORD_MIN), i128::from(COORD_MAX)) as Scalar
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn inverted_boxes_are_empty_on_either_axis() {
        let bounds = Bbox::from_points([v(0, 0), v(5, 5)]);
        for mut empty in [
            Bbox {
                min: v(2, 0),
                max: v(1, 1),
            },
            Bbox {
                min: v(0, 2),
                max: v(1, 1),
            },
        ] {
            assert!(empty.is_empty());
            assert!(!empty.overlaps(&bounds));
            assert!(!bounds.overlaps(&empty));

            let point = v(4, 4);
            empty.include(point);
            assert_eq!(
                empty,
                Bbox {
                    min: point,
                    max: point
                }
            );
        }
    }

    #[test]
    fn bbox_basics() {
        assert!(Bbox::EMPTY.is_empty());
        assert_eq!(Bbox::default(), Bbox::EMPTY);
        assert_eq!(Bbox::EMPTY.width(), 0);
        assert_eq!(Bbox::EMPTY.height(), 0);

        let bounds = Bbox::from_points([v(1, -1), v(4, 2), v(-3, 5)]);
        assert_eq!(bounds.min, v(-3, -1));
        assert_eq!(bounds.max, v(4, 5));
        assert_eq!(bounds.width(), 7);
        assert_eq!(bounds.height(), 6);
        assert!(bounds.contains(v(1, 2)));
        assert!(bounds.contains(v(4, 5)));
        assert!(!bounds.contains(v(5, 5)));
        assert!(bounds.overlaps(&Bbox::from_points([v(0, 0), v(1, 1)])));
        assert!(!bounds.overlaps(&Bbox::from_points([v(10, 10), v(11, 11)])));

        let union = bounds.union(Bbox::from_points([v(0, 0), v(10, 10)]));
        assert_eq!(union.min, v(-3, -1));
        assert_eq!(union.max, v(10, 10));
        let collected: Bbox = [v(0, 0), v(-1, 3)].into_iter().collect();
        assert_eq!(collected.min, v(-1, 0));
        assert_eq!(collected.max, v(0, 3));

        let mut grown = Bbox::EMPTY;
        grown.include(v(2, 2));
        assert_eq!(grown.min, v(2, 2));
        assert_eq!(grown.max, v(2, 2));
    }

    #[test]
    fn enlarged_grows_shrinks_and_empties() {
        let bounds = Bbox::from_points([v(0, 0), v(9, 19)]);
        assert_eq!(
            bounds.enlarged(1, 1),
            Bbox {
                min: v(-1, -1),
                max: v(10, 20)
            }
        );
        assert_eq!(
            bounds.enlarged(1, 2),
            Bbox {
                min: v(-1, -2),
                max: v(10, 21)
            }
        );
        assert_eq!(
            bounds.enlarged(-3, -3),
            Bbox {
                min: v(3, 3),
                max: v(6, 16)
            }
        );

        let shrunk_x = bounds.enlarged(-6, -2);
        assert!(shrunk_x.is_empty());
        assert_eq!(shrunk_x.min, v(6, 2));
        assert_eq!(shrunk_x.max, v(3, 17));

        let emptied = bounds.enlarged(-10, -10);
        assert!(emptied.is_empty());
        assert_eq!(emptied.enlarged(5, 5), emptied);

        let empty = Bbox::EMPTY.enlarged(5, 5);
        assert!(empty.is_empty());
        assert_eq!(empty, Bbox::EMPTY);

        let contract = Bbox {
            min: v(COORD_MIN, COORD_MIN),
            max: v(COORD_MAX, COORD_MAX),
        };
        assert_eq!(contract.enlarged(COORD_MAX, COORD_MAX), contract);
        assert_eq!(
            contract.enlarged(-1, -1),
            Bbox {
                min: v(COORD_MIN + 1, COORD_MIN + 1),
                max: v(COORD_MAX - 1, COORD_MAX - 1)
            }
        );
    }

    #[test]
    fn center_rounds_down_like_klayout() {
        assert_eq!(Bbox::from_points([v(0, 0), v(9, 19)]).center(), v(4, 9));
        assert_eq!(
            Bbox {
                min: v(-9, -19),
                max: v(2, 6)
            }
            .center(),
            v(-4, -7)
        );
        assert_eq!(
            Bbox {
                min: v(0, 0),
                max: v(10, 10)
            }
            .center(),
            v(5, 5)
        );
        assert_eq!(Bbox::EMPTY.center(), Vec2::ZERO);
        assert_eq!(
            Bbox {
                min: v(COORD_MIN, COORD_MIN),
                max: v(COORD_MAX, COORD_MAX)
            }
            .center(),
            v(-1, -1)
        );
    }
}
