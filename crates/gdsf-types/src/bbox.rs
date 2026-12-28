//! Axis-aligned bounding boxes in integer database units.

/// An axis-aligned bounding box in database units.
///
/// [`Bbox::EMPTY`] represents "no points" as an inverted box. Use
/// [`Bbox::is_empty`] to test for it, and [`Bbox::union`] to combine boxes
/// without special-casing the empty one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bbox {
    /// Lower corner (inclusive), per axis.
    pub min: [i32; 2],
    /// Upper corner (inclusive), per axis.
    pub max: [i32; 2],
}

impl Bbox {
    /// The empty box: `min` above `max` on every axis.
    pub const EMPTY: Bbox = Bbox {
        min: [i32::MAX, i32::MAX],
        max: [i32::MIN, i32::MIN],
    };

    /// Returns `true` if the box contains no points.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1]
    }

    /// Builds the smallest box containing every point.
    #[must_use]
    pub fn from_points(points: impl IntoIterator<Item = [i32; 2]>) -> Self {
        let mut bbox = Bbox::EMPTY;
        for point in points {
            bbox.include(point);
        }
        bbox
    }

    /// Grows the box to include an integer point.
    pub fn include(&mut self, point: [i32; 2]) {
        for (axis, &value) in point.iter().enumerate() {
            self.min[axis] = self.min[axis].min(value);
            self.max[axis] = self.max[axis].max(value);
        }
    }

    /// Grows the box to include a floating-point point, rounding the box
    /// outward so it always contains the point.
    pub fn include_f(&mut self, point: [f64; 2]) {
        self.include_range_f(point, point);
    }

    /// Grows the box to include both extremes, rounding outward only once.
    pub(crate) fn include_range_f(&mut self, min: [f64; 2], max: [f64; 2]) {
        for axis in 0..2 {
            let low = min[axis].floor() as i32;
            let high = max[axis].ceil() as i32;
            if low < self.min[axis] {
                self.min[axis] = low;
            }
            if high > self.max[axis] {
                self.max[axis] = high;
            }
        }
    }

    /// Combines two boxes.
    #[must_use]
    pub fn union(self, other: Bbox) -> Bbox {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Bbox {
            min: [self.min[0].min(other.min[0]), self.min[1].min(other.min[1])],
            max: [self.max[0].max(other.max[0]), self.max[1].max(other.max[1])],
        }
    }

    /// Width along the x axis, in database units.
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.max[0] - self.min[0]
    }

    /// Height along the y axis, in database units.
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.max[1] - self.min[1]
    }

    /// Centre of the box, in database units.
    #[must_use]
    pub fn center(&self) -> [f64; 2] {
        [
            (f64::from(self.min[0]) + f64::from(self.max[0])) / 2.0,
            (f64::from(self.min[1]) + f64::from(self.max[1])) / 2.0,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::Bbox;

    #[test]
    fn including_a_point_only_extends_the_axes_it_crosses() {
        let mut bounds = Bbox::from_points([[-7, 3], [4, 8]]);
        bounds.include([0, 6]);
        bounds.include([i32::MIN, 5]);
        bounds.include([1, i32::MAX]);
        assert_eq!(bounds.min, [i32::MIN, 3]);
        assert_eq!(bounds.max, [4, i32::MAX]);
    }
}
