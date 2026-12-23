//! Affine placement transforms.

use crate::bbox::Bbox;
use crate::model::Strans;

/// `(cos, sin)` of `angle` degrees, exact at multiples of 90 degrees.
///
/// GDSII placements rotate by quarter turns, where `sin_cos` leaves a tiny
/// cosine residue that widens a rounded box by one database unit.
#[must_use]
pub fn cos_sin(angle: f64) -> (f64, f64) {
    let angle = angle.rem_euclid(360.0);
    let angle = if angle >= 360.0 { 0.0 } else { angle };
    let quarter = angle / 90.0;
    if (quarter - quarter.round()).abs() < 1e-12 {
        match quarter.round() as i64 % 4 {
            0 => (1.0, 0.0),
            1 => (0.0, 1.0),
            2 => (-1.0, 0.0),
            _ => (0.0, -1.0),
        }
    } else {
        let radians = angle.to_radians();
        (radians.cos(), radians.sin())
    }
}

/// An affine transform `p' = m * p + t`, in database units.
///
/// Produced from a structure's [`Strans`] and placement point, and composed
/// down the reference hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// Linear part, row-major.
    pub m: [[f64; 2]; 2],
    /// Translation part.
    pub t: [f64; 2],
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// The identity transform.
    pub const IDENTITY: Transform = Transform {
        m: [[1.0, 0.0], [0.0, 1.0]],
        t: [0.0, 0.0],
    };

    /// Builds the transform of a structure reference from its `strans` and
    /// placement origin.
    ///
    /// Reflection is applied about the x axis *before* rotation, and
    /// magnification scales the result, matching the GDSII definition.
    /// `abs_mag` / `abs_angle` are recorded on [`Strans`] but do not affect the
    /// local transform.
    #[must_use]
    pub fn from_strans(strans: &Strans, origin: [i32; 2]) -> Self {
        Self::from_strans_exact(strans, [f64::from(origin[0]), f64::from(origin[1])])
    }

    /// Like [`Transform::from_strans`], with an exact `f64` placement origin in
    /// database units.
    #[must_use]
    pub fn from_strans_exact(strans: &Strans, origin: [f64; 2]) -> Self {
        let (cos, sin) = cos_sin(strans.angle);
        let reflect = if strans.reflection { -1.0 } else { 1.0 };
        let mag = strans.mag;
        Transform {
            m: [
                [cos * mag, -sin * reflect * mag],
                [sin * mag, cos * reflect * mag],
            ],
            t: origin,
        }
    }

    /// Returns `self ∘ child` — `child` applied first, then `self`.
    #[must_use]
    pub fn compose(&self, child: &Transform) -> Transform {
        let m = [
            [
                self.m[0][0] * child.m[0][0] + self.m[0][1] * child.m[1][0],
                self.m[0][0] * child.m[0][1] + self.m[0][1] * child.m[1][1],
            ],
            [
                self.m[1][0] * child.m[0][0] + self.m[1][1] * child.m[1][0],
                self.m[1][0] * child.m[0][1] + self.m[1][1] * child.m[1][1],
            ],
        ];
        let t = [
            self.m[0][0] * child.t[0] + self.m[0][1] * child.t[1] + self.t[0],
            self.m[1][0] * child.t[0] + self.m[1][1] * child.t[1] + self.t[1],
        ];
        Transform { m, t }
    }

    /// Returns a copy translated by `offset` in database units.
    #[must_use]
    pub fn translated(self, offset: [f64; 2]) -> Transform {
        Transform {
            m: self.m,
            t: [self.t[0] + offset[0], self.t[1] + offset[1]],
        }
    }

    /// Applies the transform to an integer point.
    #[must_use]
    pub fn apply(&self, point: [i32; 2]) -> [f64; 2] {
        self.apply_f([f64::from(point[0]), f64::from(point[1])])
    }

    /// Applies the transform to a floating-point point.
    #[must_use]
    pub fn apply_f(&self, point: [f64; 2]) -> [f64; 2] {
        [
            self.m[0][0] * point[0] + self.m[0][1] * point[1] + self.t[0],
            self.m[1][0] * point[0] + self.m[1][1] * point[1] + self.t[1],
        ]
    }

    /// Applies the transform to a bounding box, rounding outward.
    #[must_use]
    pub fn apply_bbox(&self, bbox: Bbox) -> Bbox {
        self.bbox_at_extremes(bbox, self.t, self.t)
    }

    /// Bounds of copies translated from the first to the last column and row.
    /// Each axis reaches its extremes independently, even on a skew grid.
    pub(crate) fn apply_array_bbox(&self, bbox: Bbox, col: [f64; 2], row: [f64; 2]) -> Bbox {
        // Add the offset to the origin first, just as for an individual copy.
        // Reassociating a fractional translation can change outward rounding.
        let low = std::array::from_fn(|i| self.t[i] + (col[i].min(0.0) + row[i].min(0.0)));
        let high = std::array::from_fn(|i| self.t[i] + (col[i].max(0.0) + row[i].max(0.0)));
        self.bbox_at_extremes(bbox, low, high)
    }

    fn bbox_at_extremes(&self, bbox: Bbox, low: [f64; 2], high: [f64; 2]) -> Bbox {
        if bbox.is_empty() {
            return Bbox::EMPTY;
        }
        let linear = Self {
            m: self.m,
            t: [0.0; 2],
        };
        let mut out = Bbox::EMPTY;
        for corner in [
            [bbox.min[0], bbox.min[1]],
            [bbox.max[0], bbox.min[1]],
            [bbox.min[0], bbox.max[1]],
            [bbox.max[0], bbox.max[1]],
        ] {
            let [x, y] = linear.apply(corner);
            out.include_range_f([x + low[0], y + low[1]], [x + high[0], y + high[1]]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_box_stays_on_the_grid() {
        let child = Bbox::from_points([[0, 0], [150_000, 540]]);
        let turned = [
            (90.0, [[-540, 0], [0, 150_000]]),
            (180.0, [[-150_000, -540], [0, 0]]),
            (270.0, [[0, -150_000], [540, 0]]),
        ];
        for (angle, corners) in turned {
            let strans = Strans {
                angle,
                ..Default::default()
            };
            let placed = Transform::from_strans(&strans, [0, 0]).apply_bbox(child);
            assert_eq!(placed, Bbox::from_points(corners), "at {angle} degrees");
        }
        let reflected = Transform::from_strans(
            &Strans {
                angle: 180.0,
                reflection: true,
                ..Default::default()
            },
            [100, 0],
        );
        assert_eq!(
            reflected.apply_bbox(child),
            Bbox::from_points([[-149_900, 0], [100, 540]])
        );
        let turn = |angle| {
            Transform::from_strans(
                &Strans {
                    angle,
                    ..Default::default()
                },
                [0, 0],
            )
        };
        let composed = turn(270.0)
            .compose(&turn(270.0))
            .compose(&turn(270.0))
            .compose(&turn(270.0));
        assert_eq!(composed.m, Transform::IDENTITY.m);
        let shifted = turn(270.0).compose(&Transform::from_strans(
            &Strans {
                angle: 90.0,
                ..Default::default()
            },
            [10, 20],
        ));
        assert_eq!(shifted.m, Transform::IDENTITY.m);
        assert_eq!(shifted.t, [20.0, -10.0]);
        let half = Transform::from_strans_exact(&Strans::default(), [0.5, 0.0]);
        assert_eq!(
            half.apply_bbox(child),
            Bbox::from_points([[0, 0], [150_001, 540]])
        );
    }

    #[test]
    fn array_bounds_match_every_placement() {
        let child = Bbox::from_points([[-7, -3], [11, 17]]);
        for (angle, reflection, mag) in [(0.0, false, 1.0), (90.0, true, 1.5), (37.0, true, 0.7)] {
            let base = Transform::from_strans(
                &Strans {
                    angle,
                    reflection,
                    mag,
                    ..Default::default()
                },
                [101, -203],
            );
            let col = [-10.0 / 3.0, 2.5];
            let row = [1.25, -7.0 / 3.0];
            for (cols, rows) in [(1, 1), (1, 4), (3, 1), (3, 4)] {
                let mut expected = Bbox::EMPTY;
                for i in 0..cols {
                    for j in 0..rows {
                        let offset =
                            std::array::from_fn(|k| f64::from(i) * col[k] + f64::from(j) * row[k]);
                        let placement = base.translated(offset);
                        for corner in [[-7, -3], [-7, 17], [11, -3], [11, 17]] {
                            expected.include_f(placement.apply(corner));
                        }
                    }
                }
                let c = col.map(|s| f64::from(cols - 1) * s);
                let r = row.map(|s| f64::from(rows - 1) * s);
                assert_eq!(base.apply_array_bbox(child, c, r), expected);
                assert_eq!(base.apply_array_bbox(Bbox::EMPTY, c, r), Bbox::EMPTY);
            }
        }
    }
}
