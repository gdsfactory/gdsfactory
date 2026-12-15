//! Affine placement transforms.

use crate::bbox::Bbox;
use crate::model::Strans;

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
        let angle = strans.angle.to_radians();
        let (sin, cos) = angle.sin_cos();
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
        if bbox.is_empty() {
            return Bbox::EMPTY;
        }
        let mut out = Bbox::EMPTY;
        for corner in [
            [bbox.min[0], bbox.min[1]],
            [bbox.max[0], bbox.min[1]],
            [bbox.min[0], bbox.max[1]],
            [bbox.max[0], bbox.max[1]],
        ] {
            out.include_f(self.apply(corner));
        }
        out
    }
}
