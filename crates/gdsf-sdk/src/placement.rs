//! The transform of a placed reference, and how gdsfactory moves one.
//!
//! A [`Placement`] is KLayout's complex transform as a GDSII reference stores
//! it: reflect about the x axis (when `mirror`), rotate by `angle` degrees
//! counter-clockwise, scale by `mag`, then translate by `origin`. The origin
//! is in database units but kept unrounded, as gdsfactory keeps its
//! floating-point transform: rounding to the grid happens once, where a
//! position leaves the builder (a port, the stored reference).

use crate::ComponentError;
use gdsf_types::{Bbox, Port, Profile, Strans};

/// A reference's transform: `p' = R(angle) · M(mirror) · p · mag + origin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// Rotation in degrees, counter-clockwise.
    pub angle: f64,
    /// Reflection about the x axis, applied before the rotation.
    pub mirror: bool,
    /// Magnification.
    pub mag: f64,
    /// Translation, in database units (unrounded).
    pub origin: [f64; 2],
}

impl Default for Placement {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// An angle in `[0, 360)`.
fn normalized(angle: f64) -> f64 {
    let angle = angle.rem_euclid(360.0);
    // `rem_euclid` of a tiny negative angle is 360.0 itself.
    if angle >= 360.0 {
        0.0
    } else {
        angle
    }
}

/// `(cos, sin)` of `angle` degrees, exact at multiples of 90°.
fn cos_sin(angle: f64) -> (f64, f64) {
    let quarter = normalized(angle) / 90.0;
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

/// A database-unit coordinate on the grid: rounded half away from zero.
#[must_use]
pub fn on_grid(value: f64) -> i32 {
    value.round() as i32
}

/// Whether a database-unit coordinate is on the grid: within 1e-6 dbu of an
/// integer, so the float noise of a micron-to-dbu division (0.3 / 0.001 is
/// 299.99999999999994) does not make a coordinate off grid (issue #29).
#[must_use]
pub fn is_on_grid(value: f64) -> bool {
    (value - value.round()).abs() < 1e-6
}

/// Scale the signed edges in the port frame. Reflection lives on the port,
/// and the process rules (minimum radius and simplification) stay in DBU.
pub(crate) fn magnify_aperture(profile: &mut Profile, mag: f64) -> Result<(), ComponentError> {
    if mag == 1.0 {
        return Ok(());
    }
    if !mag.is_finite() || mag <= 0.0 {
        return Err(ComponentError::InvalidPortScale);
    }
    let edge = |value: i32| {
        let scaled = (f64::from(value) * mag).round();
        if scaled.abs() > f64::from(i32::MAX) {
            return Err(ComponentError::InvalidPortScale);
        }
        Ok(scaled as i32)
    };
    let mut value = profile.value().clone();
    for band in &mut value.bands {
        band.min = edge(band.min)?;
        band.max = edge(band.max)?;
    }
    if &value != profile.value() {
        *profile = Profile::new(value, profile.label().to_owned(), None)
            .map_err(|_| ComponentError::InvalidPortScale)?;
    }
    Ok(())
}

impl Placement {
    /// No transform.
    pub const IDENTITY: Placement = Placement {
        angle: 0.0,
        mirror: false,
        mag: 1.0,
        origin: [0.0, 0.0],
    };

    /// A translation by `offset`.
    #[must_use]
    pub fn translation(offset: [f64; 2]) -> Self {
        Self {
            origin: offset,
            ..Self::IDENTITY
        }
    }

    /// A rotation by `angle` degrees about the origin.
    #[must_use]
    pub fn rotation(angle: f64) -> Self {
        Self {
            angle,
            ..Self::IDENTITY
        }
    }

    /// The placement of a GDSII reference: its `strans` (none is the
    /// identity) and its origin.
    #[must_use]
    pub fn from_strans(strans: Option<&Strans>, origin: [i32; 2]) -> Self {
        Self::from_strans_exact(strans, [f64::from(origin[0]), f64::from(origin[1])])
    }

    /// Like [`Placement::from_strans`], with an exact `f64` origin in database
    /// units.
    #[must_use]
    pub fn from_strans_exact(strans: Option<&Strans>, origin: [f64; 2]) -> Self {
        match strans {
            None => Self::translation(origin),
            Some(strans) => Self {
                angle: strans.angle,
                mirror: strans.reflection,
                mag: strans.mag,
                origin,
            },
        }
    }

    /// The placement of a stored [`Sref`](gdsf_types::Sref), honouring its
    /// exact origin when recorded.
    #[must_use]
    pub fn from_sref(sref: &gdsf_types::Sref) -> Self {
        Self::from_strans_exact(sref.strans.as_ref(), sref.placement_origin())
    }

    /// The GDSII `strans` of this placement: none for a plain translation.
    #[must_use]
    pub fn strans(&self) -> Option<Strans> {
        if self.angle == 0.0 && !self.mirror && self.mag == 1.0 {
            None
        } else {
            Some(Strans {
                reflection: self.mirror,
                abs_mag: false,
                abs_angle: false,
                mag: self.mag,
                angle: self.angle,
            })
        }
    }

    /// This placement with its origin snapped to the grid.
    #[must_use]
    pub fn snapped(self) -> Placement {
        let [x, y] = self.grid_origin();
        Placement {
            origin: [f64::from(x), f64::from(y)],
            ..self
        }
    }

    /// Whether this is a **Manhattan** transform (issue #29):
    /// a multiple of 90° and an integer magnification, so a grid origin
    /// takes every grid point to a grid point. An all-angle turn or a
    /// fractional scale places exactly.
    #[must_use]
    pub fn is_manhattan(&self) -> bool {
        let quarter = normalized(self.angle) / 90.0;
        (quarter - quarter.round()).abs() < 1e-12 && self.mag.fract() == 0.0
    }

    /// Whether this is a **grid** transform: Manhattan, with its origin on
    /// the grid. A reference placed by any other is off grid.
    #[must_use]
    pub fn is_grid(&self) -> bool {
        self.is_manhattan() && self.origin.iter().all(|value| is_on_grid(*value))
    }

    /// This placement settled by the kind of transform it is (issue #29): a Manhattan transform is snapped to the grid, as
    /// gdsfactory snaps an instance, and an all-angle one is kept exact.
    #[must_use]
    pub fn settled(self) -> Placement {
        if self.is_manhattan() {
            self.snapped()
        } else {
            self.cleaned()
        }
    }

    /// This placement with each origin coordinate that is on the grid (within
    /// float noise) put exactly on it, and any other left exact.
    #[must_use]
    pub fn cleaned(self) -> Placement {
        let clean = |value: f64| {
            if is_on_grid(value) {
                value.round()
            } else {
                value
            }
        };
        Placement {
            origin: [clean(self.origin[0]), clean(self.origin[1])],
            ..self
        }
    }

    /// The origin on the grid.
    #[must_use]
    pub fn grid_origin(&self) -> [i32; 2] {
        [on_grid(self.origin[0]), on_grid(self.origin[1])]
    }

    /// The linear part applied to `point` (no translation).
    pub(crate) fn linear(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let y = if self.mirror { -y } else { y };
        let (cos, sin) = cos_sin(self.angle);
        [
            (cos * x - sin * y) * self.mag,
            (sin * x + cos * y) * self.mag,
        ]
    }

    /// `point` transformed, unrounded.
    #[must_use]
    pub fn apply(&self, point: [f64; 2]) -> [f64; 2] {
        let [x, y] = self.linear(point);
        [x + self.origin[0], y + self.origin[1]]
    }

    /// `self ∘ inner`: `inner` first, then `self`.
    #[must_use]
    pub fn compose(&self, inner: &Placement) -> Placement {
        let angle = if self.mirror {
            self.angle - inner.angle
        } else {
            self.angle + inner.angle
        };
        Placement {
            angle: normalized(angle),
            mirror: self.mirror ^ inner.mirror,
            mag: self.mag * inner.mag,
            origin: self.apply(inner.origin),
        }
    }

    /// The transform that undoes this one.
    #[must_use]
    pub fn inverse(&self) -> Placement {
        // M·R(-a) = R(a)·M, so a reflected placement inverts to the same angle.
        let angle = if self.mirror { self.angle } else { -self.angle };
        let linear = Placement {
            angle: normalized(angle),
            mirror: self.mirror,
            mag: 1.0 / self.mag,
            origin: [0.0, 0.0],
        };
        let [x, y] = linear.apply(self.origin);
        Placement {
            origin: [-x, -y],
            ..linear
        }
    }

    /// Place a port, retaining its exact position if it lands off grid.
    ///
    /// # Panics
    ///
    /// Panics if the magnification or resulting aperture is invalid.
    /// Use [`Self::try_port`] for a transform supplied by a caller or a file.
    #[must_use]
    pub fn port(&self, port: &Port) -> Port {
        self.try_port(port).expect("valid placed port profile")
    }

    /// Place a port and scale its cross-section about its own centre.
    ///
    /// # Errors
    ///
    /// [`ComponentError::InvalidPortScale`] for a nonpositive or nonfinite
    /// magnification or an aperture that does not fit the database grid.
    pub fn try_port(&self, port: &Port) -> Result<Port, ComponentError> {
        let position = self.apply(port.exact_position());
        let angle = if self.mirror {
            self.angle - port.angle
        } else {
            self.angle + port.angle
        };
        let snapped = [on_grid(position[0]), on_grid(position[1])];
        let on_grid = position.iter().all(|value| is_on_grid(*value));
        let mut placed = Port {
            position: snapped,
            exact: (!on_grid).then_some(position),
            angle: normalized(angle),
            mirror: self.mirror ^ port.mirror,
            ..port.clone()
        };
        magnify_aperture(&mut placed.cross_section, self.mag)?;
        Ok(placed)
    }

    /// `bbox` placed by this transform: the box of its four corners, each
    /// placed and put on the grid, as KLayout (and so gdsfactory) rounds the
    /// vertices of a transformed shape.
    #[must_use]
    pub fn bbox(&self, bbox: Bbox) -> Bbox {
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
            let [x, y] = self.apply([f64::from(corner[0]), f64::from(corner[1])]);
            out.include([on_grid(x), on_grid(y)]);
        }
        out
    }

    /// A reflected frame constrains the next component only if reflecting
    /// the aperture changes its bands. In particular a mirrored symmetric
    /// bend must not unexpectedly reverse every downstream bend in a spiral.
    pub(crate) fn connection_target(port: &Port) -> Placement {
        let mut target = Self::of_port(port);
        target.mirror = target.mirror && port.cross_section.value().is_asymmetric();
        target
    }

    /// A port as a transform: at its position, turned to its angle, and
    /// reflected when the port carries a mirror.
    ///
    #[must_use]
    pub fn of_port(port: &Port) -> Placement {
        let [x, y] = port.exact_position();
        Placement {
            angle: port.angle,
            mirror: port.mirror,
            mag: 1.0,
            origin: [x, y],
        }
    }
}

/// gdsfactory's `mirror(p1, p2)` transform for a reference whose current
/// bounds are `bbox`: a reflection across the line through `p1` and `p2`,
/// plus kfactory's displacement from the bounds' lower corner (`DInstance.
/// dmirror` in the pinned gdsfactory), so it is not a pure reflection when
/// the reference is away from the line.
#[must_use]
pub fn kfactory_mirror(p1: [f64; 2], p2: [f64; 2], bbox: Bbox) -> Placement {
    let v = [p2[0] - p1[0], p2[1] - p1[1]];
    let disp = if bbox.is_empty() {
        [0.0, 0.0]
    } else {
        [f64::from(bbox.min[0]), f64::from(bbox.min[1])]
    };
    let angle = v[1].atan2(v[0]).to_degrees().rem_euclid(180.0) * 2.0;
    // Where the line through `disp`, perpendicular to `v`, meets the mirror
    // line (KLayout's `DEdge.cut_point` on the two infinite lines).
    let w = [-v[1], v[0]];
    let denominator = v[0] * w[1] - v[1] * w[0];
    let cross = if denominator == 0.0 {
        p1
    } else {
        let t = ((disp[0] - p1[0]) * w[1] - (disp[1] - p1[1]) * w[0]) / denominator;
        [p1[0] + t * v[0], p1[1] + t * v[1]]
    };
    Placement {
        angle: normalized(angle),
        mirror: true,
        mag: 1.0,
        origin: [2.0 * (cross[0] - disp[0]), 2.0 * (cross[1] - disp[1])],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9
    }

    #[test]
    fn quarter_turns_are_exact() {
        let turned = Placement::rotation(90.0).apply([10.0, 0.0]);
        assert_eq!(turned, [0.0, 10.0]);
        assert_eq!(Placement::rotation(-90.0).apply([10.0, 0.0]), [0.0, -10.0]);
    }

    #[test]
    fn composing_then_inverting_is_the_identity() {
        let a = Placement {
            angle: 30.0,
            mirror: true,
            mag: 1.0,
            origin: [5.0, -3.0],
        };
        let b = Placement {
            angle: 75.0,
            mirror: false,
            mag: 1.0,
            origin: [-2.0, 7.0],
        };
        let point = [3.0, 4.0];
        assert!(close(a.compose(&b).apply(point), a.apply(b.apply(point))));
        assert!(close(a.inverse().apply(a.apply(point)), point));
        assert!(close(b.compose(&b.inverse()).apply(point), point));
    }

    #[test]
    fn a_placement_is_settled_by_its_kind() {
        let manhattan = Placement {
            angle: 90.0,
            mirror: false,
            mag: 1.0,
            origin: [0.4, 2.6],
        };
        assert_eq!(manhattan.settled().origin, [0.0, 3.0]);
        let all_angle = Placement {
            angle: 30.0,
            ..manhattan
        };
        assert_eq!(all_angle.settled().origin, [0.4, 2.6]);
        assert!(!all_angle.settled().is_grid());
        // Float noise is cleaned, not kept as off grid.
        let noisy = Placement::translation([299.999_999_999_999_94, 0.0]);
        assert!(noisy.is_grid());
        assert_eq!(noisy.cleaned().origin, [300.0, 0.0]);
    }

    #[test]
    fn rounding_to_the_same_edges_keeps_the_producer() {
        let origin = gdsf_types::ProfileOrigin::new("kit.wire", gdsf_types::CellKey(42));
        let bound = Profile::rectangle(1, 0, 500).bind("wire".into(), origin);
        let mut profile = bound.clone();
        magnify_aperture(&mut profile, 1.001).unwrap();
        assert_eq!(profile, bound);
        magnify_aperture(&mut profile, 1.01).unwrap();
        assert_eq!(profile.label(), "wire");
        assert!(profile.origin().is_none());
    }

    #[test]
    fn invalid_aperture_scales_leave_the_binding_intact() {
        let original = Profile::rectangle(1, 0, 1000);
        // At 4e6 both edges fit in i32 but their difference does not.
        for mag in [0.0, -1.0, f64::NAN, f64::INFINITY, 4e6, 5e6] {
            let mut profile = original.clone();
            assert_eq!(
                magnify_aperture(&mut profile, mag),
                Err(ComponentError::InvalidPortScale)
            );
            assert_eq!(profile, original);
        }
    }

    #[test]
    fn a_mirrored_port_turns_the_other_way() {
        let port = Port {
            name: "o2".to_owned(),
            position: [10, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 500),
            domain: Default::default(),
            info: Default::default(),
            mirror: false,
        };
        // Reflected about the x axis, then turned a quarter.
        let placed = Placement {
            angle: 90.0,
            mirror: true,
            mag: 1.0,
            origin: [0.0, 0.0],
        }
        .port(&port);
        assert_eq!(placed.position, [0, 10]);
        assert_eq!(placed.angle, 90.0);
        assert!(placed.mirror);
        assert!(!Placement::connection_target(&placed).mirror);
        let asymmetric = Port {
            cross_section: gdsf_types::Profile::rectangle(1, 0, 501),
            ..placed.clone()
        };
        assert!(Placement::connection_target(&asymmetric).mirror);
        let second = Placement {
            mirror: true,
            ..Placement::IDENTITY
        }
        .port(&placed);
        assert!(!second.mirror);
        assert_eq!(second.cross_section, port.cross_section);
    }
}
