//! Cross-sections and path extrusion.
//!
//! A [`CrossSection`] is a pure transverse profile: an ordered list of
//! [`Band`]s (a layer pair and a signed transverse extent, in database units),
//! with the first band the core. [`extrude`] sweeps a profile along a polyline
//! path, producing one boundary polygon per band plus a port at each end of the
//! core band. The only extrusion policy a profile carries is its per-band
//! simplification tolerances (gdsfactory's `cladding_simplify`); port maps,
//! insets and transitions stay the caller's.

use crate::definition::{ParamValue, Params, Reference};
use crate::model::{Boundary, Element, Port};

/// One transverse band of a cross-section: a strip on the layer `(layer,
/// datatype)` from `min` to `max`, in database units, signed about the path.
/// The first band of a [`CrossSection`] is its core.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Band {
    /// GDS layer number.
    pub layer: i16,
    /// GDS datatype.
    pub datatype: i16,
    /// Near signed transverse extent, in database units.
    pub min: i32,
    /// Far signed transverse extent, in database units.
    pub max: i32,
}

impl Band {
    /// A band on `(layer, datatype)` between `min` and `max` (normalized so
    /// `min <= max`).
    #[must_use]
    pub fn new(layer: i16, datatype: i16, min: i32, max: i32) -> Self {
        Band {
            layer,
            datatype,
            min: min.min(max),
            max: min.max(max),
        }
    }

    /// The band's width, in database units.
    #[must_use]
    pub fn width(&self) -> i32 {
        self.max - self.min
    }
}

/// A transverse profile: ordered [`Band`]s, the indices of those that carry the
/// default port (`core_bands`), and the minimum bend radius the profile
/// supports. Immutable and serializable.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct CrossSection {
    /// Qualified name (`module.function`), or empty for an anonymous profile.
    pub name: String,
    /// Ordered bands; order is canonical and is what `core_bands` indexes.
    pub bands: Vec<Band>,
    /// Sorted, deduplicated, non-empty indices into `bands` that carry the
    /// default port.
    ///
    #[serde(default = "default_core_bands")]
    pub core_bands: Vec<usize>,
    /// Minimum bend radius the profile supports, in database units
    /// (0 = unspecified).
    ///
    #[serde(default)]
    pub radius_min: i64,
    /// The physical domain the profile carries: its ports inherit it. A built-in or anonymous profile is unspecified.
    ///
    #[serde(default)]
    pub domain: crate::symbol_placement::PortDomain,
    /// Per-band simplification tolerances `(band, tolerance)`, in database
    /// units, that every [`extrude`] of the profile applies to a band the
    /// caller names no tolerance for (gdsfactory's `cladding_simplify`).
    ///
    #[serde(default)]
    pub simplify: Vec<(usize, i64)>,
}

fn default_core_bands() -> Vec<usize> {
    vec![0]
}

impl CrossSection {
    /// A profile with the given bands and band 0 the port-bearing core.
    #[must_use]
    pub fn new(name: impl Into<String>, bands: Vec<Band>) -> Self {
        CrossSection {
            name: name.into(),
            bands,
            core_bands: vec![0],
            radius_min: 0,
            domain: crate::symbol_placement::PortDomain::Unspecified,
            simplify: Vec::new(),
        }
    }

    /// Sets the core group: the band indices that carry the default port. They
    /// are sorted and deduplicated; an empty or out-of-range set panics.
    #[must_use]
    pub fn with_core_bands(mut self, core_bands: impl IntoIterator<Item = usize>) -> Self {
        let mut core_bands: Vec<usize> = core_bands.into_iter().collect();
        core_bands.sort_unstable();
        core_bands.dedup();
        assert!(!core_bands.is_empty(), "core_bands must not be empty");
        assert!(
            core_bands.iter().all(|&index| index < self.bands.len()),
            "core_bands out of range"
        );
        self.core_bands = core_bands;
        self
    }

    /// Sets the minimum bend radius the profile supports.
    #[must_use]
    pub fn with_radius_min(mut self, radius_min: i64) -> Self {
        self.radius_min = radius_min;
        self
    }

    /// Sets the per-band simplification tolerances (database units) every
    /// extrusion applies by default.
    #[must_use]
    pub fn with_simplify(mut self, simplify: Vec<(usize, i64)>) -> Self {
        self.simplify = simplify;
        self
    }

    /// Sets the physical domain its ports inherit.
    #[must_use]
    pub fn with_domain(mut self, domain: crate::symbol_placement::PortDomain) -> Self {
        self.domain = domain;
        self
    }

    /// Whether the profile has no bands (nothing to extrude).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bands.is_empty()
    }

    /// The first band of the core group, if any: the main band a built-in
    /// reference is built from.
    ///
    #[must_use]
    pub fn core(&self) -> Option<Band> {
        self.core_bands
            .first()
            .and_then(|&index| self.bands.get(index))
            .copied()
    }

    /// Whether the profile is asymmetric, by gdsfactory's own predicate: the core's two edges mirror each other **and** every
    /// band has its mirror `(layer, lo, hi) -> (layer, -hi, -lo)` present. A
    /// symmetric profile answers `false`, so both sides of it are equivalent
    /// and the port mirror it records never moves its geometry.
    ///
    #[must_use]
    pub fn is_asymmetric(&self) -> bool {
        let Some(core) = self.core() else {
            return false;
        };
        if core.min != -core.max {
            return true;
        }
        let bands: std::collections::BTreeSet<(i16, i16, i32, i32)> = self
            .bands
            .iter()
            .map(|band| (band.layer, band.datatype, band.min, band.max))
            .collect();
        !bands
            .iter()
            .all(|&(layer, datatype, min, max)| bands.contains(&(layer, datatype, -max, -min)))
    }

    /// The core group's bands as `(layer, datatype, width)` in database units:
    /// the one rule two ports' profiles must agree on to join.    ///
    #[must_use]
    pub fn core_band_keys(&self) -> Vec<(i16, i16, i32)> {
        self.core_bands
            .iter()
            .filter_map(|&index| self.bands.get(index))
            .map(|band| (band.layer, band.datatype, band.width()))
            .collect()
    }

    /// The core group's `(layer, datatype)` pairs as an order-independent,
    /// deduplicated set: the one rule two ports' profiles must agree on to be
    /// one **schematic node**. It is
    /// [`core_band_keys`](Self::core_band_keys) projected onto identity —
    /// width is geometry, not identity, so a thin trace landing on a large pad
    /// is still one metal node. The full bands remain the rule for
    /// **realization** ([`core_band_keys`](Self::core_band_keys)).
    ///
    #[must_use]
    pub fn core_layers(&self) -> Vec<(i16, i16)> {
        let mut layers: Vec<(i16, i16)> = self
            .core_bands
            .iter()
            .filter_map(|&index| self.bands.get(index))
            .map(|band| (band.layer, band.datatype))
            .collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }

    /// The core group's transverse extent: `(min, max)` over its bands.
    #[must_use]
    pub fn core_extent(&self) -> Option<(i32, i32)> {
        let mut bands = self
            .core_bands
            .iter()
            .filter_map(|&index| self.bands.get(index));
        let first = bands.next()?;
        Some(bands.fold((first.min, first.max), |(lo, hi), band| {
            (lo.min(band.min), hi.max(band.max))
        }))
    }
}

/// The single profile a route sweeps, from each endpoint's resolved profile and
/// reference (`(profile, reference)`).
///
/// The fast path returns the shared profile when every endpoint resolves to
/// exactly one cross-section. Otherwise, when `lenient` is set (a route whose
/// materializer is the built-in polygon fallback), endpoints
/// that are the **same cross-section apart from their core-band extents** are
/// reconciled to the narrowest core: the same `core_bands` indices, the same
/// `(layer, datatype)` per index, and identical non-core bands, with each core
/// band taken from the endpoint carrying the narrowest one and `radius_min` the
/// maximum. `None` when the endpoints cannot be one sweep.
///
#[must_use]
pub fn unify_route_profile(
    profiles: &[(CrossSection, Reference)],
    lenient: bool,
) -> Option<(CrossSection, Reference)> {
    let (first, first_reference) = profiles.first()?;
    if profiles.iter().all(|(profile, _)| profile == first) {
        return Some((first.clone(), first_reference.clone()));
    }
    if !lenient {
        return None;
    }
    // Same cross-section except the core band extents: same core group and
    // indices, same `(layer, datatype)` per core band, identical non-core
    // bands. `radius_min` and the name may differ (neither is swept geometry).
    let same_structure = |a: &CrossSection, b: &CrossSection| {
        a.bands.len() == b.bands.len()
            && a.core_bands == b.core_bands
            && a.core_bands.iter().all(|&index| {
                let (x, y) = (&a.bands[index], &b.bands[index]);
                x.layer == y.layer && x.datatype == y.datatype
            })
            && (0..a.bands.len())
                .filter(|index| !a.core_bands.contains(index))
                .all(|index| a.bands[index] == b.bands[index])
    };
    if !profiles
        .iter()
        .all(|(profile, _)| same_structure(first, profile))
    {
        return None;
    }
    let core_width = |profile: &CrossSection| -> i64 {
        profile
            .core_bands
            .iter()
            .map(|&index| i64::from(profile.bands[index].width()))
            .sum()
    };
    let base = profiles
        .iter()
        .enumerate()
        .min_by_key(|(_, (profile, _))| core_width(profile))
        .map(|(index, _)| index)?;
    let mut sweep = profiles[base].0.clone();
    let core_bands = sweep.core_bands.clone();
    for &index in &core_bands {
        sweep.bands[index] = profiles
            .iter()
            .map(|(profile, _)| profile.bands[index])
            .min_by_key(|band| (band.width(), band.min))
            .expect("profiles is not empty");
    }
    sweep.radius_min = profiles
        .iter()
        .map(|(profile, _)| profile.radius_min)
        .max()
        .unwrap_or(0);
    Some((sweep, profiles[base].1.clone()))
}

/// What [`extrude`] produced: boundary polygons and ports.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Extrusion {
    /// One boundary per band, on the band's own layer pair, in database units.
    pub elements: Vec<Element>,
    /// The core group's ports first, then each `extra_ports` band's.
    pub ports: Vec<Port>,
    /// How many leading `ports` are the core group's (0 or 2), so the caller
    /// can replace their reference with the profile's.
    ///
    pub core_ports: usize,
}

/// A cross-section profile realized by a factory at a parameter set: the parameters and the profile they produced. A factory is a
/// definition (schema-only); its profiles are content-addressed realizations,
/// like a pcell's cells.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct CrossSectionRealization {
    /// The factory call's canonical parameters.
    pub params: Params,
    /// The profile they produced.
    pub cross_section: CrossSection,
}

/// The built-in profile a `gdsf.builtin.rect` or `gdsf.builtin.cross_section`
/// reference denotes: self-contained, rebuilt directly from the reference's
/// database-unit parameters with no store lookup.
#[must_use]
pub fn builtin_profile(reference: &Reference) -> Option<CrossSection> {
    if reference.definition == crate::definition::BUILTIN_CROSS_SECTION {
        let layer = i16::try_from(reference.params.get("layer")?.as_int()?).ok()?;
        let datatype = i16::try_from(reference.params.get("datatype")?.as_int()?).ok()?;
        let width = i32::try_from(reference.params.get("width")?.as_int()?).ok()?;
        let profile = CrossSection::new(
            "rect",
            vec![Band::new(layer, datatype, -width / 2, width / 2)],
        );
        return Some(profile);
    }
    if reference.definition == crate::definition::BUILTIN_INLINE_CROSS_SECTION {
        let ParamValue::Sequence(items) = reference.params.get("bands")? else {
            return None;
        };
        let mut bands = Vec::with_capacity(items.len());
        for item in items {
            let ParamValue::Sequence(parts) = item else {
                return None;
            };
            if parts.len() != 4 {
                return None;
            }
            let layer = i16::try_from(parts[0].as_int()?).ok()?;
            let datatype = i16::try_from(parts[1].as_int()?).ok()?;
            let min = i32::try_from(parts[2].as_int()?).ok()?;
            let max = i32::try_from(parts[3].as_int()?).ok()?;
            bands.push(Band::new(layer, datatype, min, max));
        }
        let name = match reference.params.get("name") {
            Some(ParamValue::Str(name)) => name.clone(),
            None => String::new(),
            _ => return None,
        };
        let core_bands = match reference.params.get("core_bands") {
            Some(ParamValue::Sequence(indices)) => indices
                .iter()
                .map(|value| usize::try_from(value.as_int()?).ok())
                .collect::<Option<Vec<_>>>()?,
            None => vec![0],
            _ => return None,
        };
        let radius_min = match reference.params.get("radius_min") {
            Some(value) => value.as_int()?,
            None => 0,
        };
        let domain = match reference.params.get("domain") {
            Some(ParamValue::Str(text)) => crate::symbol_placement::PortDomain::parse(text)?,
            None => crate::symbol_placement::PortDomain::Unspecified,
            _ => return None,
        };
        let simplify = match reference.params.get("simplify") {
            Some(ParamValue::Sequence(pairs)) => pairs
                .iter()
                .map(|pair| match pair {
                    ParamValue::Sequence(parts) if parts.len() == 2 => Some((
                        usize::try_from(parts[0].as_int()?).ok()?,
                        parts[1].as_int()?,
                    )),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            None => Vec::new(),
            _ => return None,
        };
        return Some(CrossSection {
            name,
            bands,
            core_bands,
            radius_min,
            domain,
            simplify,
        });
    }
    None
}

/// Sweeps `cross_section` along `path` (a polyline of database-unit points),
/// one boundary polygon per band.
///
/// `ports` names the core group's port at each end (`None` omits it). Each
/// `extra_ports` entry `(band, start, end)` adds a port on that band at each
/// end, offset to the band's centre. `simplify` gives a band index a tolerance
/// (database units) its offset polylines are Douglas-Peucker simplified at
/// before rounding; a band it does not name takes the
/// profile's own tolerance, if any. Every port names the built-in rect of the
/// band it sits on; the caller replaces the core group's with the profile
/// reference. A path shorter than two points, or a profile
/// with no bands, yields nothing.
///
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn extrude(
    path: &[[i32; 2]],
    cross_section: &CrossSection,
    ports: Option<(&str, &str)>,
    extra_ports: &[(usize, &str, &str)],
    simplify: &[(usize, f64)],
    insets: &[(usize, f64, f64)],
    angles: Option<(f64, f64)>,
    exact: Option<&[[f64; 2]]>,
    band_offsets: &[(usize, Vec<f64>, Vec<f64>)],
    profiles: Option<(&Reference, &Reference)>,
) -> Extrusion {
    // A sample belongs to an input vertex. Keep the same projection for
    // both edges when snapping merges consecutive vertices. Otherwise a
    // single sub-grid segment can turn the entire taper into a straight.
    if band_offsets.iter().any(|(i, near, far)| {
        *i >= cross_section.bands.len() || near.len() != path.len() || far.len() != path.len()
    }) {
        return Extrusion::default();
    }
    let mut retained = Vec::new();
    let points = dedup(path, (!band_offsets.is_empty()).then_some(&mut retained));
    if points.len() < 2 {
        return Extrusion::default();
    }
    let mut elements = Vec::new();
    for (index, band) in cross_section.bands.iter().enumerate() {
        if band.width() <= 0 {
            continue;
        }
        // A width/offset function gives every point its own edges; without one
        // the band's constant offsets are what sweep.
        let (far_at, near_at) = match band_offsets.iter().find(|(at, _, _)| *at == index) {
            Some((_, near, far)) => (
                retained.iter().map(|&i| far[i]).collect(),
                retained.iter().map(|&i| near[i]).collect(),
            ),
            _ => (
                vec![f64::from(band.max); points.len()],
                vec![f64::from(band.min); points.len()],
            ),
        };
        let mut far = offset_polyline_varying(&points, &far_at);
        let mut near = offset_polyline_varying(&points, &near_at);
        let tolerance = simplify
            .iter()
            .find(|(band, _)| *band == index)
            .map(|(_, tolerance)| *tolerance)
            .or_else(|| {
                cross_section
                    .simplify
                    .iter()
                    .find(|(band, _)| *band == index)
                    .map(|(_, tolerance)| *tolerance as f64)
            });
        if let Some(tolerance) = tolerance {
            far = crate::simplify(&far, tolerance);
            near = crate::simplify(&near, tolerance);
        }
        let mut xy: Vec<i32> = Vec::with_capacity((far.len() + near.len() + 1) * 2);
        for point in far.iter().chain(near.iter().rev()) {
            xy.push(point[0].round() as i32);
            xy.push(point[1].round() as i32);
        }
        xy.push(far[0][0].round() as i32);
        xy.push(far[0][1].round() as i32);
        elements.push(Element::Boundary(Boundary {
            exact: None,
            elflags: None,
            plex: None,
            layer: band.layer,
            datatype: band.datatype,
            xy,
            props: Vec::new(),
        }));
    }

    // An **inset** moves a port that far along the path from its end, so its
    // tangent is the one *there* — gdsfactory's `extrude(insets=...)`
    // (`path.py`, measured: an inset endpoint keeps that point's tangent, not
    // the extrusion's).
    // The inset walk uses the caller's **exact** polyline when it has one: the
    // grid-rounded points shift a tangent by ~0.07 degrees, which an inset port
    // would inherit.
    let inset_of = |band: usize, from_end: bool| -> Option<f64> {
        insets
            .iter()
            .find(|(index, _, _)| *index == band)
            .map(|(_, start, end)| if from_end { *end } else { *start })
            .filter(|inset| *inset > 0.0)
    };
    let (start_at, start_angle) = match inset_of(0, false) {
        Some(inset) => inset_tangent_exact(&points, exact, inset, false),
        // A path knows its own start/end tangents, which a polyline only
        // approximates (an euler's last segment is 15.124 where its analytic end
        // angle is 15): the caller's, when it has them, are what gdsfactory uses.
        None => (
            points[0],
            normalize_angle(
                angles.map_or_else(|| segment_angle(points[0], points[1]), |(start, _)| start)
                    + 180.0,
            ),
        ),
    };
    let (end_at, end_angle) = match inset_of(0, true) {
        Some(inset) => inset_tangent_exact(&points, exact, inset, true),
        None => (
            points[points.len() - 1],
            normalize_angle(angles.map_or_else(
                || segment_angle(points[points.len() - 2], points[points.len() - 1]),
                |(_, end)| end,
            )),
        ),
    };
    let mut port_list = Vec::new();
    let mut core_ports = 0;
    if let (Some(core), Some((start, end))) = (cross_section.core(), ports) {
        // A per-end profile (a width/offset function) replaces the caller's, so
        // the port reports the profile that end was swept at.
        let start_reference = profiles.map_or_else(
            || Reference::builtin(core.layer, core.datatype, core.width()),
            |(start, _)| start.clone(),
        );
        let end_reference = profiles.map_or_else(
            || Reference::builtin(core.layer, core.datatype, core.width()),
            |(_, end)| end.clone(),
        );
        port_list.push(Port {
            name: start.to_owned(),
            position: start_at,
            exact: None,
            angle: start_angle,
            cross_section: start_reference,
            domain: cross_section.domain,
            info: crate::info::Info::new(),
            // The start port of an asymmetric profile is the reflected one.
            mirror: cross_section.is_asymmetric(),
        });
        port_list.push(Port {
            name: end.to_owned(),
            position: end_at,
            exact: None,
            angle: end_angle,
            cross_section: end_reference,
            domain: cross_section.domain,
            info: crate::info::Info::new(),
            mirror: false,
        });
        core_ports = 2;
    }
    for &(index, start, end) in extra_ports {
        let Some(band) = cross_section.bands.get(index) else {
            continue;
        };
        let offsets = band_offsets.iter().find(|(i, _, _)| *i == index);
        let face = |end: bool| {
            let (low, high) = if let Some((_, near, far)) = offsets {
                let i = if end {
                    retained[retained.len() - 1]
                } else {
                    retained[0]
                };
                (near[i], far[i])
            } else {
                (f64::from(band.min), f64::from(band.max))
            };
            (
                (low + high) / 2.0,
                Reference::builtin(band.layer, band.datatype, (high - low).round() as i32),
            )
        };
        let (start_centre, start_reference) = face(false);
        let (end_centre, end_reference) = face(true);
        port_list.push(Port {
            name: start.to_owned(),
            position: endpoint_offset(&points, true, start_centre),
            exact: None,
            angle: start_angle,
            cross_section: start_reference,
            // A band port sits on a built-in profile: no domain of its own.
            domain: crate::symbol_placement::PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: cross_section.is_asymmetric(),
        });
        port_list.push(Port {
            name: end.to_owned(),
            position: endpoint_offset(&points, false, end_centre),
            exact: None,
            angle: end_angle,
            cross_section: end_reference,
            domain: crate::symbol_placement::PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: false,
        });
    }
    Extrusion {
        elements,
        ports: port_list,
        core_ports,
    }
}

/// The path's start (`at_start`) or end point offset `d` along its end
/// segment's right-hand normal: where a band's centre meets the end face.
fn endpoint_offset(points: &[[i32; 2]], at_start: bool, d: f64) -> [i32; 2] {
    // The end port is based at the path's last point but keeps the last
    // segment's direction, so its normal is the same side as the start's.
    let (base, a, b) = if at_start {
        (points[0], points[0], points[1])
    } else {
        (
            points[points.len() - 1],
            points[points.len() - 2],
            points[points.len() - 1],
        )
    };
    let dx = f64::from(b[0] - a[0]);
    let dy = f64::from(b[1] - a[1]);
    let len = dx.hypot(dy);
    if len <= 1e-9 {
        return base;
    }
    let offset = shift(
        [f64::from(base[0]), f64::from(base[1])],
        (dx / len, dy / len),
        d,
    );
    [offset[0].round() as i32, offset[1].round() as i32]
}

/// Drops consecutive duplicate points (and, if the path repeats its start,
/// that too); a degenerate path becomes empty.
fn dedup(path: &[[i32; 2]], mut retained: Option<&mut Vec<usize>>) -> Vec<[i32; 2]> {
    let mut out: Vec<[i32; 2]> = Vec::with_capacity(path.len());
    for (i, point) in path.iter().enumerate() {
        if out.last() != Some(point) {
            out.push(*point);
            if let Some(indices) = retained.as_mut() {
                indices.push(i);
            }
        }
    }
    if out.len() >= 2 && out.first() == out.last() {
        out.pop();
        if let Some(indices) = retained {
            indices.pop();
        }
    } else if out.len() >= 2 {
        // Prefer the last sample of a run at the far face, so that
        // neither of the two endpoint widths can be lost.
        if let Some(indices) = retained {
            indices[out.len() - 1] = path.len() - 1;
        }
    }
    out
}

/// The outward angle of the segment from `a` to `b`, in degrees counter-
/// clockwise from +x.
/// [`inset_tangent`] over the caller's **exact** polyline, rounding the point it
/// finds; the grid-rounded one is the fallback.
fn inset_tangent_exact(
    points: &[[i32; 2]],
    exact: Option<&[[f64; 2]]>,
    inset: f64,
    from_end: bool,
) -> ([i32; 2], f64) {
    let Some(exact) = exact else {
        return inset_tangent(points, inset, from_end);
    };
    let ordered: Vec<[f64; 2]> = if from_end {
        exact.iter().rev().copied().collect()
    } else {
        exact.to_vec()
    };
    let mut walked = 0.0;
    for pair in ordered.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = f64::hypot(b[0] - a[0], b[1] - a[1]);
        if walked + length >= inset {
            let t = if length > 0.0 {
                (inset - walked) / length
            } else {
                0.0
            };
            let at = [
                (a[0] + t * (b[0] - a[0])).round() as i32,
                (a[1] + t * (b[1] - a[1])).round() as i32,
            ];
            // The walk is reversed for an end inset, so its pair reads
            // backwards: the tangent in the path's own direction is `a - b`.
            let angle = if from_end {
                (a[1] - b[1]).atan2(a[0] - b[0]).to_degrees()
            } else {
                (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees() + 180.0
            };
            return (at, normalize_angle(angle));
        }
        walked += length;
    }
    inset_tangent(points, inset, from_end)
}

/// The point `inset` (in the polyline's own units) along `points` from its end,
/// and the tangent of the segment that point lies on — the port an inset names.
fn inset_tangent(points: &[[i32; 2]], inset: f64, from_end: bool) -> ([i32; 2], f64) {
    let ordered: Vec<[i32; 2]> = if from_end {
        points.iter().rev().copied().collect()
    } else {
        points.to_vec()
    };
    let mut walked = 0.0;
    for pair in ordered.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let length = f64::hypot(f64::from(b[0] - a[0]), f64::from(b[1] - a[1]));
        if walked + length >= inset {
            let t = if length > 0.0 {
                (inset - walked) / length
            } else {
                0.0
            };
            let at = [
                (f64::from(a[0]) + t * f64::from(b[0] - a[0])).round() as i32,
                (f64::from(a[1]) + t * f64::from(b[1] - a[1])).round() as i32,
            ];
            // The tangent in the **path's own direction**: the walk is reversed
            // for an end inset, so its pair reads backwards. An end port faces
            // along the path; a start port faces backwards, as the un-inset one
            // does.
            let angle = if from_end {
                segment_angle(b, a)
            } else {
                segment_angle(a, b) + 180.0
            };
            return (at, normalize_angle(angle));
        }
        walked += length;
    }
    let last = *ordered.last().unwrap_or(&points[points.len() - 1]);
    (last, 0.0)
}

fn segment_angle(a: [i32; 2], b: [i32; 2]) -> f64 {
    let dx = f64::from(b[0] - a[0]);
    let dy = f64::from(b[1] - a[1]);
    dy.atan2(dx).to_degrees()
}

fn normalize_angle(angle: f64) -> f64 {
    angle.rem_euclid(360.0)
}

/// Offsets a polyline along its right-hand normal (`(dy, -dx)`), mitering the
/// joins, with a **per-point** offset: a width/offset function makes every
/// point's offset its own. Endpoints offset perpendicular to their end segment.
/// The result stays in database units as `f64`, so a caller can simplify
/// before rounding.
///
fn offset_polyline_varying(points: &[[i32; 2]], offsets: &[f64]) -> Vec<[f64; 2]> {
    let d = |index: usize| offsets.get(index).copied().unwrap_or(0.0);
    let n = points.len();
    let mut out = Vec::with_capacity(n);
    // Unit direction of each segment, as (dx, dy); None for a zero-length one.
    let mut dirs: Vec<Option<(f64, f64)>> = Vec::with_capacity(n - 1);
    for window in points.windows(2) {
        let a = [f64::from(window[0][0]), f64::from(window[0][1])];
        let b = [f64::from(window[1][0]), f64::from(window[1][1])];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        dirs.push((len > 1e-9).then(|| (dx / len, dy / len)));
    }
    for (index, point) in points.iter().enumerate() {
        let p = [f64::from(point[0]), f64::from(point[1])];
        let prev = if index > 0 { dirs[index - 1] } else { None };
        let next = if index + 1 < n { dirs[index] } else { None };
        out.push(match (prev, next) {
            (None, Some(dir)) => shift(p, dir, d(index)),
            (Some(dir), None) => shift(p, dir, d(index)),
            (Some(a), Some(b)) => miter(p, a, b, d(index)),
            (None, None) => p,
        });
    }
    out
}

/// The right-hand normal of a unit direction `(dx, dy)`.
fn normal(dir: (f64, f64)) -> (f64, f64) {
    (dir.1, -dir.0)
}

/// `p` offset by `d` along the normal of `dir`.
fn shift(p: [f64; 2], dir: (f64, f64), d: f64) -> [f64; 2] {
    let n = normal(dir);
    [p[0] + d * n.0, p[1] + d * n.1]
}

/// The miter point of the two offset lines through `p` for directions `a`, `b`;
/// falls back to the second line's perpendicular when they are parallel.
fn miter(p: [f64; 2], a: (f64, f64), b: (f64, f64), d: f64) -> [f64; 2] {
    let pa = shift(p, a, d);
    let pb = shift(p, b, d);
    let denom = a.0 * b.1 - a.1 * b.0;
    if denom.abs() < 1e-9 {
        return pb;
    }
    let t = ((pb[0] - pa[0]) * b.1 - (pb[1] - pa[1]) * b.0) / denom;
    [pa[0] + t * a.0, pa[1] + t * a.1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band_polygon(extrusion: &Extrusion) -> &[i32] {
        match &extrusion.elements[0] {
            Element::Boundary(boundary) => &boundary.xy,
            _ => panic!("expected a boundary"),
        }
    }

    #[test]
    fn core_layers_projects_identity_without_width_or_aux_bands() {
        // Identity is the core group's `(layer, datatype)` set —
        // order-independent and deduplicated — while `core_band_keys` keeps the
        // width for realization.
        let profile = CrossSection::new(
            "pair",
            vec![
                Band::new(2, 0, -100, 100),
                Band::new(1, 0, -250, 250),
                Band::new(9, 0, -500, 500),
            ],
        )
        .with_core_bands([0, 1]);
        assert_eq!(profile.core_layers(), vec![(1, 0), (2, 0)]);
        assert_eq!(profile.core_band_keys(), vec![(2, 0, 200), (1, 0, 500)]);
    }

    #[test]
    fn unify_route_profile_necks_to_the_narrowest_core() {
        // The built-in (lenient) rule reconciles a width-only
        // change at the narrowest core, independent of endpoint order; the
        // strict rule still demands one profile.
        let wide = (
            CrossSection::new("strip", vec![Band::new(1, 0, -50, 50)]),
            Reference::builtin(1, 0, 100),
        );
        let narrow = (
            CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]),
            Reference::builtin(1, 0, 20),
        );
        assert_eq!(
            unify_route_profile(&[wide.clone(), narrow.clone()], false),
            None
        );
        let (profile, reference) =
            unify_route_profile(&[wide.clone(), narrow.clone()], true).expect("reconciled");
        assert_eq!(profile.bands, vec![Band::new(1, 0, -10, 10)]);
        assert_eq!(reference, narrow.1);
        // B→A stores the same geometry and names the same narrow reference.
        let (reverse, reverse_reference) =
            unify_route_profile(&[narrow.clone(), wide.clone()], true).expect("reconciled");
        assert_eq!(reverse, profile);
        assert_eq!(reverse_reference, narrow.1);
    }

    #[test]
    fn unify_route_profile_refuses_a_different_core_or_cladding() {
        let strip = (
            CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]),
            Reference::builtin(1, 0, 20),
        );
        let other_core = (
            CrossSection::new("strip", vec![Band::new(2, 0, -10, 10)]),
            Reference::builtin(2, 0, 20),
        );
        let rib = (
            CrossSection::new(
                "rib",
                vec![Band::new(1, 0, -10, 10), Band::new(2, 0, -20, 20)],
            ),
            Reference::builtin(1, 0, 20),
        );
        // A different core layer is not one node, even for the built-in.
        assert_eq!(
            unify_route_profile(&[strip.clone(), other_core], true),
            None
        );
        // Nor is a different cladding: the sweep has no width-only rule for it.
        assert_eq!(unify_route_profile(&[strip.clone(), rib], true), None);
        // An identical pair never needs the lenient rule.
        let (profile, _) =
            unify_route_profile(&[strip.clone(), strip.clone()], false).expect("shared");
        assert_eq!(profile, strip.0);
    }

    #[test]
    fn a_sampled_sweep_retains_both_faces_when_points_coincide() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -1, 1)]);
        let result = extrude(
            &[[0, 0], [0, 0], [10, 0], [10, 0]],
            &xs,
            None,
            &[],
            &[],
            &[],
            None,
            None,
            &[(0, vec![-1., -2., -3., -4.], vec![1., 2., 3., 4.])],
            None,
        );
        assert_eq!(band_polygon(&result), &[0, -1, 10, -4, 10, 4, 0, 1, 0, -1]);
    }

    #[test]
    fn a_straight_sweep_is_a_rectangle_with_two_ports() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        let result = extrude(
            &[[0, 0], [100, 0]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None,
        );
        assert_eq!(result.elements.len(), 1);
        assert_eq!(
            band_polygon(&result),
            &[0, -10, 100, -10, 100, 10, 0, 10, 0, -10]
        );
        assert_eq!(result.ports.len(), 2);
        assert_eq!(result.ports[0].name, "o1");
        assert_eq!(result.ports[0].position, [0, 0]);
        assert_eq!(result.ports[0].angle, 180.0);
        assert_eq!(result.ports[0].cross_section, Reference::builtin(1, 0, 20));
        assert_eq!(result.ports[1].position, [100, 0]);
        assert_eq!(result.ports[1].angle, 0.0);
    }

    #[test]
    fn a_band_extrudes_on_its_own_datatype() {
        // A band on (1, 5) draws on (1, 5), its ports name a
        // built-in profile on (1, 5), and that profile rebuilds the same band.
        let xs = CrossSection::new("strip", vec![Band::new(1, 5, -10, 10)]);
        let result = extrude(
            &[[0, 0], [100, 0]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None,
        );
        match &result.elements[0] {
            Element::Boundary(boundary) => {
                assert_eq!((boundary.layer, boundary.datatype), (1, 5));
            }
            _ => panic!("expected a boundary"),
        }
        let reference = &result.ports[0].cross_section;
        assert_eq!(*reference, Reference::builtin(1, 5, 20));
        let profile = builtin_profile(reference).expect("a built-in profile");
        assert_eq!(profile.bands, vec![Band::new(1, 5, -10, 10)]);
    }

    #[test]
    fn auxiliary_bands_add_geometry_but_not_ports() {
        let xs = CrossSection::new(
            "rib",
            vec![Band::new(1, 0, -10, 10), Band::new(2, 0, -30, 30)],
        );
        let result = extrude(
            &[[0, 0], [0, 100]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None,
        );
        assert_eq!(result.elements.len(), 2);
        assert_eq!(result.ports.len(), 2);
        // A vertically swept core: ports face down and up.
        assert_eq!(result.ports[0].angle, 270.0);
        assert_eq!(result.ports[1].angle, 90.0);
    }

    #[test]
    fn a_corner_is_mitered() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -5, 5)]);
        let result = extrude(
            &[[0, 0], [100, 0], [100, 100]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None,
        );
        let xy = band_polygon(&result);
        // The outer miter corner is (105, -5): the two offset lines (y = -5 and
        // x = 105) meet there.
        assert!(xy.as_chunks::<2>().0.contains(&[105, -5]), "{xy:?}");
        // And the inner one is (95, 5).
        assert!(xy.as_chunks::<2>().0.contains(&[95, 5]), "{xy:?}");
    }

    #[test]
    fn simplify_drops_a_band_point_within_tolerance() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        let path = [[0, 0], [50, 1], [100, 0]];
        let full = extrude(
            &path,
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None,
        );
        let simple = extrude(
            &path,
            &xs,
            Some(("o1", "o2")),
            &[],
            &[(0, 5.0)],
            &[],
            None,
            None,
            &[],
            None,
        );
        let points = |extrusion: &Extrusion| match &extrusion.elements[0] {
            Element::Boundary(boundary) => boundary.xy.len(),
            _ => panic!("expected a boundary"),
        };
        assert!(
            points(&simple) < points(&full),
            "{} !< {}",
            points(&simple),
            points(&full)
        );
    }

    #[test]
    fn a_profile_tolerance_simplifies_unless_the_caller_names_one() {
        let plain = CrossSection::new("rib", vec![Band::new(1, 0, -10, 10)]);
        let simplified = plain.clone().with_simplify(vec![(0, 5)]);
        let path = [[0, 0], [50, 1], [100, 0]];
        let run = |xs: &CrossSection, simplify: &[(usize, f64)]| {
            let extrusion = extrude(
                &path,
                xs,
                Some(("o1", "o2")),
                &[],
                simplify,
                &[],
                None,
                None,
                &[],
                None,
            );
            match &extrusion.elements[0] {
                Element::Boundary(boundary) => boundary.xy.len(),
                _ => panic!("expected a boundary"),
            }
        };
        assert!(run(&simplified, &[]) < run(&plain, &[]));
        // The caller's own tolerance wins over the profile's.
        assert_eq!(run(&simplified, &[(0, 0.0)]), run(&plain, &[]));
    }

    #[test]
    fn an_inline_reference_round_trips_simplify() {
        let xs = CrossSection::new(
            "rib",
            vec![Band::new(1, 0, -10, 10), Band::new(3, 0, -30, 30)],
        )
        .with_simplify(vec![(1, 50)]);
        let reference = Reference::from_profile(&xs);
        assert_eq!(builtin_profile(&reference), Some(xs));
    }

    #[test]
    fn a_degenerate_path_yields_nothing() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        assert!(extrude(
            &[],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None
        )
        .elements
        .is_empty());
        assert!(extrude(
            &[[0, 0]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None
        )
        .ports
        .is_empty());
        assert!(extrude(
            &[[0, 0], [0, 0]],
            &xs,
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None
        )
        .elements
        .is_empty());
        assert!(extrude(
            &[[0, 0], [10, 0]],
            &CrossSection::new("e", vec![]),
            Some(("o1", "o2")),
            &[],
            &[],
            &[],
            None,
            None,
            &[],
            None
        )
        .elements
        .is_empty());
    }

    #[test]
    fn inline_cross_section_round_trips_losslessly() {
        let plain = CrossSection::new("rect", vec![Band::new(1, 0, -250, 250)]);
        let plain_ref = Reference::from_profile(&plain);
        assert_eq!(plain_ref, Reference::builtin(1, 0, 500));
        assert_eq!(builtin_profile(&plain_ref), Some(plain));

        let asym = CrossSection::new(
            "asym",
            vec![Band::new(1, 0, -250, 250), Band::new(2, 5, 250, 1000)],
        )
        .with_core_bands([0, 1])
        .with_radius_min(5000)
        .with_domain(crate::symbol_placement::PortDomain::Optical);
        let inline_ref = Reference::from_profile(&asym);
        assert!(inline_ref.is_builtin());
        assert!(inline_ref.builtin_key().is_some());
        assert_eq!(
            inline_ref.definition,
            crate::definition::BUILTIN_INLINE_CROSS_SECTION
        );
        assert_eq!(builtin_profile(&inline_ref), Some(asym));
    }
}
