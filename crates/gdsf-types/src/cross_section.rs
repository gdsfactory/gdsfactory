//! Cross-sections and path extrusion.
//!
//! A [`CrossSection`] is a pure transverse profile: an ordered list of
//! [`Band`]s (a layer pair and a signed transverse extent, in database units),
//! with the first band the core. [`extrude`] sweeps a profile along a polyline
//! path, producing one or more boundary polygons per band plus a port at each
//! end of the core band. The only extrusion policy a profile carries is its per-band
//! simplification tolerances (gdsfactory's `cladding_simplify`); port maps,
//! insets and transitions stay the caller's.

use crate::definition::{ParamValue, Params, Reference};
use crate::model::{Boundary, Element, Port};

/// One transverse band of a cross-section: a strip on the layer `(layer,
/// datatype)` from `min` to `max`, in database units, signed about the path.
/// Core membership is explicit in [`CrossSection::core_bands`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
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
#[derive(Clone, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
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

    /// Whether two facing ports must have opposite effective mirror bits.
    /// Only identical asymmetric apertures constrain handedness. Different
    /// auxiliary stacks can still join by their cores; names and bend rules
    /// are not part of the aperture. This does not check core compatibility.
    #[must_use]
    pub fn requires_opposite_mirrors(&self, other: &Self) -> bool {
        self.bands == other.bands && self.core_bands == other.core_bands && self.is_asymmetric()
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

/// The single profile a route sweeps, from the physical endpoint profiles.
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
pub fn unify_route_profile(profiles: &[CrossSection], lenient: bool) -> Option<CrossSection> {
    let first = profiles.first()?;
    if profiles.iter().all(|profile| profile == first) {
        return Some(first.clone());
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
        .all(|profile| same_structure(first, profile))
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
        .min_by_key(|(_, profile)| core_width(profile))
        .map(|(index, _)| index)?;
    let mut sweep = profiles[base].clone();
    let core_bands = sweep.core_bands.clone();
    for &index in &core_bands {
        sweep.bands[index] = profiles
            .iter()
            .map(|profile| profile.bands[index])
            .min_by_key(|band| (band.width(), band.min))
            .expect("profiles is not empty");
    }
    sweep.radius_min = profiles
        .iter()
        .map(|profile| profile.radius_min)
        .max()
        .unwrap_or(0);
    sweep.name.clear();
    Some(sweep)
}

/// What [`extrude`] produced: boundary polygons and ports.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Extrusion {
    /// One or more boundaries per band, on the band's own layer pair, in
    /// database units.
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
            vec![Band::new(layer, datatype, -(width / 2), width - width / 2)],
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
/// one or more boundary polygons per band.
///
/// `ports` names the core group's port at each end (`None` omits it). Each
/// `extra_ports` entry `(band, start, end)` adds a port on that band at each
/// end, offset to the band's centre. `simplify` gives a band index a tolerance
/// (database units) its offset polylines are Douglas-Peucker simplified at
/// before rounding; a band it does not name takes the
/// profile's own tolerance, if any. Core ports carry the supplied end
/// values (or the constant sweep); auxiliary ports carry the aperture at
/// their own face. `exact` is the same path before rounding, point for point;
/// the edges are offset from it. A path shorter than two points, or a profile
/// with no bands, yields nothing. So does an inset which consumes the
/// path, references a missing band or would require resampling a varying
/// band. Nonzero insets cut or extend each constant band independently.
/// A band that cannot be represented by valid grid contours yields an
/// empty extrusion. Use [try_extrude] to distinguish a failed repair.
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
    profiles: Option<(&crate::Profile, &crate::Profile)>,
) -> Extrusion {
    try_extrude(
        path,
        cross_section,
        ports,
        extra_ports,
        simplify,
        insets,
        angles,
        exact,
        band_offsets,
        profiles,
        false,
    )
    .unwrap_or_default()
}

/// As [extrude], optionally retaining unrounded outlines and port centres.
///
/// # Errors
/// Returns an error if a folded band cannot be represented by valid grid
/// contours without losing material. No partial sweep is returned.
#[allow(clippy::too_many_arguments)]
pub fn try_extrude(
    path: &[[i32; 2]],
    cross_section: &CrossSection,
    ports: Option<(&str, &str)>,
    extra_ports: &[(usize, &str, &str)],
    simplify: &[(usize, f64)],
    insets: &[(usize, f64, f64)],
    angles: Option<(f64, f64)>,
    exact: Option<&[[f64; 2]]>,
    band_offsets: &[(usize, Vec<f64>, Vec<f64>)],
    profiles: Option<(&crate::Profile, &crate::Profile)>,
    keep_exact: bool,
) -> Result<Extrusion, &'static str> {
    // A sample belongs to an input vertex. Keep the same projection for
    // both edges when snapping merges consecutive vertices. Otherwise a
    // single sub-grid segment can turn the entire taper into a straight.
    if band_offsets.iter().any(|(i, near, far)| {
        *i >= cross_section.bands.len() || near.len() != path.len() || far.len() != path.len()
    }) {
        return Ok(Extrusion::default());
    }
    let mut retained = Vec::new();
    let grid = dedup(path, Some(&mut retained));
    if grid.len() < 2 {
        return Ok(Extrusion::default());
    }
    // Between grid vertices a few DBU apart, rounding turns the tangent by many
    // degrees. An edge offset along that normal folds over itself, so offset the
    // unrounded vertices.
    let exact = exact.filter(|exact| !exact.is_empty() && exact.len() == path.len());
    let mut points: Vec<[f64; 2]> = match exact {
        Some(exact) => retained.iter().map(|&i| exact[i]).collect(),
        None => grid.iter().map(|p| p.map(f64::from)).collect(),
    };
    // An out-and-back between just two grid vertices is one open strip.
    // Its return heading and segment must not affect the far face or insets.
    let closed = is_closed(&points);
    let retraced = closed && grid.iter().all(|p| p == &grid[0] || p == &grid[1]);
    let (angles, exact) = if retraced {
        retained.truncate(2);
        points.truncate(2);
        (None, None)
    } else {
        (angles, exact)
    };
    if closed
        && !retraced
        && band_offsets.iter().any(|(_, near, far)| {
            let last = path.len() - 1;
            (near[0] - near[last]).abs() > 1e-6 || (far[0] - far[last]).abs() > 1e-6
        })
    {
        return Ok(Extrusion::default());
    }
    let mut clipped = Vec::new();
    for &(index, start, end) in insets {
        if start == 0.0 && end == 0.0 {
            continue;
        }
        if index >= cross_section.bands.len()
            || band_offsets.iter().any(|(band, _, _)| *band == index)
        {
            return Ok(Extrusion::default());
        }
        let mut spine = exact.unwrap_or(&points).to_vec();
        spine.dedup();
        let Some(trimmed) = inset_path(&spine, start, end) else {
            return Ok(Extrusion::default());
        };
        clipped.push((index, trimmed, start, end));
    }
    let path_for = |band: usize| {
        if let Some((_, spine, start, end)) = clipped.iter().find(|entry| entry.0 == band) {
            (
                spine.as_slice(),
                angles.filter(|_| *start == 0.0).map(|a| a.0),
                angles.filter(|_| *end == 0.0).map(|a| a.1),
            )
        } else {
            (points.as_slice(), angles.map(|a| a.0), angles.map(|a| a.1))
        }
    };
    let mut elements = Vec::new();
    for (index, band) in cross_section.bands.iter().enumerate() {
        if band.width() <= 0 {
            continue;
        }
        let (points, start, end) = path_for(index);
        // The end faces lie on the ports. The first and last segments of a
        // sampled curve are turned from its heading by half a step.
        let facing = (start, end);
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
        let mut far = offset_polyline_varying(points, &far_at, facing);
        let mut near = offset_polyline_varying(points, &near_at, facing);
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
        let raw = tolerance
            .is_some()
            .then(|| (rounded_points(&far), rounded_points(&near)));
        if let Some(tolerance) = tolerance {
            far = crate::simplify(&far, tolerance);
            near = crate::simplify(&near, tolerance);
        }
        let far_xy = rounded_points(&far);
        let near_xy = rounded_points(&near);
        let mut outline_points: Vec<[i32; 2]> =
            Vec::with_capacity(far_xy.len() + near_xy.len() + 1);
        outline_points.extend_from_slice(&far_xy);
        outline_points.extend(near_xy.iter().rev().copied());
        outline_points.push(outline_points[0]);
        let xy: Vec<i32> = outline_points.iter().flatten().copied().collect();
        let mut outline: crate::Contours = xy.into();
        if keep_exact {
            let mut outline_exact: Vec<[f64; 2]> = Vec::with_capacity(far.len() + near.len() + 1);
            outline_exact.extend_from_slice(&far);
            outline_exact.extend(near.iter().rev().copied());
            outline_exact.push(outline_exact[0]);
            if !outline_exact
                .iter()
                .flatten()
                .all(|&value| (value - value.round()).abs() < 1e-6)
            {
                outline.set_exact(Some(outline_exact));
            }
        }
        // Standard GDSII/OASIS software rejects an outline that crosses itself,
        // and a single-segment fold can stay simple while dropping a swept lobe.
        let (raw_far, raw_near) = raw
            .as_ref()
            .map_or((far_xy.as_slice(), near_xy.as_slice()), |(f, n)| {
                (f.as_slice(), n.as_slice())
            });
        let pieces = if !has_folded_segment(raw_far, raw_near)
            && crate::contours::validate::simple_grid(&outline_points)
        {
            vec![outline]
        } else {
            swept_pieces(points, raw_far, raw_near, &far_at, &near_at)?
        };
        elements.extend(pieces.into_iter().map(|geometry| {
            Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: band.layer,
                datatype: band.datatype,
                geometry,
                props: Vec::new(),
            })
        }));
    }

    let mut port_list = Vec::new();
    let mut core_ports = 0;
    if let (Some(_), Some((start, end))) = (cross_section.core(), ports) {
        let (spine, a, b) = path_for(cross_section.core_bands[0]);
        let (start_at, start_exact, start_angle) = band_end(spine, false, 0.0, a);
        let (end_at, end_exact, end_angle) = band_end(spine, true, 0.0, b);
        let (mut start_reference, mut end_reference) = if let Some((a, b)) = profiles {
            (a.clone(), b.clone())
        } else {
            let Ok(profile) =
                crate::Profile::new(cross_section.clone(), cross_section.name.clone(), None)
            else {
                return Ok(Extrusion::default());
            };
            (profile.clone(), profile)
        };
        // The same retained samples drive the polygons and the port apertures.
        // A changed face is a derived value, not another call to the factory.
        if !band_offsets.is_empty() {
            let face = |base: &crate::Profile, sample: usize| {
                let mut value = base.value().clone();
                for (index, near, far) in band_offsets {
                    let band = value.bands.get_mut(*index)?;
                    *band = Band::new(
                        band.layer,
                        band.datatype,
                        near[sample].round() as i32,
                        far[sample].round() as i32,
                    );
                }
                if &value == base.value() {
                    Some(base.clone())
                } else {
                    crate::Profile::new(value, base.label().to_owned(), None).ok()
                }
            };
            let (Some(start), Some(end)) = (
                face(&start_reference, retained[0]),
                face(&end_reference, retained[retained.len() - 1]),
            ) else {
                return Ok(Extrusion::default());
            };
            start_reference = start;
            end_reference = end;
        }
        port_list.push(Port {
            name: start.to_owned(),
            position: start_at,
            exact: keep_exact.then_some(start_exact).flatten(),
            angle: start_angle,
            domain: start_reference.value().domain,
            mirror: start_reference.value().is_asymmetric(),
            cross_section: start_reference,
            info: crate::info::Info::new(),
            // The start port of an asymmetric profile is the reflected one.
        });
        port_list.push(Port {
            name: end.to_owned(),
            position: end_at,
            exact: keep_exact.then_some(end_exact).flatten(),
            angle: end_angle,
            domain: end_reference.value().domain,
            cross_section: end_reference,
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
                crate::Profile::rectangle(
                    band.layer,
                    band.datatype,
                    (high - low).abs().round() as i32,
                ),
            )
        };
        let (start_centre, start_reference) = face(false);
        let (end_centre, end_reference) = face(true);
        let (spine, a, b) = path_for(index);
        let (start_at, start_exact, start_angle) = band_end(spine, false, start_centre, a);
        let (end_at, end_exact, end_angle) = band_end(spine, true, end_centre, b);
        port_list.push(Port {
            name: start.to_owned(),
            position: start_at,
            exact: keep_exact.then_some(start_exact).flatten(),
            angle: start_angle,
            cross_section: start_reference,
            // A band port sits on a built-in profile: no domain of its own.
            domain: crate::symbol_placement::PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: cross_section.is_asymmetric(),
        });
        port_list.push(Port {
            name: end.to_owned(),
            position: end_at,
            exact: keep_exact.then_some(end_exact).flatten(),
            angle: end_angle,
            cross_section: end_reference,
            domain: crate::symbol_placement::PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: false,
        });
    }
    Ok(Extrusion {
        elements,
        ports: port_list,
        core_ports,
    })
}

/// Walk an inset from each end in path order. Keep only vertices strictly
/// inside the surviving interval: at a vertex it is the *remaining* segment
/// that defines the face normal. A negative inset extends an end segment.
fn inset_path(points: &[[f64; 2]], start: f64, end: f64) -> Option<Vec<[f64; 2]>> {
    let mut at = vec![0.0];
    for pair in points.windows(2) {
        let distance = (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
        at.push(at.last()? + distance);
    }
    let length = *at.last()?;
    let stop = length - end;
    if length <= 0.0 || start >= stop || start >= length || stop <= 0.0 {
        return None;
    }
    let point = |d: f64| {
        let i = at.partition_point(|s| *s < d).clamp(1, at.len() - 1);
        let t = (d - at[i - 1]) / (at[i] - at[i - 1]);
        std::array::from_fn(|j| points[i - 1][j] + t * (points[i][j] - points[i - 1][j]))
    };
    let mut out = vec![point(start)];
    for (&s, &p) in at.iter().zip(points) {
        // An extension replaces the old endpoint; leaving it as a
        // redundant vertex can kink a sloped edge when it snaps.
        if s > start.max(0.0) && s < stop.min(length) {
            out.push(p);
        }
    }
    out.push(point(stop));
    // A sub-grid remnant cannot support two distinct end faces.
    out.windows(2)
        .any(|w| rounded(w[0]) != rounded(w[1]))
        .then_some(out)
}

fn rounded(point: [f64; 2]) -> [i32; 2] {
    point.map(|v| v.round() as i32)
}

/// Position and outward heading on one band's own path. The caller's
/// analytic heading survives at an untouched end. An auxiliary band sits
/// on the face of the swept polygon, perpendicular to the same heading.
fn band_end(
    points: &[[f64; 2]],
    from_end: bool,
    offset: f64,
    angle: Option<f64>,
) -> ([i32; 2], Option<[f64; 2]>, f64) {
    let last = points.len() - 1;
    let i = if from_end { last - 1 } else { 0 };
    let dx = points[i + 1][0] - points[i][0];
    let dy = points[i + 1][1] - points[i][1];
    let len = dx.hypot(dy);
    let base = points[if from_end { last } else { 0 }];
    let position = if offset == 0.0 || (angle.is_none() && len == 0.0) {
        base
    } else {
        let dir = angle.map_or_else(|| (dx / len, dy / len), crate::transform::cos_sin);
        shift(base, dir, offset)
    };
    let heading = angle.unwrap_or_else(|| dy.atan2(dx).to_degrees());
    let off_grid = position
        .iter()
        .any(|&value| (value - value.round()).abs() >= 1e-6);
    (
        rounded(position),
        off_grid.then_some(position),
        (heading + if from_end { 0.0 } else { 180.0 }).rem_euclid(360.0),
    )
}

/// Allow floating-point noise from a full turn, but do not join distinct
/// endpoints just because they round to the same grid vertex.
fn is_closed(points: &[[f64; 2]]) -> bool {
    let n = points.len();
    n > 2 && (points[0][0] - points[n - 1][0]).hypot(points[0][1] - points[n - 1][1]) <= 1e-6
}

/// Drop consecutive duplicates only: the closing segment belongs to the sweep.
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
    if out.len() >= 2 {
        // Prefer the last sample of a run at the far face, so that
        // neither of the two endpoint widths can be lost.
        if let Some(indices) = retained {
            indices[out.len() - 1] = path.len() - 1;
        }
    }
    out
}

fn direction(a: [f64; 2], b: [f64; 2]) -> Option<(f64, f64)> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dy);
    (len > 1e-9).then(|| (dx / len, dy / len))
}

/// Offsets a polyline along its right-hand normal (`(dy, -dx)`), mitering the
/// joins, with a **per-point** offset: a width/offset function makes every
/// point's offset its own. Endpoints offset perpendicular to their end segment.
/// The result stays in database units as `f64`, so a caller can simplify
/// before rounding.
///
fn offset_polyline_varying(
    points: &[[f64; 2]],
    offsets: &[f64],
    facing: (Option<f64>, Option<f64>),
) -> Vec<[f64; 2]> {
    let d = |index: usize| offsets.get(index).copied().unwrap_or(0.0);
    let n = points.len();
    let mut out = Vec::with_capacity(n);
    let dirs: Vec<_> = points.windows(2).map(|w| direction(w[0], w[1])).collect();
    let unit = crate::transform::cos_sin;
    let closed = is_closed(points);
    let count = if closed { n - 1 } else { n };
    for (index, point) in points[..count].iter().enumerate() {
        let p = *point;
        let prev = if index > 0 {
            dirs[index - 1]
        } else if closed {
            dirs[n - 2]
        } else {
            None
        };
        let next = if index + 1 < n { dirs[index] } else { None };
        out.push(match (prev, next) {
            (None, Some(dir)) => shift(p, facing.0.map_or(dir, unit), d(index)),
            (Some(dir), None) => shift(p, facing.1.map_or(dir, unit), d(index)),
            (Some(a), Some(b)) => miter(p, a, b, d(index)),
            (None, None) => p,
        });
    }
    if closed {
        out.push(out[0]);
    }
    out
}

fn rounded_points(points: &[[f64; 2]]) -> Vec<[i32; 2]> {
    points
        .iter()
        .map(|p| [p[0].round() as i32, p[1].round() as i32])
        .collect()
}

fn has_folded_segment(far: &[[i32; 2]], near: &[[i32; 2]]) -> bool {
    far.windows(2)
        .zip(near.windows(2))
        .any(|(far, near)| crate::boolean::grid::is_folded_quad([far[0], far[1], near[1], near[0]]))
}

/// The area a folded band covers, as the union of one quad per path segment
/// between its far and near edges. Crossed quads are split into positively
/// wound triangles at their crossing point so opposite lobes add even when
/// their signed areas cancel.
fn swept_pieces(
    points: &[[f64; 2]],
    far: &[[i32; 2]],
    near: &[[i32; 2]],
    far_at: &[f64],
    near_at: &[f64],
) -> Result<Vec<crate::Contours>, &'static str> {
    let mut quads: Vec<[[i32; 2]; 4]> = far
        .windows(2)
        .zip(near.windows(2))
        .map(|(far, near)| [far[0], far[1], near[1], near[0]])
        .collect();
    let last = points.len() - 1;
    let first = usize::from(!is_closed(points));
    for i in first..last {
        if far_at[i] <= 0.0 || near_at[i] >= 0.0 {
            continue;
        }
        let prev = if i == 0 { last - 1 } else { i - 1 };
        let p = points[i];
        let (Some(a), Some(b)) = (direction(points[prev], p), direction(p, points[i + 1])) else {
            continue;
        };
        // Closely spaced samples of a curve share the mitered face.
        if a.0 * b.0 + a.1 * b.1 >= 0.9 {
            continue;
        }
        // An inside miter can run past a short leg and pinch its strip.
        let face = |dir| [far_at[i], near_at[i]].map(|d| rounded(shift(p, dir, d)));
        [quads[prev][1], quads[prev][2]] = face(a);
        [quads[i][0], quads[i][3]] = face(b);
        let turn = a.0 * b.1 - a.1 * b.0;
        if turn > 1e-9 {
            quads.push([rounded(p), quads[prev][1], far[i], quads[i][0]]);
        } else if turn < -1e-9 {
            quads.push([rounded(p), quads[i][3], near[i], quads[prev][2]]);
        }
    }
    crate::boolean::grid::union_quads(&quads)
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
            Element::Boundary(boundary) => boundary.geometry.exterior().xy,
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
        let wide = CrossSection::new("strip", vec![Band::new(1, 0, -50, 50)]);
        let narrow = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        assert_eq!(
            unify_route_profile(&[wide.clone(), narrow.clone()], false),
            None
        );
        let profile =
            unify_route_profile(&[wide.clone(), narrow.clone()], true).expect("reconciled");
        assert_eq!(profile.bands, vec![Band::new(1, 0, -10, 10)]);

        // B→A stores the same geometry and names the same narrow reference.
        let reverse =
            unify_route_profile(&[narrow.clone(), wide.clone()], true).expect("reconciled");
        assert_eq!(reverse, profile);
    }

    #[test]
    fn unify_route_profile_refuses_a_different_core_or_cladding() {
        let strip = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        let other_core = CrossSection::new("strip", vec![Band::new(2, 0, -10, 10)]);
        let rib = CrossSection::new(
            "rib",
            vec![Band::new(1, 0, -10, 10), Band::new(2, 0, -20, 20)],
        );
        // A different core layer is not one node, even for the built-in.
        assert_eq!(
            unify_route_profile(&[strip.clone(), other_core], true),
            None
        );
        // Nor is a different cladding: the sweep has no width-only rule for it.
        assert_eq!(unify_route_profile(&[strip.clone(), rib], true), None);
        // An identical pair never needs the lenient rule.
        let profile = unify_route_profile(&[strip.clone(), strip.clone()], false).expect("shared");
        assert_eq!(profile, strip);
    }

    #[test]
    fn a_sampled_sweep_retains_both_faces_when_points_coincide() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -1, 1)]);
        let result = extrude(
            &[[0, 0], [0, 0], [10, 0], [10, 0]],
            &xs,
            Some(("a", "b")),
            &[],
            &[],
            &[],
            None,
            None,
            &[(0, vec![-1., -2., -3., -4.], vec![1., 2., 3., 4.])],
            None,
        );
        assert_eq!(band_polygon(&result), &[0, -1, 10, -4, 10, 4, 0, 1, 0, -1]);
        assert_eq!(result.ports[0].cross_section.primary().width(), 2);
        assert_eq!(result.ports[1].cross_section.primary().width(), 8);
    }

    #[test]
    fn an_extension_replaces_the_endpoint_before_snapping() {
        let path = [[0., 0.], [10., 0.], [20., 10.]];
        let extended = inset_path(&path, -1., -2.).unwrap();
        assert_eq!(extended.len(), 3);
        assert_eq!(extended[0], [-1., 0.]);
        assert_eq!(extended[1], [10., 0.]);
        assert_eq!(rounded(extended[2]), [21, 11]);
    }

    #[test]
    fn only_matching_asymmetric_apertures_constrain_mirrors() {
        let core = Band::new(1, 0, -10, 10);
        let bands = vec![core, Band::new(2, 0, 15, 25)];
        let bare = CrossSection::new("bare", vec![core]);
        let a = CrossSection::new("a", bands.clone());
        let b = CrossSection::new("b", bands).with_radius_min(100);
        assert!(a.requires_opposite_mirrors(&b));
        assert!(!a.requires_opposite_mirrors(&b.with_core_bands([1])));
        assert!(!a.requires_opposite_mirrors(&bare));
        assert!(!bare.requires_opposite_mirrors(&bare));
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
        assert_eq!(
            result.ports[0].cross_section.primary(),
            Band::new(1, 0, -10, 10)
        );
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
        let profile = reference.value();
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
            Element::Boundary(boundary) => boundary.geometry.exterior().xy.len(),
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
                Element::Boundary(boundary) => boundary.geometry.exterior().xy.len(),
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
            None,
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
            None,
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
            None,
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
            None,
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

    fn assert_valid_contours(extrusion: &Extrusion) -> i128 {
        assert!(!extrusion.elements.is_empty());
        let mut twice_area = 0i128;
        for element in &extrusion.elements {
            let Element::Boundary(boundary) = element else {
                panic!("expected a boundary");
            };
            let rings: Vec<Vec<[f64; 2]>> = boundary
                .geometry
                .contours()
                .map(|r| r.points().iter().map(|p| p.map(f64::from)).collect())
                .collect();
            assert!(
                crate::Contours::checked(rings).is_ok(),
                "invalid snapped contour: {:?}",
                boundary.geometry
            );
            twice_area += boundary.geometry.exterior().twice_area();
            for hole in boundary.geometry.holes() {
                twice_area += hole.twice_area();
            }
        }
        twice_area
    }

    #[test]
    fn short_legs_keep_the_full_strip() {
        let xs = CrossSection::new("strip", vec![Band::new(1, 0, -5, 5)]);
        for (path, area) in [
            (&[[0, 0], [100, 0], [100, 1], [100, -7]][..], 1050),
            (&[[0, 0], [1, 0], [1, 10]][..], 130),
            (&[[0, 0], [40, 0], [40, 3], [0, 3]][..], 585),
            (&[[0, 0], [40, 0], [40, 6], [34, 6], [34, -40]][..], 896),
        ] {
            let extrusion = extrude(path, &xs, None, &[], &[], &[], None, None, &[], None);
            let area2 = assert_valid_contours(&extrusion);
            let points = band_polygon(&extrusion).as_chunks::<2>().0;
            assert!(
                points
                    .windows(2)
                    .all(|e| e[0][0] == e[1][0] || e[0][1] == e[1][1]),
                "{path:?}: {points:?}"
            );
            assert_eq!(area2, 2 * area, "{path:?}");
        }
    }

    #[test]
    fn equal_lobe_crossed_quad_keeps_both_lobes_and_reflections() {
        // Path [(0, 0), (1, 0), (1, 4)] with band [-2, 0] um produces a first
        // segment quad whose two opposite lobes have equal area (0.5 um^2 each)
        // and therefore zero signed area. Total swept area is 6.5 um^2.
        let cases = [
            ([[0, 0], [1000, 0], [1000, 4000]], (-2000, 0)),
            ([[0, 0], [1000, 0], [1000, -4000]], (0, 2000)),
            ([[0, 0], [-1000, 0], [-1000, 4000]], (0, 2000)),
            ([[0, 0], [-1000, 0], [-1000, -4000]], (-2000, 0)),
        ];
        for (path, (lo, hi)) in cases {
            let xs = CrossSection::new("asym", vec![Band::new(1, 0, lo, hi)]);
            let extrusion = extrude(&path, &xs, None, &[], &[], &[], None, None, &[], None);
            assert_eq!(assert_valid_contours(&extrusion), 13_000_000);
        }
    }

    #[test]
    fn tight_arc_snapped_contours_are_valid() {
        for angle_deg in [30.0_f64, 90.0, 180.0, 270.0, 360.0] {
            let n = 100usize;
            let radius = 1000.0_f64;
            let exact: Vec<[f64; 2]> = (0..n)
                .map(|i| {
                    let t = (-90.0 + angle_deg * (i as f64) / ((n - 1) as f64)).to_radians();
                    [radius * t.cos(), radius * (t.sin() + 1.0)]
                })
                .collect();
            let path: Vec<[i32; 2]> = exact
                .iter()
                .map(|p| [p[0].round() as i32, p[1].round() as i32])
                .collect();
            for half_width in [1100, 1500, 2500] {
                let xs = CrossSection::new("strip", vec![Band::new(1, 0, -half_width, half_width)]);
                let extrusion = extrude(
                    &path,
                    &xs,
                    Some(("o1", "o2")),
                    &[],
                    &[],
                    &[],
                    Some((0.0, angle_deg)),
                    Some(&exact),
                    &[],
                    None,
                );
                let twice_area = assert_valid_contours(&extrusion);
                assert!(twice_area > 0);
            }
        }
    }

    #[test]
    fn swept_hole_touching_the_shell_keeps_valid_pieces() {
        // A diamond opening touches the outer square at (5, 0). Repeating
        // the same union cannot separate a contact already on the grid.
        let pieces = crate::boolean::grid::union_quads(&[
            [[0, 0], [5, 0], [2, 3], [0, 3]],
            [[5, 0], [10, 0], [10, 3], [8, 3]],
            [[0, 3], [2, 3], [5, 6], [0, 6]],
            [[8, 3], [10, 3], [10, 6], [5, 6]],
            [[0, 6], [10, 6], [10, 10], [0, 10]],
        ])
        .unwrap();
        let mut area2 = 0;
        for piece in pieces {
            let rings = piece
                .contours()
                .map(|r| r.points().iter().map(|p| p.map(f64::from)).collect())
                .collect();
            assert!(crate::Contours::checked(rings).is_ok(), "{piece:?}");
            area2 += piece.contours().map(|r| r.twice_area()).sum::<i128>();
        }
        assert_eq!(area2, 2 * (100 - 18));
    }

    #[test]
    fn union_quads_splits_both_opposite_edge_crossings_with_fractional_center() {
        // (a, b) crosses (c, d) at (1000.5, 1000.5): two equal lobes.
        let pieces_ab_cd =
            crate::boolean::grid::union_quads(&[[[0, 0], [2001, 2001], [2001, 0], [0, 2001]]])
                .unwrap();
        assert_eq!(pieces_ab_cd.len(), 2);
        let mut total = 0i128;
        for piece in &pieces_ab_cd {
            let rings: Vec<Vec<[f64; 2]>> = piece
                .contours()
                .map(|r| r.points().iter().map(|p| p.map(f64::from)).collect())
                .collect();
            assert!(crate::Contours::checked(rings).is_ok());
            total += piece.exterior().twice_area();
        }
        // Two triangles each of base 2001 and height ~1000.5: sum of twice-areas ~ 4_004_001.
        assert!((total - 4_004_001).abs() <= 4_002);
    }
}
