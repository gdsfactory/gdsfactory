//! Routing: a polyline plus a materializer.
//!
//! Routing separates into an **algorithm** that draws a polyline (deferred;
//! hand-authored in the editor for now) and a **materializer** that turns it
//! into physical form — swept polygons, or placed straight/bend components.
//! A [`crate::NetGraph`] stores edges and junctions; the graph's materializer
//! determines how their spines become physical geometry.
//!

use crate::cross_section::{extrude, CrossSection};
use crate::definition::Reference;
use crate::model::Element;
use crate::symbols::Shape;

/// A routing materializer **realization**.
///
/// The **function is the implementation**: `name` is the qualified factory (the
/// reserved built-in name for the no-Python fallback) and `params` its bound
/// arguments. Rust never branches on a *kind* — it runs the function, or sweeps
/// the profile for the built-in.
///
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Materializer {
    /// The qualified materializer factory name, or [`BUILTIN_MATERIALIZER`].
    pub name: String,
    /// The bound parameters, as a JSON object string.
    pub params: String,
    /// Resolved decorator properties, not factory arguments. The consumer
    /// interprets each key and converts lengths from microns on its own grid.
    #[serde(with = "property_map")]
    pub properties: std::collections::BTreeMap<String, serde_json::Value>,
    /// The routing domain the declaration names (`"optical"`/`"electrical"`),
    /// for default selection.
    ///
    pub domain: Option<String>,
    /// Whether the materializer can take a junction graph: a
    /// **capability**. A future instance-based materializer that places a
    /// junction cell sets it too, so the editor and the SDK gate junctions on
    /// it rather than on a kind.
    ///
    pub handles_junctions: bool,
}

// Postcard cannot decode serde_json::Value (it needs deserialize_any).
// Keep the map structured in JSON and encode it as one JSON string in the cache.
mod property_map {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    type Properties = std::collections::BTreeMap<String, serde_json::Value>;

    pub(super) fn serialize<S: Serializer>(values: &Properties, s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            values.serialize(s)
        } else {
            s.serialize_str(&serde_json::to_string(values).map_err(serde::ser::Error::custom)?)
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Properties, D::Error> {
        if d.is_human_readable() {
            Properties::deserialize(d)
        } else {
            serde_json::from_str(&String::deserialize(d)?).map_err(serde::de::Error::custom)
        }
    }
}

impl Materializer {
    /// Whether this is the reserved built-in fallback.
    ///
    #[must_use]
    pub fn is_builtin(&self) -> bool {
        self.name == BUILTIN_MATERIALIZER
    }
}

/// The reserved name of the built-in fallback materializer:
/// sweep the route's own profile, applying to everything.
///
pub const BUILTIN_MATERIALIZER: &str = "gdsf.builtin.polygons";

/// The reference a route uses when no declared materializer applies: the
/// built-in fallback.
#[must_use]
pub fn builtin_materializer_reference() -> Reference {
    Reference {
        definition: BUILTIN_MATERIALIZER.to_owned(),
        params: crate::definition::Params::new(),
    }
}

/// The config a built-in materializer reference names, or `None` when it names
/// something else. A pure function of the reference, resolved
/// in Rust with no store and no Python, like [`builtin_profile`].
///
/// [`builtin_profile`]: crate::builtin_profile
#[must_use]
pub fn builtin_materializer(reference: &Reference) -> Option<Materializer> {
    (reference.definition == BUILTIN_MATERIALIZER).then(|| Materializer {
        name: BUILTIN_MATERIALIZER.to_owned(),
        params: "{}".to_owned(),
        properties: Default::default(),
        domain: None,
        handles_junctions: true,
    })
}

/// The spine of a route between two port anchors: the start anchor, the
/// waypoints, the end anchor, simplified.
#[must_use]
pub fn route_spine(
    from: [i32; 2],
    from_angle: f64,
    to: [i32; 2],
    to_angle: f64,
    waypoints: &[[i32; 2]],
) -> Vec<[i32; 2]> {
    endpoint_spine(from, Some(from_angle), to, Some(to_angle), waypoints)
}

/// A graph edge's spine. Ports constrain the axis of their endpoint repair;
/// junctions (`None`) choose a deterministic local connector from the adjacent
/// interior segment. Junctions have no stored or physical direction.
#[must_use]
pub fn endpoint_spine(
    from: [i32; 2],
    from_angle: Option<f64>,
    to: [i32; 2],
    to_angle: Option<f64>,
    waypoints: &[[i32; 2]],
) -> Vec<[i32; 2]> {
    edge_spine(
        from,
        from_angle,
        to,
        to_angle,
        waypoints,
        inferred_free(waypoints),
    )
}

/// Infer intent once for a newly imported/authored path, or the legacy helper.
#[must_use]
pub fn inferred_free(waypoints: &[[i32; 2]]) -> bool {
    waypoints
        .windows(2)
        .any(|pair| pair[0][0] != pair[1][0] && pair[0][1] != pair[1][1])
}

/// Construct a stored graph edge using its explicit routing intent.
#[must_use]
pub fn edge_spine(
    from: [i32; 2],
    from_angle: Option<f64>,
    to: [i32; 2],
    to_angle: Option<f64>,
    waypoints: &[[i32; 2]],
    free: bool,
) -> Vec<[i32; 2]> {
    let mut points = Vec::with_capacity(waypoints.len() + 2);
    points.push(from);
    points.extend(waypoints.iter().copied());
    points.push(to);
    if free {
        return simplify_spine(&points);
    }
    // A single diagonal step between two ports would take an L at only one end,
    // leaving the other port met **across** its direction. When both ports lie on
    // the same axis and face opposite ways, a Z with one intermediate coordinate
    // satisfies both, so the route leaves and arrives along each port's outward
    // direction.
    if points.len() == 2 && points[0][0] != points[1][0] && points[0][1] != points[1][1] {
        if let (Some(from_angle), Some(to_angle)) = (from_angle, to_angle) {
            let horizontal = leaves_horizontally(from_angle);
            if horizontal == leaves_horizontally(to_angle) {
                let outward = |angle: f64| {
                    let (sin, cos) = angle.to_radians().sin_cos();
                    if horizontal {
                        cos.signum()
                    } else {
                        sin.signum()
                    }
                };
                let axis = if horizontal { 0 } else { 1 };
                let a = (points[0][axis] + points[1][axis]) / 2;
                if outward(from_angle) != outward(to_angle)
                    && a != points[0][axis]
                    && a != points[1][axis]
                {
                    let (m1, m2) = if horizontal {
                        ([a, points[0][1]], [a, points[1][1]])
                    } else {
                        ([points[0][0], a], [points[1][0], a])
                    };
                    return simplify_spine(&[points[0], m1, m2, points[1]]);
                }
            }
        }
    }
    let last = points.len() - 1;
    let mut out: Vec<[i32; 2]> = Vec::with_capacity(points.len() + 2);
    for (index, &point) in points.iter().enumerate() {
        if index > 0 {
            let previous = *out.last().expect("non-empty");
            let diagonal = previous[0] != point[0] && previous[1] != point[1];
            // A diagonal step **at either end** gets an L, in the port's own
            // outward direction: a manhattan route stays manhattan when a port
            // moves off-axis. The waypoints between are the author's, so a free
            // route keeps its diagonals.
            if diagonal && (index == 1 || index == last) {
                let horizontal_first = if index == 1 {
                    from_angle.map_or_else(
                        || points.get(2).is_none_or(|next| next[1] == point[1]),
                        leaves_horizontally,
                    )
                } else {
                    to_angle.map_or_else(
                        || {
                            points
                                .get(index - 2)
                                .is_some_and(|before| before[0] == previous[0])
                        },
                        |angle| !leaves_horizontally(angle),
                    )
                };
                out.push(if horizontal_first {
                    [point[0], previous[1]]
                } else {
                    [previous[0], point[1]]
                });
            }
        }
        out.push(point);
    }
    simplify_spine(&out)
}

/// Whether an outward `angle` (degrees) leaves a port horizontally.
fn leaves_horizontally(angle: f64) -> bool {
    let (sin, cos) = angle.to_radians().sin_cos();
    cos.abs() >= sin.abs()
}

/// Drops redundant points from a spine: duplicates, collinear interiors, and
/// **reversal spurs** (a middle point outside the bracket of its neighbours on
/// the same axis), so a stored or materialized route has no zero-effect
/// vertices. The first and last points are always kept.
#[must_use]
pub fn simplify_spine(points: &[[i32; 2]]) -> Vec<[i32; 2]> {
    let mut out: Vec<[i32; 2]> = Vec::with_capacity(points.len());
    for &point in points {
        if out.last() != Some(&point) {
            out.push(point);
        }
    }
    let mut i = 1;
    while i + 1 < out.len() {
        let (a, b, c) = (out[i - 1], out[i], out[i + 1]);
        // Collinear (the three points' cross product vanishes): the middle is
        // either redundant or a reversal spar; both can go.
        let cross = (i128::from(b[0]) - i128::from(a[0])) * (i128::from(c[1]) - i128::from(a[1]))
            - (i128::from(b[1]) - i128::from(a[1])) * (i128::from(c[0]) - i128::from(a[0]));
        if cross == 0 {
            out.remove(i);
            i = i.saturating_sub(1).max(1);
        } else {
            i += 1;
        }
    }
    out
}

/// The **polygon** materializer: sweep `profile` along `points` to per-band
/// polygons. A route with fewer than two points, or an empty
/// profile, yields nothing.
#[must_use]
pub fn materialize_polygons(points: &[[i32; 2]], profile: &CrossSection) -> Vec<Shape> {
    extrude(points, profile, None, &[], &[], &[], None, None, &[], None)
        .elements
        .iter()
        .filter_map(|element| match element {
            Element::Boundary(boundary) => {
                let mut xy: Vec<[f64; 2]> = boundary
                    .geometry
                    .exterior()
                    .xy
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| [f64::from(pair[0]), f64::from(pair[1])])
                    .collect();
                // A GDS boundary repeats its first point; drop the duplicate.
                if xy.len() > 1 && xy.first() == xy.last() {
                    xy.pop();
                }
                Some(Shape {
                    layer: Some(boundary.layer_key()),
                    filled: false,
                    points: xy,
                    closed: true,
                })
            }
            _ => None,
        })
        .collect()
}

/// The widest core band of `profile`, in database units (its own width if it
/// names no core band).
pub fn profile_width(profile: &CrossSection) -> f64 {
    let core = profile
        .core_bands
        .iter()
        .filter_map(|&index| profile.bands.get(index))
        .map(|band| f64::from(band.width()))
        .fold(None, |best: Option<f64>, width| {
            Some(best.map_or(width, |best| best.max(width)))
        });
    core.unwrap_or_else(|| {
        profile
            .bands
            .iter()
            .map(|band| f64::from(band.width()))
            .fold(0.0, f64::max)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materializer_properties_round_trip_in_declared_units() {
        let mut config = builtin_materializer(&builtin_materializer_reference()).unwrap();
        config
            .properties
            .insert("bend".into(), serde_json::json!([10.0, 13.5]));
        config.properties.insert(
            "custom".into(),
            serde_json::json!({"enabled": true, "note": null}),
        );
        let bytes = postcard::to_allocvec(&config).unwrap();
        let restored: Materializer = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(restored, config);
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(json["properties"]["bend"][1], 13.5);
        assert_eq!(
            serde_json::from_value::<Materializer>(json).unwrap(),
            config
        );
    }

    #[test]
    fn the_builtin_materializer_is_a_polygons_fallback() {
        let reference = builtin_materializer_reference();
        let config = builtin_materializer(&reference).expect("the built-in");
        assert!(config.is_builtin());
        // A project reference is not the built-in.
        let other = Reference {
            definition: "pkg.optical".to_owned(),
            params: crate::definition::Params::new(),
        };
        assert!(builtin_materializer(&other).is_none());
    }

    #[test]
    fn simplify_spine_drops_collinear_and_spur_points() {
        // A redundant collinear middle goes.
        assert_eq!(
            simplify_spine(&[[0, 0], [5, 0], [10, 0]]),
            vec![[0, 0], [10, 0]]
        );
        // A reversal spur goes, so a route never doubles back.
        assert_eq!(
            simplify_spine(&[[0, 0], [0, 20], [0, -200]]),
            vec![[0, 0], [0, -200]]
        );
        // A real corner stays, and duplicates collapse.
        assert_eq!(
            simplify_spine(&[[0, 0], [0, 0], [10, 0], [10, 10]]),
            vec![[0, 0], [10, 0], [10, 10]]
        );
        // `route_spine` keeps the anchors and cleans the middle.
        assert_eq!(
            route_spine([0, 0], 0.0, [100, 0], 180.0, &[[50, 0], [50, 0]]),
            vec![[0, 0], [100, 0]]
        );
        // A port that has moved off-axis takes an L at its own end, in its own
        // outward direction, so a manhattan route does not go diagonal.
        assert_eq!(
            route_spine([0, 0], 0.0, [100, 50], 180.0, &[[50, 0]]),
            vec![[0, 0], [50, 0], [50, 50], [100, 50]]
        );
        // The ports face opposite ways off-axis: the route bends at **both**
        // ends (a Z), so it leaves and arrives along each port's direction
        // rather than meeting one of them across.
        assert_eq!(
            route_spine([0, 0], 0.0, [100, 50], 180.0, &[]),
            vec![[0, 0], [50, 0], [50, 50], [100, 50]]
        );
        // The same for two vertically-facing ports.
        assert_eq!(
            route_spine([0, 0], 90.0, [100, 50], 270.0, &[]),
            vec![[0, 0], [0, 25], [100, 25], [100, 50]]
        );
        // A **free** route — a diagonal between its own waypoints — is left
        // exactly as authored.
        assert_eq!(
            route_spine([0, 0], 0.0, [100, 100], 180.0, &[[20, 20], [40, 60]]),
            vec![[0, 0], [20, 20], [40, 60], [100, 100]]
        );
        // A single waypoint leaves no interior segment to carry that intent, and
        // a route leaves and arrives along its port's direction, so its ends
        // still take an L (the waypoint ends up collinear and is dropped).
        assert_eq!(
            route_spine([0, 0], 0.0, [100, 100], 180.0, &[[20, 20]]),
            vec![[0, 0], [20, 0], [20, 100], [100, 100]]
        );
    }
}
