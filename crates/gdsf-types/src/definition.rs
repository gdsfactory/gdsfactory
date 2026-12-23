//! Component definitions: contract, realization, provenance and content
//! addressing.
//!
//! A **definition** separates a *contract* (a parameter-dependent interface of
//! logical ports, no geometry) from an optional *realization* (geometry,
//! realized ports, and, for composites, a body). Providers supply definitions
//! and execute realizations; the *registry* realizes and caches them by content
//! address.

use std::collections::BTreeMap;

use crate::model::{Element, Port};

/// Stable identifier of a definition within a registry.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, serde::Serialize, serde::Deserialize,
)]
pub struct DefinitionId(pub u64);

/// Identity of a definition's code (its "version").
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, serde::Serialize, serde::Deserialize,
)]
pub struct CodeHash(pub u64);

/// Content address of a realized cell: see [`DefinitionMeta::provisional_key`].
#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Debug,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct CellKey(pub u64);

/// The process a call resolves its names in: a content hash
/// over the tech a build resolves by name (the layer map, stack, views,
/// constants, materials and routing strategies). Two flavors of one PDK project
/// are two contexts; `ContextId(0)` means none was declared.
///
/// It is an **implicit argument** to a call: it enters [`content_key`],
/// [`provisional_key`] and [`call_key`], so two contexts' artifacts of one
/// factory do not collide and a tech edit moves the key.
///
#[derive(
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Debug,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct ContextId(pub u64);

/// A stable definition id derived from its fully-qualified name.
#[must_use]
pub const fn definition_id(name: &str) -> DefinitionId {
    DefinitionId(fnv1a(name.as_bytes()))
}

/// FNV-1a, a small stable hash. Used for ids and content keys; not a
/// cryptographic hash.
#[must_use]
pub const fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// The kind of a parameter.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ParamType {
    /// Signed integer.
    Int,
    /// Floating point.
    Float,
    /// UTF-8 string.
    Str,
    /// Boolean.
    Bool,
    /// A cross-section reference.
    CrossSection,
    /// A cell reference.
    Cell,
    /// An ordered sequence of parameter values.
    ///
    Sequence,
    /// An unconstrained parameter: a signature with no annotation and a `None`
    /// default. Anything may be passed, so a cross-section reference is not
    /// rejected by a scalar spelling the parameter never declared.
    ///
    Any,
    /// A mapping from string keys to parameter values.
    Map,
    /// A layer spec: a layer name or a `(layer, datatype)` pair.
    Layer,
}

impl ParamType {
    /// Whether a value has this type.
    #[must_use]
    pub fn accepts(self, value: &ParamValue) -> bool {
        // An unconstrained parameter takes any value, resolved or lazy.
        if self == ParamType::Any {
            return true;
        }
        matches!(
            (self, value),
            (ParamType::Int, ParamValue::Int(_))
                | (ParamType::Float, ParamValue::Float(_))
                | (ParamType::Str, ParamValue::Str(_))
                | (ParamType::Bool, ParamValue::Bool(_))
                | (ParamType::CrossSection, ParamValue::CrossSection(_))
                // A reference type is a **spec**: a resolved reference, or a
                // name the cell resolves in its body.
                //
                | (ParamType::CrossSection, ParamValue::Str(_))
                | (ParamType::Cell, ParamValue::Cell(_))
                | (ParamType::Cell, ParamValue::Str(_))
                // The reverse of the same laziness: a cross-section or cell
                // parameter whose default is a **lazy string** infers `Str`
                // from that default, yet an instance or a
                // circuit may hold it as a resolved reference. Accept either
                // spelling, so an unannotated `cross_section="strip"` still
                // takes a `demo.xsections.strip` reference.
                //
                | (ParamType::Str, ParamValue::CrossSection(_))
                | (ParamType::Str, ParamValue::Cell(_))
                | (ParamType::Sequence, ParamValue::Sequence(_))
                | (ParamType::Map, ParamValue::Map(_))
                // A layer spec is a layer-map name or a `(layer, datatype)`
                // pair; a bare integer is gdsfactory's KLayout layer index,
                // which gdsfactory10 does not have.
                //
                | (ParamType::Layer, ParamValue::Str(_))
                | (ParamType::Layer, ParamValue::Sequence(_))
                // "No value" is meaningful for every type.
                //
                | (_, ParamValue::None)
        )
    }
}

/// The reserved definition name of the built-in layer + width cross-section.
pub const BUILTIN_CROSS_SECTION: &str = "gdsf.builtin.rect";

/// A structure in a layout file, by file digest and original name.
pub const BUILTIN_IMPORT_CELL: &str = "gdsf.builtin.import_cell";

/// The id of [`BUILTIN_IMPORT_CELL`], computed once rather than hashed per
/// validity check.
pub const BUILTIN_IMPORT_CELL_ID: DefinitionId = definition_id(BUILTIN_IMPORT_CELL);

/// The reserved definition name of an inline (anonymous) cross-section carrying
/// its full bands, core indices, bend radius, domain and name so a port on a
/// non-factory profile round-trips losslessly without a store entry.
pub const BUILTIN_INLINE_CROSS_SECTION: &str = "gdsf.builtin.cross_section";

/// A symbolic reference to a definition bound at parameters — a cross-section
/// or a cell used as a parameter value. It names a
/// definition and its settings; a realization key is resolved from it, never
/// stored in it.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Reference {
    /// The referenced definition's qualified name.
    pub definition: String,
    /// The parameters the reference is bound at.
    pub params: Params,
}

impl Reference {
    /// Constructs a reference.
    #[must_use]
    pub fn new(definition: impl Into<String>, params: Params) -> Self {
        Reference {
            definition: definition.into(),
            params,
        }
    }

    /// A reference to the built-in layer + width cross-section: a one-band
    /// profile on the layer `(layer, datatype)`, `width` wide, used for a port
    /// with no project profile (a foreign cell, a label) so that every port
    /// still names one. Both numbers
    /// of the pair are recorded, as the flat parameters `layer` and `datatype`.
    #[must_use]
    pub fn builtin(layer: i16, datatype: i16, width: i32) -> Self {
        let mut params = Params::new();
        params.set("layer", ParamValue::Int(i64::from(layer)));
        params.set("datatype", ParamValue::Int(i64::from(datatype)));
        params.set("width", ParamValue::Int(i64::from(width)));
        Reference {
            definition: BUILTIN_CROSS_SECTION.to_owned(),
            params,
        }
    }

    /// A built-in reference that encodes `profile` losslessly: the compact
    /// `gdsf.builtin.rect` form when `profile` is a plain symmetric one-band
    /// `"rect"` with defaults, else `gdsf.builtin.cross_section` with its full
    /// bands, core indices, minimum bend radius, domain, simplification
    /// tolerances and name inlined.
    #[must_use]
    pub fn from_profile(profile: &crate::cross_section::CrossSection) -> Self {
        if profile.bands.len() == 1
            && profile.core_bands == [0]
            && profile.radius_min == 0
            && profile.domain == crate::symbol_placement::PortDomain::Unspecified
            && profile.name == "rect"
            && profile.simplify.is_empty()
        {
            let band = profile.bands[0];
            let width = band.width();
            if band.min == -width / 2 && band.max == width - width / 2 {
                return Self::builtin(band.layer, band.datatype, width);
            }
        }
        let mut params = Params::new();
        let bands = profile
            .bands
            .iter()
            .map(|band| {
                ParamValue::Sequence(vec![
                    ParamValue::Int(i64::from(band.layer)),
                    ParamValue::Int(i64::from(band.datatype)),
                    ParamValue::Int(i64::from(band.min)),
                    ParamValue::Int(i64::from(band.max)),
                ])
            })
            .collect();
        params.set("bands", ParamValue::Sequence(bands));
        if !profile.name.is_empty() {
            params.set("name", ParamValue::Str(profile.name.clone()));
        }
        if profile.core_bands != [0] {
            params.set(
                "core_bands",
                ParamValue::Sequence(
                    profile
                        .core_bands
                        .iter()
                        .map(|&index| ParamValue::Int(index as i64))
                        .collect(),
                ),
            );
        }
        if profile.radius_min != 0 {
            params.set("radius_min", ParamValue::Int(profile.radius_min));
        }
        if profile.domain != crate::symbol_placement::PortDomain::Unspecified {
            params.set("domain", ParamValue::Str(profile.domain.name().to_owned()));
        }
        if !profile.simplify.is_empty() {
            params.set(
                "simplify",
                ParamValue::Sequence(
                    profile
                        .simplify
                        .iter()
                        .map(|&(band, tolerance)| {
                            ParamValue::Sequence(vec![
                                ParamValue::Int(band as i64),
                                ParamValue::Int(tolerance),
                            ])
                        })
                        .collect(),
                ),
            );
        }
        Reference {
            definition: BUILTIN_INLINE_CROSS_SECTION.to_owned(),
            params,
        }
    }

    /// Whether this names a built-in (self-contained, factory-free) cross-section.
    #[must_use]
    pub fn is_builtin(&self) -> bool {
        self.definition == BUILTIN_CROSS_SECTION || self.definition == BUILTIN_INLINE_CROSS_SECTION
    }

    /// The content key of a **built-in** reference, or `None` when this is not
    /// one.
    ///
    /// A built-in profile has no source and no store definition: it is a pure
    /// function of its parameters ([`builtin_profile`]), so it keys at code hash
    /// zero and its parameters carry its identity. Both sides of the boundary
    /// must derive this the same way, or a cell whose port profile is built in
    /// has two keys and is never current — the one owner of the rule is here.
    ///
    /// [`builtin_profile`]: crate::builtin_profile
    #[must_use]
    pub fn builtin_key(&self) -> Option<CellKey> {
        self.is_builtin().then(|| {
            content_key(
                definition_id(&self.definition),
                CodeHash(0),
                ContextId(0),
                &self.params,
                &[],
            )
        })
    }

    /// A compact `name(params)` form, for a UI summary.
    #[must_use]
    pub fn summary(&self) -> String {
        if self.params.is_empty() {
            self.definition.clone()
        } else {
            format!("{}({})", self.definition, self.params.summary())
        }
    }

    fn canonical(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(
            &u32::try_from(self.definition.len())
                .expect("definition name fits u32")
                .to_le_bytes(),
        );
        out.extend_from_slice(self.definition.as_bytes());
        out.extend_from_slice(&self.params.canonical_bytes());
    }
}

/// Parses a definition reference from text, the inverse of
/// [`Reference::summary`]: `name` or `name(k=v, ...)`, e.g.
/// `components.strip(width=500)`. Scalar values are read as an integer, a
/// float, a boolean, or a (quoted or bare) string.
///
/// Returns `None` when the text is not a reference — an empty name or a pair
/// without `=`.
#[must_use]
pub fn parse_reference(text: &str) -> Option<Reference> {
    parse_reference_with(text, &[])
}

/// Like [`parse_reference`], but a **positional** argument is named from
/// `param_names` in order: with `param_names = ["width"]`,
/// `components.strip(400)` becomes `components.strip(width=400)`. A positional
/// argument with no name left (or no `param_names`) is rejected, since a
/// [`Reference`]'s parameters are keyed by name.
#[must_use]
pub fn parse_reference_with(text: &str, param_names: &[String]) -> Option<Reference> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let (name, rest) = match text.split_once('(') {
        Some((name, rest)) => (name.trim(), Some(rest)),
        None => (text, None),
    };
    if name.is_empty() {
        return None;
    }
    let mut params = Params::new();
    if let Some(rest) = rest {
        let inner = rest.strip_suffix(')').unwrap_or(rest).trim();
        if !inner.is_empty() {
            let mut used = vec![false; param_names.len()];
            let mut next = 0;
            for pair in inner.split(',') {
                let pair = pair.trim();
                if pair.is_empty() {
                    continue;
                }
                if let Some((key, value)) = pair.split_once('=') {
                    let key = key.trim();
                    if key.is_empty() {
                        return None;
                    }
                    if let Some(index) = param_names.iter().position(|name| name == key) {
                        used[index] = true;
                    }
                    params.set(key, parse_scalar(value.trim()));
                } else {
                    while next < param_names.len() && used[next] {
                        next += 1;
                    }
                    let name = param_names.get(next)?.clone();
                    used[next] = true;
                    next += 1;
                    params.set(name, parse_scalar(pair));
                }
            }
        }
    }
    Some(Reference::new(name, params))
}

/// A scalar parameter value from text: integer, float, boolean, else a string
/// (quotes stripped).
#[must_use]
pub fn parse_scalar(text: &str) -> ParamValue {
    if let Ok(value) = text.parse::<i64>() {
        return ParamValue::Int(value);
    }
    if let Ok(value) = text.parse::<f64>() {
        return ParamValue::Float(value);
    }
    match text {
        "true" | "True" => ParamValue::Bool(true),
        "false" | "False" => ParamValue::Bool(false),
        // A bare `None` is the unset value, not the string `"None"`.
        //
        "None" | "null" => ParamValue::None,
        _ => ParamValue::Str(text.trim_matches(['"', '\'']).to_owned()),
    }
}

/// A typed parameter value.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ParamValue {
    /// No value: a parameter's `None`, accepted by every
    /// [`ParamType`], distinct from every typed value.
    ///
    None,
    /// Signed integer.
    Int(i64),
    /// Floating point.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// Boolean.
    Bool(bool),
    /// A cross-section reference.
    CrossSection(Reference),
    /// A cell reference.
    Cell(Reference),
    /// An ordered sequence of parameter values.
    ///
    Sequence(Vec<ParamValue>),
    /// A mapping of string keys to values.
    ///
    /// A `BTreeMap`, not a `HashMap`: the order is part of the encoding, so a
    /// hash map would make a parameter's content address nondeterministic.
    Map(BTreeMap<String, ParamValue>),
}

impl ParamValue {
    /// The value as `f64`, for range checks; `None` for non-numeric values.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ParamValue::Int(value) => Some(*value as f64),
            ParamValue::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// The value as an integer, if it is one.
    #[must_use]
    pub fn as_int(&self) -> Option<i64> {
        match self {
            ParamValue::Int(value) => Some(*value),
            _ => None,
        }
    }

    /// The value in a compact, human-readable form (for a UI summary).
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            ParamValue::None => "None".to_owned(),
            ParamValue::Int(value) => value.to_string(),
            ParamValue::Float(value) => value.to_string(),
            ParamValue::Str(value) => value.clone(),
            ParamValue::Bool(value) => value.to_string(),
            ParamValue::CrossSection(reference) | ParamValue::Cell(reference) => {
                reference.summary()
            }
            ParamValue::Sequence(values) => {
                let parts: Vec<String> = values.iter().map(ParamValue::summary).collect();
                format!("({})", parts.join(", "))
            }
            ParamValue::Map(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .map(|(key, value)| format!("{key}: {}", value.summary()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    fn canonical(&self, out: &mut Vec<u8>) {
        match self {
            ParamValue::None => out.push(7),
            ParamValue::Int(value) => {
                out.push(0);
                out.extend_from_slice(&value.to_le_bytes());
            }
            ParamValue::Float(value) => {
                out.push(1);
                out.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            ParamValue::Str(value) => {
                out.push(2);
                out.extend_from_slice(
                    &u32::try_from(value.len())
                        .expect("string length fits u32")
                        .to_le_bytes(),
                );
                out.extend_from_slice(value.as_bytes());
            }
            ParamValue::Bool(value) => {
                out.push(3);
                out.push(u8::from(*value));
            }
            ParamValue::CrossSection(reference) => {
                out.push(4);
                reference.canonical(out);
            }
            ParamValue::Cell(reference) => {
                out.push(5);
                reference.canonical(out);
            }
            ParamValue::Sequence(values) => {
                out.push(6);
                out.extend_from_slice(
                    &u32::try_from(values.len())
                        .expect("sequence length fits u32")
                        .to_le_bytes(),
                );
                for value in values {
                    value.canonical(out);
                }
            }
            ParamValue::Map(map) => {
                out.push(8);
                out.extend_from_slice(
                    &u32::try_from(map.len())
                        .expect("map length fits u32")
                        .to_le_bytes(),
                );
                // A `BTreeMap` iterates in key order, so the encoding is
                // deterministic whatever order the dict was written in.
                for (key, value) in map {
                    out.extend_from_slice(
                        &u32::try_from(key.len())
                            .expect("key length fits u32")
                            .to_le_bytes(),
                    );
                    out.extend_from_slice(key.as_bytes());
                    value.canonical(out);
                }
            }
        }
    }
}

/// Declaration of a parameter: its type and optional default.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct ParamSpec {
    /// Name.
    pub name: String,
    /// Type.
    pub ty: ParamType,
    /// Default value, if the parameter is optional.
    pub default: Option<ParamValue>,
}

impl ParamSpec {
    /// A required parameter.
    #[must_use]
    pub fn required(name: impl Into<String>, ty: ParamType) -> Self {
        ParamSpec {
            name: name.into(),
            ty,
            default: None,
        }
    }
}

/// A resolved parameter set: defaults applied, sorted by name.
///
/// This is the canonical form used in content keys, so two callers that pass
/// the same values (or omit defaults) produce the same [`CellKey`].
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Params(BTreeMap<String, ParamValue>);

impl Params {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Params(BTreeMap::new())
    }

    /// Sets a parameter.
    pub fn set(&mut self, name: impl Into<String>, value: ParamValue) {
        self.0.insert(name.into(), value);
    }

    /// Gets a parameter.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ParamValue> {
        self.0.get(name)
    }

    /// Removes a parameter, returning its previous value if set.
    pub fn remove(&mut self, name: &str) -> Option<ParamValue> {
        self.0.remove(name)
    }

    /// Number of parameters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no parameters.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The parameters, ordered by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ParamValue)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }

    /// A compact `name=value, ...` summary, ordered by name.
    #[must_use]
    pub fn summary(&self) -> String {
        self.iter()
            .map(|(name, value)| format!("{name}={}", value.summary()))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Validates `provided` against `schema`, applies defaults, and returns the
    /// canonical set.
    ///
    /// # Errors
    ///
    /// Returns [`DefinitionError`] for unknown or missing parameters, type
    /// mismatches, or out-of-range values.
    pub fn resolve(schema: &[ParamSpec], provided: &Params) -> Result<Params, DefinitionError> {
        Self::resolve_impl(schema, provided, true)
    }

    /// Like [`Params::resolve`], but does not require parameters that have no
    /// default; such parameters are simply absent.
    ///
    /// Used to evaluate a contract before every parameter has been chosen.
    ///
    /// # Errors
    ///
    /// Returns [`DefinitionError`] for unknown parameters, type mismatches, or
    /// out-of-range values.
    pub fn resolve_lenient(
        schema: &[ParamSpec],
        provided: &Params,
    ) -> Result<Params, DefinitionError> {
        Self::resolve_impl(schema, provided, false)
    }

    fn resolve_impl(
        schema: &[ParamSpec],
        provided: &Params,
        strict: bool,
    ) -> Result<Params, DefinitionError> {
        for name in provided.0.keys() {
            if !schema.iter().any(|spec| &spec.name == name) {
                return Err(DefinitionError::UnknownParameter(name.clone()));
            }
        }
        let mut out = BTreeMap::new();
        for spec in schema {
            let value = match provided.0.get(&spec.name) {
                Some(value) => value.clone(),
                None => match spec.default.clone() {
                    Some(default) => default,
                    None if strict => {
                        return Err(DefinitionError::MissingParameter(spec.name.clone()))
                    }
                    None => continue,
                },
            };
            // One number, one spelling: `10` for a float parameter and `10.0`
            // for an int one name the same call.
            let value = match (spec.ty, value) {
                (ParamType::Float, ParamValue::Int(int)) => ParamValue::Float(int as f64),
                (ParamType::Int, ParamValue::Float(float))
                    if float.fract() == 0.0 && float.abs() < 9.0e15 =>
                {
                    ParamValue::Int(float as i64)
                }
                (_, value) => value,
            };
            if !spec.ty.accepts(&value) {
                return Err(DefinitionError::ParamTypeMismatch {
                    name: spec.name.clone(),
                    expected: spec.ty,
                });
            }
            out.insert(spec.name.clone(), value);
        }
        Ok(Params(out))
    }

    /// A stable byte encoding of the set, used in content keys.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_canonical(&mut out);
        out
    }

    /// Appends the stable byte encoding to `out`.
    pub fn write_canonical(&self, out: &mut Vec<u8>) {
        // The count first, so a nested parameter set (inside a reference) is
        // prefix-free and cannot shift into its neighbours.
        out.extend_from_slice(
            &u32::try_from(self.0.len())
                .expect("parameter count fits u32")
                .to_le_bytes(),
        );
        for (name, value) in &self.0 {
            out.extend_from_slice(
                &u32::try_from(name.len())
                    .expect("name fits u32")
                    .to_le_bytes(),
            );
            out.extend_from_slice(name.as_bytes());
            value.canonical(out);
        }
    }
}

// ---------------------------------------------------------------------------
// Interfaces
// ---------------------------------------------------------------------------

/// A symbol edge a port can be pinned to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Side {
    /// Left edge, facing left.
    Left,
    /// Right edge, facing right.
    Right,
    /// Top edge, facing up.
    Top,
    /// Bottom edge, facing down.
    Bottom,
}

/// An explicit placement for a port on its symbol.
///
/// The full form is an exact `position` (local schematic units) plus an
/// outward `angle` in degrees (0 = right, 90 = down, 180 = left, 270 = up).
/// The `side`/`at` pair is sugar for pinning a port to an edge. `symbol_for`
/// resolves all of this; a port with no placement keeps the direction-based
/// default layout.
#[derive(Clone, Copy, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PortPlacement {
    /// Exact local position `[x, y]` in schematic units.
    #[serde(default)]
    pub position: Option<[i32; 2]>,
    /// Outward direction in degrees; defaults from `side`, else `direction`.
    #[serde(default)]
    pub angle: Option<f64>,
    /// Edge to pin to (ignored when `position` is set).
    #[serde(default)]
    pub side: Option<Side>,
    /// Position along `side`; defaults to the edge midpoint.
    #[serde(default)]
    pub at: Option<f64>,
}

/// Explicit physical placement of a circuit interface port in layout mode. `angle` is the composed cell's **outward** port
/// orientation in degrees; internal routes meet the port from the opposite
/// direction (`routing_angle`).
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct LayoutPortPlacement {
    /// Position `[x, y]` in database units.
    pub position: [i32; 2],
    /// Outward port orientation on the composed cell, in degrees.
    #[serde(default)]
    pub angle: f64,
}

impl LayoutPortPlacement {
    /// Constructs a layout port placement at `position` with outward `angle`.
    #[must_use]
    pub fn new(position: [i32; 2], angle: f64) -> Self {
        Self {
            position,
            angle: angle.rem_euclid(360.0),
        }
    }

    /// The direction a route inside the circuit leaves this port from
    /// (opposite the cell's outward orientation).
    #[must_use]
    pub fn routing_angle(self) -> f64 {
        (self.angle + 180.0).rem_euclid(360.0)
    }
}

/// A logical port on a definition's interface. It carries no geometry; the
/// symbol layout turns it into a coordinate (an optional `placement` fixes it
/// exactly).
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct PortSpec {
    /// Name, e.g. `o1`.
    pub name: String,
    /// A realized contract or an explicit instruction to inherit at realization.
    pub cross_section: crate::PortBinding,
    pub attributes: crate::TerminalAttributes,
    /// Optional explicit pin, overriding the default symbol layout.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub placement: Option<PortPlacement>,
    /// Schematic label offset, owned by this interface port.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub text_offset: Option<[f64; 2]>,
    /// Optional explicit physical layout placement. `None`
    /// keeps the port as a promoted alias of its partner instance port.
    #[serde(default)]
    pub layout: Option<LayoutPortPlacement>,
    /// Physical label offset.
    #[serde(default)]
    pub layout_text_offset: Option<[f64; 2]>,
}

impl PortSpec {
    /// Constructs a port spec.
    #[must_use]
    pub fn new(name: impl Into<String>, cross_section: crate::PortBinding) -> Self {
        PortSpec {
            name: name.into(),
            cross_section,
            attributes: Default::default(),
            placement: None,
            text_offset: None,
            layout: None,
            layout_text_offset: None,
        }
    }

    /// Places the port explicitly in the layout facet.
    #[must_use]
    pub fn with_layout(mut self, position: [i32; 2], angle: f64) -> Self {
        self.layout = Some(LayoutPortPlacement::new(position, angle));
        self
    }

    /// Pins the port to a symbol edge, overriding the default layout.
    #[must_use]
    pub fn pinned(mut self, side: Side, at: Option<f64>) -> Self {
        self.placement = Some(PortPlacement {
            side: Some(side),
            at,
            ..Default::default()
        });
        self
    }

    /// Fixes the port to an exact local position and outward angle (degrees).
    #[must_use]
    pub fn placed(mut self, position: [f64; 2], angle: f64) -> Self {
        self.placement = Some(PortPlacement {
            position: Some(position.map(|value| value.round() as i32)),
            angle: Some(angle),
            ..Default::default()
        });
        self
    }
}

/// The interface implied by a realized cell's geometric [`Port`]s: each port
/// becomes a [`PortSpec`] named for it, carrying its logical direction, domain
/// and width.
///
/// Placements are left unset: a symbol supplies the anchor separately
/// (`anchor_interface`). This is how a pcell's contract is read back from its
/// realization.
#[must_use]
pub fn interface_from_ports(ports: &[Port]) -> Interface {
    interface_on_grid(ports, crate::Units::default())
}
pub fn interface_on_grid(ports: &[Port], units: crate::Units) -> Interface {
    Interface::new(
        ports
            .iter()
            .map(|port| PortSpec {
                name: port.name.clone(),
                cross_section: crate::PortBinding::on_grid(port, units),
                attributes: crate::TerminalAttributes::of(port),
                placement: None,
                text_offset: None,
                layout: None,
                layout_text_offset: None,
            })
            .collect(),
    )
}

/// A named set of a definition's own ports that are one connection point.
///
/// A pin has no geometry: it groups [`PortSpec`]s by name, and connecting to it
/// means connecting to every port it names. It belongs to the definition, so
/// every placement inherits it; the realized connectivity stays a
/// [`ModuleNet`](crate::schematic::ModuleNet).
///
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Pin {
    /// Pin name.
    pub name: String,
    /// The interface port names it groups, in declaration order.
    pub ports: Vec<String>,
}

/// A parameter-dependent interface: the logical ports of a definition.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Interface {
    /// The ports, in declaration order.
    pub ports: Vec<PortSpec>,
    /// The pins, named groups of ports,
    /// in declaration order.
    #[serde(default)]
    pub pins: Vec<Pin>,
}

impl Interface {
    /// Builds an interface from ports, with no pins.
    #[must_use]
    pub fn new(ports: Vec<PortSpec>) -> Self {
        Interface {
            ports,
            pins: Vec::new(),
        }
    }

    /// Looks a port up by name.
    #[must_use]
    pub fn port(&self, name: &str) -> Option<&PortSpec> {
        self.ports.iter().find(|port| port.name == name)
    }

    /// Looks a pin up by name.
    #[must_use]
    pub fn pin(&self, name: &str) -> Option<&Pin> {
        self.pins.iter().find(|pin| pin.name == name)
    }

    /// Port names, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.ports.iter().map(|port| port.name.as_str())
    }

    /// Whether two interfaces describe the same ports and pins, ignoring order.
    ///
    /// Ports are compared by name *and* by the whole [`PortSpec`], including
    /// any [`PortPlacement`]: a realized interface must reproduce the
    /// contract's placements, not just its port names and semantics. Pins are
    /// compared by name and members, so a realization must reproduce them too.
    #[must_use]
    pub fn equivalent(&self, other: &Interface) -> bool {
        self.ports.len() == other.ports.len()
            && self
                .ports
                .iter()
                .all(|port| other.port(&port.name) == Some(port))
            && self.pins.len() == other.pins.len()
            && self
                .pins
                .iter()
                .all(|pin| other.pin(&pin.name) == Some(pin))
    }
}

// ---------------------------------------------------------------------------
// Definitions
// ---------------------------------------------------------------------------

/// What parts a definition has.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum DefinitionKind {
    /// Contract plus a realizer (a pcell).
    Primitive,
    /// Contract only (an abstract model or black box).
    Abstract,
    /// Contract plus a body of instances and nets.
    Composite,
    /// A cross-section factory: a profile schema whose realizations are
    /// `CrossSection`s, not cells.
    CrossSection,
    /// A routing materializer: a factory whose realization is a
    /// `Materializer`.
    Materializer,
    /// Produces opaque simulation/model data, with no numerical dependency here.
    Simulation,
}

/// Where a definition's code lives, relative to the project root.
///
/// Recorded by `@cell` so a scanned pcell can be matched to its stored
/// definition by location, independent of how Python names the module.
#[derive(Clone, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub struct SourceLocation {
    /// Path relative to the project root, `/`-separated.
    pub file: String,
    /// 1-based line of the `@cell` decorator.
    pub line: u32,
}

/// A definition's registry entry: metadata, contract schema, and code identity.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct DefinitionMeta {
    /// Stable id.
    pub id: DefinitionId,
    /// Human name.
    pub name: String,
    /// The symbol this definition references, if any: a bundled library name,
    /// or a `.svg` path relative to the definition's top-level package. Renderers use this (not the definition name) to find
    /// the drawing, so a component may be named independently of its symbol.
    ///
    pub symbol: Option<String>,
    /// Descriptive tags declared on the factory (gdsfactory's
    /// `@cell(tags=...)`), sorted and deduplicated. Presentation metadata: a
    /// tag never enters a content key, so changing one does not rebuild a cell.
    pub tags: Vec<String>,
    /// Where the definition's source lives, if known.
    pub source: Option<SourceLocation>,
    /// What parts it has.
    pub kind: DefinitionKind,
    /// Parameter declarations.
    pub params: Vec<ParamSpec>,
    /// Identity of the code that realizes it.
    pub code_hash: CodeHash,
    /// If false, realizations are never cached.
    pub deterministic: bool,
    /// If true, a composite's body is hidden from its parent.
    pub opaque: bool,
}

impl DefinitionMeta {
    /// Constructs a deterministic, transparent definition.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        kind: DefinitionKind,
        params: Vec<ParamSpec>,
        code_hash: CodeHash,
    ) -> Self {
        let name = name.into();
        DefinitionMeta {
            id: definition_id(&name),
            name,
            symbol: None,
            tags: Vec::new(),
            source: None,
            kind,
            params,
            code_hash,
            deterministic: true,
            opaque: false,
        }
    }

    /// The content address of this definition at `params`, *without* dependency
    /// keys. Used as the provisional key that locates a recorded dependency set; the full
    /// key, which folds dependencies in, is [`Provenance::cell_key`].
    #[must_use]
    pub fn provisional_key(&self, context: ContextId, params: &Params) -> CellKey {
        provisional_key(self.id, self.code_hash, context, params)
    }
}

/// The content address of a definition at `params` *ignoring* its
/// dependencies. See [`DefinitionMeta::provisional_key`].
#[must_use]
pub fn provisional_key(
    definition: DefinitionId,
    code_hash: CodeHash,
    context: ContextId,
    params: &Params,
) -> CellKey {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&definition.0.to_le_bytes());
    bytes.extend_from_slice(&code_hash.0.to_le_bytes());
    bytes.extend_from_slice(&context.0.to_le_bytes());
    params.write_canonical(&mut bytes);
    CellKey(fnv1a(&bytes))
}

/// The full content address of a definition at `params`: the provisional key's
/// inputs plus the sorted keys of the cells it depends on, so a dependency's
/// change moves this key.
/// Shared by the registry and [`Provenance::cell_key`] so they cannot drift.
#[must_use]
pub fn content_key(
    definition: DefinitionId,
    code_hash: CodeHash,
    context: ContextId,
    params: &Params,
    dependencies: &[CellKey],
) -> CellKey {
    let mut bytes = Vec::with_capacity(32 + dependencies.len() * 8 + params.len() * 12);
    bytes.extend_from_slice(&definition.0.to_le_bytes());
    bytes.extend_from_slice(&code_hash.0.to_le_bytes());
    bytes.extend_from_slice(&context.0.to_le_bytes());
    params.write_canonical(&mut bytes);
    if dependencies.is_sorted() {
        for key in dependencies {
            bytes.extend_from_slice(&key.0.to_le_bytes());
        }
    } else {
        let mut keys: Vec<u64> = dependencies.iter().map(|key| key.0).collect();
        keys.sort_unstable();
        for key in keys {
            bytes.extend_from_slice(&key.to_le_bytes());
        }
    }
    CellKey(fnv1a(&bytes))
}

/// The store's cell name for a realization: `<qualified-name>$<key:016x>`.
///
/// This is an internal store convention, kept in one place by this function and
/// [`parse_cell_name`]. The human-facing name used in exported GDS is a separate
/// concern.
#[must_use]
pub fn cell_name(definition: &str, key: CellKey) -> String {
    // An unkeyed cell (an imported GDS cell, not a store realization) has no
    // key suffix: the one owner decides this, so the Rust and
    // Python sides cannot drift on it.
    if key.0 == 0 {
        definition.to_owned()
    } else {
        format!("{definition}${:016x}", key.0)
    }
}

/// Parses a store cell name into its definition name and key, if it has the
/// `<qualified-name>$<16 hex digits>` form produced by [`cell_name`]. Returns
/// `None` for any other name, e.g. an imported GDS cell.
#[must_use]
pub fn parse_cell_name(name: &str) -> Option<(&str, CellKey)> {
    let (definition, key) = name.rsplit_once('$')?;
    if key.len() != 16 || !key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let key = u64::from_str_radix(key, 16).ok()?;
    Some((definition, CellKey(key)))
}

/// The output of a realization: geometry, realized ports, and an optional body.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Realization {
    /// The logical ports the realizer produced. Must match the contract.
    pub interface: Interface,
    /// Geometric anchors, linked to the interface by name.
    pub ports: Vec<Port>,
    /// Drawn geometry.
    pub elements: Vec<Element>,
    /// For composites: the instances and nets the definition composes.
    pub body: Option<crate::schematic::ModuleBody>,
    /// The definitions this realization instantiates, with resolved parameters.
    /// The registry realizes these and folds their keys into this definition's
    /// content key.
    pub dependencies: Vec<(DefinitionId, Params)>,
}

/// How a realized cell was produced.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Provenance {
    /// The definition realized.
    pub definition: DefinitionId,
    /// The (canonical) parameters used.
    pub params: Params,
    /// The definition's code hash at the time.
    pub code_hash: CodeHash,
    /// Content keys of dependencies at realization time, including any
    /// extra revision or external file keys projected from an artifact.
    pub dependencies: Vec<CellKey>,
    /// The process it was realized in.
    ///
    #[serde(default)]
    pub context: ContextId,
}

impl Provenance {
    /// The full content address these values correspond to.
    #[must_use]
    pub fn cell_key(&self) -> CellKey {
        content_key(
            self.definition,
            self.code_hash,
            self.context,
            &self.params,
            &self.dependencies,
        )
    }
}

/// Supplies definitions and executes their realizations.
///
/// A provider answers three questions: which definitions it offers, what a
/// definition's contract is at given parameters, and how to realize it.
pub trait Provider {
    /// All definitions this provider offers.
    fn definitions(&self) -> Vec<DefinitionMeta>;

    /// The contract — the logical interface — for `definition` at `params`.
    ///
    /// # Errors
    ///
    /// Returns [`DefinitionError`] if `params` is invalid.
    fn contract(
        &self,
        definition: &DefinitionMeta,
        params: &Params,
    ) -> Result<Interface, DefinitionError>;

    /// Realizes `definition` at `params`.
    ///
    /// The default returns [`DefinitionError::NotRealizable`], so a provider
    /// that only supplies contracts (an abstract component declared in a
    /// config) needs no realizer.
    ///
    /// # Errors
    ///
    /// Returns [`DefinitionError`] if `params` is invalid or realization fails.
    fn realize(
        &self,
        _definition: &DefinitionMeta,
        _params: &Params,
    ) -> Result<Realization, DefinitionError> {
        Err(DefinitionError::NotRealizable)
    }

    /// A drawing for `definition` at `params` used in layout mode: its realized
    /// geometry and anchors, in schematic units. The default is `None`, so a
    /// contract-only provider falls back to the symbol layout.
    fn layout(
        &self,
        _definition: DefinitionId,
        _params: &Params,
    ) -> Option<crate::symbols::Symbol> {
        None
    }

    /// Project-authored schematic appearance; physical layouts are separate.
    fn schematic_symbol(
        &self,
        _definition: DefinitionId,
        _params: &Params,
    ) -> Option<crate::Symbol> {
        None
    }

    /// Explicit presentation domains of a project-authored schematic symbol.
    /// `None` lets consumers use the bundled symbol's domain metadata.
    fn symbol_port_domains(
        &self,
        _definition: DefinitionId,
    ) -> Option<&std::collections::BTreeMap<String, crate::symbol_placement::PortDomain>> {
        None
    }

    /// The resolved cross-section a port's [`Reference`] names, so a consumer
    /// can compare ports by their **core bands**, not by name. The default is
    /// `None`: a provider that resolves nothing (a store-free host) compares
    /// references instead.
    ///
    fn cross_section(&self, _reference: &Reference) -> Option<crate::cross_section::CrossSection> {
        None
    }

    /// Port pairs that are internally connected (transparent) in `definition`,
    /// if any.
    ///
    /// A bare wire or straight waveguide passes a signal through, so two nets
    /// attached to its ends are logically one net. The default declares no
    /// pass-through.
    fn pass_through(&self, _definition: &DefinitionMeta) -> &[(String, String)] {
        &[]
    }
}

/// Errors from defining or realizing components.
#[derive(Debug, thiserror::Error)]
pub enum DefinitionError {
    /// No definition with that id is registered.
    #[error("unknown definition")]
    UnknownDefinition,
    /// A supplied parameter is not declared by the definition.
    #[error("unknown parameter {0:?}")]
    UnknownParameter(String),
    /// A required parameter was not supplied and has no default.
    #[error("missing parameter {0:?}")]
    MissingParameter(String),
    /// A parameter has the wrong type.
    #[error("parameter {name:?} expects {expected:?}")]
    ParamTypeMismatch {
        /// Parameter name.
        name: String,
        /// Expected type.
        expected: ParamType,
    },
    /// A realizer's ports did not match the definition's contract.
    #[error("realized ports do not match the contract: {0}")]
    PortMismatch(String),
    /// The definition has no realizer (an abstract component).
    #[error("definition has no realization")]
    NotRealizable,
}
