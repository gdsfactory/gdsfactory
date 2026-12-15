//! Serde types for the `.gsch` schematic file format.
//!
//! A `.gsch` file is a JSON object mapping string keys to entries. Two
//! dialects exist — **Mosaic** (vanilla multi-schema) and **Livewire**
//! (extended single-schema) — both modeled by the same types with optional
//! fields where the dialects diverge.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

// ── Document ──────────────────────────────────────────────────────

/// A `.gsch` document: a flat JSON object mapping entry keys to entries.
///
/// Keys are typically `"schema:name"` (Mosaic) or bare IDs (Livewire).
/// The `"models"` key, when present, holds Mosaic model definitions.
pub type Document = HashMap<String, Entry>;

/// Parse a `.gsch` JSON string into a [`Document`].
///
/// Legacy `type: "port"` optical variants stay ordinary port entries: there is
/// no read-time migration to canonical components (compat boundary A).
///
/// @tags ideal simulation components, nyancir format, simulation preflight
pub fn from_str(s: &str) -> Result<Document, serde_json::Error> {
    serde_json::from_str(s)
}

/// Parse a `.gsch` JSON byte slice into a [`Document`].
///
/// Same semantics as [`from_str`].
///
/// @tags ideal simulation components, nyancir format, simulation preflight
pub fn from_slice(bytes: &[u8]) -> Result<Document, serde_json::Error> {
    serde_json::from_slice(bytes)
}

/// Serialize a [`Document`] to a JSON string.
pub fn to_string(doc: &Document) -> Result<String, serde_json::Error> {
    serde_json::to_string(doc)
}

/// Serialize a [`Document`] to a pretty-printed JSON string.
pub fn to_string_pretty(doc: &Document) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(doc)
}

// ── Component type tag ───────────────────────────────────────────

/// The `"type"` field on a component entry, determining its schematic symbol.
///
/// Known types get dedicated variants; PDK-specific or future types fall
/// through to [`ComponentType::Other`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentType {
    // Electrical
    Resistor,
    Capacitor,
    Inductor,
    Vsource,
    Isource,
    Diode,
    Led,
    Photodiode,
    Modulator,
    Nmos,
    Pmos,
    Npn,
    Pnp,
    // Subcircuits
    Ckt,
    Amp,
    // Photonics
    Straight,
    Bend,
    Sbend,
    Transition,
    Terminator,
    Crossing,
    RingSingle,
    RingDouble,
    Spiral,
    #[serde(rename = "splitter-1x2")]
    Splitter1x2,
    Coupler,
    CouplerRing,
    #[serde(rename = "mmi-1x2")]
    Mmi1x2,
    #[serde(rename = "mmi-2x2")]
    Mmi2x2,
    #[serde(rename = "mzi-1x2")]
    Mzi1x2,
    #[serde(rename = "mzi-2x2")]
    Mzi2x2,
    GratingCoupler,
    /// Any type not in the known set (custom PDK symbols, future additions).
    #[serde(untagged)]
    Other(String),
}

// ── Entry ────────────────────────────────────────────────────────

/// A single entry in a `.gsch` document.
///
/// Structural variants (wire, port, polyline, net, via, taper, text) are
/// discriminated by the `"type"` tag. Everything else is a component —
/// the [`ComponentType`] preserves the original type string for symbol
/// lookup.
#[derive(Debug, Clone, PartialEq)]
pub enum Entry {
    Wire(Wire),
    Port(Port),
    Polyline(Polyline),
    Net(Net),
    Via(Via),
    Taper(Taper),
    Text(Text),

    // ── Electrical ──
    Resistor(Component),
    Capacitor(Component),
    Inductor(Component),
    Vsource(Component),
    Isource(Component),
    Diode(Component),
    Led(Component),
    Photodiode(Component),
    Modulator(Component),
    Nmos(Component),
    Pmos(Component),
    Npn(Component),
    Pnp(Component),

    // ── Subcircuits ──
    Ckt(Component),
    Amp(Component),

    // ── Photonics ──
    Straight(Component),
    Bend(Component),
    Sbend(Component),
    Transition(Component),
    Terminator(Component),
    Crossing(Component),
    RingSingle(Component),
    RingDouble(Component),
    Spiral(Component),
    Splitter1x2(Component),
    Coupler(Component),
    CouplerRing(Component),
    Mmi1x2(Component),
    Mmi2x2(Component),
    Mzi1x2(Component),
    Mzi2x2(Component),
    GratingCoupler(Component),

    /// Any component type not in the known set.
    Component(ComponentType, Component),
}

impl Entry {
    #[must_use]
    pub fn as_component(&self) -> Option<&Component> {
        match self {
            Self::Resistor(c)
            | Self::Capacitor(c)
            | Self::Inductor(c)
            | Self::Vsource(c)
            | Self::Isource(c)
            | Self::Diode(c)
            | Self::Led(c)
            | Self::Photodiode(c)
            | Self::Modulator(c)
            | Self::Nmos(c)
            | Self::Pmos(c)
            | Self::Npn(c)
            | Self::Pnp(c)
            | Self::Ckt(c)
            | Self::Amp(c)
            | Self::Straight(c)
            | Self::Bend(c)
            | Self::Sbend(c)
            | Self::Transition(c)
            | Self::Terminator(c)
            | Self::Crossing(c)
            | Self::RingSingle(c)
            | Self::RingDouble(c)
            | Self::Spiral(c)
            | Self::Splitter1x2(c)
            | Self::Coupler(c)
            | Self::CouplerRing(c)
            | Self::Mmi1x2(c)
            | Self::Mmi2x2(c)
            | Self::Mzi1x2(c)
            | Self::Mzi2x2(c)
            | Self::GratingCoupler(c)
            | Self::Component(_, c) => Some(c),
            _ => None,
        }
    }

    /// Mutable access for imported schematic placement.
    /// @tags nyancir format, factory card picyaml
    #[must_use]
    pub fn as_component_mut(&mut self) -> Option<&mut Component> {
        match self {
            Self::Resistor(c)
            | Self::Capacitor(c)
            | Self::Inductor(c)
            | Self::Vsource(c)
            | Self::Isource(c)
            | Self::Diode(c)
            | Self::Led(c)
            | Self::Photodiode(c)
            | Self::Modulator(c)
            | Self::Nmos(c)
            | Self::Pmos(c)
            | Self::Npn(c)
            | Self::Pnp(c)
            | Self::Ckt(c)
            | Self::Amp(c)
            | Self::Straight(c)
            | Self::Bend(c)
            | Self::Sbend(c)
            | Self::Transition(c)
            | Self::Terminator(c)
            | Self::Crossing(c)
            | Self::RingSingle(c)
            | Self::RingDouble(c)
            | Self::Spiral(c)
            | Self::Splitter1x2(c)
            | Self::Coupler(c)
            | Self::CouplerRing(c)
            | Self::Mmi1x2(c)
            | Self::Mmi2x2(c)
            | Self::Mzi1x2(c)
            | Self::Mzi2x2(c)
            | Self::GratingCoupler(c)
            | Self::Component(_, c) => Some(c),
            _ => None,
        }
    }

    #[must_use]
    pub fn component_type(&self) -> Option<ComponentType> {
        match self {
            Self::Resistor(_) => Some(ComponentType::Resistor),
            Self::Capacitor(_) => Some(ComponentType::Capacitor),
            Self::Inductor(_) => Some(ComponentType::Inductor),
            Self::Vsource(_) => Some(ComponentType::Vsource),
            Self::Isource(_) => Some(ComponentType::Isource),
            Self::Diode(_) => Some(ComponentType::Diode),
            Self::Led(_) => Some(ComponentType::Led),
            Self::Photodiode(_) => Some(ComponentType::Photodiode),
            Self::Modulator(_) => Some(ComponentType::Modulator),
            Self::Nmos(_) => Some(ComponentType::Nmos),
            Self::Pmos(_) => Some(ComponentType::Pmos),
            Self::Npn(_) => Some(ComponentType::Npn),
            Self::Pnp(_) => Some(ComponentType::Pnp),
            Self::Ckt(_) => Some(ComponentType::Ckt),
            Self::Amp(_) => Some(ComponentType::Amp),
            Self::Straight(_) => Some(ComponentType::Straight),
            Self::Bend(_) => Some(ComponentType::Bend),
            Self::Sbend(_) => Some(ComponentType::Sbend),
            Self::Transition(_) => Some(ComponentType::Transition),
            Self::Terminator(_) => Some(ComponentType::Terminator),
            Self::Crossing(_) => Some(ComponentType::Crossing),
            Self::RingSingle(_) => Some(ComponentType::RingSingle),
            Self::RingDouble(_) => Some(ComponentType::RingDouble),
            Self::Spiral(_) => Some(ComponentType::Spiral),
            Self::Splitter1x2(_) => Some(ComponentType::Splitter1x2),
            Self::Coupler(_) => Some(ComponentType::Coupler),
            Self::CouplerRing(_) => Some(ComponentType::CouplerRing),
            Self::Mmi1x2(_) => Some(ComponentType::Mmi1x2),
            Self::Mmi2x2(_) => Some(ComponentType::Mmi2x2),
            Self::Mzi1x2(_) => Some(ComponentType::Mzi1x2),
            Self::Mzi2x2(_) => Some(ComponentType::Mzi2x2),
            Self::GratingCoupler(_) => Some(ComponentType::GratingCoupler),
            Self::Component(ty, _) => Some(ty.clone()),
            _ => None,
        }
    }

    #[must_use]
    pub fn model(&self) -> Option<&str> {
        self.as_component().and_then(|c| c.model.as_deref())
    }

    #[must_use]
    pub fn is_routing(&self) -> bool {
        matches!(self, Self::Polyline(..) | Self::Via(..) | Self::Taper(..))
    }
}

// Custom Serialize/Deserialize: try known structural types first, fall
// back to Component for any other "type" value.

impl Serialize for Entry {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(tag = "type", rename_all = "kebab-case")]
        enum EntryRef<'a> {
            Wire(&'a Wire),
            Port(&'a Port),
            Polyline(&'a Polyline),
            Net(&'a Net),
            Via(&'a Via),
            Taper(&'a Taper),
            Text(&'a Text),
        }

        match self {
            Self::Wire(v) => EntryRef::Wire(v).serialize(serializer),
            Self::Port(v) => EntryRef::Port(v).serialize(serializer),
            Self::Polyline(v) => EntryRef::Polyline(v).serialize(serializer),
            Self::Net(v) => EntryRef::Net(v).serialize(serializer),
            Self::Via(v) => EntryRef::Via(v).serialize(serializer),
            Self::Taper(v) => EntryRef::Taper(v).serialize(serializer),
            Self::Text(v) => EntryRef::Text(v).serialize(serializer),
            other => {
                let ty = other.component_type().expect("non-structural variant");
                let comp = other.as_component().expect("non-structural variant");
                serialize_component(serializer, &ty, comp)
            }
        }
    }
}

fn serialize_component<S: serde::Serializer>(
    serializer: S,
    ty: &ComponentType,
    comp: &Component,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(None)?;
    map.serialize_entry("type", ty)?;
    let value = serde_json::to_value(comp).map_err(serde::ser::Error::custom)?;
    if let serde_json::Value::Object(obj) = value {
        for (k, v) in &obj {
            map.serialize_entry(k, v)?;
        }
    }
    map.end()
}

impl<'de> Deserialize<'de> for Entry {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let type_str = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");

        match type_str {
            "wire" => serde_json::from_value::<Wire>(value)
                .map(Entry::Wire)
                .map_err(serde::de::Error::custom),
            "port" => serde_json::from_value::<Port>(value)
                .map(Entry::Port)
                .map_err(serde::de::Error::custom),
            "polyline" => serde_json::from_value::<Polyline>(value)
                .map(Entry::Polyline)
                .map_err(serde::de::Error::custom),
            "net" => serde_json::from_value::<Net>(value)
                .map(Entry::Net)
                .map_err(serde::de::Error::custom),
            "via" => serde_json::from_value::<Via>(value)
                .map(Entry::Via)
                .map_err(serde::de::Error::custom),
            "taper" => serde_json::from_value::<Taper>(value)
                .map(Entry::Taper)
                .map_err(serde::de::Error::custom),
            "text" => serde_json::from_value::<Text>(value)
                .map(Entry::Text)
                .map_err(serde::de::Error::custom),
            other => {
                let ty: ComponentType =
                    serde_json::from_value(serde_json::Value::String(other.to_string()))
                        .map_err(serde::de::Error::custom)?;
                let comp =
                    serde_json::from_value::<Component>(value).map_err(serde::de::Error::custom)?;
                Ok(make_entry(ty, comp))
            }
        }
    }
}

#[must_use]
pub fn make_entry(ty: ComponentType, comp: Component) -> Entry {
    match ty {
        ComponentType::Resistor => Entry::Resistor(comp),
        ComponentType::Capacitor => Entry::Capacitor(comp),
        ComponentType::Inductor => Entry::Inductor(comp),
        ComponentType::Vsource => Entry::Vsource(comp),
        ComponentType::Isource => Entry::Isource(comp),
        ComponentType::Diode => Entry::Diode(comp),
        ComponentType::Led => Entry::Led(comp),
        ComponentType::Photodiode => Entry::Photodiode(comp),
        ComponentType::Modulator => Entry::Modulator(comp),
        ComponentType::Nmos => Entry::Nmos(comp),
        ComponentType::Pmos => Entry::Pmos(comp),
        ComponentType::Npn => Entry::Npn(comp),
        ComponentType::Pnp => Entry::Pnp(comp),
        ComponentType::Ckt => Entry::Ckt(comp),
        ComponentType::Amp => Entry::Amp(comp),
        ComponentType::Straight => Entry::Straight(comp),
        ComponentType::Bend => Entry::Bend(comp),
        ComponentType::Sbend => Entry::Sbend(comp),
        ComponentType::Transition => Entry::Transition(comp),
        ComponentType::Terminator => Entry::Terminator(comp),
        ComponentType::Crossing => Entry::Crossing(comp),
        ComponentType::RingSingle => Entry::RingSingle(comp),
        ComponentType::RingDouble => Entry::RingDouble(comp),
        ComponentType::Spiral => Entry::Spiral(comp),
        ComponentType::Splitter1x2 => Entry::Splitter1x2(comp),
        ComponentType::Coupler => Entry::Coupler(comp),
        ComponentType::CouplerRing => Entry::CouplerRing(comp),
        ComponentType::Mmi1x2 => Entry::Mmi1x2(comp),
        ComponentType::Mmi2x2 => Entry::Mmi2x2(comp),
        ComponentType::Mzi1x2 => Entry::Mzi1x2(comp),
        ComponentType::Mzi2x2 => Entry::Mzi2x2(comp),
        ComponentType::GratingCoupler => Entry::GratingCoupler(comp),
        other @ ComponentType::Other(_) => Entry::Component(other, comp),
    }
}

// ── Canonical optical ideal components (compat boundary A) ──────

/// Canonical optical ideal component types.
///
/// `emitter` and `detector` are ordinary model-less components with a photonic
/// `P` terminal, not port variants.
pub const OPTICAL_COMPONENT_TYPES: [&str; 2] = ["emitter", "detector"];

/// Whether `entry` is a canonical optical ideal component
/// (`emitter`/`detector`). The check is on the stored type; there is no
/// variant migration, so a legacy `port` entry never matches.
///
/// @tags ideal simulation components, nyancir format, simulation preflight
#[must_use]
pub fn is_optical_component(entry: &Entry) -> bool {
    matches!(
        entry.component_type(),
        Some(ComponentType::Other(ty)) if OPTICAL_COMPONENT_TYPES.contains(&ty.as_str())
    )
}

// ── Wire ─────────────────────────────────────────────────────────

/// A wire connecting two points on the schematic grid (Mosaic dialect).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wire {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    pub rx: f64,
    pub ry: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<HashMap<String, String>>,
}

// ── Port ─────────────────────────────────────────────────────────

/// A schematic-level port marker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Port {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    /// 2D affine transform `[a, b, c, d, e, f]` — determines port direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<[f64; 6]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<HashMap<String, String>>,
    /// Livewire rigid binding to a single real layout port. When present this is
    /// the primary connectivity resolver for the port marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_port: Option<AttachedPort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// Port nature (`"photonic"` / `"electric"`), materialized by Mosaic from
    /// the connected net's type (parallels `nets`). Absent when Mosaic has not
    /// derived it (e.g. Livewire-authored layout-first ports); consumers default
    /// to photonic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nature: Option<String>,
    /// Port properties, e.g. an optical source's `wl`/`power`/`phase` when
    /// legacy optical port variants carried them here. Carried verbatim; no
    /// migration reads them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<HashMap<String, serde_json::Value>>,
}

/// Livewire-owned rigid binding from a port marker to one real layout port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttachedPort {
    pub component_id: String,
    pub port_name: String,
}

// ── Component ────────────────────────────────────────────────────

/// A placed component instance (electrical, photonic, or subcircuit).
///
/// Fields are a superset of both dialects — Mosaic-only fields
/// (`transform`, `orientation`, `mirror`) and Livewire-only fields
/// (`irl_*`, `bbox_*`, `ports`) are all optional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Component {
    // ── Identity ──
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Reference repetition is independent of factory properties.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array: Option<ReferenceArray>,

    // ── Grid position (both dialects) ──
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,

    // ── Mosaic orientation ──
    /// 2D affine transform `[a, b, c, d, e, f]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<[f64; 6]>,
    /// Mosaic y-up CCW orientation in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<f64>,
    /// Mosaic X-axis mirror.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror: Option<bool>,

    // ── Livewire IRL placement ──
    /// Bbox centre X in livewire's y-down world frame (microns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_x: Option<f64>,
    /// Bbox centre Y in livewire's y-down world frame (microns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_y: Option<f64>,
    /// Livewire y-down CCW orientation (0/90/180/270).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_orientation: Option<f64>,
    /// Livewire X-axis mirror in local frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_flip: Option<bool>,

    // ── Livewire bbox ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_xmin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_ymin: Option<f64>,

    // ── Properties ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<HashMap<String, serde_json::Value>>,

    // ── Connectivity ──
    /// Mosaic inline net assignments: `{port_name: net_name}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<HashMap<String, String>>,
    /// Livewire port metadata array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ports: Option<Vec<ComponentPort>>,
    /// Livewire singular binding from a canonical single-terminal ideal
    /// component's `P` terminal to one real layout port. Authored directly on
    /// canonical components; plain components never set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_port: Option<AttachedPort>,
    /// Port nature (`"photonic"` / `"electric"`). Authored directly on
    /// canonical components; absent on ordinary components.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nature: Option<String>,

    // ── Mosaic extras ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
}

/// Rectangular reference repetition, in microns and zero-based native axes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ReferenceArrayInput")]
pub struct ReferenceArray {
    pub columns: usize,
    pub rows: usize,
    pub column_pitch: f64,
    pub row_pitch: f64,
}

#[derive(Deserialize)]
struct ReferenceArrayInput {
    #[serde(default = "reference_array_one")]
    columns: usize,
    #[serde(default = "reference_array_one")]
    rows: usize,
    #[serde(default = "reference_array_pitch")]
    column_pitch: f64,
    #[serde(default = "reference_array_pitch")]
    row_pitch: f64,
}

/// @tags mosaic make array, nyancir format
fn reference_array_one() -> usize {
    1
}

/// @tags mosaic make array, nyancir format
fn reference_array_pitch() -> f64 {
    100.0
}

impl TryFrom<ReferenceArrayInput> for ReferenceArray {
    type Error = String;
    /// @tags mosaic make array, nyancir format
    fn try_from(input: ReferenceArrayInput) -> Result<Self, Self::Error> {
        if !(1..=32767).contains(&input.columns)
            || !(1..=32767).contains(&input.rows)
            || !input.column_pitch.is_finite()
            || !input.row_pitch.is_finite()
        {
            return Err(
                "array counts must be integers in 1..32767 and pitches must be finite microns"
                    .into(),
            );
        }
        Ok(Self {
            columns: input.columns,
            rows: input.rows,
            column_pitch: input.column_pitch,
            row_pitch: input.row_pitch,
        })
    }
}

impl ReferenceArray {
    /// @tags mosaic make array, nyancir format
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.columns == 1 && self.rows == 1
    }

    /// Resolve canonical suffixes before bare first-element aliases, preserving
    /// underscores and suffix-shaped original names without shadowing another pin.
    /// @tags mosaic make array, nyancir format
    #[must_use]
    pub fn port_indices<'a>(
        &self,
        port: &'a str,
        base_ports: &[String],
    ) -> (&'a str, usize, usize) {
        if self.is_scalar() {
            return (port, 0, 0);
        }
        if let Some((base_row, column)) = port.rsplit_once('_')
            && let Some((base, row)) = base_row.rsplit_once('_')
            && let (Ok(column), Ok(row)) = (column.parse::<usize>(), row.parse::<usize>())
            && (1..=self.columns).contains(&column)
            && (1..=self.rows).contains(&row)
            && (base_ports.is_empty() || base_ports.iter().any(|name| name == base))
        {
            return (base, column - 1, row - 1);
        }
        (port, 0, 0)
    }
}

/// Port metadata on a Livewire component instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentPort {
    pub name: String,
    #[serde(default)]
    pub irl_rx: f64,
    #[serde(default)]
    pub irl_ry: f64,
    #[serde(default)]
    pub orientation: f64,
    #[serde(default, rename = "bendRadii", skip_serializing_if = "Option::is_none")]
    pub bend_radii: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_section: Option<String>,
}

// ── Polyline ─────────────────────────────────────────────────────

/// A routing instruction connecting two component ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Polyline {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminals: Option<Terminals>,

    /// Livewire waypoints (y-down screen coords).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertices: Option<Vec<[f64; 2]>>,
    /// Mosaic waypoints (y-up GDS coords).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waypoints: Option<Vec<[f64; 2]>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_section: Option<String>,
    /// Per-route width override (remapped to `route_width` by the converter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    /// Livewire bend radius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    /// Mosaic bend radius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bend_radius: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bend_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub euler_p: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_strategy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,

    /// Metal layer name for electrical routes (e.g. `"Metal1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,

    /// S-bend annotations keyed by segment index.
    #[serde(
        default,
        deserialize_with = "deserialize_sbend_segments",
        skip_serializing_if = "Option::is_none"
    )]
    pub sbend_segments: Option<HashMap<String, SBendSegment>>,

    /// The materializer that builds this route's geometry.
    #[serde(
        default,
        deserialize_with = "deserialize_materializer",
        skip_serializing_if = "Option::is_none"
    )]
    pub materializer: Option<MaterializerRef>,
}

/// A reference to a route materializer: its registered name and the params
/// it is called with.
/// @tags sdk route materializers, nyancir format
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterializerRef {
    pub definition: String,
    #[serde(default)]
    pub params: serde_json::Map<String, serde_json::Value>,
}

/// @tags sdk route materializers, nyancir format
fn deserialize_materializer<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<MaterializerRef>, D::Error> {
    use serde_json::Value;

    let (definition, params) = match Value::deserialize(deserializer)? {
        Value::String(definition) => (Value::String(definition), None),
        Value::Object(mut reference) => (
            reference.remove("definition").unwrap_or_default(),
            reference.remove("params"),
        ),
        _ => return Ok(None),
    };
    let Value::String(definition) = definition else {
        return Ok(None);
    };
    if definition.trim().is_empty() {
        return Ok(None);
    }
    let params = match params {
        Some(Value::Object(params)) => params,
        _ => serde_json::Map::new(),
    };
    Ok(Some(MaterializerRef { definition, params }))
}

/// @tags sdk route materializers, nyancir format
fn deserialize_sbend_segments<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<HashMap<String, SBendSegment>>, D::Error> {
    let serde_json::Value::Object(entries) = serde_json::Value::deserialize(deserializer)? else {
        return Ok(None);
    };
    let segments: HashMap<_, _> = entries
        .into_iter()
        .filter_map(|(key, value)| {
            serde_json::from_value(value)
                .ok()
                .map(|segment| (key, segment))
        })
        .collect();
    Ok((!segments.is_empty()).then_some(segments))
}

/// An s-bend annotation on a single polyline segment.
/// @tags nyancir format
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SBendSegment {
    pub factory: String,
    pub size: [f64; 2],
}

/// Start and finish terminals of a polyline route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Terminals {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<PortRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<PortRef>,
}

/// A reference to a port on a component instance.
///
/// Three wire formats exist:
/// - Livewire dict: `{"component_id": "…", "port_name": "…"}`
/// - Mosaic dict: `{"device": "…", "port": "…"}` (or `"instance"`)
/// - Legacy array: `["device_id", "port_name"]`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PortRef {
    Livewire {
        component_id: String,
        port_name: String,
    },
    Mosaic {
        #[serde(alias = "instance")]
        device: String,
        port: String,
    },
    Legacy([String; 2]),
}

impl PortRef {
    /// Normalize to `(device_id, port_name)` regardless of wire format.
    #[must_use]
    pub fn resolve(&self) -> (&str, &str) {
        match self {
            Self::Livewire {
                component_id,
                port_name,
            } => (component_id, port_name),
            Self::Mosaic { device, port } => (device, port),
            Self::Legacy(pair) => (&pair[0], &pair[1]),
        }
    }
}

// ── Net ──────────────────────────────────────────────────────────

/// Explicit connectivity entry (Livewire dialect).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Net {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, rename = "routeType", skip_serializing_if = "Option::is_none")]
    pub route_type: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ports: Vec<NetPortRef>,
}

/// A port reference inside a `Net` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetPortRef {
    pub component_id: String,
    pub port_name: String,
}

// ── Via / Taper / Text ───────────────────────────────────────────

/// Layer transition marker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Via {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,

    // ── Livewire IRL placement ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irl_y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_height: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_xmin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox_ymin: Option<f64>,
}

/// Width transition marker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Taper {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
}

/// Text annotation (ignored during conversion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Text {
    #[serde(default, alias = "_id")]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_livewire_two_straights() {
        let json = include_str!("../tests/fixtures/livewire_two_straights.gsch");
        let doc = from_str(json).unwrap();
        assert_eq!(doc.len(), 3);

        let m1 = &doc["uuid-A:M1"];
        assert_eq!(m1.component_type(), Some(ComponentType::Straight));
        let comp = m1.as_component().unwrap();
        assert_eq!(comp.model.as_deref(), Some("gf.components.straight"));
        assert_eq!(comp.irl_x, Some(0.0));
        assert_eq!(comp.ports.as_ref().unwrap().len(), 2);

        assert!(matches!(&doc["poly_1"], Entry::Polyline(..)));
    }

    #[test]
    fn parse_livewire_port_markers() {
        let json = include_str!("../tests/fixtures/livewire_port_markers.gsch");
        let doc = from_str(json).unwrap();
        assert!(matches!(&doc["in"], Entry::Port(..)));
        assert!(matches!(&doc["out"], Entry::Port(..)));
        assert_eq!(
            doc["straight_1"].component_type(),
            Some(ComponentType::Straight)
        );

        // `attached_port` parses into the dedicated struct.
        let port_in = match &doc["in"] {
            Entry::Port(p) => p,
            other => panic!("expected Port, got {other:?}"),
        };
        let attached = port_in.attached_port.as_ref().expect("attached_port");
        assert_eq!(attached.component_id, "straight_1");
        assert_eq!(attached.port_name, "o1");

        // `attached_port` survives a serialize → deserialize round-trip.
        let out = serde_json::to_string(&doc["in"]).unwrap();
        let back: Entry = serde_json::from_str(&out).unwrap();
        assert_eq!(doc["in"], back);
    }

    #[test]
    fn port_nature_roundtrips() {
        let json = r#"{"type": "port", "name": "o1", "nature": "photonic"}"#;
        let entry: Entry = serde_json::from_str(json).unwrap();
        let port = match &entry {
            Entry::Port(p) => p,
            other => panic!("expected Port, got {other:?}"),
        };
        assert_eq!(port.nature.as_deref(), Some("photonic"));

        let back: Entry = serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(entry, back);

        // Absent `nature` deserializes to None and is omitted on serialize.
        let bare: Entry = serde_json::from_str(r#"{"type": "port", "name": "o1"}"#).unwrap();
        let Entry::Port(bare_port) = &bare else {
            panic!("expected Port");
        };
        assert!(bare_port.nature.is_none());
        assert!(!serde_json::to_string(&bare).unwrap().contains("nature"));
    }

    #[test]
    fn parse_mosaic_lowpass() {
        let json = include_str!("../tests/fixtures/mosaic_lowpass.gsch");
        let doc = from_str(json).unwrap();
        let mut keys = doc.keys().map(String::as_str).collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, vec!["lpf:C1", "lpf:L1", "lpf:N1", "lpf:N2", "lpf:RL"]);

        assert_eq!(
            doc["lpf:RL"].component_type(),
            Some(ComponentType::Resistor)
        );
        assert_eq!(
            doc["lpf:L1"].component_type(),
            Some(ComponentType::Inductor)
        );
        let c1 = doc["lpf:C1"].as_component().unwrap();
        assert_eq!(c1.transform, Some([0.0, 1.0, -1.0, 0.0, 0.0, 0.0]));
        assert!(c1.irl_x.is_none());

        assert!(matches!(&doc["lpf:N1"], Entry::Wire(..)));
        assert!(matches!(&doc["lpf:N2"], Entry::Wire(..)));
    }

    #[test]
    fn unknown_component_type_falls_through() {
        let json = r#"{"type": "my-custom-pdk-widget", "model": "pdk.widget", "x": 1, "y": 2}"#;
        let entry: Entry = serde_json::from_str(json).unwrap();
        assert_eq!(
            entry.component_type(),
            Some(ComponentType::Other("my-custom-pdk-widget".into()))
        );
        assert_eq!(entry.model(), Some("pdk.widget"));
    }

    #[test]
    fn port_ref_resolve_livewire() {
        let json = r#"{"component_id": "M1", "port_name": "o1"}"#;
        let pr: PortRef = serde_json::from_str(json).unwrap();
        assert_eq!(pr.resolve(), ("M1", "o1"));
    }

    #[test]
    fn port_ref_resolve_mosaic() {
        let json = r#"{"device": "R1", "port": "a"}"#;
        let pr: PortRef = serde_json::from_str(json).unwrap();
        assert_eq!(pr.resolve(), ("R1", "a"));
    }

    #[test]
    fn port_ref_resolve_legacy_array() {
        let json = r#"["M1", "o2"]"#;
        let pr: PortRef = serde_json::from_str(json).unwrap();
        assert_eq!(pr.resolve(), ("M1", "o2"));
    }

    #[test]
    fn roundtrip_livewire_component() {
        let json = r#"{
            "type": "straight",
            "id": "s1",
            "model": "gf.components.straight",
            "props": {"length": 20},
            "x": 0, "y": 0,
            "irl_x": 10, "irl_y": 0,
            "bbox_width": 20, "bbox_height": 0.5,
            "ports": [
                {"name": "o1", "irl_rx": -10, "irl_ry": 0, "orientation": 180}
            ]
        }"#;
        let entry: Entry = serde_json::from_str(json).unwrap();
        let out = serde_json::to_string(&entry).unwrap();
        let back: Entry = serde_json::from_str(&out).unwrap();
        assert_eq!(entry, back);
    }

    #[test]
    fn roundtrip_unknown_component_type() {
        let json = r#"{"type": "fancy-thing", "x": 5, "y": 10}"#;
        let entry: Entry = serde_json::from_str(json).unwrap();
        let out = serde_json::to_string(&entry).unwrap();
        let back: Entry = serde_json::from_str(&out).unwrap();
        assert_eq!(entry, back);
    }

    #[test]
    fn entry_model_accessor() {
        let json = r#"{"type": "ckt", "model": "my_sub", "x": 0, "y": 0}"#;
        let entry: Entry = serde_json::from_str(json).unwrap();
        assert_eq!(entry.model(), Some("my_sub"));
    }

    #[test]
    fn entry_is_routing() {
        let polyline: Entry = serde_json::from_str(r#"{"type": "polyline"}"#).unwrap();
        assert!(polyline.is_routing());

        let comp: Entry = serde_json::from_str(r#"{"type": "resistor", "x": 0, "y": 0}"#).unwrap();
        assert!(!comp.is_routing());
    }

    #[test]
    fn taper_is_routing_marker() {
        let marker: Entry = serde_json::from_str(r#"{"type": "taper", "net": "n1"}"#).unwrap();
        assert!(marker.is_routing());
        let taper = match &marker {
            Entry::Taper(t) => t,
            other => panic!("expected Taper, got {other:?}"),
        };
        assert_eq!(taper.net.as_deref(), Some("n1"));
    }

    /// A legacy optical port variant stays an ordinary port entry: the shared
    /// parse does not migrate it to a canonical component (compat boundary A).
    ///
    /// @tags ideal simulation components, nyancir format, simulation preflight
    #[test]
    fn parse_leaves_optical_port_variant_as_port() {
        let doc = from_str(
            r#"{
                "top:LS1": {"type": "port", "name": "LS1", "variant": "emitter",
                             "nets": {"P": "n1"}, "transform": [1, 0, 0, 1, 0, 0],
                             "props": {"wl": "1.5;1.6;300", "power": 1.0}},
                "top:PD1": {"type": "port", "name": "PD1", "variant": "detector",
                             "nets": {"P": "n2"}}
            }"#,
        )
        .unwrap();

        assert!(!is_optical_component(&doc["top:LS1"]));
        let Entry::Port(ls1) = &doc["top:LS1"] else {
            panic!("legacy emitter variant must stay a port");
        };
        assert_eq!(ls1.name.as_deref(), Some("LS1"));
        assert_eq!(ls1.variant.as_deref(), Some("emitter"));
        assert_eq!(
            ls1.nets.as_ref().unwrap().get("P").map(String::as_str),
            Some("n1")
        );
        assert_eq!(
            ls1.props
                .as_ref()
                .and_then(|p| p.get("wl"))
                .and_then(serde_json::Value::as_str),
            Some("1.5;1.6;300")
        );
        let Entry::Port(pd1) = &doc["top:PD1"] else {
            panic!("legacy detector variant must stay a port");
        };
        assert_eq!(pd1.variant.as_deref(), Some("detector"));
    }

    /// Plain ports and ground/supply/text variants are left untouched by the
    /// optical rule.
    ///
    /// @tags ideal simulation components, nyancir format, simulation preflight
    #[test]
    fn non_optical_ports_are_unchanged() {
        let doc = from_str(
            r#"{
                "top:P1": {"type": "port", "name": "P1"},
                "top:VDD": {"type": "port", "name": "VDD", "variant": "supply"},
                "top:GND": {"type": "port", "name": "GND", "variant": "ground"},
                "top:label": {"type": "port", "name": "label", "variant": "text"}
            }"#,
        )
        .unwrap();
        for key in ["top:P1", "top:VDD", "top:GND", "top:label"] {
            assert!(
                matches!(doc[key], Entry::Port(..)),
                "{key} must stay a port"
            );
        }
    }

    /// A legacy optical port variant keeps its singular `attached_port` binding
    /// and `nature`, and the typed round-trip keeps them.
    ///
    /// @tags ideal simulation components, nyancir format, simulation preflight
    #[test]
    fn port_variant_preserves_attached_port_and_nature() {
        let doc = from_str(
            r#"{
                "top:LS1": {"type": "port", "name": "LS1", "variant": "emitter",
                             "nets": {"P": "n1"},
                             "attached_port": {"component_id": "wg_1", "port_name": "o1"},
                             "nature": "photonic"}
            }"#,
        )
        .unwrap();

        let Entry::Port(port) = &doc["top:LS1"] else {
            panic!("legacy emitter variant must stay a port");
        };
        let attached = port
            .attached_port
            .as_ref()
            .expect("singular binding preserved");
        assert_eq!(attached.component_id, "wg_1");
        assert_eq!(attached.port_name, "o1");
        assert_eq!(port.nature.as_deref(), Some("photonic"));

        let back = from_str(&to_string(&doc).unwrap()).unwrap();
        assert_eq!(back, doc);
    }

    /// A canonical single-terminal ideal component with an explicit
    /// `attached_port` (and `nature`) round-trips through the shared parse, and
    /// ordinary components without those fields omit them on the wire.
    ///
    /// @tags ideal simulation components, nyancir format
    #[test]
    fn canonical_component_attached_port_roundtrips() {
        let json = r#"{
            "top:LS1": {"type": "emitter", "name": "LS1",
                         "attached_port": {"component_id": "wg_1", "port_name": "o1"},
                         "nature": "photonic"},
            "top:R1": {"type": "resistor", "name": "R1"}
        }"#;
        let doc = from_str(json).unwrap();

        let comp = doc["top:LS1"].as_component().unwrap();
        assert_eq!(
            comp.attached_port.as_ref().map(|a| a.component_id.as_str()),
            Some("wg_1")
        );
        assert_eq!(comp.nature.as_deref(), Some("photonic"));

        let back = from_str(&to_string(&doc).unwrap()).unwrap();
        assert_eq!(back, doc);

        // Absent fields are not introduced on the wire.
        let resistor =
            to_string(&from_str(r#"{"top:R1": {"type": "resistor", "name": "R1"}}"#).unwrap())
                .unwrap();
        assert!(!resistor.contains("attached_port"));
        assert!(!resistor.contains("nature"));
    }
}
