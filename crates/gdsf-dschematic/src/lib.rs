//! kfactory's `Schematic`/`DSchematic`.
//!
//! A pure serde model of the serialized form of kfactory's schematic classes
//! (`kfactory/schematic.py`): the authoring schema that gdsfactory's
//! `sanitize_pic_yml` lifts `.pic.yml` into. It keeps the runtime-only fields
//! (`kcl`, `virtual`, `pins`, `constraints`) as opaque values so a document
//! round-trips even where gdsfactory10 has no counterpart, and the adapter
//! (`gdsf-schematic-adapters`) decides what to lower and what to report.
//!

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// Coordinate unit of a schematic: database units or microns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    /// Database units.
    Dbu,
    /// Microns.
    Um,
}

/// A reference to a port on an instance, e.g. `{instance: mmi, port: o1}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PortRef {
    pub instance: String,
    pub port: String,
}

/// A reference to a port on one element of an array instance.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PortArrayRef {
    pub instance: String,
    pub port: String,
    pub ia: i64,
    pub ib: i64,
}

/// A schematic-level port by name (a `NetlistPort`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NetlistPort {
    pub name: String,
}

/// One member of a net: an array port, an instance port, or a cell port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum NetMember {
    /// A port on an array element.
    Array(PortArrayRef),
    /// A port on an instance.
    Ref(PortRef),
    /// A schematic-level port, by name.
    Port(NetlistPort),
}

/// An instance in a schematic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instance {
    pub component: String,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub settings: IndexMap<String, gdsf_types::Setting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array: Option<Array>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kcl: Option<String>,
    #[serde(rename = "virtual", default, skip_serializing_if = "is_false")]
    pub is_virtual: bool,
}

/// An array of an instance (kfactory's `RegularArray` or `Array`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Array {
    /// A two-pitch-vector array.
    Grid {
        #[serde(default = "one")]
        na: usize,
        #[serde(default = "one")]
        nb: usize,
        pitch_a: (f64, f64),
        pitch_b: (f64, f64),
    },
    /// A row/column array.
    Regular {
        #[serde(default = "one")]
        columns: usize,
        #[serde(default)]
        column_pitch: f64,
        #[serde(default = "one")]
        rows: usize,
        #[serde(default)]
        row_pitch: f64,
    },
}

/// An anchor point on an instance's bounding box.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixedAnchor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<String>,
}

/// An anchor on one of an instance's ports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortAnchor {
    pub port: String,
}

/// Where an instance is anchored during placement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Anchor {
    /// A port anchor.
    Port(PortAnchor),
    /// A bounding-box anchor.
    Fixed(FixedAnchor),
}

/// A reference to another instance's bounding box edge on the x axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnchorX {
    pub instance: String,
    pub x: String,
}

/// A reference to another instance's bounding box edge on the y axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnchorY {
    pub instance: String,
    pub y: String,
}

/// The x source of a placement: a coordinate, an instance port, or an anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum XSource {
    /// An absolute coordinate.
    Coord(f64),
    /// Another instance's port.
    Port(PortRef),
    /// Another instance's bounding-box edge.
    Anchor(AnchorX),
}

/// The y source of a placement: a coordinate, an instance port, or an anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum YSource {
    /// An absolute coordinate.
    Coord(f64),
    /// Another instance's port.
    Port(PortRef),
    /// Another instance's bounding-box edge.
    Anchor(AnchorY),
}

/// An orientation: an angle, or a reference to another instance's port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Orientation {
    /// Degrees counter-clockwise.
    Degrees(f64),
    /// Another instance's port.
    Port(PortRef),
}

/// A placement (or mirror-only toggle) of an instance.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Placement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<XSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<YSource>,
    #[serde(default)]
    pub dx: f64,
    #[serde(default)]
    pub dy: f64,
    #[serde(default, alias = "rotation", skip_serializing_if = "Option::is_none")]
    pub orientation: Option<Orientation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<Anchor>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub mirror: bool,
}

/// A named route bundle: a strategy and its settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Route {
    #[serde(default = "default_strategy")]
    pub routing_strategy: String,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub settings: IndexMap<String, gdsf_types::Setting>,
}

/// A net: a route's link set, a virtual connection, or a hard connection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Net {
    /// A link of a named route.
    Route { route: String, net: Vec<NetMember> },
    /// A virtual (non-physical) connection.
    Virtual {
        #[serde(rename = "type")]
        kind: String,
        net: Vec<NetMember>,
    },
    /// A hard connection.
    Connection { net: Vec<NetMember> },
}

/// A schematic-level port: an explicit placement, an instance port, or an
/// array port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Port {
    /// An explicit, placeable port.
    Explicit(PortPlacement),
    /// A port on an array element.
    Array(PortArrayRef),
    /// A port on an instance.
    Ref(PortRef),
}

/// An explicit schematic-level port with a position and cross-section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PortPlacement {
    pub x: XSource,
    pub y: YSource,
    #[serde(default)]
    pub dx: f64,
    #[serde(default)]
    pub dy: f64,
    pub cross_section: String,
    pub orientation: Orientation,
}

/// A kfactory `Schematic`/`DSchematic`.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Schematic {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub instances: IndexMap<String, Instance>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub placements: IndexMap<String, Placement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nets: Vec<Net>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub routes: IndexMap<String, Route>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub ports: IndexMap<String, Port>,
    /// Pins, kept opaque: gdsfactory10 has no counterpart.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub pins: IndexMap<String, gdsf_types::Setting>,
    /// Constraints, kept opaque: gdsfactory10 has no counterpart.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<gdsf_types::Setting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub info: IndexMap<String, gdsf_types::Setting>,
    /// Any other keys, preserved.
    #[serde(flatten, default)]
    pub extra: IndexMap<String, gdsf_types::Setting>,
}

fn is_false(value: &bool) -> bool {
    !value
}

fn one() -> usize {
    1
}

fn default_strategy() -> String {
    "route_bundle".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = r"
name: mzi
unit: um
instances:
  mmi:
    component: mmi1x2
    kcl: DEFAULT
    settings:
      width_mmi: 4.5
  mmi2:
    component: mmi1x2
    array:
      columns: 2
      column_pitch: 10
      rows: 1
      row_pitch: 0
placements:
  mmi2:
    x:
      instance: mmi
      port: o3
    y: 3
    orientation: 90
    anchor:
      port: o1
    mirror: true
routes:
  route_top:
    routing_strategy: route_bundle
    settings:
      separation: 5
nets:
  - route: route_top
    net:
      - instance: mmi
        port: o2
      - instance: mmi2
        port: o1
  - type: virtual
    net:
      - instance: mmi
        port: o3
      - instance: mmi2
        port: o3
  - net:
      - instance: mmi
        port: o1
      - instance: mmi2
        port: o2
ports:
  o1:
    instance: mmi
    port: o1
  o2:
    x: 0
    y: -40
    cross_section: strip
    orientation: 0
";

    #[test]
    fn reads_a_dschematic() {
        let schematic: Schematic = serde_yaml::from_str(DOC).unwrap();
        assert_eq!(schematic.name.as_deref(), Some("mzi"));
        assert_eq!(schematic.unit, Some(Unit::Um));
        assert_eq!(schematic.instances["mmi"].component, "mmi1x2");
        assert!(matches!(
            schematic.instances["mmi2"].array,
            Some(Array::Regular { columns: 2, .. })
        ));
        let placement = &schematic.placements["mmi2"];
        assert!(matches!(placement.x, Some(XSource::Port(_))));
        assert!(placement.mirror);
        assert!(matches!(placement.anchor, Some(Anchor::Port(_))));
        assert_eq!(schematic.nets.len(), 3);
        assert!(matches!(schematic.nets[0], Net::Route { .. }));
        assert!(matches!(schematic.nets[1], Net::Virtual { .. }));
        assert!(matches!(schematic.nets[2], Net::Connection { .. }));
        assert!(matches!(schematic.ports["o1"], Port::Ref(_)));
        assert!(matches!(schematic.ports["o2"], Port::Explicit(_)));
    }

    #[test]
    fn round_trips_unknown_fields() {
        let schematic: Schematic = serde_yaml::from_str("name: x\ncustom: 3\n").unwrap();
        assert_eq!(schematic.extra["custom"], gdsf_types::Setting::Int(3));
    }
}
