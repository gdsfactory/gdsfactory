//! The LVS comparison netlist.
//!
//! The subset of connectivity the LVS engine compares, independent of any
//! schematic format: instances by name and component, pairwise nets between
//! instance ports, and the top-level interface ports. A
//! [`gdsf_types::CircuitFile`](../../gdsf-types) projects onto it in
//! `gdsf-schematic-adapters`, and a stored layout's extracted netlist is the
//! same shape, so the two compare directly.
//!
//! The crate is UI-free and wasm-safe (serde + indexmap only), so the
//! projection can run under Pyodide.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

use indexmap::IndexMap;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A reference to a port on an instance, e.g. `"mmi,o1"`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct InstancePort {
    /// The instance name.
    pub instance: String,
    /// The port name.
    pub port: String,
}

impl InstancePort {
    /// A new instance-port reference.
    #[must_use]
    pub fn new(instance: impl Into<String>, port: impl Into<String>) -> Self {
        Self {
            instance: instance.into(),
            port: port.into(),
        }
    }
}

impl fmt::Display for InstancePort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{}", self.instance, self.port)
    }
}

impl FromStr for InstancePort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parts: Vec<&str> = s.splitn(2, ',').collect();
        if parts.len() != 2 {
            return Err(format!(
                "Invalid InstancePort format: '{s}' (expected 'instance,port')"
            ));
        }
        Ok(InstancePort {
            instance: parts[0].trim().to_string(),
            port: parts[1].trim().to_string(),
        })
    }
}

impl Serialize for InstancePort {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for InstancePort {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(D::Error::custom)
    }
}

/// One pairwise connection between two instance ports.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct Net {
    /// The first end.
    #[serde(default)]
    pub p1: InstancePort,
    /// The second end.
    #[serde(default)]
    pub p2: InstancePort,
}

/// A group of equivalent ports on one instance, e.g. `pad1.{e1,e2,e3,e4}`.
///
/// Used in LVS net errors after equivalent-port merging: every port in `ports`
/// is electrically equivalent on `instance`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct InstancePorts {
    /// The instance.
    pub instance: String,
    /// The electrically equivalent ports.
    pub ports: Vec<String>,
}

impl InstancePorts {
    /// A new equivalent-port group.
    #[must_use]
    pub fn new(instance: impl Into<String>, ports: Vec<String>) -> Self {
        Self {
            instance: instance.into(),
            ports,
        }
    }
}

impl fmt::Display for InstancePorts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{{{}}}", self.instance, self.ports.join(","))
    }
}

impl FromStr for InstancePorts {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (instance, rest) = s.split_once(',').ok_or_else(|| {
            format!("Invalid InstancePorts format: '{s}' (expected '<instance>,{{<p1>,<p2>,...}}')")
        })?;
        let inside = rest
            .trim()
            .strip_prefix('{')
            .and_then(|r| r.strip_suffix('}'))
            .ok_or_else(|| {
                format!(
                    "Invalid InstancePorts format: '{s}' (expected '<instance>,{{<p1>,<p2>,...}}')"
                )
            })?;
        let ports: Vec<String> = inside
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if ports.is_empty() {
            return Err(format!(
                "Invalid InstancePorts format: '{s}' (port group is empty)"
            ));
        }
        Ok(Self {
            instance: instance.trim().to_string(),
            ports,
        })
    }
}

impl Serialize for InstancePorts {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for InstancePorts {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(D::Error::custom)
    }
}

/// A port (or group of equivalent ports) on an instance, as an LVS error
/// reference. `Single` is one specific port; `Equivalent` is a set.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InstancePortRef {
    /// One specific port.
    Single(InstancePort),
    /// A set of electrically equivalent ports on the same instance.
    Equivalent(InstancePorts),
}

impl InstancePortRef {
    /// Construct from a list of equivalent port names on one instance.
    /// Collapses to `Single` when the list has exactly one entry.
    ///
    /// # Panics
    ///
    /// Panics if `ports` is empty.
    #[must_use]
    pub fn from_group(instance: impl Into<String>, ports: Vec<String>) -> Self {
        assert!(!ports.is_empty(), "ports must not be empty");
        let instance = instance.into();
        if ports.len() == 1 {
            Self::Single(InstancePort::new(
                instance,
                ports.into_iter().next().unwrap(),
            ))
        } else {
            Self::Equivalent(InstancePorts::new(instance, ports))
        }
    }

    /// The underlying instance name.
    #[must_use]
    pub fn instance(&self) -> &str {
        match self {
            Self::Single(ip) => &ip.instance,
            Self::Equivalent(ips) => &ips.instance,
        }
    }

    /// All ports represented by this reference.
    #[must_use]
    pub fn ports(&self) -> Vec<&str> {
        match self {
            Self::Single(ip) => vec![ip.port.as_str()],
            Self::Equivalent(ips) => ips.ports.iter().map(String::as_str).collect(),
        }
    }
}

impl fmt::Display for InstancePortRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single(ip) => write!(f, "{ip}"),
            Self::Equivalent(ips) => write!(f, "{ips}"),
        }
    }
}

impl FromStr for InstancePortRef {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.contains('{') {
            s.parse::<InstancePorts>().map(Self::Equivalent)
        } else {
            s.parse::<InstancePort>().map(Self::Single)
        }
    }
}

impl Serialize for InstancePortRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for InstancePortRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(D::Error::custom)
    }
}

impl From<InstancePort> for InstancePortRef {
    fn from(ip: InstancePort) -> Self {
        Self::Single(ip)
    }
}

/// The separator for hierarchical instance names (e.g. `mzi_1~splitter`).
pub const HIERARCHY_SEPARATOR: &str = "~";

/// The extracted (or projected) netlist the engine compares.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ExtractedNetlist {
    /// Instances: `instance_name` -> `component_name`.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub instances: IndexMap<String, String>,
    /// Pairwise connections between instance ports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nets: Vec<Net>,
    /// Top-level ports: `port_name` -> `instance_port`.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub ports: IndexMap<String, InstancePort>,
}

/// The schematic to run LVS against: the comparison netlist, the placements
/// used to align instance names with the layout, and the child cells whose
/// layout should be expanded (the flattened hierarchy's circuit instances).
#[derive(Clone, Debug, Default)]
pub struct Schematic {
    /// The comparison netlist.
    pub netlist: ExtractedNetlist,
    /// Instance schematic placements, in microns, keyed by instance name.
    pub placements: SchematicPlacements,
    /// Layout cell names to expand during extraction.
    pub cells_to_expand: HashSet<String>,
}

/// A `(layer, datatype)` pair.
pub type Layer = (i32, i32);

/// Port position and width, for geometric markers.
#[derive(Debug, Clone, Copy)]
pub struct PortInfo {
    /// X, in microns.
    pub x: f64,
    /// Y, in microns.
    pub y: f64,
    /// Port width, in microns, if known.
    pub width: Option<f64>,
}

/// Port positions in microns, keyed by [`InstancePort`].
pub type PortPositions = HashMap<InstancePort, PortInfo>;

/// Schematic placements for error markers on missing instances.
/// Key: instance name; value: `(x, y)` in microns.
pub type SchematicPlacements = HashMap<String, (f64, f64)>;

/// Component name -> its port names, from GDS cell metadata.
pub type ComponentPorts = HashMap<String, Vec<String>>;

/// A geometric short between two chains, with the overlap polygons.
///
/// The netlist-side result of short detection; the LVS module converts these
/// into comparison short errors.
#[derive(Debug, Clone)]
pub struct ShortOverlap {
    /// The first chain identifier.
    pub chain1: String,
    /// The second chain identifier.
    pub chain2: String,
    /// Overlap polygons (exterior rings, `(x, y)` in microns).
    pub overlap_polygons: Vec<Vec<(f64, f64)>>,
    /// Reference-instance port endpoints of chain1.
    pub chain1_ports: Vec<InstancePort>,
    /// Reference-instance port endpoints of chain2.
    pub chain2_ports: Vec<InstancePort>,
    /// Bridge chains that transitively connect chain1 and chain2.
    pub through_chains: Vec<String>,
}

/// Simplify a layout cell name the way extraction does: strip a gdsfactory10 store key
/// (`<qualified>$<16 hex>`) or a content address (`<name>@<16 hex>`), then a
/// `_gdsfactory` tail, and after that everything from the first `_Uppercase`
/// parameter suffix (e.g. `straight_W100_L200` -> `straight`).
#[must_use]
pub fn simplify_cell_name(full_name: &str) -> String {
    // A store key or content address is a hash, not part of a name. Without
    // this a layout instance reads as `<qualified>$<key>_<x>_<y>` while the
    // recorded circuit names the same instance `<leaf>_<x>_<y>`, and a host's
    // LVS — which pairs the two by component and position — never matches them.
    let full_name = strip_hash_suffix(full_name);
    let name = match full_name.find("_gdsfactory") {
        Some(idx) => &full_name[..idx],
        None => full_name,
    };

    let bytes = name.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        if bytes[i] == b'_' && bytes[i + 1].is_ascii_uppercase() {
            return name[..i].to_string();
        }
    }

    name.to_string()
}

/// Strip a `<...>$<16 hex>` store key or a `<...>@<16 hex>` content address,
/// leaving the name it belongs to.
#[must_use]
fn strip_hash_suffix(name: &str) -> &str {
    for separator in ['$', '@'] {
        if let Some((head, tail)) = name.rsplit_once(separator) {
            if tail.len() == 16 && tail.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return head;
            }
        }
    }
    name
}

/// Count the unique ports per instance by examining the nets and top-level
/// ports, without GDS metadata.
#[must_use]
pub fn count_ports_from_nets(netlist: &ExtractedNetlist) -> HashMap<String, HashSet<String>> {
    let mut ports: HashMap<String, HashSet<String>> = HashMap::new();
    for net in &netlist.nets {
        ports
            .entry(net.p1.instance.clone())
            .or_default()
            .insert(net.p1.port.clone());
        ports
            .entry(net.p2.instance.clone())
            .or_default()
            .insert(net.p2.port.clone());
    }
    for instance_port in netlist.ports.values() {
        ports
            .entry(instance_port.instance.clone())
            .or_default()
            .insert(instance_port.port.clone());
    }
    ports
}

/// The port count per instance: from `component_ports` metadata when the
/// component is known, else inferred from connectivity.
#[must_use]
pub fn count_instance_ports(
    netlist: &ExtractedNetlist,
    component_ports: &ComponentPorts,
) -> HashMap<String, usize> {
    let mut result: HashMap<String, usize> = HashMap::new();
    for (instance, component) in &netlist.instances {
        if let Some(ports) = component_ports.get(component) {
            result.insert(instance.clone(), ports.len());
        }
    }
    for (instance, ports) in count_ports_from_nets(netlist) {
        result.entry(instance).or_insert(ports.len());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_ports_round_trip_and_format() {
        let ip: InstancePort = "mmi,o1".parse().unwrap();
        assert_eq!(ip, InstancePort::new("mmi", "o1"));
        assert_eq!(ip.to_string(), "mmi,o1");

        let group: InstancePortRef = "pad,{e1,e2,e3}".parse().unwrap();
        assert_eq!(group.instance(), "pad");
        assert_eq!(group.ports(), vec!["e1", "e2", "e3"]);
        assert_eq!(group.to_string(), "pad,{e1,e2,e3}");

        let single = InstancePortRef::from_group("a", vec!["o1".to_owned()]);
        assert_eq!(
            single,
            InstancePortRef::Single(InstancePort::new("a", "o1"))
        );
    }

    #[test]
    fn cell_names_simplify_like_extraction() {
        assert_eq!(
            simplify_cell_name("straight_gdsfactorypcomponentsp_W100_L200"),
            "straight"
        );
        assert_eq!(simplify_cell_name("coupler_Ga38f_L12"), "coupler");
        assert_eq!(simplify_cell_name("straight$abcd"), "straight$abcd");
    }

    #[test]
    fn port_counts_come_from_metadata_then_nets() {
        let mut netlist = ExtractedNetlist::default();
        netlist.instances.insert("a".into(), "straight".into());
        netlist.instances.insert("b".into(), "mmi".into());
        netlist.nets.push(Net {
            p1: InstancePort::new("a", "o1"),
            p2: InstancePort::new("b", "o1"),
        });
        netlist.nets.push(Net {
            p1: InstancePort::new("a", "o2"),
            p2: InstancePort::new("b", "o2"),
        });
        let mut metadata = ComponentPorts::new();
        metadata.insert("straight".into(), vec!["o1".into(), "o2".into()]);
        let counts = count_instance_ports(&netlist, &metadata);
        assert_eq!(counts["a"], 2);
        // `mmi` has no metadata, so its count is inferred from the nets.
        assert_eq!(counts["b"], 2);
    }
}
