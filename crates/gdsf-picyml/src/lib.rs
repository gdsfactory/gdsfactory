//! `GDSFactory` Netlist
//!
//! Pure Rust representation of `GDSFactory` netlist format.
//! This crate provides data structures for representing circuit netlists
//! with support for instances, connections, routes, nets, and placements.

use std::fmt;
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use gdsf_types::Setting;
use indexmap::IndexMap;
use serde::de::{Error, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A recursive (hierarchical) netlist: maps component names to their sub-netlists.
///
/// The insertion order is preserved by `IndexMap`. When no explicit top cell
/// is provided, the first entry is treated as the top cell.
pub type RecursiveNetlist = IndexMap<String, Netlist>;

/// A file a recursive folder load could not read or parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadFailure {
    /// The file's path.
    pub file: PathBuf,
    /// Why it could not be loaded.
    pub message: String,
}

/// Loads every `*.pic.yml` in `dir` into a [`RecursiveNetlist`], keyed by the
/// file's stem (the name without `.pic.yml`).
///
/// The load is total, like the project scan: a document that cannot be read or
/// parsed is reported in the returned failures, not an error. This mirrors
/// gdsfactory's folder loader (a `dict[str, Netlist]`).
#[must_use]
pub fn load_recursive(dir: impl AsRef<Path>) -> (RecursiveNetlist, Vec<LoadFailure>) {
    let mut netlists = RecursiveNetlist::new();
    let mut failures = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (netlists, failures);
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".pic.yml"))
        })
        .collect();
    files.sort();
    for path in files {
        let key = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".pic.yml"))
            .unwrap_or_default()
            .to_owned();
        match std::fs::read_to_string(&path) {
            Ok(text) => match serde_yaml::from_str::<Netlist>(&text) {
                Ok(netlist) => {
                    netlists.insert(key, netlist);
                }
                Err(error) => failures.push(LoadFailure {
                    file: path,
                    message: error.to_string(),
                }),
            },
            Err(error) => failures.push(LoadFailure {
                file: path,
                message: error.to_string(),
            }),
        }
    }
    (netlists, failures)
}

/// A reference to a port on an instance, e.g. "mmi,o1"
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct InstancePort {
    pub instance: String,
    pub port: String,
}

impl InstancePort {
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
        Ok(Self {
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

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Netlist {
    pub instances: IndexMap<String, Instance>,
    pub connections: IndexMap<InstancePort, InstancePort>,
    pub routes: IndexMap<String, Bundle>,
    pub nets: Vec<Net>,
    pub ports: IndexMap<String, InstancePort>,
    pub placements: IndexMap<String, IndexMap<String, Setting>>,
    #[allow(clippy::pub_underscore_fields, clippy::used_underscore_binding)]
    pub _extra: IndexMap<String, Setting>,
}

/// A component specifier: a factory name, or a nested `{component, settings}`
/// spec (gdsfactory's `ComponentSpec`), as used by `add_fiber_array` and
/// `pack_doe`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ComponentSpec {
    /// A bare factory name, e.g. `mmi1x2`.
    Named(String),
    /// A factory with settings, possibly wrapping another spec.
    Nested {
        component: Box<ComponentSpec>,
        #[serde(default)]
        settings: IndexMap<String, Setting>,
    },
}

impl ComponentSpec {
    /// The factory name at the head of the spec.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            ComponentSpec::Named(name) => name,
            ComponentSpec::Nested { component, .. } => component.name(),
        }
    }
}

impl Default for ComponentSpec {
    fn default() -> Self {
        ComponentSpec::Named(String::new())
    }
}

impl From<&str> for ComponentSpec {
    fn from(name: &str) -> Self {
        ComponentSpec::Named(name.to_owned())
    }
}

impl From<String> for ComponentSpec {
    fn from(name: String) -> Self {
        ComponentSpec::Named(name)
    }
}

impl Serialize for ComponentSpec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            ComponentSpec::Named(name) => serializer.serialize_str(name),
            ComponentSpec::Nested {
                component,
                settings,
            } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("component", component)?;
                if !settings.is_empty() {
                    map.serialize_entry("settings", settings)?;
                }
                map.end()
            }
        }
    }
}

#[derive(Clone, Default, Debug, Serialize, PartialEq)]
pub struct Instance {
    #[serde(default)]
    pub component: ComponentSpec,
    #[serde(default)]
    pub settings: IndexMap<String, Setting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array: Option<Array>,
    #[serde(rename = "virtual", skip_serializing_if = "is_false")]
    pub is_virtual: bool,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq)]
pub struct Bundle {
    #[serde(default)]
    pub links: IndexMap<InstancePort, InstancePort>,
    #[serde(default = "default_routing_strategy")]
    pub routing_strategy: String,
    #[serde(default)]
    pub settings: IndexMap<String, Setting>,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Net {
    #[serde(default)]
    pub p1: InstancePort,
    #[serde(default)]
    pub p2: InstancePort,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Array {
    #[serde(default = "default_rows_cols")]
    pub columns: usize,
    #[serde(default = "default_rows_cols")]
    pub rows: usize,
    #[serde(default)]
    pub column_pitch: f32,
    #[serde(default)]
    pub row_pitch: f32,
}

impl Serialize for Netlist {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut count = 2; // instances + ports always present
        if !self.connections.is_empty() {
            count += 1;
        }
        if !self.routes.is_empty() {
            count += 1;
        }
        if !self.nets.is_empty() {
            count += 1;
        }
        if !self.placements.is_empty() {
            count += 1;
        }
        let mut state = serializer.serialize_map(Some(count + self._extra.len()))?;
        state.serialize_entry("instances", &self.instances)?;
        if !self.connections.is_empty() {
            state.serialize_entry("connections", &self.connections)?;
        }
        if !self.routes.is_empty() {
            state.serialize_entry("routes", &self.routes)?;
        }
        if !self.nets.is_empty() {
            state.serialize_entry("nets", &self.nets)?;
        }
        state.serialize_entry("ports", &self.ports)?;
        if !self.placements.is_empty() {
            state.serialize_entry("placements", &self.placements)?;
        }
        for (k, v) in &self._extra {
            state.serialize_entry(k, v)?;
        }
        state.end()
    }
}

impl<'de> Deserialize<'de> for Netlist {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(NetlistVisitor {})
    }
}

struct NetlistVisitor;

impl<'de> Visitor<'de> for NetlistVisitor {
    type Value = Netlist;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("Could not deserialize netlist")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut netlist = Netlist::default();

        let handled_keys = [
            "instances",
            "connections",
            "routes",
            "nets",
            "ports",
            "placements",
            "_extra",
        ];

        while let Some(key) = map.next_key::<String>()? {
            if handled_keys.iter().any(|k| *k == key) {
                match key.as_str() {
                    "instances" => {
                        netlist.instances = map.next_value()?;
                    }
                    "connections" => {
                        netlist.connections = map.next_value()?;
                    }
                    "routes" => {
                        netlist.routes = map.next_value()?;
                    }
                    "nets" => {
                        netlist.nets = map.next_value()?;
                    }
                    "ports" => {
                        netlist.ports = map.next_value()?;
                    }
                    "placements" => {
                        netlist.placements = map.next_value()?;
                    }
                    _ => {}
                }
            } else {
                netlist._extra.insert(key, map.next_value()?);
            }
        }
        Ok(netlist)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum InstanceRepr {
    Named(String),
    Detailed {
        component: ComponentSpec,
        #[serde(default)]
        settings: IndexMap<String, Setting>,
        #[serde(default)]
        array: Option<Array>,
        #[serde(rename = "virtual", default)]
        is_virtual: bool,
    },
}

impl<'de> Deserialize<'de> for Instance {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match InstanceRepr::deserialize(deserializer)? {
            InstanceRepr::Named(component) => Self {
                component: component.into(),
                ..Self::default()
            },
            InstanceRepr::Detailed {
                component,
                settings,
                array,
                is_virtual,
            } => Self {
                component,
                settings,
                array,
                is_virtual,
            },
        })
    }
}

impl Default for Array {
    fn default() -> Self {
        Self {
            columns: default_rows_cols(),
            rows: default_rows_cols(),
            column_pitch: 0.0,
            row_pitch: 0.0,
        }
    }
}

fn default_rows_cols() -> usize {
    1
}

fn default_routing_strategy() -> String {
    "route_bundle".to_string()
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(v: &bool) -> bool {
    !v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_instance_port_parse() {
        let ip: InstancePort = "mmi,o1".parse().unwrap();
        assert_eq!(ip.instance, "mmi");
        assert_eq!(ip.port, "o1");
    }

    #[test]
    fn test_instance_port_display() {
        let ip = InstancePort::new("mmi", "o1");
        assert_eq!(ip.to_string(), "mmi,o1");
    }

    #[test]
    fn test_instance_port_roundtrip() {
        let ip = InstancePort::new("wg_in", "o2");
        let json = serde_json::to_string(&ip).unwrap();
        assert_eq!(json, "\"wg_in,o2\"");
        let ip2: InstancePort = serde_json::from_str(&json).unwrap();
        assert_eq!(ip, ip2);
    }

    #[test]
    fn test_netlist_yaml_roundtrip() {
        let yaml = r"
instances:
  mmi:
    component: mmi1x2
    settings:
      width_mmi: 2.5
  wg_in:
    component: straight
    settings:
      length: 10

connections:
  wg_in,o2: mmi,o1
  mmi,o2: wg_out1,o1

ports:
  o1: wg_in,o1
  o2: wg_out1,o2

placements:
  mmi:
    x: 0
    y: 0
";
        let netlist: Netlist = serde_yaml::from_str(yaml).unwrap();

        // Check instances
        assert_eq!(netlist.instances.len(), 2);
        assert_eq!(netlist.instances["mmi"].component.name(), "mmi1x2");
        assert_eq!(netlist.instances["wg_in"].component.name(), "straight");

        // Check connections use InstancePort
        assert_eq!(netlist.connections.len(), 2);
        let key = InstancePort::new("wg_in", "o2");
        let val = netlist.connections.get(&key).unwrap();
        assert_eq!(val.instance, "mmi");
        assert_eq!(val.port, "o1");

        // Check ports use InstancePort
        assert_eq!(netlist.ports.len(), 2);
        let port = netlist.ports.get("o1").unwrap();
        assert_eq!(port.instance, "wg_in");
        assert_eq!(port.port, "o1");

        // Roundtrip
        let yaml_out = serde_yaml::to_string(&netlist).unwrap();
        let netlist2: Netlist = serde_yaml::from_str(&yaml_out).unwrap();
        assert_eq!(netlist, netlist2);
    }

    #[test]
    fn test_bundle_links() {
        let yaml = r"
instances:
  mmi1:
    component: mmi1x2
  mmi2:
    component: mmi1x2

routes:
  bundle1:
    links:
      mmi1,o2: mmi2,o1
      mmi1,o3: mmi2,o2
    routing_strategy: route_bundle
";
        let netlist: Netlist = serde_yaml::from_str(yaml).unwrap();

        assert_eq!(netlist.routes.len(), 1);
        let bundle = &netlist.routes["bundle1"];
        assert_eq!(bundle.links.len(), 2);

        let key = InstancePort::new("mmi1", "o2");
        let val = bundle.links.get(&key).unwrap();
        assert_eq!(val.instance, "mmi2");
        assert_eq!(val.port, "o1");
    }
}

#[cfg(test)]
mod typed_instance_tests {
    use super::Instance;

    #[test]
    fn malformed_instance_fields_are_rejected() {
        for text in [
            r#"{"component":"straight","array":{"rows":"bad"}}"#,
            r#"{"component":"straight","virtual":"yes"}"#,
            r#"{"component":"straight","settings":[]}"#,
        ] {
            assert!(serde_json::from_str::<Instance>(text).is_err(), "{text}");
        }
    }
}
