//! A project's process: the tech a build resolves names in.
//!
//! A **process** is the non-factory tech a build resolves *names* in — the layer
//! map (which owns the names), the layer stack, the layer views, the constants,
//! the materials and the routing strategies. A project may declare several (one
//! per flavor); each is stored, derived, as a content-addressed typed entry, and
//! a [`ContextRecord`] binds a name to the fingerprints it resolves from.
//!

use std::collections::BTreeMap;

use crate::tech::{LayerMap, LayerStack, LayerViews, Material};

/// One structure kind a process is made of.
///
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, serde::Serialize, serde::Deserialize,
)]
pub enum ProcessKind {
    /// The layer map, the only place a name is defined.
    ///
    LayerMap,
    /// The layer stack.
    LayerStack,
    /// The layer views.
    LayerViews,
    /// The PDK constants.
    Constants,
    /// The materials index.
    Materials,
    /// The routing strategies.
    RoutingStrategies,
    /// Database grid, connectivity and named port/transition implementations.
    Policy,
    /// Project material cards (distinct from wavelength-dependent indices).
    MaterialLibrary,
}

impl ProcessKind {
    /// Every kind, in a stable order.
    pub const ALL: [ProcessKind; 8] = [
        ProcessKind::LayerMap,
        ProcessKind::LayerStack,
        ProcessKind::LayerViews,
        ProcessKind::Constants,
        ProcessKind::Materials,
        ProcessKind::RoutingStrategies,
        ProcessKind::Policy,
        ProcessKind::MaterialLibrary,
    ];

    /// The kind's stable name, as the store's key and the interchange use it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ProcessKind::LayerMap => "layer_map",
            ProcessKind::LayerStack => "layer_stack",
            ProcessKind::LayerViews => "layer_views",
            ProcessKind::Constants => "constants",
            ProcessKind::Materials => "materials",
            ProcessKind::RoutingStrategies => "routing_strategies",
            ProcessKind::Policy => "policy",
            ProcessKind::MaterialLibrary => "material_library",
        }
    }

    /// The kind named `name`, if it is one.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        ProcessKind::ALL
            .into_iter()
            .find(|kind| kind.as_str() == name)
    }

    /// The kind's stable numeric code, for a store key.
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            ProcessKind::LayerMap => 0,
            ProcessKind::LayerStack => 1,
            ProcessKind::LayerViews => 2,
            ProcessKind::Constants => 3,
            ProcessKind::Materials => 4,
            ProcessKind::RoutingStrategies => 5,
            ProcessKind::Policy => 6,
            ProcessKind::MaterialLibrary => 7,
        }
    }
}

impl std::fmt::Display for ProcessKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A process: a name/prefix bound to the fingerprint of each structure it
/// resolves from.
///
/// It is derived, never authored: the fingerprints are content hashes over the
/// stored entries, so editing a structure produces a new binding while an
/// untouched one keeps its fingerprint.
///
#[derive(Clone, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ContextRecord {
    /// The flavor's name/prefix (`cspdk.si220`), for display and enumeration.
    pub name: String,
    /// The fingerprint of each structure it resolves from, by kind.
    pub entries: BTreeMap<ProcessKind, u64>,
}

impl ContextRecord {
    /// A process named `name` with the given entries.
    #[must_use]
    pub fn new(name: impl Into<String>, entries: BTreeMap<ProcessKind, u64>) -> Self {
        ContextRecord {
            name: name.into(),
            entries,
        }
    }

    /// The fingerprint of one structure.
    #[must_use]
    pub fn fingerprint(&self, kind: ProcessKind) -> Option<u64> {
        self.entries.get(&kind).copied()
    }
}

/// A stored process entry: the **typed** structure for
/// the three modelled kinds, its canonical JSON value otherwise. Its canonical
/// bytes are the entry and their content hash is the fingerprint, so the
/// encoding is one owner and a material's Python `repr` never reaches it.
///
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum ProcessEntry {
    /// The layer map.
    ///
    LayerMap(LayerMap),
    /// The layer stack.
    LayerStack(LayerStack),
    /// The layer views.
    LayerViews(LayerViews),
    /// The materials, by name.
    ///
    Materials(BTreeMap<String, Material>),
    /// A kind gdsfactory10 does not model yet (constants, routing strategies), as its
    /// canonical JSON value.
    Json(serde_json::Value),
}

impl ProcessEntry {
    /// The entry for `kind`, decoded from the interchange JSON the Python
    /// declaration produced; `None` when the kind does not match the JSON.
    #[must_use]
    pub fn from_interchange(kind: ProcessKind, json: &str) -> Option<Self> {
        match kind {
            ProcessKind::LayerMap => {
                let value: serde_json::Value = serde_json::from_str(json).ok()?;
                Some(ProcessEntry::LayerMap(LayerMap::from_interchange(&value)?))
            }
            ProcessKind::LayerStack => {
                Some(ProcessEntry::LayerStack(LayerStack::from_json(json).ok()?))
            }
            ProcessKind::LayerViews => {
                Some(ProcessEntry::LayerViews(LayerViews::from_json(json).ok()?))
            }
            ProcessKind::Materials => {
                Some(ProcessEntry::Materials(serde_json::from_str(json).ok()?))
            }
            _ => Some(ProcessEntry::Json(serde_json::from_str(json).ok()?)),
        }
    }

    /// The entry's canonical bytes: the typed struct's **JSON**, one owner.
    ///
    /// Not `postcard`: these types keep unmodelled fields through
    /// `#[serde(flatten)]`, which a non-self-describing format cannot encode.
    /// JSON is canonical here because the encoding is the Rust struct's fields
    /// (and maps keep order, `preserve_order`), never a Python value.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }

    /// The entry read back from [`ProcessEntry::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        serde_json::from_slice(bytes).ok()
    }
}
