//! Adapters from gdsfactory's `.pic.yml` and kfactory's `Schematic`/`DSchematic`
//! and legacy `.gsch` into gdsfactory10's [`CircuitFile`].
//!
//! PIC YAML and DSchematic have no native schematic placement, so their
//! lowering is deliberately partial and **total**:
//!
//! - **connect-only** — `connections`, `nets` and route links become named
//!   [`ModuleNet`](gdsf_types::ModuleNet)s; no physical routing algorithm is
//!   authored, and a routing *strategy* is reported, not run;
//! - **two facets from one placement** — an explicit placement seeds both the
//!   schematic and the layout facet; a connection derives the schematic
//!   placement by attaching with a gap (the editor draws the wire) and the
//!   layout placement by abutting, from the port anchors an injected
//!   [`Resolver`] supplies. Without anchors the layout stays unplaced;
//! - **total** — a component the resolver does not know, or that cannot be
//!   realized, is kept under the name the document wrote (a dangling
//!   reference), never an error. Only a document that does not *parse* is an
//!   error;
//! - **reported exclusions** — arrays (deferred to their own record), virtual
//!   instances, pins, constraints, relative/anchor placements and routing
//!   strategies are collected in the [`Report`] instead of being silently
//!   dropped.
//!

mod draft;
mod export;
mod gsch;
#[path = "dschematic.rs"]
mod lowering_dschematic;
mod netlist;
mod picyml;
mod python;

pub use export::dschematic;
pub use export::kfnetlist;
pub use export::{circuit_to_netlist, circuit_to_netlist_with, to_pic_yml, ExportReport};
pub use gdsf_gsch as gsch_format;
pub use gsch::{from_gsch, GschConversion, GschReport, GschSchema};
pub use netlist::{
    circuit_netlist, circuit_placements, circuit_schematic, flatten_circuits, layout_schematic,
};
pub use python::to_python;

use std::collections::{BTreeMap, BTreeSet};

use gdsf_types::{CircuitFile, Units};

/// The host's knowledge of a document's components.
///
/// The adapter never realizes anything itself; it calls the resolver the host
/// injects. A pure-Rust or wasm host passes none, and the lowering is then
/// store-free: names are kept as written and no placement is derived. An
/// application or CLI host passes a realizing resolver (which may publish), so the layout
/// facet can abut.
///
pub trait Resolver {
    /// The project definition a written component name refers to, or `None`
    /// when it is unknown (the name is then kept as a dangling reference).
    fn resolve(&self, component: &str) -> Option<String>;

    /// Resolve explicit source profile selectors while lowering, not while drawing.
    fn profile(&self, _selector: &str) -> Option<gdsf_types::Profile> {
        None
    }

    /// The local port anchors of a definition at `params`, in database units:
    /// each port's position and outward angle. Used for the **schematic** facet
    /// (a symbol's anchors are enough). `None` when the resolver has none.
    fn anchors(
        &self,
        definition: &str,
        params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>>;

    /// The local port anchors of a **realized** definition at `params`, in
    /// database units. Used for the **layout** facet, which abuts from real
    /// geometry. The default has none, so the layout
    /// stays unplaced; a host that can realize overrides it.
    ///
    fn realized(
        &self,
        definition: &str,
        params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        let _ = (definition, params);
        None
    }
}

/// A port anchor of a definition, local to the definition's origin, in database
/// units. `angle` is the outward direction in degrees (counter-clockwise,
/// world y up).
#[derive(Clone, Debug, PartialEq)]
pub struct Anchor {
    /// Port name.
    pub port: String,
    /// Local position, database units.
    pub at: [f64; 2],
    /// Outward direction, degrees.
    pub angle: f64,
    /// The port's cross-section, if the resolver knows it.
    pub cross_section: Option<gdsf_types::PortBinding>,
}

/// What a lowering could not carry.
///
/// Exclusions are collected here rather than failing the document, so an
/// imported circuit says what it lost.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Parameters the native typed schema cannot represent, as `instance.parameter`.
    pub invalid_parameters: BTreeSet<String>,
    /// Component names no resolver could resolve.
    pub unknown_components: BTreeSet<String>,
    /// Array instances, reported and skipped (deferred to their own record).
    pub arrays: BTreeSet<String>,
    /// Virtual instances, reported.
    pub virtual_instances: BTreeSet<String>,
    /// Placements that name another instance (a port or bbox anchor), or whose
    /// port-name `mirror` is not carried, reported.
    pub relative_placements: BTreeSet<String>,
    /// Route names whose strategy was not run.
    pub routing_strategies: BTreeSet<String>,
    /// Number of pins dropped.
    pub pins: usize,
    /// Number of constraints dropped.
    pub constraints: usize,
    /// Nets left out because they only touched skipped elements.
    pub skipped_nets: BTreeSet<String>,
    /// Instances with no layout placement.
    pub unplaced: BTreeSet<String>,
    /// Instances a connection names that the document does not declare; the
    /// terminal is dropped rather than left dangling.
    pub unknown_instances: BTreeSet<String>,
}

impl Report {
    /// Whether the lowering carried everything.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.invalid_parameters.is_empty()
            && self.unknown_components.is_empty()
            && self.arrays.is_empty()
            && self.virtual_instances.is_empty()
            && self.relative_placements.is_empty()
            && self.routing_strategies.is_empty()
            && self.pins == 0
            && self.constraints == 0
            && self.skipped_nets.is_empty()
            && self.unplaced.is_empty()
            && self.unknown_instances.is_empty()
    }
}

/// A lowered circuit and what the lowering could not carry.
#[derive(Clone, Debug)]
pub struct Conversion {
    /// The circuit, ready to be written as an ordinary project `.json` file.
    pub circuit: CircuitFile,
    /// The reported exclusions.
    pub report: Report,
}

/// Lowers a gdsfactory `.pic.yml` netlist into a circuit.
#[must_use]
pub fn from_picyml(
    netlist: &gdsf_picyml::Netlist,
    resolver: Option<&dyn Resolver>,
    units: Units,
) -> Conversion {
    picyml::lower(netlist, resolver, units.dbu_per_um()).finish(resolver)
}

/// Lowers a kfactory `Schematic`/`DSchematic` into a circuit.
#[must_use]
pub fn from_dschematic(
    schematic: &gdsf_dschematic::Schematic,
    resolver: Option<&dyn Resolver>,
    units: Units,
) -> Conversion {
    lowering_dschematic::lower(schematic, resolver, units.dbu_per_um()).finish(resolver)
}

/// The resolved definitions and parameters a gdsfactory netlist places, so a
/// host can **realize and publish** them before lowering. Arrays are skipped, like the lowering does.
///
#[must_use]
pub fn picyml_realizations(
    netlist: &gdsf_picyml::Netlist,
    resolver: &dyn Resolver,
) -> Vec<(String, BTreeMap<String, gdsf_types::ParamValue>)> {
    let mut out = Vec::new();
    for instance in netlist.instances.values() {
        if instance.array.is_some() {
            continue;
        }
        let (component, settings) = picyml::instance_spec(instance);
        let (params, invalid) = parameters(&settings);
        if !invalid.is_empty() {
            continue;
        }
        let definition = resolver.resolve(&component).unwrap_or(component);
        out.push((definition, params));
    }
    out
}

/// The resolved definitions and parameters a kfactory schematic places, for a
/// host that realizes and publishes them.
#[must_use]
pub fn dschematic_realizations(
    schematic: &gdsf_dschematic::Schematic,
    resolver: &dyn Resolver,
) -> Vec<(String, BTreeMap<String, gdsf_types::ParamValue>)> {
    let mut out = Vec::new();
    for instance in schematic.instances.values() {
        if instance.array.is_some() {
            continue;
        }
        let definition = resolver
            .resolve(&instance.component)
            .unwrap_or_else(|| instance.component.clone());
        let (params, invalid) = parameters(&instance.settings);
        if !invalid.is_empty() {
            continue;
        }
        out.push((definition, params));
    }
    out
}

/// Decode external settings through the native serde parameter codec. Invalid
/// values are returned to the importer for its exclusion report.
fn parameters<'a>(
    settings: impl IntoIterator<Item = (&'a String, &'a gdsf_types::Setting)>,
) -> (BTreeMap<String, gdsf_types::ParamValue>, BTreeSet<String>) {
    let mut params = BTreeMap::new();
    let mut invalid = BTreeSet::new();
    for (name, value) in settings {
        match serde_json::to_string(value)
            .and_then(|text| serde_json::from_str::<gdsf_types::CircuitParam>(&text))
        {
            Ok(value) => {
                params.insert(name.clone(), value.0);
            }
            Err(_) => {
                invalid.insert(name.clone());
            }
        }
    }
    (params, invalid)
}
