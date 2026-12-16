//! The format-independent circuit schema and its JSON file I/O helpers.
//!
//! A circuit is the schematic projection of a definition — an interface, the
//! instances it places, and the nets between them, plus the schematic positions
//! — stored as a plain JSON file in the project. The file is authoritative; the
//! store caches only its schema ([`DefinitionMeta`](crate::DefinitionMeta)).
//!
//! In the on-disk form, an instance refers to its definition by **qualified
//! name** (`components.mmi`), not by [`DefinitionId`], so the file is readable
//! and moves with a rename.
//! [`CircuitFile::from_module`] takes a resolver because a [`Module`] keeps only
//! the id; [`CircuitFile::to_module`] derives the id back with
//! [`definition_id`].
//!
//! Each instance owns its physical and schematic presentation. [`NoSchematic`]
//! serializes logical/physical data without schematic fields.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::bus::{bus_nets, check_bus_nets, wires};
use crate::definition::{
    definition_id, DefinitionId, Interface, ParamValue, Params, PortSpec, Reference,
};
use crate::schematic::{
    FacetTextOffsets, Instance, LayoutFacet, Module, ModuleBody, ModuleNet, Placement,
    RelativePlacement, SchematicFacet, Terminal,
};

thread_local! {
    static OMIT_SCHEMATIC: Cell<bool> = const { Cell::new(false) };
}

/// Serializes its inner value without schematic presentation.
/// Nested serialization and returned errors restore the previous thread-local flag.
pub struct NoSchematic<T>(pub T);

impl<T: Serialize> Serialize for NoSchematic<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let previous = OMIT_SCHEMATIC.replace(true);
        let result = self.0.serialize(serializer);
        OMIT_SCHEMATIC.set(previous);
        result
    }
}

pub(crate) fn omit_schematic<T>(_: &T) -> bool {
    OMIT_SCHEMATIC.get()
}

fn skip_schematic<T>(value: &Option<T>) -> bool {
    OMIT_SCHEMATIC.get() || value.is_none()
}

/// Presentation owned by one instance, rather than joined by instance name.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitInstanceSchematic {
    #[serde(
        default,
        skip_serializing_if = "crate::schematic::TextOffsets::is_empty"
    )]
    pub text_offsets: crate::schematic::TextOffsets,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<Placement>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headline: Option<String>,
}

#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitPortSchematic {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<crate::PortPlacement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_offset: Option<[f64; 2]>,
}

/// An external port and its optional schematic and layout presentations.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitPort {
    pub name: String,
    #[serde(with = "cross_section_serde")]
    pub cross_section: crate::PortBinding,
    #[serde(flatten, with = "TerminalWire")]
    pub attributes: crate::TerminalAttributes,
    #[serde(default, skip_serializing_if = "skip_schematic")]
    pub schematic: Option<CircuitPortSchematic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<crate::LayoutPortPlacement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout_text_offset: Option<[f64; 2]>,
}

impl From<PortSpec> for CircuitPort {
    fn from(port: PortSpec) -> Self {
        Self {
            name: port.name,
            cross_section: port.cross_section,
            attributes: port.attributes,
            schematic: (port.placement.is_some() || port.text_offset.is_some()).then_some(
                CircuitPortSchematic {
                    placement: port.placement,
                    text_offset: port.text_offset,
                },
            ),
            layout: port.layout,
            layout_text_offset: port.layout_text_offset,
        }
    }
}

fn skip_circuit_schematic(value: &SchematicFacet) -> bool {
    OMIT_SCHEMATIC.get() || value.is_empty()
}

/// The value of the `gdsf` marker field that identifies a circuit file.
pub const CIRCUIT_MARKER: &str = "circuit";

/// Errors from reading or writing a circuit file.
#[derive(Debug, thiserror::Error)]
pub enum CircuitError {
    /// The JSON could not be parsed, or did not match the schema.
    #[error("parsing circuit: {0}")]
    Parse(String),
    /// The file could not be read.
    #[error("reading circuit: {0}")]
    Io(String),
    /// The `gdsf` marker field is missing or has the wrong value.
    #[error("not a circuit file (expected \"gdsf\": \"{CIRCUIT_MARKER}\")")]
    NotACircuit,
    /// An instance names a definition the resolver does not know.
    #[error("unknown definition {0:?}")]
    UnknownDefinition(String),
}

/// A repair [`CircuitFile::parse_repairing`] applied to a circuit that is
/// otherwise readable: a presentation entry named something the file no longer
/// carries — a graph its net, a text offset its net or note, or a route group a
/// vanished wire net — so the stale entry was dropped.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CircuitRepair {
    /// The facet the dropped entry lived in: `"schematic"` or `"layout"`.
    pub facet: &'static str,
    /// What was dropped: `"graph"`, `"net text offset"`, `"note text offset"`,
    /// or `"route group net"`.
    pub what: &'static str,
    /// The key or member name that was dropped.
    pub key: String,
}

/// A circuit file: the interface, instances and nets of a module, with
/// definitions named rather than identified.
///
/// Coordinates (port placements and instance placements) are part of the file,
/// so opening a circuit reproduces its drawing.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitFile {
    /// The circuit component's symbol: a bundled name or package-relative SVG.
    #[serde(default, skip_serializing_if = "skip_schematic")]
    pub symbol: Option<String>,
    /// The marker field that identifies this file as a circuit.
    #[serde(default)]
    pub gdsf: String,
    #[serde(deserialize_with = "schema_version")]
    pub schema_version: u32,
    /// The module's interface ports, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interface: Vec<CircuitPort>,
    /// The interface pins: named groups of ports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<crate::definition::Pin>,
    /// The placed instances, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<CircuitInstance>,
    /// The nets, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nets: Vec<ModuleNet>,
    /// Circuit-wide schematic wiring, notes and remaining text offsets.
    #[serde(default, skip_serializing_if = "skip_circuit_schematic")]
    pub schematic: SchematicFacet,
    /// Net routing, route groups and remaining physical text offsets.
    /// Instance placements live on the instances themselves.
    #[serde(
        default,
        skip_serializing_if = "LayoutFacet::is_empty",
        with = "layout_serde"
    )]
    pub layout: LayoutFacet,
    /// The factory and **concrete** parameters this circuit was derived from, if
    /// any.
    /// Metadata only: a derived circuit stays editable, and re-running the
    /// factory is the check. A parameterless cell that realizes a hand-authored
    /// circuit names that circuit here instead.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "derived_from_serde"
    )]
    pub derived_from: Option<Reference>,
}

/// One component entry owns its parameters and both placements.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitInstance {
    /// Instance name, unique within the circuit.
    pub name: String,
    /// The definition instantiated, as a qualified name.
    pub definition: String,
    /// Parameter values, as plain JSON (not the tagged [`ParamValue`] form).
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "params_serde"
    )]
    pub params: BTreeMap<String, ParamValue>,
    /// The instance's **array reference**, if it is one: the
    /// repetition a `.pic.yml` `array:` block carries, as gdsfactory's netlist
    /// writes it (`columns`, `rows` and the pitches, in microns). A repeated
    /// reference with **no wrapper cell** — not an array pcell. A `1x1`
    /// reference is not an array, so the file omits the field and a reader
    /// defaults it.
    ///
    #[serde(default, skip_serializing_if = "crate::schematic::Array::is_single")]
    pub array: crate::schematic::Array,
    /// Whether the instance is **virtual**: part of the connectivity but not
    /// placed or drawn (the all-angle case). gdsfactory's
    /// `virtual: True`.
    ///
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub virtual_: bool,
    /// Absolute physical placement, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<Placement>,
    #[serde(
        default,
        skip_serializing_if = "crate::schematic::TextOffsets::is_empty"
    )]
    pub layout_text_offsets: crate::schematic::TextOffsets,
    /// Physical placement constraints, when authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative: Option<RelativePlacement>,
    /// Schematic-only data may be absent on input or omitted during serialization.
    #[serde(default, skip_serializing_if = "skip_schematic")]
    pub schematic: Option<CircuitInstanceSchematic>,
}

impl CircuitFile {
    pub fn instance(&self, name: &str) -> Option<&CircuitInstance> {
        self.instances.iter().find(|i| i.name == name)
    }

    pub fn instance_mut(&mut self, name: &str) -> Option<&mut CircuitInstance> {
        self.instances.iter_mut().find(|i| i.name == name)
    }

    pub fn schematic_placements(&self) -> impl Iterator<Item = (&String, &Placement)> {
        self.instances
            .iter()
            .filter_map(|i| Some((&i.name, i.schematic.as_ref()?.placement.as_ref()?)))
    }

    /// This circuit with every iterated instance (`inv[15:0]`)
    /// replaced by its scalar copies (`inv[15]` … `inv[0]`), each with the
    /// parent's definition, parameters and placements. Nets are unchanged:
    /// [`bus_nets`] names the copies when it expands them, so a per-wire
    /// consumer walks these instances beside those nets.
    #[must_use]
    pub fn with_iterated_copies(&self) -> CircuitFile {
        let mut circuit = self.clone();
        circuit.instances = self
            .instances
            .iter()
            .flat_map(|instance| {
                crate::bus::instance_copies(&instance.name)
                    .into_iter()
                    .map(move |name| CircuitInstance {
                        name,
                        ..instance.clone()
                    })
            })
            .collect();
        circuit
    }

    pub fn layout_placements(&self) -> impl Iterator<Item = (&String, &Placement)> {
        self.instances
            .iter()
            .filter_map(|i| Some((&i.name, i.layout.as_ref()?)))
    }

    /// An empty circuit.
    #[must_use]
    pub fn empty() -> Self {
        CircuitFile {
            symbol: None,
            gdsf: CIRCUIT_MARKER.to_owned(),
            schema_version: 1,
            interface: Vec::new(),
            pins: Vec::new(),
            instances: Vec::new(),
            nets: Vec::new(),
            schematic: SchematicFacet::default(),
            layout: LayoutFacet::default(),
            derived_from: None,
        }
    }

    /// Parses a circuit from JSON text, rejecting anything without the marker,
    /// duplicate or dangling names, invalid buses/taps, or stale presentation.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::Parse`] for malformed JSON or schema/integrity
    /// violations, or [`CircuitError::NotACircuit`] when the marker is absent
    /// or wrong.
    pub fn parse(text: &str) -> Result<Self, CircuitError> {
        Self::check_header(text)?;
        let file: CircuitFile =
            serde_json::from_str(text).map_err(|error| CircuitError::Parse(error.to_string()))?;
        file.validate()?;
        Ok(file)
    }

    /// Check the same integrity rules as [`Self::parse`] on an in-memory circuit.
    ///
    /// # Errors
    ///
    /// Returns an error for a wrong marker, duplicate or dangling names, invalid
    /// buses/taps, or stale presentation.
    pub fn validate(&self) -> Result<(), CircuitError> {
        self.check_marker()?;
        self.validate_names()?;
        if let Some(stale) = self.stale_presentation().first() {
            return Err(CircuitError::Parse(format!(
                "{} {} {:?} names nothing in the circuit",
                stale.facet, stale.what, stale.key
            )));
        }
        self.validate_wiring()
    }

    /// Parses a circuit, dropping any stale circuit-wide presentation entry
    /// (orphan facet graph, stale net/note text offset, or vanished route-group
    /// member) and reporting each drop. Everything else [`Self::parse`] rejects
    /// is still rejected.
    ///
    /// A facet graph, label offset or route-group member is presentation; one that outlives its subject is recoverable,
    /// so a reader heals it instead of refusing the whole circuit. Logical
    /// integrity rules (duplicate/dangling names, bus widths, taps) are never
    /// repaired.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::Parse`] for malformed JSON or any non-repairable
    /// integrity error, or [`CircuitError::NotACircuit`] when the marker is
    /// absent or wrong.
    pub fn parse_repairing(text: &str) -> Result<(Self, Vec<CircuitRepair>), CircuitError> {
        Self::check_header(text)?;
        let mut file: CircuitFile =
            serde_json::from_str(text).map_err(|error| CircuitError::Parse(error.to_string()))?;
        file.check_marker()?;
        file.validate_names()?;
        let repairs = file.drop_stale();
        file.validate_wiring()?;
        Ok((file, repairs))
    }

    /// Lists every stale circuit-wide presentation entry naming a net, note
    /// or flag terminal the file does not carry.
    fn stale_presentation(&self) -> Vec<CircuitRepair> {
        let written_nets: HashSet<&str> = self.nets.iter().map(|n| n.name.as_str()).collect();
        let expanded = bus_nets(&self.nets);
        let wire_nets: HashSet<&str> = expanded.iter().map(|n| n.name.as_str()).collect();
        let notes: HashSet<&str> = self.schematic.notes.iter().map(|n| n.id.as_str()).collect();
        let mut stale = Vec::new();
        let mut collect_unknown = |facet: &'static str,
                                   what: &'static str,
                                   keys: &mut dyn Iterator<Item = &String>,
                                   known: &HashSet<&str>| {
            for key in keys {
                if !known.contains(key.as_str()) {
                    stale.push(CircuitRepair {
                        facet,
                        what,
                        key: key.clone(),
                    });
                }
            }
        };
        collect_unknown(
            "schematic",
            "graph",
            &mut self.schematic.networks.keys(),
            &written_nets,
        );
        collect_unknown(
            "schematic",
            "net text offset",
            &mut self.schematic.text_offsets.nets.keys(),
            &written_nets,
        );
        collect_unknown(
            "schematic",
            "note text offset",
            &mut self.schematic.text_offsets.notes.keys(),
            &notes,
        );
        collect_unknown(
            "layout",
            "graph",
            &mut self.layout.networks.keys(),
            &wire_nets,
        );
        collect_unknown(
            "layout",
            "net text offset",
            &mut self.layout.text_offsets.nets.keys(),
            &wire_nets,
        );
        collect_unknown(
            "layout",
            "note text offset",
            &mut self.layout.text_offsets.notes.keys(),
            &notes,
        );
        for (name, flags) in &self.schematic.flags {
            let Some(net) = self.nets.iter().find(|net| &net.name == name) else {
                stale.push(CircuitRepair {
                    facet: "schematic",
                    what: "flag",
                    key: name.clone(),
                });
                continue;
            };
            let has_stale_port = flags.iter().any(|flag| match &flag.anchor {
                crate::FlagAnchor::Port(terminal) => {
                    !(matches!(
                        terminal,
                        crate::Terminal::Port { .. } | crate::Terminal::Interface(_)
                    ) && net.terminals.contains(terminal))
                }
                crate::FlagAnchor::Point(_) => false,
            });
            if has_stale_port {
                stale.push(CircuitRepair {
                    facet: "schematic",
                    what: "flag",
                    key: name.clone(),
                });
            }
        }
        for group in &self.layout.route_groups {
            for member in &group.nets {
                if !wire_nets.contains(member.as_str()) {
                    stale.push(CircuitRepair {
                        facet: "layout",
                        what: "route group net",
                        key: format!("{}:{member}", group.name),
                    });
                }
            }
        }
        stale
    }

    /// Drops each stale presentation entry and reports it.
    fn drop_stale(&mut self) -> Vec<CircuitRepair> {
        let stale = self.stale_presentation();
        if stale.is_empty() {
            return stale;
        }
        let expanded = bus_nets(&self.nets);
        let wire_nets: HashSet<&str> = expanded.iter().map(|n| n.name.as_str()).collect();
        let mut drop_route_group_members = false;
        let mut heal_flags = false;
        for entry in &stale {
            let key = &entry.key;
            match (entry.facet, entry.what) {
                ("schematic", "graph") => {
                    self.schematic.networks.remove(key);
                }
                ("schematic", "flag") => {
                    heal_flags = true;
                }
                ("schematic", "net text offset") => {
                    self.schematic.text_offsets.nets.remove(key);
                }
                ("schematic", "note text offset") => {
                    self.schematic.text_offsets.notes.remove(key);
                }
                ("layout", "graph") => {
                    self.layout.networks.remove(key);
                }
                ("layout", "net text offset") => {
                    self.layout.text_offsets.nets.remove(key);
                }
                ("layout", "note text offset") => {
                    self.layout.text_offsets.notes.remove(key);
                }
                ("layout", "route group net") => {
                    drop_route_group_members = true;
                }
                _ => unreachable!("stale_presentation reports only the entries above"),
            }
        }
        if heal_flags {
            let mut emptied = Vec::new();
            for (name, flags) in &mut self.schematic.flags {
                let Some(net) = self.nets.iter().find(|net| &net.name == name) else {
                    emptied.push(name.clone());
                    continue;
                };
                flags.retain(|flag| match &flag.anchor {
                    crate::FlagAnchor::Port(terminal) => {
                        matches!(
                            terminal,
                            crate::Terminal::Port { .. } | crate::Terminal::Interface(_)
                        ) && net.terminals.contains(terminal)
                    }
                    crate::FlagAnchor::Point(_) => true,
                });
                if flags.is_empty() {
                    emptied.push(name.clone());
                }
            }
            for net in emptied {
                self.schematic.flags.remove(&net);
            }
        }
        if drop_route_group_members {
            self.layout.route_groups.retain_mut(|group| {
                group
                    .nets
                    .retain(|member| wire_nets.contains(member.as_str()));
                !group.nets.is_empty()
            });
        }
        stale
    }

    /// Logical integrity rules a reader never repairs: unique instance, net
    /// and interface-port names (including non-overlapping interface bus
    /// wires), declared targets for every pin and terminal, uniform bus widths,
    /// valid acyclic taps, and no unrelated blasted wire-name collisions.
    fn validate_names(&self) -> Result<(), CircuitError> {
        fn unique<'a>(
            what: &str,
            names: impl Iterator<Item = &'a str>,
        ) -> Result<HashSet<&'a str>, CircuitError> {
            let mut seen = HashSet::new();
            for name in names {
                if !seen.insert(name) {
                    return Err(CircuitError::Parse(format!("duplicate {what} {name:?}")));
                }
            }
            Ok(seen)
        }
        let instances = unique("instance", self.instances.iter().map(|i| i.name.as_str()))?;
        // An iterated instance (`inv[15:0]`) reserves its copies'
        // names and is not also an array.
        let mut copies: HashMap<String, &str> = HashMap::new();
        for instance in &self.instances {
            let iterated = crate::bus::is_iterated(&instance.name);
            if iterated && !instance.array.is_single() {
                return Err(CircuitError::Parse(format!(
                    "iterated instance {:?} cannot also be an array",
                    instance.name
                )));
            }
            for copy in crate::bus::instance_copies(&instance.name) {
                if let Some(other) = copies.insert(copy.clone(), instance.name.as_str()) {
                    return Err(CircuitError::Parse(format!(
                        "instance {:?} overlaps instance {other:?} at copy {copy:?}",
                        instance.name
                    )));
                }
            }
        }
        unique(
            "interface port",
            self.interface.iter().map(|p| p.name.as_str()),
        )?;
        unique("net", self.nets.iter().map(|n| n.name.as_str()))?;

        // Every interface port's expanded wires must be disjoint, and pins or
        // terminals may address whole buses, sub-ranges or single wires of them.
        let mut interface_wires: HashSet<String> = HashSet::new();
        for port in &self.interface {
            for wire in wires(&port.name) {
                if !interface_wires.insert(wire.clone()) {
                    return Err(CircuitError::Parse(format!(
                        "interface port {:?} overlaps wire {wire:?}",
                        port.name
                    )));
                }
            }
        }
        let declared_interface = |name: &str| {
            wires(name)
                .iter()
                .all(|wire| interface_wires.contains(wire))
        };
        for pin in &self.pins {
            if let Some(port) = pin.ports.iter().find(|port| !declared_interface(port)) {
                return Err(CircuitError::Parse(format!(
                    "pin {:?} names unknown interface port {port:?}",
                    pin.name
                )));
            }
        }
        check_bus_nets(&self.nets).map_err(CircuitError::Parse)?;
        for net in &self.nets {
            for terminal in &net.terminals {
                match terminal {
                    Terminal::Interface(name) if !declared_interface(name) => {
                        return Err(CircuitError::Parse(format!(
                            "net {:?} names unknown interface port {name:?}",
                            net.name
                        )));
                    }
                    Terminal::Port { instance, .. }
                        if !instances.contains(instance.as_str())
                            && !instances.contains(array_base(instance)) =>
                    {
                        return Err(CircuitError::Parse(format!(
                            "net {:?} names unknown instance {instance:?}",
                            net.name
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Validate native wiring without generating geometry or changing the file.
    /// Connectivity lives in `nets`; a facet's graph is presentation and may be
    /// absent or partial. Schematic graphs validate against written
    /// nets; layout graphs validate per wire against [`bus_nets`].
    pub fn validate_wiring(&self) -> Result<(), CircuitError> {
        let mut seen_globals = HashSet::new();
        for net in &self.nets {
            let mut global_count = 0usize;
            for terminal in &net.terminals {
                let Terminal::Global(global_name) = terminal else {
                    continue;
                };
                global_count += 1;
                if global_name.is_empty() {
                    return Err(CircuitError::Parse(format!(
                        "net {:?} holds an empty global name",
                        net.name
                    )));
                }
                if crate::is_ground_name(global_name) {
                    return Err(CircuitError::Parse(format!(
                        "global {global_name:?} must be represented as Ground"
                    )));
                }
                if global_count > 1 {
                    return Err(CircuitError::Parse(format!(
                        "net {:?} holds more than one global terminal",
                        net.name
                    )));
                }
                if !seen_globals.insert(global_name.as_str()) {
                    return Err(CircuitError::Parse(format!(
                        "global {global_name:?} is on two nets"
                    )));
                }
                if net.name != *global_name {
                    return Err(CircuitError::Parse(format!(
                        "net {:?} holds global {global_name:?} but is not named after it",
                        net.name
                    )));
                }
            }
        }
        let expanded = bus_nets(&self.nets);
        let written: HashMap<&str, &ModuleNet> = self
            .nets
            .iter()
            .map(|net| (net.name.as_str(), net))
            .collect();
        let wire_map: HashMap<&str, &ModuleNet> = expanded
            .iter()
            .map(|net| (net.name.as_str(), net))
            .collect();
        for (facet, networks, layout) in [
            ("schematic", &self.schematic.networks, false),
            ("layout", &self.layout.networks, true),
        ] {
            let lookup = if layout { &wire_map } else { &written };
            for (name, graph) in networks {
                let net = lookup.get(name.as_str()).copied().ok_or_else(|| {
                    CircuitError::Parse(format!("{facet} graph refers to unknown net {name:?}"))
                })?;
                graph.validate(&net.terminals, layout).map_err(|error| {
                    CircuitError::Parse(format!("{facet} net {name:?}: {error}"))
                })?;
            }
        }
        for (name, flags) in &self.schematic.flags {
            let net = self
                .nets
                .iter()
                .find(|net| &net.name == name)
                .ok_or_else(|| {
                    CircuitError::Parse(format!("schematic flags refer to unknown net {name:?}"))
                })?;
            for flag in flags {
                if let crate::FlagAnchor::Port(terminal) = &flag.anchor {
                    if !matches!(
                        terminal,
                        crate::Terminal::Port { .. } | crate::Terminal::Interface(_)
                    ) {
                        return Err(CircuitError::Parse(format!(
                            "schematic net {name:?} has a flag on a non-port terminal"
                        )));
                    }
                    if !net.terminals.contains(terminal) {
                        return Err(CircuitError::Parse(format!(
                            "schematic net {name:?} has a flag on a terminal not on that net"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `text` parses as a circuit file (marker present and correct).
    #[must_use]
    pub fn is_circuit(text: &str) -> bool {
        Self::parse(text).is_ok()
    }

    /// Whether `text` **claims** to be a circuit file, valid or not: the marker
    /// is present and correct.
    ///
    /// A project contains JSON files that are none of our business, and both
    /// they and a broken circuit fail [`CircuitFile::parse`]. This tells the two
    /// apart, so a caller can report a circuit it could not read instead of
    /// treating it as not being one.
    #[must_use]
    pub fn declares_circuit(text: &str) -> bool {
        // The file may not parse — that is the case this is for — so the field
        // is looked for in the text rather than through the JSON parser: a
        // `"gdsf"` field whose string value is the marker. Anything else (a
        // value that is not a string, a marker inside a comment or a string) is
        // not a claim.
        let quoted = format!("\"{CIRCUIT_MARKER}\"");
        let mut rest = text;
        while let Some(at) = rest.find("\"gdsf\"") {
            rest = &rest[at + "\"gdsf\"".len()..];
            let Some(value) = rest.trim_start().strip_prefix(':') else {
                continue;
            };
            if value.trim_start().starts_with(&quoted) {
                return true;
            }
        }
        false
    }

    /// Reads and parses a circuit file from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::Io`] if the file cannot be read, or the same
    /// errors as [`CircuitFile::parse`].
    pub fn load(path: &std::path::Path) -> Result<Self, CircuitError> {
        let text =
            std::fs::read_to_string(path).map_err(|error| CircuitError::Io(error.to_string()))?;
        Self::parse(&text)
    }

    fn check_header(text: &str) -> Result<(), CircuitError> {
        #[derive(Deserialize)]
        struct Header {
            gdsf: Option<String>,
            schema_version: Option<u32>,
        }
        let header: Header =
            serde_json::from_str(text).map_err(|e| CircuitError::Parse(e.to_string()))?;
        if header.gdsf.as_deref() != Some(CIRCUIT_MARKER) {
            return Err(CircuitError::NotACircuit);
        }
        if header.schema_version != Some(1) {
            return Err(CircuitError::Parse(
                "unsupported circuit schema: expected schema_version 1".into(),
            ));
        }
        Ok(())
    }
    fn check_marker(&self) -> Result<(), CircuitError> {
        if self.schema_version != 1 {
            return Err(CircuitError::Parse("expected schema_version 1".into()));
        }
        if self.gdsf == CIRCUIT_MARKER {
            Ok(())
        } else {
            Err(CircuitError::NotACircuit)
        }
    }

    /// Serializes to pretty JSON with a trailing newline.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::Parse`] if serialization fails (it should not).
    pub fn to_json(&self) -> Result<String, CircuitError> {
        let mut text =
            serde_json::to_string_pretty(self).map_err(|e| CircuitError::Parse(e.to_string()))?;
        text.push('\n');
        Ok(text)
    }

    /// Builds the in-memory module, deriving each instance's [`DefinitionId`]
    /// from its name.
    #[must_use]
    pub fn to_module(&self, name: impl Into<String>) -> Module {
        let instances = self
            .instances
            .iter()
            .map(|instance| Instance {
                name: instance.name.clone(),
                definition: definition_id(&instance.definition),
                params: params_from_typed(&instance.params),
                array: instance.array,
                headline: instance.schematic.as_ref().and_then(|s| s.headline.clone()),
                virtual_: instance.virtual_,
                pinned: instance.schematic.as_ref().is_some_and(|s| s.pinned),
                schematic: instance.schematic.as_ref().and_then(|s| s.placement),
                layout: instance.layout,
                relative: instance.relative.clone(),
                schematic_text_offsets: instance
                    .schematic
                    .as_ref()
                    .map(|s| s.text_offsets.clone())
                    .unwrap_or_default(),
                layout_text_offsets: instance.layout_text_offsets.clone(),
            })
            .collect();
        let ports = self
            .interface
            .iter()
            .map(|port| PortSpec {
                name: port.name.clone(),
                cross_section: port.cross_section.clone(),
                attributes: port.attributes.clone(),
                placement: port.schematic.as_ref().and_then(|s| s.placement),
                text_offset: port.schematic.as_ref().and_then(|s| s.text_offset),
                layout: port.layout,
                layout_text_offset: port.layout_text_offset,
            })
            .collect();
        Module {
            name: name.into(),
            interface: Interface {
                ports,
                pins: self.pins.clone(),
            },
            body: ModuleBody {
                instances,
                nets: self.nets.clone(),
            },
            notes: self.schematic.notes.clone(),
            text_offsets: self.schematic.text_offsets.clone(),
            networks: self.schematic.networks.clone(),
            flags: self.schematic.flags.clone(),
            layout: self.layout.clone(),
        }
    }

    /// Captures a module, naming each instance's definition with `name_of`.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::UnknownDefinition`] when `name_of` cannot name
    /// one of the module's definitions.
    pub fn from_module(
        module: &Module,
        mut name_of: impl FnMut(DefinitionId) -> Option<String>,
    ) -> Result<Self, CircuitError> {
        let mut instances = Vec::with_capacity(module.body.instances.len());
        for instance in &module.body.instances {
            let definition = name_of(instance.definition).ok_or_else(|| {
                CircuitError::UnknownDefinition(format!("{:?}", instance.definition))
            })?;
            instances.push(CircuitInstance {
                virtual_: instance.virtual_,
                schematic: (instance.schematic.is_some()
                    || !instance.schematic_text_offsets.is_empty()
                    || instance.pinned
                    || instance.headline.is_some())
                .then(|| CircuitInstanceSchematic {
                    placement: instance.schematic,
                    pinned: instance.pinned,
                    headline: instance.headline.clone(),
                    text_offsets: instance.schematic_text_offsets.clone(),
                }),
                layout: instance.layout,
                layout_text_offsets: instance.layout_text_offsets.clone(),
                relative: instance.relative.clone(),
                name: instance.name.clone(),
                definition,
                params: params_to_typed(&instance.params),
                array: instance.array,
            });
        }
        let ports = module
            .interface
            .ports
            .iter()
            .cloned()
            .map(CircuitPort::from)
            .collect();
        let layout = module.layout.clone();
        let mut file = CircuitFile {
            symbol: None,
            gdsf: CIRCUIT_MARKER.to_owned(),
            schema_version: 1,
            interface: ports,
            pins: module.interface.pins.clone(),
            instances,
            nets: module.body.nets.clone(),
            schematic: SchematicFacet {
                notes: module.notes.clone(),
                text_offsets: module.text_offsets.clone(),
                networks: module.networks.clone(),
                flags: module.flags.clone(),
            },
            layout,
            derived_from: None,
        };
        // A save never writes bus/tap errors or stale presentation a strict
        // reader would refuse.
        check_bus_nets(&file.nets).map_err(CircuitError::Parse)?;
        file.drop_stale();
        Ok(file)
    }

    /// The circuit file for a recorded circuit:
    /// its module, with each instance's definition named through the stored
    /// map. `derived_from` is the cell's declared override, when it declared
    /// one; the caller sets it from the artifact's provenance otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`CircuitError::UnknownDefinition`] when the stored map cannot
    /// name one of the module's definitions, or [`CircuitError::Parse`] if its
    /// bus nets are invalid.
    pub fn from_recorded(
        recorded: &crate::artifact::RecordedCircuit,
    ) -> Result<Self, CircuitError> {
        let mut circuit =
            CircuitFile::from_module(&recorded.module, |id| recorded.names.get(&id).cloned())?;
        circuit.set_derived_from(recorded.derived_from.clone());
        Ok(circuit)
    }

    /// The factory and concrete parameters this circuit was derived from, if
    /// any.
    #[must_use]
    pub fn derived_from(&self) -> Option<&Reference> {
        self.derived_from.as_ref()
    }

    /// Sets the derivation marker.
    pub fn set_derived_from(&mut self, derived_from: Option<Reference>) {
        self.derived_from = derived_from;
    }
}

/// The instance a terminal's instance name addresses: itself, or for an array
/// element written `instance<column.row>` (kfactory's spelling), the arrayed
/// instance.
#[must_use]
pub fn array_base(name: &str) -> &str {
    name.strip_suffix('>')
        .and_then(|rest| rest.split_once('<'))
        .map_or(name, |(base, _)| base)
}

/// A parameter's format-independent serde representation.
/// The store's ParamValue encoding remains independent of the file encoding.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(from = "ParameterRepr", into = "ParameterRepr")]
pub struct CircuitParam(pub ParamValue);

impl From<CircuitParam> for ParameterRepr {
    fn from(value: CircuitParam) -> Self {
        Self::from(&value.0)
    }
}
impl From<ParameterRepr> for CircuitParam {
    fn from(value: ParameterRepr) -> Self {
        Self(ParamValue::from(value))
    }
}

/// Serde represents parameters as scalars, sequences, maps and tagged references.
#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum ParameterRepr {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Sequence(Vec<ParameterRepr>),
    Reference(ParameterReference),
    Profile(#[serde(with = "cross_section_serde::explicit")] crate::CrossSectionSpec),
    EscapedMap(EscapedParameterMap),
    Map(ParameterMap),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ParameterReference {
    Cell {
        definition: String,
        params: BTreeMap<String, ParameterRepr>,
    },
}

/// Maps containing a discriminator are escaped so even reference-shaped maps
/// retain their identity as dictionaries.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EscapedParameterMap {
    kind: MapKind,
    entries: BTreeMap<String, ParameterRepr>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MapKind {
    Map,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "BTreeMap<String, ParameterRepr>")]
struct ParameterMap(BTreeMap<String, ParameterRepr>);

impl TryFrom<BTreeMap<String, ParameterRepr>> for ParameterMap {
    type Error = &'static str;
    fn try_from(map: BTreeMap<String, ParameterRepr>) -> Result<Self, Self::Error> {
        if matches!(map.get("kind"), Some(ParameterRepr::Str(kind))
            if matches!(kind.as_str(), "cell" | "cross_section" | "literal" | "map"))
        {
            return Err("invalid parameter reference or escaped map");
        }
        Ok(Self(map))
    }
}

impl From<&ParamValue> for ParameterRepr {
    fn from(value: &ParamValue) -> Self {
        match value {
            ParamValue::None => Self::None,
            ParamValue::Bool(v) => Self::Bool(*v),
            ParamValue::Int(v) => Self::Int(*v),
            ParamValue::Float(v) => Self::Float(*v),
            ParamValue::Str(v) => Self::Str(v.clone()),
            ParamValue::Sequence(v) => Self::Sequence(v.iter().map(Self::from).collect()),
            ParamValue::Map(v) => {
                let entries = v.iter().map(|(k, v)| (k.clone(), Self::from(v))).collect();
                if v.contains_key("kind") {
                    Self::EscapedMap(EscapedParameterMap {
                        kind: MapKind::Map,
                        entries,
                    })
                } else {
                    Self::Map(ParameterMap(entries))
                }
            }
            ParamValue::Cell(r) => Self::Reference(ParameterReference::Cell {
                definition: r.definition.clone(),
                params: r
                    .params
                    .iter()
                    .map(|(k, v)| (k.to_owned(), Self::from(v)))
                    .collect(),
            }),
            ParamValue::CrossSection(r) => {
                Self::Profile(crate::CrossSectionSpec::from_reference(r))
            }
        }
    }
}

impl From<ParameterRepr> for ParamValue {
    fn from(value: ParameterRepr) -> Self {
        match value {
            ParameterRepr::None => Self::None,
            ParameterRepr::Bool(v) => Self::Bool(v),
            ParameterRepr::Int(v) => Self::Int(v),
            ParameterRepr::Float(v) => Self::Float(v),
            ParameterRepr::Str(v) => Self::Str(v),
            ParameterRepr::Sequence(v) => Self::Sequence(v.into_iter().map(Self::from).collect()),
            ParameterRepr::EscapedMap(v) => Self::Map(
                v.entries
                    .into_iter()
                    .map(|(k, v)| (k, Self::from(v)))
                    .collect(),
            ),
            ParameterRepr::Map(v) => {
                Self::Map(v.0.into_iter().map(|(k, v)| (k, Self::from(v))).collect())
            }
            ParameterRepr::Reference(ParameterReference::Cell { definition, params }) => {
                Self::Cell(reference_from_typed(definition, params))
            }
            ParameterRepr::Profile(spec) => Self::CrossSection(spec.reference()),
        }
    }
}

fn reference_from_typed(definition: String, params: BTreeMap<String, ParameterRepr>) -> Reference {
    let mut values = Params::new();
    for (k, v) in params {
        values.set(k, ParamValue::from(v));
    }
    Reference::new(definition, values)
}

mod derived_from_serde {
    use super::*;
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DerivedFrom {
        definition: String,
        #[serde(with = "params_serde")]
        params: BTreeMap<String, ParamValue>,
    }
    pub fn serialize<S: serde::Serializer>(r: &Option<Reference>, s: S) -> Result<S::Ok, S::Error> {
        r.as_ref()
            .map(|r| DerivedFrom {
                definition: r.definition.clone(),
                params: params_to_typed(&r.params),
            })
            .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Reference>, D::Error> {
        Ok(Option::<DerivedFrom>::deserialize(d)?
            .map(|r| Reference::new(r.definition, params_from_typed(&r.params))))
    }
}

fn params_to_typed(params: &Params) -> BTreeMap<String, ParamValue> {
    params
        .iter()
        .map(|(name, value)| (name.to_owned(), value.clone()))
        .collect()
}

fn params_from_typed(map: &BTreeMap<String, ParamValue>) -> Params {
    let mut params = Params::new();
    for (name, value) in map {
        params.set(name.clone(), value.clone());
    }
    params
}

mod params_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        params: &BTreeMap<String, ParamValue>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        params
            .iter()
            .map(|(k, v)| (k, ParameterRepr::from(v)))
            .collect::<BTreeMap<_, _>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, ParamValue>, D::Error> {
        Ok(BTreeMap::<String, ParameterRepr>::deserialize(d)?
            .into_iter()
            .map(|(k, v)| (k, ParamValue::from(v)))
            .collect())
    }
}

fn schema_version<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let version = u32::deserialize(d)?;
    if version != 1 {
        return Err(serde::de::Error::custom(
            "expected circuit schema_version 1; reopen older drawings with their original producer",
        ));
    }
    Ok(version)
}

// Keep authored files readable. The enum used inside postcard records must
// not depend on serde's self-describing tagged-enum representation.
#[derive(Serialize, Deserialize)]
#[serde(remote = "crate::TerminalAttributes")]
struct TerminalWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    domain: Option<crate::PortDomain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mirror: Option<bool>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "terminal_info"
    )]
    info: crate::Info,
}

mod terminal_info {
    use super::*;
    use crate::InfoValue as V;
    use serde_json::Value as Json;
    fn encode(v: &V) -> Json {
        match v {
            V::Null => Json::Null,
            V::Bool(x) => (*x).into(),
            V::String(x) => x.clone().into(),
            V::Int(x) => (*x).into(),
            V::Float(x) => (*x).into(),
            V::List(xs) => Json::Array(xs.iter().map(encode).collect()),
            V::Map(xs) => Json::Object(xs.iter().map(|(k, v)| (k.clone(), encode(v))).collect()),
        }
    }
    fn decode(v: Json) -> V {
        match v {
            Json::Null => V::Null,
            Json::Bool(x) => V::Bool(x),
            Json::String(x) => V::String(x),
            Json::Number(n) => n
                .as_i64()
                .map(V::Int)
                .unwrap_or_else(|| V::Float(n.as_f64().expect("finite JSON number"))),
            Json::Array(xs) => V::List(xs.into_iter().map(decode).collect()),
            Json::Object(xs) => V::Map(xs.into_iter().map(|(k, v)| (k, decode(v))).collect()),
        }
    }
    pub fn serialize<S: serde::Serializer>(v: &crate::Info, s: S) -> Result<S::Ok, S::Error> {
        v.iter()
            .map(|(k, v)| (k, encode(v)))
            .collect::<BTreeMap<_, _>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<crate::Info, D::Error> {
        Ok(BTreeMap::<String, Json>::deserialize(d)?
            .into_iter()
            .map(|(k, v)| (k, decode(v)))
            .collect())
    }
}

mod cross_section_serde {
    use crate::CrossSectionSpec as Spec;
    // The same wire representation inside settings, but never inheritance.
    pub(super) mod explicit {
        use super::*;
        pub fn serialize<S: serde::Serializer>(spec: &Spec, s: S) -> Result<S::Ok, S::Error> {
            super::serialize(&PortBinding::Explicit(spec.clone()), s)
        }
        pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Spec, D::Error> {
            match super::deserialize(d)? {
                PortBinding::Explicit(spec) => Ok(spec),
                _ => Err(serde::de::Error::custom("only terminals can inherit")),
            }
        }
    }
    use super::*;
    use crate::{Band, CrossSection, PortBinding, PortDomain, Profile, ProfileOrigin};
    #[derive(Serialize, Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    enum Wire {
        CrossSection {
            definition: String,
            #[serde(default, with = "params_serde")]
            params: BTreeMap<String, ParamValue>,
        },
        Inherit {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            source: Option<Source>,
        },
        Literal {
            dbu_m: f64,
            bands: Vec<(i16, i16, i32, i32)>,
            core_bands: Vec<usize>,
            radius_min: i64,
            domain: PortDomain,
            simplify: Vec<(usize, i64)>,
            #[serde(default)]
            label: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            origin: Option<ProfileOrigin>,
        },
    }
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Source {
        instance: String,
        port: String,
    }
    pub fn serialize<S: serde::Serializer>(r: &PortBinding, s: S) -> Result<S::Ok, S::Error> {
        match r {
            PortBinding::Inherit => Wire::Inherit { source: None },
            PortBinding::InheritFrom { instance, port } => Wire::Inherit {
                source: Some(Source {
                    instance: instance.clone(),
                    port: port.clone(),
                }),
            },
            PortBinding::Explicit(Spec::Factory(r)) => Wire::CrossSection {
                definition: r.definition.clone(),
                params: params_to_typed(&r.params),
            },
            PortBinding::Explicit(Spec::Literal { dbu_m, profile }) => {
                let xs = profile.value();
                Wire::Literal {
                    dbu_m: *dbu_m,
                    bands: xs
                        .bands
                        .iter()
                        .map(|b| (b.layer, b.datatype, b.min, b.max))
                        .collect(),
                    core_bands: xs.core_bands.clone(),
                    radius_min: xs.radius_min,
                    domain: xs.domain,
                    simplify: xs.simplify.clone(),
                    label: profile.label().into(),
                    origin: profile.origin().cloned(),
                }
            }
        }
        .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<PortBinding, D::Error> {
        match Wire::deserialize(d)? {
            Wire::CrossSection { definition, params } => Ok(PortBinding::Explicit(Spec::Factory(
                Reference::new(definition, params_from_typed(&params)),
            ))),
            Wire::Inherit { source: None } => Ok(PortBinding::Inherit),
            Wire::Inherit {
                source: Some(Source { instance, port }),
            } => Ok(PortBinding::InheritFrom { instance, port }),
            Wire::Literal {
                dbu_m,
                bands,
                core_bands,
                radius_min,
                domain,
                simplify,
                label,
                origin,
            } => {
                if !dbu_m.is_finite() || dbu_m <= 0. {
                    return Err(serde::de::Error::custom(
                        "incompatible circuit profile grid",
                    ));
                }
                let xs = CrossSection {
                    name: String::new(),
                    bands: bands
                        .into_iter()
                        .map(|(l, d, a, b)| Band::new(l, d, a, b))
                        .collect(),
                    core_bands,
                    radius_min,
                    domain,
                    simplify,
                };
                let profile = Profile::new(xs, label, origin).map_err(serde::de::Error::custom)?;
                Ok(PortBinding::Explicit(Spec::Literal { dbu_m, profile }))
            }
        }
    }
}

mod layout_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct ReferenceRepr<K: Default> {
        #[serde(default)]
        kind: K,
        definition: String,
        #[serde(default, with = "params_serde")]
        params: BTreeMap<String, ParamValue>,
    }

    #[derive(Default, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub(super) enum MaterializerKind {
        #[default]
        Materializer,
    }

    impl<K: Default> ReferenceRepr<K> {
        pub(super) fn of(reference: &Reference) -> Self {
            Self {
                kind: K::default(),
                definition: reference.definition.clone(),
                params: params_to_typed(&reference.params),
            }
        }

        pub(super) fn to_reference(&self) -> Reference {
            Reference::new(self.definition.clone(), params_from_typed(&self.params))
        }
    }

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct GraphRepr {
        junctions: BTreeMap<String, [i32; 2]>,
        edges: Vec<crate::GraphEdge>,
        materializer: ReferenceRepr<MaterializerKind>,
    }
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FacetRepr {
        #[serde(default)]
        networks: BTreeMap<String, GraphRepr>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        route_groups: Vec<crate::RouteGroup>,
        #[serde(default, skip_serializing_if = "FacetTextOffsets::is_empty")]
        text_offsets: FacetTextOffsets,
    }

    pub fn serialize<S: Serializer>(facet: &LayoutFacet, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error as _;
        let networks = facet
            .networks
            .iter()
            .map(|(name, graph)| {
                let materializer = graph.materializer.as_ref().ok_or_else(|| {
                    S::Error::custom(format!("layout net {name:?} requires a materializer"))
                })?;
                Ok((
                    name.clone(),
                    GraphRepr {
                        junctions: graph.junctions.clone(),
                        edges: graph.edges.clone(),
                        materializer: ReferenceRepr::of(materializer),
                    },
                ))
            })
            .collect::<Result<_, S::Error>>()?;
        FacetRepr {
            networks,
            route_groups: facet.route_groups.clone(),
            text_offsets: facet.text_offsets.clone(),
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LayoutFacet, D::Error> {
        let facet = FacetRepr::deserialize(deserializer)?;
        let networks = facet
            .networks
            .into_iter()
            .map(|(name, graph)| {
                (
                    name,
                    crate::NetGraph {
                        junctions: graph.junctions,
                        edges: graph.edges,
                        materializer: Some(graph.materializer.to_reference()),
                        rippers: Vec::new(),
                    },
                )
            })
            .collect();
        Ok(LayoutFacet {
            networks,
            route_groups: facet.route_groups,
            text_offsets: facet.text_offsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::Reference;
    use crate::schematic::{ModuleBuilder, Note, Placement, Terminal};

    #[test]
    fn schematic_graph_survives_file_and_module_roundtrip() {
        let mut file = CircuitFile::empty();
        file.interface = vec![
            PortSpec::new("a", crate::PortBinding::rectangle(1, 0, 500)).into(),
            PortSpec::new("b", crate::PortBinding::rectangle(1, 0, 500)).into(),
        ];
        let a = Terminal::Interface("a".into());
        let b = Terminal::Interface("b".into());
        file.nets.push(ModuleNet {
            name: "n".into(),
            terminals: vec![a.clone(), b.clone()],
        });
        let mut graph = crate::NetGraph::between(a, b, vec![[20, 30], [50, 30]], None);
        graph
            .split(0, 1, 0.5, &|terminal| match terminal {
                Terminal::Interface(name) if name == "a" => Some(([0, 30], 0.0)),
                _ => Some(([80, 60], 180.0)),
            })
            .unwrap();
        file.schematic.networks.insert("n".into(), graph);
        let text = file.to_json().unwrap();
        let parsed = CircuitFile::parse(&text).unwrap();
        let back = CircuitFile::from_module(&parsed.to_module("top"), |_| None).unwrap();
        assert_eq!(back, file);
    }

    #[test]
    fn a_route_group_survives_the_file_roundtrip() {
        // A route group is layout intent, so it is part of the file and must
        // survive a save and reload.
        //
        let mut file = CircuitFile::empty();
        file.nets = vec![
            ModuleNet {
                name: "n1".into(),
                terminals: vec![],
            },
            ModuleNet {
                name: "n2".into(),
                terminals: vec![],
            },
        ];
        file.layout.route_groups.push(crate::RouteGroup {
            id: "g1".into(),
            name: "bus A".into(),
            nets: vec!["n1".into(), "n2".into()],
            sketch: Some(crate::Sketch {
                id: "g1-hint".into(),
                points: vec![[0, 0], [500, 0]],
                width: 2_000,
            }),
        });
        let text = file.to_json().unwrap();
        let parsed = CircuitFile::parse(&text).unwrap();
        assert_eq!(parsed.layout.route_groups, file.layout.route_groups);
        // The facet is not empty because of the group alone.
        assert!(!parsed.layout.is_empty());
    }

    #[test]
    fn native_schematic_wiring_may_be_absent_or_partial() {
        let module = module();
        let mut file = CircuitFile::from_module(&module, name_of).unwrap();
        assert!(CircuitFile::parse(&file.to_json().unwrap()).is_ok());
        // Connectivity lives in `nets`; a facet's graph may be absent.
        file.schematic.networks.clear();
        assert!(CircuitFile::parse(&file.to_json().unwrap()).is_ok());
        // A graph's own integrity is still checked: it must name a real net.
        file.schematic
            .networks
            .insert("nope".into(), crate::NetGraph::default());
        let error = CircuitFile::parse(&file.to_json().unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("nope"), "{error}");
    }

    #[test]
    fn an_orphan_facet_graph_is_dropped_on_read() {
        let mut file = CircuitFile::empty();
        file.interface = vec![
            PortSpec::new("a", crate::PortBinding::rectangle(1, 0, 500)).into(),
            PortSpec::new("b", crate::PortBinding::rectangle(1, 0, 500)).into(),
        ];
        file.nets.push(ModuleNet {
            name: "n".into(),
            terminals: vec![
                Terminal::Interface("a".into()),
                Terminal::Interface("b".into()),
            ],
        });
        file.layout.networks.insert(
            "gone".into(),
            crate::NetGraph::between(
                Terminal::Interface("a".into()),
                Terminal::Interface("b".into()),
                vec![],
                Some(crate::builtin_materializer_reference()),
            ),
        );
        let text = file.to_json().unwrap();

        // The strict parse still refuses the stale drawing.
        let error = CircuitFile::parse(&text).unwrap_err().to_string();
        assert!(error.contains("gone"), "{error}");

        let (repaired, repairs) = CircuitFile::parse_repairing(&text).unwrap();
        assert!(repaired.layout.networks.is_empty());
        assert_eq!(repairs.len(), 1);
        assert_eq!(repairs[0].facet, "layout");
        assert_eq!(repairs[0].what, "graph");
        assert_eq!(repairs[0].key, "gone");
    }

    #[test]
    fn an_unrouted_layout_remains_unrouted_on_open() {
        let file = CircuitFile::from_module(&module(), name_of).unwrap();
        assert!(CircuitFile::parse(&file.to_json().unwrap())
            .unwrap()
            .layout
            .networks
            .is_empty());
    }

    fn module() -> Module {
        let mut module = ModuleBuilder::new("circuits.mzi")
            .port(PortSpec::new(
                "o1",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .port(PortSpec::new(
                "o2",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .pin(crate::definition::Pin {
                name: "p".to_owned(),
                ports: vec!["o1".to_owned(), "o2".to_owned()],
            })
            .place_at(
                "c1",
                definition_id("components.mmi"),
                Params::new(),
                Placement {
                    origin: [100, 200],
                    strans: None,
                },
            )
            .net(
                "n1",
                vec![
                    Terminal::Interface("o1".to_owned()),
                    Terminal::Port {
                        instance: "c1".to_owned(),
                        port: "o1".to_owned(),
                    },
                ],
            )
            .build();
        module.networks.insert(
            "n1".into(),
            crate::NetGraph::between(
                module.body.nets[0].terminals[0].clone(),
                module.body.nets[0].terminals[1].clone(),
                vec![],
                None,
            ),
        );
        module
    }

    fn name_of(id: DefinitionId) -> Option<String> {
        (id == definition_id("components.mmi")).then(|| "components.mmi".to_owned())
    }

    #[test]
    fn a_module_round_trips_through_a_circuit_file() {
        let module = module();
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        assert_eq!(file.gdsf, CIRCUIT_MARKER);

        let text = file.to_json().unwrap();
        assert!(CircuitFile::is_circuit(&text));

        let reparsed = CircuitFile::parse(&text).unwrap();
        assert_eq!(reparsed, file);

        let back = reparsed.to_module("circuits.mzi");
        assert_eq!(back, module);
        assert_eq!(back.interface.pins.len(), 1);
        assert_eq!(back.interface.pins[0].ports, ["o1", "o2"]);
    }

    #[test]
    fn an_interface_port_flag_direction_round_trips() {
        // The flag direction now lives beside its interface port.
        let mut module = module();
        module.interface.ports[0].placement = Some(crate::definition::PortPlacement {
            position: Some([10, 20]),
            angle: Some(270.0),
            ..Default::default()
        });
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        assert_eq!(
            file.interface[0]
                .schematic
                .as_ref()
                .unwrap()
                .placement
                .unwrap()
                .angle,
            Some(270.0)
        );
        let back = CircuitFile::parse(&file.to_json().unwrap())
            .unwrap()
            .to_module("m");
        assert_eq!(
            back.interface.ports[0].placement.unwrap().angle,
            Some(270.0)
        );
    }

    #[test]
    fn a_pinned_instance_round_trips_through_a_circuit_file() {
        let mut pinned = module();
        pinned.body.instances[0].pinned = true;
        let file = CircuitFile::from_module(&pinned, name_of).unwrap();
        // The pin is in the file, so a save keeps it.
        assert!(file.to_json().unwrap().contains(r#""pinned": true"#));
        let text = file.to_json().unwrap();
        let back = CircuitFile::parse(&text).unwrap().to_module("circuits.mzi");
        assert!(back.body.instances[0].pinned, "the pin survives a reload");
        // An unpinned instance omits the field, so old files are unchanged.
        let plain = CircuitFile::from_module(&module(), name_of).unwrap();
        assert!(!plain.to_json().unwrap().contains("pinned"));
    }

    #[test]
    fn a_plain_reference_omits_its_array() {
        // A 1x1 reference is not an array, so the file leaves the field out.
        let plain = CircuitFile::from_module(&module(), name_of).unwrap();
        assert!(!plain.to_json().unwrap().contains("array"));

        // One that repeats keeps the field and round-trips it.
        let mut arrayed = module();
        arrayed.body.instances[0].array = crate::schematic::Array {
            columns: 3,
            rows: 2,
            column_pitch: 25.0,
            row_pitch: 40.0,
        };
        let file = CircuitFile::from_module(&arrayed, name_of).unwrap();
        assert!(file.to_json().unwrap().contains(r#""columns": 3"#));
        let back = CircuitFile::parse(&file.to_json().unwrap())
            .unwrap()
            .to_module("circuits.mzi");
        assert_eq!(
            back.body.instances[0].array,
            arrayed.body.instances[0].array
        );
        // A file that predates the omission still reads: the field defaults.
        let legacy: CircuitFile = serde_json::from_str(
            r#"{
            "gdsf": "circuit", "schema_version": 1, "instances": [{ "name": "c1", "definition": "components.mmi",
            "array": { "columns": 1, "rows": 1, "column_pitch": 0.0, "row_pitch": 0.0 } }]
        }"#,
        )
        .unwrap();
        assert!(legacy.instances[0].array.is_single());
    }

    #[test]
    fn notes_round_trip_through_a_circuit_file() {
        let mut annotated = module();
        annotated.notes.push(Note {
            id: "note1".to_owned(),
            text: "hello\nworld".to_owned(),
            position: [40, -20],
        });
        let file = CircuitFile::from_module(&annotated, name_of).unwrap();
        assert_eq!(file.schematic.notes[0].id, "note1");
        assert_eq!(file.schematic.notes[0].text, "hello\nworld");

        let text = file.to_json().unwrap();
        let back = CircuitFile::parse(&text).unwrap().to_module("circuits.mzi");
        assert_eq!(back.notes, annotated.notes);

        // A note-free circuit omits the field, so old files are unchanged.
        let empty = CircuitFile::from_module(&module(), name_of).unwrap();
        assert!(!empty.to_json().unwrap().contains("notes"));
    }

    #[test]
    fn derived_from_is_metadata_that_round_trips() {
        let mut file = CircuitFile::from_module(&module(), name_of).unwrap();
        assert!(file.derived_from().is_none());
        file.set_derived_from(Some(Reference::new("components.mmi", Params::new())));
        let text = file.to_json().unwrap();
        let reparsed = CircuitFile::parse(&text).unwrap();
        assert_eq!(
            reparsed.derived_from(),
            Some(&Reference::new("components.mmi", Params::new()))
        );
        assert!(reparsed
            .to_json()
            .unwrap()
            .contains(r#""definition": "components.mmi""#));
    }

    #[test]
    fn params_are_plain_json_values() {
        let mut params = Params::new();
        params.set("width", ParamValue::Int(500));
        params.set("loss", ParamValue::Float(0.5));
        params.set("name", ParamValue::Str("x".to_owned()));
        params.set("flag", ParamValue::Bool(true));
        let module = ModuleBuilder::new("c")
            .place_at(
                "c1",
                definition_id("components.mmi"),
                params,
                Placement {
                    origin: [0, 0],
                    strans: None,
                },
            )
            .build();
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        let text = file.to_json().unwrap();
        assert!(text.contains("\"width\": 500"), "{text}");
        assert!(text.contains("\"loss\": 0.5"), "{text}");
        assert!(text.contains("\"name\": \"x\""), "{text}");
        assert!(text.contains("\"flag\": true"), "{text}");
        // And they come back as the right typed values.
        let back = CircuitFile::parse(&text).unwrap().to_module("c");
        assert_eq!(
            back.body.instances[0].params.get("width"),
            Some(&ParamValue::Int(500))
        );
        assert_eq!(
            back.body.instances[0].params.get("loss"),
            Some(&ParamValue::Float(0.5))
        );
    }

    #[test]
    fn a_plain_json_file_is_not_a_circuit() {
        assert!(!CircuitFile::is_circuit("{}"));
        assert!(matches!(
            CircuitFile::parse("{}"),
            Err(CircuitError::NotACircuit)
        ));
    }

    #[test]
    fn an_unknown_definition_is_reported() {
        let file = CircuitFile::empty();
        let _ = file; // an empty circuit has no instances to resolve
        let module = module();
        let none = |_: DefinitionId| None;
        assert!(matches!(
            CircuitFile::from_module(&module, none),
            Err(CircuitError::UnknownDefinition(_))
        ));
    }

    #[test]
    fn positions_live_on_instances_and_routes_remain_separate() {
        let mut module = module();
        module.instance_mut("c1").unwrap().layout = Some(Placement {
            origin: [10, 20],
            strans: None,
        });
        module.layout.networks.insert(
            "n1".to_owned(),
            crate::NetGraph::between(
                module.body.nets[0].terminals[0].clone(),
                module.body.nets[0].terminals[1].clone(),
                vec![[25, 0]],
                Some(crate::routing::builtin_materializer_reference()),
            ),
        );
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        let text = file.to_json().unwrap();
        let decoded = CircuitFile::parse(&text).unwrap();
        assert_eq!(
            decoded.instances[0]
                .schematic
                .as_ref()
                .unwrap()
                .placement
                .unwrap()
                .origin,
            [100, 200]
        );
        assert_eq!(decoded.instances[0].layout.unwrap().origin, [10, 20]);
        assert_eq!(
            decoded.layout.networks["n1"].edges[0].waypoints,
            vec![[25, 0]]
        );
        assert_eq!(
            decoded.layout.networks["n1"]
                .materializer
                .as_ref()
                .unwrap()
                .definition,
            "gdsf.builtin.polygons"
        );

        let back = CircuitFile::parse(&text).unwrap().to_module("circuits.mzi");
        assert_eq!(back, module);
    }

    #[test]
    fn an_empty_circuit_omits_the_facets() {
        let text = CircuitFile::empty().to_json().unwrap();
        assert!(!text.contains("schematic"), "{text}");
        assert!(!text.contains("layout"), "{text}");
    }

    #[test]
    fn a_circuit_loads_from_a_path() {
        let path = std::env::temp_dir().join(format!("gdsf-circuit-{}.json", std::process::id()));
        let file = CircuitFile::empty();
        std::fs::write(&path, file.to_json().unwrap()).unwrap();
        assert_eq!(CircuitFile::load(&path).unwrap(), file);
        assert!(matches!(
            CircuitFile::load(&path.with_extension("missing")),
            Err(CircuitError::Io(_))
        ));
        let _ = std::fs::remove_file(&path);
    }
    #[test]
    fn old_wire_and_route_schemas_are_refused() {
        for text in [
            r#"{"gdsf":"circuit", "schema_version": 1,"schematic":{"wires":[]}}"#,
            r#"{"gdsf":"circuit", "schema_version": 1,"layout":{"routes":{}}}"#,
        ] {
            assert!(CircuitFile::parse(text).is_err());
        }
    }

    #[test]
    fn malformed_materializer_references_are_not_polygon_fallbacks() {
        for materializer in [
            r#"{"kind":"materializer","params":{}}"#,
            r#"{"kind":"Polygons","extra":"invalid"}"#,
            r#"{"kind":"Polygons"}"#,
            r#"{"kind":"Unknown","extra":[]}"#,
            r#"{"kind":"cell","definition":"test.route","params":{}}"#,
        ] {
            let text = format!(
                r#"{{"gdsf":"circuit", "schema_version": 1,"layout":{{"networks":{{"n":{{"junctions":{{}},"edges":[],"materializer":{materializer}}}}}}}}}"#
            );
            assert!(CircuitFile::parse(&text).is_err(), "{text}");
        }
    }

    #[test]
    fn a_materializer_reference_is_canonical_json() {
        let mut module = module();
        let mut params = Params::new();
        params.set("radius", ParamValue::Int(5000));
        module.layout.networks.insert(
            "n1".to_owned(),
            crate::NetGraph::between(
                Terminal::Interface("o1".to_owned()),
                Terminal::Port {
                    instance: "c1".to_owned(),
                    port: "o1".to_owned(),
                },
                vec![[0, 0]],
                Some(Reference::new("components.optical", params)),
            ),
        );
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        let text = file.to_json().unwrap();
        // The canonical form, never the derived one.
        assert!(!text.contains("\"Int\""), "{text}");
        assert!(text.contains("\"kind\": \"materializer\""), "{text}");
        assert!(text.contains("\"radius\": 5000"), "{text}");

        let back = CircuitFile::parse(&text).unwrap();
        assert_eq!(back, file);
        assert_eq!(
            back.layout.networks["n1"].materializer,
            file.layout.networks["n1"].materializer
        );
    }

    #[test]
    fn placed_interface_port_round_trips_and_survives_no_schematic() {
        let mut module = module();
        module.interface.ports[0].layout =
            Some(crate::LayoutPortPlacement::new([-5000, 1000], 180.0));
        assert_eq!(
            module.interface.ports[0].layout.unwrap().routing_angle(),
            0.0
        );

        let file = CircuitFile::from_module(&module, name_of).unwrap();
        let text = file.to_json().unwrap();
        assert!(text.contains("\"layout\""), "{text}");
        let back = CircuitFile::parse(&text).unwrap();
        assert_eq!(back.interface[0].layout, module.interface.ports[0].layout);
        let restored = back.to_module("top");
        assert_eq!(
            restored.interface.ports[0].layout,
            module.interface.ports[0].layout
        );

        // NoSchematic strips schematic data while preserving physical layout placement.
        let stripped = serde_json::to_string(&NoSchematic(&file)).unwrap();
        let back_stripped = CircuitFile::parse(&stripped).unwrap();
        assert_eq!(
            back_stripped.interface[0].layout,
            module.interface.ports[0].layout
        );
        assert!(back_stripped.interface[0].schematic.is_none());
    }

    #[test]
    fn globals_validate_uniqueness_naming_and_canonical_ground() {
        let valid = r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"VDD","terminals":[{"Global":"VDD"}]}]}"#;
        let parsed = CircuitFile::parse(valid).unwrap();
        assert_eq!(parsed.nets[0].terminals[0], Terminal::Global("VDD".into()));

        for bad in [
            // Ground names must be canonical Ground, never Global
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"0","terminals":[{"Global":"0"}]}]}"#,
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"GND","terminals":[{"Global":"GND"}]}]}"#,
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"Ground","terminals":[{"Global":"Ground"}]}]}"#,
            // Empty global name
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"","terminals":[{"Global":""}]}]}"#,
            // Net not named after its global
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"n1","terminals":[{"Global":"VDD"}]}]}"#,
            // Two globals on one net
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"VDD","terminals":[{"Global":"VDD"},{"Global":"VSS"}]}]}"#,
            // Same global on two nets
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"VDD","terminals":[{"Global":"VDD"}]},{"name":"n1","terminals":[{"Global":"VDD"}]}]}"#,
        ] {
            assert!(CircuitFile::parse(bad).is_err(), "expected error for {bad}");
        }
    }

    #[test]
    fn net_flags_round_trip_and_repair_orphans() {
        let mut module = module();
        module.flags.insert(
            "n1".into(),
            vec![
                crate::NetFlag {
                    anchor: crate::FlagAnchor::Port(Terminal::Interface("o1".into())),
                    angle: Some(180.0),
                },
                crate::NetFlag {
                    anchor: crate::FlagAnchor::Point([20, 30]),
                    angle: None,
                },
            ],
        );
        let file = CircuitFile::from_module(&module, name_of).unwrap();
        let json = file.to_json().unwrap();
        let back = CircuitFile::parse(&json).unwrap();
        assert_eq!(back, file);
        assert_eq!(back.to_module("c").flags, module.flags);

        // Unknown net in schematic.flags fails strict parse and heals in parse_repairing.
        let orphan = r#"{"gdsf":"circuit", "schema_version": 1,"nets":[],"schematic":{"flags":{"ghost":[{"anchor":{"Point":[0,0]}}]}}}"#;
        assert!(CircuitFile::parse(orphan).is_err());
        let (repaired, repairs) = CircuitFile::parse_repairing(orphan).unwrap();
        assert!(repaired.schematic.flags.is_empty());
        assert_eq!(repairs.len(), 1);

        // Stale port flag on a net that no longer carries that port fails strict parse and heals.
        let stale_port = r#"{"gdsf":"circuit", "schema_version": 1,"interface":[{"name":"a","cross_section":{"kind":"inherit"}}],"nets":[{"name":"n1","terminals":[{"Interface":"a"}]}],"schematic":{"flags":{"n1":[{"anchor":{"Port":{"Interface":"b"}}}]}}}"#;
        assert!(CircuitFile::parse(stale_port).is_err());
        let (repaired, repairs) = CircuitFile::parse_repairing(stale_port).unwrap();
        assert!(repaired.schematic.flags.is_empty());
        assert_eq!(repairs.len(), 1);
    }

    #[test]
    fn validate_names_refuses_duplicates_and_dangling_targets() {
        // Duplicate instance.
        assert!(CircuitFile::parse(
            r#"{"gdsf":"circuit", "schema_version": 1,"instances":[{"name":"u","definition":"a"},{"name":"u","definition":"b"}]}"#
        )
        .unwrap_err()
        .to_string()
        .contains("duplicate instance"));
        // Overlapping interface bus wires.
        assert!(CircuitFile::parse(
            r#"{"gdsf":"circuit", "schema_version": 1,"interface":[
                {"name":"d[3:0]","cross_section":{"kind":"inherit"}},
                {"name":"d[2]","cross_section":{"kind":"inherit"}}
            ]}"#
        )
        .unwrap_err()
        .to_string()
        .contains("overlaps"));
        // Dangling instance terminal.
        assert!(CircuitFile::parse(
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"n","terminals":[{"Port":{"instance":"ghost","port":"o1"}}]}]}"#
        )
        .unwrap_err()
        .to_string()
        .contains("unknown instance"));
        // Dangling interface terminal.
        assert!(CircuitFile::parse(
            r#"{"gdsf":"circuit", "schema_version": 1,"nets":[{"name":"n","terminals":[{"Interface":"missing"}]}]}"#
        )
        .unwrap_err()
        .to_string()
        .contains("unknown interface"));
        // Mismatched bus widths on a net.
        assert!(CircuitFile::parse(
            r#"{"gdsf":"circuit", "schema_version": 1,"instances":[{"name":"u","definition":"a"}],
                "nets":[{"name":"n","terminals":[
                    {"Port":{"instance":"u","port":"q[3:0]"}},
                    {"Port":{"instance":"u","port":"r[1:0]"}}
                ]}]}"#
        )
        .unwrap_err()
        .to_string()
        .contains("wide"));
    }

    #[test]
    fn parse_repairing_heals_stale_text_offsets_and_route_groups() {
        let text = r#"{
            "gdsf": "circuit", "schema_version": 1,
            "instances": [{"name": "u", "definition": "a"}],
            "nets": [{"name": "n1", "terminals": [{"Port": {"instance": "u", "port": "o1"}}]}],
            "schematic": {"text_offsets": {"nets": {"gone": [1.0, 2.0]}, "notes": {"missing_note": [3.0, 4.0]}}},
            "layout": {
                "route_groups": [
                    {"id": "g1", "name": "keep", "nets": ["n1", "gone"]},
                    {"id": "g2", "name": "empty", "nets": ["gone2"]}
                ],
                "text_offsets": {"nets": {"gone": [5.0, 6.0]}}
            }
        }"#;
        assert!(CircuitFile::parse(text).is_err());
        let (repaired, repairs) = CircuitFile::parse_repairing(text).unwrap();
        assert_eq!(repairs.len(), 5, "{repairs:?}");
        assert!(repaired.schematic.text_offsets.is_empty());
        assert!(repaired.layout.text_offsets.is_empty());
        assert_eq!(repaired.layout.route_groups.len(), 1);
        assert_eq!(repaired.layout.route_groups[0].nets, ["n1"]);
        // Re-serializing parses strictly.
        CircuitFile::parse(&repaired.to_json().unwrap()).unwrap();
    }

    #[test]
    fn bus_with_explicit_tap_ripper_and_wire_layout_route_round_trips() {
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.into(),
            port: p.into(),
        };
        let tap = Terminal::Tap {
            bus: "d[3:0]".into(),
            slice: crate::BusSlice::range(1, 0),
        };
        let mut module = ModuleBuilder::new("top")
            .port(PortSpec::new(
                "d[3:0]",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .place("u1", definition_id("demo.reg"), Params::new())
            .place("u2", definition_id("demo.sub"), Params::new())
            .net(
                "d[3:0]",
                vec![Terminal::Interface("d[3:0]".into()), port("u1", "q[3:0]")],
            )
            .net("low", vec![port("u2", "a[1:0]"), tap.clone()])
            .build();
        let mut tap_graph = crate::NetGraph::between(port("u2", "a[1:0]"), tap, vec![], None);
        tap_graph.set_ripper("d[3:0]", crate::BusSlice::range(1, 0), [100, 0]);
        module.networks.insert("low".into(), tap_graph);
        // Layout routes a single wire net d[0] joining u1.q[0] and u2.a[0].
        module.layout.networks.insert(
            "d[0]".into(),
            crate::NetGraph::between(
                port("u1", "q[0]"),
                port("u2", "a[0]"),
                vec![],
                Some(crate::builtin_materializer_reference()),
            ),
        );
        module.layout.route_groups.push(crate::RouteGroup {
            id: "g1".into(),
            name: "d[3:0]".into(),
            nets: vec!["d[3]".into(), "d[2]".into(), "d[1]".into(), "d[0]".into()],
            sketch: None,
        });
        let name = |id| {
            if id == definition_id("demo.reg") {
                Some("demo.reg".into())
            } else if id == definition_id("demo.sub") {
                Some("demo.sub".into())
            } else {
                None
            }
        };
        let file = CircuitFile::from_module(&module, name).unwrap();
        let json = file.to_json().unwrap();
        assert!(json.contains(r#""slice": "1:0""#), "{json}");
        assert!(json.contains(r#""rippers""#), "{json}");
        let back = CircuitFile::parse(&json).unwrap();
        assert_eq!(back, file);
    }

    #[test]
    fn iterated_instances_round_trip_blast_into_copies_and_reserve_their_names() {
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.into(),
            port: p.into(),
        };
        // ff[3:0].q fans out onto q[3:0]; ff[3:0].clk broadcasts onto clk.
        let module = ModuleBuilder::new("top")
            .port(PortSpec::new(
                "q[3:0]",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .port(PortSpec::new(
                "clk",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .place("ff[3:0]", definition_id("demo.dff"), Params::new())
            .net(
                "q[3:0]",
                vec![Terminal::Interface("q[3:0]".into()), port("ff[3:0]", "q")],
            )
            .net(
                "clk",
                vec![Terminal::Interface("clk".into()), port("ff[3:0]", "clk")],
            )
            .build();
        let name = |id| (id == definition_id("demo.dff")).then(|| "demo.dff".to_owned());
        let file = CircuitFile::from_module(&module, name).unwrap();
        let back = CircuitFile::parse(&file.to_json().unwrap()).unwrap();
        assert_eq!(back, file);

        let blasted = module.bus_blast();
        let names: Vec<&str> = blasted
            .body
            .instances
            .iter()
            .map(|instance| instance.name.as_str())
            .collect();
        assert_eq!(names, ["ff[3]", "ff[2]", "ff[1]", "ff[0]"]);
        let clk = blasted
            .body
            .nets
            .iter()
            .find(|net| net.name == "clk")
            .unwrap();
        assert_eq!(clk.terminals.len(), 5, "{clk:?}");
        let q1 = blasted
            .body
            .nets
            .iter()
            .find(|net| net.name == "q[1]")
            .unwrap();
        assert_eq!(
            q1.terminals,
            [Terminal::Interface("q[1]".into()), port("ff[1]", "q")]
        );

        // A copy's name is reserved, and iteration does not combine with an array.
        for (json, error) in [
            (
                r#"{"gdsf":"circuit", "schema_version": 1,"instances":[{"name":"inv[3:0]","definition":"a"},{"name":"inv[2]","definition":"a"}]}"#,
                "overlaps",
            ),
            (
                r#"{"gdsf":"circuit", "schema_version": 1,"instances":[{"name":"inv[3:0]","definition":"a"},{"name":"inv[7:2]","definition":"a"}]}"#,
                "overlaps",
            ),
            (
                r#"{"gdsf":"circuit", "schema_version": 1,"instances":[{"name":"inv[3:0]","definition":"a","array":{"columns":2,"rows":2,"column_pitch":10.0,"row_pitch":10.0}}]}"#,
                "cannot also be an array",
            ),
        ] {
            let parsed = CircuitFile::parse(json);
            assert!(
                parsed
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains(error)),
                "{json}: {parsed:?}"
            );
        }
    }

    #[test]
    fn from_recorded_returns_error_on_unknown_definition() {
        let recorded = crate::artifact::RecordedCircuit {
            module: module(),
            names: std::collections::BTreeMap::new(),
            derived_from: None,
        };
        assert!(matches!(
            CircuitFile::from_recorded(&recorded),
            Err(CircuitError::UnknownDefinition(_))
        ));
    }
}
