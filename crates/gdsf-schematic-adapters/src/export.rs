//! Exporting a [`CircuitFile`] as a flat `.pic.yml` or kfnetlist.
//!
//! The reverse of the import adapters: [`CircuitFile`] is the source, and each
//! projection is **derived**, flat and total. A route, an array or a terminal
//! that is neither an instance port nor the interface is reported, never
//! invented. Hierarchy is not expanded; a placed sub-circuit is one instance.
//!

use gdsf_picyml::{ComponentSpec, Instance, InstancePort, Net, Netlist};
use gdsf_types::Setting;
use gdsf_types::{CircuitFile, Terminal, Units};
use indexmap::IndexMap;

/// What an export could not carry.
///
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportReport {
    /// Layout routes: a flat netlist has no route geometry.
    pub routes: usize,
    /// Terminals that are `Open` and so name no port.
    pub open_terminals: usize,
    /// Interface terminals that land on no instance terminal (a `.pic.yml` has
    /// no place to put them, a `Schematic` must place them explicitly).
    pub unlinked_ports: usize,
}

impl ExportReport {
    /// Whether nothing was dropped.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.routes == 0 && self.open_terminals == 0 && self.unlinked_ports == 0
    }
}

/// The gdsfactory `Netlist` for `circuit`, with what
/// the projection could not carry.
///
/// Without child port geometry, a connection is only a placement fallback:
/// never override an absolute layout placement or collapse a routed net.
#[must_use]
pub fn circuit_to_netlist(circuit: &CircuitFile, units: Units) -> (Netlist, ExportReport) {
    project_netlist(circuit, units, |circuit, net, first, _| {
        let Terminal::Port { instance, .. } = first else {
            return false;
        };
        // Only the key of a `connections` entry is moved on import.
        circuit
            .instance(instance)
            .is_some_and(|i| i.layout.is_none())
            && circuit
                .layout
                .networks
                .get(net)
                .is_none_or(|graph| graph.edges.is_empty())
    })
}

/// [`circuit_to_netlist`], with `abuts` telling which joined ports touch.
///
/// A reader moves one end of a `connections` entry onto the other, so a net
/// between ports that sit apart (a route) is written to `nets` only.
#[must_use]
pub fn circuit_to_netlist_with(
    circuit: &CircuitFile,
    units: Units,
    abuts: &dyn Fn(&Terminal, &Terminal) -> bool,
) -> (Netlist, ExportReport) {
    project_netlist(circuit, units, |_, _, first, second| abuts(first, second))
}

fn project_netlist(
    circuit: &CircuitFile,
    units: Units,
    connect: impl Fn(&CircuitFile, &str, &Terminal, &Terminal) -> bool,
) -> (Netlist, ExportReport) {
    // Per-wire consumers see an iterated instance as its copies.
    let blasted = circuit.with_iterated_copies();
    let circuit = &blasted;
    let dbu_per_um = units.dbu_per_um();
    let mut report = ExportReport {
        routes: circuit
            .layout
            .networks
            .values()
            .map(|graph| graph.edges.len())
            .sum(),
        ..ExportReport::default()
    };
    let mut netlist = Netlist::default();
    for instance in &circuit.instances {
        netlist.instances.insert(
            instance.name.clone(),
            Instance {
                component: ComponentSpec::Named(instance.definition.clone()),
                settings: instance
                    .params
                    .iter()
                    .map(|(key, value)| (key.clone(), gdsf_types::Setting::from(value)))
                    .collect(),
                // An **array reference** (gdsfactory's `Aref`, a `.pic.yml`
                // `array:` block): the repetition the instance's own placement
                // carries, with no wrapper cell. `None` for a plain reference.
                array: (!instance.array.is_single()).then(|| gdsf_picyml::Array {
                    columns: usize::try_from(instance.array.columns.max(1)).unwrap_or(1),
                    rows: usize::try_from(instance.array.rows.max(1)).unwrap_or(1),
                    column_pitch: instance.array.column_pitch as f32,
                    row_pitch: instance.array.row_pitch as f32,
                }),
                is_virtual: instance.virtual_,
            },
        );
    }
    // An **array reference**'s element port is named by its element in the
    // circuit (`o2_1_3`), and gdsfactory's netlist
    // writes that element as `{instance}<{column}.{row}>`. The netlist is the
    // interoperability projection, so it writes gdsfactory's form; the reader
    // turns it back into the element port name.
    //
    let element = |instance: &str, port: &str| -> InstancePort {
        let array = circuit
            .instances
            .iter()
            .find(|candidate| candidate.name == instance)
            .map_or_else(gdsf_types::Array::default, |candidate| candidate.array);
        match array.element_port(port) {
            Some((base, column, row)) => {
                InstancePort::new(format!("{instance}<{}.{}>", column - 1, row - 1), base)
            }
            None => InstancePort::new(instance, port),
        }
    };
    // The nets are a **set** of sets: neither the order of the `nets` list nor
    // the order of a net's chain is meaningful, and the circuit records
    // whichever the composition happened to walk. Collect the nets, order each
    // chain and the list itself, then emit, so two equal circuits write the
    // same netlist.
    let mut port_entries: Vec<(String, InstancePort)> = Vec::new();
    let mut net_entries: Vec<(InstancePort, InstancePort, bool)> = Vec::new();
    for net in &gdsf_types::bus_nets(&circuit.nets) {
        let mut members: Vec<(InstancePort, &Terminal)> = Vec::new();
        let mut interface: Option<String> = None;
        for terminal in &net.terminals {
            match terminal {
                Terminal::Port { instance, port } => {
                    members.push((element(instance, port), terminal));
                }
                Terminal::Interface(name) if interface.is_none() => interface = Some(name.clone()),
                Terminal::Interface(_) => {}
                Terminal::Open => report.open_terminals += 1,
                // Reference terminals and bus taps are not instance ports.
                Terminal::Ground | Terminal::Global(_) | Terminal::Tap { .. } => {}
            }
        }
        // A net's terminals are a **set**: an interface port attaches to one of
        // them and the chain is a chain, and neither depends on the order the
        // circuit happened to walk them. Sort them, so a rebuild that walks the
        // net another way attaches the same terminal and writes the same pairs.
        members.sort_by_key(|(member, _)| member.to_string());
        // An interface port names the instance terminal it lands on.
        match (interface.as_ref(), members.first()) {
            (Some(name), Some((first, _))) => port_entries.push((name.clone(), first.clone())),
            (Some(_), None) => report.unlinked_ports += 1,
            (None, _) => {}
        }
        // Every pair is a net, but only some also constrain placement.
        for pair in members.windows(2) {
            let [(p1, first), (p2, second)] = pair else {
                continue;
            };
            net_entries.push((
                p1.clone(),
                p2.clone(),
                connect(circuit, &net.name, first, second),
            ));
        }
    }
    net_entries.sort_by_key(|(left, _, _)| left.to_string());
    for (p1, p2, connection) in &net_entries {
        if *connection {
            netlist.connections.insert(p1.clone(), p2.clone());
        }
        netlist.nets.push(Net {
            p1: p1.clone(),
            p2: p2.clone(),
        });
    }
    port_entries.sort_by(|(left, _), (right, _)| left.cmp(right));
    for (name, port) in port_entries {
        netlist.ports.insert(name, port);
    }
    for (name, placement) in layout_or_schematic_placements(circuit) {
        let mut map = IndexMap::new();
        map.insert(
            "x".to_owned(),
            Setting::Float(f64::from(placement.origin[0]) / dbu_per_um),
        );
        map.insert(
            "y".to_owned(),
            Setting::Float(f64::from(placement.origin[1]) / dbu_per_um),
        );
        if let Some(strans) = &placement.strans {
            if strans.angle != 0.0 {
                map.insert("rotation".to_owned(), Setting::Float(strans.angle));
            }
            if strans.reflection {
                map.insert("mirror".to_owned(), Setting::Bool(true));
            }
        }
        netlist.placements.insert(name.clone(), map);
    }
    (netlist, report)
}

/// Where each instance sits. These formats have one placement, the layout one;
/// the schematic one stands in for a circuit that was never laid out.
fn layout_or_schematic_placements(
    circuit: &CircuitFile,
) -> impl Iterator<Item = (&String, &gdsf_types::Placement)> {
    circuit.instances.iter().filter_map(|instance| {
        let schematic = instance.schematic.as_ref();
        let placement = instance
            .layout
            .as_ref()
            .or_else(|| schematic.and_then(|schematic| schematic.placement.as_ref()))?;
        Some((&instance.name, placement))
    })
}

/// The `.pic.yml` text for `circuit`, with what the projection could not carry.
///
/// # Errors
///
/// A serialization failure, which the fixed model does not produce.
pub fn to_pic_yml(
    circuit: &CircuitFile,
    units: Units,
) -> Result<(String, ExportReport), serde_yaml::Error> {
    let (netlist, report) = circuit_to_netlist(circuit, units);
    Ok((serde_yaml::to_string(&netlist)?, report))
}

/// kfnetlist's structural netlist.
///
pub mod kfnetlist {
    use super::ExportReport;
    use gdsf_types::Setting;
    use gdsf_types::{CircuitFile, Terminal};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    /// kfnetlist's `Netlist`: a name → instance map, a list of nets, a list of
    /// ports.
    #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct Netlist {
        /// Instances, keyed by name.
        pub instances: BTreeMap<String, Instance>,
        /// Nets, each a list of members.
        pub nets: Vec<Vec<Member>>,
        /// Interface ports.
        pub ports: Vec<Port>,
    }

    /// One instance: its library, cell, settings and array.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Instance {
        /// The KLayout library (gdsf: the definition's package).
        pub kcl: String,
        /// The cell name (gdsf: the rest of the qualified definition).
        pub component: String,
        /// Settings.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        pub settings: BTreeMap<String, Setting>,
        /// The array, `{na, nb}`; `1x1` for a single instance.
        pub array: Array,
    }

    /// An instance array's dimensions.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Array {
        /// Columns.
        pub na: i64,
        /// Rows.
        pub nb: i64,
    }

    impl Default for Array {
        fn default() -> Self {
            Array { na: 1, nb: 1 }
        }
    }

    /// A net member: an interface port or a reference to an instance port.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    #[serde(untagged)]
    pub enum Member {
        /// An interface port, `{name}`.
        Port(Port),
        /// An instance port, `{instance, port}`.
        Ref(PortRef),
    }

    /// An interface port.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct Port {
        /// Port name.
        pub name: String,
    }

    /// A reference to an instance's port.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    pub struct PortRef {
        /// Instance name.
        pub instance: String,
        /// Port name.
        pub port: String,
    }

    /// The kfnetlist netlist for `circuit`, with what
    /// the projection could not carry.
    #[must_use]
    pub fn from_circuit(circuit: &CircuitFile) -> (Netlist, ExportReport) {
        // Per-wire consumers see an iterated instance as its copies.
        let blasted = circuit.with_iterated_copies();
        let circuit = &blasted;
        let mut report = ExportReport {
            routes: circuit
                .layout
                .networks
                .values()
                .map(|graph| graph.edges.len())
                .sum(),
            ..ExportReport::default()
        };
        let mut instances = BTreeMap::new();
        for instance in &circuit.instances {
            let (kcl, component) = split_definition(&instance.definition);
            instances.insert(
                instance.name.clone(),
                Instance {
                    kcl,
                    component,
                    settings: instance
                        .params
                        .iter()
                        .map(|(key, value)| (key.clone(), gdsf_types::Setting::from(value)))
                        .collect(),
                    array: Array::default(),
                },
            );
        }
        let expanded = gdsf_types::bus_nets(&circuit.nets);
        let mut nets = Vec::with_capacity(expanded.len());
        let mut ports: Vec<Port> = Vec::new();
        for net in &expanded {
            let mut members = Vec::with_capacity(net.terminals.len());
            for terminal in &net.terminals {
                match terminal {
                    Terminal::Port { instance, port } => members.push(Member::Ref(PortRef {
                        instance: instance.clone(),
                        port: port.clone(),
                    })),
                    Terminal::Interface(name) => {
                        if !ports.iter().any(|port| port.name == *name) {
                            ports.push(Port { name: name.clone() });
                        }
                        members.push(Member::Port(Port { name: name.clone() }));
                    }
                    Terminal::Open => report.open_terminals += 1,
                    Terminal::Ground | Terminal::Global(_) | Terminal::Tap { .. } => {}
                }
            }
            nets.push(members);
        }
        (
            Netlist {
                instances,
                nets,
                ports,
            },
            report,
        )
    }

    /// The kfnetlist JSON for `circuit`, with what the projection could not
    /// carry.
    ///
    /// # Errors
    ///
    /// A serialization failure, which the fixed model does not produce.
    pub fn to_json(circuit: &CircuitFile) -> Result<(String, ExportReport), serde_json::Error> {
        let (netlist, report) = from_circuit(circuit);
        Ok((serde_json::to_string(&netlist)?, report))
    }

    /// A qualified definition split into `(package, rest)`: the first dotted
    /// segment is the kcl, the rest the component. A bare name has no kcl.
    fn split_definition(definition: &str) -> (String, String) {
        match definition.split_once('.') {
            Some((package, rest)) => (package.to_owned(), rest.to_owned()),
            None => (String::new(), definition.to_owned()),
        }
    }
}

/// kfactory's `Schematic`/`DSchematic`.
///
pub mod dschematic {
    use super::ExportReport;
    use gdsf_dschematic::{
        Instance, Net, NetMember, Orientation, Placement, Port, PortRef, Schematic, Unit, XSource,
        YSource,
    };
    use gdsf_types::{CircuitFile, Terminal, Units};

    /// The kfactory `Schematic` for `circuit`, in microns,
    /// with what the projection could not carry.
    #[must_use]
    pub fn from_circuit(circuit: &CircuitFile, units: Units) -> (Schematic, ExportReport) {
        // Per-wire consumers see an iterated instance as its copies.
        let blasted = circuit.with_iterated_copies();
        let circuit = &blasted;
        let dbu_per_um = units.dbu_per_um();
        let mut report = ExportReport {
            routes: circuit
                .layout
                .networks
                .values()
                .map(|graph| graph.edges.len())
                .sum(),
            ..ExportReport::default()
        };
        let mut schematic = Schematic {
            unit: Some(Unit::Um),
            ..Schematic::default()
        };
        for instance in &circuit.instances {
            schematic.instances.insert(
                instance.name.clone(),
                Instance {
                    component: instance.definition.clone(),
                    settings: instance
                        .params
                        .iter()
                        .map(|(key, value)| (key.clone(), gdsf_types::Setting::from(value)))
                        .collect(),
                    array: None,
                    kcl: None,
                    is_virtual: false,
                },
            );
        }
        for (name, placement) in super::layout_or_schematic_placements(circuit) {
            let mut placed = Placement {
                x: Some(XSource::Coord(f64::from(placement.origin[0]) / dbu_per_um)),
                y: Some(YSource::Coord(f64::from(placement.origin[1]) / dbu_per_um)),
                ..Placement::default()
            };
            if let Some(strans) = &placement.strans {
                if strans.angle != 0.0 {
                    placed.orientation = Some(Orientation::Degrees(strans.angle));
                }
                placed.mirror = strans.reflection;
            }
            schematic.placements.insert(name.clone(), placed);
        }
        for net in &gdsf_types::bus_nets(&circuit.nets) {
            let mut members = Vec::with_capacity(net.terminals.len());
            let mut interfaces: Vec<String> = Vec::new();
            for terminal in &net.terminals {
                match terminal {
                    Terminal::Port { instance, port } => members.push(NetMember::Ref(PortRef {
                        instance: instance.clone(),
                        port: port.clone(),
                    })),
                    Terminal::Interface(name) => interfaces.push(name.clone()),
                    Terminal::Open => report.open_terminals += 1,
                    Terminal::Ground | Terminal::Global(_) | Terminal::Tap { .. } => {}
                }
            }
            for name in interfaces {
                match members.first() {
                    Some(NetMember::Ref(first)) => {
                        schematic.ports.insert(name, Port::Ref(first.clone()));
                    }
                    _ => report.unlinked_ports += 1,
                }
            }
            if !members.is_empty() {
                schematic.nets.push(Net::Connection { net: members });
            }
        }
        (schematic, report)
    }

    /// The kfactory `Schematic` YAML for `circuit`, with what it could not
    /// carry.
    ///
    /// # Errors
    ///
    /// A serialization failure, which the fixed model does not produce.
    pub fn to_yaml(
        circuit: &CircuitFile,
        units: Units,
    ) -> Result<(String, ExportReport), serde_yaml::Error> {
        let (schematic, report) = from_circuit(circuit, units);
        Ok((serde_yaml::to_string(&schematic)?, report))
    }
}
