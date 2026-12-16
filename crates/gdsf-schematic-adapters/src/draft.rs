//! The shared intermediate and placement engine.
//!
//! Both formats lower to a [`Draft`] — instances, nets, the connections that
//! derive placement, explicit placements and interface ports — and `finish`
//! turns it into a [`CircuitFile`]. One engine derives both facets.
//!

use std::collections::{BTreeMap, BTreeSet};

use gdsf_types::ParamValue;
use gdsf_types::{
    builtin_materializer_reference, CircuitFile, CircuitInstance, CircuitInstanceSchematic,
    LayoutFacet, ModuleNet, NetGraph, Params, Placement, PortPlacement, PortSpec, Reference,
    RelativePlacement, SchematicFacet, Strans, Terminal, CIRCUIT_MARKER,
};

use crate::{Anchor, Conversion, Report, Resolver};

/// Schematic units a connection's attach leaves between two ports, so the
/// editor draws a wire rather than a hidden joint.
pub(crate) const SCHEMATIC_GAP: f64 = 20.0;

/// Database units per micron: the project's default 1 nm grid.
pub(crate) const UNITS: f64 = 1000.0;

/// A component that could not be resolved to a project definition keeps a
/// built-in cross-section on its exposed ports.
const DEFAULT_LAYER: i16 = 1;
const DEFAULT_DATATYPE: i16 = 0;
const DEFAULT_WIDTH: i32 = 500;

/// The intermediate a lowering produces.
#[derive(Clone, Debug)]
pub(crate) struct Draft {
    /// The document's component name, if any.
    pub name: Option<String>,
    /// The instances, in order.
    pub instances: Vec<DraftInstance>,
    /// The connections that derive placement and, transitivity, the nets.
    pub links: Vec<DraftLink>,
    /// Explicit placements, keyed by instance name (microns).
    pub explicit: BTreeMap<String, Explicit>,
    /// Routes, keyed by the netlist's route name: each bundle link becomes one
    /// route between the two terminals it names.
    ///
    pub routes: Vec<(String, DraftTerminal, DraftTerminal)>,
    /// Relative placements — a port, a bbox edge, or a coordinate naming
    /// another instance's anchor — keyed by instance name.
    ///
    pub relatives: BTreeMap<String, RelativePlacement>,
    /// Interface ports, in order.
    pub ports: Vec<DraftPort>,
    /// What the lowering could not carry.
    pub report: Report,
    /// Database units per micron.
    pub units: f64,
}

/// One instance.
#[derive(Clone, Debug)]
pub(crate) struct DraftInstance {
    /// Instance name.
    pub name: String,
    /// The definition's qualified name (resolved, or the written name).
    pub definition: String,
    /// Native parameter values.
    pub params: BTreeMap<String, ParamValue>,
    /// The instance's **array reference**, when it is one:
    /// the repetition a `.pic.yml` `array:` block carries, with no wrapper
    /// cell.
    ///
    pub array: gdsf_types::Array,
    /// Whether the instance is skipped (deferred).
    pub skip: bool,
    /// Whether the instance is **virtual**: part of
    /// the connectivity but not placed or drawn.
    ///
    pub virtual_: bool,
}

/// One placement-driving connection: `moved` is attached from `anchor`.
#[derive(Clone, Debug)]
pub(crate) struct DraftLink {
    /// The instance that is moved.
    pub moved: DraftTerminal,
    /// The instance it is attached to.
    pub anchor: DraftTerminal,
    /// Whether this link **places** `moved`. A `connections:` entry does; a
    /// route bundle's link does not, because gdsfactory's routes run between
    /// ports that are already placed and place nothing themselves.
    ///
    pub places: bool,
}

/// A net terminal, before it becomes a [`Terminal`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DraftTerminal {
    /// A port on an instance.
    Instance {
        /// Instance name.
        instance: String,
        /// Port name.
        port: String,
    },
    /// The enclosing module's interface port.
    Interface(String),
}

impl DraftTerminal {
    /// The instance name, for an instance terminal.
    #[must_use]
    pub fn instance(&self) -> Option<&str> {
        match self {
            DraftTerminal::Instance { instance, .. } => Some(instance),
            DraftTerminal::Interface(_) => None,
        }
    }

    /// The port name, for an instance terminal.
    #[must_use]
    pub fn port(&self) -> Option<&str> {
        match self {
            DraftTerminal::Instance { port, .. } => Some(port),
            DraftTerminal::Interface(_) => None,
        }
    }

    fn to_terminal(&self, skipped: &BTreeSet<&str>) -> Option<Terminal> {
        match self {
            DraftTerminal::Instance { instance, port } => {
                if skipped.contains(instance.as_str()) {
                    None
                } else {
                    Some(Terminal::Port {
                        instance: instance.clone(),
                        port: port.clone(),
                    })
                }
            }
            DraftTerminal::Interface(name) => Some(Terminal::Interface(name.clone())),
        }
    }
}

/// An explicit placement from the document, in microns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Explicit {
    /// Absolute position `[x, y]`, microns.
    pub position: [f64; 2],
    /// Rotation, degrees counter-clockwise.
    pub rotation: f64,
    /// Reflection about the x axis.
    pub mirror: bool,
}

/// An interface port.
#[derive(Clone, Debug)]
pub(crate) struct DraftPort {
    /// Port name.
    pub name: String,
    /// The instance port it exposes, if any.
    pub terminal: Option<DraftTerminal>,
    /// Its cross-section's definition name, if known.
    pub cross_section: Option<String>,
    /// An explicit position (database units), if any.
    pub position: Option<[f64; 2]>,
    /// An explicit angle, if any.
    pub angle: Option<f64>,
}

impl Draft {
    /// A new, empty draft.
    #[must_use]
    pub fn new() -> Self {
        Draft {
            name: None,
            instances: Vec::new(),
            links: Vec::new(),
            explicit: BTreeMap::new(),
            routes: Vec::new(),
            relatives: BTreeMap::new(),
            ports: Vec::new(),
            report: Report::default(),
            units: UNITS,
        }
    }

    /// Lowers the draft into a circuit and its report.
    #[must_use]
    pub fn finish(self, resolver: Option<&dyn Resolver>) -> Conversion {
        let (schematic, layout, unplaced) = derive(&self, resolver);
        let mut report = self.report.clone();
        report.unplaced.extend(unplaced);

        let skipped: BTreeSet<&str> = self
            .instances
            .iter()
            .filter(|instance| instance.skip)
            .map(|instance| instance.name.as_str())
            .collect();

        // Each bundle link is its own route, named as gdsfactory names them
        // (`<route>-<from>-<to>`), so a caller can hand back a materialized
        // cell by the same key.
        let mut routes: BTreeMap<String, NetGraph> = BTreeMap::new();
        for (name, moved, anchor) in &self.routes {
            let (Some(from), Some(to)) =
                (moved.to_terminal(&skipped), anchor.to_terminal(&skipped))
            else {
                continue;
            };
            let key = format!("{name}-{}-{}", terminal_key(moved), terminal_key(anchor));
            routes.insert(
                key,
                NetGraph::between(from, to, Vec::new(), Some(builtin_materializer_reference())),
            );
        }

        let instances = self
            .instances
            .iter()
            .filter(|instance| !instance.skip)
            .map(|instance| CircuitInstance {
                name: instance.name.clone(),
                definition: instance.definition.clone(),
                params: instance.params.clone(),
                array: instance.array,
                virtual_: instance.virtual_,
                layout: layout.get(&instance.name).copied(),
                layout_text_offsets: Default::default(),
                relative: self.relatives.get(&instance.name).cloned(),
                schematic: schematic.get(&instance.name).copied().map(|placement| {
                    CircuitInstanceSchematic {
                        placement: Some(placement),
                        ..Default::default()
                    }
                }),
            })
            .collect();

        let instance_by_name: BTreeMap<&str, &DraftInstance> = self
            .instances
            .iter()
            .map(|instance| (instance.name.as_str(), instance))
            .collect();

        // Nets are the connected components of the connections (transitively),
        // plus the interface ports that expose an instance port.
        let mut adjacency: BTreeMap<DraftTerminal, BTreeSet<DraftTerminal>> = BTreeMap::new();
        let mut edge = |a: &DraftTerminal, b: &DraftTerminal| {
            adjacency.entry(a.clone()).or_default().insert(b.clone());
            adjacency.entry(b.clone()).or_default().insert(a.clone());
        };
        for link in &self.links {
            if kept(&link.moved, &skipped) && kept(&link.anchor, &skipped) {
                edge(&link.moved, &link.anchor);
            }
        }
        for port in &self.ports {
            if let Some(terminal) = &port.terminal {
                if kept(terminal, &skipped) {
                    edge(&DraftTerminal::Interface(port.name.clone()), terminal);
                }
            }
        }
        let mut nets = Vec::new();
        let mut visited: BTreeSet<DraftTerminal> = BTreeSet::new();
        let mut index = 0usize;
        for start in adjacency.keys() {
            if visited.contains(start) {
                continue;
            }
            index += 1;
            let mut component = Vec::new();
            let mut stack = vec![start.clone()];
            visited.insert(start.clone());
            while let Some(node) = stack.pop() {
                component.push(node.clone());
                if let Some(neighbours) = adjacency.get(&node) {
                    for neighbour in neighbours {
                        if visited.insert(neighbour.clone()) {
                            stack.push(neighbour.clone());
                        }
                    }
                }
            }
            let terminals: Vec<Terminal> = component
                .iter()
                .filter_map(|terminal| terminal.to_terminal(&skipped))
                .filter(|terminal| match terminal {
                    Terminal::Port { instance, .. } => {
                        let declared =
                            instance_by_name.contains_key(gdsf_types::array_base(instance));
                        if !declared {
                            report.unknown_instances.insert(instance.clone());
                        }
                        declared
                    }
                    _ => true,
                })
                .collect();
            let name = format!("n{index}");
            if terminals.len() < 2 {
                report.skipped_nets.insert(name);
                continue;
            }
            nets.push(ModuleNet { name, terminals });
        }

        let mut interface = Vec::new();
        for port in &self.ports {
            let cross_section = port
                .cross_section
                .clone()
                .or_else(|| inherit_cross_section(port, &instance_by_name, resolver));
            interface.push(PortSpec {
                name: port.name.clone(),
                cross_section: cross_section
                    .map(|definition| Reference::new(definition, Params::new()))
                    .unwrap_or_else(|| {
                        Reference::builtin(DEFAULT_LAYER, DEFAULT_DATATYPE, DEFAULT_WIDTH)
                    }),
                placement: (port.position.is_some() || port.angle.is_some()).then_some({
                    PortPlacement {
                        position: port.position.map(|at| at.map(|value| value.round() as i32)),
                        angle: port.angle,
                        side: None,
                        at: None,
                    }
                }),
                text_offset: None,
                layout: None,
                layout_text_offset: None,
            });
        }

        // A routing graph is keyed by its logical net. Preserve the imported
        // route name when that net has one route, and merge additional links.
        let mut networks: BTreeMap<String, NetGraph> = BTreeMap::new();
        for (route_name, graph) in routes {
            let edge = &graph.edges[0];
            if let Some(net) = nets.iter_mut().find(|net| {
                edge.from
                    .port()
                    .is_some_and(|port| net.terminals.contains(port))
                    && edge
                        .to
                        .port()
                        .is_some_and(|port| net.terminals.contains(port))
            }) {
                if !networks.contains_key(&net.name) {
                    net.name = route_name;
                }
                let target = networks
                    .entry(net.name.clone())
                    .or_insert_with(|| NetGraph {
                        materializer: Some(builtin_materializer_reference()),
                        ..NetGraph::default()
                    });
                target.merge_geometry(graph);
            }
        }
        let circuit = CircuitFile {
            symbol: None,
            gdsf: CIRCUIT_MARKER.to_owned(),
            interface: interface.into_iter().map(Into::into).collect(),
            pins: Vec::new(),
            instances,
            nets,
            schematic: SchematicFacet::default(),
            layout: LayoutFacet {
                networks,
                ..Default::default()
            },
            derived_from: None,
        };
        // Connectivity is the netlist's; no wires are fabricated here. A host
        // draws them when the user connects or runs **Wire all unwired**.
        Conversion { circuit, report }
    }
}

impl Default for Draft {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether a terminal survives the lowering (its instance is not skipped).
fn kept(terminal: &DraftTerminal, skipped: &BTreeSet<&str>) -> bool {
    match terminal {
        DraftTerminal::Instance { instance, .. } => !skipped.contains(instance.as_str()),
        DraftTerminal::Interface(_) => true,
    }
}

/// The source port's cross-section, inherited by an exposing interface port.
fn inherit_cross_section(
    port: &DraftPort,
    by_name: &BTreeMap<&str, &DraftInstance>,
    resolver: Option<&dyn Resolver>,
) -> Option<String> {
    let Some(DraftTerminal::Instance {
        instance,
        port: port_name,
    }) = &port.terminal
    else {
        return None;
    };
    let resolver = resolver?;
    let draft_instance = by_name.get(instance.as_str())?;
    let anchors = resolver.anchors(&draft_instance.definition, &draft_instance.params)?;
    let anchor = anchors.iter().find(|anchor| &anchor.port == port_name)?;
    anchor
        .cross_section
        .as_ref()
        .map(|reference| reference.definition.clone())
}

/// Derives the schematic and layout placements.
/// An `instance,port` key, as the route name spells it.
fn terminal_key(terminal: &DraftTerminal) -> String {
    match terminal {
        DraftTerminal::Instance { instance, port } => format!("{instance},{port}"),
        DraftTerminal::Interface(name) => name.clone(),
    }
}

fn derive(
    draft: &Draft,
    resolver: Option<&dyn Resolver>,
) -> (
    BTreeMap<String, Placement>,
    BTreeMap<String, Placement>,
    BTreeSet<String>,
) {
    let units = draft.units;
    // The schematic facet attaches from the resolver's anchors (symbols), the
    // layout facet from its realizations.
    let mut schematic_anchors: BTreeMap<String, Vec<Anchor>> = BTreeMap::new();
    let mut layout_anchors: BTreeMap<String, Vec<Anchor>> = BTreeMap::new();
    if let Some(resolver) = resolver {
        for instance in &draft.instances {
            if let Some(found) = resolver.anchors(&instance.definition, &instance.params) {
                schematic_anchors.insert(instance.name.clone(), found);
            }
            if let Some(found) = resolver.realized(&instance.definition, &instance.params) {
                layout_anchors.insert(instance.name.clone(), found);
            }
        }
    }

    let mut schematic: BTreeMap<String, Placement> = BTreeMap::new();
    let mut layout: BTreeMap<String, Placement> = BTreeMap::new();

    // An explicit placement seeds both facets.
    for instance in &draft.instances {
        if let Some(explicit) = draft.explicit.get(&instance.name) {
            let placement = Placement {
                origin: [
                    round_dbu(explicit.position[0] * units),
                    round_dbu(explicit.position[1] * units),
                ],
                strans: Some(strans(explicit.rotation, explicit.mirror)),
            };
            schematic.insert(instance.name.clone(), placement);
            layout.insert(instance.name.clone(), placement);
        }
    }

    // A root — never moved by a connection and without an explicit placement —
    // sits at the origin, unanchored islands overlapping as in gdsfactory.
    let mut moved: BTreeSet<&str> = BTreeSet::new();
    for link in draft.links.iter().filter(|link| link.places) {
        if let Some(instance) = link.moved.instance() {
            moved.insert(instance);
        }
    }
    for instance in &draft.instances {
        // A relative placement with coordinates is not a root: the SDK
        // resolves it against the anchors it names.
        //
        let relative = draft
            .relatives
            .get(&instance.name)
            .is_some_and(|relative| !relative.places_nothing());
        if !instance.skip
            && !relative
            && !schematic.contains_key(&instance.name)
            && !moved.contains(instance.name.as_str())
        {
            let placement = Placement {
                origin: [0, 0],
                strans: None,
            };
            schematic.insert(instance.name.clone(), placement);
            layout.insert(instance.name.clone(), placement);
        }
    }

    // An island whose every link moves one end has no root: gdsfactory leaves
    // such a component at the origin, so root the anchor there and let the
    // attach pass place its partner.
    for link in draft.links.iter().filter(|link| link.places) {
        let (Some(moved), Some(anchor)) = (link.moved.instance(), link.anchor.instance()) else {
            continue;
        };
        // A link to an undeclared instance places nothing; net lowering
        // reports it (`Report::unknown_instances`).
        let declared = |name: &str| {
            let base = gdsf_types::array_base(name);
            draft.instances.iter().any(|instance| instance.name == base)
        };
        if !declared(anchor) {
            continue;
        }
        if !schematic.contains_key(moved) && !schematic.contains_key(anchor) {
            let origin = Placement {
                origin: [0, 0],
                strans: None,
            };
            schematic.insert(anchor.to_owned(), origin);
            layout.insert(anchor.to_owned(), origin);
        }
    }

    // Attach the rest, to a fixpoint: `A,p: B,q` moves A onto B, overriding
    // A's own placement, and B anchors.
    let mut changed = true;
    while changed {
        changed = false;
        for link in draft.links.iter().filter(|link| link.places) {
            let Some(moved_name) = link.moved.instance() else {
                continue;
            };
            let Some(moved_port) = link.moved.port() else {
                continue;
            };
            let Some(anchor_name) = link.anchor.instance() else {
                continue;
            };
            let Some(anchor_port) = link.anchor.port() else {
                continue;
            };
            if !schematic.contains_key(moved_name) {
                if let Some(placement) = try_attach(
                    &schematic,
                    &schematic_anchors,
                    anchor_name,
                    anchor_port,
                    moved_name,
                    moved_port,
                    SCHEMATIC_GAP,
                ) {
                    schematic.insert(moved_name.to_owned(), placement);
                    changed = true;
                }
            }
            if !layout.contains_key(moved_name) {
                if let Some(placement) = try_attach(
                    &layout,
                    &layout_anchors,
                    anchor_name,
                    anchor_port,
                    moved_name,
                    moved_port,
                    0.0,
                ) {
                    layout.insert(moved_name.to_owned(), placement);
                    changed = true;
                }
            }
        }
    }

    let unplaced: BTreeSet<String> = draft
        .instances
        .iter()
        .filter(|instance| !instance.skip && !layout.contains_key(&instance.name))
        .map(|instance| instance.name.clone())
        .collect();

    // A component the links could not place (its ports cannot meet in a
    // quarter turn) sits at the origin, as gdsfactory leaves an unplaced
    // reference. A facet only gets it when the resolver supplied anchors for
    // that facet, so an unrealizable definition still stays unplaced.
    for name in &unplaced {
        let origin = Placement {
            origin: [0, 0],
            strans: None,
        };
        if schematic_anchors.contains_key(name) {
            schematic.entry(name.clone()).or_insert(origin);
        }
        if layout_anchors.contains_key(name) {
            layout.entry(name.clone()).or_insert(origin);
        }
    }

    (schematic, layout, unplaced)
}

/// Attaches `moved`'s port behind `anchor`'s port, a quarter turn facing it.
fn try_attach(
    placed: &BTreeMap<String, Placement>,
    anchors: &BTreeMap<String, Vec<Anchor>>,
    anchor_instance: &str,
    anchor_port: &str,
    moved_instance: &str,
    moved_port: &str,
    gap: f64,
) -> Option<Placement> {
    let anchor_placement = placed.get(anchor_instance)?;
    let anchor = anchors
        .get(anchor_instance)?
        .iter()
        .find(|anchor| anchor.port == anchor_port)?;
    let moved = anchors
        .get(moved_instance)?
        .iter()
        .find(|anchor| anchor.port == moved_port)?;
    let (anchor_world, anchor_angle) = world_port(anchor_placement, anchor);

    for quarter in [0.0, 90.0, 180.0, 270.0] {
        if normalise(moved.angle + quarter) != normalise(anchor_angle + 180.0) {
            continue;
        }
        let target = [
            anchor_world[0] + gap * anchor_angle.to_radians().cos(),
            anchor_world[1] + gap * anchor_angle.to_radians().sin(),
        ];
        let rotated = rotate(moved.at, quarter);
        let origin = [target[0] - rotated[0], target[1] - rotated[1]];
        return Some(Placement {
            origin: [round_dbu(origin[0]), round_dbu(origin[1])],
            strans: Some(strans(quarter, false)),
        });
    }
    None
}

/// A placed instance's port in world coordinates: `(position, outward angle)`.
fn world_port(placement: &Placement, anchor: &Anchor) -> ([f64; 2], f64) {
    let strans = placement.strans.unwrap_or_default();
    let (local, local_angle) = if strans.reflection {
        ([anchor.at[0], -anchor.at[1]], -anchor.angle)
    } else {
        (anchor.at, anchor.angle)
    };
    let rotated = rotate(local, strans.angle);
    (
        [
            f64::from(placement.origin[0]) + rotated[0],
            f64::from(placement.origin[1]) + rotated[1],
        ],
        normalise(local_angle + strans.angle),
    )
}

fn rotate(point: [f64; 2], degrees: f64) -> [f64; 2] {
    let (sin, cos) = degrees.to_radians().sin_cos();
    [
        point[0] * cos - point[1] * sin,
        point[0] * sin + point[1] * cos,
    ]
}

fn strans(angle: f64, mirror: bool) -> Strans {
    Strans {
        reflection: mirror,
        angle,
        ..Strans::default()
    }
}

fn normalise(angle: f64) -> f64 {
    angle.rem_euclid(360.0)
}

fn round_dbu(value: f64) -> i32 {
    value.round() as i32
}
