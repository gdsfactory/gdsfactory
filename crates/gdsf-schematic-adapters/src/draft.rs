//! The shared intermediate and placement engine.
//!
//! Both formats lower to a [`Draft`] — instances, nets, the connections that
//! derive placement, explicit placements and interface ports — and `finish`
//! turns it into a [`CircuitFile`]. One engine derives both facets.
//!

use std::collections::{BTreeMap, BTreeSet};

use gdsf_types::{
    builtin_materializer_reference, CircuitFile, CircuitInstance, CircuitInstanceSchematic,
    Coordinate, LayoutFacet, Mirror, ModuleNet, NetGraph, ParamValue, Placement, PortPlacement,
    PortSpec, RelativePlacement, SchematicFacet, Strans, Terminal, CIRCUIT_MARKER,
};

use crate::{Anchor, Conversion, Report, Resolver};

/// Schematic units a connection's attach leaves between two ports, so the
/// editor draws a wire rather than a hidden joint.
pub(crate) const SCHEMATIC_GAP: f64 = 20.0;

/// Database units per micron: the project's default 1 nm grid.
pub(crate) const UNITS: f64 = 1000.0;

/// A component that could not be resolved to a project definition keeps a
/// built-in cross-section on its exposed ports.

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
    /// Whether this link wins over `moved`'s own placement, of which only the
    /// mirror stays. A `connections:` entry does, as in gdsfactory; a net only
    /// places what nothing else does.
    pub overrides: bool,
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
        let Derived {
            schematic,
            layout,
            relatives,
            unplaced,
        } = derive(&self, resolver);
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
                relative: relatives.get(&instance.name).cloned(),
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
            // Composing attaches a net's instances to its first placed one, so
            // the anchors of its connections lead.
            let connects = |of: fn(&DraftLink) -> &DraftTerminal, terminal: &DraftTerminal| {
                self.links
                    .iter()
                    .any(|link| link.overrides && of(link) == terminal)
            };
            component.sort_by_key(|terminal| {
                if connects(|link| &link.anchor, terminal) {
                    0
                } else {
                    2 - u8::from(connects(|link| &link.moved, terminal))
                }
            });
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
            let cross_section = match &port.cross_section {
                None => match &port.terminal {
                    Some(DraftTerminal::Instance { instance, port }) => {
                        gdsf_types::PortBinding::InheritFrom {
                            instance: instance.clone(),
                            port: port.clone(),
                        }
                    }
                    _ => gdsf_types::PortBinding::Inherit,
                },
                Some(name) => resolver
                    .and_then(|r| r.profile(name))
                    .map(gdsf_types::PortBinding::literal)
                    .unwrap_or_else(|| {
                        report
                            .invalid_parameters
                            .insert(format!("{}.cross_section: {name}", port.name));
                        gdsf_types::PortBinding::Inherit
                    }),
            };
            interface.push(PortSpec {
                attributes: Default::default(),
                name: port.name.clone(),
                cross_section,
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
            schema_version: 1,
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

/// Derives the schematic and layout placements.
/// An `instance,port` key, as the route name spells it.
fn terminal_key(terminal: &DraftTerminal) -> String {
    match terminal {
        DraftTerminal::Instance { instance, port } => format!("{instance},{port}"),
        DraftTerminal::Interface(name) => name.clone(),
    }
}

/// The placements the document asks for, and the instances it leaves without one.
struct Derived {
    schematic: BTreeMap<String, Placement>,
    layout: BTreeMap<String, Placement>,
    relatives: BTreeMap<String, RelativePlacement>,
    unplaced: BTreeSet<String>,
}

const ORIGIN: Placement = Placement {
    origin: [0, 0],
    strans: None,
};

fn derive(draft: &Draft, resolver: Option<&dyn Resolver>) -> Derived {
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

    let links = Links::new(draft);
    let mut schematic = Facet::new(draft, &links, &schematic_anchors, SCHEMATIC_GAP);
    schematic.settle();
    let mut layout = Facet::new(draft, &links, &layout_anchors, 0.0);
    layout.settle();

    let unplaced: BTreeSet<String> = draft
        .instances
        .iter()
        .filter(|instance| {
            let name = &instance.name;
            !instance.skip && !layout.placed.contains_key(name) && !layout.hung.contains_key(name)
        })
        .map(|instance| instance.name.clone())
        .collect();

    // A component the links could not place (its ports cannot meet in a
    // quarter turn) sits at the origin, as gdsfactory leaves an unplaced
    // reference. A facet only gets it when the resolver supplied anchors for
    // that facet, so an unrealizable definition still stays unplaced.
    for name in &unplaced {
        for facet in [&mut schematic, &mut layout] {
            if facet.anchors.contains_key(name) {
                facet.placed.entry(name.clone()).or_insert(ORIGIN);
            }
        }
    }

    // A connection replaces a relative placement, of which the mirror stays.
    let mut relatives = draft.relatives.clone();
    relatives.retain(|name, relative| {
        relative.places_nothing() || !links.overridden.contains(name.as_str())
    });
    for name in &links.overridden {
        if !layout.placed.contains_key(*name) {
            let frame = RelativePlacement {
                mirror: Mirror::Flag(layout.mirrored(name)),
                ..RelativePlacement::default()
            };
            relatives.entry((*name).to_owned()).or_insert(frame);
        }
    }
    relatives.append(&mut layout.hung);

    Derived {
        schematic: schematic.placed,
        layout: layout.placed,
        relatives,
        unplaced,
    }
}

/// One link that places an instance, by names.
struct Attach<'a> {
    moved: &'a str,
    moved_port: &'a str,
    anchor: &'a str,
    anchor_port: &'a str,
}

/// The links that place an instance, and what they say about each one.
struct Links<'a> {
    all: Vec<Attach<'a>>,
    moved: BTreeSet<&'a str>,
    /// The instances whose own placement a link wins over.
    overridden: BTreeSet<&'a str>,
}

impl<'a> Links<'a> {
    fn new(draft: &'a Draft) -> Self {
        let mut links = Self {
            all: Vec::new(),
            moved: BTreeSet::new(),
            overridden: BTreeSet::new(),
        };
        let mut all = Vec::new();
        for link in draft.links.iter().filter(|link| link.places) {
            let Some(moved) = link.moved.instance() else {
                continue;
            };
            links.moved.insert(moved);
            let (Some(moved_port), Some(anchor), Some(anchor_port)) = (
                link.moved.port(),
                link.anchor.instance(),
                link.anchor.port(),
            ) else {
                continue;
            };
            // A link to an undeclared instance places nothing; net lowering
            // reports it (`Report::unknown_instances`).
            let base = gdsf_types::array_base(anchor);
            if !draft.instances.iter().any(|instance| instance.name == base) {
                continue;
            }
            if link.overrides {
                links.overridden.insert(moved);
            }
            let attach = Attach {
                moved,
                moved_port,
                anchor,
                anchor_port,
            };
            all.push((link.overrides, attach));
        }
        // Where a connection decides, a net has no say.
        links.all = all
            .into_iter()
            .filter(|(overrides, attach)| *overrides || !links.overridden.contains(attach.moved))
            .map(|(_, attach)| attach)
            .collect();
        links
    }
}

/// One facet's placements while the links are followed.
struct Facet<'a> {
    draft: &'a Draft,
    links: &'a Links<'a>,
    anchors: &'a BTreeMap<String, Vec<Anchor>>,
    gap: f64,
    placed: BTreeMap<String, Placement>,
    /// Instances attached behind a relative placement, which is only resolved
    /// when the cells are composed: they are relative to it in turn.
    hung: BTreeMap<String, RelativePlacement>,
}

impl<'a> Facet<'a> {
    fn new(
        draft: &'a Draft,
        links: &'a Links<'a>,
        anchors: &'a BTreeMap<String, Vec<Anchor>>,
        gap: f64,
    ) -> Self {
        Self {
            draft,
            links,
            anchors,
            gap,
            placed: BTreeMap::new(),
            hung: BTreeMap::new(),
        }
    }

    /// Places the instances: those with a placement of their own and the roots,
    /// then along the links, `A,p: B,q` moving A onto B.
    fn settle(&mut self) {
        for instance in &self.draft.instances {
            let name = instance.name.as_str();
            if self.links.overridden.contains(name) {
                continue;
            }
            if let Some(explicit) = self.explicit(name) {
                self.placed.insert(name.to_owned(), explicit);
            } else if !instance.skip
                && self.relative(name).is_none()
                && !self.links.moved.contains(name)
            {
                // A root sits at the origin, unanchored islands overlapping as
                // in gdsfactory.
                self.placed.insert(name.to_owned(), ORIGIN);
            }
        }
        loop {
            self.follow();
            // An instance whose links cannot attach it keeps its own placement.
            let own = self.links.overridden.iter().find_map(|&name| {
                let waits = self
                    .links
                    .all
                    .iter()
                    .any(|link| link.moved == name && !self.is_settled(link.anchor));
                (!waits && !self.is_settled(name) && !self.is_open(name))
                    .then(|| self.explicit(name))
                    .flatten()
                    .map(|explicit| (name, explicit))
            });
            // Links in a circle have no root: gdsfactory9 refuses them, here one
            // member anchors the rest.
            let Some((name, placement)) = own.or_else(|| {
                let name = self.links.all.iter().find_map(|link| self.circle(link))?;
                Some((name, self.explicit(name).unwrap_or(ORIGIN)))
            }) else {
                break;
            };
            self.placed.insert(name.to_owned(), placement);
        }
    }

    /// Attaches along the links until nothing more can be placed.
    fn follow(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            let links = self.links;
            for link in &links.all {
                if self.is_settled(link.moved) {
                    continue;
                }
                if let Some(&anchor) = self.placed.get(link.anchor) {
                    if let Some(placement) = self.attach(link, &anchor) {
                        self.placed.insert(link.moved.to_owned(), placement);
                        changed = true;
                    }
                } else if let Some(relative) = self.hang(link) {
                    self.hung.insert(link.moved.to_owned(), relative);
                    changed = true;
                }
            }
        }
    }

    /// Whether nothing knows the ports that a link of `name` joins, so that it
    /// is only attached when the cells are composed.
    fn is_open(&self, name: &str) -> bool {
        self.gap == 0.0
            && self.links.all.iter().any(|link| {
                link.moved == name
                    && !(self.anchors.contains_key(name) && self.anchors.contains_key(link.anchor))
            })
    }

    fn is_settled(&self, name: &str) -> bool {
        self.placed.contains_key(name) || self.relative(name).is_some()
    }

    /// The placement the document gives `name` in numbers.
    fn explicit(&self, name: &str) -> Option<Placement> {
        let explicit = self.draft.explicit.get(name)?;
        let units = self.draft.units;
        Some(Placement {
            origin: explicit.position.map(|value| round_dbu(value * units)),
            strans: Some(strans(explicit.rotation, explicit.mirror)),
        })
    }

    /// The relative placement that holds for `name`. One with no coordinates
    /// leaves the instance to its links.
    fn relative(&self, name: &str) -> Option<&RelativePlacement> {
        if let Some(hung) = self.hung.get(name) {
            return Some(hung);
        }
        self.draft
            .relatives
            .get(name)
            .filter(|relative| !relative.places_nothing() && !self.links.overridden.contains(name))
    }

    /// Whether the document mirrors `name`, which a link keeps.
    fn mirrored(&self, name: &str) -> bool {
        let explicit = self.draft.explicit.get(name);
        let relative = self.draft.relatives.get(name);
        explicit.is_some_and(|explicit| explicit.mirror)
            || relative.is_some_and(|relative| relative.mirror.is_on())
    }

    fn port(&self, instance: &str, port: &str) -> Option<&Anchor> {
        let ports = self.anchors.get(instance)?;
        ports.iter().find(|anchor| anchor.port == port)
    }

    /// `link.moved` behind its anchor's port, a quarter turn facing it.
    fn attach(&self, link: &Attach, anchor: &Placement) -> Option<Placement> {
        let (at, angle) = world_port(anchor, self.port(link.anchor, link.anchor_port)?);
        let moved = self.port(link.moved, link.moved_port)?;
        let strans = self.facing(link.moved, moved, angle)?;
        let turned = Placement {
            origin: [0, 0],
            strans: Some(strans),
        };
        let (offset, _) = world_port(&turned, moved);
        let (sin, cos) = angle.to_radians().sin_cos();
        Some(Placement {
            origin: [
                round_dbu(at[0] + self.gap * cos - offset[0]),
                round_dbu(at[1] + self.gap * sin - offset[1]),
            ],
            strans: Some(strans),
        })
    }

    /// `link.moved` with its port on the port of a relatively placed anchor.
    fn hang(&self, link: &Attach) -> Option<RelativePlacement> {
        let anchor = self.relative(link.anchor)?;
        let Mirror::Flag(mirror) = anchor.mirror else {
            return None;
        };
        let turned = Placement {
            origin: [0, 0],
            strans: Some(strans(anchor.rotation, mirror)),
        };
        let (_, angle) = world_port(&turned, self.port(link.anchor, link.anchor_port)?);
        let moved = self.port(link.moved, link.moved_port)?;
        let strans = self.facing(link.moved, moved, angle)?;
        let at = Coordinate::Anchor {
            instance: link.anchor.to_owned(),
            anchor: link.anchor_port.to_owned(),
        };
        Some(RelativePlacement {
            rotation: strans.angle,
            mirror: Mirror::Flag(strans.reflection),
            port: Some(link.moved_port.to_owned()),
            x: Some(at.clone()),
            y: Some(at),
            ..RelativePlacement::default()
        })
    }

    /// The quarter turn in which `port` of `name` faces the direction `angle`.
    fn facing(&self, name: &str, port: &Anchor, angle: f64) -> Option<Strans> {
        let mirror = self.mirrored(name);
        let own = if mirror { -port.angle } else { port.angle };
        [0.0, 90.0, 180.0, 270.0]
            .into_iter()
            .find(|quarter| normalise(own + quarter) == normalise(angle + 180.0))
            .map(|quarter| strans(quarter, mirror))
    }

    /// A member of the circle of unplaced instances that `link` leads into.
    fn circle(&self, link: &Attach<'a>) -> Option<&'a str> {
        let mut seen = BTreeSet::new();
        let mut name = link.anchor;
        while !self.is_settled(name) {
            if !seen.insert(name) {
                return Some(name);
            }
            name = self
                .links
                .all
                .iter()
                .find(|link| link.moved == name)?
                .anchor;
        }
        None
    }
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
