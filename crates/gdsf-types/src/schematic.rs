//! The schematic projection: module bodies of instances and nets.
//!
//! A [`Module`] has a logical [`Interface`] and an optional [`ModuleBody`] of
//! instances and nets. It carries no geometry, so it exists before anything is
//! laid out.

use std::collections::BTreeMap;

use crate::definition::{DefinitionId, Interface, Params, PortSpec};
use crate::model::Strans;
use crate::routing_graph::NetGraph;
use crate::symbols::Shape;
use crate::transform::Transform;

/// An optional placement hint for an instance (layout is not required).
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    /// Origin in database units.
    pub origin: [i32; 2],
    /// Placement transform, if any.
    pub strans: Option<Strans>,
}

/// A free text annotation on the schematic canvas. Presentation only:
/// it never appears in the layout facet and carries no connectivity.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Note {
    /// A name, unique within the circuit.
    pub id: String,
    /// The text, one line per `\n`.
    #[serde(default)]
    pub text: String,
    /// The top-left corner in schematic units.
    #[serde(default)]
    pub position: [i32; 2],
}

/// A route hint: a broad stroke, snapped to a **Manhattan line**, that gives a
/// route group's routes a rough **corridor** to run along. Presentation,
/// never geometry — like a [`Note`].
///
/// A hint belongs to exactly one [`RouteGroup`]; it is active whenever the
/// group's routes are planned.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sketch {
    /// A name, unique within the circuit.
    pub id: String,
    /// The stroke's centreline in database units, in draw order.
    /// Always serialized (no `skip`): a [`LayoutFacet`] rides in a `Module`,
    /// which the store postcard-encodes, and postcard cannot skip a field and
    /// read it back.
    #[serde(default)]
    pub points: Vec<[i32; 2]>,
    /// The stroke's width in database units: a hint is a broad band, not a
    /// hairline.
    #[serde(default = "default_sketch_width")]
    pub width: i32,
}

/// The default stroke width in database units (a broad band at the usual
/// 1 nm grid).
#[must_use]
pub fn default_sketch_width() -> i32 {
    2_000
}

/// A named **route group**: a set of nets in one circuit that route, reroute and
/// are steered as one thing. Membership is by net **name**, so
/// a group covers a net before it is routed and survives a materializer change;
/// a net is in **at most one** group.
///
/// A group owns one corridor [`Sketch`], active whenever the group's routes are
/// planned.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteGroup {
    /// A name, unique within the circuit.
    pub id: String,
    /// The user-facing name of the bus.
    pub name: String,
    /// The member net names, in bus order.
    #[serde(default)]
    pub nets: Vec<String>,
    /// The group's one routing hint, when it has one.
    #[serde(default)]
    pub sketch: Option<Sketch>,
}

/// Circuit-wide labels use named targets, independent of any file encoding.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetTextOffsets {
    #[serde(default)]
    pub nets: BTreeMap<String, [f64; 2]>,
    #[serde(default)]
    pub notes: BTreeMap<String, [f64; 2]>,
}

impl FacetTextOffsets {
    pub fn is_empty(&self) -> bool {
        self.nets.is_empty() && self.notes.is_empty()
    }

    pub fn clear(&mut self) {
        self.nets.clear();
        self.notes.clear();
    }
}

/// Where a schematic net flag is planted.
#[derive(Clone, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum FlagAnchor {
    /// Planted on an instance or circuit-interface port; follows its owner.
    Port(Terminal),
    /// Planted at a point on a drawn schematic wire.
    Point([i32; 2]),
}

/// A schematic net flag (connectivity by name).
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetFlag {
    pub anchor: FlagAnchor,
    /// Optional authored flag direction in degrees (0/90/180/270).
    /// `None` auto-faces outward from the port or perpendicular to the wire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle: Option<f64>,
}

/// Circuit-wide drawing data. Instance and port presentation live on their owners.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchematicFacet {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Note>,
    #[serde(default, skip_serializing_if = "FacetTextOffsets::is_empty")]
    pub text_offsets: FacetTextOffsets,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "schematic_networks_serde"
    )]
    pub networks: BTreeMap<String, NetGraph>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub flags: BTreeMap<String, Vec<NetFlag>>,
}

mod schematic_networks_serde {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::{GraphEdge, NetGraph, Reference, TapAnchor};

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SchematicGraphRepr {
        #[serde(default)]
        junctions: BTreeMap<String, [i32; 2]>,
        #[serde(default)]
        edges: Vec<GraphEdge>,
        #[serde(default)]
        materializer: Option<Reference>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        rippers: Vec<TapAnchor>,
    }

    pub fn serialize<S: Serializer>(
        networks: &BTreeMap<String, NetGraph>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let map: BTreeMap<&String, SchematicGraphRepr> = networks
            .iter()
            .map(|(name, graph)| {
                (
                    name,
                    SchematicGraphRepr {
                        junctions: graph.junctions.clone(),
                        edges: graph.edges.clone(),
                        materializer: graph.materializer.clone(),
                        rippers: graph.rippers.clone(),
                    },
                )
            })
            .collect();
        map.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<String, NetGraph>, D::Error> {
        let map = BTreeMap::<String, SchematicGraphRepr>::deserialize(deserializer)?;
        Ok(map
            .into_iter()
            .map(|(name, graph)| {
                (
                    name,
                    NetGraph {
                        junctions: graph.junctions,
                        edges: graph.edges,
                        materializer: graph.materializer,
                        rippers: graph.rippers,
                    },
                )
            })
            .collect())
    }
}

impl SchematicFacet {
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
            && self.text_offsets.is_empty()
            && self.networks.is_empty()
            && self.flags.is_empty()
    }
}

/// Offsets for one instance's own labels and its child-port labels.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct TextOffsets {
    #[serde(default)]
    pub labels: BTreeMap<String, [f64; 2]>,
    #[serde(default)]
    pub ports: BTreeMap<String, [f64; 2]>,
}

impl TextOffsets {
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.ports.is_empty()
    }
}

/// A coordinate a netlist writes for a placement: a number in microns, or a
/// **reference** to another instance's anchor — its port, or one of the bbox
/// keywords gdsfactory knows (`east`, `north`, `west`, `south`, and the corner
/// points `ne`, `sw`, …).
///
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Coordinate {
    /// A value in microns.
    Value(f64),
    /// `instance,anchor`.
    Anchor {
        /// The instance the coordinate reads from.
        instance: String,
        /// The port or bbox keyword on it.
        anchor: String,
    },
}

/// What a netlist asks of an instance's placement beyond a plain coordinate: the port whose position becomes the origin, the
/// rotation and mirror applied **before** the connection, and the coordinates
/// themselves — any of which may name another instance's anchor.
///
/// An instance with no coordinate at all is placed by its connection instead.
///
/// A `.pic.yml` placement's `mirror`, in gdsfactory's three spellings
/// (`read/from_yaml.py`): `true`/`false`, a **number** — which ignores its value
/// and reflects about the instance's own vertical line
/// (`dmirror_x(x=ref.x)`).
#[derive(Clone, Debug, PartialEq)]
pub enum Mirror {
    /// A numeric `mirror`: reflect about the instance's own vertical line. The
    /// number is ignored, as gdsfactory ignores it.
    OwnAxis(f64),
    /// `mirror: true` / `false`.
    Flag(bool),
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "Mirror", untagged)]
enum HumanReadableMirror {
    OwnAxis(f64),
    Flag(bool),
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "Mirror")]
enum BinaryMirror {
    OwnAxis(f64),
    Flag(bool),
}

impl serde::Serialize for Mirror {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            HumanReadableMirror::serialize(self, serializer)
        } else {
            BinaryMirror::serialize(self, serializer)
        }
    }
}

impl<'de> serde::Deserialize<'de> for Mirror {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            HumanReadableMirror::deserialize(deserializer)
        } else {
            BinaryMirror::deserialize(deserializer)
        }
    }
}

impl Default for Mirror {
    fn default() -> Self {
        Mirror::Flag(false)
    }
}

impl Mirror {
    /// Whether the placement is mirrored at all.
    #[must_use]
    pub fn is_on(&self) -> bool {
        !matches!(self, Mirror::Flag(false))
    }
}

#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RelativePlacement {
    /// Rotation in degrees, applied about the port's position.
    #[serde(default)]
    pub rotation: f64,
    /// The mirror gdsfactory's entry asks for ([`Mirror`]).
    #[serde(default)]
    pub mirror: Mirror,
    /// The port whose position becomes the origin.
    #[serde(default)]
    pub port: Option<String>,
    /// The origin's `x`, when the netlist writes one.
    #[serde(default)]
    pub x: Option<Coordinate>,
    /// The origin's `y`.
    #[serde(default)]
    pub y: Option<Coordinate>,
    /// The placed bbox's left edge.
    #[serde(default)]
    pub xmin: Option<Coordinate>,
    /// The placed bbox's right edge.
    #[serde(default)]
    pub xmax: Option<Coordinate>,
    /// The placed bbox's bottom edge.
    #[serde(default)]
    pub ymin: Option<Coordinate>,
    /// The placed bbox's top edge.
    #[serde(default)]
    pub ymax: Option<Coordinate>,
    /// A last nudge in x, in microns.
    #[serde(default)]
    pub dx: f64,
    /// A last nudge in y, in microns.
    #[serde(default)]
    pub dy: f64,
}

impl RelativePlacement {
    /// Whether no **coordinate** is asked: a placement that names only a port
    /// (or nothing at all) is the connection's to derive, and its port then
    /// only fixes the frame the rotation and mirror act in.
    #[must_use]
    pub fn places_nothing(&self) -> bool {
        self.x.is_none()
            && self.y.is_none()
            && self.xmin.is_none()
            && self.xmax.is_none()
            && self.ymin.is_none()
            && self.ymax.is_none()
            && self.dx == 0.0
            && self.dy == 0.0
    }
}

/// Circuit-wide physical routes, groups and labels. Instances own placements.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutFacet {
    /// Physical routing graphs, keyed by logical net name.
    #[serde(default)]
    pub networks: BTreeMap<String, NetGraph>,
    /// Named sets of nets that route together.
    #[serde(default)]
    pub route_groups: Vec<RouteGroup>,
    /// Offsets for circuit-wide layout labels. Instance labels live on their owner.
    #[serde(default)]
    pub text_offsets: FacetTextOffsets,
}

impl LayoutFacet {
    /// Whether nothing is placed or routed (so the facet can be omitted).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.networks.is_empty() && self.route_groups.is_empty() && self.text_offsets.is_empty()
    }

    /// The route group that holds the net named `net`, if any.
    #[must_use]
    pub fn group_of_net(&self, net: &str) -> Option<&RouteGroup> {
        self.route_groups
            .iter()
            .find(|group| group.nets.iter().any(|name| name == net))
    }
}

/// The physical geometry of a module's layout facet: every placed instance's
/// realized drawing (given by `drawing`) under its layout transform, plus each
/// route as its materializer draws it (given by `route_drawing`). This is what
/// the physical facet realizes to; an
/// unplaced instance contributes nothing.
#[must_use]
pub fn layout_shapes(
    module: &Module,
    drawing: impl Fn(DefinitionId, &Params) -> Vec<Shape>,
    route_drawing: impl Fn(&NetGraph) -> Vec<Shape>,
) -> Vec<Shape> {
    let mut shapes = Vec::new();
    for instance in &module.body.instances {
        let Some(placement) = instance.layout.as_ref() else {
            continue;
        };
        let transform =
            Transform::from_strans(&placement.strans.unwrap_or_default(), placement.origin);
        for mut shape in drawing(instance.definition, &instance.params) {
            for point in &mut shape.points {
                *point = transform.apply_f(*point);
            }
            shapes.push(shape);
        }
    }
    for route in module.layout.networks.values() {
        shapes.extend(route_drawing(route));
    }
    shapes
}

/// An instance's **array reference**: the repetition a placement carries. gdsfactory's `Aref`, and what a `.pic.yml` `array:` block
/// is. The pitches are microns.
///
/// An array reference is **not** an array pcell. It repeats the instance in a
/// grid **without a wrapper cell**; `components.array` is a different component
/// that wraps a repetition in a cell of its own, and an instance of it is an
/// ordinary reference.
///
/// A schematic may **render** the repetition as a grid of symbols, as a
/// rendering choice rather than a model fact.
///
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Array {
    /// Columns (`na`).
    pub columns: i16,
    /// Rows (`nb`).
    pub rows: i16,
    /// Column pitch, in microns — gdsfactory's netlist spelling.
    pub column_pitch: f64,
    /// Row pitch, in microns.
    pub row_pitch: f64,
}

impl Default for Array {
    fn default() -> Self {
        Array {
            columns: 1,
            rows: 1,
            column_pitch: 0.0,
            row_pitch: 0.0,
        }
    }
}

impl Array {
    /// Whether the instance is a plain (unrepeated) reference.
    #[must_use]
    pub fn is_single(&self) -> bool {
        self.columns <= 1 && self.rows <= 1
    }

    /// Every element's 1-based `(row, column)`, row by row — the grid an editor
    /// renders and routes against. The element port names spell the same
    /// indices ([`element_port`](Self::element_port)), so enumeration lives here
    /// once instead of being re-derived per facet.
    pub fn elements(&self) -> impl Iterator<Item = (i16, i16)> + '_ {
        let rows = self.rows.max(1);
        let columns = self.columns.max(1);
        (1..=rows).flat_map(move |row| (1..=columns).map(move |column| (row, column)))
    }

    /// The `(x, y)` pitch in the store's database units, from the micron
    /// pitches. One conversion, so the SDK and the editor cannot disagree.
    #[must_use]
    pub fn pitch_in_dbu(&self, dbu_per_um: f64) -> [f64; 2] {
        [self.column_pitch * dbu_per_um, self.row_pitch * dbu_per_um]
    }

    /// Split an element port name (`o2_2_3`) into the child's port (`o2`) and the
    /// 1-based `(column, row)`. `None` when the name is not an element port of
    /// this array.
    ///
    /// An array reference's port is named by its element — the index *is* the
    /// port — so this is what resolves one.
    ///
    #[must_use]
    pub fn element_port<'a>(&self, name: &'a str) -> Option<(&'a str, i16, i16)> {
        if self.is_single() {
            return None;
        }
        let (base, column) = name.rsplit_once('_')?;
        let (base, row) = base.rsplit_once('_')?;
        let column: i16 = column.parse().ok()?;
        let row: i16 = row.parse().ok()?;
        if column < 1 || column > self.columns.max(1) || row < 1 || row > self.rows.max(1) {
            return None;
        }
        Some((base, column, row))
    }
}

/// An instance of a definition, owning its schematic and physical presentation.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Instance {
    /// Instance name, unique within the module.
    pub name: String,
    /// The definition instantiated.
    pub definition: DefinitionId,
    /// Parameter values.
    pub params: Params,
    /// The instance's **array reference** ([`Array`]): a repeated placement with
    /// no wrapper cell. `1x1` is a plain reference.
    #[serde(default)]
    pub array: Array,
    /// The parameter this instance shows as its **headline**, or `None` for the
    /// first declared one.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub headline: Option<String>,
    /// Whether the instance is **virtual**: part of the connectivity but not
    /// placed or drawn.
    #[serde(default)]
    pub virtual_: bool,
    /// Whether the instance is **pinned to the canvas**: a drag on it selects
    /// instead of moving it. It is part of the circuit file, so a pinned part
    /// stays pinned across a save and reload.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub pinned: bool,
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub schematic: Option<Placement>,
    #[serde(default)]
    pub layout: Option<Placement>,
    #[serde(default)]
    pub relative: Option<RelativePlacement>,
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub schematic_text_offsets: TextOffsets,
    #[serde(default)]
    pub layout_text_offsets: TextOffsets,
}

/// One end of a net: an interface port, an instance port, or an explicit open.
#[derive(Clone, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum Terminal {
    /// A port on the enclosing module's interface.
    Interface(String),
    /// A port on an instance.
    Port {
        /// Instance name.
        instance: String,
        /// Port name.
        port: String,
    },
    /// Deliberately unconnected.
    Open,
    /// An explicit ground: a net's reference terminal, contributing no port or
    /// cross-section (so it never affects the net's compatibility). Appended
    /// last, so the existing variants keep their postcard indices and no
    /// store-format bump is needed.
    Ground,
    /// A global net such as `VDD`: one net across every level of the hierarchy
    /// in electrical simulation. Ground names (`0`, `GND`,
    /// `Ground`) canonicalize to [`Terminal::Ground`] at construction.
    Global(String),
    /// An explicit tap onto a slice of a wider bus net.
    Tap {
        /// The bus net being tapped.
        bus: String,
        /// The slice of indices taken from `bus` (`7:4` or `3`).
        slice: crate::bus::BusSlice,
    },
}

/// Whether a name denotes electrical ground (`0`, `gnd`, `ground`, ASCII
/// case-insensitive).
#[must_use]
pub fn is_ground_name(name: &str) -> bool {
    name == "0" || name.eq_ignore_ascii_case("gnd") || name.eq_ignore_ascii_case("ground")
}

/// Canonical reference terminal for a global net name: ground names become
/// [`Terminal::Ground`] at construction so downstream code never compares
/// magic strings.
#[must_use]
pub fn canonical_global_terminal(name: &str) -> Terminal {
    if is_ground_name(name) {
        Terminal::Ground
    } else {
        Terminal::Global(name.to_owned())
    }
}

/// The global net name carried by `net`, if any.
#[must_use]
pub fn global_of(net: &ModuleNet) -> Option<&str> {
    net.terminals.iter().find_map(|terminal| match terminal {
        Terminal::Global(name) => Some(name.as_str()),
        _ => None,
    })
}

/// Whether `net` carries an explicit [`Terminal::Ground`].
#[must_use]
pub fn is_grounded(net: &ModuleNet) -> bool {
    net.terminals
        .iter()
        .any(|terminal| matches!(terminal, Terminal::Ground))
}

/// A named, instance-scoped net.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModuleNet {
    /// Net name.
    pub name: String,
    /// Connected terminals.
    pub terminals: Vec<Terminal>,
}

/// The schematic body of a module.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ModuleBody {
    /// Instances, in order.
    pub instances: Vec<Instance>,
    /// Nets, in order.
    pub nets: Vec<ModuleNet>,
}

/// A module: an interface plus an optional schematic body. No geometry.
#[derive(Clone, PartialEq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Module {
    /// Module name.
    pub name: String,
    /// Logical interface.
    pub interface: Interface,
    /// Instances and nets.
    pub body: ModuleBody,
    /// Free text annotations on the schematic canvas, in order. Shared fields
    /// are written even when empty for postcard storage; only NoSchematic
    /// explicitly omits presentation fields.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub notes: Vec<Note>,
    /// Circuit-wide schematic label offsets, keyed by net or note name.
    /// Instance and port offsets live on their owner.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub text_offsets: FacetTextOffsets,
    /// Complete schematic graphs. Always serialized for postcard storage.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub networks: BTreeMap<String, NetGraph>,
    /// Schematic net flags keyed by net name. Always serialized
    /// for postcard storage; omitted by `NoSchematic`.
    #[serde(default, skip_serializing_if = "crate::circuit::omit_schematic")]
    pub flags: BTreeMap<String, Vec<NetFlag>>,
    /// Circuit-wide physical routes, groups and labels.
    #[serde(default)]
    pub layout: LayoutFacet,
}

impl Module {
    /// Expands every bus and explicit tap into scalar per-wire ports, pins and
    /// nets.
    ///
    /// An interface bus becomes one [`PortSpec`] per wire on the bus's
    /// cross-section, pins list the expanded wire ports, and nets become the
    /// per-wire nets ([`crate::bus::bus_nets`]), and an iterated instance
    /// (`inv[15:0]`) becomes its scalar copies. Layout
    /// composition, netlisting and simulation consume this form; schematic
    /// drawings (which draw the buses) are omitted.
    #[must_use]
    pub fn bus_blast(&self) -> Module {
        let mut module = self.clone();
        module.interface.ports = self
            .interface
            .ports
            .iter()
            .flat_map(|spec| {
                crate::bus::wires(&spec.name)
                    .into_iter()
                    .map(|name| PortSpec {
                        name,
                        ..spec.clone()
                    })
            })
            .collect();
        for pin in &mut module.interface.pins {
            pin.ports = pin
                .ports
                .iter()
                .flat_map(|port| crate::bus::wires(port))
                .collect();
        }
        module.body.nets = crate::bus::bus_nets(&self.body.nets);
        // An iterated instance (`inv[15:0]`) becomes its scalar
        // copies, each with the parent's definition, parameters and placements.
        module.body.instances = self
            .body
            .instances
            .iter()
            .flat_map(|instance| {
                crate::bus::instance_copies(&instance.name)
                    .into_iter()
                    .map(move |name| Instance {
                        name,
                        ..instance.clone()
                    })
            })
            .collect();
        module.networks.clear();
        module
    }

    /// A computed view for placement algorithms and snapshots, not separate storage.
    pub fn placements(&self, layout: bool) -> BTreeMap<String, Placement> {
        self.body
            .instances
            .iter()
            .filter_map(|instance| {
                let placement = if layout {
                    instance.layout
                } else {
                    instance.schematic
                }?;
                Some((instance.name.clone(), placement))
            })
            .collect()
    }

    pub fn instance(&self, name: &str) -> Option<&Instance> {
        self.body
            .instances
            .iter()
            .find(|instance| instance.name == name)
    }

    pub fn instance_mut(&mut self, name: &str) -> Option<&mut Instance> {
        self.body
            .instances
            .iter_mut()
            .find(|instance| instance.name == name)
    }

    pub fn text_offset(
        &self,
        kind: &str,
        owner: &str,
        field: &str,
        layout: bool,
    ) -> Option<[f64; 2]> {
        match kind {
            "component" | "port" => {
                let instance = self.instance(owner)?;
                let offsets = if layout {
                    &instance.layout_text_offsets
                } else {
                    &instance.schematic_text_offsets
                };
                if kind == "component" {
                    offsets.labels.get(field).copied()
                } else {
                    offsets.ports.get(field).copied()
                }
            }
            "interface" => {
                let port = self
                    .interface
                    .ports
                    .iter()
                    .find(|port| port.name == owner)?;
                if layout {
                    port.layout_text_offset
                } else {
                    port.text_offset
                }
            }
            "net" if field == "name" => {
                let offsets = if layout {
                    &self.layout.text_offsets
                } else {
                    &self.text_offsets
                };
                offsets.nets.get(owner).copied()
            }
            "note" if field == "text" => {
                let offsets = if layout {
                    &self.layout.text_offsets
                } else {
                    &self.text_offsets
                };
                offsets.notes.get(owner).copied()
            }
            _ => None,
        }
    }

    pub fn set_text_offset(
        &mut self,
        kind: &str,
        owner: &str,
        field: &str,
        layout: bool,
        offset: Option<[f64; 2]>,
    ) {
        let offsets = match kind {
            "component" | "port" => {
                let Some(instance) = self.instance_mut(owner) else {
                    return;
                };
                let offsets = if layout {
                    &mut instance.layout_text_offsets
                } else {
                    &mut instance.schematic_text_offsets
                };
                if kind == "component" {
                    &mut offsets.labels
                } else {
                    &mut offsets.ports
                }
            }
            "interface" => {
                if let Some(port) = self
                    .interface
                    .ports
                    .iter_mut()
                    .find(|port| port.name == owner)
                {
                    if layout {
                        port.layout_text_offset = offset;
                    } else {
                        port.text_offset = offset;
                    }
                }
                return;
            }
            "net" if field == "name" => {
                let offsets = if layout {
                    &mut self.layout.text_offsets
                } else {
                    &mut self.text_offsets
                };
                if let Some(offset) = offset {
                    offsets.nets.insert(owner.to_owned(), offset);
                } else {
                    offsets.nets.remove(owner);
                }
                return;
            }
            "note" if field == "text" => {
                let offsets = if layout {
                    &mut self.layout.text_offsets
                } else {
                    &mut self.text_offsets
                };
                if let Some(offset) = offset {
                    offsets.notes.insert(owner.to_owned(), offset);
                } else {
                    offsets.notes.remove(owner);
                }
                return;
            }
            _ => return,
        };
        if let Some(offset) = offset {
            offsets.insert(field.to_owned(), offset);
        } else {
            offsets.remove(field);
        }
    }
}

/// Builds a [`Module`] incrementally.
#[derive(Default)]
pub struct ModuleBuilder {
    module: Module,
}

impl ModuleBuilder {
    /// A new, empty module.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        ModuleBuilder {
            module: Module {
                name: name.into(),
                interface: Interface::default(),
                body: ModuleBody::default(),
                notes: Vec::new(),
                text_offsets: FacetTextOffsets::default(),
                networks: BTreeMap::new(),
                flags: BTreeMap::new(),
                layout: LayoutFacet::default(),
            },
        }
    }

    /// Adds an interface port.
    #[must_use]
    pub fn port(mut self, spec: PortSpec) -> Self {
        self.module.interface.ports.push(spec);
        self
    }

    /// Adds an interface pin: a named group of ports.
    #[must_use]
    pub fn pin(mut self, pin: crate::definition::Pin) -> Self {
        self.module.interface.pins.push(pin);
        self
    }

    /// Adds an instance.
    #[must_use]
    pub fn place(
        mut self,
        name: impl Into<String>,
        definition: DefinitionId,
        params: Params,
    ) -> Self {
        self.module.body.instances.push(Instance {
            virtual_: false,
            name: name.into(),
            definition,
            params,
            array: Array::default(),
            headline: None,
            pinned: false,
            schematic: None,
            layout: None,
            relative: None,
            schematic_text_offsets: TextOffsets::default(),
            layout_text_offsets: TextOffsets::default(),
        });
        self
    }

    /// Adds an instance with a schematic placement.
    #[must_use]
    pub fn place_at(
        mut self,
        name: impl Into<String>,
        definition: DefinitionId,
        params: Params,
        placement: Placement,
    ) -> Self {
        let name = name.into();
        self.module.body.instances.push(Instance {
            name,
            definition,
            params,
            array: Array::default(),
            headline: None,
            virtual_: false,
            pinned: false,
            schematic: Some(placement),
            layout: None,
            relative: None,
            schematic_text_offsets: TextOffsets::default(),
            layout_text_offsets: TextOffsets::default(),
        });
        self
    }

    /// Adds a named net over the given terminals.
    #[must_use]
    pub fn net(mut self, name: impl Into<String>, terminals: Vec<Terminal>) -> Self {
        self.module.body.nets.push(ModuleNet {
            name: name.into(),
            terminals,
        });
        self
    }

    /// Connects two terminals on a net named after the source.
    #[must_use]
    pub fn connect(self, name: impl Into<String>, a: Terminal, b: Terminal) -> Self {
        self.net(name, vec![a, b])
    }

    /// Finishes the module.
    #[must_use]
    pub fn build(self) -> Module {
        self.module
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_route_becomes_one_polygon_per_band() {
        use crate::cross_section::{Band, CrossSection};
        use crate::routing::materialize_polygons;
        let profile = CrossSection::new("strip", vec![Band::new(1, 0, -10, 10)]);
        let shapes = materialize_polygons(&[[0, 0], [100, 0], [100, 50]], &profile);
        assert_eq!(shapes.len(), 1);
        assert!(shapes[0].closed);
        let ys: Vec<f64> = shapes[0].points.iter().map(|point| point[1]).collect();
        assert!(ys.contains(&-10.0) && ys.contains(&10.0), "{ys:?}");
        // A degenerate spine yields nothing.
        assert!(materialize_polygons(&[[0, 0]], &profile).is_empty());
        assert!(materialize_polygons(&[[0, 0], [0, 0]], &profile).is_empty());
    }

    #[test]
    fn the_layout_facet_places_instances_and_routes() {
        use crate::definition::definition_id;
        let mut module = Module {
            name: "c".to_owned(),
            ..Module::default()
        };
        module.body.instances.push(Instance {
            name: "a".to_owned(),
            definition: definition_id("x"),
            params: Params::new(),
            array: Array::default(),
            headline: None,
            virtual_: false,
            pinned: false,
            schematic: None,
            layout: None,
            relative: None,
            schematic_text_offsets: TextOffsets::default(),
            layout_text_offsets: TextOffsets::default(),
        });
        module.instance_mut("a").unwrap().layout = Some(Placement {
            origin: [100, 200],
            strans: None,
        });
        module.layout.networks.insert(
            "n".to_owned(),
            crate::NetGraph::between(
                Terminal::Port {
                    instance: "a".to_owned(),
                    port: "o1".to_owned(),
                },
                Terminal::Port {
                    instance: "a".to_owned(),
                    port: "o2".to_owned(),
                },
                vec![[50, 0]],
                Some(crate::routing::builtin_materializer_reference()),
            ),
        );
        let square = Shape {
            layer: None,
            filled: false,
            points: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
            closed: true,
        };
        let route_shape = Shape {
            layer: None,
            filled: false,
            points: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 50.0]],
            closed: true,
        };
        let shapes = layout_shapes(
            &module,
            |_, _| vec![square.clone()],
            |_| vec![route_shape.clone()],
        );
        // The instance square, translated, plus the route's shape.
        assert_eq!(shapes.len(), 2);
        assert!(
            shapes[0].points.contains(&[100.0, 200.0]),
            "{:?}",
            shapes[0]
        );
        assert_eq!(shapes[1].points, route_shape.points);
    }
}
