//! A cell under construction: the builder every authoring front end uses.
//!
//! Everything here is in database units. A binding (the Python extension)
//! converts its own units at its boundary and holds no geometry logic.
//!
//! A component has shapes, ports and placed references. A placed reference
//! keeps a summary of its child (cell name, key, ports, bounds), so a cell can
//! read where a child's ports ended up and connect references by their ports
//! the way gdsfactory does.

use gdsf_types::ports::normalize_port_angle;
use gdsf_types::{
    cell_name, definition_id, parse_cell_name, try_extrude, Aref, Bbox, Boundary, Cell, CellId,
    CellKey, CircuitFile, CrossSection, DefinitionId, Element, GdsBox, Info, Instance, LayoutFacet,
    Module, ModuleBody, ModuleNet, Node, Params, Path, Pin, Port, PortSpec, Property, Realization,
    Reference, Sref, Terminal, Text, Units,
};

use crate::placement::{is_on_grid, kfactory_mirror, on_grid, Placement};
use crate::SdkError;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub(crate) mod import;

/// A `(from, to)` layer pair mapping used by the layer remap operations.
pub type LayerMapping = ((i16, i16), (i16, i16));

/// A placed label: its text, origin, layer and text type.
pub type InstanceLabel = (String, [i32; 2], i16, i16);

/// Computed hulls of stored cells, shared across lookup hits and keyed by content key.
#[derive(Default)]
pub struct HullCache {
    revision: u64,
    leaves: HashMap<u64, HullSlot>,
}

type HullSlot = Arc<std::sync::OnceLock<Vec<[i32; 2]>>>;

/// A cell under construction: its shapes, ports and references to child
/// components, plus the identity it is stored under.
#[derive(Clone, Debug, Default)]
pub struct Component {
    name: String,
    /// The gdsfactory name this component shows:
    /// `<leaf>_<params>`, set where the store is at hand. `None` for a
    /// hand-built or imported cell, whose `name` is whatever was given.
    ///
    display: Option<String>,
    key: u64,
    elements: Vec<Element>,
    ports: Vec<Port>,
    /// The interface pins: named groups of ports,
    /// recorded into the interface like the ports.
    pins: Vec<Pin>,
    /// Derived metadata. It is written into the stored cell
    /// and read back with it, so a consumer can read a child's info.
    ///
    info: Info,
    placed: Vec<Placed>,
    dependencies: Vec<u64>,
    reference: Option<Reference>,
    revision: u64,
    /// The stored bounds of a component read from the store, until it is
    /// changed: its children are not loaded, so this is the only way to know.
    stored_bbox: Option<Bbox>,
    /// The recorded connect intents: the intent to join two
    /// ports exists for one moment — inside `connect` — and nowhere later, so
    /// it is recorded there and closed into nets when the circuit is projected.
    ///
    connects: Vec<ConnectIntent>,
    /// The linked ports the last `clear_ports` removed, with the connect
    /// intents that named them. They are kept apart from
    /// `connects`, so a cleared port's links go with it, and only so a port
    /// added later where one of them was takes its links: gdsfactory links a
    /// port to a reference's port by where the two are.
    ///
    cleared: Vec<ClearedPort>,
    /// A circuit this component was built from by composition:
    /// when present it is the projected circuit, so a component composed from
    /// a `CircuitFile` still reports that circuit rather than the geometry it
    /// happened to draw.
    adopted: Option<Recorded>,
    /// Bare (undeclared) children this component places, by cell name, so
    /// `flatten`/`write`/publish resolve a child that is not a stored or staged
    /// cell (a component built in memory, not returned by a `@cell`).
    /// Transient: never stored, never serialized.
    in_memory: Arc<HashMap<String, Cell>>,
    imports: Vec<Arc<import::ImportedLayout>>,
    origin: Option<Arc<(String, Cell)>>,
    /// The store grid this component's database units are on: the 1 nm grid by default, the store's recorded units when the
    /// component was read from one. `circuit` converts the component's
    /// database-unit array pitches to microns with it.
    ///
    units: Units,
    /// Only this leaf’s slot, never the entire store cache.
    stored_hull: Option<HullSlot>,
}

/// A placed reference: which element it is, what it places, and where.
#[derive(Clone, Debug)]
struct Placed {
    element: usize,
    /// The explicit name set on the reference, or `None` when it is unnamed
    /// and reads back under its derived name.
    ///
    name: Option<String>,
    child: Child,
    placement: Placement,
    array: Array,
    /// A tombstone: the reference was removed (or absorbed), so its `Instance`
    /// handle raises and every read skips it, while the slot stays put and every
    /// later handle keeps its index.
    ///
    removed: bool,
    /// Placed **exactly on purpose** (issue #29): by
    /// `add_ref_off_grid` or a `connect` to an exact port. Such a reference
    /// stays a live reference at its exact transform and makes the component
    /// off grid; any other off-grid one is baked when the cell returns.
    ///
    exact: bool,
}

impl Placed {
    fn bounds(&self) -> Bbox {
        let at = |offset| {
            let placement = self.placement.compose(&Placement::translation(offset));
            placed_bbox(&placement, &self.child, self.exact)
        };
        let a = self.array;
        if a.is_single() {
            return at(a.offset(0, 0));
        }
        let last = a.offset(a.columns - 1, a.rows - 1);
        // Only axis-aligned steps keep each coordinate monotone through rounding.
        if a.column[1] == 0.0
            && a.row[0] == 0.0
            && last.into_iter().all(f64::is_finite)
            && self.placement.mag.abs() <= f64::from(i32::MAX)
            && self.placement.origin.into_iter().all(f64::is_finite)
            && self.placement.angle.is_finite()
        {
            let ends = at(a.offset(0, 0)).union(at(last));
            if a.rows == 1 || a.columns == 1 {
                return ends;
            }
            return ends
                .union(at(a.offset(a.columns - 1, 0)))
                .union(at(a.offset(0, a.rows - 1)));
        }
        a.offsets()
            .fold(Bbox::EMPTY, |bbox, (x, y)| bbox.union(at([x, y])))
    }
}

/// The GDS property attribute gdsfactory names an instance with
/// (`PROPID.NAME`), a `PROPATTR 0` on the `Sref`/`Aref`.
///
const PROP_NAME: i16 = 0;

/// How a placed reference repeats its child: one `Sref` when
/// 1x1, else an `Aref` with two step vectors in the reference's local frame
/// (database units). Imported arrays need not be rectangular.
#[derive(Clone, Copy, Debug)]
struct Array {
    columns: i16,
    rows: i16,
    column: [f64; 2],
    row: [f64; 2],
}

impl Array {
    fn rectangular(columns: i16, rows: i16, column_pitch: f64, row_pitch: f64) -> Self {
        Self {
            columns: columns.max(1),
            rows: rows.max(1),
            column: [column_pitch, 0.0],
            row: [0.0, row_pitch],
        }
    }

    fn from_aref(aref: &mut Aref, placement: &Placement) -> Self {
        let inverse = placement.inverse();
        let (column, row) = aref.step_vectors();
        let mut array = Self {
            columns: aref.colrow.0.max(1),
            rows: aref.colrow.1.max(1),
            column: inverse.linear(column),
            row: inverse.linear(row),
        };
        // Some writers call the rows of a quarter-turned array its columns.
        // Exchange only exactly reversed axes: even one DBU of skew matters.
        let aligned = |column_axis, row_axis| {
            (array.columns <= 1 || array.column[row_axis] == 0.0)
                && (array.rows <= 1 || array.row[column_axis] == 0.0)
        };
        if aref.xy.len() == 6 && !aligned(0, 1) && aligned(1, 0) {
            std::mem::swap(&mut array.columns, &mut array.rows);
            std::mem::swap(&mut array.column, &mut array.row);
            aref.colrow = (array.columns, array.rows);
            aref.xy.swap(2, 4);
            aref.xy.swap(3, 5);
        }
        array
    }

    fn is_single(self) -> bool {
        self.columns <= 1 && self.rows <= 1
    }

    fn offset(self, column: i16, row: i16) -> [f64; 2] {
        [0, 1].map(|i| f64::from(column) * self.column[i] + f64::from(row) * self.row[i])
    }

    /// The offset of each element in the reference's local frame, columns first.
    fn offsets(self) -> impl Iterator<Item = (f64, f64)> {
        (0..self.columns)
            .flat_map(move |column| (0..self.rows).map(move |row| self.offset(column, row).into()))
    }
}

/// What a reference needs to know about its child.
#[derive(Clone, Debug)]
struct Child {
    cell_name: String,
    /// The child's gdsfactory name, when it had one at placement: it carries the **settings**, which a derived instance
    /// name needs — two children of one factory with different parameters are
    /// both placed, and the definition's leaf alone makes them collide.
    ///
    display_name: Option<String>,
    ports: Arc<[Port]>,
    /// None until the child has been loaded. Empty cells have known bounds.
    bbox: Option<Bbox>,
    /// The convex hull of the child's geometry (issue #29), so a reference
    /// turned off the quarter turns is bounded by what it draws, not by its
    /// turned box. Empty when unknown: the turned box is used.
    ///
    hull: Vec<[i32; 2]>,
    /// The child's text elements, for a recursive `get_labels`.
    labels: Vec<(String, [i32; 2], i16, i16)>,
    /// The definition reference the child was realized from, if it has one:
    /// the instance's definition name and parameters in the recorded circuit.
    /// A raw or imported child has none, and is reported.
    reference: Option<Reference>,
}

/// What a placed reference needs from its child after loading it.
struct ChildSummary {
    ports: Arc<[Port]>,
    bbox: Bbox,
    hull: Vec<[i32; 2]>,
    labels: Vec<(String, [i32; 2], i16, i16)>,
}

/// A handle to a reference placed in a [`Component`], returned by
/// [`Component::add_ref`]: an index, valid for that component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceId(usize);

impl InstanceId {
    /// The handle's index, for a binding to keep.
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }

    /// The handle with index `index`.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        Self(index)
    }
}

/// A side of a reference's bounds, for gdsfactory's bound setters
/// (`ref.xmin = …`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The left edge.
    Xmin,
    /// The right edge.
    Xmax,
    /// The bottom edge.
    Ymin,
    /// The top edge.
    Ymax,
    /// The centre's x (gdsfactory's `x`).
    X,
    /// The centre's y (gdsfactory's `y`).
    Y,
}

/// How `connect` checks the two ports, as gdsfactory's `connect` does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConnectOptions {
    /// Connect mirrored (KLayout's `M90` instead of `R180`).
    pub mirror: bool,
    /// Allow ports of different core widths.
    pub allow_width_mismatch: bool,
    /// Allow ports on different core layers.
    pub allow_layer_mismatch: bool,
    /// Allow ports of different types (domains).
    pub allow_type_mismatch: bool,
}

/// The remote end of a recorded connect.
///
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Remote {
    /// A port on the enclosing component's interface (`ref.connect("o2",
    /// c.ports["o1"])`), or a copied interface port (`c.add_port("o1",
    /// port=ref["o2"])`).
    Interface(String),
    /// A port on another reference.
    Instance(InstanceId, String),
    /// A port that is neither a parent port nor a reference port; it is
    /// reported, never carried.
    Unknown(String),
}

/// How a recorded connection was established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectKind {
    /// Abutted by `connect` or promoted by `add_port`: stale when the two
    /// ports no longer coincide.
    Abutted,
    /// Joined by a route at these port positions: stale only when either end
    /// moves away from where the route met it.
    Routed(Option<([i32; 2], [i32; 2])>),
}

/// One recorded connect: two terminals joined by `connect`, `add_port`, or a
/// route.
///
#[derive(Clone, Debug)]
pub struct ConnectIntent {
    /// One end of the recorded connection.
    pub first: Remote,
    /// The other end of the recorded connection.
    pub remote: Remote,
    /// Whether the ends were abutted or routed together.
    pub kind: ConnectKind,
}

/// A port `clear_ports` removed, and the connect intents that named it as an
/// interface port.
#[derive(Clone, Debug)]
struct ClearedPort {
    /// The name the port had.
    name: String,
    /// Where the port was.
    position: [i32; 2],
    /// The way the port faced, in degrees.
    angle: f64,
    /// The intents with an `Interface(name)` end.
    links: Vec<ConnectIntent>,
}

/// What a component → circuit projection could not carry.
///
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CircuitReport {
    /// The cell's own shapes, which a circuit cannot express.
    pub own_shapes: usize,
    /// Instances that are array references (deferred to their own record).
    pub arrays: Vec<String>,
    /// Instances scaled by a magnification other than 1.
    pub scaled: Vec<String>,
    /// Instances whose child carries no definition reference.
    pub unresolved: Vec<String>,
    /// Recorded nets whose ends no longer coincide (a move after a connect).
    pub stale_nets: Vec<String>,
    /// Connect targets that were neither a parent port nor a reference port.
    pub unknown_targets: Vec<String>,
}

impl CircuitReport {
    /// Whether nothing was dropped.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.own_shapes == 0
            && self.arrays.is_empty()
            && self.scaled.is_empty()
            && self.unresolved.is_empty()
            && self.stale_nets.is_empty()
            && self.unknown_targets.is_empty()
    }
}

/// Why a reference operation failed.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ComponentError {
    /// A placement cannot produce a valid physical aperture on the grid.
    #[error("invalid port magnification or scaled profile outside the database grid")]
    InvalidPortScale,
    /// A setback would leave no usable path, or cannot be applied to the band.
    #[error("invalid extrusion inset: use a constant band and leave a nonempty path on the grid")]
    InvalidInset,
    /// A folded band could not be represented on the database grid.
    #[error("cannot resolve snapped extrusion: {0}")]
    InvalidSweep(&'static str),
    /// No reference has that handle.
    #[error("no reference {0} in this component")]
    NoInstance(usize),
    /// The child has no port of that name.
    #[error("{child} has no port {port:?}; it has {known}")]
    NoPort {
        /// The child's cell name.
        child: String,
        /// The port asked for.
        port: String,
        /// The ports it has.
        known: String,
    },
    /// The two ports differ in what `connect` checks.
    #[error(
        "cannot connect {port:?} to {other:?}: {what} differ ({detail}); allow it with {flag}"
    )]
    Mismatch {
        /// This reference's port.
        port: String,
        /// The port it connects to.
        other: String,
        /// What differs: width, layer or type.
        what: &'static str,
        /// The two values.
        detail: String,
        /// The option that allows it.
        flag: &'static str,
    },
    /// The two facing ports put identical asymmetric bands on opposite sides.
    #[error("cannot connect {port:?} to {other:?}: incompatible handedness for the same asymmetric profile; use {suggestion} to align the bands")]
    HandednessMismatch {
        /// The moving port.
        port: String,
        /// The fixed port.
        other: String,
        /// The opposite of the requested mirror toggle.
        suggestion: &'static str,
    },
    /// A port is already a member of another pin.
    #[error("port {port:?} is already on pin {pin:?}; a port belongs to at most one pin")]
    PinPortReused {
        /// The port that is already pinned.
        port: String,
        /// The pin it already belongs to.
        pin: String,
    },
    /// A bus pin's width differs from its member count.
    #[error("bus pin {pin:?} is {width} wide but groups {members} ports")]
    BusPinWidth {
        /// The bus pin's name.
        pin: String,
        /// The width its index range spells.
        width: usize,
        /// The number of member ports given.
        members: usize,
    },
    /// `add_bus_ports` was given no ports.
    #[error("bus {0:?} needs at least one port")]
    EmptyBus(String),
}

impl Component {
    /// An empty component named `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// A component holding a stored cell. A cell named `name$<key>` gives
    /// back that name and key; any other name is kept whole, with key 0. Its
    /// bounds are the cell's stored bounds.
    #[must_use]
    pub fn from_cell(cell: Cell) -> Self {
        let (name, key) = match parse_cell_name(&cell.name) {
            Some((name, key)) => (name.to_owned(), key.0),
            None => (cell.name.clone(), 0),
        };
        let mut component = Self {
            name,
            display: None,
            key,
            elements: cell.elements,
            ports: cell.ports,
            pins: Vec::new(),
            info: cell.info,
            placed: Vec::new(),
            dependencies: Vec::new(),
            reference: None,
            revision: 0,
            stored_bbox: Some(cell.bbox),
            connects: Vec::new(),
            cleared: Vec::new(),
            adopted: None,
            in_memory: Arc::default(),
            imports: Vec::new(),
            origin: None,
            units: Units::default(),
            stored_hull: None,
        };
        component.reconstruct_placed();
        component
    }

    /// Rebuilds `placed` from the stored elements:
    /// each `Sref`/`Aref` becomes an instance again, with its explicit name
    /// (the `PROPATTR 0` property), its placement and array, and its child cell
    /// name. The child's ports and bounds need the store and are left empty
    /// here; [`Component::resolve_instances`] fills them in.
    ///
    fn reconstruct_placed(&mut self) {
        self.placed.clear();
        self.dependencies.clear();
        for (element_index, element) in self.elements.iter_mut().enumerate() {
            let (cell_name, placement, array, exact) = match element {
                Element::Sref(sref) => (
                    sref.sname.clone(),
                    Placement::from_sref(sref),
                    Array::rectangular(1, 1, 0.0, 0.0),
                    sref.exact_origin().is_some(),
                ),
                Element::Aref(aref) => {
                    let placement = Placement::from_strans(aref.strans.as_ref(), aref.origin());
                    (
                        aref.sname.clone(),
                        placement,
                        Array::from_aref(aref, &placement),
                        false,
                    )
                }
                _ => continue,
            };
            if let Some((_, key)) = parse_cell_name(&cell_name) {
                self.dependencies.push(key.0);
            }
            self.placed.push(Placed {
                element: element_index,
                name: element_name(element),
                child: Child {
                    cell_name,
                    // A re-read placement names the child by its cell name only;
                    // its settings-bearing display name is not in the element.
                    display_name: None,
                    ports: Arc::default(),
                    bbox: None,
                    hull: Vec::new(),
                    labels: Vec::new(),
                    reference: None,
                },
                placement,
                array,
                removed: false,
                exact,
            });
        }
    }

    /// Fills each instance's child summary (its ports and bounds) from `load`,
    /// which returns a stored cell by name. A child
    /// `load` cannot find keeps an empty summary; a name alone never needs it.
    ///
    /// Fills each placed reference's **settings-bearing name** from `display`,
    /// keyed by the child's store cell name (the internal deferred-decisions log entry 19).
    ///
    /// A component reconstructed from the store carries each child's `<name>$<key>`
    /// cell name but not the display name the store computes from its artifact;
    /// without it two children of one factory at the same place — a fiber's core
    /// and cladding `circle`, say — derive the same instance name and the netlist
    /// silently keeps one.
    ///
    pub fn resolve_display_names(&mut self, mut display: impl FnMut(&str) -> Option<String>) {
        if self.placed.is_empty() {
            return;
        }
        // Repeated references to one cell share its name; ask once per name.
        let mut resolved: HashMap<String, Option<String>> = HashMap::new();
        for placed in self.placed.iter_mut().filter(|placed| !placed.removed) {
            if placed.child.display_name.is_some() {
                continue;
            }
            let cell_name = &placed.child.cell_name;
            if !resolved.contains_key(cell_name) {
                let name = display(cell_name);
                resolved.insert(cell_name.clone(), name);
            }
            if let Some(Some(name)) = resolved.get(cell_name) {
                placed.child.display_name = Some(name.clone());
            }
        }
    }

    pub fn resolve_instances(&mut self, mut load: impl FnMut(&str) -> Option<Cell>) {
        let Ok(()) =
            self.resolve_children(false, |name| Ok::<_, std::convert::Infallible>(load(name)));
    }

    fn resolve_children<E>(
        &mut self,
        missing_only: bool,
        mut load: impl FnMut(&str) -> Result<Option<Cell>, E>,
    ) -> Result<(), E> {
        // A cell may be placed many times (an array or a repeated bend); load
        // and summarize it once per call, then share the summary.
        let mut summaries: HashMap<String, Option<ChildSummary>> = HashMap::new();
        for placed in self.placed.iter_mut().filter(|placed| !placed.removed) {
            if missing_only && placed.child.bbox.is_some() {
                continue;
            }
            if !summaries.contains_key(&placed.child.cell_name) {
                let summary = load(&placed.child.cell_name)?.map(|cell| ChildSummary {
                    hull: cell_hull(&cell),
                    ports: Arc::from(cell.ports),
                    bbox: cell.bbox,
                    labels: element_labels(&cell.elements),
                });
                summaries.insert(placed.child.cell_name.clone(), summary);
            }
            if let Some(summary) = &summaries[&placed.child.cell_name] {
                placed.child.hull.clone_from(&summary.hull);
                placed.child.ports = Arc::clone(&summary.ports);
                placed.child.bbox = Some(summary.bbox);
                placed.child.labels.clone_from(&summary.labels);
            }
        }
        Ok(())
    }

    /// The bare children remembered for `flatten`/`write`/publish.
    #[must_use]
    pub fn in_memory(&self) -> &HashMap<String, Cell> {
        &self.in_memory
    }

    /// A bare child shares the parent's hierarchy: it may itself place
    /// cells that exist only in this in-memory snapshot.
    #[must_use]
    pub fn remembered_child(&self, name: &str) -> Option<Self> {
        let mut child = Self::from_cell(self.in_memory.get(name)?.clone());
        child.units = self.units;
        child.in_memory = self.in_memory.clone();
        child.imports.clone_from(&self.imports);
        Some(child)
    }

    /// The store grid this component's database units are on.
    ///
    #[must_use]
    pub fn units(&self) -> Units {
        self.units
    }

    /// Sets the store grid this component's database units are on, so `circuit`
    /// projects its array pitches in microns with the right factor.
    pub fn set_units(&mut self, units: Units) {
        self.units = units;
    }

    /// Remembers a cell under a name, so `flatten` resolves a reference to it. Used when reading a GDS: its cells are in hand, so
    /// the read component can flatten its hierarchy without the store.
    ///
    pub fn remember_in_memory(&mut self, name: String, cell: Cell) {
        Arc::make_mut(&mut self.in_memory)
            .entry(name)
            .or_insert(cell);
    }

    /// The cell this component is stored as, named `name$<key>`, with its
    /// bounds; each placed reference is written with its final transform.
    #[must_use]
    pub fn to_cell(&self) -> Cell {
        let mut elements = self.elements.clone();
        for placed in self.placed.iter().filter(|placed| !placed.removed) {
            match elements.get_mut(placed.element) {
                Some(Element::Sref(sref)) => {
                    sref.strans = placed.placement.strans();
                    sref.origin = placed.placement.grid_origin();
                    sref.exact = placed.exact.then_some(placed.placement.origin);
                }
                Some(Element::Aref(aref)) => {
                    aref.strans = placed.placement.strans();
                    aref.xy = array_xy(&placed.placement, &placed.array);
                }
                _ => {}
            }
        }
        Cell {
            id: CellId::new(0),
            name: self.cell_name(),
            timestamps: [0; 12],
            elements,
            ports: self.ports.clone(),
            info: self.info.clone(),
            bbox: self.bbox(),
        }
    }

    /// The component's name as a user reads it: the
    /// gdsfactory name when one was set, else the raw name.
    ///
    #[must_use]
    pub fn name(&self) -> &str {
        self.display.as_deref().unwrap_or(&self.name)
    }

    /// The qualified factory this component was realized from, or the raw name
    /// of a hand-built cell.
    ///
    #[must_use]
    pub fn factory_name(&self) -> &str {
        &self.name
    }

    /// The gdsfactory name, when one was set.
    #[must_use]
    pub fn display_name(&self) -> Option<&str> {
        self.display.as_deref()
    }

    /// Sets the gdsfactory name; `None` clears it.
    ///
    pub fn set_display_name(&mut self, display: Option<String>) {
        self.display = display;
    }

    /// The factory's leaf name, or `None` for a hand-built cell: a realization
    /// (`key != 0`) has a factory, an anonymous one does not.
    ///
    #[must_use]
    pub fn function_name(&self) -> Option<&str> {
        if self.key == 0 {
            return None;
        }
        self.name.rsplit('.').next()
    }

    /// Sets the qualified factory (the identity half of the cell name).
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    /// Records that `instance`'s port `port` is joined to `remote`.
    /// The caller classifies the target — only it knows whether a port belongs
    /// to the enclosing component or to an instance — and this builder records
    /// the intent; it is closed into nets when the circuit is projected.
    pub fn record_connect(&mut self, instance: InstanceId, port: &str, remote: Remote) {
        self.connects.push(ConnectIntent {
            first: Remote::Instance(instance, port.to_owned()),
            remote,
            kind: ConnectKind::Abutted,
        });
    }

    /// Records that the interface port `name` is a copy of (or connected to)
    /// `instance`'s port `port`: the two are one net.
    pub fn record_interface_link(&mut self, name: &str, instance: InstanceId, port: &str) {
        self.record_connect(instance, port, Remote::Interface(name.to_owned()));
    }

    /// Records that two terminals were joined by a route (without moving
    /// either instance). Captures both ends' current positions so a route
    /// bridging distant ports is never falsely flagged as stale, while a later
    /// move away from the route still reports a stale net.
    pub fn record_route_connect(&mut self, first: Remote, remote: Remote) {
        let positions = match (self.remote_port(&first), self.remote_port(&remote)) {
            (Some(one), Some(other)) => Some((one.position, other.position)),
            _ => None,
        };
        self.connects.push(ConnectIntent {
            first,
            remote,
            kind: ConnectKind::Routed(positions),
        });
    }

    /// Adopts a circuit this component was composed from:
    /// its projection is then that circuit — its instances and nets — not the
    /// geometry it drew. `names` maps each instance's definition id back to its
    /// qualified name.
    pub fn adopt_circuit(&mut self, module: Module, names: HashMap<DefinitionId, String>) {
        self.adopted = Some(Recorded {
            module,
            names,
            report: CircuitReport::default(),
            derived_from: None,
        });
    }

    /// Adopts a stored circuit,
    /// so a component read from the store projects the circuit it recorded,
    /// including the `derived_from` its cell declared.
    pub fn adopt_recorded(&mut self, recorded: gdsf_types::RecordedCircuit) {
        self.pins = recorded.module.interface.pins.clone();
        self.adopted = Some(Recorded {
            module: recorded.module,
            names: recorded.names.into_iter().collect(),
            report: CircuitReport::default(),
            derived_from: recorded.derived_from,
        });
    }

    /// The circuit this component recorded, for staging with its artifact.
    #[must_use]
    pub fn recorded_circuit(&self) -> gdsf_types::RecordedCircuit {
        let recorded = self.recorded(self.name.clone());
        gdsf_types::RecordedCircuit {
            module: recorded.module,
            names: recorded.names.into_iter().collect(),
            derived_from: None,
        }
    }

    /// The recorded connect intents, in the order they were recorded.
    #[must_use]
    pub fn connects(&self) -> &[ConnectIntent] {
        &self.connects
    }

    /// The name an instance reads back under: its explicit name, else its
    /// derived one.
    ///
    fn recorded_instance_name(&self, instance: InstanceId) -> String {
        self.placed
            .get(instance.0)
            .map_or_else(String::new, placed_instance_name)
    }

    /// The module the recorded body describes: the interface, the placed
    /// instances and the closed nets, plus what a circuit could not carry.
    ///
    #[must_use]
    pub fn module(&self, name: impl Into<String>) -> (Module, CircuitReport) {
        let recorded = self.recorded(name);
        (recorded.module, recorded.report)
    }

    /// The recorded circuit in the `CircuitFile` form, with the factory and
    /// concrete parameters it derives from as metadata.
    ///
    #[must_use]
    pub fn circuit(&self, name: impl Into<String>) -> (CircuitFile, CircuitReport) {
        let recorded = self.recorded(name);
        let mut circuit =
            CircuitFile::from_module(&recorded.module, |id| recorded.names.get(&id).cloned())
                .unwrap_or_else(|_| CircuitFile::empty());
        // A store-read circuit carries the `derived_from` its cell declared;
        // a freshly built one falls back to the component's own reference.
        circuit.set_derived_from(
            recorded
                .derived_from
                .clone()
                .or_else(|| self.reference().cloned()),
        );
        (circuit, recorded.report)
    }

    /// The recorded nets whose ends a later move separated.
    #[must_use]
    pub fn stale_circuit_nets(&self) -> Vec<String> {
        if let Some(adopted) = &self.adopted {
            return adopted.report.stale_nets.clone();
        }
        let mut stale = Vec::new();
        for intent in &self.connects {
            self.check_stale_net(intent, &mut stale);
        }
        stale
    }

    /// This component as a [`Realization`](gdsf_types::Realization): its
    /// geometry, its realized ports, and the body it recorded.
    ///
    #[must_use]
    pub fn realization(&self) -> Realization {
        let recorded = self.recorded(self.name.clone());
        let dependencies = recorded
            .module
            .body
            .instances
            .iter()
            .map(|instance| (instance.definition, instance.params.clone()))
            .collect();
        Realization {
            interface: recorded.module.interface.clone(),
            ports: self.ports.clone(),
            elements: self.elements.clone(),
            body: Some(recorded.module.body.clone()),
            dependencies,
        }
    }

    /// The recorded module and the definition names it needs to become a
    /// circuit file.
    fn recorded(&self, name: impl Into<String>) -> Recorded {
        let mut report = CircuitReport {
            own_shapes: self
                .elements
                .iter()
                .filter(|element| !matches!(element, Element::Sref(_) | Element::Aref(_)))
                .count(),
            ..CircuitReport::default()
        };
        // A circuit this component was composed from is the projection: its instances and nets, not the geometry drawn.
        if let Some(adopted) = &self.adopted {
            let mut report = adopted.report.clone();
            report.own_shapes = self
                .elements
                .iter()
                .filter(|element| !matches!(element, Element::Sref(_) | Element::Aref(_)))
                .count();
            return Recorded {
                module: adopted.module.clone(),
                names: adopted.names.clone(),
                report,
                derived_from: adopted.derived_from.clone(),
            };
        }
        let mut names: HashMap<DefinitionId, String> = HashMap::new();
        let mut instances = Vec::with_capacity(self.placed.len());
        for placed in self.placed.iter().filter(|placed| !placed.removed) {
            let instance = placed_instance_name(placed);
            let (definition, params) = match &placed.child.reference {
                Some(reference) => (reference.definition.clone(), reference.params.clone()),
                None => {
                    report.unresolved.push(instance.clone());
                    let definition = parse_cell_name(&placed.child.cell_name).map_or_else(
                        || placed.child.cell_name.clone(),
                        |(name, _)| name.to_owned(),
                    );
                    (definition, Params::new())
                }
            };
            if !placed.array.is_single() {
                report.arrays.push(instance.clone());
            }
            if (placed.placement.mag - 1.0).abs() > f64::EPSILON {
                report.scaled.push(instance.clone());
            }
            names.insert(definition_id(&definition), definition.clone());
            instances.push(Instance {
                // A placement repeated by an array is an **array reference**: the circuit records the instance once, with
                // its repetition. `gdsf_types::Array`'s pitches are microns,
                // while the component's are database units.
                //
                array: gdsf_types::Array {
                    columns: placed.array.columns,
                    rows: placed.array.rows,
                    column_pitch: placed.array.column[0] / self.units.dbu_per_um(),
                    row_pitch: placed.array.row[1] / self.units.dbu_per_um(),
                },
                name: instance,
                definition: definition_id(&definition),
                params,
                headline: None,
                virtual_: false,
                pinned: false,
                schematic: None,
                layout: Some(gdsf_types::Placement {
                    origin: placed.placement.grid_origin(),
                    strans: placed.placement.strans(),
                }),
                relative: None,
                schematic_text_offsets: Default::default(),
                layout_text_offsets: Default::default(),
            });
        }
        let nets = self.close_nets(&mut report);
        let mut interface = gdsf_types::interface_on_grid(&self.ports, self.units);
        interface.pins = self.pins.clone();
        let mut module = Module {
            name: name.into(),
            interface,
            body: ModuleBody { instances, nets },
            notes: Vec::new(),
            text_offsets: Default::default(),
            networks: BTreeMap::new(),
            flags: BTreeMap::new(),
            layout: LayoutFacet::default(),
        };
        // A placement seeds both facets: the layout placement is the
        // authored one, and the schematic keeps its arrangement on the
        // schematic grid, since layout nanometres are not schematic units.
        let schematic = gdsf_types::schematic_from_layout(&module.placements(true));
        for instance in &mut module.body.instances {
            instance.schematic = schematic.get(&instance.name).copied();
        }
        // The schematic facet's placements are recorded, but no wiring is
        // fabricated: connectivity is the netlist's, and a wire is presentation
        // a host draws when a user connects two ports.
        Recorded {
            module,
            names,
            report,
            derived_from: None,
        }
    }

    /// Closes the recorded connects into named nets, transitively; two connects
    /// that share a terminal are one net. A net whose ends a
    /// later move separated is reported, never silently dropped: the recorded
    /// netlist is the source and geometric coincidence is only a cross-check.
    ///
    fn close_nets(&self, report: &mut CircuitReport) -> Vec<ModuleNet> {
        let mut parent: HashMap<String, String> = HashMap::new();
        let mut terminals: HashMap<String, Terminal> = HashMap::new();
        let mut seen: Vec<String> = Vec::new();
        for intent in &self.connects {
            // A flattened child is no longer placed, so neither end of a
            // connect that names it exists any more. gdsfactory drops a
            // flattened child's connectivity with its geometry, so the net is
            // dropped too rather than closed with an instance that is gone: this is what makes a flattened cell's netlist record no
            // ports and no nets, as gdsfactory's `get_netlist` does.
            //
            let Some(first) = self.remote_terminal(&intent.first, report) else {
                continue;
            };
            let Some(second) = self.remote_terminal(&intent.remote, report) else {
                continue;
            };
            self.check_stale_net(intent, &mut report.stale_nets);
            for terminal in [&first, &second] {
                let key = terminal_key(terminal);
                if terminals.insert(key.clone(), terminal.clone()).is_none() {
                    seen.push(key);
                }
            }
            union(&mut parent, &terminal_key(&first), &terminal_key(&second));
        }
        let mut groups: Vec<(String, Vec<Terminal>)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for key in &seen {
            let root = find(&mut parent, key);
            let terminal = terminals.get(key).cloned().unwrap_or(Terminal::Open);
            match index.get(&root) {
                Some(&at) => groups[at].1.push(terminal),
                None => {
                    index.insert(root, groups.len());
                    groups.push((terminal_name(&terminal), vec![terminal]));
                }
            }
        }
        groups
            .into_iter()
            .map(|(name, terminals)| ModuleNet { name, terminals })
            .collect()
    }

    fn check_stale_net(&self, intent: &ConnectIntent, stale: &mut Vec<String>) {
        let moved = match intent.kind {
            ConnectKind::Abutted => self
                .intent_ports(intent)
                .is_some_and(|(one, other)| one.position != other.position),
            ConnectKind::Routed(Some((pos1, pos2))) => self
                .intent_ports(intent)
                .is_some_and(|(one, other)| one.position != pos1 || other.position != pos2),
            ConnectKind::Routed(None) => false,
        };
        if !moved {
            return;
        }
        if let Some(first) = self.remote_terminal(&intent.first, &mut CircuitReport::default()) {
            let name = terminal_name(&first);
            if !stale.contains(&name) {
                stale.push(name);
            }
        }
    }

    /// Resolves one end of a recorded connect to its circuit `Terminal`,
    /// returning `None` when a referenced instance was removed (flattened) or
    /// the target was unknown (recording it in `report.unknown_targets`).
    fn remote_terminal(&self, remote: &Remote, report: &mut CircuitReport) -> Option<Terminal> {
        match remote {
            Remote::Interface(name) => Some(Terminal::Interface(name.clone())),
            Remote::Instance(reference, port) => {
                if self
                    .placed
                    .get(reference.0)
                    .is_none_or(|placed| placed.removed)
                {
                    return None;
                }
                Some(Terminal::Port {
                    instance: self.recorded_instance_name(*reference),
                    port: port.clone(),
                })
            }
            Remote::Unknown(what) => {
                report.unknown_targets.push(what.clone());
                None
            }
        }
    }

    /// Resolves one end of a recorded connect to its placed world `Port`.
    fn remote_port(&self, remote: &Remote) -> Option<Port> {
        match remote {
            Remote::Interface(name) => self.ports.iter().find(|port| &port.name == name).cloned(),
            Remote::Instance(reference, port) => self.instance_port(*reference, port).ok(),
            Remote::Unknown(_) => None,
        }
    }

    /// The placed world ports a recorded connect joined, when both resolve. `None` when a child's ports are unknown, which is not
    /// a stale net — just unverifiable here.
    ///
    fn intent_ports(&self, intent: &ConnectIntent) -> Option<(Port, Port)> {
        Some((
            self.remote_port(&intent.first)?,
            self.remote_port(&intent.remote)?,
        ))
    }

    /// The key the component is stored under: its artifact id, 0 before it
    /// has one.
    #[must_use]
    pub fn key(&self) -> u64 {
        self.key
    }

    /// Sets the key the component is stored under.
    pub fn set_key(&mut self, key: u64) {
        if self.key != key {
            self.stored_hull = None;
        }
        self.key = key;
    }

    /// The content-addressed cell name, `name$<key>`.
    #[must_use]
    pub fn cell_name(&self) -> String {
        cell_name(&self.name, CellKey(self.key))
    }

    /// The definition reference this component was realized from, if any.
    #[must_use]
    pub fn reference(&self) -> Option<&Reference> {
        self.reference.as_ref()
    }

    /// Sets the definition reference this component was realized from.
    pub fn set_reference(&mut self, reference: Option<Reference>) {
        self.reference = reference;
    }

    /// The fingerprint of the factory revision that made it; 0 when none did.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Sets the fingerprint of the factory revision that made it.
    pub fn set_revision(&mut self, revision: u64) {
        self.revision = revision;
    }

    /// The number of elements: shapes and references.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// The keys of the components this one references, in placement order.
    #[must_use]
    pub fn dependency_keys(&self) -> &[u64] {
        &self.dependencies
    }

    /// The ports, in the order they were added.
    #[must_use]
    pub fn ports(&self) -> &[Port] {
        &self.ports
    }

    /// The pins, in the order they were added.
    ///
    #[must_use]
    pub fn pins(&self) -> &[Pin] {
        &self.pins
    }

    /// The component's derived metadata.
    ///
    #[must_use]
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Mutable access to the component's metadata.
    pub fn info_mut(&mut self) -> &mut Info {
        &mut self.info
    }

    /// Replaces the component's metadata.
    pub fn set_info(&mut self, info: Info) {
        self.info = info;
    }

    /// gdsfactory's `copy_child_info`: copies `child`'s metadata into this
    /// component (existing keys the child does not have are kept).
    pub fn copy_child_info(&mut self, child: &Component) {
        for (key, value) in &child.info {
            self.info.insert(key.clone(), value.clone());
        }
    }

    /// The port named `name`, if any.
    #[must_use]
    pub fn port(&self, name: &str) -> Option<&Port> {
        self.ports.iter().find(|port| port.name == name)
    }

    /// The port contract, derived from the ports: each one's name and
    /// cross-section, as a definition's interface states it.
    #[must_use]
    pub fn port_specs(&self) -> Vec<PortSpec> {
        self.ports
            .iter()
            .map(|port| {
                let mut spec = PortSpec::new(
                    port.name.clone(),
                    gdsf_types::PortBinding::on_grid(port, self.units),
                );
                spec.attributes = gdsf_types::TerminalAttributes::of(port);
                spec
            })
            .collect()
    }

    /// The bounds of the component: its own shapes (a path by its spine, a
    /// text by its origin, as GDS import counts them) and every placed
    /// reference's child bounds, transformed. A component read from the store
    /// and not changed since has its stored bounds.
    #[must_use]
    pub fn bbox(&self) -> Bbox {
        if let Some(bbox) = self.stored_bbox {
            return bbox;
        }
        let mut bbox = Bbox::EMPTY;
        for element in &self.elements {
            match element {
                Element::Boundary(boundary) => {
                    include_xy(&mut bbox, boundary.geometry.exterior().xy)
                }
                Element::Path(path) => bbox = bbox.union(path.stroked_bbox()),
                Element::Node(node) => include_xy(&mut bbox, &node.xy),
                Element::Box(boxed) => include_xy(&mut bbox, &boxed.xy),
                Element::Text(text) => bbox.include(text.origin),
                Element::Sref(_) | Element::Aref(_) => {}
            }
        }
        for placed in self.placed.iter().filter(|placed| !placed.removed) {
            bbox = bbox.union(placed.bounds());
        }
        bbox
    }

    /// Shares a stored leaf's hull with other hits from this store snapshot.
    /// Parents depend on which children were resolved, not just their own key.
    pub fn share_stored_hull(&mut self, cache: &mut HullCache, revision: u64) {
        if cache.revision != revision {
            cache.leaves.clear();
            cache.revision = revision;
        }
        if self.key != 0 && self.stored_bbox.is_some() && self.placed.is_empty() {
            self.stored_hull = Some(cache.leaves.entry(self.key).or_default().clone());
        }
    }

    /// The convex hull of the component's geometry, its references' placed
    /// (issue #29): what a parent turning it off the quarter turns bounds
    /// it by.
    #[must_use]
    pub fn hull(&self) -> Vec<[i32; 2]> {
        if let Some(slot) = &self.stored_hull {
            return slot.get_or_init(|| self.compute_hull()).clone();
        }
        self.compute_hull()
    }

    fn compute_hull(&self) -> Vec<[i32; 2]> {
        let mut points = Vec::new();
        for element in &self.elements {
            match element {
                Element::Boundary(boundary) => points.extend(boundary.geometry.exterior().points()),
                Element::Node(node) => points.extend(node.xy.as_chunks::<2>().0),
                Element::Box(boxed) => points.extend(boxed.xy.as_chunks::<2>().0),
                Element::Path(path) => points.extend(bbox_corners(path.stroked_bbox())),
                Element::Text(text) => points.push(text.origin),
                Element::Sref(_) | Element::Aref(_) => {}
            }
        }
        for placed in self.placed.iter().filter(|placed| !placed.removed) {
            for (x, y) in placed.array.offsets() {
                let placement = placed.placement.compose(&Placement::translation([x, y]));
                points.extend(placed_points(&placement, &placed.child, placed.exact));
            }
        }
        convex_hull(points)
    }

    /// Marks the component changed: its stored bounds no longer hold.
    fn changed(&mut self) {
        self.stored_bbox = None;
        self.stored_hull = None;
    }

    /// A rectangle between two corners on `layer`, a `(layer, datatype)` pair.
    pub fn add_rectangle(&mut self, (layer, datatype): (i16, i16), from: [i32; 2], to: [i32; 2]) {
        let ([x0, y0], [x1, y1]) = (from, to);
        self.changed();
        self.elements.push(Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer,
            datatype,
            geometry: vec![x0, y0, x1, y0, x1, y1, x0, y1, x0, y0].into(),
            props: Vec::new(),
        }));
    }

    /// The component's own elements (its shapes), without its references.
    pub fn elements(&self) -> &[Element] {
        &self.elements
    }

    /// An editable value derived from this component. The original artifact
    /// remains an input, not the identity or callable reference of the copy.
    #[must_use]
    pub fn detached_copy(&self) -> Self {
        let mut copy = self.clone();
        if self.key != 0 {
            copy.dependencies.push(self.key);
        }
        copy.name = self.name().to_owned();
        copy.set_key(0);
        copy.display = None;
        copy.reference = None;
        copy.revision = 0;
        copy.resume_recording();
        copy
    }

    /// A hit normally projects its frozen circuit. When copying a layout
    /// recording, restore the child references and terminal links so new
    /// edits (including renames) are visible to the circuit too. A separately
    /// authored schematic need not correspond to the placed instances: do
    /// not reinterpret it as a layout recording.
    fn resume_recording(&mut self) {
        let Some(recorded) = &self.adopted else {
            return;
        };
        let module = &recorded.module;
        let ids: HashMap<_, _> = self.instances().into_iter().collect();
        if ids.len() != module.body.instances.len()
            || ids.len() != self.placed.len()
            || recorded.derived_from.is_some()
        {
            return;
        }
        let mut references = Vec::new();
        for instance in &module.body.instances {
            let (Some(&id), Some(factory)) = (
                ids.get(&instance.name),
                recorded.names.get(&instance.definition),
            ) else {
                return;
            };
            references.push((id, Reference::new(factory.clone(), instance.params.clone())));
        }
        let mut links = Vec::new();
        for net in &module.body.nets {
            let mut first: Option<Remote> = None;
            for terminal in &net.terminals {
                let remote = match terminal {
                    Terminal::Interface(name) => Remote::Interface(name.clone()),
                    Terminal::Port { instance, port } => {
                        let Some(&id) = ids.get(instance) else {
                            return;
                        };
                        Remote::Instance(id, port.clone())
                    }
                    _ => return,
                };
                if let Some(start) = &first {
                    links.push((start.clone(), remote));
                } else {
                    first = Some(remote);
                }
            }
        }
        self.adopted = None;
        for (id, reference) in references {
            self.placed[id.0].child.reference = Some(reference);
        }
        // Closed nets do not distinguish routes from abutments. Preserve
        // recorded connectivity without assuming the two ends coincide.
        for (first, other) in links {
            self.record_route_connect(first, other);
        }
    }

    /// A copy with only the elements on `layers`.
    ///
    #[must_use]
    pub fn extract(&self, layers: &[(i16, i16)]) -> Component {
        let mut component = self.detached_copy();
        component.changed();
        component
            .elements
            .retain(|element| element_layer(element).is_some_and(|layer| layers.contains(&layer)));
        // References have no layer. Keep their slots so old handles stay invalid.
        for placed in &mut component.placed {
            placed.removed = true;
        }
        component
    }

    /// Clip text by its insertion point, including text-only layers.
    pub(crate) fn clip_labels(&mut self, min: [i32; 2], max: [i32; 2]) {
        self.edit_shapes(|elements| {
            elements.retain(|element| match element {
                Element::Text(text) => (0..2).all(|i| (min[i]..=max[i]).contains(&text.origin[i])),
                _ => true,
            });
        });
    }

    /// Shape edits preserve the order of references, but can shift their indices.
    fn edit_shapes(&mut self, edit: impl FnOnce(&mut Vec<Element>)) {
        fn references(elements: &[Element]) -> Vec<usize> {
            (0..elements.len())
                .filter(|&i| matches!(elements[i], Element::Sref(_) | Element::Aref(_)))
                .collect()
        }
        self.changed();
        if self.placed.iter().all(|placed| placed.removed) {
            edit(&mut self.elements);
            return;
        }
        let before = references(&self.elements);
        edit(&mut self.elements);
        let after: HashMap<usize, usize> =
            before.into_iter().zip(references(&self.elements)).collect();
        for placed in self.placed.iter_mut().filter(|placed| !placed.removed) {
            placed.element = after[&placed.element];
        }
    }

    /// Drop every element on one of `layers`.
    ///
    pub fn remove_layers(&mut self, layers: &[(i16, i16)]) {
        if layers.is_empty() {
            return;
        }
        self.edit_shapes(|elements| {
            elements.retain(|element| {
                element_layer(element).is_none_or(|layer| !layers.contains(&layer))
            });
        });
    }

    /// Replace only the shapes contributing to a polygon region, keeping
    /// labels (even on the same layer) and child placements intact.
    pub fn replace_region(&mut self, layer: (i16, i16), region: Vec<gdsf_types::Contours>) {
        self.edit_shapes(|elements| {
            elements.retain(|element| {
                !matches!(element, Element::Boundary(_) | Element::Path(_))
                    || element_layer(element) != Some(layer)
            });
        });
        for geometry in region {
            self.add_contours(layer, geometry);
        }
    }

    /// Move every element on a mapped layer to the layer it maps to.
    ///
    pub fn remap_layers(&mut self, mapping: &[LayerMapping]) {
        if mapping.is_empty() {
            return;
        }
        self.changed();
        for element in &mut self.elements {
            if let Some((layer, datatype)) = element_layer_mut(element) {
                if let Some((_, to)) = mapping
                    .iter()
                    .find(|(from, _)| *from == (*layer, *datatype))
                {
                    (*layer, *datatype) = *to;
                }
            }
        }
    }

    /// Copy every element on a mapped layer onto the layer it maps to, keeping
    /// the original.
    ///
    pub fn copy_layers(&mut self, mapping: &[LayerMapping]) {
        if mapping.is_empty() {
            return;
        }
        self.changed();
        let mut copies = Vec::new();
        for element in &self.elements {
            if let Some(from) = element_layer(element) {
                if let Some((_, to)) = mapping.iter().find(|(a, _)| *a == from) {
                    let mut copy = element.clone();
                    if let Some((layer, datatype)) = element_layer_mut(&mut copy) {
                        (*layer, *datatype) = *to;
                    }
                    copies.push(copy);
                }
            }
        }
        self.elements.extend(copies);
    }

    /// Replaces every placed child with a **modified copy** of it: for each
    /// reference, resolve the child, recurse into it, apply `apply`, and
    /// re-point this component's reference at the copy.
    ///
    /// A child is a shared, immutable realization, so it is **copied**, never
    /// edited: only this component's references move, and a cell another
    /// component also places is untouched. One copy is made per distinct child
    /// in this component, so a diamond cannot leave two references here
    /// disagreeing; a child the operation leaves unchanged keeps its reference.
    /// Each copy is addressed by its own content, so it is a new cell — the old
    /// one stays in the store — and the copy is remembered, so a later flatten
    /// resolves it.
    ///
    ///
    /// # Errors
    ///
    /// Propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn layer_op_recursive(
        &mut self,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
        apply: &mut dyn FnMut(&mut Component),
    ) -> Result<(), SdkError> {
        let mut placed = std::mem::take(&mut self.placed);
        let mut memo: HashMap<String, String> = HashMap::new();
        let mut summaries: HashMap<
            String,
            (
                Arc<[Port]>,
                Bbox,
                Vec<[i32; 2]>,
                Vec<(String, [i32; 2], i16, i16)>,
            ),
        > = HashMap::new();
        for reference in placed.iter_mut().filter(|reference| !reference.removed) {
            let element = reference.element;
            let sname = match self.elements.get(element) {
                Some(Element::Sref(sref)) => sref.sname.clone(),
                Some(Element::Aref(aref)) => aref.sname.clone(),
                _ => continue,
            };
            let new_name = match memo.get(&sname) {
                Some(name) => name.clone(),
                None => {
                    let original = resolve(&sname)?;
                    let mut child = Component::from_cell(original.clone());
                    child.layer_op_recursive(resolve, apply)?;
                    apply(&mut child);
                    summaries.insert(
                        sname.clone(),
                        (
                            Arc::from(child.ports.as_slice()),
                            child.bbox(),
                            child.hull(),
                            element_labels(&child.elements),
                        ),
                    );
                    let cell = child.to_cell();
                    let name = if crate::same_content(&cell, &original) {
                        sname.clone()
                    } else {
                        let name = if crate::is_content_addressed_cell(&cell.name, &cell) {
                            cell.name.clone()
                        } else {
                            crate::content_addressed_name(&cell)
                        };
                        // The child's own copies would go with it.
                        let copies = Arc::make_mut(&mut self.in_memory);
                        copies.extend(
                            child
                                .in_memory()
                                .iter()
                                .map(|(name, cell)| (name.clone(), cell.clone())),
                        );
                        copies.insert(name.clone(), cell);
                        name
                    };
                    memo.insert(sname.clone(), name.clone());
                    name
                }
            };
            // The reference is both the element's `sname` and the recorded
            // child — what `instance_cell_name`, `Instance.cell` and
            // `instance_ports` read — so the two move together.
            if let Some((ports, bbox, hull, labels)) = summaries.get(&sname) {
                reference.child.ports = Arc::clone(ports);
                reference.child.bbox = Some(*bbox);
                reference.child.hull.clone_from(hull);
                reference.child.labels.clone_from(labels);
            }
            reference.child.cell_name = new_name.clone();
            match self.elements.get_mut(element) {
                Some(Element::Sref(sref)) => sref.sname = new_name,
                Some(Element::Aref(aref)) => aref.sname = new_name,
                _ => {}
            }
        }
        self.placed = placed;
        // Like flattening, editing through copies still consumes the
        // original realizations whose geometry is baked into the result.
        self.changed();
        Ok(())
    }

    /// A polygon through the **exact** `points` (database units), closed when
    /// it has at least three: the boundary is the rounded polygon, and it keeps
    /// the exact points when any is off grid (issue #29), so a parent that
    /// places this component off grid rounds them once, in its own frame.
    ///
    pub fn add_polygon_exact(&mut self, layer: (i16, i16), points: &[[f64; 2]]) {
        let rounded: Vec<[i32; 2]> = points
            .iter()
            .map(|[x, y]| [on_grid(*x), on_grid(*y)])
            .collect();
        self.add_polygon(layer, &rounded);
        if !points.iter().flatten().all(|value| is_on_grid(*value)) {
            if let Some(Element::Boundary(boundary)) = self.elements.last_mut() {
                let mut exact = points.to_vec();
                if points.len() >= 3 {
                    exact.push(points[0]);
                }
                boundary.geometry.set_exact(Some(exact));
            }
        }
    }

    /// Add one resolved polygon, retaining its interior contours.
    pub fn add_contours(&mut self, (layer, datatype): (i16, i16), geometry: gdsf_types::Contours) {
        self.changed();
        self.elements.push(Element::Boundary(Boundary {
            geometry,
            elflags: None,
            plex: None,
            layer,
            datatype,
            props: Vec::new(),
        }));
    }

    /// A polygon through `points`, closed when it has at least three.
    pub fn add_polygon(&mut self, (layer, datatype): (i16, i16), points: &[[i32; 2]]) {
        let mut xy: Vec<i32> = points.iter().flatten().copied().collect();
        if points.len() >= 3 {
            xy.extend_from_slice(&points[0]);
        }
        self.changed();
        self.elements.push(Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer,
            datatype,
            geometry: xy.into(),
            props: Vec::new(),
        }));
    }

    /// A `width`-wide path through `points`.
    pub fn add_path(&mut self, (layer, datatype): (i16, i16), width: i32, points: &[[i32; 2]]) {
        self.changed();
        self.elements.push(Element::Path(Path {
            elflags: None,
            plex: None,
            layer,
            datatype,
            pathtype: None,
            width: Some(width),
            bgn_extn: None,
            end_extn: None,
            xy: points.iter().flatten().copied().collect(),
            props: Vec::new(),
        }));
    }

    /// A text label at `origin` on `layer`, a `(layer, datatype)` pair.
    pub fn add_label(&mut self, (layer, datatype): (i16, i16), origin: [i32; 2], text: &str) {
        self.changed();
        self.elements.push(Element::Text(Text {
            elflags: None,
            plex: None,
            layer,
            texttype: datatype,
            presentation: None,
            pathtype: None,
            width: None,
            strans: None,
            origin,
            string: text.to_owned(),
            props: Vec::new(),
        }));
    }

    /// A port at `position`, facing `angle` degrees, on the profile
    /// `cross_section` names.
    pub fn add_port(
        &mut self,
        name: impl Into<String>,
        position: [i32; 2],
        angle: f64,
        cross_section: gdsf_types::Profile,
    ) {
        self.changed();
        let angle = normalize_port_angle(angle);
        let name = name.into();
        self.relink_cleared(&name, position, angle);
        self.ports.push(Port {
            name,
            position,
            exact: None,
            angle,
            domain: cross_section.value().domain,
            cross_section,
            info: Default::default(),
            mirror: false,
        });
    }

    /// Sets the physical domain of the port named `name`.
    /// Clears any stale legacy `info["port_type"]` when the domain changes.
    pub fn set_port_domain(&mut self, name: &str, domain: gdsf_types::PortDomain) {
        if let Some(port) = self.ports.iter_mut().find(|port| port.name == name) {
            port.set_domain(domain);
            self.changed();
        }
    }

    /// gdsfactory's `port_type` for the port named `name`, through its
    /// domain and `info` ([`Port::set_port_type`]).
    pub fn set_port_type(&mut self, name: &str, port_type: &str) {
        if let Some(port) = self.ports.iter_mut().find(|port| port.name == name) {
            port.set_port_type(port_type);
            self.changed();
        }
    }

    /// Replaces the `info` metadata of the port named `name`; not part of
    /// the content address.
    pub fn set_port_info(&mut self, name: &str, info: gdsf_types::Info) {
        if let Some(port) = self.ports.iter_mut().find(|port| port.name == name) {
            port.info = info;
            self.changed();
        }
    }

    /// Sets a port's `mirror`: the bit a connection XORs in.
    /// gdsfactory mutates `port.mirror` directly; a gdsfactory10 port is a read-only
    /// view, so the owner sets it.
    ///
    pub fn set_port_mirror(&mut self, name: &str, mirror: bool) {
        if let Some(port) = self.ports.iter_mut().find(|port| port.name == name) {
            port.mirror = mirror;
            self.changed();
        }
    }

    /// gdsfactory's `add_port` for an **off-grid** component:
    /// the port's position is kept unrounded and the component becomes off
    /// grid, so it must be `flatten_to_grid`d before it is stored. `position` is the
    /// exact position in database units.
    ///
    pub fn add_port_exact(
        &mut self,
        name: impl Into<String>,
        position: [f64; 2],
        angle: f64,
        cross_section: gdsf_types::Profile,
    ) {
        self.changed();
        let angle = normalize_port_angle(angle);
        let snapped = [on_grid(position[0]), on_grid(position[1])];
        let on_grid = position.iter().all(|value| is_on_grid(*value));
        let name = name.into();
        self.relink_cleared(&name, snapped, angle);
        self.ports.push(Port {
            name,
            position: snapped,
            exact: (!on_grid).then_some(position),
            angle,
            domain: cross_section.value().domain,
            cross_section,
            info: Default::default(),
            mirror: false,
        });
    }

    /// Whether this component is **off grid** (issue #29),
    /// derived, never set: it places a reference exactly on purpose
    /// ([`Component::has_exact_placements`]), or one of its ports sits off
    /// grid.
    ///
    #[must_use]
    pub fn is_off_grid(&self) -> bool {
        self.has_exact_placements() || self.ports.iter().any(|port| port.exact.is_some())
    }

    /// Whether a live reference is placed **exactly on purpose**, off grid
    /// (issue #29): by `add_ref_off_grid` or a `connect` to an
    /// exact port. It stays a reference until the component is stored or
    /// written, and makes the component off grid.
    ///
    #[must_use]
    pub fn has_exact_placements(&self) -> bool {
        self.placed
            .iter()
            .any(|placed| !placed.removed && placed.exact && !placed.placement.is_grid())
    }

    /// Whether a live reference is off grid without being placed exactly on
    /// purpose (issue #29): a plain `add_ref` turned off the
    /// quarter turns. The cell bakes these when it returns.
    ///
    #[must_use]
    pub fn has_settled_off_grid_placements(&self) -> bool {
        self.placed.iter().any(|placed| {
            !placed.removed
                && !placed.exact
                && (!placed.placement.is_grid() || !array_is_grid(&placed.array))
        })
    }

    /// Whether a live reference is placed by a transform that is not a grid
    /// transform ([`Placement::is_grid`], issue #29): an
    /// off-grid origin, an all-angle turn or a fractional scale. Stored as a reference, KLayout would round
    /// its child's points on its own and the joins would crack, so the
    /// component is flattened to the grid, from exact points, before it is
    /// stored or written.
    ///
    #[must_use]
    pub fn has_off_grid_placements(&self) -> bool {
        self.placed.iter().any(|placed| {
            !placed.removed && (!placed.placement.is_grid() || !array_is_grid(&placed.array))
        })
    }

    /// Whether any boundary still carries unrounded exact points.
    #[must_use]
    pub fn has_exact_boundaries(&self) -> bool {
        self.elements.iter().any(|element| {
            matches!(element, Element::Boundary(boundary) if boundary.geometry.has_exact())
        })
    }

    /// Drops the exact points of every boundary unless this component is off
    /// grid (issue #29): any other is rounded where it is, as gdsfactory
    /// stores a cell, so its exact points would only be stored for nothing.
    ///
    pub fn drop_exact_unless_off_grid(&mut self) {
        if self.is_off_grid() {
            return;
        }
        let mut replacements = Vec::new();
        for (index, element) in self.elements.iter_mut().enumerate() {
            if let Element::Boundary(boundary) = element {
                if let Some(parts) = gdsf_types::boolean::snapped_parts(&boundary.geometry) {
                    replacements.push((index, parts));
                }
                boundary.geometry.set_exact(None);
            }
        }
        if replacements.is_empty() {
            return;
        }
        // A split or collapse shifts the element indices of later instances.
        // Rebuild once and remap their handles without reordering owners.
        let mut indices = Vec::with_capacity(self.elements.len());
        let mut pending = replacements.into_iter().peekable();
        let mut result = Vec::with_capacity(self.elements.len());
        for (index, element) in std::mem::take(&mut self.elements).into_iter().enumerate() {
            indices.push(result.len());
            if let Some((_, parts)) = pending.next_if(|(i, _)| *i == index) {
                let Element::Boundary(original) = element else {
                    unreachable!()
                };
                result.extend(parts.into_iter().map(|geometry| {
                    Element::Boundary(gdsf_types::Boundary {
                        geometry,
                        props: original.props.clone(),
                        ..original
                    })
                }));
            } else {
                result.push(element);
            }
        }
        for instance in self.placed.iter_mut().filter(|p| !p.removed) {
            instance.element = indices[instance.element];
        }
        self.elements = result;
        self.changed();
    }

    /// gdsfactory's `add_ports(ports, prefix, suffix)`: a copy of each port,
    /// renamed `prefix + name + suffix`. A copy added where a cleared port was
    /// takes that port's links ([`Component::clear_ports`]).
    pub fn add_ports(&mut self, ports: &[Port], prefix: &str, suffix: &str) {
        self.changed();
        for port in ports {
            let name = format!("{prefix}{}{suffix}", port.name);
            self.relink_cleared(&name, port.position, port.angle);
            self.ports.push(Port {
                name,
                ..port.clone()
            });
        }
    }

    /// Removes every port (gdsfactory's `component.ports.clear()`).
    ///
    /// A cleared port's links go with it: the connect intents that named it
    /// as an interface port are taken out of the recorded connects, so a port
    /// that later reuses its name does not inherit them. gdsfactory links a
    /// port to a reference's port by where the two are, so a port added again
    /// where a cleared one was, facing the same way, under any name, takes
    /// that port's links under its new name (`add_port`, `add_ports`,
    /// `add_bus_ports`); a port added anywhere else has none. Connects between
    /// two instances are kept. When nothing linked was cleared, the links of
    /// an earlier clear stay available.
    pub fn clear_ports(&mut self) {
        self.changed();
        let cleared: Vec<ClearedPort> = self
            .ports
            .iter()
            .filter_map(|port| {
                let links: Vec<ConnectIntent> = self
                    .connects
                    .iter()
                    .filter(|intent| names_interface(intent, &port.name))
                    .cloned()
                    .collect();
                (!links.is_empty()).then(|| ClearedPort {
                    name: port.name.clone(),
                    position: port.position,
                    angle: port.angle,
                    links,
                })
            })
            .collect();
        self.connects.retain(|intent| {
            !matches!(intent.first, Remote::Interface(_))
                && !matches!(intent.remote, Remote::Interface(_))
        });
        if !cleared.is_empty() {
            self.cleared = cleared;
        }
        self.ports.clear();
    }

    /// Gives the port `name`, added at `position` facing `angle`, the links of
    /// every cleared port that was there, facing the same way: each intent is
    /// recorded again with that port's name replaced by `name`.
    fn relink_cleared(&mut self, name: &str, position: [i32; 2], angle: f64) {
        let mut relinked = Vec::new();
        for cleared in &self.cleared {
            if cleared.position != position || !same_direction(cleared.angle, angle) {
                continue;
            }
            for intent in &cleared.links {
                relinked.push(ConnectIntent {
                    first: renamed(&intent.first, &cleared.name, name),
                    remote: renamed(&intent.remote, &cleared.name, name),
                    kind: intent.kind,
                });
            }
        }
        for intent in relinked {
            let recorded = self.connects.iter().any(|have| {
                have.first == intent.first
                    && have.remote == intent.remote
                    && have.kind == intent.kind
            });
            if !recorded {
                self.connects.push(intent);
            }
        }
    }

    /// Declares a pin: a named group of this component's ports that are one
    /// connection point.
    /// The ports are named, not held: a pin is part of the interface the
    /// component records, so every placement of it inherits the pin. A port
    /// belongs to **at most one** pin, so a port already on another pin is an
    /// error ([`ComponentError::PinPortReused`]).
    ///
    /// # Errors
    ///
    /// Returns [`ComponentError::PinPortReused`] when one of `ports` is already
    /// a member of an existing pin.
    pub fn add_pin(
        &mut self,
        name: impl Into<String>,
        ports: &[String],
    ) -> Result<(), ComponentError> {
        let name = name.into();
        // A pin named with an index range is a **bus pin**: its members are its
        // wires in declared order, so their count is its width.
        if let Some(bus) = gdsf_types::BusRange::parse(&name) {
            if bus.width() != ports.len() {
                return Err(ComponentError::BusPinWidth {
                    pin: name,
                    width: bus.width(),
                    members: ports.len(),
                });
            }
        }
        for port in ports {
            if let Some(pin) = self.pins.iter().find(|pin| pin.ports.contains(port)) {
                return Err(ComponentError::PinPortReused {
                    port: port.clone(),
                    pin: pin.name.clone(),
                });
            }
        }
        self.changed();
        self.pins.push(Pin {
            name,
            ports: ports.to_vec(),
        });
        Ok(())
    }

    /// Adds a copy of each of `ports`, named `name[0]` … `name[N-1]` in the
    /// order given, and declares the **bus pin** `name[N-1:0]` over them, so a
    /// schematic wires them as one bus. A single port is the
    /// scalar `name[0]` with no pin. Returns the new port names.
    ///
    /// # Errors
    ///
    /// Returns [`ComponentError::EmptyBus`] when `ports` is empty, or
    /// [`ComponentError::PinPortReused`] when a new name is already pinned.
    pub fn add_bus_ports(
        &mut self,
        name: &str,
        ports: &[Port],
    ) -> Result<Vec<String>, ComponentError> {
        if ports.is_empty() {
            return Err(ComponentError::EmptyBus(name.to_owned()));
        }
        let names: Vec<String> = (0..ports.len())
            .map(|index| format!("{name}[{index}]"))
            .collect();
        self.changed();
        for (port, wire) in ports.iter().zip(&names) {
            self.relink_cleared(wire, port.position, port.angle);
            self.ports.push(Port {
                name: wire.clone(),
                ..port.clone()
            });
        }
        if names.len() > 1 {
            // MSB first, as `d[15:0]` reads.
            let members: Vec<String> = names.iter().rev().cloned().collect();
            self.add_pin(format!("{name}[{}:0]", names.len() - 1), &members)?;
        }
        Ok(names)
    }

    /// Sweeps `cross_section` along `path`, adding its geometry and its core
    /// ports, carrying their actual end profiles.
    ///
    /// # Errors
    /// An invalid inset rejects the entire sweep before any geometry is added.
    #[allow(clippy::too_many_arguments)]
    pub fn extrude(
        &mut self,
        path: &[[i32; 2]],
        cross_section: &CrossSection,
        ports: Option<(&str, &str)>,
        extra_ports: &[(usize, &str, &str)],
        simplify: &[(usize, f64)],
        insets: &[(usize, f64, f64)],
        angles: Option<(f64, f64)>,
        exact: Option<&[[f64; 2]]>,
        band_offsets: &[(usize, Vec<f64>, Vec<f64>)],
        profiles: Option<(&gdsf_types::Profile, &gdsf_types::Profile)>,
    ) -> Result<(), ComponentError> {
        self.extrude_with_precision(
            path,
            cross_section,
            ports,
            extra_ports,
            simplify,
            insets,
            angles,
            exact,
            band_offsets,
            profiles,
            false,
        )
    }

    /// As [Self::extrude], optionally retaining off-grid geometry.
    ///
    /// # Errors
    /// Invalid insets and unresolved folds reject the entire sweep.
    #[allow(clippy::too_many_arguments)]
    pub fn extrude_with_precision(
        &mut self,
        path: &[[i32; 2]],
        cross_section: &CrossSection,
        ports: Option<(&str, &str)>,
        extra_ports: &[(usize, &str, &str)],
        simplify: &[(usize, f64)],
        insets: &[(usize, f64, f64)],
        angles: Option<(f64, f64)>,
        exact: Option<&[[f64; 2]]>,
        band_offsets: &[(usize, Vec<f64>, Vec<f64>)],
        profiles: Option<(&gdsf_types::Profile, &gdsf_types::Profile)>,
        keep_exact: bool,
    ) -> Result<(), ComponentError> {
        let result = try_extrude(
            path,
            cross_section,
            ports,
            extra_ports,
            simplify,
            insets,
            angles,
            exact,
            band_offsets,
            profiles,
            keep_exact,
        )
        .map_err(ComponentError::InvalidSweep)?;
        if result.elements.is_empty() && insets.iter().any(|&(_, a, b)| a != 0.0 || b != 0.0) {
            return Err(ComponentError::InvalidInset);
        }
        self.changed();
        self.elements.extend(result.elements);
        self.ports.extend(result.ports);
        Ok(())
    }

    /// Places `child` with its origin at `origin`, turned `angle` degrees
    /// counter-clockwise, reflected about the x axis first when `reflection`,
    /// and scaled by `mag`, as a GDSII reference does. Returns a handle to
    /// read and move the reference until the component is stored.
    pub fn add_ref(
        &mut self,
        child: &Component,
        origin: [i32; 2],
        angle: f64,
        reflection: bool,
        mag: f64,
    ) -> InstanceId {
        self.add_ref_array(child, origin, angle, reflection, mag, 1, 1, 0.0, 0.0)
    }

    /// Places `columns` by `rows` copies of `child` as one array reference: its origin at `origin`, turned `angle` degrees
    /// counter-clockwise, reflected about the x axis first when `reflection`,
    /// scaled by `mag`, and repeated at `column_pitch`/`row_pitch` (database
    /// units, in the reference's local frame). One by one is an ordinary
    /// `Sref`.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn add_ref_array(
        &mut self,
        child: &Component,
        origin: [i32; 2],
        angle: f64,
        reflection: bool,
        mag: f64,
        columns: i16,
        rows: i16,
        column_pitch: f64,
        row_pitch: f64,
    ) -> InstanceId {
        let placement = Placement {
            angle,
            mirror: reflection,
            mag,
            origin: [f64::from(origin[0]), f64::from(origin[1])],
        };
        let array = Array::rectangular(columns, rows, column_pitch, row_pitch);
        self.place(child, placement, array)
    }

    /// Places `child` by `placement`, kept as given (issue
    /// #29): a grid transform is an ordinary reference, and any other makes
    /// the component off grid, so its ports are exact and it is flattened to
    /// the grid before it is stored. Python's `add_ref` settles the placement
    /// ([`Placement::settled`]) first.
    ///
    pub fn add_ref_placed(&mut self, child: &Component, placement: Placement) -> InstanceId {
        self.place(child, placement, Array::rectangular(1, 1, 0.0, 0.0))
    }

    /// Places `child` **exactly on purpose** by `placement` (issue #29): `add_ref_off_grid`. The reference stays live at its exact
    /// transform, and makes the component off grid when it is off grid.
    ///
    pub fn add_ref_exact(&mut self, child: &Component, placement: Placement) -> InstanceId {
        let id = self.add_ref_placed(child, placement);
        self.placed[id.0].exact = true;
        let elem = self.placed[id.0].element;
        if let Some(Element::Sref(sref)) = self.elements.get_mut(elem) {
            sref.exact = Some(self.placed[id.0].placement.origin);
        }
        id
    }

    /// Adds `child` placed by `placement` and repeated by `array`, appending
    /// the reference element and the `Placed` entry.
    fn place(&mut self, child: &Component, placement: Placement, array: Array) -> InstanceId {
        self.changed();
        let element = self.elements.len();
        let origin = placement.grid_origin();
        // A bare (undeclared) child is referenced by its **content address** and
        // remembered, so the writer and a flatten resolve it;
        // a keyed child keeps its ordinary name and dependency.
        // The child's own bare children travel with it, so this component can
        // flatten or project through them.
        for source in &child.imports {
            if !self.imports.iter().any(|s| Arc::ptr_eq(s, source)) {
                self.imports.push(source.clone());
            }
        }
        if self.in_memory.is_empty() {
            self.in_memory = child.in_memory.clone();
        } else if !child.in_memory.is_empty() && !Arc::ptr_eq(&self.in_memory, &child.in_memory) {
            let memory = Arc::make_mut(&mut self.in_memory);
            for (child_name, child_cell) in child.in_memory.iter() {
                memory
                    .entry(child_name.clone())
                    .or_insert_with(|| child_cell.clone());
            }
        }
        let imported = child.import_identity();
        let sname = if let Some((name, _)) = &imported {
            if let Some((_, key)) = parse_cell_name(name) {
                self.dependencies.push(key.0);
            }
            name.to_string()
        } else if child.key == 0 {
            // No artifact for the intermediate copy: pass its dependencies
            // through to the parent that will actually be staged.
            self.dependencies.extend_from_slice(child.dependency_keys());
            let cell = child.to_cell();
            // A child that is already its own content address keeps it: a second
            // addressing would append the hash again, and a round trip carries
            // that.
            let name = if crate::is_content_addressed_cell(&cell.name, &cell) {
                cell.name.clone()
            } else {
                crate::content_addressed_name(&cell)
            };
            Arc::make_mut(&mut self.in_memory).insert(name.clone(), cell);
            name
        } else {
            self.dependencies.push(child.key);
            child.cell_name()
        };
        if array.is_single() {
            self.elements.push(Element::Sref(Sref {
                elflags: None,
                plex: None,
                sname: sname.clone(),
                target: None,
                strans: placement.strans(),
                origin,
                props: Vec::new(),
                exact: None,
            }));
        } else {
            self.elements.push(Element::Aref(Aref {
                elflags: None,
                plex: None,
                sname: sname.clone(),
                target: None,
                strans: placement.strans(),
                colrow: (array.columns, array.rows),
                xy: array_xy(&placement, &array),
                props: Vec::new(),
            }));
        }
        self.placed.push(Placed {
            element,
            name: None,
            child: Child {
                cell_name: sname,
                display_name: imported
                    .as_ref()
                    .map(|_| child.factory_name().to_owned())
                    .or_else(|| child.display_name().map(str::to_owned)),
                ports: Arc::from(child.ports.as_slice()),
                bbox: Some(child.bbox()),
                hull: child.hull(),
                labels: element_labels(&child.elements),
                reference: imported
                    .map(|(_, reference)| reference)
                    .or_else(|| child.reference().cloned()),
            },
            placement,
            array,
            removed: false,
            exact: false,
        });
        InstanceId(self.placed.len() - 1)
    }

    fn placed(&self, id: InstanceId) -> Result<&Placed, ComponentError> {
        match self.placed.get(id.0) {
            Some(placed) if !placed.removed => Ok(placed),
            _ => Err(ComponentError::NoInstance(id.0)),
        }
    }

    /// Applies `transform` to a reference, in the parent's frame, settled by
    /// the kind of transform (issue #29): a reference on the
    /// grid that stays Manhattan is snapped, as gdsfactory snaps an instance
    /// after every operation; an all-angle one, or one already placed
    /// exactly, is kept exact.
    fn transform_instance(
        &mut self,
        id: InstanceId,
        transform: &Placement,
    ) -> Result<(), ComponentError> {
        self.placed(id)?;
        self.changed();
        let placed = &mut self.placed[id.0];
        let composed = transform.compose(&placed.placement);
        placed.placement = if placed.placement.is_grid() && !placed.exact {
            composed.settled()
        } else {
            composed.cleaned()
        };
        Ok(())
    }

    /// A reference's transform.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    /// An instance's array: `(columns, rows, column_pitch,
    /// row_pitch)`, `1x1` when it is a plain reference. Pitches are in the
    /// reference's local frame, in grid units. For slanted arrays these are
    /// the column's x and row's y projections, not the full step vectors.
    ///
    pub fn instance_array(&self, id: InstanceId) -> Result<(i16, i16, f64, f64), ComponentError> {
        let placed = self.placed(id)?;
        Ok((
            placed.array.columns,
            placed.array.rows,
            placed.array.column[0],
            placed.array.row[1],
        ))
    }

    pub fn instance_placement(&self, id: InstanceId) -> Result<Placement, ComponentError> {
        Ok(self.placed(id)?.placement)
    }

    /// A new component holding **only** this reference: its
    /// element and placement, with the component's remembered children, so a
    /// caller can flatten just it (`Instance.to_component`). The parent is
    /// untouched.
    ///
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn reference_component(&self, id: InstanceId) -> Result<Component, ComponentError> {
        let placed = self.placed(id)?;
        let element = self
            .elements
            .get(placed.element)
            .cloned()
            .ok_or(ComponentError::NoInstance(id.0))?;
        let mut out = Component::new(self.name.clone());
        out.units = self.units;
        out.in_memory = self.in_memory.clone();
        out.imports.clone_from(&self.imports);
        out.dependencies = self.dependencies.clone();
        out.elements.push(element);
        out.placed.push(Placed {
            element: 0,
            name: placed.name.clone(),
            child: placed.child.clone(),
            placement: placed.placement,
            array: placed.array,
            removed: false,
            exact: placed.exact,
        });
        Ok(out)
    }

    /// Copies all drawn elements (shapes, paths, labels) and placed references
    /// from `source` into `self`, preserving exact transforms (including
    /// off-grid `exact`, magnification, arrays and explicit instance names)
    /// and internal connect intents between copied references.
    ///
    /// Returns `(source_id, copied_id)` pairs in placement order so a caller
    /// can remap ports or route links from `source` onto the new instances.
    pub fn copy_from(&mut self, source: &Component) -> Vec<(InstanceId, InstanceId)> {
        if source.elements.is_empty() && source.placed.iter().all(|p| p.removed) {
            return Vec::new();
        }
        self.changed();
        for imported in &source.imports {
            if !self.imports.iter().any(|s| Arc::ptr_eq(s, imported)) {
                self.imports.push(imported.clone());
            }
        }
        if !source.in_memory.is_empty() {
            if self.in_memory.is_empty() {
                self.in_memory = source.in_memory.clone();
            } else if !Arc::ptr_eq(&self.in_memory, &source.in_memory) {
                let memory = Arc::make_mut(&mut self.in_memory);
                for (name, cell) in source.in_memory.iter() {
                    memory.entry(name.clone()).or_insert_with(|| cell.clone());
                }
            }
        }
        self.dependencies.extend_from_slice(&source.dependencies);

        let mut copied = Vec::new();
        let mut id_map = HashMap::new();
        for (old_idx, placed) in source.placed.iter().enumerate() {
            if placed.removed {
                continue;
            }
            let Some(element) = source.elements.get(placed.element) else {
                continue;
            };
            let new_element = self.elements.len();
            self.elements.push(element.clone());
            let new_id = InstanceId(self.placed.len());
            self.placed.push(Placed {
                element: new_element,
                name: placed.name.clone(),
                child: placed.child.clone(),
                placement: placed.placement,
                array: placed.array,
                removed: false,
                exact: placed.exact,
            });
            let old_id = InstanceId(old_idx);
            copied.push((old_id, new_id));
            id_map.insert(old_id, new_id);
        }

        for element in &source.elements {
            if !matches!(element, Element::Sref(_) | Element::Aref(_)) {
                self.elements.push(element.clone());
            }
        }

        let remap_remote = |remote: &Remote| -> Option<Remote> {
            match remote {
                Remote::Instance(old_id, port) => id_map
                    .get(old_id)
                    .map(|&new_id| Remote::Instance(new_id, port.clone())),
                _ => None,
            }
        };
        for intent in &source.connects {
            if let (Some(first), Some(remote)) =
                (remap_remote(&intent.first), remap_remote(&intent.remote))
            {
                self.connects.push(ConnectIntent {
                    first,
                    remote,
                    kind: intent.kind,
                });
            }
        }

        copied
    }

    /// The name of the cell reference `id` places (gdsfactory's
    /// `Instance.cell.name`).
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn instance_cell_name(&self, id: InstanceId) -> Result<String, ComponentError> {
        Ok(self.placed(id)?.child.cell_name.clone())
    }

    /// Drops the reference `id` places: its `Placed` entry and the element it
    /// names (gdsfactory's `del component.insts[i]`). Every later placement keeps
    /// its own element, so the element indices after it shift down by one.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn remove_instance(&mut self, id: InstanceId) -> Result<(), ComponentError> {
        self.placed(id)?;
        self.changed();
        let element = self.placed[id.0].element;
        self.placed[id.0].removed = true;
        self.elements.remove(element);
        for other in self.placed.iter_mut().filter(|other| !other.removed) {
            if other.element > element {
                other.element -= 1;
            }
        }
        Ok(())
    }

    /// A reference's ports: its child's ports, placed.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component, or
    /// [`ComponentError::InvalidPortScale`] for an invalid scaled aperture.
    pub fn instance_ports(&self, id: InstanceId) -> Result<Vec<Port>, ComponentError> {
        let placed = self.placed(id)?;
        let mut ports = Vec::new();
        for (x, y) in placed.array.offsets() {
            let placement = placed.placement.compose(&Placement::translation([x, y]));
            ports.reserve(placed.child.ports.len());
            for port in placed.child.ports.iter() {
                ports.push(placement.try_port(port)?);
            }
        }
        Ok(ports)
    }

    /// A reference's port named `name`, placed. For an array reference a
    /// child port name is the element `(1, 1)` port, and an element port name
    /// `<port>_<row>_<column>` (1-based) is that
    /// element's port, named so; [`Component::instance_ports`] expands every
    /// element under the child's port names.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`], [`ComponentError::NoPort`] when
    /// the child has no such port, or [`ComponentError::InvalidPortScale`].
    pub fn instance_port(&self, id: InstanceId, name: &str) -> Result<Port, ComponentError> {
        let placed = self.placed(id)?;
        let own = placed_child_port(placed, name)?;
        placed.placement.try_port(&own)
    }

    /// A reference's labels, placed.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    ///
    pub fn instance_labels(&self, id: InstanceId) -> Result<Vec<InstanceLabel>, ComponentError> {
        let placed = self.placed(id)?;
        let mut labels = Vec::new();
        for (x, y) in placed.array.offsets() {
            let placement = placed.placement.compose(&Placement::translation([x, y]));
            for (string, origin, layer, texttype) in &placed.child.labels {
                let point = placement.apply([f64::from(origin[0]), f64::from(origin[1])]);
                labels.push((
                    string.clone(),
                    [on_grid(point[0]), on_grid(point[1])],
                    *layer,
                    *texttype,
                ));
            }
        }
        Ok(labels)
    }

    /// A reference's bounds: its child's bounds, placed.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn instance_bbox(&self, id: InstanceId) -> Result<Bbox, ComponentError> {
        Ok(self.placed(id)?.bounds())
    }

    /// The name of reference `id`: the explicit name set by
    /// [`Component::set_instance_name`], or the derived name
    /// `<definition leaf>_<x>_<y>[_A<angle>][_M]` (kfactory's rule, with the
    /// realized cell's hash dropped) when none was set.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    ///
    pub fn instance_name(&self, id: InstanceId) -> Result<String, ComponentError> {
        let placed = self.placed(id)?;
        Ok(placed.name.clone().unwrap_or_else(|| derived_name(placed)))
    }

    /// The explicit name of reference `id`, `None` when it is
    /// unnamed and reads back under its derived name.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    ///
    pub fn instance_explicit_name(&self, id: InstanceId) -> Result<Option<String>, ComponentError> {
        Ok(self.placed(id)?.name.clone())
    }

    /// Sets — or clears, with `None` — the explicit name of reference `id`,
    /// writing it to the reference's `PROPATTR 0` property.
    /// An unnamed reference carries no property and reads back under its
    /// derived name.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    ///
    pub fn set_instance_name(
        &mut self,
        id: InstanceId,
        name: Option<&str>,
    ) -> Result<(), ComponentError> {
        let element = self.placed(id)?.element;
        let name = name.map(str::to_owned);
        self.changed();
        self.placed[id.0].name = name.clone();
        set_element_name(&mut self.elements[element], name.as_deref());
        Ok(())
    }

    /// Every placed reference's name and handle, in placement order.
    ///
    #[must_use]
    pub fn instances(&self) -> Vec<(String, InstanceId)> {
        (0..self.placed.len())
            .filter_map(|index| {
                let id = InstanceId(index);
                self.instance_name(id).ok().map(|name| (name, id))
            })
            .collect()
    }

    /// The handle of the reference named `name`, if any.
    ///
    #[must_use]
    pub fn instance(&self, name: &str) -> Option<InstanceId> {
        (0..self.placed.len())
            .map(InstanceId)
            .find(|&id| matches!(self.instance_name(id), Ok(found) if found == name))
    }

    /// gdsfactory's `move(origin, destination=None)`: by `origin`, or so that
    /// `origin` lands on `destination`.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn move_instance(
        &mut self,
        id: InstanceId,
        origin: [f64; 2],
        destination: Option<[f64; 2]>,
    ) -> Result<(), ComponentError> {
        let offset = match destination {
            None => origin,
            Some(destination) => [destination[0] - origin[0], destination[1] - origin[1]],
        };
        self.transform_instance(id, &Placement::translation(offset))
    }

    /// gdsfactory's bound setters (`ref.xmin = value`, …): moves the
    /// reference so that side of its bounds is at `value`.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn set_instance_bound(
        &mut self,
        id: InstanceId,
        bound: Bound,
        value: f64,
    ) -> Result<(), ComponentError> {
        let bbox = self.instance_bbox(id)?;
        let offset = match bound {
            Bound::Xmin => [value - f64::from(bbox.min[0]), 0.0],
            Bound::Xmax => [value - f64::from(bbox.max[0]), 0.0],
            Bound::Ymin => [0.0, value - f64::from(bbox.min[1])],
            Bound::Ymax => [0.0, value - f64::from(bbox.max[1])],
            Bound::X => [
                value - (f64::from(bbox.min[0]) + f64::from(bbox.max[0])) / 2.0,
                0.0,
            ],
            Bound::Y => [
                0.0,
                value - (f64::from(bbox.min[1]) + f64::from(bbox.max[1])) / 2.0,
            ],
        };
        self.move_instance(id, offset, None)
    }

    /// gdsfactory's `rotate(angle, center=None)`: about the parent's origin,
    /// or about `center`.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn rotate_instance(
        &mut self,
        id: InstanceId,
        angle: f64,
        center: Option<[f64; 2]>,
    ) -> Result<(), ComponentError> {
        let rotation = Placement::rotation(angle);
        let transform = match center {
            None => rotation,
            Some(center) => Placement::translation(center)
                .compose(&rotation)
                .compose(&Placement::translation([-center[0], -center[1]])),
        };
        self.transform_instance(id, &transform)
    }

    /// gdsfactory's `mirror(p1=(0, 1), p2=(0, 0))`: across the line through
    /// `p1` and `p2`, with kfactory's displacement from the reference's
    /// bounds ([`kfactory_mirror`]).
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn mirror_instance(
        &mut self,
        id: InstanceId,
        p1: [f64; 2],
        p2: [f64; 2],
    ) -> Result<(), ComponentError> {
        let bbox = self.instance_bbox(id)?;
        self.transform_instance(id, &kfactory_mirror(p1, p2, bbox))
    }

    /// gdsfactory's `mirror_x(x=0)`: across the vertical line at `x`.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn mirror_x_instance(&mut self, id: InstanceId, x: f64) -> Result<(), ComponentError> {
        let transform = Placement {
            angle: 180.0,
            mirror: true,
            mag: 1.0,
            origin: [2.0 * x, 0.0],
        };
        self.transform_instance(id, &transform)
    }

    /// gdsfactory's `mirror_y(y=0)`: across the horizontal line at `y`.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component.
    pub fn mirror_y_instance(&mut self, id: InstanceId, y: f64) -> Result<(), ComponentError> {
        let transform = Placement {
            angle: 0.0,
            mirror: true,
            mag: 1.0,
            origin: [0.0, 2.0 * y],
        };
        self.transform_instance(id, &transform)
    }

    /// gdsfactory's `connect(port, other)`: puts the reference's port `port`
    /// on `other`, facing it. Like kfactory's default (`use_mirror=False`,
    /// `use_angle=True`), it replaces the reference's transform (rotation,
    /// translation, magnification) and keeps its reflection, XORed with
    /// `options.mirror`. Identical asymmetric apertures must face each other
    /// with opposite mirror flags after placement. The
    /// ports' profiles are compared (core width, core layer, domain) unless
    /// the matching `allow_*` is set.
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`], [`ComponentError::NoPort`],
    /// [`ComponentError::Mismatch`] or [`ComponentError::HandednessMismatch`].
    pub fn connect_instance(
        &mut self,
        id: InstanceId,
        port: &str,
        other: &Port,
        options: ConnectOptions,
    ) -> Result<(), ComponentError> {
        let placed = self.placed(id)?;
        // An array element's port (`o2_1_3`) is the child port shifted by the
        // element's pitch offset, so the whole array moves until that
        // element's port meets `other` (kfactory's `ports[name, ia, ib]`).
        let own = placed_child_port(placed, port)?;
        check_profiles(&own, other, options)?;
        let reflected = options.mirror ^ placed.placement.mirror;
        // KLayout's M90 (reflect about x, then turn 180°) or R180.
        let connection = Placement {
            angle: 180.0,
            mirror: reflected,
            mag: 1.0,
            origin: [0.0, 0.0],
        };
        // Port mirrors describe the aperture, not permission to reflect a
        // device. Use only the positions and headings to align the ports.
        let mut destination = Placement::of_port(other);
        destination.mirror = false;
        let mut from = Placement::of_port(&own);
        from.mirror = false;
        let placement = destination.compose(&connection).compose(&from.inverse());
        let (a, b) = (own.cross_section.value(), other.cross_section.value());
        if (own.mirror ^ placement.mirror) == other.mirror && a.requires_opposite_mirrors(b) {
            return Err(ComponentError::HandednessMismatch {
                port: own.name,
                other: other.name.clone(),
                suggestion: if options.mirror {
                    "mirror=False"
                } else {
                    "mirror=True"
                },
            });
        }
        self.changed();
        // Joined to an exact port, the reference is kept exact so the join
        // does not crack; otherwise it is settled by the kind of transform
        // (issue #29).
        let exact = other.exact.is_some();
        self.placed[id.0].exact = exact;
        self.placed[id.0].placement = if exact {
            placement.cleaned()
        } else {
            placement.settled()
        };
        Ok(())
    }
}

/// The name an instance reads back under: its explicit name,
/// else its derived one.
///
fn placed_instance_name(placed: &Placed) -> String {
    placed.name.clone().unwrap_or_else(|| derived_name(placed))
}

/// A recorded terminal's name in a `ModuleNet`.
///
fn terminal_name(terminal: &Terminal) -> String {
    match terminal {
        Terminal::Interface(name) => name.clone(),
        Terminal::Port { instance, port } => format!("{instance},{port}"),
        Terminal::Open => "open".to_owned(),
        Terminal::Ground => "ground".to_owned(),
        Terminal::Global(name) => format!("global {name}"),
        Terminal::Tap { bus, slice } => format!("{bus}[{slice}]"),
    }
}

/// A recorded terminal's identity key, for merging connects into nets.
///
fn terminal_key(terminal: &Terminal) -> String {
    match terminal {
        Terminal::Interface(name) => format!("i:{name}"),
        Terminal::Port { instance, port } => format!("p:{instance},{port}"),
        Terminal::Open => "open".to_owned(),
        Terminal::Ground => "ground".to_owned(),
        Terminal::Global(name) => format!("g:{name}"),
        Terminal::Tap { bus, slice } => format!("t:{bus}[{slice}]"),
    }
}

/// Finds a terminal's net root, with path compression.
///
fn find(parent: &mut HashMap<String, String>, key: &str) -> String {
    let mut root = key.to_owned();
    while let Some(next) = parent.get(&root) {
        if next == &root {
            break;
        }
        root = next.clone();
    }
    let mut node = key.to_owned();
    while node != root {
        let next = parent.get(&node).cloned().unwrap_or_else(|| root.clone());
        parent.insert(node.clone(), root.clone());
        node = next;
    }
    root
}

/// Joins two terminals' nets.
///
fn union(parent: &mut HashMap<String, String>, a: &str, b: &str) {
    let root_a = find(parent, a);
    let root_b = find(parent, b);
    if root_a != root_b {
        parent.insert(root_a, root_b);
    }
}

/// Whether a recorded connect has the interface port `name` at either end.
///
fn names_interface(intent: &ConnectIntent, name: &str) -> bool {
    [&intent.first, &intent.remote]
        .into_iter()
        .any(|end| matches!(end, Remote::Interface(port) if port == name))
}

/// `end`, with the interface port `from` renamed `to`.
///
fn renamed(end: &Remote, from: &str, to: &str) -> Remote {
    match end {
        Remote::Interface(port) if port == from => Remote::Interface(to.to_owned()),
        other => other.clone(),
    }
}

/// Whether two port angles, in degrees, face the same way.
fn same_direction(a: f64, b: f64) -> bool {
    let turn = (a - b).rem_euclid(360.0);
    turn < 1e-6 || 360.0 - turn < 1e-6
}

/// A recorded module plus the definition names needed to name its instances in
/// a circuit file.
///
#[derive(Clone, Debug)]
struct Recorded {
    module: Module,
    names: HashMap<DefinitionId, String>,
    report: CircuitReport,
    /// The `@cell(derived_from=…)` override, when the circuit came from the
    /// store. `None` when the circuit is derived from the
    /// geometry, whose `derived_from` is the component's own reference.
    derived_from: Option<Reference>,
}

/// The name an unnamed reference reads back under: `<definition leaf>_<x>_<y>`,
/// plus `_A<angle>` when turned (a decimal point becomes `p`) and `_M` when
/// mirrored — kfactory's rule, with a realized child's content-addressed hash
/// dropped.
///
fn derived_name(placed: &Placed) -> String {
    let origin = placed.placement.grid_origin();
    // An instance reads back under the cell it places, **with its settings**: a
    // child's own name is `<leaf>_<params>`, and the leaf
    // alone is ambiguous — a fiber's core and cladding are both `circle` at the
    // same place, and one of them silently vanished from the netlist because
    // both derived the same name. A content address (`<name>@<hash>`, or a
    // `<name>$<key>`) is a hash, not a name, so it is stripped.
    //
    let placed_name = parse_cell_name(&placed.child.cell_name)
        .map_or(placed.child.cell_name.as_str(), |(name, _)| name);
    // A content address (`<name>@<hash>`) or a store key (`<name>$<key>`) is a
    // hash, not a name: both are stripped, or an instance name would carry one
    // and disagree with the same instance's schematic name (an LVS reads
    // both).
    let placed_name = placed_name
        .split('@')
        .next()
        .and_then(|name| name.split('$').next())
        .unwrap_or(placed_name);
    let leaf = if placed_name.is_empty() {
        placed_name
    } else {
        placed_name.rsplit('.').next().unwrap_or(placed_name)
    };
    // The child's own name carries its settings; the definition's leaf does not.
    let base = placed
        .child
        .display_name
        .as_deref()
        .unwrap_or(leaf)
        .to_owned();
    let base = base.as_str();
    let mut name = format!("{}_{}_{}", base, origin[0], origin[1]);
    let angle = placed.placement.angle;
    if angle != 0.0 {
        if angle.fract() == 0.0 {
            name.push_str(&format!("_A{}", angle as i64));
        } else {
            name.push_str(&format!("_A{}", angle.to_string().replace('.', "p")));
        }
    }
    if placed.placement.mirror {
        name.push_str("_M");
    }
    name
}

/// Writes (or clears) the `PROPATTR 0` name property on an element, leaving any
/// other property untouched.
///
fn set_element_name(element: &mut Element, name: Option<&str>) {
    let props = element.props_mut();
    props.retain(|property| property.attr != PROP_NAME);
    if let Some(name) = name {
        props.push(Property {
            attr: PROP_NAME,
            value: name.to_owned(),
        });
    }
}

/// The explicit name a reference carries, its `PROPATTR 0` property, or `None`.
fn element_name(element: &Element) -> Option<String> {
    element
        .props()
        .iter()
        .find(|property| property.attr == PROP_NAME)
        .map(|property| property.value.clone())
}

/// The child's port named `name`.
/// The `(layer, datatype)` of a layer-bearing element, if it has one.
fn element_layer(element: &Element) -> Option<(i16, i16)> {
    match element {
        Element::Boundary(e) => Some((e.layer, e.datatype)),
        Element::Path(e) => Some((e.layer, e.datatype)),
        Element::Text(e) => Some((e.layer, e.texttype)),
        _ => None,
    }
}

/// Mutable `(layer, datatype)` of a layer-bearing element.
fn element_layer_mut(element: &mut Element) -> Option<(&mut i16, &mut i16)> {
    match element {
        Element::Boundary(e) => Some((&mut e.layer, &mut e.datatype)),
        Element::Path(e) => Some((&mut e.layer, &mut e.datatype)),
        Element::Text(e) => Some((&mut e.layer, &mut e.texttype)),
        _ => None,
    }
}

/// The `(string, origin, layer, texttype)` of a set of elements' text.
fn element_labels(elements: &[Element]) -> Vec<(String, [i32; 2], i16, i16)> {
    elements
        .iter()
        .filter_map(|element| match element {
            Element::Text(text) => {
                Some((text.string.clone(), text.origin, text.layer, text.texttype))
            }
            _ => None,
        })
        .collect()
}

/// The port `name` of a placed reference, in the reference's local frame: its
/// child's port, or for an array reference an element port
/// `<port>_<row>_<column>` (1-based) — the child port
/// shifted by that element's pitch offset and named by the element. A child
/// port that is itself spelled like an element port wins.
///
fn placed_child_port(placed: &Placed, name: &str) -> Result<Port, ComponentError> {
    if let Ok(port) = child_port(&placed.child, name) {
        return Ok(port.clone());
    }
    let array = placed.array;
    let element = gdsf_types::Array {
        columns: array.columns.max(1),
        rows: array.rows.max(1),
        column_pitch: 0.0,
        row_pitch: 0.0,
    }
    .element_port(name);
    let Some((base, column, row)) = element else {
        return child_port(&placed.child, name).cloned();
    };
    let port = child_port(&placed.child, base)?;
    let offset = array.offset(column - 1, row - 1);
    let mut own = Placement::translation(offset).port(port);
    own.name = name.to_owned();
    Ok(own)
}

fn child_port<'a>(child: &'a Child, name: &str) -> Result<&'a Port, ComponentError> {
    child
        .ports
        .iter()
        .find(|port| port.name == name)
        .ok_or_else(|| ComponentError::NoPort {
            child: child.cell_name.clone(),
            port: name.to_owned(),
            known: child
                .ports
                .iter()
                .map(|port| port.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        })
}

/// gdsfactory's port check before a connection: the two cross-sections must be
/// equal, unless the caller allows the mismatch.
///
fn check_profiles(own: &Port, other: &Port, options: ConnectOptions) -> Result<(), ComponentError> {
    let (mine, theirs) = (own.cross_section.value(), other.cross_section.value());
    let mismatch = |what, detail: String, flag| ComponentError::Mismatch {
        port: own.name.clone(),
        other: other.name.clone(),
        what,
        detail,
        flag,
    };
    if !options.allow_type_mismatch && !own.domain.compatible(other.domain) {
        return Err(mismatch(
            "domains",
            format!("{} and {}", own.domain.name(), other.domain.name()),
            "allow_type_mismatch",
        ));
    }
    // A connection aligns the ports' cores, so compare the core group's bands; the extra bands may differ (a heater over a waveguide).
    // The rule lives in one place.
    //
    let widths =
        |core: &[(i16, i16, i32)]| core.iter().map(|&(_, _, width)| width).collect::<Vec<_>>();
    let layers = |core: &[(i16, i16, i32)]| {
        core.iter()
            .map(|&(layer, datatype, _)| (layer, datatype))
            .collect::<Vec<_>>()
    };
    let (a, b) = (mine.core_band_keys(), theirs.core_band_keys());
    if !options.allow_width_mismatch && widths(&a) != widths(&b) {
        return Err(mismatch(
            "widths",
            format!("{:?} and {:?} dbu", widths(&a), widths(&b)),
            "allow_width_mismatch",
        ));
    }
    if !options.allow_layer_mismatch && layers(&a) != layers(&b) {
        return Err(mismatch(
            "layers",
            format!("{:?} and {:?}", layers(&a), layers(&b)),
            "allow_layer_mismatch",
        ));
    }
    Ok(())
}

/// A placed child's bounds: its turned box, or for an exact reference off
/// the quarter turns the box of its placed hull, so a reference that stays
/// live is bounded by what it draws, as its baked geometry would be (issue
/// #29). A plain reference keeps its turned box until it is baked.
fn placed_bbox(placement: &Placement, child: &Child, exact: bool) -> Bbox {
    if !exact || placement.is_manhattan() || child.hull.is_empty() {
        return placement.bbox(child.bbox.unwrap_or(Bbox::EMPTY));
    }
    let mut bbox = Bbox::EMPTY;
    for point in placed_points(placement, child, exact) {
        bbox.include(point);
    }
    bbox
}

/// A placed child's outline points: an exact reference's hull placed, else
/// its turned box's corners.
fn placed_points(placement: &Placement, child: &Child, exact: bool) -> Vec<[i32; 2]> {
    if !exact || child.hull.is_empty() {
        return bbox_corners(placement.bbox(child.bbox.unwrap_or(Bbox::EMPTY)));
    }
    child
        .hull
        .iter()
        .map(|point| {
            let [x, y] = placement.apply([f64::from(point[0]), f64::from(point[1])]);
            [on_grid(x), on_grid(y)]
        })
        .collect()
}

fn bbox_corners(bbox: Bbox) -> Vec<[i32; 2]> {
    if bbox.is_empty() {
        return Vec::new();
    }
    vec![
        bbox.min,
        [bbox.max[0], bbox.min[1]],
        [bbox.min[0], bbox.max[1]],
        bbox.max,
    ]
}

/// A stored cell's hull from its own shapes; empty (so its box is used) when
/// it holds references, whose geometry is not at hand.
fn cell_hull(cell: &Cell) -> Vec<[i32; 2]> {
    let mut points = Vec::new();
    for element in &cell.elements {
        match element {
            Element::Boundary(boundary) => points.extend(boundary.geometry.exterior().points()),
            Element::Node(node) => points.extend(node.xy.as_chunks::<2>().0),
            Element::Box(boxed) => points.extend(boxed.xy.as_chunks::<2>().0),
            Element::Path(path) => points.extend(bbox_corners(path.stroked_bbox())),
            Element::Text(text) => points.push(text.origin),
            Element::Sref(_) | Element::Aref(_) => return Vec::new(),
        }
    }
    convex_hull(points)
}

fn discard_interior(points: &mut Vec<[i32; 2]>) {
    let sum = |[x, y]: [i32; 2]| i64::from(x) + i64::from(y);
    let diff = |[x, y]: [i32; 2]| i64::from(x) - i64::from(y);
    let [mut sw, mut ne, mut nw, mut se] = [points[0]; 4];
    for &p in &points[1..] {
        if sum(p) < sum(sw) {
            sw = p;
        }
        if sum(p) > sum(ne) {
            ne = p;
        }
        if diff(p) < diff(nw) {
            nw = p;
        }
        if diff(p) > diff(se) {
            se = p;
        }
    }

    // Every point strictly inside has a witness in each open quadrant.
    let left = sw[0].max(nw[0]);
    let right = se[0].min(ne[0]);
    let bottom = sw[1].max(se[1]);
    let top = nw[1].min(ne[1]);
    if left < right && bottom < top {
        points.retain(|&[x, y]| x <= left || x >= right || y <= bottom || y >= top);
    }
}

/// The convex hull of `points` (Andrew's monotone chain), counter-clockwise.
fn convex_hull(mut points: Vec<[i32; 2]>) -> Vec<[i32; 2]> {
    if points.len() >= 256 {
        discard_interior(&mut points);
    }
    points.sort_unstable();
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    let cross = |o: [i32; 2], a: [i32; 2], b: [i32; 2]| {
        (i128::from(a[0]) - i128::from(o[0])) * (i128::from(b[1]) - i128::from(o[1]))
            - (i128::from(a[1]) - i128::from(o[1])) * (i128::from(b[0]) - i128::from(o[0]))
    };
    let mut hull: Vec<[i32; 2]> = Vec::with_capacity(points.len() * 2);
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &[i32; 2]>> = if pass == 0 {
            Box::new(points.iter())
        } else {
            Box::new(points.iter().rev())
        };
        for &point in iter {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0
            {
                hull.pop();
            }
            hull.push(point);
        }
        hull.pop();
    }
    hull
}

fn include_xy(bbox: &mut Bbox, xy: &[i32]) {
    for point in xy.as_chunks::<2>().0 {
        bbox.include(*point);
    }
}

impl Component {
    /// Flatten: replace every reference with the child's own geometry,
    /// recursively, transformed into this component's frame, and drop the
    /// references. `resolve` returns the cell a reference's
    /// `sname` names. The component's `dependencies` is kept, so the flattened
    /// children remain inputs.
    ///
    /// `merge` unions the baked boundaries per layer: a
    /// flattened cell is then the region a GDS reader sees, with abutting
    /// pieces welded and overlaps removed. `false` keeps the separate pieces.
    ///
    ///
    /// # Errors
    ///
    /// Propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn flatten_with(
        &mut self,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
        merge: bool,
    ) -> Result<(), SdkError> {
        self.flatten_layers_with(resolve, merge, None)
    }

    /// [`Component::flatten_with`] restricted to `layers`: with `Some`, only
    /// the boundaries and paths on those `(layer, datatype)` pairs are baked
    /// and every other element is dropped, and a referenced cell whose subtree
    /// has none of them is resolved once and skipped. What is kept is placed
    /// exactly as the full flatten places it, so a reader of those layers sees
    /// the same region. `None` keeps everything.
    ///
    /// # Errors
    ///
    /// Propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn flatten_layers_with(
        &mut self,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
        merge: bool,
        layers: Option<&[(i16, i16)]>,
    ) -> Result<(), SdkError> {
        let mut filter = LayerFilter::new(layers);
        let mut elements: Vec<Element> = Vec::new();
        for element in &self.elements {
            if !matches!(element, Element::Sref(_) | Element::Aref(_)) && filter.keeps(element) {
                elements.push(element.clone());
            }
        }
        let placed = std::mem::take(&mut self.placed);
        // An absorbed or removed handle keeps its slot, but its old
        // element index may now belong to a different child.
        for reference in placed.iter().filter(|reference| !reference.removed) {
            let target = match self.elements.get(reference.element) {
                Some(Element::Sref(sref)) => sref.sname.clone(),
                Some(Element::Aref(aref)) => aref.sname.clone(),
                _ => continue,
            };
            if !filter.reaches(&target, resolve)? {
                continue;
            }
            let cell = filter.load(&target, resolve)?;
            for (x, y) in reference.array.offsets() {
                let placement = reference.placement.compose(&Placement::translation([x, y]));
                bake_cell(&cell, &placement, resolve, &mut filter, &mut elements)?;
            }
        }
        self.changed();
        self.elements = elements;
        if merge {
            self.merge(None);
        }
        Ok(())
    }

    /// Fractionally flattens **one** reference: `levels == 0`
    /// bakes the reference's whole subtree into this component's elements;
    /// `levels > 0` promotes its sub-instances up `levels` levels (composed
    /// transforms) and keeps them as this component's own references, so
    /// `levels == 1` replaces the reference with its child's contents. An
    /// array sub-reference is baked whole regardless of `levels`. Every other
    /// reference keeps its handle. The reference's element and slot are
    /// tombstoned.
    ///
    ///
    /// # Errors
    ///
    /// [`ComponentError::NoInstance`] for a handle of another component, and
    /// propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn flatten_reference_with(
        &mut self,
        id: InstanceId,
        levels: usize,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<(), SdkError> {
        let (element, placement, array, target) = {
            let reference = self.placed(id)?;
            let target = match self.elements.get(reference.element) {
                Some(Element::Sref(sref)) => sref.sname.clone(),
                Some(Element::Aref(aref)) => aref.sname.clone(),
                _ => return Err(ComponentError::NoInstance(id.0).into()),
            };
            (
                reference.element,
                reference.placement,
                reference.array,
                target,
            )
        };
        let cell = resolve(&target)?;
        self.changed();
        self.placed[id.0].removed = true;
        self.elements.remove(element);
        for other in self.placed.iter_mut().filter(|other| !other.removed) {
            if other.element > element {
                other.element -= 1;
            }
        }
        let mut baked: Vec<Element> = Vec::new();
        let mut filter = LayerFilter::new(None);
        for (x, y) in array.offsets() {
            let placed = placement.compose(&Placement::translation([x, y]));
            if levels == 0 {
                bake_cell(&cell, &placed, resolve, &mut filter, &mut baked)?;
            } else {
                self.insert_cell(&cell, &placed, levels, resolve, &mut baked)?;
            }
        }
        self.elements.extend(baked);
        Ok(())
    }

    /// Clips the component to the box `min`..`max`, in database units, placed
    /// cells included. A reference inside the box stays, one outside is dropped,
    /// and one across an edge is opened one level at a time, so only the cells on
    /// the edge lose their hierarchy. The copies of an array across an edge become
    /// references of their own. An off-grid reference is baked whole.
    ///
    /// # Errors
    ///
    /// Propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn clip_with(
        &mut self,
        min: [i32; 2],
        max: [i32; 2],
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<(), SdkError> {
        self.resolve_children(true, |name| resolve(name).map(Some))?;
        let outside = |bbox: &Bbox| (0..2).any(|i| bbox.max[i] < min[i] || max[i] < bbox.min[i]);
        let lengths = (
            self.placed.len(),
            self.elements.len(),
            self.dependencies.len(),
        );
        let bounds = (self.stored_bbox, self.stored_hull.clone());
        let mut dropped = Vec::new();
        // Opening an edge only appends children. Retire handles once every read succeeded.
        let mut index = 0;
        while index < self.placed.len() {
            let id = InstanceId(index);
            index += 1;
            if self.placed[id.0].removed {
                continue;
            }
            let bbox = self.instance_bbox(id)?;
            if bbox.is_empty() || (0..2).all(|i| min[i] <= bbox.min[i] && bbox.max[i] <= max[i]) {
                continue;
            }
            dropped.push(id.0);
            if !outside(&bbox) {
                if let Err(error) = self.open_reference(id, &outside, resolve) {
                    self.placed.truncate(lengths.0);
                    self.elements.truncate(lengths.1);
                    self.dependencies.truncate(lengths.2);
                    (self.stored_bbox, self.stored_hull) = bounds;
                    return Err(error);
                }
            }
        }
        if !dropped.is_empty() {
            self.changed();
        }
        for index in &mut dropped {
            let placed = &mut self.placed[*index];
            placed.removed = true;
            *index = placed.element;
        }
        self.drop_elements(dropped);
        crate::boolean::clip(self, min, max);
        Ok(())
    }

    /// Replaces the reference `id` by what it holds, one level down and without
    /// the references that are `outside`: the copies of an array become
    /// references of their own, a single reference gives up its contents.
    fn open_reference(
        &mut self,
        id: InstanceId,
        outside: &dyn Fn(&Bbox) -> bool,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<(), SdkError> {
        let reference = &self.placed[id.0];
        let (child, exact) = (reference.child.clone(), reference.exact);
        let (origin, array) = (reference.placement, reference.array);
        let cell = resolve(&child.cell_name)?;
        let mut baked = Vec::new();
        for (x, y) in array.offsets() {
            let placement = origin.compose(&Placement::translation([x, y]));
            if !array.is_single() && outside(&placed_bbox(&placement, &child, exact)) {
                continue;
            }
            if !placement.is_grid() {
                bake_cell(
                    &cell,
                    &placement,
                    resolve,
                    &mut LayerFilter::new(None),
                    &mut baked,
                )?;
            } else if array.is_single() {
                self.insert_near(&cell, &placement, outside, resolve, &mut baked)?;
            } else {
                self.place_child(child.clone(), placement, exact);
            }
        }
        self.elements.extend(baked);
        Ok(())
    }

    /// Appends `cell`'s own elements into `baked` and places its references that
    /// are not `outside`, an array as one reference per copy.
    fn insert_near(
        &mut self,
        cell: &Cell,
        placement: &Placement,
        outside: &dyn Fn(&Bbox) -> bool,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
        baked: &mut Vec<Element>,
    ) -> Result<(), SdkError> {
        let mut load = |name: &str| -> Result<Child, SdkError> {
            let cell = resolve(name)?;
            Ok(resolved_child(name, &cell, cell.bbox))
        };
        let mut place = |child: &Child, copy: Placement, exact: bool| {
            let placed = placement.compose(&copy);
            let bbox = placed_bbox(&placed, child, exact);
            if bbox.is_empty() || !outside(&bbox) {
                self.place_child(child.clone(), placed, exact);
            }
        };
        for element in &cell.elements {
            match element {
                Element::Sref(sref) => place(
                    &load(&sref.sname)?,
                    Placement::from_sref(sref),
                    sref.exact_origin().is_some(),
                ),
                Element::Aref(aref) => {
                    let child = load(&aref.sname)?;
                    for copy in array_placements(aref) {
                        place(&child, copy, false);
                    }
                }
                other => baked.push(transform_element(other, placement)),
            }
        }
        Ok(())
    }

    /// Removes the elements at the indices `dropped`, which no placement names
    /// any more, in one pass.
    fn drop_elements(&mut self, mut dropped: Vec<usize>) {
        if dropped.is_empty() {
            return;
        }
        dropped.sort_unstable();
        let mut index = 0;
        self.elements.retain(|_| {
            index += 1;
            dropped.binary_search(&(index - 1)).is_err()
        });
        for placed in self.placed.iter_mut().filter(|placed| !placed.removed) {
            placed.element -= dropped.partition_point(|&element| element < placed.element);
        }
    }

    /// Appends `cell`'s placed contents: its own elements into `baked`, and its
    /// references either promoted into this component (`levels <= 1`) or
    /// recursed into (`levels > 1`). An array is baked whole. The promote half
    /// of a partial flatten.
    ///
    fn insert_cell(
        &mut self,
        cell: &Cell,
        placement: &Placement,
        levels: usize,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
        baked: &mut Vec<Element>,
    ) -> Result<(), SdkError> {
        let mut filter = LayerFilter::new(None);
        for element in &cell.elements {
            match element {
                Element::Sref(sref) => {
                    let child = resolve(&sref.sname)?;
                    let inner = Placement::from_sref(sref);
                    let placed = placement.compose(&inner);
                    if levels <= 1 {
                        let bbox = Component::from_cell(child.clone()).bbox();
                        self.promote(
                            &sref.sname,
                            &child,
                            placed,
                            bbox,
                            sref.exact_origin().is_some(),
                        );
                    } else {
                        self.insert_cell(&child, &placed, levels - 1, resolve, baked)?;
                    }
                }
                Element::Aref(aref) => {
                    let child = resolve(&aref.sname)?;
                    for copy in array_placements(aref) {
                        bake_cell(
                            &child,
                            &placement.compose(&copy),
                            resolve,
                            &mut filter,
                            baked,
                        )?;
                    }
                }
                other => baked.push(transform_element(other, placement)),
            }
        }
        Ok(())
    }

    /// Promotes a resolved `cell` into this component as a reference named
    /// `sname`, at `placement`, remembering its ports, `bbox`, labels and (when
    /// the name is keyed) its dependency.
    ///
    fn promote(
        &mut self,
        sname: &str,
        cell: &Cell,
        placement: Placement,
        bbox: Bbox,
        exact: bool,
    ) -> InstanceId {
        self.place_child(resolved_child(sname, cell, bbox), placement, exact)
    }

    /// Places `child`, whose summary is known, as an unnamed single reference.
    fn place_child(&mut self, child: Child, placement: Placement, exact: bool) -> InstanceId {
        self.changed();
        let element = self.elements.len();
        if let Some((_, key)) = parse_cell_name(&child.cell_name) {
            self.dependencies.push(key.0);
        }
        self.elements.push(Element::Sref(Sref {
            elflags: None,
            plex: None,
            sname: child.cell_name.clone(),
            target: None,
            strans: placement.strans(),
            origin: placement.grid_origin(),
            props: Vec::new(),
            exact: exact.then_some(placement.origin),
        }));
        self.placed.push(Placed {
            element,
            name: None,
            child,
            placement,
            array: Array::rectangular(1, 1, 0.0, 0.0),
            removed: false,
            exact,
        });
        InstanceId(self.placed.len() - 1)
    }

    /// Unions this component's boundaries per layer, in place: abutting boundaries weld into one and overlaps are removed,
    /// while other element types are kept. `layer` selects a single
    /// `(layer, datatype)` pair; `None` merges every layer.
    ///
    pub fn merge(&mut self, layer: Option<(i16, i16)>) {
        self.edit_shapes(|elements| crate::boolean::merge_elements(elements, layer));
    }

    /// Flattens an off-grid component **to the grid**: bakes
    /// the whole subtree of every reference whose placement is not on grid
    /// (`flatten_reference_with(id, 0)`), without merging, so no reference is left at an off-grid placement. A
    /// reference on grid stays a reference: placing an integer cell on grid
    /// rounds nothing, so baking it would only lose hierarchy (issue #29).
    /// Each baked boundary is rounded once from its exact points and keeps
    /// them, and the ports keep theirs: a parent placing the result off grid
    /// still rounds once. With `keep_exact`, a reference placed exactly on
    /// purpose ([`Component::has_exact_placements`]) stays live: that is the
    /// bake at a cell's return, and the store or the writer bakes the rest.
    /// `resolve` returns the cell a reference's `sname` names.
    ///
    ///
    /// # Errors
    ///
    /// Propagates `resolve`'s error (a reference that cannot be resolved).
    pub fn flatten_to_grid(
        &mut self,
        keep_exact: bool,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<(), SdkError> {
        let off_grid: Vec<InstanceId> = self
            .placed
            .iter()
            .enumerate()
            .filter(|(_, placed)| {
                !placed.removed
                    && (!placed.placement.is_grid() || !array_is_grid(&placed.array))
                    && !(keep_exact && placed.exact)
            })
            .map(|(index, _)| InstanceId(index))
            .collect();
        for id in off_grid {
            self.flatten_reference_with(id, 0, resolve)?;
        }
        Ok(())
    }
}

/// Whether an array's local pitches place every copy on the grid.
fn array_is_grid(array: &Array) -> bool {
    (array.columns <= 1 || array.column.into_iter().all(is_on_grid))
        && (array.rows <= 1 || array.row.into_iter().all(is_on_grid))
}

/// Whether an array reference's transform, origin and steps are on the grid.
fn aref_is_grid(aref: &Aref) -> bool {
    if !Placement::from_strans(aref.strans.as_ref(), aref.origin()).is_grid() {
        return false;
    }
    let xy = aref.xy.as_chunks::<2>().0;
    if xy.len() != 3 {
        return true;
    }
    let columns = i64::from(aref.colrow.0.max(1));
    let rows = i64::from(aref.colrow.1.max(1));
    let origin = [i64::from(xy[0][0]), i64::from(xy[0][1])];
    let whole = |corner: [i32; 2], count: i64| {
        (i64::from(corner[0]) - origin[0]) % count == 0
            && (i64::from(corner[1]) - origin[1]) % count == 0
    };
    whole(xy[1], columns) && whole(xy[2], rows)
}

/// Whether `cell` carries any reference or array whose placement or array
/// steps are not on the database grid.
#[must_use]
pub fn cell_has_off_grid_placements(cell: &Cell) -> bool {
    cell.elements.iter().any(|element| match element {
        Element::Sref(sref) => !Placement::from_sref(sref).is_grid(),
        Element::Aref(aref) => !aref_is_grid(aref),
        _ => false,
    })
}

/// Appends `cell`'s geometry, placed by `placement`, into `elements`,
/// recursing into its own references.
///
/// When `placement` is off grid, the referenced cell's local boundaries are
/// unioned per layer in exact coordinates before `placement` is applied and
/// rounded: abutting T-junctions inside the child (such as a taper meeting the
/// wider body of an MMI) then share vertices on one outline rather than
/// separating into sub-dbu cracks when rotated vertices round independently.
fn bake_cell(
    cell: &Cell,
    placement: &Placement,
    resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    filter: &mut LayerFilter,
    elements: &mut Vec<Element>,
) -> Result<(), SdkError> {
    if !placement.is_grid() {
        let mut local: Vec<Element> = Vec::new();
        bake_cell_raw(cell, &Placement::IDENTITY, resolve, filter, &mut local)?;
        gdsf_types::boolean::merge_elements_exact(&mut local, None);
        elements.extend(
            local
                .iter()
                .map(|element| transform_element(element, placement)),
        );
        return Ok(());
    }
    bake_cell_raw(cell, placement, resolve, filter, elements)
}

/// The summary a placement keeps of the resolved `cell` it names.
fn resolved_child(sname: &str, cell: &Cell, bbox: Bbox) -> Child {
    Child {
        cell_name: sname.to_owned(),
        display_name: None,
        ports: Arc::from(cell.ports.as_slice()),
        bbox: Some(bbox),
        hull: cell_hull(cell),
        labels: element_labels(&cell.elements),
        reference: None,
    }
}

/// The placement of every copy in an array reference, column by column.
///
/// The step vectors are measured after the array's own transform, so they move
/// a copy that is already rotated and mirrored.
fn array_placements(aref: &Aref) -> impl Iterator<Item = Placement> {
    let base = Placement::from_strans(aref.strans.as_ref(), aref.origin());
    let (column, row) = aref.step_vectors();
    let (columns, rows) = aref.colrow;
    (0..columns.max(1)).flat_map(move |i| {
        (0..rows.max(1)).map(move |j| {
            let offset = [0, 1].map(|axis| column[axis] * f64::from(i) + row[axis] * f64::from(j));
            Placement::translation(offset).compose(&base)
        })
    })
}

fn bake_cell_raw(
    cell: &Cell,
    placement: &Placement,
    resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    filter: &mut LayerFilter,
    elements: &mut Vec<Element>,
) -> Result<(), SdkError> {
    for element in &cell.elements {
        match element {
            Element::Sref(sref) => {
                if !filter.reaches(&sref.sname, resolve)? {
                    continue;
                }
                let child = filter.load(&sref.sname, resolve)?;
                let inner = Placement::from_sref(sref);
                bake_cell(
                    &child,
                    &placement.compose(&inner),
                    resolve,
                    filter,
                    elements,
                )?;
            }
            Element::Aref(aref) => {
                if !filter.reaches(&aref.sname, resolve)? {
                    continue;
                }
                let child = filter.load(&aref.sname, resolve)?;
                for copy in array_placements(aref) {
                    bake_cell(&child, &placement.compose(&copy), resolve, filter, elements)?;
                }
            }
            other => {
                if filter.keeps(other) {
                    elements.push(transform_element(other, placement));
                }
            }
        }
    }
    Ok(())
}

/// A cell loaded for baking: a kept cell comes from the filter's cache, and
/// an unfiltered bake resolves its child directly.
enum Loaded {
    Cached(Arc<Cell>),
    Owned(Cell),
}

impl std::ops::Deref for Loaded {
    type Target = Cell;

    fn deref(&self) -> &Cell {
        match self {
            Self::Cached(cell) => cell,
            Self::Owned(cell) => cell,
        }
    }
}

/// Which elements a flatten bakes: all of them, or only the boundaries and
/// paths on a set of layers. It remembers per cell name whether the subtree
/// holds any and caches the kept cells, so each cell is resolved once.
struct LayerFilter<'a> {
    layers: Option<&'a [(i16, i16)]>,
    reached: HashMap<String, bool>,
    cells: HashMap<String, Arc<Cell>>,
}

impl<'a> LayerFilter<'a> {
    fn new(layers: Option<&'a [(i16, i16)]>) -> Self {
        Self {
            layers,
            reached: HashMap::new(),
            cells: HashMap::new(),
        }
    }

    fn keeps(&self, element: &Element) -> bool {
        let Some(layers) = self.layers else {
            return true;
        };
        match element {
            Element::Boundary(b) => layers.contains(&(b.layer, b.datatype)),
            Element::Path(p) => layers.contains(&(p.layer, p.datatype)),
            _ => false,
        }
    }

    /// Whether the cell `name` or anything below it has an element to keep.
    fn reaches(
        &mut self,
        name: &str,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<bool, SdkError> {
        if self.layers.is_none() {
            return Ok(true);
        }
        if let Some(&known) = self.reached.get(name) {
            return Ok(known);
        }
        let cell = resolve(name)?;
        let mut found = false;
        for element in &cell.elements {
            let hit = match element {
                Element::Sref(sref) => self.reaches(&sref.sname, resolve)?,
                Element::Aref(aref) => self.reaches(&aref.sname, resolve)?,
                other => self.keeps(other),
            };
            if hit {
                found = true;
                break;
            }
        }
        if found {
            self.cells.insert(name.to_owned(), Arc::new(cell));
        }
        self.reached.insert(name.to_owned(), found);
        Ok(found)
    }

    /// The cell `name`, from the cache when a filtered flatten kept it.
    fn load(
        &mut self,
        name: &str,
        resolve: &mut dyn FnMut(&str) -> Result<Cell, SdkError>,
    ) -> Result<Loaded, SdkError> {
        if let Some(cell) = self.cells.get(name) {
            return Ok(Loaded::Cached(Arc::clone(cell)));
        }
        Ok(Loaded::Owned(resolve(name)?))
    }
}

/// `element` placed by `placement`, its coordinates on the grid.
fn transform_element(element: &Element, placement: &Placement) -> Element {
    match element {
        Element::Boundary(boundary) => Element::Boundary(transform_boundary(boundary, placement)),
        Element::Path(path) => Element::Path(Path {
            xy: transform_xy(&path.xy, placement),
            bgn_extn: path.bgn_extn.map(|value| scaled(value, placement.mag)),
            end_extn: path.end_extn.map(|value| scaled(value, placement.mag)),
            width: path.width.map(|value| scaled(value, placement.mag)),
            ..path.clone()
        }),
        Element::Box(box_) => Element::Box(GdsBox {
            xy: transform_xy(&box_.xy, placement),
            ..box_.clone()
        }),
        Element::Node(node) => Element::Node(Node {
            xy: transform_xy(&node.xy, placement),
            ..node.clone()
        }),
        Element::Text(text) => {
            let origin = placement.apply([f64::from(text.origin[0]), f64::from(text.origin[1])]);
            Element::Text(Text {
                origin: [on_grid(origin[0]), on_grid(origin[1])],
                ..text.clone()
            })
        }
        other => other.clone(),
    }
}

/// `boundary` placed by `placement` (issue #29): its exact points, when it
/// has them, else its `xy`, placed and rounded once. The placed points are
/// kept as the result's exact points when any is off grid, so the next
/// placement rounds from them too.
///
fn transform_boundary(boundary: &Boundary, placement: &Placement) -> Boundary {
    Boundary {
        geometry: boundary.geometry.transform(|p| placement.apply(p)),
        ..boundary.clone()
    }
}

fn transform_xy(xy: &[i32], placement: &Placement) -> Vec<i32> {
    let mut out = Vec::with_capacity(xy.len());
    for point in xy.as_chunks::<2>().0 {
        let [x, y] = placement.apply([f64::from(point[0]), f64::from(point[1])]);
        out.push(on_grid(x));
        out.push(on_grid(y));
    }
    out
}

fn scaled(value: i32, mag: f64) -> i32 {
    on_grid(f64::from(value) * mag)
}

/// The three post-`STRANS` points of an array reference: its origin, the
/// origin plus `columns` column steps, and the origin plus `rows` row steps.
///
/// Split an array instance's element port name (`o2_2_3`) into the child's port
/// (`o2`) and the element's 1-based `(column, row)`. `None` when the name is not
/// an element port of `array`.
///
/// The element index **is** the port name, so a
/// terminal stays `{instance, port}`.
///
pub(crate) fn split_element_port(name: &str, array: gdsf_types::Array) -> Option<(&str, i16, i16)> {
    array.element_port(name)
}

/// The `xy` an `Aref` stores for a placement repeated at the pitches — the origin, the end of the first column and the end of
/// the first row — for a caller that has the repetition but no `Array`.
///
pub(crate) fn array_xy_of(
    placement: &Placement,
    columns: i16,
    rows: i16,
    column_pitch: f64,
    row_pitch: f64,
) -> Vec<i32> {
    array_xy(
        placement,
        &Array::rectangular(columns, rows, column_pitch, row_pitch),
    )
}

fn array_xy(placement: &Placement, array: &Array) -> Vec<i32> {
    let origin = placement.grid_origin();
    let column = placement.linear(array.column);
    let row = placement.linear(array.row);
    let columns = f64::from(array.columns.max(1));
    let rows = f64::from(array.rows.max(1));
    vec![
        origin[0],
        origin[1],
        on_grid(f64::from(origin[0]) + column[0] * columns),
        on_grid(f64::from(origin[1]) + column[1] * columns),
        on_grid(f64::from(origin[0]) + row[0] * rows),
        on_grid(f64::from(origin[1]) + row[1] * rows),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdsf_types::InfoValue;
    use quickcheck_macros::quickcheck;

    fn profile() -> gdsf_types::Profile {
        gdsf_types::Profile::rectangle(1, 0, 500)
    }

    #[test]
    fn hull_preserves_extrema_around_dense_interiors() {
        let corners = [[-90, -100], [100, -90], [90, 100], [-100, 90]];
        let mut points = corners.to_vec();
        points.extend((-80..=80).flat_map(|x| (-1..=1).map(move |y| [x, y])));
        points.extend([[0, -110], [105, 0], [0, 110], [-105, 0]]);
        assert_eq!(
            convex_hull(points),
            [
                [-105, 0],
                [-90, -100],
                [0, -110],
                [100, -90],
                [105, 0],
                [90, 100],
                [0, 110],
                [-100, 90]
            ]
        );
        let diagonal = (-200..=200).map(|x| [x, -x]).collect();
        assert_eq!(convex_hull(diagonal), [[-200, 200], [200, -200]]);
    }

    #[test]
    fn hull_spanning_the_grid_keeps_all_four_corners() {
        let (lo, hi) = (i32::MIN, i32::MAX);
        let corners = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
        let mut points = corners.to_vec();
        points.push([0, 0]);
        assert_eq!(convex_hull(points), corners);
    }

    #[test]
    fn an_array_keeps_its_copies_whichever_way_it_steps() {
        let unit = child();
        for quarter in 0..4 {
            for reflection in [false, true] {
                let angle = 90.0 * f64::from(quarter);
                let mut top = Component::new("top");
                let id =
                    top.add_ref_array(&unit, [0, 0], angle, reflection, 1.0, 3, 4, 100.0, 200.0);
                for corners in [
                    [300, 0, 0, 800],
                    [0, 300, 800, 0],
                    [-300, 0, 0, 800],
                    [300, 30, -40, 800],
                ] {
                    let mut cell = top.to_cell();
                    let Element::Aref(aref) = &mut cell.elements[0] else {
                        unreachable!()
                    };
                    aref.xy[2..].copy_from_slice(&corners);
                    // Raw cell baking reads the world steps directly, without
                    // reconstructing the local array used by instance ports.
                    let mut expected: Vec<_> =
                        array_placements(aref).map(|p| p.grid_origin()).collect();
                    let mut imported = Component::from_cell(cell);
                    imported.resolve_instances(|_| Some(unit.to_cell()));
                    let mut placed: Vec<_> = imported
                        .instance_ports(id)
                        .unwrap()
                        .iter()
                        .filter(|port| port.name == "o1")
                        .map(|port| port.exact_position().map(on_grid))
                        .collect();
                    assert_eq!(imported.to_cell().elements, imported.elements());
                    placed.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(placed, expected, "R{angle} {reflection} {corners:?}");
                }
            }
        }
    }

    #[test]
    fn array_bounds_match_all_placements() {
        let unit = child();
        for (columns, rows) in [(1, 1), (1, 8), (9, 1), (3, 5), (21, 17)] {
            for (dx, dy) in [(-7.5, 0.5), (0., -19.), (11.125, 3.75), (5e8, -4e8)] {
                for angle in [0., 90., 37., -12.5] {
                    for mirror in [false, true] {
                        let mut top = Component::new("top");
                        let id = top.add_ref_array(
                            &unit,
                            [-1, 2],
                            angle,
                            mirror,
                            1.25,
                            columns,
                            rows,
                            dx,
                            dy,
                        );
                        for exact in [false, true] {
                            top.placed[id.0].exact = exact;
                            for skew in [0., 0.125] {
                                top.placed[id.0].array.column[1] = skew;
                                let p = top.placed(id).unwrap();
                                let mut expected = Bbox::EMPTY;
                                for (x, y) in p.array.offsets() {
                                    let t = p.placement.compose(&Placement::translation([x, y]));
                                    expected = expected.union(placed_bbox(&t, &p.child, exact));
                                }
                                assert_eq!(top.instance_bbox(id).unwrap(), expected);
                                assert_eq!(top.bbox(), expected);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_named_slanted_array_keeps_one_dbu_of_skew() {
        let unit = child();
        let mut top = Component::new("top");
        let id = top.add_ref_array(&unit, [0, 0], 0.0, false, 1.0, 4, 2, 100.0, 200.0);
        top.set_instance_name(id, Some("bank")).unwrap();
        let mut cell = top.to_cell();
        let Element::Aref(aref) = &mut cell.elements[0] else {
            unreachable!()
        };
        aref.xy[3] = 1;
        aref.xy[4] = -1;
        let mut imported = Component::from_cell(cell.clone());
        assert_eq!(imported.instances(), vec![("bank".into(), id)]);
        assert_eq!(imported.to_cell().elements, cell.elements);
        assert!(imported.has_off_grid_placements());
        imported.resolve_instances(|_| Some(unit.to_cell()));
        let port = imported.instance_port(id, "o1_2_4").unwrap();
        assert_eq!(port.exact_position(), [299.5, 200.75]);
    }

    #[test]
    fn a_turned_array_with_exchanged_axes_recovers_its_pitches() {
        let mut top = Component::new("top");
        let id = top.add_ref_array(&child(), [0, 0], 90.0, false, 1.0, 3, 4, 100.0, 200.0);
        let mut cell = top.to_cell();
        let Element::Aref(aref) = &mut cell.elements[0] else {
            unreachable!()
        };
        aref.xy = vec![0, 0, 300, 0, 0, 800];
        let imported = Component::from_cell(cell);
        assert_eq!(imported.instance_array(id).unwrap(), (4, 3, 200.0, -100.0));
        assert_eq!(imported.to_cell().elements, imported.elements());
    }

    /// An array reference's port is named by its **element**
    /// (`<port>_<row>_<col>`, 1-based), so a terminal needs no element of its
    /// own.
    ///
    #[test]
    fn an_element_port_names_its_element() {
        let array = gdsf_types::Array {
            columns: 5,
            rows: 4,
            column_pitch: 50.0,
            row_pitch: 10.0,
        };
        assert_eq!(split_element_port("o2_1_1", array), Some(("o2", 1, 1)));
        assert_eq!(split_element_port("o1_4_3", array), Some(("o1", 3, 4)));
        // Out of bounds, a plain port, and a plain (unrepeated) reference.
        assert_eq!(split_element_port("o2_5_1", array), None);
        assert_eq!(split_element_port("o1", array), None);
        assert_eq!(
            split_element_port("o2_1_1", gdsf_types::Array::default()),
            None
        );
    }

    #[test]
    fn a_path_bbox_is_its_stroke() {
        // The bounds of a `PATH` cover its stroked width, not its centreline.
        let mut c = Component::new("wire");
        c.add_path((1, 0), 1000, &[[0, 0], [4000, 0]]);
        let bbox = c.bbox();
        assert_eq!(bbox.min, [0, -500]);
        assert_eq!(bbox.max, [4000, 500]);
    }

    #[test]
    fn a_rectangle_is_a_closed_boundary() {
        let mut c = Component::new("box");
        c.add_rectangle((1, 0), [0, 0], [10, 5]);
        let cell = c.to_cell();
        let Element::Boundary(boundary) = &cell.elements[0] else {
            panic!("a boundary");
        };
        assert_eq!(
            boundary.geometry.exterior().xy,
            vec![0, 0, 10, 0, 10, 5, 0, 5, 0, 0]
        );
        assert_eq!((boundary.layer, boundary.datatype), (1, 0));
    }

    #[test]
    fn a_polygon_closes_only_from_three_points() {
        let mut c = Component::new("p");
        c.add_polygon((1, 0), &[[0, 0], [4, 0], [0, 3]]);
        c.add_polygon((1, 0), &[[0, 0], [4, 0]]);
        let cell = c.to_cell();
        let xy = |index: usize| match &cell.elements[index] {
            Element::Boundary(boundary) => boundary.geometry.exterior().xy.to_vec(),
            _ => panic!("a boundary"),
        };
        assert_eq!(xy(0), vec![0, 0, 4, 0, 0, 3, 0, 0]);
        assert_eq!(xy(1), vec![0, 0, 4, 0]);
    }

    #[test]
    fn a_port_is_also_its_spec() {
        let mut c = Component::new("p");
        c.add_port("o1", [-5, 0], 180.0, profile());
        assert_eq!(c.ports()[0].position, [-5, 0]);
        assert_eq!(c.port_specs()[0].name, "o1");
        assert_eq!(
            c.port_specs()[0].cross_section,
            gdsf_types::PortBinding::literal(profile())
        );
        assert_eq!(c.port("o1").map(|port| port.angle), Some(180.0));
    }

    #[test]
    fn a_reference_names_the_child_and_records_it() {
        let mut child = Component::new("child");
        child.set_key(7);
        let mut parent = Component::new("parent");
        parent.add_ref(&child, [3, 4], 0.0, false, 1.0);
        parent.add_ref(&child, [0, 0], 90.0, true, 1.0);
        assert_eq!(parent.dependency_keys(), &[7, 7]);
        let cell = parent.to_cell();
        let Element::Sref(first) = &cell.elements[0] else {
            panic!("a reference");
        };
        assert_eq!(first.sname, "child$0000000000000007");
        assert_eq!(first.origin, [3, 4]);
        assert!(first.strans.is_none(), "no transform when there is none");
        let Element::Sref(second) = &cell.elements[1] else {
            panic!("a reference");
        };
        let strans = second.strans.as_ref().expect("a transform");
        assert!(strans.reflection);
        assert_eq!(strans.angle, 90.0);
    }

    #[test]
    fn a_named_reference_writes_its_name_and_reads_it_back() {
        let mut child = Component::new("child");
        child.set_key(7);
        let mut parent = Component::new("parent");
        let named = parent.add_ref(&child, [3, 4], 0.0, false, 1.0);
        parent.set_instance_name(named, Some("A1")).unwrap();
        let unnamed = parent.add_ref(&child, [0, 0], 0.0, false, 1.0);

        assert_eq!(parent.instance_name(named).unwrap(), "A1");
        assert_eq!(parent.instance("A1"), Some(named));
        assert_eq!(parent.instance("A2"), None);
        assert_eq!(parent.instances().len(), 2);

        // The named element carries `PROPATTR 0`; the unnamed one does not.
        let cell = parent.to_cell();
        let Element::Sref(first) = &cell.elements[0] else {
            panic!("a reference");
        };
        assert_eq!(first.props.len(), 1);
        assert_eq!(first.props[0].attr, 0);
        assert_eq!(first.props[0].value, "A1");
        let Element::Sref(second) = &cell.elements[1] else {
            panic!("a reference");
        };
        assert!(second.props.is_empty());

        // An unnamed reference reads back under its derived name.
        let derived = parent.instance_name(unnamed).unwrap();
        assert!(derived.starts_with("child_0_0"), "{derived}");

        // A name survives a GDS round-trip (ingest keeps element properties).
        let library = gdsf_types::Library::from_cells(
            "lib".to_owned(),
            0,
            [0; 12],
            gdsf_types::Units::default(),
            vec![child.to_cell(), cell],
        )
        .unwrap();
        let bytes = gdsf_types::to_gds(&library).unwrap();
        let read = gdsf_types::ingest(&bytes).unwrap();
        let parent = read
            .cells()
            .iter()
            .find(|cell| cell.name.starts_with("parent"))
            .expect("the parent cell");
        let Element::Sref(sref) = &parent.elements[0] else {
            panic!("a reference");
        };
        assert_eq!(sref.props[0].value, "A1");
    }

    #[test]
    fn extracted_shapes_can_be_edited_and_placed_again() {
        let mut child = Component::new("child");
        child.add_rectangle((1, 0), [0, 0], [10, 5]);
        let mut parent = Component::new("parent");
        let first = parent.add_ref(&child, [3, 4], 0.0, false, 1.0);
        parent.add_rectangle((2, 0), [0, 0], [10, 5]);
        let array = parent.add_ref_array(&child, [0, 0], 90.0, false, 1.0, 2, 3, 100.0, 200.0);

        let mut copy = parent.extract(&[(2, 0)]);
        assert_eq!(copy.element_count(), 1);
        copy.remove_layers(&[(2, 0)]);
        assert!(copy.instances().is_empty());
        let next = copy.add_ref(&child, [0, 0], 0.0, false, 1.0);
        assert!(copy.instance_placement(first).is_err());
        assert!(copy.instance_placement(array).is_err());
        assert!(copy.instance_placement(next).is_ok());
        assert_eq!(parent.instances().len(), 2);
    }

    #[test]
    fn a_stored_parent_reads_its_instances_back() {
        let mut child = Component::new("child");
        child.set_key(7);
        child.add_rectangle((1, 0), [0, 0], [10, 5]);
        child.add_port("o1", [0, 5], 180.0, profile());

        let mut parent = Component::new("parent");
        let named = parent.add_ref(&child, [3, 4], 0.0, false, 1.0);
        parent.set_instance_name(named, Some("A1")).unwrap();
        let array = parent.add_ref_array(&child, [0, 0], 90.0, false, 1.0, 2, 3, 100.0, 200.0);
        parent.set_instance_name(array, Some("B1")).unwrap();

        let cell = parent.to_cell();
        let mut read = Component::from_cell(cell.clone());

        // Names and handles come back from the stored properties and elements.
        assert_eq!(read.instances().len(), 2);
        let a1 = read.instance("A1").expect("A1");
        assert_eq!(read.instance_name(a1).unwrap(), "A1");
        let b1 = read.instance("B1").expect("B1");
        assert_eq!(read.instance_placement(a1).unwrap().origin, [3.0, 4.0]);
        assert_eq!(read.instance_placement(b1).unwrap().angle, 90.0);

        // The child summary needs the store; before resolution it is empty.
        assert!(read.instance_ports(a1).unwrap().is_empty());

        // Resolving from the store fills ports and bounds.
        let store = std::collections::BTreeMap::from([(child.cell_name(), child.to_cell())]);
        read.resolve_instances(|name| store.get(name).cloned());
        let ports = read.instance_ports(a1).unwrap();
        assert_eq!(ports.len(), 1);
        assert_eq!(ports[0].name, "o1");
        assert_eq!(read.instance_ports(b1).unwrap().len(), 6, "columns by rows");
        assert!(!read.instance_bbox(a1).unwrap().is_empty());

        // `to_cell` reproduces the stored reference elements.
        let again = read.to_cell();
        assert_eq!(again.elements.len(), cell.elements.len());
        for (left, right) in again.elements.iter().zip(&cell.elements) {
            match (left, right) {
                (Element::Aref(left), Element::Aref(right)) => assert_eq!(left.xy, right.xy),
                (Element::Sref(left), Element::Sref(right)) => {
                    assert_eq!(left.origin, right.origin);
                    assert_eq!(left.props, right.props);
                }
                _ => panic!("a reference"),
            }
        }
    }

    #[test]
    fn a_stored_cell_round_trips() {
        let mut c = Component::new("demo.box");
        c.set_key(0xabc);
        c.add_rectangle((1, 0), [0, 0], [10, 5]);
        c.add_port("o1", [0, 2], 180.0, profile());
        c.info_mut().insert(
            "polarization".to_owned(),
            InfoValue::String("te".to_owned()),
        );
        let back = Component::from_cell(c.to_cell());
        assert_eq!(back.name(), "demo.box");
        assert_eq!(back.key(), 0xabc);
        assert_eq!(back.to_cell(), c.to_cell());
        assert_eq!(back.port_specs(), c.port_specs());
        assert_eq!(
            back.info().get("polarization"),
            c.info().get("polarization")
        );
    }

    #[test]
    fn copy_child_info_copies_the_childs_keys() {
        let mut child = Component::new("child");
        child.info_mut().insert(
            "polarization".to_owned(),
            InfoValue::String("te".to_owned()),
        );
        let mut parent = Component::new("parent");
        parent
            .info_mut()
            .insert("own".to_owned(), InfoValue::Int(1));
        parent.copy_child_info(&child);
        assert_eq!(parent.info().len(), 2);
        assert_eq!(parent.info().get("own"), Some(&InfoValue::Int(1)));
        assert_eq!(
            parent.info().get("polarization"),
            Some(&InfoValue::String("te".to_owned()))
        );
    }

    // The numbers below are gdsfactory's (10.0.0rc0), for the same child
    // placed and moved the same way: a 10 x 6 um box from (0, -1), port o1 at
    // the origin facing 180 and o2 at (10, 5) facing 90, on a 1 nm grid.
    fn child() -> Component {
        let mut c = Component::new("child");
        c.set_key(1);
        c.add_polygon(
            (1, 0),
            &[[0, -1000], [10000, -1000], [10000, 5000], [0, 5000]],
        );
        c.add_port("o1", [0, 0], 180.0, profile());
        c.add_port("o2", [10000, 5000], 90.0, profile());
        c
    }

    /// A reference as `(angle, mirror, origin, bbox, [(port, x, y, angle)])`.
    type State = (f64, bool, [i32; 2], [i32; 4], Vec<(String, i32, i32, f64)>);

    fn state(c: &Component, id: InstanceId) -> State {
        let placement = c.instance_placement(id).unwrap();
        let bbox = c.instance_bbox(id).unwrap();
        let ports = c
            .instance_ports(id)
            .unwrap()
            .into_iter()
            .map(|port| (port.name, port.position[0], port.position[1], port.angle))
            .collect();
        (
            placement.angle,
            placement.mirror,
            placement.grid_origin(),
            [bbox.min[0], bbox.min[1], bbox.max[0], bbox.max[1]],
            ports,
        )
    }

    fn ports(list: &[(&str, i32, i32, f64)]) -> Vec<(String, i32, i32, f64)> {
        list.iter()
            .map(|(name, x, y, angle)| ((*name).to_owned(), *x, *y, *angle))
            .collect()
    }

    #[test]
    fn move_then_rotate_turns_about_the_parent_origin() {
        let mut c = Component::new("top");
        let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.move_instance(r, [5000.0, 3000.0], None).unwrap();
        c.rotate_instance(r, 90.0, None).unwrap();
        assert_eq!(
            state(&c, r),
            (
                90.0,
                false,
                [-3000, 5000],
                [-8000, 5000, -2000, 15000],
                ports(&[("o1", -3000, 5000, 270.0), ("o2", -8000, 15000, 180.0)])
            )
        );
    }

    #[test]
    fn rotate_about_a_center_snaps_the_origin() {
        let mut c = Component::new("top");
        let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.rotate_instance(r, 30.0, Some([2000.0, 2000.0])).unwrap();
        assert_eq!(
            state(&c, r),
            (
                30.0,
                false,
                [1268, -732],
                [-1232, -1598, 10428, 8598],
                ports(&[("o1", 1268, -732, 210.0), ("o2", 7428, 8598, 120.0)])
            )
        );
    }

    #[test]
    fn mirror_has_kfactorys_displacement() {
        let mirrored = |p1: [f64; 2], p2: [f64; 2]| {
            let mut c = Component::new("top");
            let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
            c.move_instance(r, [5000.0, 3000.0], None).unwrap();
            c.mirror_instance(r, p1, p2).unwrap();
            state(&c, r)
        };
        assert_eq!(
            mirrored([0.0, 1000.0], [0.0, 0.0]),
            (
                180.0,
                true,
                [-15000, 3000],
                [-25000, 2000, -15000, 8000],
                ports(&[("o1", -15000, 3000, 0.0), ("o2", -25000, 8000, 90.0)])
            )
        );
        assert_eq!(
            mirrored([1000.0, 0.0], [0.0, 0.0]),
            (
                0.0,
                true,
                [5000, -7000],
                [5000, -12000, 15000, -6000],
                ports(&[("o1", 5000, -7000, 180.0), ("o2", 15000, -12000, 270.0)])
            )
        );
        assert_eq!(
            mirrored([100_000.0, 1000.0], [100_000.0, 0.0]),
            (
                180.0,
                true,
                [185_000, 3000],
                [175_000, 2000, 185_000, 8000],
                ports(&[("o1", 185_000, 3000, 0.0), ("o2", 175_000, 8000, 90.0)])
            )
        );
    }

    #[test]
    fn mirror_x_and_y_are_pure_reflections() {
        let mut c = Component::new("top");
        let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.rotate_instance(r, 90.0, None).unwrap();
        c.mirror_x_instance(r, 4000.0).unwrap();
        assert_eq!(
            state(&c, r),
            (
                90.0,
                true,
                [8000, 0],
                [7000, 0, 13000, 10000],
                ports(&[("o1", 8000, 0, 270.0), ("o2", 13000, 10000, 0.0)])
            )
        );
        let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.move_instance(r, [1000.0, 1000.0], None).unwrap();
        c.mirror_y_instance(r, -2000.0).unwrap();
        assert_eq!(
            state(&c, r),
            (
                0.0,
                true,
                [1000, -5000],
                [1000, -10000, 11000, -4000],
                ports(&[("o1", 1000, -5000, 180.0), ("o2", 11000, -10000, 270.0)])
            )
        );
    }

    #[test]
    fn connect_replaces_the_transform_and_keeps_the_mirror() {
        let mut c = Component::new("top");
        let a = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.move_instance(a, [20000.0, 10000.0], None).unwrap();
        c.rotate_instance(a, 90.0, None).unwrap();
        let target = c.instance_port(a, "o2").unwrap();
        let options = ConnectOptions::default();

        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.rotate_instance(b, 45.0, None).unwrap();
        c.mirror_y_instance(b, 0.0).unwrap();
        c.connect_instance(b, "o1", &target, options).unwrap();
        assert_eq!(
            state(&c, b),
            (
                180.0,
                true,
                [-15000, 30000],
                [-25000, 29000, -15000, 35000],
                ports(&[("o1", -15000, 30000, 0.0), ("o2", -25000, 35000, 90.0)])
            )
        );

        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.move_instance(b, [3000.0, 3000.0], None).unwrap();
        c.connect_instance(b, "o1", &target, options).unwrap();
        assert_eq!(
            state(&c, b),
            (
                180.0,
                false,
                [-15000, 30000],
                [-25000, 25000, -15000, 31000],
                ports(&[("o1", -15000, 30000, 0.0), ("o2", -25000, 25000, 270.0)])
            )
        );

        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let mirrored = ConnectOptions {
            mirror: true,
            ..options
        };
        c.connect_instance(b, "o1", &target, mirrored).unwrap();
        assert_eq!(
            state(&c, b),
            (
                180.0,
                true,
                [-15000, 30000],
                [-25000, 29000, -15000, 35000],
                ports(&[("o1", -15000, 30000, 0.0), ("o2", -25000, 35000, 90.0)])
            )
        );
    }

    #[test]
    fn connect_off_the_quarter_turns_snaps_to_the_grid() {
        let mut c = Component::new("top");
        let a = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.rotate_instance(a, 30.0, None).unwrap();
        let target = c.instance_port(a, "o2").unwrap();
        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap();
        assert_eq!(
            state(&c, b),
            (
                120.0,
                false,
                [6160, 9330],
                [-3170, 6830, 7026, 18490],
                ports(&[("o1", 6160, 9330, 300.0), ("o2", -3170, 15490, 210.0)])
            )
        );
    }

    /// An array reference resolves an element port (`<port>_<row>_<col>`,
    /// 1-based) to the child port shifted by that element's pitch, and
    /// `connect` moves the whole array so the element meets the target.
    ///
    #[test]
    fn an_array_element_port_resolves_and_connects() {
        let mut c = Component::new("top");
        let a = c.add_ref_array(&child(), [0, 0], 0.0, false, 1.0, 3, 2, 20000.0, 30000.0);
        let element = c.instance_port(a, "o1_2_3").unwrap();
        assert_eq!(element.name, "o1_2_3");
        assert_eq!(element.exact_position(), [40000.0, 30000.0]);
        assert!(c.instance_port(a, "o1_3_1").is_err(), "row out of range");

        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let target = c.instance_port(b, "o2").unwrap();
        c.connect_instance(a, "o1_2_3", &target, ConnectOptions::default())
            .unwrap();
        let moved = c.instance_port(a, "o1_2_3").unwrap();
        assert_eq!(moved.exact_position(), target.exact_position());

        assert_eq!(c.instance_explicit_name(a).unwrap(), None);
        c.set_instance_name(a, Some("arr")).unwrap();
        assert_eq!(c.instance_explicit_name(a).unwrap().as_deref(), Some("arr"));
    }

    #[test]
    fn an_off_grid_chain_flattens_to_grid_without_merging() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 500]);
        tile.add_port("o1", [0, 0], 180.0, profile());
        tile.add_port("o2", [1000, 0], 0.0, profile());

        let mut c = Component::new("off_grid");
        let a = c.add_ref_placed(&tile, Placement::translation([0.4, 0.0]));
        let b = c.add_ref_placed(&tile, Placement::translation([0.0, 0.0]));

        // The placed port is exact, and `connect` keeps the unrounded origin.
        let target = c.instance_port(a, "o2").unwrap();
        assert_eq!(target.exact_position(), [1000.4, 0.0]);
        c.connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap();
        assert_eq!(c.instance_placement(b).unwrap().origin, [1000.4, 0.0]);
        assert!(c.is_off_grid());

        c.flatten_to_grid(false, &mut |_target| Ok(tile.to_cell()))
            .unwrap();
        assert!(!c.is_off_grid());
        // The two rectangles snap to [0,1000] and [1000,2000] and touch, but
        // flatten does not union them: they stay two boundaries.
        assert_eq!(c.element_count(), 2, "the off-grid joint is not merged");
        c.merge(None);
        assert_eq!(c.element_count(), 1, "an explicit merge welds them");
    }

    #[test]
    fn merging_shapes_keeps_every_placement_on_its_own_reference() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 500]);
        let mut c = Component::new("top");
        c.add_rectangle((2, 0), [0, 0], [10, 10]);
        c.add_rectangle((2, 0), [10, 0], [20, 10]);
        c.add_ref(&tile, [0, 0], 0.0, false, 1.0);
        let second = c.add_ref(&tile, [5000, 0], 0.0, false, 1.0);
        c.merge(None);
        c.flatten_reference_with(second, 0, &mut |_target| Ok(tile.to_cell()))
            .unwrap();
        assert_eq!(c.instances().len(), 1);
        assert_eq!(c.bbox().max, [6000, 500]);
    }

    #[test]
    fn flatten_to_grid_bakes_only_the_off_grid_references() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 500]);

        let mut c = Component::new("mixed");
        let on_grid = c.add_ref_placed(&tile, Placement::translation([0.0, 2000.0]));
        c.add_ref_placed(&tile, Placement::rotation(30.0));
        assert!(c.has_off_grid_placements());

        c.flatten_to_grid(false, &mut |_target| Ok(tile.to_cell()))
            .unwrap();
        assert!(!c.has_off_grid_placements());
        // The rotated tile is baked into one boundary; the on-grid tile stays a
        // reference with its handle.
        assert_eq!(c.instances().len(), 1);
        assert_eq!(c.instances()[0].1, on_grid);
        assert_eq!(c.element_count(), 2, "one baked boundary and one reference");
    }

    /// The x coordinates of the first boundary of a flattened `c`.
    fn boundary_xs(c: &Component) -> Vec<i32> {
        let cell = c.to_cell();
        let Some(Element::Boundary(boundary)) = cell.elements.first() else {
            panic!("no boundary");
        };
        let mut xs: Vec<i32> = boundary
            .geometry
            .exterior()
            .xy
            .iter()
            .step_by(2)
            .copied()
            .collect();
        xs.sort_unstable();
        xs.dedup();
        xs
    }

    #[test]
    fn an_off_grid_child_placed_off_grid_is_rounded_once() {
        // A 1000.4 dbu long rectangle: stored, it is 1000 long but keeps its
        // exact points. Placed 0.4 dbu off grid, its exact right edge is at
        // 1000.8, so one rounding gives 1001 where rounding the stored points
        // again would give 1000 (issue #29).
        let exact = [[0.0, 0.0], [1000.4, 0.0], [1000.4, 500.0], [0.0, 500.0]];
        let mut tile = Component::new("tile");
        tile.add_polygon_exact((1, 0), &exact);
        tile.set_key(7);
        let stored = tile.to_cell();
        let Some(Element::Boundary(boundary)) = stored.elements.first() else {
            panic!("no boundary");
        };
        assert!(boundary.geometry.has_exact(), "the exact points are stored");
        let mut c = Component::new("off_grid");
        c.add_ref_placed(&tile, Placement::translation([0.4, 0.0]));
        c.flatten_to_grid(false, &mut |_target| Ok(stored.clone()))
            .unwrap();
        assert_eq!(
            boundary_xs(&c),
            vec![0, 1001],
            "rounded once, in the parent"
        );
        let cell = c.to_cell();
        let Some(Element::Boundary(baked)) = cell.elements.first() else {
            panic!("no boundary");
        };
        assert_eq!(
            baked.geometry.exterior().exact.map(<[_]>::len),
            Some(5),
            "the baked boundary keeps its exact points for the next parent"
        );
    }

    #[test]
    fn an_integer_polygon_records_no_exact_points() {
        let mut tile = Component::new("tile");
        tile.add_polygon_exact((1, 0), &[[0.0, 0.0], [1000.0, 0.0], [1000.0, 500.0]]);
        let cell = tile.to_cell();
        let Some(Element::Boundary(boundary)) = cell.elements.first() else {
            panic!("no boundary");
        };
        assert_eq!(boundary.geometry.exterior().exact, None);
    }

    #[test]
    fn a_stale_exact_boundary_falls_back_to_its_rounded_points() {
        // Exact points that no longer round to `xy` (the boundary was edited
        // after they were recorded) are ignored: the boundary bakes from `xy`.
        let mut tile = Component::new("tile");
        tile.add_polygon_exact(
            (1, 0),
            &[[0.0, 0.0], [1000.4, 0.0], [1000.4, 500.0], [0.0, 500.0]],
        );
        tile.set_key(7);
        let mut stored = tile.to_cell();
        let Some(Element::Boundary(boundary)) = stored.elements.first_mut() else {
            panic!("no boundary");
        };
        for x in boundary.geometry.exterior_mut().iter_mut().step_by(2) {
            if *x == 1000 {
                *x = 2000;
            }
        }
        assert_eq!(boundary.geometry.exterior().exact, None);
        let mut c = Component::new("off_grid");
        c.add_ref_placed(&tile, Placement::translation([0.4, 0.0]));
        c.flatten_to_grid(false, &mut |_target| Ok(stored.clone()))
            .unwrap();
        assert_eq!(boundary_xs(&c), vec![0, 2000]);
    }

    #[test]
    fn off_grid_is_derived_from_placements_and_ports() {
        let mut c = Component::new("c");
        assert!(!c.is_off_grid());
        c.add_port("o1", [0, 0], 180.0, profile());
        assert!(!c.is_off_grid(), "an on-grid Manhattan port");
        c.add_port_exact("o2", [10.5, 0.0], 0.0, profile());
        assert!(c.is_off_grid(), "an off-grid port position");
        let mut d = Component::new("d");
        d.add_port_exact("o1", [10.0, 0.0], 30.0, profile());
        assert!(!d.is_off_grid(), "an on-grid port at any angle is on grid");
        let mut e = Component::new("e");
        e.add_ref_placed(&d, Placement::IDENTITY);
        assert!(!e.is_off_grid(), "a grid transform is on grid");
        e.add_ref_placed(&d, Placement::rotation(30.0));
        assert!(
            !e.is_off_grid(),
            "a plain all-angle reference is baked at return, not off grid"
        );
        assert!(e.has_settled_off_grid_placements());
        let mut f = Component::new("f");
        f.add_ref_exact(&d, Placement::IDENTITY);
        assert!(!f.is_off_grid(), "an exact reference on grid is on grid");
        f.add_ref_exact(&d, Placement::translation([0.4, 0.0]));
        assert!(
            f.is_off_grid(),
            "an exact reference off grid places exactly"
        );
        assert!(!f.has_settled_off_grid_placements());
    }

    #[test]
    fn a_return_bake_keeps_the_exact_references() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 500]);

        let mut c = Component::new("both");
        let exact = c.add_ref_exact(&tile, Placement::translation([0.4, 0.0]));
        c.add_ref_placed(&tile, Placement::rotation(30.0));
        c.flatten_to_grid(true, &mut |_target| Ok(tile.to_cell()))
            .unwrap();
        // The plain rotated tile is baked; the exact one stays live.
        assert_eq!(c.instances().len(), 1);
        assert_eq!(c.instances()[0].1, exact);
        assert!(c.is_off_grid());
        c.flatten_to_grid(false, &mut |_target| Ok(tile.to_cell()))
            .unwrap();
        assert!(c.instances().is_empty(), "the store bakes the rest");
    }

    #[test]
    fn stored_hulls_follow_snapshot_not_mutations_or_previous_stores() {
        fn publish(project: &crate::Project, cache: &mut HullCache, width: i32) -> Component {
            let mut tile = Component::new("tile");
            tile.add_rectangle((1, 0), [0, 0], [width, 100]);
            let meta = gdsf_types::DefinitionMeta::new(
                "tile",
                gdsf_types::DefinitionKind::Primitive,
                Vec::new(),
                gdsf_types::CodeHash(1),
            );
            project.register(std::slice::from_ref(&meta)).unwrap();
            let mut build = crate::Build::new();
            let id = project
                .session()
                .unwrap()
                .stage(
                    &mut build,
                    &meta,
                    &Params::new(),
                    crate::Output::Cell(tile.to_cell()),
                    &[],
                    &HashMap::new(),
                )
                .unwrap();
            project.publish(&build).unwrap();
            tile.set_key(id.0);
            let read = project.session().unwrap();
            let mut hit = read.component(&tile.cell_name()).unwrap().unwrap();
            hit.share_stored_hull(cache, read.snapshot_revision().unwrap());
            assert_eq!(hit.hull(), tile.hull());
            hit
        }
        let project = crate::Project::open_memory().unwrap();
        let mut cache = HullCache::default();
        let hit = publish(&project, &mut cache, 100);
        let mut edited = hit.clone();
        edited.add_rectangle((1, 0), [0, 0], [200, 100]);
        assert_ne!(edited.hull(), hit.hull());
        assert!(hit.detached_copy().stored_hull.is_none());
        let mut rekeyed = hit.clone();
        rekeyed.set_key(8);
        assert!(rekeyed.stored_hull.is_none());
        let other = crate::Project::open_memory().unwrap();
        let other_hit = publish(&other, &mut HullCache::default(), 300);
        assert_ne!(other_hit.hull(), hit.hull());
        project.reset().unwrap();
        let rebuilt = publish(&project, &mut cache, 400);
        assert_eq!(rebuilt.key(), hit.key());
        assert_ne!(rebuilt.hull(), hit.hull());
        assert_eq!(Arc::strong_count(hit.stored_hull.as_ref().unwrap()), 1);
    }

    #[test]
    fn resolve_instances_loads_each_cell_once() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 500]);
        tile.add_port("o1", [0, 0], 0.0, profile());
        let mut parent = Component::new("parent");
        parent.add_ref(&tile, [0, 0], 0.0, false, 1.0);
        parent.add_ref(&tile, [2000, 0], 0.0, false, 1.0);
        let tile_name = tile.cell_name();
        let tile_cell = tile.to_cell();
        let mut loaded = Component::from_cell(parent.to_cell());
        let mut loaded_names = Vec::new();
        loaded.resolve_instances(|name| {
            loaded_names.push(name.to_owned());
            (name == tile_name).then(|| tile_cell.clone())
        });
        assert_eq!(loaded_names.as_slice(), std::slice::from_ref(&tile_name));
        assert_eq!(loaded.placed[0].child.ports.len(), 1);
        assert!(Arc::ptr_eq(
            &loaded.placed[0].child.ports,
            &loaded.placed[1].child.ports
        ));
        assert_eq!(loaded.placed[0].child.bbox, Some(tile.bbox()));
        assert!(!loaded.placed[0].child.hull.is_empty());
        assert!(loaded.placed[0].child.labels.is_empty());

        let mut exact = Component::new("exact");
        exact.add_ref_exact(&tile, Placement::rotation(30.0));
        assert!(!exact.placed[0].child.hull.is_empty());
        let mut reread = Component::from_cell(exact.to_cell());
        reread.resolve_instances(|name| (name == tile_name).then(|| tile_cell.clone()));
        assert!(!reread.placed[0].child.hull.is_empty());
        assert_eq!(reread.placed[0].child.hull, tile.hull());
    }

    #[test]
    fn clip_can_retry_after_a_nested_read_fails() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [100, 100]);
        let mut edge = Component::new("edge");
        edge.set_key(8);
        edge.add_ref(&tile, [0, 0], 0.0, false, 1.0);
        edge.add_ref(&tile, [150, 0], 0.0, false, 1.0);
        let mut top = Component::new("top");
        top.add_ref(&tile, [500, 0], 0.0, false, 1.0);
        top.add_ref(&edge, [0, 0], 0.0, false, 1.0);
        let before = top.clone();
        let mut calls = 0;
        let result = top.clip_with([0, 0], [200, 100], &mut |name| {
            calls += 1;
            match calls {
                1 => Ok(edge.to_cell()),
                2 => Ok(tile.to_cell()),
                _ => Err(SdkError::NotFound(name.to_owned())),
            }
        });
        assert!(matches!(result, Err(SdkError::NotFound(_))));
        assert_eq!(top.instances(), before.instances(), "lost live handles");
        assert_eq!(top.elements(), before.elements());
        assert_eq!(top.dependency_keys(), before.dependency_keys());
        assert_eq!(top.bbox(), before.bbox());

        let mut expected = before;
        for component in [&mut top, &mut expected] {
            component
                .clip_with([0, 0], [200, 100], &mut |name| {
                    if name == edge.to_cell().name {
                        Ok(edge.to_cell())
                    } else {
                        Ok(tile.to_cell())
                    }
                })
                .unwrap();
        }
        assert_eq!(top.elements(), expected.elements());
        assert_eq!(top.instances(), expected.instances());
        assert_eq!(top.bbox().max, [200, 100]);
    }

    #[test]
    fn clip_with_drops_a_reference_outside_after_from_cell() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        let tile_cell = tile.to_cell();

        let mut parent = Component::new("parent");
        parent.add_ref(&tile, [5000, 0], 0.0, false, 1.0);
        parent.add_ref(&tile, [500, 0], 0.0, false, 1.0);
        let mut loaded = Component::from_cell(parent.to_cell());

        loaded
            .clip_with([0, 0], [1000, 1000], &mut |_| Ok(tile_cell.clone()))
            .unwrap();

        assert!(
            !loaded
                .elements()
                .iter()
                .any(|element| matches!(element, Element::Sref(_) | Element::Aref(_))),
            "references survived: {:?}",
            loaded.elements()
        );
        assert!(loaded.instances().is_empty());
        let bbox = loaded.bbox();
        assert_eq!((bbox.min, bbox.max), ([500, 0], [1000, 1000]));
    }

    #[test]
    fn clip_resolves_a_stored_array_but_skips_known_empty_cells() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_rectangle((1, 0), [0, 0], [100, 100]);
        let mut parent = Component::new("parent");
        parent.add_ref_array(&tile, [400, 0], 0.0, false, 1.0, 2, 1, 200.0, 0.0);
        let mut loaded = Component::from_cell(parent.to_cell());
        assert!(loaded
            .clip_with([0, 0], [200, 200], &mut |name| {
                Err(SdkError::NotFound(name.to_owned()))
            })
            .is_err());
        assert_eq!(loaded.instances().len(), 1);
        loaded
            .clip_with([0, 0], [200, 200], &mut |_| Ok(tile.to_cell()))
            .unwrap();
        assert!(loaded.instances().is_empty());

        let mut empty = Component::new("empty");
        empty.set_key(8);
        parent.add_ref(&empty, [0, 0], 0.0, false, 1.0);
        parent
            .clip_with([0, 0], [200, 200], &mut |_| panic!("already resolved"))
            .unwrap();
        assert_eq!(parent.instances().len(), 1);
    }

    #[test]
    fn exact_sref_round_trips_through_cell_and_rounds_once_in_parent() {
        let mut tile = Component::new("tile");
        tile.set_key(7);
        tile.add_polygon_exact(
            (1, 0),
            &[[0.0, 0.0], [1000.4, 0.0], [1000.4, 500.0], [0.0, 500.0]],
        );
        let tile_cell = tile.to_cell();

        let mut mid = Component::new("mid");
        mid.set_key(8);
        mid.add_ref_exact(&tile, Placement::translation([0.3, 0.0]));
        let mid_cell = mid.to_cell();
        assert!(cell_has_off_grid_placements(&mid_cell));

        // Reconstructing from the stored cell preserves `exact` and the exact origin.
        let reread = Component::from_cell(mid_cell.clone());
        assert!(reread.is_off_grid());
        assert!(reread.has_exact_placements());
        assert!(!reread.has_settled_off_grid_placements());
        assert_eq!(reread.instances().len(), 1);
        let id = reread.instances()[0].1;
        assert_eq!(reread.instance_placement(id).unwrap().origin, [0.3, 0.0]);

        // A parent placing `mid` off-grid by another +0.1 dbu rounds once:
        // 1000.4 + 0.3 + 0.1 = 1000.8 -> 1001 (not 1000 + 0 + 0 = 1000).
        let mut top = Component::new("top");
        top.add_ref_exact(&reread, Placement::translation([0.1, 0.0]));
        top.flatten_to_grid(false, &mut |target| match target {
            t if t == mid_cell.name => Ok(mid_cell.clone()),
            t if t == tile_cell.name => Ok(tile_cell.clone()),
            other => Err(SdkError::ForeignReference(other.to_owned())),
        })
        .unwrap();
        assert_eq!(boundary_xs(&top), vec![0, 1001]);
    }

    #[test]
    fn an_array_with_fractional_steps_is_off_grid() {
        let mut cell = Component::new("holder").to_cell();
        cell.elements.push(Element::Aref(Aref {
            elflags: None,
            plex: None,
            sname: "unit".into(),
            target: None,
            strans: None,
            colrow: (3, 2),
            xy: vec![0, 0, 100, 0, 0, 100],
            props: Vec::new(),
        }));
        assert!(cell_has_off_grid_placements(&cell));
        let mut unit = Component::new("unit");
        unit.add_rectangle((1, 0), [0, 0], [10, 10]);
        let unit_cell = unit.to_cell();
        let mut comp = Component::from_cell(cell);
        comp.flatten_to_grid(false, &mut |_| Ok(unit_cell.clone()))
            .unwrap();
        assert!(comp
            .elements()
            .iter()
            .all(|element| !matches!(element, Element::Aref(_))));
    }

    #[test]
    fn flatten_to_grid_welds_t_junction_before_rotating_off_grid() {
        // An MMI-like T-junction: a narrower taper meeting the middle of a
        // wider body's edge with no shared vertices. Rotating the two polygons
        // independently and rounding to 1 dbu can open a sub-dbu crack; welding
        // the child in its local frame before applying the off-grid transform
        // keeps it one continuous boundary.
        let mut child = Component::new("mmi_like");
        child.set_key(9);
        child.add_rectangle((1, 0), [0, -1250], [5500, 1250]);
        child.add_rectangle((1, 0), [-10000, -500], [0, 500]);
        let child_cell = child.to_cell();

        let mut top = Component::new("top");
        let placement = Placement {
            angle: 17.3,
            mirror: false,
            mag: 1.0,
            origin: [123.4, 432.1],
        };
        top.add_ref_placed(&child, placement);
        top.flatten_to_grid(false, &mut |_target| Ok(child_cell.clone()))
            .unwrap();

        let cell = top.to_cell();
        let boundaries: Vec<&Boundary> = cell
            .elements
            .iter()
            .filter_map(|e| match e {
                Element::Boundary(b) => Some(b),
                _ => None,
            })
            .collect();
        assert_eq!(
            boundaries.len(),
            1,
            "rotated T-junction stays one welded boundary"
        );
        assert!(
            boundaries[0].geometry.has_exact(),
            "baked rotated boundary keeps exact points for the next parent"
        );
    }

    #[test]
    fn connect_checks_the_profiles_unless_allowed() {
        let mut wide = Component::new("wide");
        wide.add_port(
            "o1",
            [0, 0],
            180.0,
            gdsf_types::Profile::rectangle(1, 0, 900),
        );
        let mut c = Component::new("top");
        let a = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let target = c.instance_port(a, "o2").unwrap();
        let b = c.add_ref(&wide, [0, 0], 0.0, false, 1.0);

        let error = c
            .connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap_err();
        assert!(
            matches!(error, ComponentError::Mismatch { what: "widths", .. }),
            "{error}"
        );
        let allowed = ConnectOptions {
            allow_width_mismatch: true,
            ..ConnectOptions::default()
        };
        c.connect_instance(b, "o1", &target, allowed).unwrap();
        // A failed lookup can no longer conceal an actual mismatch.
        assert!(matches!(
            c.connect_instance(b, "o1", &target, ConnectOptions::default()),
            Err(ComponentError::Mismatch { .. })
        ));
        assert!(matches!(
            c.connect_instance(b, "nope", &target, allowed),
            Err(ComponentError::NoPort { .. })
        ));
    }

    #[test]
    fn connect_compares_every_band_of_a_multi_band_core() {
        // A core group may hold several bands; compatibility
        // compares the whole group, so a profile whose first core band matches
        // but whose second differs is still a mismatch. Two
        // distinct references to the same two-band profile force the resolver
        // path (equal references short-circuit before it).
        //
        let two_band = |name: &str, second: gdsf_types::Band| {
            CrossSection::new(name, vec![gdsf_types::Band::new(1, 0, -250, 250), second])
                .with_core_bands([0, 1])
        };
        let bind = |name: &str, layer, half: i32| {
            gdsf_types::Profile::new(
                two_band("pair", gdsf_types::Band::new(layer, 0, -half, half)),
                name.to_owned(),
                None,
            )
            .unwrap()
        };
        let matching = bind("pdk.matching", 2, 100);
        let same = bind("pdk.same", 2, 100);
        let wider = bind("pdk.wider", 2, 150);
        let relaid = bind("pdk.relaid", 3, 100);
        let candidate = |reference: gdsf_types::Profile| {
            let mut c = Component::new("candidate");
            c.set_key(3);
            c.add_port("o1", [0, 0], 180.0, reference);
            c
        };

        // The anchor carries `pdk.matching`; each candidate connects to it.
        let mut anchor = Component::new("anchor");
        anchor.set_key(2);
        anchor.add_port("o2", [0, 0], 180.0, matching.clone());
        let mut top = Component::new("top");
        let a = top.add_ref(&anchor, [0, 0], 0.0, false, 1.0);
        let target = top.instance_port(a, "o2").unwrap();

        // A different reference to an equal two-band core joins.
        let b = top.add_ref(&candidate(same), [0, 0], 0.0, false, 1.0);
        top.connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap();

        // The second core band's width differs: it is compared.
        let b = top.add_ref(&candidate(wider), [0, 0], 0.0, false, 1.0);
        let error = top
            .connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap_err();
        assert!(
            matches!(error, ComponentError::Mismatch { what: "widths", .. }),
            "{error}"
        );
        let allow_width = ConnectOptions {
            allow_width_mismatch: true,
            ..ConnectOptions::default()
        };
        top.connect_instance(b, "o1", &target, allow_width).unwrap();

        // And its layer differs: that is compared too.
        let b = top.add_ref(&candidate(relaid), [0, 0], 0.0, false, 1.0);
        let error = top
            .connect_instance(b, "o1", &target, ConnectOptions::default())
            .unwrap_err();
        assert!(
            matches!(error, ComponentError::Mismatch { what: "layers", .. }),
            "{error}"
        );
    }

    #[test]
    fn bounds_cover_shapes_and_placed_children_and_are_stored() {
        let mut c = Component::new("top");
        c.add_rectangle((2, 0), [-500, -500], [500, 500]);
        let r = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.move_instance(r, [20000.0, 0.0], None).unwrap();
        let bbox = c.bbox();
        assert_eq!((bbox.min, bbox.max), ([-500, -1000], [30000, 5000]));
        let cell = c.to_cell();
        assert_eq!(cell.bbox, bbox);
        let Element::Sref(sref) = &cell.elements[1] else {
            panic!("a reference");
        };
        assert_eq!(sref.origin, [20000, 0], "the final transform is stored");
        // A component read back keeps the stored bounds without its children.
        assert_eq!(Component::from_cell(cell).bbox(), bbox);
    }

    #[test]
    fn bound_setters_and_add_ports_follow_gdsfactory() {
        let mut c = Component::new("top");
        let a = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let b = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let right = c.instance_bbox(a).unwrap().max[0];
        c.set_instance_bound(b, Bound::Xmin, f64::from(right))
            .unwrap();
        c.set_instance_bound(b, Bound::Ymax, 0.0).unwrap();
        // The centre: the child's box is 10 x 6 um.
        let centred = c.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        c.set_instance_bound(centred, Bound::X, -125.0).unwrap();
        c.set_instance_bound(centred, Bound::Y, 0.0).unwrap();
        assert_eq!(
            c.instance_placement(centred).unwrap().grid_origin(),
            [-5125, -2000]
        );
        let bbox = c.instance_bbox(b).unwrap();
        assert_eq!((bbox.min[0], bbox.max[1]), (10000, 0));
        assert_eq!(
            c.instance_placement(b).unwrap().grid_origin(),
            [10000, -5000]
        );
        let ports = c.instance_ports(a).unwrap();
        c.add_ports(&ports, "a_", "");
        let names: Vec<&str> = c.ports().iter().map(|port| port.name.as_str()).collect();
        assert_eq!(names, ["a_o1", "a_o2"]);
    }

    #[test]
    fn a_name_without_a_key_is_kept_whole() {
        let mut cell = Component::new("plain").to_cell();
        cell.name = "imported".to_owned();
        let c = Component::from_cell(cell);
        assert_eq!((c.name(), c.key()), ("imported", 0));
    }

    #[test]
    fn flatten_bakes_the_child_and_keeps_it_a_dependency() {
        let mut child = Component::new("child");
        child.add_rectangle((1, 0), [0, 0], [10, 20]);
        // A stored child: an anonymous one is remembered by content address
        // instead of as a keyed dependency.
        child.set_key(7);
        let cell = child.to_cell();
        let mut parent = Component::new("parent");
        parent.add_rectangle((2, 0), [0, 0], [1, 1]);
        parent.add_ref(&child, [5, 7], 0.0, false, 1.0);
        assert_eq!(parent.element_count(), 2);

        parent
            .flatten_with(&mut |_target| Ok(cell.clone()), true)
            .expect("flatten");

        // The own shape and the child's baked shape; the reference is gone.
        let boundaries: Vec<&Boundary> = parent
            .elements()
            .iter()
            .filter_map(|element| match element {
                Element::Boundary(boundary) => Some(boundary),
                _ => None,
            })
            .collect();
        assert_eq!(boundaries.len(), 2);
        assert_eq!(
            boundaries[1].geometry.exterior().xy,
            vec![5, 7, 15, 7, 15, 27, 5, 27, 5, 7]
        );
        // The child is still an input, even though it is no longer placed.
        assert_eq!(parent.dependency_keys().len(), 1);
        assert_eq!(parent.element_count(), 2);
    }

    #[test]
    fn an_array_reference_spans_every_element() {
        let mut child = Component::new("child");
        child.add_rectangle((1, 0), [0, 0], [10, 10]);
        let cell = child.to_cell();
        let mut parent = Component::new("parent");
        let id = parent.add_ref_array(&child, [0, 0], 0.0, false, 1.0, 3, 2, 20.0, 15.0);
        let bbox = parent.instance_bbox(id).unwrap();
        assert_eq!((bbox.min, bbox.max), ([0, 0], [50, 25]));

        // It is one `Aref`, and flattening expands it to six boundaries.
        assert!(matches!(parent.elements()[0], Element::Aref(_)));
        parent
            .flatten_with(&mut |_target| Ok(cell.clone()), true)
            .expect("flatten");
        let boundaries = parent
            .elements()
            .iter()
            .filter(|element| matches!(element, Element::Boundary(_)))
            .count();
        assert_eq!(boundaries, 6);
    }

    #[test]
    fn a_turned_array_bakes_in_the_parent_frame() {
        let mut unit = Component::new("unit");
        unit.add_rectangle((1, 0), [0, 0], [3000, 1000]);
        unit.add_rectangle((1, 1), [0, 0], [100, 100]);
        let unit_cell = unit.to_cell();
        for (angle, mirror) in [(90.0, false), (180.0, true), (270.0, true)] {
            let mut holder = Component::new("holder");
            holder.add_ref_array(&unit, [100, 200], angle, mirror, 1.0, 2, 2, 5000.0, 9000.0);
            let holder_cell = holder.to_cell();
            let mut expected = holder.clone();
            expected
                .flatten_with(&mut |_| Ok(unit_cell.clone()), true)
                .unwrap();
            for layers in [None, Some(&[(1, 0)][..])] {
                let mut top = Component::new("top");
                top.add_ref(&holder, [0, 0], 0.0, false, 1.0);
                top.flatten_layers_with(
                    &mut |name| {
                        if name.starts_with("holder") {
                            Ok(holder_cell.clone())
                        } else {
                            Ok(unit_cell.clone())
                        }
                    },
                    true,
                    layers,
                )
                .unwrap();
                assert_eq!(
                    crate::boolean::polygons_on(&top, (1, 0)),
                    crate::boolean::polygons_on(&expected, (1, 0)),
                    "at {angle} degrees, mirror {mirror}, layers {layers:?}"
                );
                assert_eq!(
                    crate::boolean::polygons_on(&top, (1, 1)).is_empty(),
                    layers.is_some()
                );
            }
        }
    }

    #[test]
    fn flatten_does_not_repeat_a_live_sibling_at_a_removed_array() {
        let mut child = Component::new("tile");
        child.add_rectangle((1, 0), [0, 0], [10, 10]);
        let mut parent = Component::new("parent");
        let array = parent.add_ref_array(&child, [0, 0], 0.0, false, 1.0, 3, 2, 20.0, 15.0);
        parent.add_ref(&child, [100, 0], 0.0, false, 1.0);
        parent.remove_instance(array).unwrap();

        parent
            .flatten_with(&mut |_| Ok(child.to_cell()), false)
            .unwrap();
        assert_eq!(parent.element_count(), 1);
        assert_eq!(parent.bbox().min, [100, 0]);
    }

    #[test]
    fn flatten_merges_two_touching_children() {
        let mut child = Component::new("child");
        child.add_rectangle((1, 0), [0, 0], [10, 10]);
        let cell = child.to_cell();
        let mut parent = Component::new("parent");
        parent.add_ref(&child, [0, 0], 0.0, false, 1.0);
        parent.add_ref(&child, [10, 0], 0.0, false, 1.0);

        parent
            .flatten_with(&mut |_target| Ok(cell.clone()), false)
            .expect("flatten");
        assert_eq!(parent.element_count(), 2, "the raw bake keeps both");

        parent
            .flatten_with(&mut |_target| Ok(cell.clone()), true)
            .expect("flatten");
        assert_eq!(parent.element_count(), 1, "the merge welds the seam");
    }

    #[test]
    fn flatten_layers_matches_the_full_flatten_and_skips_unused_cells() {
        let mut keep = Component::new("keep");
        keep.add_rectangle((1, 0), [0, 0], [10, 5]);
        keep.add_rectangle((9, 0), [0, 0], [3, 3]);
        keep.add_path((1, 0), 2, &[[0, 0], [4, 0]]);
        let mut bulk = Component::new("bulk");
        bulk.add_rectangle((9, 0), [0, 0], [10, 10]);
        let mut mid = Component::new("mid");
        mid.add_ref_array(&keep, [3, 0], 90.0, false, 1.0, 2, 2, 20.0, 20.0);
        mid.add_ref(&bulk, [0, 40], 0.0, false, 1.0);
        let mut top = Component::new("top");
        top.add_ref_array(&mid, [0, 0], 30.0, false, 1.0, 3, 2, 40.0, 60.0);
        top.add_ref_array(&bulk, [0, 200], 0.0, false, 1.0, 5, 5, 20.0, 20.0);
        top.add_rectangle((9, 0), [0, 0], [4, 4]);

        let cells: HashMap<String, Cell> = [&keep, &bulk, &mid]
            .into_iter()
            .map(|c| (c.name().to_owned(), c.to_cell()))
            .collect();
        let resolve = |name: &str| -> Result<Cell, SdkError> {
            Ok(cells[name.split('@').next().unwrap()].clone())
        };
        let mut resolved: Vec<String> = Vec::new();
        let mut full = top.clone();
        full.flatten_with(&mut |name| resolve(name), true).unwrap();
        let mut only = top.clone();
        only.flatten_layers_with(
            &mut |name| {
                resolved.push(name.to_owned());
                resolve(name)
            },
            true,
            Some(&[(1, 0)]),
        )
        .unwrap();
        assert_eq!(
            crate::boolean::polygons_on(&only, (1, 0)),
            crate::boolean::polygons_on(&full, (1, 0))
        );
        assert!(only.elements().iter().all(|e| match e {
            Element::Boundary(b) => (b.layer, b.datatype) == (1, 0),
            Element::Path(p) => (p.layer, p.datatype) == (1, 0),
            _ => false,
        }));
        let mut seen = resolved.clone();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), resolved.len(), "resolved once: {resolved:?}");
        assert_eq!(
            resolved
                .iter()
                .filter(|name| name.starts_with("bulk"))
                .count(),
            1,
            "a cell with no kept layer is resolved once and skipped"
        );

        let mut raw = top.clone();
        raw.flatten_with(&mut |name| resolve(name), false).unwrap();
        let mut raw_only = top.clone();
        raw_only
            .flatten_layers_with(&mut |name| resolve(name), false, Some(&[(1, 0)]))
            .unwrap();
        assert_eq!(
            crate::boolean::polygons_on(&raw_only, (1, 0)),
            crate::boolean::polygons_on(&raw, (1, 0))
        );
        let mut empty = top.clone();
        empty
            .flatten_layers_with(&mut |name| resolve(name), true, Some(&[]))
            .unwrap();
        assert_eq!(empty.element_count(), 0);
    }

    /// A leaf with two facing ports and a definition reference, for the
    /// recorder tests.
    fn leaf(name: &str) -> Component {
        let mut c = Component::new(name);
        c.add_port("o1", [0, 0], 180.0, profile());
        c.add_port("o2", [10000, 0], 0.0, profile());
        c.set_reference(Some(Reference::new(name, Params::new())));
        c
    }

    #[test]
    fn a_circuit_records_instances_from_child_references() {
        let mut top = Component::new("top");
        top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.add_ref(&leaf("demo.straight"), [10000, 0], 0.0, false, 1.0);
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.instances.len(), 2);
        assert_eq!(circuit.instances[0].definition, "demo.straight");
        assert!(report.unresolved.is_empty(), "the reference names it");
        assert!(report.is_empty());
    }

    #[test]
    fn an_unreferenced_child_is_reported() {
        let mut top = Component::new("top");
        top.add_ref(&child(), [0, 0], 0.0, false, 1.0);
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.instances[0].definition, "child");
        assert_eq!(report.unresolved.len(), 1);
    }

    #[test]
    fn connect_records_one_net() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        let b = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        let target = top.instance_port(b, "o1").unwrap();
        top.connect_instance(a, "o2", &target, ConnectOptions::default())
            .unwrap();
        top.record_connect(a, "o2", Remote::Instance(b, "o1".to_owned()));
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(circuit.nets[0].terminals.len(), 2);
        assert!(report.stale_nets.is_empty(), "the connect abutted them");
    }

    #[test]
    fn the_interface_link_lands_on_the_net() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.add_port("in", [0, 0], 180.0, profile());
        top.record_interface_link("in", a, "o1");
        let (circuit, _report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert!(circuit.nets[0]
            .terminals
            .iter()
            .any(|terminal| matches!(terminal, Terminal::Interface(name) if name == "in")));
    }

    /// A component with a leaf `a` at the origin, its ports `o1` and `o2`
    /// copied onto the interface and linked to it.
    fn linked_top() -> (Component, InstanceId) {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        top.add_port("o1", [0, 0], 180.0, profile());
        top.add_port("o2", [10000, 0], 0.0, profile());
        top.record_interface_link("o1", a, "o1");
        top.record_interface_link("o2", a, "o2");
        (top, a)
    }

    /// Whether the circuit has a net joining the interface port `interface`
    /// and `instance`'s port `port`.
    fn joins(top: &Component, interface: &str, instance: &str, port: &str) -> bool {
        let (circuit, _report) = top.circuit("top");
        circuit.nets.iter().any(|net| {
            net.terminals
                .iter()
                .any(|terminal| matches!(terminal, Terminal::Interface(name) if name == interface))
                && net.terminals.iter().any(|terminal| {
                    matches!(terminal, Terminal::Port { instance: i, port: p }
                        if i == instance && p == port)
                })
        })
    }

    #[test]
    fn a_cleared_port_re_added_elsewhere_keeps_no_link() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        top.add_port("o1", [50_000, 0], 180.0, profile());
        let (circuit, report) = top.circuit("top");
        assert!(circuit.nets.is_empty(), "the cleared port's links went");
        assert!(report.stale_nets.is_empty());
    }

    #[test]
    fn a_cleared_port_that_is_not_re_added_leaves_no_net() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        let (circuit, report) = top.circuit("top");
        assert!(circuit.nets.is_empty());
        assert!(report.stale_nets.is_empty());
    }

    #[test]
    fn a_port_re_added_where_a_cleared_one_was_takes_its_links() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        top.add_port("o1", [0, 0], 180.0, profile());
        assert!(joins(&top, "o1", "a", "o1"));
        // Under another name, too.
        top.add_port("input", [0, 0], 180.0, profile());
        assert!(joins(&top, "input", "a", "o1"));
    }

    #[test]
    fn a_port_re_added_facing_another_way_takes_no_link() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        top.add_port("o1", [0, 0], 0.0, profile());
        let (circuit, _report) = top.circuit("top");
        assert!(circuit.nets.is_empty());
    }

    #[test]
    fn renamed_ports_follow_their_own_links() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        // The two ports swap names: each takes the link of where it sits.
        top.add_port("o1", [10000, 0], 0.0, profile());
        top.add_port("o2", [0, 0], 180.0, profile());
        assert!(joins(&top, "o1", "a", "o2"));
        assert!(joins(&top, "o2", "a", "o1"));
        assert!(!joins(&top, "o1", "a", "o1"));
        assert!(!joins(&top, "o2", "a", "o2"));
    }

    #[test]
    fn add_ports_copies_take_the_links_of_where_they_sit() {
        let (mut top, _a) = linked_top();
        let before = top.ports().to_vec();
        top.clear_ports();
        top.add_ports(&before, "p_", "");
        assert!(joins(&top, "p_o1", "a", "o1"));
        assert!(joins(&top, "p_o2", "a", "o2"));
        assert!(!joins(&top, "o1", "a", "o1"));
    }

    #[test]
    fn a_second_clear_without_links_keeps_the_first_ones_available() {
        let (mut top, _a) = linked_top();
        top.clear_ports();
        top.clear_ports();
        top.add_port("o1", [0, 0], 180.0, profile());
        assert!(joins(&top, "o1", "a", "o1"));
    }

    #[test]
    fn clear_ports_keeps_instance_to_instance_nets() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        let b = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(b, Some("b")).unwrap();
        let target = top.instance_port(b, "o1").unwrap();
        top.connect_instance(a, "o2", &target, ConnectOptions::default())
            .unwrap();
        top.record_connect(a, "o2", Remote::Instance(b, "o1".to_owned()));
        top.clear_ports();
        let (circuit, _report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(circuit.nets[0].terminals.len(), 2);
    }

    #[test]
    fn a_move_after_a_connect_makes_the_net_stale() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        let b = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(b, Some("b")).unwrap();
        let target = top.instance_port(b, "o1").unwrap();
        top.connect_instance(a, "o2", &target, ConnectOptions::default())
            .unwrap();
        top.record_connect(a, "o2", Remote::Instance(b, "o1".to_owned()));
        top.move_instance(a, [5000.0, 0.0], None).unwrap();
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1, "the net is kept, not dropped");
        assert_eq!(report.stale_nets, vec!["a,o2".to_owned()]);

        // Stored connectivity replaces live intents. A removed endpoint also
        // drops the intent rather than reporting a separated pair.
        let mut adopted = top.clone();
        adopted.adopt_recorded(top.recorded_circuit());
        assert!(adopted.circuit("top").1.stale_nets.is_empty());
        assert!(adopted.stale_circuit_nets().is_empty());
        top.remove_instance(b).unwrap();
        assert!(top.circuit("top").1.stale_nets.is_empty());
        assert!(top.stale_circuit_nets().is_empty());
    }

    #[test]
    fn routed_connect_records_non_stale_net_between_distant_ports() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        let b = top.add_ref(&leaf("demo.straight"), [50_000, 20_000], 0.0, false, 1.0);
        top.set_instance_name(b, Some("b")).unwrap();
        top.record_route_connect(
            Remote::Instance(a, "o2".to_owned()),
            Remote::Instance(b, "o1".to_owned()),
        );
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(circuit.nets[0].terminals.len(), 2);
        assert!(
            report.stale_nets.is_empty(),
            "distant ports joined by a route are not stale"
        );

        // Moving one of the instances after routing makes the net stale.
        top.move_instance(a, [5000.0, 0.0], None).unwrap();
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(report.stale_nets, vec!["a,o2".to_owned()]);
    }

    #[test]
    fn routed_connect_handles_interface_endpoints() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [10_000, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        top.add_port("in", [0, 0], 180.0, profile());
        top.add_port("out", [30_000, 0], 0.0, profile());
        top.record_route_connect(
            Remote::Interface("in".to_owned()),
            Remote::Instance(a, "o1".to_owned()),
        );
        top.record_route_connect(
            Remote::Interface("in".to_owned()),
            Remote::Interface("out".to_owned()),
        );
        let (circuit, report) = top.circuit("top");
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(circuit.nets[0].terminals.len(), 3);
        assert!(report.stale_nets.is_empty());
    }

    #[test]
    fn stale_routed_interface_nets_are_deduplicated_without_projection() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        top.set_instance_name(a, Some("a")).unwrap();
        top.add_port("input", [0, 0], 180.0, profile());
        let input = Remote::Interface("input".to_owned());
        let output = Remote::Instance(a, "o1".to_owned());
        top.record_route_connect(input.clone(), output.clone());
        top.record_route_connect(input, output);
        assert!(top.stale_circuit_nets().is_empty());
        top.move_instance(a, [5000.0, 0.0], None).unwrap();

        let stale = top.stale_circuit_nets();
        let (circuit, report) = top.circuit("top");
        assert_eq!(stale, vec!["input"]);
        assert_eq!(stale, report.stale_nets);
        assert_eq!(circuit.nets.len(), 1);
        assert_eq!(circuit.nets[0].terminals.len(), 2);
    }

    #[test]
    fn a_realization_carries_the_recorded_body() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        let b = top.add_ref(&leaf("demo.straight"), [10000, 0], 0.0, false, 1.0);
        let target = top.instance_port(b, "o1").unwrap();
        top.connect_instance(a, "o2", &target, ConnectOptions::default())
            .unwrap();
        top.record_connect(a, "o2", Remote::Instance(b, "o1".to_owned()));
        let realization = top.realization();
        let body = realization.body.expect("a body");
        assert_eq!(body.instances.len(), 2);
        assert_eq!(body.nets.len(), 1);
        assert_eq!(realization.dependencies.len(), 2);
    }

    #[test]
    fn a_component_hands_its_circuit_to_the_store() {
        let mut top = Component::new("top");
        let a = top.add_ref(&leaf("demo.straight"), [0, 0], 0.0, false, 1.0);
        let b = top.add_ref(&leaf("demo.straight"), [10000, 0], 0.0, false, 1.0);
        top.record_connect(a, "o2", Remote::Instance(b, "o1".to_owned()));
        let recorded = top.recorded_circuit();
        assert_eq!(recorded.module.body.instances.len(), 2);
        assert_eq!(recorded.module.body.nets.len(), 1);
        // The stored form renders back to the same circuit file.
        let circuit = gdsf_types::CircuitFile::from_recorded(&recorded).unwrap();
        assert_eq!(circuit.instances.len(), 2);
        assert_eq!(circuit.instances[0].definition, "demo.straight");
        assert_eq!(circuit.nets.len(), 1);
    }

    #[test]
    fn add_pin_records_it_on_the_interface() {
        let mut component = Component::new("demo.pinned");
        component.add_port("o1", [0, 0], 0.0, gdsf_types::Profile::rectangle(1, 0, 500));
        component.add_port(
            "o2",
            [0, 0],
            180.0,
            gdsf_types::Profile::rectangle(1, 0, 500),
        );
        component
            .add_pin("p", &["o1".to_owned(), "o2".to_owned()])
            .unwrap();
        let recorded = component.recorded_circuit();
        assert_eq!(recorded.module.interface.pins.len(), 1);
        assert_eq!(recorded.module.interface.pins[0].name, "p");
        assert_eq!(recorded.module.interface.pins[0].ports, ["o1", "o2"]);
        // The stored form renders back to the same circuit file, pins included.
        let circuit = gdsf_types::CircuitFile::from_recorded(&recorded).unwrap();
        assert_eq!(circuit.pins.len(), 1);
        assert_eq!(circuit.pins[0].ports, ["o1", "o2"]);
    }

    #[test]
    fn a_port_belongs_to_at_most_one_pin() {
        let mut component = Component::new("demo.pinned");
        component.add_port("o1", [0, 0], 0.0, gdsf_types::Profile::rectangle(1, 0, 500));
        component.add_port(
            "o2",
            [0, 0],
            180.0,
            gdsf_types::Profile::rectangle(1, 0, 500),
        );
        component.add_pin("p", &["o1".to_owned()]).unwrap();
        // `o1` is already on `p`, so a second pin that names it is refused.
        let error = component.add_pin("q", &["o1".to_owned()]).unwrap_err();
        assert!(matches!(
            error,
            ComponentError::PinPortReused { ref port, ref pin }
                if port == "o1" && pin == "p"
        ));
        // The refused pin was not added, and `o2` is still free.
        assert_eq!(component.pins().len(), 1);
        component.add_pin("q", &["o2".to_owned()]).unwrap();
        assert_eq!(component.pins().len(), 2);
    }
    /// Resolving a re-read component must restore every child summary the
    /// live references carry, loading each distinct child cell once.
    #[quickcheck]
    fn qc_resolve_instances_matches_live_child_summaries(
        children: Vec<(i16, i16, i16, i16, i16, i16)>,
        refs: Vec<(u8, i16, i16, u8)>,
    ) -> bool {
        let specs: Vec<_> = children.into_iter().take(3).collect();
        let specs = if specs.is_empty() {
            vec![(1, 0, 0, 0, 500, 300)]
        } else {
            specs
        };
        let mut tiles = Vec::new();
        for (index, &(layer, datatype, x0, y0, x1, y1)) in specs.iter().enumerate() {
            let x0 = x0 % 1000;
            let y0 = y0 % 1000;
            let x1 = x0 + 1 + i16::try_from(x1.unsigned_abs() % 500).unwrap();
            let y1 = y0 + 1 + i16::try_from(y1.unsigned_abs() % 500).unwrap();
            let mut tile = Component::new(format!("tile{index}"));
            tile.set_key(index as u64 + 1);
            tile.add_rectangle(
                (layer, datatype),
                [i32::from(x0), i32::from(y0)],
                [i32::from(x1), i32::from(y1)],
            );
            tile.add_port("o1", [i32::from(x0), i32::from(y0)], 0.0, profile());
            tile.add_port("o2", [i32::from(x1), i32::from(y1)], 90.0, profile());
            tile.add_label(
                (layer, datatype),
                [i32::from(x0), i32::from(y0)],
                &format!("t{index}"),
            );
            tiles.push(tile);
        }
        let refs: Vec<_> = {
            let refs: Vec<_> = refs.into_iter().take(6).collect();
            if refs.is_empty() {
                vec![(0, 0, 0, 0)]
            } else {
                refs
            }
        };
        let mut live = Component::new("parent");
        let mut ids = Vec::new();
        for &(index, x, y, flags) in &refs {
            let tile = &tiles[usize::from(index) % tiles.len()];
            let exact = flags & 1 != 0;
            let mirror = flags & 2 != 0;
            let array = flags & 4 != 0;
            let angle = if exact && flags & 8 != 0 {
                45.0
            } else {
                90.0 * f64::from((flags >> 4) % 4)
            };
            let origin = [
                f64::from(x % 5000) + if exact && flags & 64 != 0 { 0.25 } else { 0.0 },
                f64::from(y % 5000),
            ];
            let id = if exact {
                live.add_ref_exact(
                    tile,
                    Placement {
                        origin,
                        angle,
                        mirror,
                        mag: 1.0,
                    },
                )
            } else if array {
                live.add_ref_array(
                    tile,
                    [i32::from(x % 5000), i32::from(y % 5000)],
                    angle,
                    mirror,
                    1.0,
                    2,
                    1,
                    1000.0,
                    0.0,
                )
            } else {
                live.add_ref(
                    tile,
                    [i32::from(x % 5000), i32::from(y % 5000)],
                    angle,
                    mirror,
                    1.0,
                )
            };
            ids.push(id);
        }
        let cells: HashMap<String, Cell> = tiles
            .iter()
            .map(|tile| (tile.cell_name(), tile.to_cell()))
            .collect();
        let mut loaded = Component::from_cell(live.to_cell());
        let mut calls: HashMap<String, usize> = HashMap::new();
        loaded.resolve_instances(|name| {
            *calls.entry(name.to_owned()).or_default() += 1;
            cells.get(name).cloned()
        });
        let distinct: std::collections::HashSet<_> = refs
            .iter()
            .map(|&(index, _, _, _)| tiles[usize::from(index) % tiles.len()].cell_name())
            .collect();
        if calls.len() != distinct.len()
            || calls.values().any(|&count| count != 1)
            || calls.keys().any(|name| !distinct.contains(name.as_str()))
        {
            return false;
        }
        ids.iter().all(|&id| {
            loaded.instance_ports(id).ok() == live.instance_ports(id).ok()
                && loaded.instance_labels(id).ok() == live.instance_labels(id).ok()
                && loaded.instance_bbox(id).ok() == live.instance_bbox(id).ok()
        }) && loaded.hull() == live.hull()
            && loaded.bbox() == live.bbox()
    }
}

#[cfg(test)]
mod units_tests {
    use super::*;

    /// `circuit` converts a component's database-unit array pitches with the
    /// store's grid, not a hardcoded 1000 (issue
    /// #158): on a 10 nm grid, 5 000 dbu is 50 µm rather than 5 µm.
    ///
    #[test]
    fn a_circuit_converts_array_pitches_with_the_store_grid() {
        let mut top = Component::new("top");
        let child = Component::new("child");
        top.add_ref_array(&child, [0, 0], 0.0, false, 1.0, 3, 1, 5_000.0, 0.0);
        assert_eq!(top.circuit("top").0.instances[0].array.column_pitch, 5.0);
        top.set_units(Units {
            db_in_user: 1e-3,
            db_in_meters: 1e-8,
        });
        assert_eq!(top.circuit("top").0.instances[0].array.column_pitch, 50.0);
    }

    #[test]
    fn add_bus_ports_names_indexed_ports_and_declares_their_bus_pin() {
        let mut component = Component::new("demo.reg");
        let template: Vec<Port> = (0..4)
            .map(|index| Port {
                name: format!("e{index}"),
                position: [0, index * 1000],
                exact: None,
                angle: 0.0,
                cross_section: gdsf_types::Profile::rectangle(1, 0, 500),
                domain: Default::default(),
                info: Default::default(),
                mirror: false,
            })
            .collect();
        let names = component.add_bus_ports("q", &template).unwrap();
        assert_eq!(names, ["q[0]", "q[1]", "q[2]", "q[3]"]);
        assert_eq!(component.ports()[2].position, [0, 2000]);
        assert_eq!(component.pins().len(), 1);
        assert_eq!(component.pins()[0].name, "q[3:0]");
        assert_eq!(component.pins()[0].ports, ["q[3]", "q[2]", "q[1]", "q[0]"]);
        assert!(gdsf_types::is_bus_pin(&component.pins()[0]));
        assert!(matches!(
            component.add_bus_ports("z", &[]),
            Err(ComponentError::EmptyBus(_))
        ));
        // The recorded circuit round-trips the indexed ports and the bus pin.
        let recorded = component.recorded_circuit();
        let circuit = gdsf_types::CircuitFile::from_recorded(&recorded).unwrap();
        assert_eq!(circuit.pins[0].name, "q[3:0]");
    }

    #[test]
    fn a_bus_pin_groups_exactly_its_width() {
        let mut component = Component::new("demo.mzm4");
        for index in 1..=4 {
            component.add_port(
                format!("o{index}"),
                [0, 0],
                0.0,
                gdsf_types::Profile::rectangle(1, 0, 500),
            );
        }
        let members: Vec<String> = (1..=4).map(|index| format!("o{index}")).collect();
        assert!(matches!(
            component.add_pin("o[1:3]", &members),
            Err(ComponentError::BusPinWidth {
                width: 3,
                members: 4,
                ..
            })
        ));
        component.add_pin("o[1:4]", &members).unwrap();
        assert_eq!(
            gdsf_types::bus_pin_members(component.pins(), "o[3]"),
            Some(vec!["o3"])
        );
    }

    #[test]
    fn copy_from_preserves_transforms_paths_labels_names_and_links() {
        let mut child = Component::new("wg");
        child.add_rectangle((1, 0), [0, -250], [1000, 250]);
        child.add_port(
            "o1",
            [0, 0],
            180.0,
            gdsf_types::Profile::rectangle(1, 0, 500),
        );
        child.add_port(
            "o2",
            [1000, 0],
            0.0,
            gdsf_types::Profile::rectangle(1, 0, 500),
        );

        let mut scratch = Component::new("scratch");
        let a = scratch.add_ref(&child, [0, 0], 0.0, false, 1.0);
        scratch.set_instance_name(a, Some("first")).unwrap();
        let b = scratch.add_ref(&child, [1000, 0], 0.0, false, 2.0);
        let c = scratch.add_ref_exact(
            &child,
            Placement {
                angle: 37.5,
                mirror: false,
                mag: 1.0,
                origin: [500.25, 100.75],
            },
        );
        let arr = scratch.add_ref_array(&child, [0, 2000], 0.0, false, 1.0, 3, 1, 1500.0, 0.0);
        scratch.record_route_connect(
            Remote::Instance(a, "o2".into()),
            Remote::Instance(b, "o1".into()),
        );
        scratch.add_rectangle((2, 0), [0, 0], [500, 500]);
        scratch.add_path((3, 0), 200, &[[0, 0], [1000, 0]]);
        scratch.add_label((4, 0), [100, 200], "trace");

        let mut target = Component::new("target");
        let existing = target.add_ref(&child, [-2000, 0], 0.0, false, 1.0);
        let mapping = target.copy_from(&scratch);
        assert_eq!(mapping.len(), 4);
        assert_eq!(mapping[0].0, a);
        assert_eq!(mapping[1].0, b);
        assert_eq!(mapping[2].0, c);
        assert_eq!(mapping[3].0, arr);
        assert_ne!(mapping[0].1, existing);

        assert_eq!(
            target
                .instance_explicit_name(mapping[0].1)
                .unwrap()
                .as_deref(),
            Some("first")
        );
        assert_eq!(target.instance_placement(mapping[1].1).unwrap().mag, 2.0);
        assert_eq!(
            target.instance_placement(mapping[2].1).unwrap().origin,
            [500.25, 100.75]
        );
        assert_eq!(
            target.instance_array(mapping[3].1).unwrap(),
            (3, 1, 1500.0, 0.0)
        );
        assert!(target
            .elements
            .iter()
            .any(|e| matches!(e, Element::Path(_))));
        assert!(target
            .elements
            .iter()
            .any(|e| matches!(e, Element::Text(_))));
        assert_eq!(target.connects.len(), 1);
        assert_eq!(
            target.connects[0].first,
            Remote::Instance(mapping[0].1, "o2".into())
        );
        assert_eq!(
            target.connects[0].remote,
            Remote::Instance(mapping[1].1, "o1".into())
        );
    }
}
