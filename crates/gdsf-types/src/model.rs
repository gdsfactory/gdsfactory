//! The storage-independent layout model.
//!
//! A [`Library`] owns an arena of [`Cell`]s addressed by [`CellId`]. Cells
//! contain [`Element`]s that mirror GDSII exactly, so nothing is lost on the
//! way in. Coordinates are stored as flat `i32` runs in database units, as in
//! the source format.

use std::collections::{BTreeSet, HashMap};

use crate::bbox::Bbox;
use crate::definition::Reference;
use crate::error::IngestError;
use crate::info::Info;

/// Stable identifier of a cell within a [`Library`].
///
/// Indexes the library's cell arena; independent of names and byte offsets.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct CellId(u32);

impl CellId {
    /// Wraps a raw index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        CellId(index)
    }

    /// The arena index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The raw value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A `(layer, datatype)` pair.
///
/// `datatype` is the layer's companion number for boundaries and paths. Other
/// element kinds carry their own type number (texttype, boxtype, nodetype).
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, serde::Serialize, serde::Deserialize,
)]
pub struct LayerKey {
    /// Layer number.
    pub layer: i16,
    /// Datatype number.
    pub datatype: i16,
}

impl LayerKey {
    /// Constructs a key.
    #[must_use]
    pub const fn new(layer: i16, datatype: i16) -> Self {
        LayerKey { layer, datatype }
    }
}

/// Library units, as stored in the GDSII `UNITS` record.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Units {
    /// Size of a database unit in user units (e.g. `1e-3`).
    pub db_in_user: f64,
    /// Size of a database unit in meters (e.g. `1e-9`).
    pub db_in_meters: f64,
}

impl Default for Units {
    fn default() -> Self {
        Units {
            db_in_user: 1e-3,
            db_in_meters: 1e-9,
        }
    }
}

/// A micron length with no database-unit value.
#[derive(Clone, Copy, PartialEq, Debug, thiserror::Error)]
pub enum UnitError {
    /// The length is NaN or infinite.
    #[error("{0} µm is not a finite length")]
    NotFinite(f64),
    /// The length does not fit in `i32` database units.
    #[error("{0} µm is out of range for the database-unit grid")]
    OutOfRange(f64),
}

impl Units {
    /// Database units per micron (1000 at the default 1 nm grid).
    ///
    /// Rounded to an integer when it is one up to floating-point noise, so
    /// that `1e-6 / 1e-9` is exactly 1000 and conversions on the default grid
    /// are exact for every value that is on it.
    #[must_use]
    pub fn dbu_per_um(&self) -> f64 {
        let per_um = 1e-6 / self.db_in_meters;
        let nearest = per_um.round();
        if (per_um - nearest).abs() <= 1e-9 * nearest.abs().max(1.0) {
            nearest
        } else {
            per_um
        }
    }

    /// Converts a length in microns to database units, snapping to the
    /// nearest unit (ties away from zero). This is the one conversion from
    /// the Python boundary's microns into Rust's database units.
    ///
    /// # Errors
    ///
    /// [`UnitError`] when `um` is not finite or does not fit in `i32` units.
    pub fn um_to_dbu(&self, um: f64) -> Result<i32, UnitError> {
        if !um.is_finite() {
            return Err(UnitError::NotFinite(um));
        }
        let dbu = (um * self.dbu_per_um()).round();
        if dbu < f64::from(i32::MIN) || dbu > f64::from(i32::MAX) {
            return Err(UnitError::OutOfRange(um));
        }
        // In range and integral, so the cast is exact.
        #[allow(clippy::cast_possible_truncation)]
        Ok(dbu as i32)
    }

    /// Converts a length in database units to microns; the inverse of
    /// [`Units::um_to_dbu`] for every value on the grid.
    #[must_use]
    pub fn dbu_to_um(&self, dbu: i64) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let dbu = dbu as f64;
        dbu / self.dbu_per_um()
    }
}

/// A `PROPATTR` / `PROPVALUE` pair.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Property {
    /// Attribute number.
    pub attr: i16,
    /// Attribute value.
    pub value: String,
}

/// Placement transform flags, mirroring GDSII `STRANS` plus `MAG` and `ANGLE`.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Strans {
    /// Reflect about the x axis before rotation.
    pub reflection: bool,
    /// Magnification is absolute (not inherited from the parent).
    pub abs_mag: bool,
    /// Rotation is absolute (not inherited from the parent).
    pub abs_angle: bool,
    /// Magnification factor.
    pub mag: f64,
    /// Rotation angle in degrees counter-clockwise.
    pub angle: f64,
}

impl Default for Strans {
    fn default() -> Self {
        Strans {
            reflection: false,
            abs_mag: false,
            abs_angle: false,
            mag: 1.0,
            angle: 0.0,
        }
    }
}

/// Filled polygon.
#[derive(Clone, PartialEq, Debug)]
pub struct Boundary {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Layer number.
    pub layer: i16,
    /// Datatype number.
    pub datatype: i16,
    /// Flat coordinates `[x0, y0, x1, y1, ...]` in database units.
    pub xy: Vec<i32>,
    /// Attached properties.
    pub props: Vec<Property>,
    /// The exact points `xy` was rounded from, in database units and closed
    /// like `xy`, when any of them is off grid (issue #29). A parent that
    /// places the cell off grid rounds these, once, in its own frame. Valid
    /// only while rounding them gives `xy`: a reader checks that
    /// ([`Boundary::exact_points`]), so an edit to `xy` that left them behind
    /// falls back to `xy`.
    ///
    pub exact: Option<Vec<[f64; 2]>>,
}

impl Boundary {
    /// The exact points, when they are recorded and still round to `xy`.
    #[must_use]
    pub fn exact_points(&self) -> Option<&[[f64; 2]]> {
        let exact = self.exact.as_deref()?;
        let rounds = exact.len() * 2 == self.xy.len()
            && exact
                .iter()
                .zip(self.xy.as_chunks::<2>().0)
                .all(|(point, xy)| {
                    // The grid snap: round half away from zero, as `on_grid`.
                    #[allow(clippy::cast_possible_truncation)]
                    let snap = |value: f64| value.round() as i32;
                    snap(point[0]) == xy[0] && snap(point[1]) == xy[1]
                });
        rounds.then_some(exact)
    }

    /// The layer/datatype key.
    #[must_use]
    pub const fn layer_key(&self) -> LayerKey {
        LayerKey::new(self.layer, self.datatype)
    }
}

/// Wire-like path with optional width.
#[derive(Clone, PartialEq, Debug)]
pub struct Path {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Layer number.
    pub layer: i16,
    /// Datatype number.
    pub datatype: i16,
    /// Endpoint style.
    pub pathtype: Option<i16>,
    /// Width in database units.
    pub width: Option<i32>,
    /// Start extension (pathtype 4).
    pub bgn_extn: Option<i32>,
    /// End extension (pathtype 4).
    pub end_extn: Option<i32>,
    /// Flat centreline coordinates.
    pub xy: Vec<i32>,
    /// Attached properties.
    pub props: Vec<Property>,
}

impl Path {
    /// The layer/datatype key.
    #[must_use]
    pub const fn layer_key(&self) -> LayerKey {
        LayerKey::new(self.layer, self.datatype)
    }
}

/// Structure reference (single placement).
#[derive(Clone, PartialEq, Debug)]
pub struct Sref {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Referenced structure name, as written.
    pub sname: String,
    /// Resolved target, if the name exists in the library.
    pub target: Option<CellId>,
    /// Placement transform, if present.
    pub strans: Option<Strans>,
    /// Placement origin in database units.
    pub origin: [i32; 2],
    /// Attached properties.
    pub props: Vec<Property>,
    /// Exact placement origin in database units for a reference placed
    /// explicitly exact (`add_ref_off_grid` or `connect` to an exact port). `Some` marks the reference as exact and carries its
    /// unrounded origin through the store. Valid only while rounding it gives
    /// `origin` ([`Sref::exact_origin`]).
    pub exact: Option<[f64; 2]>,
}

impl Sref {
    /// The exact origin, when recorded and still rounding to `origin`.
    #[must_use]
    pub fn exact_origin(&self) -> Option<[f64; 2]> {
        let exact = self.exact?;
        #[allow(clippy::cast_possible_truncation)]
        let snap = |value: f64| value.round() as i32;
        let rounds = snap(exact[0]) == self.origin[0] && snap(exact[1]) == self.origin[1];
        rounds.then_some(exact)
    }

    /// The placement origin in database units: the exact one when recorded,
    /// else the integer `origin`.
    #[must_use]
    pub fn placement_origin(&self) -> [f64; 2] {
        self.exact_origin()
            .unwrap_or([f64::from(self.origin[0]), f64::from(self.origin[1])])
    }
}

/// Array reference (repeated placement over a grid).
#[derive(Clone, PartialEq, Debug)]
pub struct Aref {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Referenced structure name, as written.
    pub sname: String,
    /// Resolved target, if the name exists in the library.
    pub target: Option<CellId>,
    /// Placement transform, if present.
    pub strans: Option<Strans>,
    /// `(columns, rows)`.
    pub colrow: (i16, i16),
    /// Three points `[x0, y0, x1, y1, x2, y2]`, all post-`STRANS`.
    pub xy: Vec<i32>,
    /// Attached properties.
    pub props: Vec<Property>,
}

impl Aref {
    /// The array reference origin (the first of the three points).
    #[must_use]
    pub fn origin(&self) -> [i32; 2] {
        [
            self.xy.first().copied().unwrap_or(0),
            self.xy.get(1).copied().unwrap_or(0),
        ]
    }

    /// The column and row step vectors, in database units.
    ///
    /// Following the GDSII convention, the vector to the second point is
    /// divided by the number of columns and the vector to the third by the
    /// number of rows.
    #[must_use]
    pub fn step_vectors(&self) -> ([f64; 2], [f64; 2]) {
        let cols = f64::from(self.colrow.0.max(1));
        let rows = f64::from(self.colrow.1.max(1));
        let p0 = [
            f64::from(self.xy.first().copied().unwrap_or(0)),
            f64::from(self.xy.get(1).copied().unwrap_or(0)),
        ];
        let p1 = [
            f64::from(self.xy.get(2).copied().unwrap_or(0)),
            f64::from(self.xy.get(3).copied().unwrap_or(0)),
        ];
        let p2 = [
            f64::from(self.xy.get(4).copied().unwrap_or(0)),
            f64::from(self.xy.get(5).copied().unwrap_or(0)),
        ];
        (
            [(p1[0] - p0[0]) / cols, (p1[1] - p0[1]) / cols],
            [(p2[0] - p0[0]) / rows, (p2[1] - p0[1]) / rows],
        )
    }
}

/// Text annotation.
#[derive(Clone, PartialEq, Debug)]
pub struct Text {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Layer number.
    pub layer: i16,
    /// Text type number.
    pub texttype: i16,
    /// Presentation flags.
    pub presentation: Option<u16>,
    /// Path endpoint style.
    pub pathtype: Option<i16>,
    /// Line width in database units.
    pub width: Option<i32>,
    /// Placement transform, if present.
    pub strans: Option<Strans>,
    /// Placement origin in database units.
    pub origin: [i32; 2],
    /// The text itself.
    pub string: String,
    /// Attached properties.
    pub props: Vec<Property>,
}

/// Electrical node (carries no drawn geometry).
#[derive(Clone, PartialEq, Debug)]
pub struct Node {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Layer number.
    pub layer: i16,
    /// Node type number.
    pub nodetype: i16,
    /// Flat coordinates.
    pub xy: Vec<i32>,
    /// Attached properties.
    pub props: Vec<Property>,
}

/// Rectangular box element.
///
/// Named `GdsBox` to avoid shadowing `std::boxed::Box`.
#[derive(Clone, PartialEq, Debug)]
pub struct GdsBox {
    /// Element flags.
    pub elflags: Option<u16>,
    /// Plex group id.
    pub plex: Option<i32>,
    /// Layer number.
    pub layer: i16,
    /// Box type number.
    pub boxtype: i16,
    /// Five coordinates (a closed rectangle).
    pub xy: Vec<i32>,
    /// Attached properties.
    pub props: Vec<Property>,
}

/// A parsed GDS element.
#[derive(Clone, PartialEq, Debug)]
pub enum Element {
    /// Filled polygon.
    Boundary(Boundary),
    /// Wire-like path.
    Path(Path),
    /// Single structure reference.
    Sref(Sref),
    /// Array structure reference.
    Aref(Aref),
    /// Text annotation.
    Text(Text),
    /// Electrical node.
    Node(Node),
    /// Rectangular box.
    Box(GdsBox),
}

/// Discriminant of [`Element`], for counting and dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ElementKind {
    /// See [`Boundary`].
    Boundary,
    /// See [`Path`].
    Path,
    /// See [`Sref`].
    Sref,
    /// See [`Aref`].
    Aref,
    /// See [`Text`].
    Text,
    /// See [`Node`].
    Node,
    /// See [`GdsBox`].
    Box,
}

impl Element {
    /// The element's discriminant.
    #[must_use]
    pub const fn kind(&self) -> ElementKind {
        match self {
            Element::Boundary(_) => ElementKind::Boundary,
            Element::Path(_) => ElementKind::Path,
            Element::Sref(_) => ElementKind::Sref,
            Element::Aref(_) => ElementKind::Aref,
            Element::Text(_) => ElementKind::Text,
            Element::Node(_) => ElementKind::Node,
            Element::Box(_) => ElementKind::Box,
        }
    }

    /// Attached properties.
    #[must_use]
    pub fn props(&self) -> &[Property] {
        match self {
            Element::Boundary(e) => &e.props,
            Element::Path(e) => &e.props,
            Element::Sref(e) => &e.props,
            Element::Aref(e) => &e.props,
            Element::Text(e) => &e.props,
            Element::Node(e) => &e.props,
            Element::Box(e) => &e.props,
        }
    }

    /// Mutable access to attached properties.
    pub fn props_mut(&mut self) -> &mut Vec<Property> {
        match self {
            Element::Boundary(e) => &mut e.props,
            Element::Path(e) => &mut e.props,
            Element::Sref(e) => &mut e.props,
            Element::Aref(e) => &mut e.props,
            Element::Text(e) => &mut e.props,
            Element::Node(e) => &mut e.props,
            Element::Box(e) => &mut e.props,
        }
    }

    /// The resolved reference target, for [`Sref`] and [`Aref`].
    #[must_use]
    pub const fn target(&self) -> Option<CellId> {
        match self {
            Element::Sref(e) => e.target,
            Element::Aref(e) => e.target,
            _ => None,
        }
    }
}

/// A point on a port.
///
/// A port's geometry: a position and an outward direction. Its physical profile
/// is the cross-section it names — it has no width/layer of its own. Its `domain` defaults from that cross-section and may be overridden
/// per port.
#[derive(Clone, PartialEq, Debug)]
pub struct Port {
    /// Port name.
    pub name: String,
    /// Position in database units.
    pub position: [i32; 2],
    /// The exact position in database units, before the grid snap, while the
    /// port is built off grid. `None` once the port is
    /// stored or is already on the grid, so a reader uses `position` itself.
    /// Not part of any encoding: a stored port's `position` is the truth.
    ///
    pub exact: Option<[f64; 2]>,
    /// Outward direction in degrees counter-clockwise.
    pub angle: f64,
    /// The cross-section this port sits on: a project factory,
    /// or the built-in layer + width profile for a foreign port.
    pub cross_section: Reference,
    /// The realized value behind a named reference. Built-ins are already
    /// self-contained. A factory name alone cannot identify a physical
    /// interface outside the process and revision that produced it.
    pub profile: Option<Box<crate::CrossSection>>,
    /// The physical domain the port carries: its cross-section's, unless set
    /// per port. Part of the content address.
    pub domain: crate::symbol_placement::PortDomain,
    /// Free-form port metadata (gdsfactory's `port.info`), e.g. a legacy
    /// `port_type` that is not a domain. Stored with the cell, not part of the
    /// content address.
    ///
    pub info: Info,
    /// Whether the port's profile is reflected as seen looking out of it: the **start** port of an extrusion whose profile is
    /// not symmetric about its core carries `true`, every other port `false` —
    /// gdsfactory's rule, with symmetry decided by gdsfactory's own predicate
    /// (the core's two edges mirror each other and the bands are closed under
    /// `(layer, lo, hi) -> (layer, -hi, -lo)`). A connection XORs it in
    /// (`connect_instance`), which is the term kfactory #1101 added.
    ///
    pub mirror: bool,
}

/// The `info` key a legacy `port_type` that is not a domain lives under.
pub const PORT_TYPE_INFO_KEY: &str = "port_type";

impl Port {
    /// Physical profile without consulting a factory registry or store.
    #[must_use]
    pub fn physical_profile(&self) -> Option<crate::CrossSection> {
        self.profile
            .as_deref()
            .cloned()
            .or_else(|| crate::builtin_profile(&self.cross_section))
    }

    /// gdsfactory's `port_type`, read through the domain:
    /// `info["port_type"]` when one is set, else the domain's name
    /// (`"optical"`, `"electrical"` or `"unspecified"`).
    ///
    #[must_use]
    pub fn port_type(&self) -> String {
        match self.info.get(PORT_TYPE_INFO_KEY) {
            Some(crate::info::InfoValue::String(value)) => value.clone(),
            _ => self.domain.name().to_owned(),
        }
    }

    /// Sets the port's physical domain. If the domain changes,
    /// any stored legacy `info["port_type"]` is cleared so `port_type()` does
    /// not report a stale kind from the previous domain.
    pub fn set_domain(&mut self, domain: crate::symbol_placement::PortDomain) {
        if self.domain != domain {
            self.domain = domain;
            self.info.remove(PORT_TYPE_INFO_KEY);
        }
    }

    /// Sets gdsfactory's `port_type`. `"optical"`,
    /// `"electrical"` and `"unspecified"` set the domain and clear any stored
    /// type; every other value is kept in `info["port_type"]`, and
    /// `vertical_*`/`edge_coupler` also make the port optical, `placement`
    /// unspecified. Any other value leaves the domain as it was (its
    /// cross-section's, normally).
    ///
    pub fn set_port_type(&mut self, value: &str) {
        use crate::symbol_placement::PortDomain;
        if let Some(domain) = PortDomain::parse(value) {
            self.domain = domain;
            self.info.remove(PORT_TYPE_INFO_KEY);
            return;
        }
        if let Some(domain) = PortDomain::from_port_type(value) {
            self.domain = domain;
        }
        self.info.insert(
            PORT_TYPE_INFO_KEY.to_owned(),
            crate::info::InfoValue::String(value.to_owned()),
        );
    }

    /// The position in database units: the exact one when it is known off
    /// grid, otherwise the snapped `position`.
    ///
    #[must_use]
    pub fn exact_position(&self) -> [f64; 2] {
        self.exact
            .unwrap_or([f64::from(self.position[0]), f64::from(self.position[1])])
    }
}

/// A structural cell.
#[derive(Clone, PartialEq, Debug)]
pub struct Cell {
    /// Stable id.
    pub id: CellId,
    /// Cell name.
    pub name: String,
    /// Twelve timestamps (modification then access), or zeros.
    pub timestamps: [i16; 12],
    /// Elements, in file order.
    pub elements: Vec<Element>,
    /// Ports, if the source recorded any.
    pub ports: Vec<Port>,
    /// Derived metadata: a component's `info` map.
    ///
    pub info: Info,
    /// Bounding box of this cell *including* its references, in database
    /// units. [`Bbox::EMPTY`] for a cell with no geometry.
    pub bbox: Bbox,
}

impl Cell {
    /// Number of elements of the given kind.
    #[must_use]
    pub fn count(&self, kind: ElementKind) -> usize {
        self.elements.iter().filter(|e| e.kind() == kind).count()
    }

    /// The `(layer, datatype)` keys used by this cell's boundaries and paths.
    #[must_use]
    pub fn layers(&self) -> BTreeSet<LayerKey> {
        self.elements
            .iter()
            .filter_map(|element| match element {
                Element::Boundary(boundary) => Some(boundary.layer_key()),
                Element::Path(path) => Some(path.layer_key()),
                _ => None,
            })
            .collect()
    }

    /// Whether this cell has a boundary or path on the given layer.
    #[must_use]
    pub fn uses_layer(&self, layer: i16, datatype: i16) -> bool {
        let key = LayerKey::new(layer, datatype);
        self.elements.iter().any(|element| match element {
            Element::Boundary(boundary) => boundary.layer_key() == key,
            Element::Path(path) => path.layer_key() == key,
            _ => false,
        })
    }
}

/// A parsed GDSII library: the root of the model.
#[derive(Clone, PartialEq, Debug)]
pub struct Library {
    /// Stream version.
    pub version: i16,
    /// Library name.
    pub name: String,
    /// Twelve timestamps.
    pub timestamps: [i16; 12],
    /// Database units.
    pub units: Units,
    /// Referenced library names, if recorded.
    pub reflibs: Option<String>,
    /// Font file names, if recorded.
    pub fonts: Option<String>,
    /// Attribute table name, if recorded.
    pub attrtable: Option<String>,
    /// Generations to keep, if recorded.
    pub generations: Option<i16>,
    cells: Vec<Cell>,
    by_name: HashMap<String, CellId>,
    tops: Vec<CellId>,
}

impl Library {
    /// All cells, indexed by [`CellId::index`].
    #[must_use]
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Mutable access to all cells.
    pub fn cells_mut(&mut self) -> &mut [Cell] {
        &mut self.cells
    }

    /// Looks up a cell by id.
    #[must_use]
    pub fn cell(&self, id: CellId) -> &Cell {
        &self.cells[id.index()]
    }

    /// Looks up a cell by name.
    #[must_use]
    pub fn cell_by_name(&self, name: &str) -> Option<&Cell> {
        self.by_name.get(name).map(|id| self.cell(*id))
    }

    /// Cells that no other cell references, in file order.
    #[must_use]
    pub fn tops(&self) -> &[CellId] {
        &self.tops
    }

    /// The union of all cell bounding boxes.
    #[must_use]
    pub fn bbox(&self) -> Bbox {
        self.cells
            .iter()
            .fold(Bbox::EMPTY, |acc, cell| acc.union(cell.bbox))
    }

    /// Allows the ingest step to assemble the library.
    pub(crate) fn from_parts(parts: LibraryParts) -> Self {
        Library {
            version: parts.version,
            name: parts.name,
            timestamps: parts.timestamps,
            units: parts.units,
            reflibs: parts.reflibs,
            fonts: parts.fonts,
            attrtable: parts.attrtable,
            generations: parts.generations,
            cells: parts.cells,
            by_name: parts.by_name,
            tops: parts.tops,
        }
    }

    /// Assembles a library from cells that already carry resolved reference
    /// targets and bounding boxes, for example when loading from a store.
    ///
    /// Cell ids must be consistent arena indices.
    ///
    /// # Errors
    ///
    /// Returns [`IngestError::DuplicateCell`] if two cells share a name.
    pub fn from_cells(
        name: String,
        version: i16,
        timestamps: [i16; 12],
        units: Units,
        cells: Vec<Cell>,
    ) -> Result<Library, IngestError> {
        let mut by_name: HashMap<String, CellId> = HashMap::with_capacity(cells.len());
        for cell in &cells {
            if by_name.insert(cell.name.clone(), cell.id).is_some() {
                return Err(IngestError::DuplicateCell(cell.name.clone()));
            }
        }
        let mut referenced = vec![false; cells.len()];
        for cell in &cells {
            for element in &cell.elements {
                if let Some(target) = element.target() {
                    if let Some(slot) = referenced.get_mut(target.index()) {
                        *slot = true;
                    }
                }
            }
        }
        let tops = cells
            .iter()
            .filter(|cell| !referenced[cell.id.index()])
            .map(|cell| cell.id)
            .collect();
        Ok(Library {
            version,
            name,
            timestamps,
            units,
            reflibs: None,
            fonts: None,
            attrtable: None,
            generations: None,
            cells,
            by_name,
            tops,
        })
    }
}

/// Construction input for [`Library`].
pub(crate) struct LibraryParts {
    pub version: i16,
    pub name: String,
    pub timestamps: [i16; 12],
    pub units: Units,
    pub reflibs: Option<String>,
    pub fonts: Option<String>,
    pub attrtable: Option<String>,
    pub generations: Option<i16>,
    pub cells: Vec<Cell>,
    pub by_name: HashMap<String, CellId>,
    pub tops: Vec<CellId>,
}
