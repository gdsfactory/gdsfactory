//! The `gdsfactory10` SDK.
//!
//! The ergonomic, user-facing layer over the store. A [`Project`] wraps the
//! on-disk store; [`Session`] reads a consistent snapshot and [`Transaction`]
//! mutates all-or-nothing. Callers never touch the substrate directly.
//!
//! ```no_run
//! use gdsf_sdk::Project;
//!
//! let project = Project::open("chip.gdsf")?;
//! let bytes = std::fs::read("layout.gds").expect("read layout.gds");
//! project.import_gds(&bytes)?;
//!
//! let session = project.session()?;
//! for name in session.names()? {
//!     println!("{name}");
//! }
//! # Ok::<(), gdsf_sdk::SdkError>(())
//! ```

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gdsf_db::{DbError, InsertPolicy, Store};
use gdsf_types::{
    builtin_materializer, builtin_profile, call_key, cell_name, definition_id, extrude,
    parse_cell_name, to_gds, unify_route_profile, Artifact, ArtifactDeps, Bbox, Cell, CellId,
    CellKey, CheckKind, CheckRecord, CodeHash, ContextId, ContextRecord, CrossSection,
    CrossSectionRealization, DefinitionId, DefinitionKind, DefinitionMeta, FactoryRecord,
    FileInput, GdsWriteOptions, Interface, Library, Materializer, Module, ParamType, ParamValue,
    Params, Payload, ProcessKind, Provenance, Reference, Revisions, Sref, Terminal, Transform,
    Units,
};

pub use gdsf_db::{self, SpatialIndex, StoredCell};
pub use gdsf_fonts;
pub use gdsf_kernel;
pub use gdsf_picyml;
pub use gdsf_project;
pub use gdsf_qr;
pub use gdsf_render;
pub use gdsf_scan;
pub use gdsf_scene;
pub use gdsf_schematic_adapters;
pub use gdsf_types::{self, Element, ElementKind, Port};
pub use gdsf_units;

pub mod boolean;
pub mod code;
pub mod compare;
mod component;
pub mod fill;
pub mod klayout_sync;
mod materialization;
mod placement;
pub mod process;
mod selection;
use gdsf_types::NameBinding;
pub use selection::{FactoryScope, LiveNames};
#[cfg(not(target_arch = "wasm32"))]
pub mod python;
pub use materialization::{EndpointFrame, RouteMaterializationRequest};
pub mod text;
pub use component::{
    cell_has_off_grid_srefs, Bound, CircuitReport, Component, ComponentError, ConnectIntent,
    ConnectKind, ConnectOptions, Hull, HullCache, InstanceId, InstanceSummary,
    InstanceSummaryCache, Remote,
};
pub use placement::{is_on_grid, kfactory_mirror, on_grid, Placement};

/// Errors from the SDK.
#[derive(Debug, thiserror::Error)]
pub enum SdkError {
    /// An imported walk could not be resolved to filled polygons.
    #[error("polygon: {0}")]
    Polygon(String),
    /// A routing graph violates its net, geometry or materializer contract.
    #[error("routing: {0}")]
    Routing(String),
    /// The store reported an error.
    #[error(transparent)]
    Db(#[from] DbError),
    /// A component operation named an instance it does not hold.
    #[error(transparent)]
    Component(#[from] ComponentError),
    /// Ingesting a GDS file failed.
    #[error(transparent)]
    Ingest(#[from] gdsf_types::IngestError),
    /// Writing the model back out as GDS failed.
    #[error(transparent)]
    Export(#[from] gdsf_types::GdsWriteError),
    /// Reading an OASIS file failed.
    #[error(transparent)]
    OasisIngest(#[from] gdsf_types::OasisReadError),
    /// Writing the model back out as OASIS failed.
    #[error(transparent)]
    OasisExport(#[from] gdsf_types::OasisWriteError),
    /// Reading a font or rendering text failed.
    #[error("font: {0}")]
    Font(#[from] gdsf_fonts::Error),
    /// A length was not finite or did not fit the grid.
    #[error(transparent)]
    Unit(#[from] gdsf_types::UnitError),
    /// A named cell was not found.
    #[error("cell {0:?} not found")]
    NotFound(String),
    /// Composing a layout needs a realized cell the store does not hold.
    #[error("instance {0:?} has no realization")]
    Unrealized(String),
    /// A definition the store does not hold was named.
    #[error("definition {0:?} not found")]
    DefinitionNotFound(DefinitionId),
    /// An artifact's `<factory>$<key>` cell was written or removed by name:
    /// artifacts are published by a build and removed by `forget_artifact` or
    /// `cleanup`.
    ///
    #[error(
        "cell {0:?} is an artifact's cell: publish it from a build, remove it with forget_artifact"
    )]
    ReservedCellName(String),
    /// A result places or consumes an artifact that neither its build nor the
    /// store holds: typically one built against another store, such as a
    /// default argument evaluated before the store was opened.
    #[error(
        "{0} is neither in this store nor in the running build: removed by a cleanup since it was looked up (call again), built against another store (open the store before importing the project), or a cell only named like one"
    )]
    ForeignReference(String),
    /// A plain cell a published result places was to be overwritten by name.
    #[error(
        "cell {0:?} is placed by a published result and cannot be replaced; store the new version under another name (content-addressed)"
    )]
    PlacedCell(String),
    /// A GDS file was to be imported into a store holding cells in other
    /// units: its coordinates would be read at the wrong scale.
    #[error("{0}")]
    UnitsMismatch(String),
    /// Cleanup found a build running on the store.
    #[error("a build is running on this store; clean up when it has finished")]
    Busy,
}

/// Refuses an **artifact** cell name: one shaped by [`cell_name`] as
/// `<factory>$<key>` is written by publishing a build, so a bare cell write
/// must not create one.
///
fn reject_reserved(name: &str) -> Result<(), SdkError> {
    if parse_cell_name(name).is_some() {
        return Err(SdkError::ReservedCellName(name.to_owned()));
    }
    Ok(())
}

/// A store inconsistency [`Session::verify`] found.
///
/// Artifacts are immutable and validity is decided per caller, so the store's own invariants are **structural**: every row another
/// row names exists, and every artifact is filed where its provenance says.
///
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Invariant {
    /// An artifact names a factory the store does not hold.
    #[error("artifact {key:?} names factory {factory:?}, which the store does not hold")]
    ArtifactWithoutFactory { factory: DefinitionId, key: CellKey },
    /// An artifact names a revision the store does not hold.
    #[error("artifact {key:?} names revision {revision:?} of {factory:?}, which the store does not hold")]
    ArtifactWithoutRevision {
        factory: DefinitionId,
        revision: CodeHash,
        key: CellKey,
    },
    /// An artifact is filed under a key that is not its id.
    #[error("artifact filed under {key:?} has id {id:?}")]
    MisfiledArtifact { key: CellKey, id: CellKey },
    /// A cell artifact whose cell is gone.
    #[error("cell artifact {key:?} of {factory:?} has no cell")]
    ArtifactWithoutCell { factory: DefinitionId, key: CellKey },
    /// An artifact consumed an artifact the store does not hold.
    #[error("artifact {key:?} consumed {consumed:?}, which the store does not hold")]
    DanglingConsumed { key: CellKey, consumed: CellKey },
    /// An artifact's recorded inputs miss its own revision or one of its
    /// consumed artifacts' inputs, so validation would accept it too often.
    #[error("artifact {key:?} does not record input {input:?}")]
    IncompleteInputs {
        key: CellKey,
        input: (DefinitionId, CodeHash),
    },
    /// A call lists a candidate the store does not hold, or one that answers a
    /// different call.
    #[error("call {call:?} of {factory:?} lists {candidate:?}, which does not answer it")]
    StrayCandidate {
        factory: DefinitionId,
        call: CellKey,
        candidate: CellKey,
    },
    /// An artifact no call lists: no lookup can find it.
    #[error("artifact {key:?} of {factory:?} is not a candidate of its call")]
    UnlistedArtifact { factory: DefinitionId, key: CellKey },
    /// A `<factory>$<key>` cell with no artifact: an orphan.
    #[error("cell {cell:?} has no artifact")]
    CellWithoutArtifact { cell: String },
    /// A cell references a cell the store does not hold: the composed layout
    /// draws incomplete, and nothing else notices (`library` leaves the target
    /// unset).
    #[error("cell {cell:?} references unknown {reference:?}")]
    DanglingReference { cell: String, reference: String },
}

/// How a net's route is materialized when a layout is composed.
///
#[derive(Clone, PartialEq, Debug)]
pub enum RouteMaterialization {
    /// One cell that **is** the whole route: the composed cell references it
    /// once.
    Cell(String),
    /// The route's own cells, placed **in the host** at these placements — the
    /// way gdsfactory materializes a route, flat, so a caller counting the
    /// composed cell's instances counts every bend and straight.
    Placed(Vec<(String, gdsf_types::Placement)>),
}

/// The revisions a handle resolves against: a stored
/// artifact is current when every input it recorded is the fingerprint this
/// names for its factory.
///
/// A Python process names what it **declared** and nothing else, so an input
/// it does not know makes a candidate invalid. A host names what its scan
/// found and falls back to each factory's latest registered revision for the
/// rest. The default names nothing and falls back: "current" is "latest".
///
#[derive(Clone, Debug, PartialEq)]
pub struct Current {
    /// When supplied, replay short factory names against this host's namespace.
    pub factory_scope: Option<FactoryScope>,
    /// The fingerprints the caller knows, by factory. Shared behind `Arc` so a
    /// per-call session clone copies handles; mutation copies on write.
    pub revisions: std::sync::Arc<Revisions>,
    /// Whether a factory missing from `revisions` resolves to its latest
    /// registered revision, rather than to none.
    pub fallback_to_latest: bool,
    /// Declarations the caller holds, consulted before the store's revision
    /// rows: a declaration not yet written (it rides along with the next
    /// publish) still canonicalizes its calls. Shared behind `Arc` like
    /// `revisions`.
    pub schemas: std::sync::Arc<BTreeMap<DefinitionId, DefinitionMeta>>,
    /// The process the caller resolves names in: the implicit
    /// argument every call it makes carries. `ContextId(0)` means none.
    pub context: ContextId,
}

impl Default for Current {
    fn default() -> Self {
        Current {
            factory_scope: None,
            revisions: std::sync::Arc::new(Revisions::new()),
            fallback_to_latest: true,
            schemas: std::sync::Arc::new(BTreeMap::new()),
            context: ContextId(0),
        }
    }
}

impl Current {
    /// Exactly `revisions`, with no fallback: what a Python process declared.
    #[must_use]
    pub fn declared(mut revisions: Revisions) -> Self {
        // The built-in decoder is always present, even in a strict
        // session with no Python declaration for the imported structures.
        let (decoder, revision) = component::import::decoder();
        revisions.insert(decoder, revision);
        Current {
            factory_scope: None,
            revisions: std::sync::Arc::new(revisions),
            fallback_to_latest: false,
            schemas: std::sync::Arc::new(BTreeMap::new()),
            context: ContextId(0),
        }
    }

    /// `revisions` over every factory's latest revision: what a scan saw.
    #[must_use]
    pub fn over_latest(revisions: Revisions) -> Self {
        Current {
            factory_scope: None,
            revisions: std::sync::Arc::new(revisions),
            fallback_to_latest: true,
            schemas: std::sync::Arc::new(BTreeMap::new()),
            context: ContextId(0),
        }
    }

    /// The same, resolving in `context`.
    ///
    #[must_use]
    pub fn with_context(mut self, context: ContextId) -> Self {
        self.context = context;
        self
    }
}

/// Whether `name` has the shape of a content-addressed plain cell,
/// `<name>@<16 hex digits>` (a route cell). Only a cell whose content also
/// hashes to that address ([`is_content_addressed_cell`]) is one.
#[must_use]
pub fn is_content_addressed(name: &str) -> bool {
    name.rsplit_once('@').is_some_and(|(_, hash)| {
        hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
    })
}

/// Physical address: excludes incidental port info and producer history.
#[must_use]
pub fn content_address(cell: &Cell) -> u64 {
    gdsf_types::definition::fnv1a(&canonical(cell, false))
}

// Anonymous components are observable factory arguments too. Sharing their
// storage by physical address would let the first caller supply later metadata.
fn stored_address(cell: &Cell) -> u64 {
    gdsf_types::definition::fnv1a(&canonical(cell, true))
}

/// The content-addressed name of `cell`, `<name>@<content address>`: never
/// replaced, since another content would have another name.
#[must_use]
pub fn content_addressed_name(cell: &Cell) -> String {
    format!("{}@{:016x}", cell.name, stored_address(cell))
}

/// Whether the cell stored as `name` is content-addressed: immutable, and
/// kept only while something kept places it.
/// A user's cell that merely has the name's shape is not.
#[must_use]
pub fn is_content_addressed_cell(name: &str, cell: &Cell) -> bool {
    name.rsplit_once('@').is_some_and(|(_, hash)| {
        is_content_addressed(name) && u64::from_str_radix(hash, 16) == Ok(stored_address(cell))
    })
}

/// Whether two cells hold the same content as the store encodes it (which
/// groups elements by kind): elements and ports, with the name, timestamps,
/// bounding box and resolved reference targets (a library index) ignored.
fn same_content(a: &Cell, b: &Cell) -> bool {
    canonical(a, true) == canonical(b, true)
}

/// A cell's content as [`same_content`] compares it.
fn canonical(cell: &Cell, with_metadata: bool) -> Vec<u8> {
    let mut cell = cell.clone();
    cell.name = String::new();
    cell.timestamps = [0; 12];
    cell.bbox = Bbox::EMPTY;
    cell.id = CellId::new(0);
    // `-0.0` is `0.0` (a GDS round trip writes it as `+0.0`).
    fn zero(value: &mut f64) {
        if *value == 0.0 {
            *value = 0.0;
        }
    }
    for element in &mut cell.elements {
        let strans = match element {
            Element::Sref(sref) => {
                sref.target = None;
                if let Some(exact) = &mut sref.exact {
                    zero(&mut exact[0]);
                    zero(&mut exact[1]);
                }
                sref.strans.as_mut()
            }
            Element::Aref(aref) => {
                aref.target = None;
                aref.strans.as_mut()
            }
            _ => None,
        };
        if let Some(strans) = strans {
            zero(&mut strans.angle);
            zero(&mut strans.mag);
        }
    }
    for port in &mut cell.ports {
        zero(&mut port.angle);
    }
    gdsf_db::encode_cell_with(&cell, with_metadata)
}

/// The cell names a cell places.
fn placed_names(cell: &Cell) -> impl Iterator<Item = &String> {
    cell.elements.iter().filter_map(|element| match element {
        Element::Sref(sref) => Some(&sref.sname),
        Element::Aref(aref) => Some(&aref.sname),
        _ => None,
    })
}

/// One staged result of a [`Build`]: an artifact not yet published, with the
/// cell a cell artifact holds (named `<factory>$<id>`).
#[derive(Clone, Debug)]
pub struct Staged {
    /// The artifact's id.
    pub id: CellKey,
    /// The artifact.
    pub artifact: Artifact,
    /// A cell artifact's cell, under its final name.
    pub cell: Option<Cell>,
}

/// A build's unpublished output: every artifact staged under
/// one top-level factory call, children first, published in one write
/// transaction by [`Project::publish`]. Lookups through the build see its
/// staged artifacts before the store, so a process reads its own writes.
///
/// It is the build's own output, dropped when the build ends, never a cache of
/// store state.
///
#[derive(Clone, Debug, Default)]
pub struct Build {
    staged: Vec<Staged>,
    by_id: std::collections::HashMap<CellKey, usize>,
    by_call: std::collections::HashMap<(DefinitionId, CellKey), Vec<usize>>,
    revisions: BTreeMap<(DefinitionId, CodeHash), DefinitionMeta>,
    /// Bare (undeclared) cells this build's staged components place, by content
    /// address, so a reference to one resolves in this build without a store
    /// entry.
    ///
    plain: BTreeMap<String, Cell>,
}

impl Build {
    /// An empty build.
    #[must_use]
    pub fn new() -> Self {
        Build::default()
    }

    /// Remembers a bare (undeclared) cell, so a reference to it resolves in
    /// this build.
    pub fn remember_plain(&mut self, name: String, cell: Cell) {
        self.plain.entry(name).or_insert(cell);
    }

    /// Remembers a bare (undeclared) cell without cloning one already held.
    pub fn remember_plain_ref(&mut self, name: &str, cell: &Cell) {
        if !self.plain.contains_key(name) {
            self.plain.insert(name.to_owned(), cell.clone());
        }
    }

    /// A bare (undeclared) cell this build remembers.
    #[must_use]
    pub fn plain(&self, name: &str) -> Option<&Cell> {
        self.plain.get(name)
    }

    /// Whether nothing is staged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.staged.is_empty()
    }

    /// The staged artifacts, children first.
    #[must_use]
    pub fn staged(&self) -> &[Staged] {
        &self.staged
    }

    /// This build without the artifacts `ids` names (the revisions they
    /// name stay, harmlessly): to publish what remains when some part was
    /// refused.
    #[must_use]
    pub fn without(&self, ids: &BTreeSet<CellKey>) -> Build {
        let mut out = Build {
            revisions: self.revisions.clone(),
            ..Build::default()
        };
        for staged in &self.staged {
            if ids.contains(&staged.id) {
                continue;
            }
            let index = out.staged.len();
            out.by_id.insert(staged.id, index);
            out.by_call
                .entry((staged.artifact.factory, staged.artifact.call_key()))
                .or_default()
                .push(index);
            out.staged.push(staged.clone());
        }
        out
    }

    /// A staged artifact by id.
    #[must_use]
    pub fn get(&self, id: CellKey) -> Option<&Staged> {
        self.by_id.get(&id).map(|&index| &self.staged[index])
    }

    fn candidates(&self, factory: DefinitionId, call: CellKey) -> impl Iterator<Item = &Staged> {
        self.by_call
            .get(&(factory, call))
            .into_iter()
            .flat_map(|indices| indices.iter().rev())
            .map(|&index| &self.staged[index])
    }

    fn push(&mut self, meta: &DefinitionMeta, staged: Staged) {
        self.revisions
            .entry((meta.id, meta.code_hash))
            .or_insert_with(|| meta.clone());
        if self.by_id.contains_key(&staged.id) {
            return;
        }
        let index = self.staged.len();
        self.by_id.insert(staged.id, index);
        self.by_call
            .entry((staged.artifact.factory, staged.artifact.call_key()))
            .or_default()
            .push(index);
        self.staged.push(staged);
    }
}

/// A call's resolution: the artifact that answers it and, for a cell
/// artifact, its cell.
#[derive(Clone, Debug)]
pub struct Hit {
    /// The artifact's id.
    pub id: CellKey,
    /// The artifact.
    pub artifact: Artifact,
    /// A cell artifact's cell.
    pub cell: Option<Cell>,
}

/// The recorded circuit of a [`HeadHit`].
#[derive(Clone, Debug)]
pub enum HitCircuit {
    /// The encoded circuit field of a store artifact, decoded when adopted.
    Encoded(Vec<u8>),
    /// The circuit of an artifact already in memory (a staged one).
    Decoded(Option<gdsf_types::RecordedCircuit>),
}

/// A lookup hit whose artifact was decoded without its recorded circuit, so
/// a caller that does not need the circuit (or adopts it lazily) skips the
/// decode. `artifact.circuit` is always `None`; the circuit is in `circuit`.
#[derive(Clone, Debug)]
pub struct HeadHit {
    /// The artifact's id.
    pub id: CellKey,
    /// The artifact without its recorded circuit.
    pub artifact: Artifact,
    /// The recorded circuit, still encoded from the store or decoded from a
    /// staged artifact.
    pub circuit: HitCircuit,
    /// A cell artifact's cell.
    pub cell: Option<Cell>,
}

/// What a factory produced, handed to [`Session::stage`].
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum Output {
    /// A cell; it is stored under `<factory>$<id>`.
    Cell(Cell),
    /// A cell with the circuit it recorded:
    /// the circuit is stored with the artifact, so a store read projects it
    /// without re-running the factory.
    Realized(Cell, gdsf_types::RecordedCircuit),
    /// A cross-section profile.
    CrossSection(CrossSection),
    /// A routing materializer config.
    Materializer(Materializer),
    /// Opaque analysis data; the owner validates its version and content identity.
    Simulation { format: String, bytes: Vec<u8> },
}

/// What [`Project::cleanup`] removed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cleanup {
    /// Artifacts removed, with their cells.
    pub artifacts: usize,
    /// Content-addressed plain cells (route cells) nothing kept places.
    pub cells: usize,
    /// Revisions removed: neither latest nor named by a kept artifact.
    pub revisions: usize,
}

/// A layout project backed by a single on-disk store.
pub struct Project {
    store: Store,
    current: std::sync::RwLock<std::sync::Arc<Current>>,
    /// The store's lock file, `<store>/gdsf.lock`: builds share it, cleanup
    /// takes it alone. `None` for a store with no directory (in memory).
    lock: Option<std::path::PathBuf>,
    /// The open lock file the running builds share, kept across builds so a
    /// build does not reopen and close it every time.
    lock_state: std::sync::Arc<std::sync::Mutex<LockState>>,
}

#[derive(Debug, Default)]
struct LockState {
    file: Option<std::fs::File>,
    holders: usize,
}

/// A running build's share of the store's lock: while any is held, cleanup
/// refuses. Dropping it releases it.
#[derive(Debug)]
pub struct BuildLock {
    state: Option<std::sync::Arc<std::sync::Mutex<LockState>>>,
}

impl Drop for BuildLock {
    fn drop(&mut self) {
        let Some(state) = &self.state else {
            return;
        };
        let mut state = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.holders -= 1;
        if state.holders != 0 {
            return;
        }
        if let Some(file) = &state.file {
            // The descriptor stays open for the next build; releasing the
            // lock lets a waiting cleanup run between builds.
            let _ = file.unlock();
        }
    }
}

impl Project {
    /// Opens (creating if needed) the project at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SdkError> {
        let init = gdsf_db::StoreInit::default();
        Self::open_with(path, &init)
    }

    /// [`Project::open`], seeding a fresh store with `init` in its creating
    /// transaction. An existing, compatible store ignores `init`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be opened.
    pub fn open_with(
        path: impl AsRef<Path>,
        init: &gdsf_db::StoreInit<'_>,
    ) -> Result<Self, SdkError> {
        let mut project = Project::with_store(Store::open_with(path.as_ref(), init)?);
        // A browser has no file locks; its store is in memory anyway.
        project.lock = (!cfg!(target_family = "wasm")).then(|| path.as_ref().join("gdsf.lock"));
        Ok(project)
    }

    /// Opens an in-memory project. This is the web default and a convenient test backend;
    /// no file is touched.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be opened.
    pub fn open_memory() -> Result<Self, SdkError> {
        Ok(Project::with_store(Store::open_memory()?))
    }

    fn with_store(store: Store) -> Self {
        Project {
            store,
            current: std::sync::RwLock::new(std::sync::Arc::new(Current::default())),
            lock: None,
            lock_state: Default::default(),
        }
    }

    fn open_lock_file(path: &std::path::Path) -> Result<Option<std::fs::File>, SdkError> {
        // A store directory this process cannot write gets no lock: its
        // builds can only be hits, which write nothing.
        match std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
        {
            Ok(file) => Ok(Some(file)),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
                ) =>
            {
                // An existing lock file another user created still locks
                // when opened read-only.
                Ok(std::fs::File::open(path).ok())
            }
            Err(error) => Err(SdkError::Db(DbError::from(error))),
        }
    }

    fn lock_file(&self) -> Result<Option<std::fs::File>, SdkError> {
        let Some(path) = &self.lock else {
            return Ok(None);
        };
        Self::open_lock_file(path)
    }

    /// Takes a running build's shared lock on the store, waiting while a
    /// cleanup holds it. Hold it from a build's first lookup until it has published.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the lock file cannot be opened or locked.
    pub fn build_lock(&self) -> Result<BuildLock, SdkError> {
        let Some(path) = &self.lock else {
            return Ok(BuildLock { state: None });
        };
        let mut state = self
            .lock_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.holders == 0 {
            if state.file.is_none() {
                state.file = Self::open_lock_file(path)?;
            }
            if let Some(file) = &state.file {
                file.lock_shared()
                    .map_err(|error| SdkError::Db(DbError::from(error)))?;
            }
        }
        state.holders += 1;
        Ok(BuildLock {
            state: Some(std::sync::Arc::clone(&self.lock_state)),
        })
    }

    /// Sets the revisions every later session resolves against.
    pub fn set_current(&self, current: Current) {
        *self
            .current
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = std::sync::Arc::new(current);
    }

    /// Changes the revisions every later session resolves against in place
    /// (copying them only while an earlier session still holds them).
    pub fn update_current(&self, change: impl FnOnce(&mut Current)) {
        let mut current = self
            .current
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        change(std::sync::Arc::make_mut(&mut current));
    }

    /// The revisions sessions resolve against.
    #[must_use]
    pub fn current(&self) -> std::sync::Arc<Current> {
        self.current
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Publishes a build in **one** write transaction,
    /// returning how many artifacts were new. A build with nothing staged
    /// opens no transaction, and one that adds nothing commits nothing.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn publish(&self, build: &Build) -> Result<usize, SdkError> {
        if build.is_empty() {
            return Ok(0);
        }
        let mut txn = self.transaction()?;
        let new = txn.publish(build)?;
        txn.commit()?;
        Ok(new)
    }

    /// Registers factory revisions in one transaction, writing only what is
    /// new. Returns how many changed the store.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn register(&self, metas: &[DefinitionMeta]) -> Result<usize, SdkError> {
        // Read first, so an unchanged declaration takes no write lock.
        let session = self.session()?;
        let mut changed = Vec::new();
        for meta in metas {
            let record = session.inner.factory(meta.id)?;
            let current = record.is_some_and(|record| {
                record.latest == meta.code_hash
                    && record.name == meta.name
                    && record.kind == meta.kind
            });
            if !current || session.inner.revision(meta.id, meta.code_hash)?.is_none() {
                changed.push(meta);
            }
        }
        drop(session);
        if changed.is_empty() {
            return Ok(0);
        }
        let mut txn = self.transaction()?;
        let mut count = 0;
        for meta in changed {
            if txn.register(meta)? {
                count += 1;
            }
        }
        txn.commit()?;
        Ok(count)
    }

    /// Records the library units, in one transaction, when a store has none yet: the grid comes from the project's declaration here, so
    /// the SDK and every host read the same grid without a store-format change.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn set_units(&self, units: Units) -> Result<(), SdkError> {
        let mut txn = self.transaction()?;
        txn.set_units(units)?;
        txn.commit()
    }

    /// Removes what no retained root reaches: the roots are
    /// every artifact current for the factories' **latest** revisions, plus
    /// `keep`; everything they consumed, transitively, is kept. Revisions that
    /// are neither latest nor named by a kept artifact go too. Imported cells
    /// are not artifacts and are kept.
    ///
    /// It decides inside the write transaction that deletes, so it is sound
    /// against any concurrent commit; it also takes the build lock
    /// exclusively (else [`SdkError::Busy`]), so no build that looked up an
    /// artifact this removes has its publish refused.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cleanup(&self, keep: &[CellKey]) -> Result<Cleanup, SdkError> {
        // Alone: no build may be between its lookups and its publish.
        let exclusive = self.lock_file()?;
        if let Some(file) = &exclusive {
            match file.try_lock() {
                Ok(()) => {}
                Err(std::fs::TryLockError::WouldBlock) => return Err(SdkError::Busy),
                Err(std::fs::TryLockError::Error(error)) => {
                    return Err(SdkError::Db(DbError::from(error)))
                }
            }
        }
        // Decided inside the transaction that deletes: no commit lands between
        // what is kept and what goes, whether or not its writer took the lock.
        let mut txn = self.transaction()?;
        let session = &txn.inner;
        let current = Current::default();
        let resolver = Resolver {
            reads: session,
            current: &current,
        };
        let artifacts: BTreeMap<CellKey, Artifact> = session.artifacts()?.into_iter().collect();
        let mut stack: Vec<CellKey> = keep.to_vec();
        for (id, artifact) in &artifacts {
            if resolver.is_current(artifact)? {
                stack.push(*id);
            }
        }
        // A plain cell (an imported cell) is kept, so what it places is a root
        // too; a content-addressed one (a route cell) is kept only while
        // something kept places it (below).
        let names = session.names()?;
        let mut addressed: BTreeSet<String> = BTreeSet::new();
        for name in names.iter().filter(|name| is_content_addressed(name)) {
            if let Some(stored) = session.cell(name)? {
                if is_content_addressed_cell(name, &stored.cell) {
                    addressed.insert(name.clone());
                }
            }
        }
        let mut root_cells: Vec<String> = Vec::new();
        for name in &names {
            if parse_cell_name(name).is_some_and(|(_, key)| artifacts.contains_key(&key))
                || addressed.contains(name)
            {
                continue;
            }
            root_cells.push(name.clone());
            // Through the content-addressed cells it places (a route) to the
            // artifacts those place.
            let mut cells = vec![name.clone()];
            let mut walked = BTreeSet::new();
            while let Some(current) = cells.pop() {
                if !walked.insert(current.clone()) {
                    continue;
                }
                let Some(cell) = session.cell(&current)? else {
                    continue;
                };
                for target in placed_names(&cell.cell) {
                    if let Some((_, key)) = parse_cell_name(target) {
                        stack.push(key);
                    } else if addressed.contains(target) {
                        cells.push(target.clone());
                    }
                }
            }
        }
        let mut reached: BTreeSet<CellKey> = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !reached.insert(id) {
                continue;
            }
            if let Some(artifact) = artifacts.get(&id) {
                stack.extend(artifact.consumed.iter().copied());
            }
        }
        // The content-addressed cells to keep: those a kept artifact's cell or
        // a root cell places, through other content-addressed cells.
        let factory_names: BTreeMap<DefinitionId, String> = session
            .factories()?
            .into_iter()
            .map(|record| (record.id, record.name))
            .collect();
        let mut cell_stack: Vec<String> = root_cells;
        for id in &reached {
            if let Some(artifact) = artifacts.get(id) {
                if artifact.payload == Payload::Cell {
                    if let Some(name) = factory_names.get(&artifact.factory) {
                        cell_stack.push(cell_name(name, *id));
                    }
                }
            }
        }
        let mut kept_cells: BTreeSet<String> = BTreeSet::new();
        while let Some(name) = cell_stack.pop() {
            if !kept_cells.insert(name.clone()) {
                continue;
            }
            if let Some(cell) = session.cell(&name)? {
                for target in placed_names(&cell.cell) {
                    if addressed.contains(target) {
                        cell_stack.push(target.clone());
                    }
                }
            }
        }
        let stale_cells: Vec<String> = addressed
            .iter()
            .filter(|name| !kept_cells.contains(*name))
            .cloned()
            .collect();
        let mut named: BTreeSet<(DefinitionId, CodeHash)> = BTreeSet::new();
        for id in &reached {
            if let Some(artifact) = artifacts.get(id) {
                named.insert((artifact.factory, artifact.revision));
            }
        }
        let mut stale_revisions = Vec::new();
        for factory in session.factories()? {
            for meta in session.revisions(factory.id)? {
                if meta.code_hash != factory.latest && !named.contains(&(meta.id, meta.code_hash)) {
                    stale_revisions.push((meta.id, meta.code_hash));
                }
            }
        }
        let mut report = Cleanup::default();
        for id in artifacts.keys() {
            if !reached.contains(id) && txn.forget_artifact(*id)? {
                report.artifacts += 1;
            }
        }
        // A check record links the artifact it checked; one
        // whose artifact is not reachable (or is gone) goes too.
        let checks = txn.checks()?;
        for record in checks {
            if !reached.contains(&record.checked) {
                txn.inner
                    .delete_check(record.checked, record.kind, &record.input_hash)?;
            }
        }
        for name in stale_cells {
            if txn.inner.delete_cell(&name)? {
                report.cells += 1;
            }
        }
        for (factory, fingerprint) in stale_revisions {
            if txn.inner.delete_revision(factory, fingerprint)? {
                report.revisions += 1;
            }
        }
        txn.commit()?;
        Ok(report)
    }

    /// Writes a compacted copy of the store to `destination` (a new store
    /// directory), reclaiming the space freed pages hold: LMDB reuses them but
    /// never shrinks its file. The copy is a consistent snapshot; replace the
    /// store with it when no process has the store open.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the copy fails or the backend cannot
    /// compact (in memory).
    pub fn compact_to(&self, destination: impl AsRef<Path>) -> Result<(), SdkError> {
        Ok(self.store.compact_to(destination)?)
    }

    /// The store's revision: how many write transactions have committed
    /// changes to it, in any process.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be read.
    pub fn revision(&self) -> Result<u64, SdkError> {
        Ok(self.store.revision()?)
    }

    /// Empties the store and forgets the current revisions, so every later
    /// build re-runs: an environment change cannot be seen by a factory's
    /// fingerprint, so its stored results are invalid.
    /// The store is a derived cache, so this is a rebuild. The
    /// store stays open, so other processes' handles keep
    /// working.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be cleared.
    pub fn reset(&self) -> Result<(), SdkError> {
        self.store.clear()?;
        self.set_current(Current::default());
        Ok(())
    }

    /// Opens the project, regenerating the store first if it was written by an
    /// incompatible format. Regeneration deletes and recreates the store — it is
    /// ephemeral (see the no-backwards-compatibility convention) — and prints a
    /// warning. The returned `bool` is whether regeneration happened, so a
    /// caller can surface it.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] for any failure other than a format mismatch.
    pub fn open_or_regenerate(path: impl AsRef<Path>) -> Result<(Self, bool), SdkError> {
        let init = gdsf_db::StoreInit::default();
        Self::open_or_regenerate_with(path, &init)
    }

    /// [`Project::open_or_regenerate`], seeding a fresh or regenerated store
    /// with `init` in its creating transaction. An existing, compatible store
    /// ignores `init`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] for any failure other than a format mismatch.
    pub fn open_or_regenerate_with(
        path: impl AsRef<Path>,
        init: &gdsf_db::StoreInit<'_>,
    ) -> Result<(Self, bool), SdkError> {
        let path = path.as_ref();
        let (store, regenerated) = Store::open_or_reset_with(path, init)?;
        if regenerated {
            eprintln!(
                "warning: store at {} has an incompatible format; regenerating",
                path.display()
            );
        }
        let mut project = Project::with_store(store);
        project.lock = (!cfg!(target_family = "wasm")).then(|| path.join("gdsf.lock"));
        Ok((project, regenerated))
    }

    /// Begins a read session on a consistent snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if a snapshot cannot be started.
    pub fn session(&self) -> Result<Session<'_>, SdkError> {
        let inner = self.store.read()?;
        let mut current = self.current();
        if current.context == ContextId(0) {
            if let Some(id) = inner.selected_context()? {
                std::sync::Arc::make_mut(&mut current).context = ContextId(id);
            }
        }
        Ok(Session {
            inner,
            current,
            build: std::sync::Arc::new(Build::new()),
        })
    }

    /// Begins a read session that resolves against `current` instead of the
    /// project's: for a caller holding an older revision of one factory (a
    /// function object kept across a reload).
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if a snapshot cannot be started.
    pub fn session_with(&self, current: std::sync::Arc<Current>) -> Result<Session<'_>, SdkError> {
        Ok(Session {
            inner: self.store.read()?,
            current,
            build: std::sync::Arc::new(Build::new()),
        })
    }

    /// Like [`Project::session_with`], but the session also resolves the
    /// artifacts `build` has **staged but not published** before the store, so a
    /// compose inside a running build reads its own pending work.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if a snapshot cannot be started.
    pub fn session_with_build(
        &self,
        current: std::sync::Arc<Current>,
        build: std::sync::Arc<Build>,
    ) -> Result<Session<'_>, SdkError> {
        Ok(Session {
            inner: self.store.read()?,
            current,
            build,
        })
    }

    /// Begins a write transaction. Only one writer may be active at a time.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if a transaction cannot be started.
    pub fn transaction(&self) -> Result<Transaction<'_>, SdkError> {
        Ok(Transaction {
            inner: self.store.write()?,
            current: self.current(),
            known_revisions: BTreeSet::new(),
            known_factories: BTreeMap::new(),
        })
    }

    /// Ingests GDSII bytes and stores every cell, replacing any that exist,
    /// recording the library name and units. Returns the number of cells
    /// stored.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError`] if ingest or the commit fails.
    pub fn import_gds(&self, bytes: &[u8]) -> Result<usize, SdkError> {
        // OASIS streams are recognised by their magic bytes; everything else
        // is read as GDS.
        let mut library = if bytes.starts_with(gdsf_types::oasis::MAGIC) {
            gdsf_types::from_oasis(bytes)?
        } else {
            gdsf_types::ingest(bytes)?
        };
        for cell in library.cells_mut() {
            gdsf_types::boolean::resolve_import(cell).map_err(SdkError::Polygon)?;
        }
        let count = library.cells().len();
        let mut txn = self.transaction()?;
        // The file's units become the store's only when it holds no cells:
        // otherwise every stored coordinate would be read at another scale. A
        // store that never recorded units is on the default grid.
        let units = txn.inner.units()?.unwrap_or_default();
        if units != library.units && !txn.inner.names()?.is_empty() {
            return Err(SdkError::UnitsMismatch(format!(
                "the file's units ({} m per database unit) are not the store's ({} m); \
                 import it into its own store",
                library.units.db_in_meters, units.db_in_meters
            )));
        }
        // An import may not replace a cell a published result places, nor
        // an artifact's cell.
        for cell in library.cells() {
            if let Some((_, key)) = parse_cell_name(&cell.name) {
                // A name shaped like an artifact's is the store's to give.
                // An artifact's cell may be imported again only unchanged.
                let same = txn.inner.artifact(key)?.is_some()
                    && txn
                        .inner
                        .cell(&cell.name)?
                        .is_some_and(|stored| same_content(&stored.cell, cell));
                if !same {
                    return Err(SdkError::ReservedCellName(cell.name.clone()));
                }
                continue;
            }
            txn.reject_placed(&cell.name, Some(cell))?;
        }
        txn.inner.put_library(&library)?;
        txn.commit()?;
        Ok(count)
    }

    /// Serializes the whole stored library to a GDSII byte stream, with
    /// parameterized cell names and no project prefix.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be read, or
    /// [`SdkError::Export`] if the model cannot be written as GDS.
    ///
    pub fn export_gds(&self) -> Result<Vec<u8>, SdkError> {
        self.export_gds_named(None)
    }

    /// Like [`Project::export_gds`], prefixing each parameterized cell name with
    /// `project` — the `[project].name` from `pyproject.toml`.
    ///
    /// # Errors
    ///
    /// As [`Project::export_gds`].
    ///
    pub fn export_gds_named(&self, project: Option<&str>) -> Result<Vec<u8>, SdkError> {
        let session = self.session()?;
        let library = session.export_library()?;
        let options = session.gds_write_options(&library, project)?;
        Ok(gdsf_types::to_gds_with_options(&library, &options)?)
    }

    /// Serializes one stored cell and the cells it references to a GDSII byte
    /// stream, with `cell` as the only top cell and the cell metadata (info,
    /// kfactory ports) written, so a gdsfactory reader gets the ports back.
    ///
    /// This is [`Session::export_cell_gds_named`] on a fresh session. Cell
    /// names follow the parameterized spelling (with the
    /// `project` prefix), so a realization's name in the file may differ from
    /// its stored name; the file has exactly one top cell, which is `cell`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::NotFound`] when `cell` or a cell it references is
    /// not stored, [`SdkError::Db`] if the store cannot be read, or
    /// [`SdkError::Export`] if the model cannot be written as GDS.
    ///
    pub fn export_cell_gds(&self, cell: &str, project: Option<&str>) -> Result<Vec<u8>, SdkError> {
        self.session()?.export_cell_gds_named(cell, project)
    }

    /// Serializes the whole stored library to an OASIS byte stream, with
    /// parameterized cell names and no project prefix.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be read, or
    /// [`SdkError::Export`] if the model cannot be written as OASIS.
    ///
    pub fn export_oasis(&self) -> Result<Vec<u8>, SdkError> {
        self.export_oasis_named(None)
    }

    /// Like [`Project::export_oasis`], prefixing each parameterized cell name
    /// with `project` — the `[project].name` from `pyproject.toml`.
    ///
    /// # Errors
    ///
    /// As [`Project::export_oasis`].
    ///
    pub fn export_oasis_named(&self, project: Option<&str>) -> Result<Vec<u8>, SdkError> {
        let session = self.session()?;
        let library = session.export_library()?;
        let options = session.gds_write_options(&library, project)?;
        Ok(gdsf_types::to_oasis_with_options(&library, &options)?)
    }
}

/// A consistent, read-only view of a project.
pub struct Session<'env> {
    inner: gdsf_db::Session<'env>,
    current: std::sync::Arc<Current>,
    /// The build whose staged artifacts this session resolves **first**, before
    /// the store:
    /// a compose inside a running build reads what that build has staged but
    /// not published.
    /// Empty for an ordinary read.
    build: std::sync::Arc<Build>,
}

impl Session<'_> {
    /// All stored cell names, sorted.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn names(&self) -> Result<Vec<String>, SdkError> {
        Ok(self.inner.names()?)
    }

    /// Number of stored cells.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn cell_count(&self) -> Result<usize, SdkError> {
        Ok(self.inner.cell_count()?)
    }

    /// The stored version of a cell, if present.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn version(&self, name: &str) -> Result<Option<u64>, SdkError> {
        Ok(self.inner.version(name)?)
    }

    /// Reads a cell by name.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cell(&self, name: &str) -> Result<Option<Cell>, SdkError> {
        Ok(self.inner.cell(name)?.map(|stored| stored.cell))
    }

    /// Reads a cell by name, erroring if it is absent.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::NotFound`] if the cell is absent.
    pub fn require_cell(&self, name: &str) -> Result<Cell, SdkError> {
        self.cell(name)?
            .ok_or_else(|| SdkError::NotFound(name.to_owned()))
    }

    /// Reads a cell by name into a [`Component`], resolving each instance's
    /// child summary (ports and bounds) from the store. Unlike [`Component::from_cell`], the returned component's
    /// `instance_ports`/`instance_bbox` work through the store.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    ///
    pub fn component(&self, name: &str) -> Result<Option<Component>, SdkError> {
        let Some(cell) = self.cell(name)? else {
            return Ok(None);
        };
        let mut component = Component::from_cell(cell);
        component.set_units(self.units().unwrap_or_default());
        component.resolve_instances(|child| self.cell(child).ok().flatten());
        // The children's settings-bearing names come from the store too: a
        // reconstructed component keeps only their `<name>$<key>` cell names, and
        // two children of one factory at the same place would otherwise derive
        // one instance name (entry 19).
        component.resolve_display_names(|child| {
            gdsf_types::parse_cell_name(child)
                .and_then(|(_, key)| self.display_name(key).ok().flatten())
        });
        Ok(Some(component))
    }

    /// The whole project as a [`Library`].
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn library(&self) -> Result<Library, SdkError> {
        Ok(self.inner.library()?)
    }

    /// The GDS write options a parameterized export needs:
    /// each stored realization's canonical settings, the declared parameter
    /// order from its factory's schema, and the project prefix. A cell with no
    /// parseable `<factory>$<key>` name or no artifact is left out, so the
    /// writer keeps its name.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the store cannot be read.
    ///
    pub fn gds_write_options(
        &self,
        library: &Library,
        project: Option<&str>,
    ) -> Result<GdsWriteOptions, SdkError> {
        let mut settings = BTreeMap::new();
        let mut param_order = BTreeMap::new();
        for cell in library.cells() {
            let Some((factory, key)) = parse_cell_name(&cell.name) else {
                continue;
            };
            let Some(artifact) = self.artifact(key)? else {
                continue;
            };
            settings.insert(cell.name.clone(), artifact.params.clone());
            if let Some(meta) = self.definition(definition_id(factory))? {
                param_order.insert(
                    cell.name.clone(),
                    meta.params.iter().map(|param| param.name.clone()).collect(),
                );
            }
        }
        Ok(GdsWriteOptions {
            settings,
            param_order,
            project: project.map(str::to_owned),
            ..GdsWriteOptions::default()
        })
    }

    /// Units recorded in the project.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if none are recorded.
    pub fn units(&self) -> Result<Units, SdkError> {
        Ok(self.inner.units()?)
    }

    /// Names of cells whose bounding box overlaps `region`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn overlapping(&self, region: Bbox) -> Result<Vec<String>, SdkError> {
        let index = self.inner.spatial_index()?;
        Ok(index
            .query_region(region)
            .into_iter()
            .map(str::to_owned)
            .collect())
    }

    /// Names of cells that reference `child`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn parents_of(&self, child: &str) -> Result<Vec<String>, SdkError> {
        Ok(self.inner.parents_of(child)?)
    }

    /// Names of cells with a boundary or path on the given layer.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cells_using_layer(&self, layer: i16, datatype: i16) -> Result<Vec<String>, SdkError> {
        Ok(self.inner.cells_using_layer(layer, datatype)?)
    }

    /// Every factory's latest registered revision, as a declaration: its
    /// schema (the port contract is not stored per definition) — the browsing
    /// view.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn definitions(&self) -> Result<Vec<DefinitionMeta>, SdkError> {
        Ok(self.inner.definitions()?)
    }

    /// The names of the factories carrying `tag`, sorted.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn factories_by_tag(&self, tag: &str) -> Result<Vec<String>, SdkError> {
        let mut names: Vec<String> = self
            .definitions()?
            .into_iter()
            .filter(|definition| definition.tags.iter().any(|t| t == tag))
            .map(|definition| definition.name)
            .collect();
        names.sort();
        Ok(names)
    }

    /// A factory's latest registered revision by id.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn definition(&self, id: DefinitionId) -> Result<Option<DefinitionMeta>, SdkError> {
        Ok(self.inner.definition(id)?)
    }

    /// A factory's row by id.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn factory(&self, id: DefinitionId) -> Result<Option<FactoryRecord>, SdkError> {
        Ok(self.inner.factory(id)?)
    }

    /// Every factory row.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn factories(&self) -> Result<Vec<FactoryRecord>, SdkError> {
        Ok(self.inner.factories()?)
    }

    /// The **cell** factories matching `name`: the name
    /// itself when it is fully qualified and names a cell factory, else every
    /// cell factory whose leaf is `name`, sorted.
    ///
    /// A dedicated lookup over the factory rows — no revision is read — so
    /// resolving a name, which `get_component` does on a hot path, needs
    /// neither the whole definition catalog nor an in-process cache.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cell_factories(&self, name: &str) -> Result<Vec<String>, SdkError> {
        self.factories_named(name, DefinitionKind::Primitive)
    }

    /// The **cross-section** factories matching `name`: the name itself when fully qualified and a cross-section factory,
    /// else every cross-section factory whose leaf is `name`, sorted. The
    /// cross-section counterpart of [`Session::cell_factories`], so a bare
    /// `strip` resolves to the project's `demo.xsections.strip` the way a bare
    /// component name resolves to its pcell.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cross_section_factories(&self, name: &str) -> Result<Vec<String>, SdkError> {
        self.factories_named(name, DefinitionKind::CrossSection)
    }

    /// Look up a qualified name or a leaf in one factory namespace.
    ///
    /// # Errors
    /// Returns a store error if the factory index cannot be read.
    pub fn factories_named(
        &self,
        name: &str,
        kind: DefinitionKind,
    ) -> Result<Vec<String>, SdkError> {
        let is_kind = |factory: &FactoryRecord| factory.kind == kind;
        let mut out = Vec::new();
        if name.contains('.') {
            if let Some(factory) = self.inner.factory(definition_id(name))? {
                if is_kind(&factory) {
                    out.push(factory.name);
                }
            }
            return Ok(out);
        }
        Ok(self.inner.factories_named(kind, name)?)
    }

    /// One revision of a factory, by fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn revision(
        &self,
        factory: DefinitionId,
        fingerprint: CodeHash,
    ) -> Result<Option<DefinitionMeta>, SdkError> {
        Ok(self.inner.revision(factory, fingerprint)?)
    }

    /// Every revision of a factory the store holds.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn revisions(&self, factory: DefinitionId) -> Result<Vec<DefinitionMeta>, SdkError> {
        Ok(self.inner.revisions(factory)?)
    }

    /// Every factory's latest registered fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn latest_revisions(&self) -> Result<Revisions, SdkError> {
        Ok(self
            .factories()?
            .into_iter()
            .map(|factory| (factory.id, factory.latest))
            .collect())
    }

    /// The revisions this session resolves against.
    #[must_use]
    pub fn current(&self) -> &Current {
        &self.current
    }

    fn resolver(&self) -> Resolver<'_, gdsf_db::Session<'_>> {
        Resolver {
            reads: &self.inner,
            current: &self.current,
        }
    }

    /// The fingerprint this session holds current for `factory`: the one its
    /// [`Current`] names, else (when it falls back) the factory's latest.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn fingerprint(&self, factory: DefinitionId) -> Result<Option<CodeHash>, SdkError> {
        self.resolver().fingerprint(factory)
    }

    /// The current revision's declaration of `factory`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn current_revision(
        &self,
        factory: DefinitionId,
    ) -> Result<Option<DefinitionMeta>, SdkError> {
        self.resolver().current_revision(factory)
    }

    /// `params` resolved against the current revision's schema, so omitted
    /// defaults name the same call. Unchanged when the
    /// factory or its schema is unknown.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn canonical_params(
        &self,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Params, SdkError> {
        self.resolver().canonical_params(factory, params)
    }

    /// Whether every input `artifact` recorded is the fingerprint this session
    /// holds current.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn is_current(&self, artifact: &Artifact) -> Result<bool, SdkError> {
        self.resolver().is_current(artifact)
    }

    /// Whether every recorded factory revision in `inputs` is this session's
    /// current one. For a cached artifact with no files or bindings.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn inputs_are_current(
        &self,
        inputs: &[(DefinitionId, CodeHash)],
    ) -> Result<bool, SdkError> {
        self.resolver().inputs_current(inputs)
    }

    /// The store's revision in this session's snapshot: how many write
    /// transactions had committed when the snapshot began.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the revision cannot be read.
    pub fn snapshot_revision(&self) -> Result<u64, SdkError> {
        Ok(self.inner.snapshot_revision()?)
    }

    /// Whether an artifact's dependency-only view is current: every input
    /// revision, recorded file and short-name binding.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn dependencies_are_current(&self, deps: &ArtifactDeps) -> Result<bool, SdkError> {
        self.resolver().is_current_deps(deps)
    }

    /// Whether an artifact is held by the store snapshot, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn artifact_exists(&self, id: CellKey) -> Result<bool, SdkError> {
        Ok(self.inner.artifact_exists(id)?)
    }

    /// Whether a cell is held by the store snapshot, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn cell_exists(&self, name: &str) -> Result<bool, SdkError> {
        Ok(self.inner.cell_exists(name)?)
    }

    /// The call key `factory` at `params` resolves to in this session: its
    /// canonical parameters hashed under the session's context.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn call_key_for(
        &self,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<CellKey, SdkError> {
        let canonical = self.resolver().canonical_params_cow(factory, params)?;
        Ok(call_key(factory, self.current.context, &canonical))
    }

    /// An artifact by id.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn artifact(&self, id: CellKey) -> Result<Option<Artifact>, SdkError> {
        Ok(self.inner.artifact(id)?)
    }

    /// The gdsfactory name for a stored realization: the
    /// parameterized spelling of the
    /// artifact's parameters in its definition's declared order, with no
    /// project prefix and no key. `None` when the artifact or its definition is
    /// gone.
    ///
    /// The name is a **structure name**: encoded (no `-`, no `.`, no `@`
    /// fingerprint from the definition's leaf) and capped at
    /// [`gdsf_types::export::DEFAULT_NAME_LENGTH`], so `.name` and the exported
    /// structure name are the same kind of string.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn display_name(&self, key: CellKey) -> Result<Option<String>, SdkError> {
        let Some((factory, params)) = self.inner.artifact_identity(key)? else {
            return Ok(None);
        };
        let Some(meta) = self.definition(factory)? else {
            return Ok(None);
        };
        let order: Vec<String> = meta.params.iter().map(|param| param.name.clone()).collect();
        Ok(Some(gdsf_types::export::parameterized_name(
            &meta.name, &params, &order, None, None,
        )))
    }

    /// The staged artifacts of `build` that could no longer be published: one
    /// that consumed an artifact, or places a cell, that neither the store nor
    /// a still-publishable staged artifact holds — say, because a cleanup ran
    /// since it was staged. Writes
    /// nothing.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn stale_staged(&self, build: &Build) -> Result<BTreeSet<CellKey>, SdkError> {
        let mut stale = BTreeSet::new();
        let mut fresh_cells: BTreeSet<String> = BTreeSet::new();
        for staged in build.staged() {
            let mut ok = true;
            for consumed in &staged.artifact.consumed {
                let held = match build.get(*consumed) {
                    Some(_) => !stale.contains(consumed),
                    None => self.inner.artifact(*consumed)?.is_some(),
                };
                if !held {
                    ok = false;
                    break;
                }
            }
            if ok {
                if let Some(cell) = &staged.cell {
                    for target in placed_names(cell) {
                        if !fresh_cells.contains(target) && self.inner.cell(target)?.is_none() {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                if let Some(cell) = &staged.cell {
                    fresh_cells.insert(cell.name.clone());
                }
            } else {
                stale.insert(staged.id);
            }
        }
        Ok(stale)
    }

    /// Every artifact, ordered by id.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn artifacts(&self) -> Result<Vec<(CellKey, Artifact)>, SdkError> {
        Ok(self.inner.artifacts()?)
    }

    /// A check record by its key.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn check(
        &self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<Option<CheckRecord>, SdkError> {
        Ok(self.inner.check(checked, kind, input_hash)?)
    }

    /// Every check record, ordered by key.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn checks(&self) -> Result<Vec<CheckRecord>, SdkError> {
        Ok(self.inner.checks()?)
    }

    /// The check records for one artifact.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn checks_for(&self, checked: CellKey) -> Result<Vec<CheckRecord>, SdkError> {
        Ok(self.inner.checks_for(checked)?)
    }

    /// One stored process structure, by kind and
    /// content fingerprint: its canonical bytes.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn process(
        &self,
        kind: ProcessKind,
        fingerprint: u64,
    ) -> Result<Option<Vec<u8>>, SdkError> {
        Ok(self.inner.process(kind, fingerprint)?)
    }

    /// The fingerprints of every stored structure of `kind`, sorted.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn process_fingerprints(&self, kind: ProcessKind) -> Result<Vec<u64>, SdkError> {
        Ok(self.inner.process_fingerprints(kind)?)
    }

    /// A stored process binding, by context id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn context(&self, id: ContextId) -> Result<Option<ContextRecord>, SdkError> {
        Ok(self.inner.context(id.0)?)
    }

    /// Every stored process binding, ordered by context id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn contexts(&self) -> Result<Vec<(ContextId, ContextRecord)>, SdkError> {
        Ok(self
            .inner
            .contexts()?
            .into_iter()
            .map(|(id, record)| (ContextId(id), record))
            .collect())
    }

    /// Resolves a call against this session's [`Current`] revisions: the first
    /// candidate whose recorded inputs are all current. One
    /// read of the call index and one per candidate; nothing is called and
    /// nothing is written.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn resolve(
        &self,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Option<(CellKey, Artifact)>, SdkError> {
        let resolver = self.resolver();
        let canonical = resolver.canonical_params_cow(factory, params)?;
        resolver.resolve_canonical(factory, &canonical)
    }

    /// The input revisions of a call's stored candidates that this session
    /// cannot place: their factory has no current fingerprint here. Each is
    /// returned as its stored declaration (name, fingerprint, source), once,
    /// so a caller can **observe** it from its source file. A
    /// revision the store does not hold is left out.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn unknown_inputs(
        &self,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Vec<DefinitionMeta>, SdkError> {
        let canonical = self.resolver().canonical_params_cow(factory, params)?;
        let call = call_key(factory, self.current.context, &canonical);
        self.unknown_inputs_at(factory, call)
    }

    /// Like [`Session::unknown_inputs`], with the call key already computed by
    /// [`Session::call_key_for`].
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn unknown_inputs_at(
        &self,
        factory: DefinitionId,
        call: CellKey,
    ) -> Result<Vec<DefinitionMeta>, SdkError> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for id in self.inner.candidates(factory, call)? {
            let Some(deps) = self.inner.artifact_deps(id)? else {
                continue;
            };
            for (input, fingerprint) in deps.inputs {
                if self.fingerprint(input)?.is_some() || !seen.insert((input, fingerprint)) {
                    continue;
                }
                if let Some(meta) = self.inner.revision(input, fingerprint)? {
                    out.push(meta);
                }
            }
        }
        Ok(out)
    }

    /// Resolves a call through a build: its staged artifacts first, then the
    /// store. A cell artifact's hit carries its cell.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn lookup(
        &self,
        build: &Build,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Option<Hit>, SdkError> {
        self.resolver().find(build, factory, params, true)
    }

    /// Like [`Session::lookup`], but decodes a hit's artifact without its
    /// recorded circuit; the circuit is encoded and decoded on demand by the
    /// adopting [`Component`].
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn lookup_head(
        &self,
        build: &Build,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Option<HeadHit>, SdkError> {
        self.resolver().find_head(build, factory, params, true)
    }

    /// Like [`Session::lookup_head`], with the call key already computed by
    /// [`Session::call_key_for`].
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn lookup_head_at(
        &self,
        build: &Build,
        factory: DefinitionId,
        call: CellKey,
    ) -> Result<Option<HeadHit>, SdkError> {
        self.resolver().find_head_at(build, factory, call, true)
    }

    /// Looks up stored geometry using only the cell factory's declared
    /// parameters. Circuit instances also carry simulation settings; those
    /// never participate in the layout call. Generic
    /// [`Session::lookup`] continues to use the complete supplied call.
    ///
    /// # Errors
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn lookup_layout(
        &self,
        definition: DefinitionId,
        params: &Params,
    ) -> Result<Option<Hit>, SdkError> {
        let Some(meta) = self.resolver().current_revision(definition)? else {
            return self.lookup(&self.build, definition, params);
        };
        let mut layout = Params::new();
        for spec in &meta.params {
            if let Some(value) = params.get(&spec.name) {
                layout.set(spec.name.clone(), value.clone());
            }
        }
        self.lookup(&self.build, definition, &layout)
    }

    /// Stages what a factory produced in `build` and returns its artifact id. `meta` is the producing revision; `consumed` the
    /// artifacts the factory consumed while running (its nested calls).
    ///
    /// The store adds what it can see from the result itself: every placed
    /// cell that is an artifact, and the artifact each port's cross-section
    /// and each reference parameter resolves to. A reference that resolves to
    /// no artifact still records its factory's current revision as an input,
    /// so a changed factory invalidates the result either way. `inputs` is the
    /// producing revision plus every consumed artifact's inputs.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn stage(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        params: &Params,
        output: Output,
        consumed: &[CellKey],
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        self.stage_with_inputs(
            build,
            meta,
            params,
            output,
            StageInputs {
                consumed,
                ..StageInputs::default()
            },
            in_memory,
        )
    }

    /// Like [`Self::stage`], with the name bindings and external inputs observed by the body.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::stage`].
    pub fn stage_with_inputs(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        params: &Params,
        output: Output,
        inputs: StageInputs<'_>,
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        self.resolver()
            .stage(build, meta, params, output, inputs, in_memory)
    }

    /// Like [`Self::stage_with_inputs`], taking ownership of the parameters so
    /// an already-canonical set is stored without copying it.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::stage_with_inputs`].
    pub fn stage_with_inputs_owned(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        params: Params,
        output: Output,
        inputs: StageInputs<'_>,
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        self.resolver()
            .stage_owned(build, meta, params, output, inputs, in_memory)
    }

    /// Flattens `component`: bakes each referenced child's geometry in and
    /// drops the references, keeping the children as inputs.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn flatten(
        &self,
        build: &Build,
        component: &Component,
        merge: bool,
    ) -> Result<Component, SdkError> {
        self.resolver().flatten(build, component, merge)
    }

    /// Fractionally flattens one reference of `component`:
    /// bakes its subtree (`levels == 0`) or promotes its sub-instances up
    /// `levels` levels, leaving every other reference live.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither the
    /// build nor the store holds; [`SdkError::Component`] for a stale handle.
    pub fn flatten_reference(
        &self,
        build: &Build,
        component: &Component,
        id: crate::InstanceId,
        levels: usize,
    ) -> Result<Component, SdkError> {
        self.resolver()
            .flatten_reference(build, component, id, levels)
    }

    /// Applies `apply` to every placed child of `component` and to the
    /// component itself, each child through a **modified copy**.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn layer_op_recursive(
        &self,
        build: &Build,
        component: &mut Component,
        apply: &mut dyn FnMut(&mut Component),
    ) -> Result<(), SdkError> {
        self.resolver().layer_op_recursive(build, component, apply)
    }

    /// Flattens an off-grid component **to the grid** into an
    /// ordinary integer component: flatten (no merge) and
    /// snap the ports.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn flatten_to_grid(
        &self,
        build: &Build,
        component: &Component,
        keep_exact: bool,
    ) -> Result<Component, SdkError> {
        self.resolver()
            .flatten_to_grid(build, component, keep_exact)
    }

    /// A cross-section factory's current profile at `params`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cross_section(
        &self,
        definition: DefinitionId,
        params: &Params,
    ) -> Result<Option<CrossSection>, SdkError> {
        Ok(match self.resolve(definition, params)? {
            Some((
                _,
                Artifact {
                    payload: Payload::CrossSection(profile),
                    ..
                },
            )) => Some(profile),
            _ => None,
        })
    }

    /// The profile a cross-section reference denotes: the built-in layer+width
    /// profile for `gdsf.builtin.rect`, else the current stored profile.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn resolve_cross_section(
        &self,
        reference: &Reference,
    ) -> Result<Option<CrossSection>, SdkError> {
        if let Some(profile) = builtin_profile(reference) {
            return Ok(Some(profile));
        }
        self.cross_section(definition_id(&reference.definition), &reference.params)
    }

    /// The physical domain a cross-section reference declares: unspecified for a built-in or an unresolved one.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cross_section_domain(
        &self,
        reference: &Reference,
    ) -> Result<gdsf_types::PortDomain, SdkError> {
        Ok(self
            .resolve_cross_section(reference)?
            .map(|profile| profile.domain)
            .unwrap_or_default())
    }

    /// A cross-section factory's current profiles, ordered by artifact id.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn cross_sections(
        &self,
        definition: DefinitionId,
    ) -> Result<Vec<(CellKey, CrossSectionRealization)>, SdkError> {
        let mut out = Vec::new();
        for (id, artifact) in self.factory_artifacts(definition)? {
            if !self.is_current(&artifact)? {
                continue;
            }
            if let Payload::CrossSection(cross_section) = artifact.payload {
                out.push((
                    id,
                    CrossSectionRealization {
                        params: artifact.params,
                        cross_section,
                    },
                ));
            }
        }
        Ok(out)
    }

    /// A materializer factory's default parameters: the declared defaults of
    /// every parameter in its schema. The realization at these
    /// parameters is the factory's "default" one.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializer_default_params(&self, name: &str) -> Result<Params, SdkError> {
        let id = definition_id(name);
        Ok(self
            .definition(id)?
            .map(|meta| {
                let mut params = Params::new();
                for spec in &meta.params {
                    if let Some(default) = spec.default.clone() {
                        params.set(spec.name.clone(), default);
                    }
                }
                params
            })
            .unwrap_or_default())
    }

    /// A materializer factory's current config at its default parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializer(&self, name: &str) -> Result<Option<Materializer>, SdkError> {
        // A materializer factory is parameterized; "the" config is its
        // realization at the declared defaults, so build those from the
        // revision's schema.
        let id = definition_id(name);
        let params = self.materializer_default_params(name)?;
        Ok(match self.resolve(id, &params)? {
            Some((
                _,
                Artifact {
                    payload: Payload::Materializer(config),
                    ..
                },
            )) => Some(config),
            _ => None,
        })
    }

    /// The config a route's materializer **reference** denotes: the built-in
    /// sweep for `gdsf.builtin.polygons`, else the referenced factory's
    /// realization at the reference's parameters overlaid on the factory's
    /// declared defaults.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializer_at(&self, reference: &Reference) -> Result<Option<Materializer>, SdkError> {
        if let Some(config) = builtin_materializer(reference) {
            return Ok(Some(config));
        }
        let id = definition_id(&reference.definition);
        let mut effective = self.materializer_default_params(&reference.definition)?;
        for (key, value) in reference.params.iter() {
            effective.set(key.to_owned(), value.clone());
        }
        let found = match self.resolve(id, &effective)? {
            Some(artifact) => Some(artifact),
            None if effective != reference.params => self.resolve(id, &reference.params)?,
            None => None,
        };
        Ok(match found {
            Some((
                _,
                Artifact {
                    payload: Payload::Materializer(config),
                    ..
                },
            )) => Some(config),
            _ => None,
        })
    }

    /// Every materializer factory's current config, ordered by factory name.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializers(&self) -> Result<Vec<(String, Materializer)>, SdkError> {
        let mut out = Vec::new();
        for factory in self.factories()? {
            if factory.kind != DefinitionKind::Materializer {
                continue;
            }
            if let Some(config) = self.materializer(&factory.name)? {
                out.push((factory.name, config));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// A materializer factory's current realizations: one entry per parameter
    /// set the store holds for the factory's current revision. A
    /// route references the factory **at** parameters, so resolving a route's
    /// materializer needs the whole set, not just the declared defaults.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializer_realizations(
        &self,
        definition: DefinitionId,
    ) -> Result<Vec<(CellKey, Params, Materializer)>, SdkError> {
        let mut out: Vec<(CellKey, Params, Materializer)> = Vec::new();
        for (key, artifact) in self.factory_artifacts(definition)? {
            if !self.is_current(&artifact)? {
                continue;
            }
            let Payload::Materializer(config) = artifact.payload else {
                continue;
            };
            if out.iter().any(|(_, params, _)| *params == artifact.params) {
                continue;
            }
            out.push((key, artifact.params, config));
        }
        Ok(out)
    }

    /// Every materializer factory's realizations, ordered by factory name and
    /// then parameters. The realization at the declared defaults is
    /// the one [`Sdk::materializer`] resolves.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn materializer_realizations_all(
        &self,
    ) -> Result<Vec<(String, Params, Materializer)>, SdkError> {
        let mut out = Vec::new();
        for factory in self.factories()? {
            if factory.kind != DefinitionKind::Materializer {
                continue;
            }
            for (_, params, config) in
                self.materializer_realizations(definition_id(&factory.name))?
            {
                out.push((factory.name.clone(), params, config));
            }
        }
        out.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.summary().cmp(&b.1.summary()))
        });
        Ok(out)
    }

    fn factory_artifacts(
        &self,
        factory: DefinitionId,
    ) -> Result<Vec<(CellKey, Artifact)>, SdkError> {
        let mut ids = self.inner.factory_artifacts(factory)?;
        ids.sort_unstable();
        ids.dedup();
        let mut out = Vec::new();
        for id in ids {
            if let Some(artifact) = self.inner.artifact(id)? {
                out.push((id, artifact));
            }
        }
        Ok(out)
    }

    /// The provenance of one artifact of `definition`, if the store holds it.
    /// This is the cell to pcell link: the factory and parameters that
    /// produced the cell.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn realization(
        &self,
        definition: DefinitionId,
        key: CellKey,
    ) -> Result<Option<Provenance>, SdkError> {
        Ok(self
            .artifact(key)?
            .filter(|artifact| artifact.factory == definition)
            .map(|artifact| artifact.provenance()))
    }

    /// Every artifact of `definition` the store holds, current or not, ordered
    /// by id, as realizations. This is the pcell to cells link.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn realizations(
        &self,
        definition: DefinitionId,
    ) -> Result<Vec<(CellKey, Provenance)>, SdkError> {
        Ok(self
            .factory_artifacts(definition)?
            .into_iter()
            .map(|(id, artifact)| (id, artifact.provenance()))
            .collect())
    }

    /// A definition's interface as read back from its current artifact at
    /// `params`, if one exists.
    ///
    /// This is a pcell's contract source for the schematic: the realized cell's
    /// ports carry their names and cross-sections. Anchor positions are
    /// not part of it — a symbol supplies those. `params` are resolved against
    /// the current revision's schema first, so omitted defaults still match.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn realized_interface(
        &self,
        definition: DefinitionId,
        params: &Params,
    ) -> Result<Option<Interface>, SdkError> {
        let Some(hit) = self.lookup_layout(definition, params)? else {
            return Ok(None);
        };
        let Some(cell) = hit.cell else {
            return Ok(None);
        };
        // The ports come from the realized cell; the pins, which are not
        // geometry, come from the circuit the artifact recorded.
        //
        let mut interface = gdsf_types::interface_on_grid(&cell.ports, self.profile_units()?);
        if let Some(circuit) = &hit.artifact.circuit {
            interface.pins = circuit.module.interface.pins.clone();
        }
        Ok(Some(interface))
    }

    /// The current cell for `definition` at `params`, if the store holds one.
    /// Used to draw a realization's geometry (layout mode).
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn realized_cell(
        &self,
        definition: DefinitionId,
        params: &Params,
    ) -> Result<Option<Cell>, SdkError> {
        Ok(self
            .lookup_layout(definition, params)?
            .and_then(|hit| hit.cell))
    }

    /// Whether the store holds an artifact of `definition` at `key`. A cell
    /// named for the key is not evidence: an orphan must not read as realized.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn realized_at(&self, definition: DefinitionId, key: CellKey) -> Result<bool, SdkError> {
        Ok(self.realization(definition, key)?.is_some())
    }

    /// The id of the current artifact for `definition` at `params`: the key its
    /// cell is named for. `None` when no candidate is current.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn current_key(
        &self,
        definition: DefinitionId,
        params: &Params,
    ) -> Result<Option<CellKey>, SdkError> {
        Ok(self.resolve(definition, params)?.map(|(id, _)| id))
    }

    /// Checks the store's structural invariants and reports every violation. An empty result means the store is self-consistent.
    ///
    /// It walks the artifact table and the call index **directly**, and checks
    /// that every `Sref`/`Aref` target resolves, which nothing else does —
    /// `Library` leaves a missing target unset and draws on. This reads the
    /// whole store, so it is a check, not a hot path.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn verify(&self) -> Result<Vec<Invariant>, SdkError> {
        let factories: BTreeMap<DefinitionId, FactoryRecord> = self
            .factories()?
            .into_iter()
            .map(|record| (record.id, record))
            .collect();
        let names: BTreeSet<String> = self.names()?.into_iter().collect();
        let artifacts: BTreeMap<CellKey, Artifact> = self.artifacts()?.into_iter().collect();
        let mut listed: BTreeSet<CellKey> = BTreeSet::new();
        let mut found = Vec::new();

        // --- the call index ---
        for (factory, call, candidates) in self.inner.calls()? {
            for candidate in candidates {
                let answers = artifacts.get(&candidate).is_some_and(|artifact| {
                    artifact.factory == factory && artifact.call_key() == call
                });
                if answers {
                    listed.insert(candidate);
                } else {
                    found.push(Invariant::StrayCandidate {
                        factory,
                        call,
                        candidate,
                    });
                }
            }
        }

        // --- artifacts ---
        for (key, artifact) in &artifacts {
            let key = *key;
            let factory = artifact.factory;
            let id = artifact.id();
            if id != key {
                found.push(Invariant::MisfiledArtifact { key, id });
            }
            if !listed.contains(&key) {
                found.push(Invariant::UnlistedArtifact { factory, key });
            }
            let Some(record) = factories.get(&factory) else {
                found.push(Invariant::ArtifactWithoutFactory { factory, key });
                continue;
            };
            if self.revision(factory, artifact.revision)?.is_none() {
                found.push(Invariant::ArtifactWithoutRevision {
                    factory,
                    revision: artifact.revision,
                    key,
                });
            }
            if artifact.payload == Payload::Cell && !names.contains(&cell_name(&record.name, key)) {
                found.push(Invariant::ArtifactWithoutCell { factory, key });
            }
            let mut expected = vec![(factory, artifact.revision)];
            for consumed in &artifact.consumed {
                match artifacts.get(consumed) {
                    Some(child) => expected.extend_from_slice(&child.inputs),
                    None => found.push(Invariant::DanglingConsumed {
                        key,
                        consumed: *consumed,
                    }),
                }
            }
            for input in expected {
                if !artifact.inputs.contains(&input) {
                    found.push(Invariant::IncompleteInputs { key, input });
                }
            }
        }

        // --- cells ---
        for name in &names {
            if let Some((_, key)) = parse_cell_name(name) {
                if !artifacts.contains_key(&key) {
                    found.push(Invariant::CellWithoutArtifact { cell: name.clone() });
                }
            }
            // Every reference resolves.
            let Some(cell) = self.cell(name)? else {
                continue;
            };
            for element in &cell.elements {
                let reference = match element {
                    Element::Sref(sref) => &sref.sname,
                    Element::Aref(aref) => &aref.sname,
                    _ => continue,
                };
                if !names.contains(reference) {
                    found.push(Invariant::DanglingReference {
                        cell: name.clone(),
                        reference: reference.clone(),
                    });
                }
            }
        }

        Ok(found)
    }

    /// The port `instance,port` names, in the instance's **own local frame**: the
    /// child cell's port, offset by the element's grid position when the port
    /// names an array element.
    ///
    /// An array reference's port is named by its **element** —
    /// `<port>_<row>_<col>`, 1-based — so the index *is* the port and a terminal
    /// needs no element of its own.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn instance_port(
        &self,
        module: &Module,
        instance: &str,
        port: &str,
    ) -> Result<Option<Port>, SdkError> {
        let Some(placed) = module
            .body
            .instances
            .iter()
            .find(|item| item.name == instance)
        else {
            return Ok(None);
        };
        let Some(cell) = self.realized_cell(placed.definition, &placed.params)? else {
            return Ok(None);
        };
        let element = crate::component::split_element_port(port, placed.array);
        let name = element.map_or(port, |(base, _, _)| base);
        // A per-wire name of a **bus pin** (`o[2]` of `o[1:4]` over `o1 … o4`) is the member port at that position.
        let pinned = if cell.ports.iter().any(|item| item.name == name) {
            None
        } else {
            self.realized_interface(placed.definition, &placed.params)?
                .and_then(|interface| {
                    gdsf_types::bus_pin_members(&interface.pins, name)
                        .filter(|members| members.len() == 1)
                        .map(|members| members[0].to_owned())
                })
        };
        let name = pinned.as_deref().unwrap_or(name);
        let Some(port) = cell.ports.iter().find(|item| item.name == name) else {
            return Ok(None);
        };
        let mut local = port.clone();
        if let Some((_, column, row)) = element {
            // The array's pitches are microns (`gdsf_types::Array`); the port's
            // position is in database units. One conversion, shared with the
            // editor's renderer.
            let dbu = self.units().map_or(1e3, |units| units.dbu_per_um());
            let [column_pitch, row_pitch] = placed.array.pitch_in_dbu(dbu);
            local = Placement::translation([
                f64::from(column - 1) * column_pitch,
                f64::from(row - 1) * row_pitch,
            ])
            .port(&local);
        }
        Ok(Some(local))
    }

    /// The placed port a route terminal names: its position (the instance's
    /// layout placement applied to the realized child's port) and its
    /// cross-section.
    /// `None` when the instance is unplaced, unrealized, or the port is gone.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn module_port(
        &self,
        module: &Module,
        terminal: &Terminal,
    ) -> Result<Option<Port>, SdkError> {
        match terminal {
            Terminal::Port { instance, port } => {
                let Some(placement) = module
                    .instance(instance)
                    .and_then(|instance| instance.layout.as_ref())
                else {
                    return Ok(None);
                };
                self.placed_instance_port(module, instance, port, placement)
            }
            Terminal::Interface(name) => {
                let Some(spec) = module.interface.port(name) else {
                    return Ok(None);
                };
                let Some(placed) = spec.layout else {
                    return Ok(None);
                };
                Ok(Some(self.interface_terminal(
                    module,
                    spec,
                    placed.position,
                    placed.routing_angle(),
                )?))
            }
            Terminal::Open | Terminal::Ground | Terminal::Global(_) | Terminal::Tap { .. } => {
                Ok(None)
            }
        }
    }

    /// A store without any layout yet uses the SDK default grid.
    fn profile_units(&self) -> Result<Units, SdkError> {
        match self.units() {
            Err(SdkError::Db(DbError::MissingUnits)) => Ok(Units::default()),
            result => result,
        }
    }

    fn interface_terminal(
        &self,
        module: &Module,
        spec: &gdsf_types::PortSpec,
        position: [i32; 2],
        angle: f64,
    ) -> Result<Port, SdkError> {
        use gdsf_types::{CrossSectionSpec, PortBinding, Profile, ProfileOrigin};
        let mut result = match &spec.cross_section {
            PortBinding::Explicit(xs) => {
                let profile = match xs {
                    CrossSectionSpec::Literal { dbu_m, profile } => {
                        if *dbu_m != self.profile_units()?.db_in_meters {
                            return Err(SdkError::Routing(format!(
                                "incompatible profile grid for {}",
                                spec.name
                            )));
                        }
                        profile.clone()
                    }
                    CrossSectionSpec::Factory(r) => {
                        if let Some(value) = builtin_profile(r) {
                            let name = value.name.clone();
                            Profile::new(value, name, None)
                                .map_err(|e| SdkError::Routing(e.into()))?
                        } else {
                            let Some((
                                id,
                                Artifact {
                                    payload: Payload::CrossSection(value),
                                    ..
                                },
                            )) = self.resolve(definition_id(&r.definition), &r.params)?
                            else {
                                return Err(SdkError::Routing(format!(
                                    "cross-section {} for {} is not realized",
                                    r.definition, spec.name
                                )));
                            };
                            Profile::new(
                                value,
                                r.definition.clone(),
                                ProfileOrigin::new(&r.definition, id),
                            )
                            .map_err(|e| SdkError::Routing(e.into()))?
                        }
                    }
                };
                Port {
                    name: spec.name.clone(),
                    position,
                    exact: None,
                    angle,
                    domain: profile.value().domain,
                    cross_section: profile,
                    mirror: false,
                    info: Default::default(),
                }
            }
            gdsf_types::PortBinding::Inherit | gdsf_types::PortBinding::InheritFrom { .. } => {
                let mut candidate: Option<Port> = None;
                for net in &module.body.nets {
                    if !net
                        .terminals
                        .iter()
                        .any(|t| matches!(t,Terminal::Interface(name) if name==&spec.name))
                    {
                        continue;
                    }
                    for terminal in &net.terminals {
                        let Terminal::Port { instance, port } = terminal else {
                            continue;
                        };
                        if !spec.cross_section.accepts_source(instance, port) {
                            continue;
                        }
                        let Some(mut next) = self.instance_port(module, instance, port)? else {
                            continue;
                        };
                        // Inherit the placed aperture even when the interface
                        // has its own position and direction.
                        if let Some(transform) = module
                            .instance(instance)
                            .and_then(|i| i.layout.as_ref())
                            .and_then(|layout| layout.strans)
                        {
                            placement::magnify_aperture(&mut next.cross_section, transform.mag)?;
                        }
                        if let Some(previous) = &mut candidate {
                            if previous.cross_section.value() != next.cross_section.value()
                                || previous.cross_section.label() != next.cross_section.label()
                                || previous.domain != next.domain
                                || previous.mirror != next.mirror
                            {
                                return Err(SdkError::Routing(format!(
                                    "ambiguous inherited profile for {}",
                                    spec.name
                                )));
                            }
                            // Don't pick a legacy classification or incidental metadata by net order.
                            previous.info.retain(|k, v| next.info.get(k) == Some(v));
                            if previous.cross_section.origin() != next.cross_section.origin() {
                                previous.cross_section = previous
                                    .cross_section
                                    .bind(previous.cross_section.label().into(), None);
                            }
                        } else {
                            candidate = Some(next)
                        }
                    }
                }
                let source = candidate.ok_or_else(|| {
                    SdkError::Routing(format!("missing inherited profile for {}", spec.name))
                })?;
                Port {
                    name: spec.name.clone(),
                    position,
                    exact: None,
                    angle,
                    ..source
                }
            }
        };
        spec.attributes.apply(&mut result);
        Ok(result)
    }

    /// `instance`'s port `port` with `placement` applied: the realized child's
    /// port moved and turned into the circuit's frame. `None` when the instance
    /// is unrealized or the port is gone.
    fn placed_instance_port(
        &self,
        module: &Module,
        instance: &str,
        port: &str,
        placement: &gdsf_types::Placement,
    ) -> Result<Option<Port>, SdkError> {
        let at = Placement::from_strans(placement.strans.as_ref(), placement.origin);
        Ok(self
            .instance_port(module, instance, port)?
            .map(|port| at.try_port(&port))
            .transpose()?)
    }

    /// The placement a connection gives an unplaced instance:
    /// its port meets `other_port` of the already-placed `other`, the two facing
    /// each other as a join.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn connection_placement(
        &self,
        module: &Module,
        instance: &str,
        port: &str,
        other: &str,
        other_port: &str,
        other_at: &gdsf_types::Placement,
    ) -> Result<Option<gdsf_types::Placement>, SdkError> {
        // The anchor may name an array reference's **element** (`o1_4_3`), so
        // both ports resolve through `instance_port`.
        //
        let (Some(own), Some(theirs)) = (
            self.instance_port(module, instance, port)?,
            self.instance_port(module, other, other_port)?,
        ) else {
            return Ok(None);
        };
        // An antecedent placement — `placements: {mirror: True, port: o1}` — is
        // applied to the moving instance **before** the connection. Measured against gdsfactory: a bare
        // `b,o1: s,o2` places the bend at `angle 0, mirror false, (10, 0)`,
        // and with the antecedent's `mirror: True` at `angle 0, mirror true,
        // (10, 0)` — the position is the target port's, and the reflection is
        // taken in the **port's own frame**, i.e. right of the connection's
        // 180°.
        //
        let mut antecedent = Placement {
            angle: 0.0,
            mirror: false,
            mag: 1.0,
            origin: [0.0, 0.0],
        };
        if let Some(relative) = module
            .instance(instance)
            .and_then(|instance| instance.relative.as_ref())
        {
            antecedent.angle = relative.rotation;
            antecedent.mirror = relative.mirror.is_on();
        }
        let target =
            Placement::from_strans(other_at.strans.as_ref(), other_at.origin).try_port(&theirs)?;
        let connection = Placement {
            angle: 180.0,
            mirror: false,
            mag: 1.0,
            origin: [0.0, 0.0],
        };
        let placement = Placement::connection_target(&target)
            .compose(&connection)
            .compose(&antecedent)
            .compose(&Placement::of_port(&own).inverse())
            .snapped();
        let [x, y] = placement.grid_origin();
        Ok(Some(gdsf_types::Placement {
            origin: [x, y],
            strans: placement.strans(),
        }))
    }

    /// The placement a relative placement asks for:
    /// the origin from the named port, then `x`/`y`, then a bbox edge, then the
    /// `dx`/`dy` nudge — gdsfactory's order — with any coordinate allowed to
    /// read another instance's anchor. `None` when an anchor is not placed yet
    /// (the caller retries) or unknown.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    ///
    fn relative_placement(
        &self,
        module: &Module,
        instance: &str,
        relative: &gdsf_types::RelativePlacement,
        placements: &std::collections::BTreeMap<String, gdsf_types::Placement>,
    ) -> Result<Option<gdsf_types::Placement>, SdkError> {
        let Some(item) = module
            .body
            .instances
            .iter()
            .find(|item| item.name == instance)
        else {
            return Ok(None);
        };
        let Some(cell) = self.realized_cell(item.definition, &item.params)? else {
            return Ok(None);
        };
        // gdsfactory reflects about the **vertical line through the port**
        // (`dmirror_x`), which is `R180` composed with a reflect about the x
        // axis: `R180 . M_y . R(rotation) = R(180 - rotation) . M_y`. Without
        // the 180 the instance comes out the other way round (the `mirror_x` /
        // `mirror_port` samples).
        // A **numeric** mirror is gdsfactory's `dmirror_x(x=ref.x)`, added
        // *after* the placement: the flag starts off and the reflection is
        // applied below, about the instance's own placed vertical line.
        let mirrored = matches!(relative.mirror, gdsf_types::Mirror::Flag(true));
        let mut orientation = Placement {
            angle: if mirrored {
                (180.0 - relative.rotation).rem_euclid(360.0)
            } else {
                relative.rotation
            },
            mirror: mirrored,
            mag: 1.0,
            origin: [0.0, 0.0],
        };
        // The instance's own bbox as it is turned and reflected, before any
        // origin: a bbox edge is set against this.
        let extent = |origin: [f64; 2]| -> [f64; 4] {
            let corners = [
                [f64::from(cell.bbox.min[0]), f64::from(cell.bbox.min[1])],
                [f64::from(cell.bbox.max[0]), f64::from(cell.bbox.min[1])],
                [f64::from(cell.bbox.min[0]), f64::from(cell.bbox.max[1])],
                [f64::from(cell.bbox.max[0]), f64::from(cell.bbox.max[1])],
            ];
            let mut min = [f64::INFINITY; 2];
            let mut max = [f64::NEG_INFINITY; 2];
            for corner in corners {
                let [x, y] = orientation.linear(corner);
                min[0] = min[0].min(x);
                min[1] = min[1].min(y);
                max[0] = max[0].max(x);
                max[1] = max[1].max(y);
            }
            [
                min[0] + origin[0],
                min[1] + origin[1],
                max[0] + origin[0],
                max[1] + origin[1],
            ]
        };
        let mut origin = [0.0, 0.0];
        if let Some(port) = &relative.port {
            // The instance's own port, resolved through `instance_port` so a
            // port naming an array reference's **element** (`o2_1_3`) is offset.
            //
            let Some(found) = self.instance_port(module, instance, port)? else {
                return Ok(None);
            };
            let [x, y] =
                orientation.linear([f64::from(found.position[0]), f64::from(found.position[1])]);
            origin = [-x, -y];
        }
        // Microns to database units: the store's own units, or the project's
        // default 1 nm grid when none are recorded yet (the adapter's UNITS).
        let scale = self.units().map_or(1000.0, |units| units.dbu_per_um());
        let value = |coordinate: &gdsf_types::Coordinate, axis: usize| -> Option<f64> {
            match coordinate {
                gdsf_types::Coordinate::Value(value) => Some(value * scale),
                gdsf_types::Coordinate::Anchor { instance, anchor } => {
                    self.anchor_value(module, placements, instance, anchor, axis)
                }
            }
        };
        for (key, axis) in [(&relative.x, 0usize), (&relative.y, 1)] {
            if let Some(coordinate) = key {
                let Some(offset) = value(coordinate, axis) else {
                    return Ok(None);
                };
                origin[axis] += offset;
            }
        }
        for (key, edge) in [
            (&relative.xmin, 0usize),
            (&relative.xmax, 2),
            (&relative.ymin, 1),
            (&relative.ymax, 3),
        ] {
            if let Some(coordinate) = key {
                let Some(edge_value) = value(coordinate, edge % 2) else {
                    return Ok(None);
                };
                let axis = edge % 2;
                let extent = extent(origin);
                origin[axis] += edge_value - extent[edge];
            }
        }
        origin[0] += relative.dx * scale;
        origin[1] += relative.dy * scale;
        // A numeric `mirror` reflects about the vertical line through the placed
        // instance's own x (`dmirror_x(x=ref.x)`); gdsfactory ignores the value.
        // The whole placement reflects, so the bbox stays centred there and the
        // transform's mirror toggles.
        if matches!(relative.mirror, gdsf_types::Mirror::OwnAxis(_)) {
            let [xmin, _, xmax, _] = extent(origin);
            let centre = (xmin + xmax) / 2.0;
            origin[0] = 2.0 * centre - origin[0];
            orientation.angle = (180.0 - orientation.angle).rem_euclid(360.0);
            orientation.mirror = !orientation.mirror;
        }
        let placement = Placement {
            origin,
            ..orientation
        }
        .snapped();
        let [x, y] = placement.grid_origin();
        Ok(Some(gdsf_types::Placement {
            origin: [x, y],
            strans: placement.strans(),
        }))
    }

    /// The value a coordinate reads from another instance's anchor: its port's
    /// world position, or a bbox keyword (`east`/`north`/`west`/`south` and the
    /// corner points `ne`, `sw`, …) of its placed bounds. `None` when the instance is not placed or the anchor unknown.
    ///
    fn anchor_value(
        &self,
        module: &Module,
        placements: &std::collections::BTreeMap<String, gdsf_types::Placement>,
        instance: &str,
        anchor: &str,
        axis: usize,
    ) -> Option<f64> {
        let item = module
            .body
            .instances
            .iter()
            .find(|item| item.name == instance)?;
        let cell = self.realized_cell(item.definition, &item.params).ok()??;
        let at = placements.get(instance)?;
        let strans = at.strans.unwrap_or_default();
        let transform = Transform::from_strans(&strans, at.origin);
        if let Some(port) = cell.ports.iter().find(|item| item.name == anchor) {
            let [x, y] = transform.apply(port.position);
            return Some(if axis == 0 { x } else { y });
        }
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for corner in [
            cell.bbox.min,
            [cell.bbox.max[0], cell.bbox.min[1]],
            [cell.bbox.min[0], cell.bbox.max[1]],
            cell.bbox.max,
        ] {
            let [x, y] = transform.apply(corner);
            min[0] = min[0].min(x);
            min[1] = min[1].min(y);
            max[0] = max[0].max(x);
            max[1] = max[1].max(y);
        }
        let [x0, y0, x1, y1] = [min[0], min[1], max[0], max[1]];
        let mid = |a: f64, b: f64| (a + b) / 2.0;
        let point = match anchor {
            "west" => return Some(x0),
            "east" => return Some(x1),
            "south" => return Some(y0),
            "north" => return Some(y1),
            "center" | "cc" => [mid(x0, x1), mid(y0, y1)],
            "ce" => [x1, mid(y0, y1)],
            "cw" => [x0, mid(y0, y1)],
            "nc" => [mid(x0, x1), y1],
            "sc" => [mid(x0, x1), y0],
            "ne" => [x1, y1],
            "nw" => [x0, y1],
            "se" => [x1, y0],
            "sw" => [x0, y0],
            _ => return None,
        };
        Some(point[axis])
    }

    /// Composes a module's layout facet into a cell: every placed
    /// instance becomes a reference to its realized child cell under its layout
    /// transform, and every route becomes either a boundary per segment (the
    /// polygon materializer) or, when
    /// `component_routes` names one for it, a [`RouteMaterialization`]. `None`
    /// when nothing is placed or routed.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn compose_layout(&self, module: &Module, name: &str) -> Result<Option<Cell>, SdkError> {
        self.compose_layout_with(module, name, &std::collections::BTreeMap::new())
    }

    /// Like [`Session::compose_layout`], but a net named in `component_routes`
    /// contributes that materialization instead of swept polygons.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn compose_layout_with(
        &self,
        module: &Module,
        name: &str,
        component_routes: &std::collections::BTreeMap<String, RouteMaterialization>,
    ) -> Result<Option<Cell>, SdkError> {
        // Layout composition is per wire: buses and taps expand once here.
        let module = &module.bus_blast();
        let library = self.library()?;
        // A connection places its instance: an instance the
        // netlist does not place explicitly is anchored to its already-placed
        // partner's port, in net order.
        //
        let mut derived: std::collections::BTreeMap<String, gdsf_types::Placement> =
            std::collections::BTreeMap::new();
        // A relative placement the netlist writes as a coordinate — its own
        // port's origin, a bbox edge, or another instance's anchor — is
        // resolved first, to a fixpoint because one may read another's anchor. An instance whose relative placement asks
        // for no coordinate is left to its connection.
        //
        let mut changed = true;
        while changed {
            changed = false;
            let mut placed = module.placements(true);
            placed.extend(derived.iter().map(|(name, at)| (name.clone(), *at)));
            for item in &module.body.instances {
                if placed.contains_key(&item.name) {
                    continue;
                }
                let Some(relative) = item.relative.as_ref() else {
                    continue;
                };
                if relative.places_nothing() {
                    continue;
                }
                if let Some(placement) =
                    self.relative_placement(module, &item.name, relative, &placed)?
                {
                    derived.insert(item.name.clone(), placement);
                    changed = true;
                }
            }
        }
        // The derived placements are the composition's own, and the routing
        // asks for a **placed** port: `module_port` reads
        // each instance's layout placement, so fold them in before anything does. Without this a net whose ends are placed **relatively**
        // — a `.pic.yml` placement with a `port:` or an `instance,anchor`
        // coordinate — resolved no port and the routing refused it.
        //
        let merged = (!derived.is_empty()).then(|| {
            let mut merged = module.clone();
            for (name, at) in &derived {
                merged.instance_mut(name).unwrap().layout = Some(*at);
            }
            merged
        });
        let module = merged.as_ref().unwrap_or(module);
        // A **virtual** instance is connectivity only: it is neither placed nor
        // drawn, so it takes no part in deriving a
        // placement or in the composed elements.
        //
        let virtuals: std::collections::BTreeSet<&str> = module
            .body
            .instances
            .iter()
            .filter(|item| item.virtual_)
            .map(|item| item.name.as_str())
            .collect();
        let any_unplaced = module
            .body
            .instances
            .iter()
            .any(|item| !item.layout.is_some()); // A net a route covers is **drawn**, not derived: gdsfactory's routes
                                                 // run between ports that are already placed and place nothing
                                                 // themselves.
                                                 //
        let mut routed = Vec::new();
        for graph in module.layout.networks.values() {
            let endpoints: Vec<_> = graph
                .edges
                .iter()
                .flat_map(|edge| [&edge.from, &edge.to])
                .filter_map(|endpoint| match endpoint {
                    gdsf_types::Endpoint::Port(Terminal::Port { instance, port }) => {
                        Some((endpoint, (instance.as_str(), port.as_str())))
                    }
                    _ => None,
                })
                .collect();
            for (index, (a, names_a)) in endpoints.iter().enumerate() {
                for (b, names_b) in endpoints.iter().skip(index + 1) {
                    if names_a != names_b && graph.connected(a, b) {
                        routed.push((*names_a, *names_b));
                    }
                }
            }
        }
        for net in module.body.nets.iter().filter(|_| any_unplaced) {
            let ends: Vec<(&String, &String)> = net
                .terminals
                .iter()
                .filter_map(|terminal| match terminal {
                    Terminal::Port { instance, port } => Some((instance, port)),
                    _ => None,
                })
                .collect();
            if ends.len() < 2 {
                continue;
            }
            if virtuals.contains(ends[0].0.as_str()) || virtuals.contains(ends[1].0.as_str()) {
                continue;
            }
            let covered = routed.iter().any(|(a, b)| {
                let first = (ends[0].0.as_str(), ends[0].1.as_str());
                let second = (ends[1].0.as_str(), ends[1].1.as_str());
                (first == *a && second == *b) || (first == *b && second == *a)
            });
            if covered {
                continue;
            }
            let placement_of = |name: &str| {
                module
                    .instance(name)
                    .and_then(|instance| instance.layout.as_ref())
                    .cloned()
                    .or_else(|| derived.get(name).cloned())
            };
            let (unplaced, unplaced_port, placed, placed_port, placed_at) =
                match (placement_of(ends[0].0), placement_of(ends[1].0)) {
                    (Some(at), None) => (ends[1].0, ends[1].1, ends[0].0, ends[0].1, at),
                    (None, Some(at)) => (ends[0].0, ends[0].1, ends[1].0, ends[1].1, at),
                    _ => continue,
                };
            if let Some(derivation) = self.connection_placement(
                module,
                unplaced,
                unplaced_port,
                placed,
                placed_port,
                &placed_at,
            )? {
                derived.insert(unplaced.clone(), derivation);
            }
        }
        // A **root** — an instance no placing net moves and no placement or
        // relative placement names — sits at the origin, as gdsfactory's does.
        //
        if any_unplaced {
            let linked: std::collections::BTreeSet<&str> = module
                .body
                .nets
                .iter()
                .flat_map(|net| net.terminals.iter())
                .filter_map(|terminal| match terminal {
                    Terminal::Port { instance, .. } => Some(instance.as_str()),
                    _ => None,
                })
                .collect();
            for item in &module.body.instances {
                let relative = item.relative.as_ref();
                let placed = item.layout.is_some() || derived.contains_key(&item.name);
                let routed_only = linked.contains(item.name.as_str())
                    && routed
                        .iter()
                        .all(|(a, b)| a.0 != item.name && b.0 != item.name);
                if item.virtual_
                    || placed
                    || relative.is_some_and(|relative| !relative.places_nothing())
                    || (linked.contains(item.name.as_str()) && !routed_only)
                {
                    continue;
                }
                derived.insert(
                    item.name.clone(),
                    gdsf_types::Placement {
                        origin: [0, 0],
                        strans: None,
                    },
                );
            }
        }
        let mut elements = Vec::new();
        // The child cells this compose resolved, so the reference library below
        // includes the ones a running build has staged but not published: a composed netlist references its instances the way
        // a cell references its children.
        let mut referenced: std::collections::BTreeMap<String, Cell> =
            std::collections::BTreeMap::new();
        for instance in &module.body.instances {
            if instance.virtual_ {
                continue;
            }
            let Some(placement) = instance
                .layout
                .as_ref()
                .or_else(|| derived.get(&instance.name))
            else {
                continue;
            };
            // A layout with a hole is worse than an error: the caller would
            // store and show a circuit that silently omits an instance.
            let Some(child) = self.realized_cell(instance.definition, &instance.params)? else {
                return Err(SdkError::Unrealized(instance.name.clone()));
            };
            // A child the store does not already hold (staged in the running
            // build) goes into the reference library by name.
            if library.cell_by_name(&child.name).is_none() {
                referenced.insert(child.name.clone(), child.clone());
            }
            // An instance whose `Array` is not 1x1 is an **array reference**: one reference, repeated in a grid by its own
            // placement. gdsfactory's `Aref`, and what a `.pic.yml` `array:`
            // block is — never a wrapper cell.
            //
            if instance.array.is_single() {
                elements.push(Element::Sref(Sref {
                    elflags: None,
                    plex: None,
                    sname: child.name.clone(),
                    target: Some(child.id),
                    strans: placement.strans,
                    origin: placement.origin,
                    props: Vec::new(),
                    exact: None,
                }));
            } else {
                let dbu = self.units().map_or(1e3, |units| units.dbu_per_um());
                let [column_pitch, row_pitch] = instance.array.pitch_in_dbu(dbu);
                let at = crate::placement::Placement::from_strans(
                    placement.strans.as_ref(),
                    placement.origin,
                );
                elements.push(Element::Aref(gdsf_types::Aref {
                    elflags: None,
                    plex: None,
                    sname: child.name.clone(),
                    target: Some(child.id),
                    strans: placement.strans,
                    colrow: (instance.array.columns, instance.array.rows),
                    xy: crate::component::array_xy_of(
                        &at,
                        instance.array.columns,
                        instance.array.rows,
                        column_pitch,
                        row_pitch,
                    ),
                    props: Vec::new(),
                }));
            }
        }
        // A route materialized as a cell is placed **once**, however many nets
        // name it: one bundle is one cell. The cell is
        // already in the composed frame, so its reference sits at the origin.
        //
        let mut placed_routes = BTreeSet::new();
        let mut append_materialization = |elements: &mut Vec<Element>,
                                          materialization: &RouteMaterialization|
         -> Result<(), SdkError> {
            match materialization {
                RouteMaterialization::Cell(name) => {
                    if placed_routes.insert(name.clone()) {
                        elements.push(Element::Sref(Sref {
                            elflags: None,
                            plex: None,
                            sname: name.clone(),
                            target: self.cell(name)?.map(|cell| cell.id),
                            strans: None,
                            origin: [0, 0],
                            props: Vec::new(),
                            exact: None,
                        }));
                    }
                }
                RouteMaterialization::Placed(placed) => {
                    for (name, at) in placed {
                        elements.push(Element::Sref(Sref {
                            elflags: None,
                            plex: None,
                            sname: name.clone(),
                            target: self.cell(name)?.map(|cell| cell.id),
                            strans: at.strans,
                            origin: at.origin,
                            props: Vec::new(),
                            exact: None,
                        }));
                    }
                }
            }
            Ok(())
        };
        for (name, graph) in &module.layout.networks {
            let net = module
                .body
                .nets
                .iter()
                .find(|net| &net.name == name)
                .ok_or_else(|| SdkError::Routing(format!("unknown net {name:?}")))?;
            graph
                .validate(&net.terminals, true)
                .map_err(SdkError::Routing)?;
            let overridden = component_routes.contains_key(name)
                || (0..graph.edges.len())
                    .any(|edge| component_routes.contains_key(&format!("{name}:{edge}")));
            if !graph.junctions.is_empty() && overridden {
                return Err(SdkError::Routing(format!("net {name:?} has junctions and must use its polygon materializer for every edge")));
            }

            let builtin = !overridden
                && graph
                    .materializer
                    .as_ref()
                    .and_then(builtin_materializer)
                    .is_some();
            let mut ports = std::collections::HashMap::new();
            let mut resolved = Vec::new();
            for terminal in &net.terminals {
                let Some(port) = self.module_port(module, terminal)? else {
                    continue;
                };
                resolved.push(port.cross_section.value().clone());
                ports.insert(terminal.clone(), port);
            }
            if builtin {
                materialization::check_sweep_domains(ports.values())?;
            }
            let profile = if resolved.is_empty() {
                None
            } else {
                // A declared materializer validates its own ends at
                // realization, so a transition
                // between cross-sections is its call, not a compose error;
                // the profile is only the fallback sweep's.
                //
                let declared = graph
                    .materializer
                    .as_ref()
                    .is_some_and(|reference| builtin_materializer(reference).is_none());
                Some(
                    unify_route_profile(&resolved, builtin)
                        .or_else(|| {
                            declared.then(|| {
                                unify_route_profile(&resolved, true)
                                    .unwrap_or_else(|| resolved[0].clone())
                            })
                        })
                        .ok_or_else(|| {
                            let shown: Vec<String> = resolved
                                .iter()
                                .map(|profile| {
                                    format!(
                                        "{} {:?}",
                                        profile.name,
                                        profile
                                            .bands
                                            .iter()
                                            .map(|band| (
                                                band.layer,
                                                band.datatype,
                                                band.min,
                                                band.max
                                            ))
                                            .collect::<Vec<_>>()
                                    )
                                })
                                .collect();
                            SdkError::Routing(format!(
                                "net {name:?} has incompatible port cross-sections: {}",
                                shown.join(" vs ")
                            ))
                        })?,
                )
            };
            // Independent results are copied into the host: no extra route hierarchy.
            if !overridden {
                if let Ok(request) = self.route_materialization_request(module, name) {
                    if let Some(hit) = self.route_materialization(&request)? {
                        if let Some(mut cell) = hit.cell {
                            for element in &mut cell.elements {
                                match element {
                                    Element::Sref(s) => {
                                        s.target =
                                            library.cell_by_name(&s.sname).map(|cell| cell.id)
                                    }
                                    Element::Aref(a) => {
                                        a.target =
                                            library.cell_by_name(&a.sname).map(|cell| cell.id)
                                    }
                                    _ => {}
                                }
                            }
                            elements.extend(cell.elements);
                            continue;
                        }
                    }
                }
            }

            // A precomposed, junction-free route can supply its own geometry,
            // but it cannot bypass compatibility checks on available ports.
            if let Some(materialization) = component_routes.get(name) {
                append_materialization(&mut elements, materialization)?;
                continue;
            }
            let Some(profile) = profile else {
                return Err(SdkError::Routing(format!(
                    "net {name:?} has no resolved port profile"
                )));
            };
            if !graph.junctions.is_empty() {
                let config = self
                    .materializer_at(graph.materializer.as_ref().expect("validated materializer"))?
                    .ok_or_else(|| {
                        SdkError::Routing(format!("net {name:?} has an unresolved materializer"))
                    })?;
                if !config.handles_junctions {
                    return Err(SdkError::Routing(format!(
                        "net {name:?} has junctions but its materializer cannot join"
                    )));
                }
            }
            let anchors =
                |terminal: &Terminal| ports.get(terminal).map(|port| (port.position, port.angle));
            if !graph.junctions.is_empty() {
                graph
                    .validate_geometry(&anchors)
                    .map_err(SdkError::Routing)?;
            }
            let mut polygons = Vec::new();
            for edge in 0..graph.edges.len() {
                if let Some(materialization) = component_routes.get(&format!("{name}:{edge}")) {
                    append_materialization(&mut elements, materialization)?;
                    continue;
                }
                let spine = graph.spine(edge, &anchors).ok_or_else(|| {
                    SdkError::Routing(format!(
                        "net {name:?} edge {edge} has an unresolved endpoint"
                    ))
                })?;
                polygons.extend(
                    extrude(&spine, &profile, None, &[], &[], &[], None, None, &[], None).elements,
                );
            }
            // Overlapping bands at a junction are one physical region per
            // layer; a second tap also materializes the junction-to-junction edge.
            if !graph.junctions.is_empty() {
                crate::boolean::merge_elements(&mut polygons, None);
            }
            elements.extend(polygons);
        }
        // The circuit's interface: a placed interface port sits at its own
        // explicit layout position and outward orientation; an
        // unplaced one promotes the instance port it shares a net with.
        let mut ports = Vec::new();
        for spec in &module.interface.ports {
            if let Some(placed) = spec.layout {
                ports.push(self.interface_terminal(module, spec, placed.position, placed.angle)?);
                continue;
            }
            let partner = module.body.nets.iter().find_map(|net| {
                net.terminals
                    .iter()
                    .any(|terminal| matches!(terminal, Terminal::Interface(port) if port == &spec.name))
                    .then(|| {
                        net.terminals.iter().find_map(|terminal| match terminal {
                            Terminal::Port { instance, port } if spec.cross_section.accepts_source(instance,port) => Some((instance, port)),
                            _ => None,
                        })
                    })
                    .flatten()
            });
            let Some((instance, port)) = partner else {
                if matches!(
                    spec.cross_section,
                    gdsf_types::PortBinding::InheritFrom { .. }
                ) {
                    return Err(SdkError::Routing(format!(
                        "missing explicit source for {}",
                        spec.name
                    )));
                }
                continue;
            };
            let Some(placement) = module
                .instance(instance)
                .and_then(|instance| instance.layout.as_ref())
                .or_else(|| derived.get(instance))
            else {
                continue;
            };
            let Some(placed) = self.placed_instance_port(module, instance, port, placement)? else {
                continue;
            };
            let mut promoted = placed;
            let expected =
                self.interface_terminal(module, spec, promoted.position, promoted.angle)?;
            if expected.cross_section.value() != promoted.cross_section.value()
                || !expected.domain.compatible(promoted.domain)
            {
                return Err(SdkError::Routing(format!(
                    "interface profile disagrees with promoted port {}",
                    spec.name
                )));
            }
            promoted.name = spec.name.clone();
            spec.attributes.apply(&mut promoted);
            // Preserve the promoted pose, but don't borrow producer history
            // from a partner when an explicit or consensus value was chosen.
            promoted.cross_section = expected.cross_section;
            if matches!(spec.cross_section, gdsf_types::PortBinding::Inherit) {
                promoted.info = expected.info;
            }
            ports.push(promoted);
        }
        if elements.is_empty() && ports.is_empty() {
            return Ok(None);
        }
        // The reference library the composed cell is measured against: the
        // store's cells plus the children the running build staged, the composed
        // cell last. `Sref`/`Aref` targets are indices into it, so they are
        // resolved by name once it is assembled.
        let mut all = library.cells().to_vec();
        for child in referenced.values() {
            if all.iter().all(|cell| cell.name != child.name) {
                let mut child = child.clone();
                child.id = CellId::new(u32::try_from(all.len()).unwrap_or(0));
                all.push(child);
            }
        }
        for element in &mut elements {
            match element {
                Element::Sref(sref) => {
                    sref.target = all
                        .iter()
                        .position(|cell| cell.name == sref.sname)
                        .map(|index| CellId::new(u32::try_from(index).unwrap_or(0)));
                }
                Element::Aref(aref) => {
                    aref.target = all
                        .iter()
                        .position(|cell| cell.name == aref.sname)
                        .map(|index| CellId::new(u32::try_from(index).unwrap_or(0)));
                }
                _ => {}
            }
        }
        let cell = Cell {
            id: CellId::new(u32::try_from(all.len()).unwrap_or(0)),
            name: name.to_owned(),
            timestamps: [0; 12],
            elements,
            ports,
            info: gdsf_types::Info::new(),
            bbox: Bbox::EMPTY,
        };
        // The composed cell's own box, from its children's stored boxes and its
        // route polygons. A viewer culls placements by this
        // box, so leaving it empty hides the whole circuit.
        //
        all.push(cell);
        gdsf_types::ingest::compute_bboxes(&mut all)?;
        Ok(Some(all.pop().expect("the composed cell was just pushed")))
    }

    /// The GDS bytes for a module's layout facet: the store's cells
    /// plus a composed top cell of placed instances and route polygons. `None`
    /// when there is nothing to realize.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode failure, or [`SdkError::Export`] on
    /// a write failure.
    pub fn export_layout(&self, module: &Module, name: &str) -> Result<Option<Vec<u8>>, SdkError> {
        self.export_layout_with(module, name, &std::collections::BTreeMap::new())
    }

    /// Like [`Session::export_layout`], but referencing the materialized cells of
    /// the nets named in `component_routes`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure, or
    /// [`SdkError::Export`] if the library cannot be assembled.
    pub fn export_layout_with(
        &self,
        module: &Module,
        name: &str,
        component_routes: &std::collections::BTreeMap<String, RouteMaterialization>,
    ) -> Result<Option<Vec<u8>>, SdkError> {
        let Some(composed) = self.compose_layout_with(module, name, component_routes)? else {
            return Ok(None);
        };
        let library = self.library()?;
        let by_name: BTreeMap<String, Cell> = library
            .cells()
            .iter()
            .map(|cell| (cell.name.clone(), cell.clone()))
            .collect();
        let mut cells = Vec::with_capacity(library.cells().len() + 1);
        for cell in library.cells() {
            if crate::component::cell_has_off_grid_srefs(cell) {
                let mut comp = Component::from_cell(cell.clone());
                comp.flatten_to_grid(false, &mut |target| {
                    by_name
                        .get(target)
                        .cloned()
                        .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
                })?;
                let mut flat = comp.to_cell();
                flat.name.clone_from(&cell.name);
                cells.push(flat);
            } else {
                cells.push(cell.clone());
            }
        }
        cells.push(composed);
        let assembled = Library::from_cells(
            library.name.clone(),
            library.version,
            library.timestamps,
            library.units,
            cells,
        )?;
        Ok(Some(to_gds(&assembled)?))
    }

    /// The GDS bytes for `cell` and the cells it references, with `cell` as the
    /// only top cell. Unlike [`Session::export_layout`], this is a **stored**
    /// cell's closure, for streaming one realization to another viewer.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::NotFound`] when `cell` or a referenced cell is not
    /// in the store, [`SdkError::Db`] on a decode failure, or
    /// [`SdkError::Export`] on a write failure.
    pub fn export_cell_gds(&self, cell: &str) -> Result<Vec<u8>, SdkError> {
        self.export_cell_gds_named(cell, None)
    }

    /// Like [`Session::export_cell_gds`], with parameterized cell names and the
    /// `project` prefix.
    ///
    /// # Errors
    ///
    /// As [`Session::export_cell_gds`].
    ///
    pub fn export_cell_gds_named(
        &self,
        cell: &str,
        project: Option<&str>,
    ) -> Result<Vec<u8>, SdkError> {
        let library = self.cell_export_library(cell)?;
        let options = self.gds_write_options(&library, project)?;
        Ok(gdsf_types::to_gds_with_options(&library, &options)?)
    }

    /// Export one stored cell's referenced closure as OASIS.
    pub fn export_cell_oasis_named(
        &self,
        cell: &str,
        project: Option<&str>,
    ) -> Result<Vec<u8>, SdkError> {
        let library = self.cell_export_library(cell)?;
        let options = self.gds_write_options(&library, project)?;
        Ok(gdsf_types::to_oasis_with_options(&library, &options)?)
    }

    /// Like [`Session::library`], flattening any stored cell's exact off-grid
    /// `Sref`s before GDS/OASIS export.
    fn export_library(&self) -> Result<Library, SdkError> {
        let library = self.library()?;
        if !library
            .cells()
            .iter()
            .any(crate::component::cell_has_off_grid_srefs)
        {
            return Ok(library);
        }
        let by_name: BTreeMap<String, Cell> = library
            .cells()
            .iter()
            .map(|cell| (cell.name.clone(), cell.clone()))
            .collect();
        let mut cells = Vec::with_capacity(library.cells().len());
        for cell in library.cells() {
            if crate::component::cell_has_off_grid_srefs(cell) {
                let mut comp = Component::from_cell(cell.clone());
                comp.flatten_to_grid(false, &mut |target| {
                    by_name
                        .get(target)
                        .cloned()
                        .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
                })?;
                let mut flat = comp.to_cell();
                flat.name.clone_from(&cell.name);
                cells.push(flat);
            } else {
                cells.push(cell.clone());
            }
        }
        Ok(Library::from_cells(
            library.name.clone(),
            library.version,
            library.timestamps,
            library.units,
            cells,
        )?)
    }

    fn cell_export_library(&self, cell: &str) -> Result<Library, SdkError> {
        let library = self.library()?;
        let by_name: BTreeMap<&str, &Cell> = library
            .cells()
            .iter()
            .map(|cell| (cell.name.as_str(), cell))
            .collect();
        if !by_name.contains_key(cell) {
            return Err(SdkError::NotFound(cell.to_owned()));
        }
        let referenced = |cell: &Cell| -> Vec<String> {
            cell.elements
                .iter()
                .filter_map(|element| match element {
                    Element::Sref(sref) => Some(sref.sname.clone()),
                    Element::Aref(aref) => Some(aref.sname.clone()),
                    _ => None,
                })
                .collect()
        };
        let mut cells = Vec::new();
        let mut included = BTreeSet::new();
        let mut pending = vec![cell.to_owned()];
        while let Some(name) = pending.pop() {
            if !included.insert(name.clone()) {
                continue;
            }
            let found = by_name
                .get(name.as_str())
                .ok_or_else(|| SdkError::NotFound(name.clone()))?;
            let cell_to_write = if crate::component::cell_has_off_grid_srefs(found) {
                let mut comp = Component::from_cell((*found).clone());
                comp.flatten_to_grid(false, &mut |target| {
                    by_name
                        .get(target)
                        .map(|c| (*c).clone())
                        .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
                })?;
                let mut flat = comp.to_cell();
                flat.name.clone_from(&found.name);
                flat
            } else {
                (*found).clone()
            };
            pending.extend(referenced(&cell_to_write));
            cells.push(cell_to_write);
        }
        for (index, cell) in cells.iter_mut().enumerate() {
            cell.id = CellId::new(u32::try_from(index).expect("cell count fits u32"));
        }
        let assembled = Library::from_cells(
            library.name.clone(),
            library.version,
            library.timestamps,
            library.units,
            cells,
        )?;
        Ok(assembled)
    }
}

/// What resolution reads: a session's snapshot, or a write transaction's own
/// view, so a transaction can stage and publish in one go.
trait Reads {
    fn factories_named(&self, kind: DefinitionKind, name: &str) -> Result<Vec<String>, DbError>;
    fn factory(&self, id: DefinitionId) -> Result<Option<FactoryRecord>, DbError>;
    fn revision(
        &self,
        factory: DefinitionId,
        fingerprint: CodeHash,
    ) -> Result<Option<DefinitionMeta>, DbError>;
    fn artifact(&self, id: CellKey) -> Result<Option<Artifact>, DbError>;
    fn artifact_head(&self, id: CellKey) -> Result<Option<(Artifact, Vec<u8>)>, DbError>;
    fn artifact_exists(&self, id: CellKey) -> Result<bool, DbError>;
    fn artifact_deps(&self, id: CellKey) -> Result<Option<ArtifactDeps>, DbError>;
    fn candidates(&self, factory: DefinitionId, call: CellKey) -> Result<Vec<CellKey>, DbError>;
    fn cell(&self, name: &str) -> Result<Option<StoredCell>, DbError>;
    fn cell_exists(&self, name: &str) -> Result<bool, DbError>;
}

macro_rules! impl_reads {
    ($ty:ty) => {
        impl Reads for $ty {
            fn factories_named(
                &self,
                kind: DefinitionKind,
                name: &str,
            ) -> Result<Vec<String>, DbError> {
                <$ty>::factories_named(self, kind, name)
            }
            fn factory(&self, id: DefinitionId) -> Result<Option<FactoryRecord>, DbError> {
                <$ty>::factory(self, id)
            }
            fn revision(
                &self,
                factory: DefinitionId,
                fingerprint: CodeHash,
            ) -> Result<Option<DefinitionMeta>, DbError> {
                <$ty>::revision(self, factory, fingerprint)
            }
            fn artifact(&self, id: CellKey) -> Result<Option<Artifact>, DbError> {
                <$ty>::artifact(self, id)
            }
            fn artifact_head(&self, id: CellKey) -> Result<Option<(Artifact, Vec<u8>)>, DbError> {
                <$ty>::artifact_head(self, id)
            }
            fn artifact_exists(&self, id: CellKey) -> Result<bool, DbError> {
                <$ty>::artifact_exists(self, id)
            }
            fn artifact_deps(&self, id: CellKey) -> Result<Option<ArtifactDeps>, DbError> {
                <$ty>::artifact_deps(self, id)
            }
            fn candidates(
                &self,
                factory: DefinitionId,
                call: CellKey,
            ) -> Result<Vec<CellKey>, DbError> {
                <$ty>::candidates(self, factory, call)
            }
            fn cell(&self, name: &str) -> Result<Option<StoredCell>, DbError> {
                <$ty>::cell(self, name)
            }
            fn cell_exists(&self, name: &str) -> Result<bool, DbError> {
                <$ty>::cell_exists(self, name)
            }
        }
    };
}

impl_reads!(gdsf_db::Session<'_>);
impl_reads!(gdsf_db::WriteTxn<'_>);

/// Resolution and staging over a [`Reads`], against a [`Current`].
struct Resolver<'a, R: Reads> {
    reads: &'a R,
    current: &'a Current,
}

/// Inputs observed during the execution of one factory body.
#[derive(Default)]
pub struct StageInputs<'a> {
    /// Artifacts whose values were used, including non-placement reads.
    pub consumed: &'a [CellKey],
    /// Revisions used without a result, e.g. a failed optional factory.
    pub revisions: &'a [(DefinitionId, CodeHash)],
    /// Files fingerprinted from the bytes actually passed to the reader.
    pub files: &'a [FileInput],
    /// Short names resolved during this call.
    pub bindings: &'a [NameBinding],
}

/// Whether [`Params::resolve_lenient`] on `schema` would return a set equal to
/// `params`, without allocating that set.
fn params_resolve_to_itself(schema: &[gdsf_types::ParamSpec], params: &Params) -> bool {
    for (name, _) in params.iter() {
        if !schema.iter().any(|spec| spec.name == name) {
            // `resolve_lenient` refuses the whole set, and `canonicalize`
            // falls back to cloning `params` unchanged.
            return true;
        }
    }
    let mut same = true;
    for spec in schema {
        match params.get(&spec.name) {
            Some(value) => {
                let (accepted, unchanged) = match (spec.ty, value) {
                    (ParamType::Float, ParamValue::Int(_)) => (true, false),
                    (ParamType::Int, ParamValue::Float(float))
                        if float.fract() == 0.0 && float.abs() < 9.0e15 =>
                    {
                        (true, false)
                    }
                    _ => (spec.ty.accepts(value), true),
                };
                if !accepted {
                    // A type mismatch is also refused as a whole, leaving the
                    // fallback clone.
                    return true;
                }
                same &= unchanged;
            }
            None => {
                if spec.default.is_some() {
                    same = false;
                }
            }
        }
    }
    same
}

fn file_is_current(input: &FileInput) -> bool {
    let Some(expected) = input.digest else {
        return false;
    };
    let path = std::path::Path::new(&input.path);
    path.is_file()
        && std::fs::read(path).is_ok_and(|bytes| gdsf_scan::fingerprint::digest(&bytes) == expected)
}

impl<R: Reads> Resolver<'_, R> {
    /// The fingerprint the resolver holds current for `factory`: the one its
    /// [`Current`] names, else (when it falls back) the factory's latest.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn fingerprint(&self, factory: DefinitionId) -> Result<Option<CodeHash>, SdkError> {
        if let Some(fingerprint) = self.current.revisions.get(&factory) {
            return Ok(Some(*fingerprint));
        }
        // Even a file measurement that publishes no imported structures
        // depends on the decoder in this executable.
        let (decoder, revision) = component::import::decoder();
        if factory == decoder {
            return Ok(Some(revision));
        }
        if !self.current.fallback_to_latest {
            return Ok(None);
        }
        Ok(self.reads.factory(factory)?.map(|record| record.latest))
    }

    /// The current revision's declaration of `factory`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn current_revision(&self, factory: DefinitionId) -> Result<Option<DefinitionMeta>, SdkError> {
        let Some(fingerprint) = self.fingerprint(factory)? else {
            return Ok(None);
        };
        if let Some(meta) = self.current.schemas.get(&factory) {
            if meta.code_hash == fingerprint {
                return Ok(Some(meta.clone()));
            }
        }
        Ok(self.reads.revision(factory, fingerprint)?)
    }

    /// `params` resolved against the current revision's schema, so omitted
    /// defaults name the same call. Unchanged when the
    /// factory or its schema is unknown.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn canonical_params(&self, factory: DefinitionId, params: &Params) -> Result<Params, SdkError> {
        Ok(self.canonical_params_cow(factory, params)?.into_owned())
    }

    /// [`Self::canonical_params`], borrowing `params` when it is already
    /// canonical, as calls from the Python boundary usually are.
    fn canonical_params_cow<'a>(
        &self,
        factory: DefinitionId,
        params: &'a Params,
    ) -> Result<Cow<'a, Params>, SdkError> {
        let Some(fingerprint) = self.fingerprint(factory)? else {
            return self.canonicalize_cow(None, params, 0);
        };
        if let Some(meta) = self.current.schemas.get(&factory) {
            if meta.code_hash == fingerprint {
                return self.canonicalize_cow(Some(&meta.params), params, 0);
            }
        }
        let schema = self
            .reads
            .revision(factory, fingerprint)?
            .map(|meta| meta.params);
        self.canonicalize_cow(schema.as_deref(), params, 0)
    }

    fn canonicalize_cow<'a>(
        &self,
        schema: Option<&[gdsf_types::ParamSpec]>,
        params: &'a Params,
        depth: usize,
    ) -> Result<Cow<'a, Params>, SdkError> {
        if self.canonicalize_unchanged(schema, params, depth)? {
            return Ok(Cow::Borrowed(params));
        }
        Ok(Cow::Owned(self.canonicalize(schema, params, depth)?))
    }

    /// Whether [`Self::canonicalize`] would return `params` unchanged, without
    /// cloning it.
    fn canonicalize_unchanged(
        &self,
        schema: Option<&[gdsf_types::ParamSpec]>,
        params: &Params,
        depth: usize,
    ) -> Result<bool, SdkError> {
        if let Some(schema) = schema {
            if !params_resolve_to_itself(schema, params) {
                return Ok(false);
            }
        }
        if depth > 16 {
            return Ok(true);
        }
        for (_, value) in params.iter() {
            let reference = match value {
                ParamValue::Cell(reference) | ParamValue::CrossSection(reference) => reference,
                _ => continue,
            };
            if reference.is_builtin() {
                continue;
            }
            let schema = self
                .current_revision(definition_id(&reference.definition))?
                .map(|meta| meta.params);
            if !self.canonicalize_unchanged(schema.as_deref(), &reference.params, depth + 1)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// `params` resolved against `schema` (when known), with every reference
    /// parameter's own parameters canonicalized against its factory's current
    /// schema, so `strip(width=1)` and `strip(width=1.0)` name one call.
    fn canonicalize(
        &self,
        schema: Option<&[gdsf_types::ParamSpec]>,
        params: &Params,
        depth: usize,
    ) -> Result<Params, SdkError> {
        let mut out = match schema {
            Some(schema) => {
                Params::resolve_lenient(schema, params).unwrap_or_else(|_| params.clone())
            }
            None => params.clone(),
        };
        if depth > 16 {
            return Ok(out);
        }
        let names: Vec<String> = out
            .iter()
            .filter(|(_, value)| matches!(value, ParamValue::Cell(_) | ParamValue::CrossSection(_)))
            .map(|(name, _)| name.to_owned())
            .collect();
        if names.is_empty() {
            return Ok(out);
        }
        for name in names {
            let value = match out.get(&name) {
                Some(ParamValue::Cell(reference)) => (true, reference.clone()),
                Some(ParamValue::CrossSection(reference)) => (false, reference.clone()),
                _ => continue,
            };
            let (is_cell, mut reference) = value;
            if reference.is_builtin() {
                continue;
            }
            let schema = self
                .current_revision(definition_id(&reference.definition))?
                .map(|meta| meta.params);
            reference.params =
                self.canonicalize(schema.as_deref(), &reference.params, depth + 1)?;
            out.set(
                name,
                if is_cell {
                    ParamValue::Cell(reference)
                } else {
                    ParamValue::CrossSection(reference)
                },
            );
        }
        Ok(out)
    }

    /// Whether every input `artifact` recorded is the fingerprint this session
    /// holds current.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn is_current(&self, artifact: &Artifact) -> Result<bool, SdkError> {
        self.is_current_parts(&artifact.inputs, &artifact.bindings, &artifact.files)
    }

    /// Whether an artifact's dependency-only view is current.
    fn is_current_deps(&self, deps: &ArtifactDeps) -> Result<bool, SdkError> {
        self.is_current_parts(&deps.inputs, &deps.bindings, &deps.files)
    }

    fn is_current_parts(
        &self,
        inputs: &[(DefinitionId, CodeHash)],
        bindings: &[NameBinding],
        files: &[FileInput],
    ) -> Result<bool, SdkError> {
        // Older measurement-only builds recorded the bytes but no decoder.
        // A matching file digest alone cannot validate their port values.
        if !files.is_empty() && !inputs.contains(&component::import::decoder()) {
            return Ok(false);
        }
        for (factory, fingerprint) in inputs {
            if self.fingerprint(*factory)? != Some(*fingerprint) {
                return Ok(false);
            }
        }
        if let Some(scope) = &self.current.factory_scope {
            for binding in bindings {
                let same = match binding {
                    NameBinding::Factory {
                        kind,
                        name,
                        candidates,
                    } => {
                        use gdsf_types::FactoryKind;
                        let stored = match kind {
                            FactoryKind::Cell => self
                                .reads
                                .factories_named(DefinitionKind::Primitive, name)?,
                            FactoryKind::Profile => self
                                .reads
                                .factories_named(DefinitionKind::CrossSection, name)?,
                            FactoryKind::Materializer => self
                                .reads
                                .factories_named(DefinitionKind::Materializer, name)?,
                            FactoryKind::Model(_) => Vec::new(),
                        };
                        scope.select(kind, name, stored) == *candidates
                    }
                    NameBinding::QualifiedCell { name, present } => {
                        let leaf = gdsf_types::conventions::leaf(name);
                        let live = scope
                            .live
                            .cells
                            .get(leaf)
                            .is_some_and(|cells| cells.contains(name));
                        let found =
                            live || self.reads.factory(definition_id(name))?.is_some_and(
                                |record| {
                                    record.kind == DefinitionKind::Primitive && record.name == *name
                                },
                            );
                        found == *present
                    }
                    NameBinding::ScopedProfile {
                        prefix,
                        name,
                        candidates,
                    } => {
                        let stored = self
                            .reads
                            .factories_named(DefinitionKind::CrossSection, name)?;
                        scope.scoped_profiles(name, prefix, stored) == *candidates
                    }
                };
                if !same {
                    return Ok(false);
                }
            }
        }
        Ok(files.iter().all(file_is_current))
    }

    /// Whether every recorded factory revision in `inputs` is the current one.
    fn inputs_current(&self, inputs: &[(DefinitionId, CodeHash)]) -> Result<bool, SdkError> {
        for (factory, fingerprint) in inputs {
            if self.fingerprint(*factory)? != Some(*fingerprint) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn resolve_canonical(
        &self,
        factory: DefinitionId,
        canonical: &Params,
    ) -> Result<Option<(CellKey, Artifact)>, SdkError> {
        // Newest first: a call's latest build is the likeliest current.
        let candidates = self
            .reads
            .candidates(factory, call_key(factory, self.current.context, canonical))?;
        for id in candidates.into_iter().rev() {
            if let Some(artifact) = self.reads.artifact(id)? {
                if self.is_current(&artifact)? {
                    return Ok(Some((id, artifact)));
                }
            }
        }
        Ok(None)
    }

    fn resolve_canonical_head_at(
        &self,
        factory: DefinitionId,
        call: CellKey,
    ) -> Result<Option<(CellKey, Artifact, Vec<u8>)>, SdkError> {
        let candidates = self.reads.candidates(factory, call)?;
        for id in candidates.into_iter().rev() {
            if let Some((artifact, tail)) = self.reads.artifact_head(id)? {
                if self.is_current(&artifact)? {
                    return Ok(Some((id, artifact, tail)));
                }
            }
        }
        Ok(None)
    }

    /// [`Session::lookup`], reading a hit's cell only when `with_cell`.
    fn find(
        &self,
        build: &Build,
        factory: DefinitionId,
        params: &Params,
        with_cell: bool,
    ) -> Result<Option<Hit>, SdkError> {
        let canonical = self.canonical_params_cow(factory, params)?;
        let call = call_key(factory, self.current.context, &canonical);
        for staged in build.candidates(factory, call) {
            if self.is_current(&staged.artifact)? {
                return Ok(Some(Hit {
                    id: staged.id,
                    artifact: staged.artifact.clone(),
                    cell: if with_cell { staged.cell.clone() } else { None },
                }));
            }
        }
        let Some((id, artifact)) = self.resolve_canonical(factory, &canonical)? else {
            return Ok(None);
        };
        let cell = match &artifact.payload {
            Payload::Cell if with_cell => {
                let Some(record) = self.reads.factory(factory)? else {
                    return Ok(None);
                };
                // An artifact whose cell is gone is no hit: rebuild it.
                match self
                    .reads
                    .cell(&cell_name(&record.name, id))?
                    .map(|stored| stored.cell)
                {
                    Some(cell) => Some(cell),
                    None => return Ok(None),
                }
            }
            _ => None,
        };
        Ok(Some(Hit { id, artifact, cell }))
    }

    /// [`Session::lookup_head`], decoding the artifact without its circuit
    /// and reading a hit's cell only when `with_cell`.
    fn find_head(
        &self,
        build: &Build,
        factory: DefinitionId,
        params: &Params,
        with_cell: bool,
    ) -> Result<Option<HeadHit>, SdkError> {
        let canonical = self.canonical_params_cow(factory, params)?;
        let call = call_key(factory, self.current.context, &canonical);
        self.find_head_at(build, factory, call, with_cell)
    }

    fn find_head_at(
        &self,
        build: &Build,
        factory: DefinitionId,
        call: CellKey,
        with_cell: bool,
    ) -> Result<Option<HeadHit>, SdkError> {
        for staged in build.candidates(factory, call) {
            if self.is_current(&staged.artifact)? {
                let mut artifact = staged.artifact.clone();
                let circuit = artifact.circuit.take();
                return Ok(Some(HeadHit {
                    id: staged.id,
                    artifact,
                    circuit: HitCircuit::Decoded(circuit),
                    cell: if with_cell { staged.cell.clone() } else { None },
                }));
            }
        }
        let Some((id, artifact, tail)) = self.resolve_canonical_head_at(factory, call)? else {
            return Ok(None);
        };
        let cell = match artifact.payload {
            Payload::Cell if with_cell => {
                let Some(record) = self.reads.factory(factory)? else {
                    return Ok(None);
                };
                match self
                    .reads
                    .cell(&cell_name(&record.name, id))?
                    .map(|stored| stored.cell)
                {
                    Some(cell) => Some(cell),
                    None => return Ok(None),
                }
            }
            _ => None,
        };
        Ok(Some(HeadHit {
            id,
            artifact,
            circuit: HitCircuit::Encoded(tail),
            cell,
        }))
    }

    /// The id [`Self::find`] resolves `factory` at `params` to, validating
    /// stored candidates from their dependency-only view.
    fn find_id(
        &self,
        build: &Build,
        factory: DefinitionId,
        params: &Params,
    ) -> Result<Option<CellKey>, SdkError> {
        let canonical = self.canonical_params_cow(factory, params)?;
        let call = call_key(factory, self.current.context, &canonical);
        for staged in build.candidates(factory, call) {
            if self.is_current(&staged.artifact)? {
                return Ok(Some(staged.id));
            }
        }
        let candidates = self.reads.candidates(factory, call)?;
        for id in candidates.into_iter().rev() {
            if let Some(deps) = self.reads.artifact_deps(id)? {
                if self.is_current_deps(&deps)? {
                    return Ok(Some(id));
                }
            }
        }
        Ok(None)
    }

    /// Stages what a factory produced in `build` and returns its artifact id. `meta` is the producing revision; `consumed` the
    /// artifacts the factory consumed while running (its nested calls).
    ///
    /// The store adds what it can see from the result itself: every placed
    /// cell that is an artifact, and the artifact each port's cross-section
    /// and each reference parameter resolves to. A reference that resolves to
    /// no artifact still records its factory's current revision as an input,
    /// so a changed factory invalidates the result either way. `inputs` is the
    /// producing revision plus every consumed artifact's inputs.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    fn stage(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        params: &Params,
        output: Output,
        inputs: StageInputs<'_>,
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        let resolved = self.canonicalize(Some(&meta.params), params, 0)?;
        self.stage_resolved(build, meta, resolved, output, inputs, in_memory)
    }

    /// [`Self::stage`] with the parameters already in hand: canonicalize them
    /// in place when they already are, otherwise through the schema.
    fn stage_owned(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        params: Params,
        output: Output,
        inputs: StageInputs<'_>,
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        let resolved = if self.canonicalize_unchanged(Some(&meta.params), &params, 0)? {
            params
        } else {
            self.canonicalize(Some(&meta.params), &params, 0)?
        };
        self.stage_resolved(build, meta, resolved, output, inputs, in_memory)
    }

    fn stage_resolved(
        &self,
        build: &mut Build,
        meta: &DefinitionMeta,
        resolved: Params,
        output: Output,
        inputs: StageInputs<'_>,
        in_memory: &std::collections::HashMap<String, Cell>,
    ) -> Result<CellKey, SdkError> {
        let StageInputs {
            consumed,
            bindings,
            files,
            revisions,
        } = inputs;
        // The bare (undeclared) children this component holds are readable for
        // the rest of the build.
        for (name, cell) in in_memory {
            build.remember_plain_ref(name, cell);
        }
        let mut consumed: BTreeSet<CellKey> = consumed.iter().copied().collect();
        let mut extra = revisions.to_vec();
        // Reading a port can affect the result without placing its cell.
        // FileInput also covers callback sources, so do not guess file kinds
        // from extensions. The dependency propagates to cached parents.
        if !files.is_empty() {
            extra.push(component::import::decoder());
        }
        // Containers preserve the reference's call, not its realized revision.
        // A consumer can measure a nested argument without placing it.
        fn collect_references<'a>(value: &'a ParamValue, out: &mut Vec<&'a Reference>) {
            match value {
                ParamValue::CrossSection(reference) | ParamValue::Cell(reference) => {
                    out.push(reference);
                }
                ParamValue::Sequence(items) => {
                    for item in items {
                        collect_references(item, out);
                    }
                }
                ParamValue::Map(entries) => {
                    for item in entries.values() {
                        collect_references(item, out);
                    }
                }
                _ => {}
            }
        }
        let mut references = Vec::new();
        for (_, value) in resolved.iter() {
            collect_references(value, &mut references);
        }
        for id in &consumed {
            if build.get(*id).is_none() && !self.reads.artifact_exists(*id)? {
                return Err(SdkError::ForeignReference(format!(
                    "artifact {:016x}",
                    id.0
                )));
            }
        }
        if let Output::Cell(cell) | Output::Realized(cell, _) = &output {
            let mut seen = std::collections::HashSet::new();
            self.placed_artifacts(build, in_memory, cell, &mut consumed, &mut seen)?;
            // Physical output bindings are not recipes. Producers are consumed at construction.
        }
        for reference in references {
            // A built-in profile is `gdsf-types`' own, with no factory.
            if reference.is_builtin() {
                continue;
            }
            let factory = definition_id(&reference.definition);
            if let Some(id) = self.find_id(build, factory, &reference.params)? {
                consumed.insert(id);
            } else if let Some(fingerprint) = self.fingerprint(factory)? {
                extra.push((factory, fingerprint));
            }
        }
        let consumed: Vec<CellKey> = consumed.into_iter().collect();
        extra.sort_unstable_by_key(|(factory, fingerprint)| (factory.0, fingerprint.0));
        extra.dedup();
        let mut bindings: BTreeSet<_> = bindings.iter().cloned().collect();
        // A cached parent skips the entire subtree. It must therefore
        // validate even a file read several calls below it.
        let mut files: BTreeSet<_> = files.iter().cloned().collect();
        let mut inputs: Vec<(DefinitionId, CodeHash)> = Vec::with_capacity(extra.len() + 1);
        inputs.push((meta.id, meta.code_hash));
        inputs.extend_from_slice(&extra);
        for id in &consumed {
            if let Some(staged) = build.get(*id) {
                files.extend(staged.artifact.files.iter().cloned());
                bindings.extend(staged.artifact.bindings.iter().cloned());
                inputs.extend_from_slice(&staged.artifact.inputs);
            } else if let Some(deps) = self.reads.artifact_deps(*id)? {
                files.extend(deps.files);
                bindings.extend(deps.bindings);
                inputs.extend_from_slice(&deps.inputs);
            }
        }
        inputs.sort_unstable_by_key(|(factory, fingerprint)| (factory.0, fingerprint.0));
        inputs.dedup();
        let (payload, cell, circuit) = match output {
            Output::Cell(cell) => (Payload::Cell, Some(cell), None),
            Output::Realized(cell, circuit) => (Payload::Cell, Some(cell), Some(circuit)),
            Output::CrossSection(profile) => (Payload::CrossSection(profile), None, None),
            Output::Materializer(config) => (Payload::Materializer(config), None, None),
            Output::Simulation { format, bytes } => {
                (Payload::Simulation { format, bytes }, None, None)
            }
        };
        let artifact = Artifact {
            factory: meta.id,
            revision: meta.code_hash,
            context: self.current.context,
            params: resolved,
            consumed,
            inputs,
            files: files.into_iter().collect(),
            extra,
            bindings: bindings.into_iter().collect(),
            payload,
            circuit,
        };
        let id = artifact.id();
        let cell = cell.map(|mut cell| {
            cell.name = cell_name(&meta.name, id);
            cell
        });
        build.push(meta, Staged { id, artifact, cell });
        Ok(id)
    }

    /// The artifacts `cell` places, looking **through** placed cells that are
    /// not artifacts (a route cell, an imported cell) to what they place. An
    /// artifact-named target that neither the build nor the store holds, and
    /// that no plain cell is named, is refused: it was built against another
    /// store.
    fn placed_artifacts(
        &self,
        build: &Build,
        in_memory: &std::collections::HashMap<String, Cell>,
        cell: &Cell,
        consumed: &mut BTreeSet<CellKey>,
        seen: &mut std::collections::HashSet<String>,
    ) -> Result<(), SdkError> {
        for element in &cell.elements {
            let target = match element {
                Element::Sref(sref) => &sref.sname,
                Element::Aref(aref) => &aref.sname,
                _ => continue,
            };
            if seen.contains(target) {
                continue;
            }
            seen.insert(target.clone());
            if let Some((_, key)) = parse_cell_name(target) {
                // Its cell must be there too, under this name: publish checks
                // the same, so a renamed placement fails here, not later.
                let staged = build.get(key).is_some_and(|staged| {
                    staged
                        .cell
                        .as_ref()
                        .is_some_and(|cell| &cell.name == target)
                });
                if staged || (self.reads.artifact_exists(key)? && self.reads.cell_exists(target)?) {
                    consumed.insert(key);
                    continue;
                }
            }
            match self.reads.cell(target)? {
                Some(plain) => {
                    self.placed_artifacts(build, in_memory, &plain.cell, consumed, seen)?
                }
                // A bare (undeclared) child the parent holds in memory: its
                // own placements follow it.
                None => match in_memory.get(target).or_else(|| build.plain(target)) {
                    Some(cell) => self.placed_artifacts(build, in_memory, cell, consumed, seen)?,
                    // A placed cell the store does not hold would publish a
                    // dangling reference.
                    None => return Err(SdkError::ForeignReference(target.clone())),
                },
            }
        }
        Ok(())
    }
    /// Flattens `component`, resolving each referenced cell by name from the
    /// running `build` first, then the store. The result
    /// keeps the component's dependencies, so the flattened children remain
    /// inputs. `merge` unions the baked boundaries per layer.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn flatten(
        &self,
        build: &Build,
        component: &Component,
        merge: bool,
    ) -> Result<Component, SdkError> {
        let mut result = component.clone();
        let in_memory = component.in_memory();
        result.flatten_with(
            &mut |target: &str| {
                if let Some(cell) = in_memory.get(target) {
                    return Ok(cell.clone());
                }
                if let Some(cell) = build.plain(target) {
                    return Ok(cell.clone());
                }
                if let Some((_, key)) = parse_cell_name(target) {
                    if let Some(staged) = build.get(key) {
                        if let Some(cell) = &staged.cell {
                            if cell.name == target {
                                return Ok(cell.clone());
                            }
                        }
                    }
                }
                self.reads
                    .cell(target)?
                    .map(|stored| stored.cell)
                    .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
            },
            merge,
        )?;
        Ok(result)
    }

    /// Fractionally flattens one reference of `component`.
    /// Resolving a reference is the same as for [`Resolver::flatten`].
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither the
    /// build nor the store holds; [`SdkError::Component`] for a stale handle.
    pub fn flatten_reference(
        &self,
        build: &Build,
        component: &Component,
        id: crate::InstanceId,
        levels: usize,
    ) -> Result<Component, SdkError> {
        let mut result = component.clone();
        let in_memory = component.in_memory();
        result.flatten_reference_with(id, levels, &mut |target: &str| {
            if let Some(cell) = in_memory.get(target) {
                return Ok(cell.clone());
            }
            if let Some(cell) = build.plain(target) {
                return Ok(cell.clone());
            }
            if let Some((_, key)) = parse_cell_name(target) {
                if let Some(staged) = build.get(key) {
                    if let Some(cell) = &staged.cell {
                        if cell.name == target {
                            return Ok(cell.clone());
                        }
                    }
                }
            }
            self.reads
                .cell(target)?
                .map(|stored| stored.cell)
                .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
        })?;
        Ok(result)
    }

    /// Applies `apply` to every placed child of `component` and to the
    /// component itself, each child through a **modified copy**. Resolving a reference is the same as for
    /// [`Resolver::flatten`]: the component's remembered cells first, then the
    /// running build, then the store.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn layer_op_recursive(
        &self,
        build: &Build,
        component: &mut Component,
        apply: &mut dyn FnMut(&mut Component),
    ) -> Result<(), SdkError> {
        // The remembered cells are read while the component is written, so take
        // a copy of the map first.
        let in_memory = component.in_memory().clone();
        component.layer_op_recursive(
            &mut |target: &str| {
                if let Some(cell) = in_memory.get(target) {
                    return Ok(cell.clone());
                }
                if let Some(cell) = build.plain(target) {
                    return Ok(cell.clone());
                }
                if let Some((_, key)) = parse_cell_name(target) {
                    if let Some(staged) = build.get(key) {
                        if let Some(cell) = &staged.cell {
                            if cell.name == target {
                                return Ok(cell.clone());
                            }
                        }
                    }
                }
                self.reads
                    .cell(target)?
                    .map(|stored| stored.cell)
                    .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
            },
            apply,
        )
    }

    /// Flattens an off-grid component **to the grid**:
    /// flattens it (no merge) and snaps its ports, so the
    /// result is an ordinary integer component. Resolving a reference is the
    /// same as for [`Resolver::flatten`].
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::ForeignReference`] when a reference names a cell neither
    /// the build nor the store holds.
    pub fn flatten_to_grid(
        &self,
        build: &Build,
        component: &Component,
        keep_exact: bool,
    ) -> Result<Component, SdkError> {
        let mut result = component.clone();
        let in_memory = component.in_memory();
        result.flatten_to_grid(keep_exact, &mut |target: &str| {
            if let Some(cell) = in_memory.get(target) {
                return Ok(cell.clone());
            }
            if let Some(cell) = build.plain(target) {
                return Ok(cell.clone());
            }
            if let Some((_, key)) = parse_cell_name(target) {
                if let Some(staged) = build.get(key) {
                    if let Some(cell) = &staged.cell {
                        if cell.name == target {
                            return Ok(cell.clone());
                        }
                    }
                }
            }
            self.reads
                .cell(target)?
                .map(|stored| stored.cell)
                .ok_or_else(|| SdkError::ForeignReference(target.to_owned()))
        })?;
        Ok(result)
    }
}

/// An all-or-nothing mutation of a project.
pub struct Transaction<'env> {
    inner: gdsf_db::WriteTxn<'env>,
    current: std::sync::Arc<Current>,
    /// Revision rows known to exist in this transaction's view.
    known_revisions: BTreeSet<(DefinitionId, CodeHash)>,
    /// Factory rows known in this transaction's view.
    known_factories: BTreeMap<DefinitionId, FactoryRecord>,
}

impl Transaction<'_> {
    /// Registers a factory revision: writes the
    /// revision if the store does not hold it, and the factory row if it is new
    /// or its latest pointer names another revision. Returns whether anything
    /// was written; re-registering an unchanged factory writes nothing.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn register(&mut self, meta: &DefinitionMeta) -> Result<bool, SdkError> {
        let mut wrote = false;
        let revision = (meta.id, meta.code_hash);
        if !self.known_revisions.contains(&revision) {
            if self.inner.revision(meta.id, meta.code_hash)?.is_none() {
                self.inner.put_revision(meta)?;
                wrote = true;
            }
            self.known_revisions.insert(revision);
        }
        let record = FactoryRecord {
            id: meta.id,
            name: meta.name.clone(),
            kind: meta.kind,
            latest: meta.code_hash,
        };
        let same = match self.known_factories.get(&meta.id) {
            Some(known) => known == &record,
            None => match self.inner.factory(meta.id)? {
                Some(existing) => {
                    let same = existing == record;
                    self.known_factories.insert(meta.id, existing);
                    same
                }
                None => false,
            },
        };
        if !same {
            self.inner.put_factory(&record)?;
            self.known_factories.insert(meta.id, record);
            wrote = true;
        }
        Ok(wrote)
    }

    /// Writes a revision the store does not hold, creating the factory row if
    /// there is none, **without** moving an existing latest pointer: a publish
    /// makes its artifacts' revisions exist; only a declaration says "latest".
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn ensure_revision(&mut self, meta: &DefinitionMeta) -> Result<(), SdkError> {
        let revision = (meta.id, meta.code_hash);
        if !self.known_revisions.contains(&revision) {
            if self.inner.revision(meta.id, meta.code_hash)?.is_none() {
                self.inner.put_revision(meta)?;
            }
            self.known_revisions.insert(revision);
        }
        if !self.known_factories.contains_key(&meta.id) {
            match self.inner.factory(meta.id)? {
                Some(existing) => {
                    self.known_factories.insert(meta.id, existing);
                }
                None => {
                    self.register(meta)?;
                }
            }
        }
        Ok(())
    }

    /// Writes one process structure, under its
    /// content fingerprint. An entry is immutable, so the caller writes one
    /// only when it is new.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn put_process(
        &mut self,
        kind: ProcessKind,
        fingerprint: u64,
        bytes: &[u8],
    ) -> Result<(), SdkError> {
        Ok(self.inner.put_process(kind, fingerprint, bytes)?)
    }

    /// Writes a process binding, by context id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn put_context(&mut self, id: ContextId, record: &ContextRecord) -> Result<(), SdkError> {
        Ok(self.inner.put_context(id.0, record)?)
    }

    /// Registers a definition: [`Transaction::register`], for callers that
    /// declare circuits and other factories by schema.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn put_definition(&mut self, meta: &DefinitionMeta) -> Result<(), SdkError> {
        self.register(meta)?;
        Ok(())
    }

    /// A factory's latest registered revision, read **inside** the
    /// transaction.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn definition(&self, id: DefinitionId) -> Result<Option<DefinitionMeta>, SdkError> {
        Ok(match self.inner.factory(id)? {
            Some(record) => self.inner.revision(id, record.latest)?,
            None => None,
        })
    }

    /// Publishes a build's staged artifacts: each revision
    /// they name is made to exist, then each artifact not already held is
    /// written with its cell and listed as a candidate of its call. An
    /// artifact the store already holds is left as it is: it is immutable.
    /// Returns how many artifacts were new.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an encode or environment failure.
    pub fn publish(&mut self, build: &Build) -> Result<usize, SdkError> {
        for meta in build.revisions.values() {
            self.ensure_revision(meta)?;
        }
        let mut new = 0;
        let empty_memory = std::collections::HashMap::new();
        let mut placed = BTreeSet::new();
        let mut seen = std::collections::HashSet::new();
        for staged in &build.staged {
            // What it consumed and what it places must still be held — a
            // cleanup may have run since it was staged — or nothing of the
            // build is published. Earlier staged artifacts are already written here.
            for consumed in &staged.artifact.consumed {
                if build.get(*consumed).is_none() && !self.inner.artifact_exists(*consumed)? {
                    return Err(SdkError::ForeignReference(format!(
                        "artifact {:016x}",
                        consumed.0
                    )));
                }
            }
            if let Some(cell) = &staged.cell {
                // Every placed cell is held, and what it reaches through plain
                // cells is still what was consumed: a plain cell replaced since
                // staging may now place another artifact.
                placed.clear();
                seen.clear();
                let resolver = Resolver {
                    reads: &self.inner,
                    current: &self.current,
                };
                resolver.placed_artifacts(build, &empty_memory, cell, &mut placed, &mut seen)?;
                if let Some(other) = placed
                    .iter()
                    .find(|key| !staged.artifact.consumed.contains(key))
                {
                    return Err(SdkError::ForeignReference(format!(
                        "artifact {:016x}, placed through a cell replaced since staging",
                        other.0
                    )));
                }
            }
            if self.inner.artifact_exists(staged.id)? {
                // Built again: it becomes the newest candidate.
                self.inner.add_candidate(
                    staged.artifact.factory,
                    staged.artifact.call_key(),
                    staged.id,
                )?;
                continue;
            }
            if let Some(cell) = &staged.cell {
                self.inner.put_cell(cell, InsertPolicy::Force)?;
            }
            self.inner.put_artifact(staged.id, &staged.artifact)?;
            self.inner.add_candidate(
                staged.artifact.factory,
                staged.artifact.call_key(),
                staged.id,
            )?;
            new += 1;
        }
        Ok(new)
    }

    /// Builds and publishes one cell artifact in this transaction: `cell` as
    /// produced by `definition`'s revision `code_hash` at `params`, its
    /// consumed artifacts derived from what it places and the profiles its
    /// ports sit on, resolved against the project's [`Current`]. Returns the
    /// artifact id, the key its cell is named for.
    ///
    /// A factory call that builds a tree publishes it through a [`Build`]
    /// instead; this is for a caller that produced one cell, such as a host
    /// composing a circuit.
    ///
    /// # Errors
    ///
    /// [`SdkError::DefinitionNotFound`] when the store does not hold that
    /// revision, or [`SdkError::Db`] on a decode or environment failure.
    pub fn realize(
        &mut self,
        definition: DefinitionId,
        code_hash: CodeHash,
        params: &Params,
        cell: &Cell,
    ) -> Result<CellKey, SdkError> {
        let Some(meta) = self.inner.revision(definition, code_hash)? else {
            return Err(SdkError::DefinitionNotFound(definition));
        };
        let mut build = Build::new();
        let id = Resolver {
            reads: &self.inner,
            current: &self.current,
        }
        .stage(
            &mut build,
            &meta,
            params,
            Output::Cell(cell.clone()),
            StageInputs::default(),
            &std::collections::HashMap::new(),
        )?;
        self.publish(&build)?;
        Ok(id)
    }

    /// Like [`Transaction::realize`], but also stores the circuit the cell
    /// recorded, so a store read projects it without
    /// re-running the factory. A host's circuit composition uses it; a
    /// pcell's Python build does the same through `Output::Realized`.
    ///
    ///
    /// # Errors
    ///
    /// [`SdkError::DefinitionNotFound`] when the store does not hold that
    /// revision, or [`SdkError::Db`] on a decode or environment failure.
    pub fn realize_recorded(
        &mut self,
        definition: DefinitionId,
        code_hash: CodeHash,
        params: &Params,
        cell: &Cell,
        recorded: gdsf_types::RecordedCircuit,
    ) -> Result<CellKey, SdkError> {
        self.realize_recorded_with_consumed(definition, code_hash, params, cell, recorded, &[])
    }

    /// Record a composition together with independent materializations it copied.
    #[allow(clippy::too_many_arguments)]
    pub fn realize_recorded_with_consumed(
        &mut self,
        definition: DefinitionId,
        code_hash: CodeHash,
        params: &Params,
        cell: &Cell,
        recorded: gdsf_types::RecordedCircuit,
        consumed: &[CellKey],
    ) -> Result<CellKey, SdkError> {
        let Some(meta) = self.inner.revision(definition, code_hash)? else {
            return Err(SdkError::DefinitionNotFound(definition));
        };
        let mut build = Build::new();
        let id = Resolver {
            reads: &self.inner,
            current: &self.current,
        }
        .stage(
            &mut build,
            &meta,
            params,
            Output::Realized(cell.clone(), recorded),
            StageInputs {
                consumed,
                ..StageInputs::default()
            },
            &std::collections::HashMap::new(),
        )?;
        self.publish(&build)?;
        Ok(id)
    }

    /// Removes one artifact with the cell it holds and its candidacy:
    /// explicit removal, never a side effect of building.
    /// Returns whether it was present.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn forget_artifact(&mut self, id: CellKey) -> Result<bool, SdkError> {
        let Some(artifact) = self.inner.artifact(id)? else {
            return Ok(false);
        };
        let call = artifact.call_key();
        let remaining: Vec<CellKey> = self
            .inner
            .candidates(artifact.factory, call)?
            .into_iter()
            .filter(|candidate| *candidate != id)
            .collect();
        self.inner.delete_call(artifact.factory, call)?;
        for candidate in remaining {
            self.inner
                .add_candidate(artifact.factory, call, candidate)?;
        }
        if artifact.payload == Payload::Cell {
            if let Some(record) = self.inner.factory(artifact.factory)? {
                self.inner.delete_cell(&cell_name(&record.name, id))?;
            }
        }
        self.inner.delete_artifact(id)?;
        // A check record links the artifact it checked, so it
        // goes with it.
        self.inner.delete_checks_for(id)?;
        Ok(true)
    }

    /// Removes one realization: [`Transaction::forget_artifact`] for an
    /// artifact of `definition`.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn forget_realization(
        &mut self,
        definition: DefinitionId,
        key: CellKey,
    ) -> Result<bool, SdkError> {
        match self.inner.artifact(key)? {
            Some(artifact) if artifact.factory == definition => self.forget_artifact(key),
            _ => Ok(false),
        }
    }

    /// Writes a check record under its key. A record is
    /// rewritable, so this replaces one already there.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn put_check(&mut self, record: &CheckRecord) -> Result<(), SdkError> {
        self.inner.put_check(record)?;
        Ok(())
    }

    /// A check record, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn check(
        &self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<Option<CheckRecord>, SdkError> {
        Ok(self.inner.check(checked, kind, input_hash)?)
    }

    /// Every check record, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn checks(&self) -> Result<Vec<CheckRecord>, SdkError> {
        Ok(self.inner.checks()?)
    }

    /// The check records for one artifact, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn checks_for(&self, checked: CellKey) -> Result<Vec<CheckRecord>, SdkError> {
        Ok(self.inner.checks_for(checked)?)
    }

    /// Removes a check record, returning whether one was present.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn delete_check(
        &mut self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<bool, SdkError> {
        Ok(self.inner.delete_check(checked, kind, input_hash)?)
    }

    /// Removes every artifact of `definition` at `params` (resolved against its
    /// latest revision's schema), whatever revision made it. Returns how many
    /// went.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn forget(&mut self, definition: DefinitionId, params: &Params) -> Result<usize, SdkError> {
        let resolved = match self.definition(definition)? {
            Some(meta) => {
                Params::resolve_lenient(&meta.params, params).unwrap_or_else(|_| params.clone())
            }
            None => params.clone(),
        };
        let candidates = self.inner.candidates(
            definition,
            call_key(definition, self.current.context, &resolved),
        )?;
        let mut went = 0;
        for id in candidates {
            if self.forget_artifact(id)? {
                went += 1;
            }
        }
        Ok(went)
    }

    /// Removes a factory with **everything built from it**: its revisions, its
    /// artifacts and every artifact whose inputs name it (so nothing left
    /// consumes what went), with the cells they hold. Returns how many artifacts went.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn forget_definition(&mut self, definition: DefinitionId) -> Result<usize, SdkError> {
        let mut ids: Vec<CellKey> = Vec::new();
        for (_, _, candidates) in self.inner.calls()? {
            for id in candidates {
                let depends = self.inner.artifact(id)?.is_some_and(|artifact| {
                    artifact.factory == definition
                        || artifact
                            .inputs
                            .iter()
                            .any(|(input, _)| *input == definition)
                });
                if depends {
                    ids.push(id);
                }
            }
        }
        let mut went = 0;
        let mut gone = BTreeSet::new();
        for id in ids {
            if self.forget_artifact(id)? {
                went += 1;
                gone.insert(id);
            }
        }
        // A content-addressed plain cell (a route) that placed one of them,
        // or placed such a cell, goes too: whatever placed it was built from
        // this factory as well.
        let mut addressed = Vec::new();
        for name in self.inner.names()? {
            // Only names of the shape are decoded and hashed.
            if !is_content_addressed(&name) {
                continue;
            }
            if let Some(stored) = self.inner.cell(&name)? {
                if is_content_addressed_cell(&name, &stored.cell) {
                    addressed.push((name, stored.cell));
                }
            }
        }
        let mut gone_cells: BTreeSet<String> = BTreeSet::new();
        loop {
            let before = gone_cells.len();
            for (name, cell) in &addressed {
                if gone_cells.contains(name) {
                    continue;
                }
                let places_gone = placed_names(cell).any(|target| {
                    gone_cells.contains(target)
                        || parse_cell_name(target).is_some_and(|(_, key)| gone.contains(&key))
                });
                if places_gone {
                    gone_cells.insert(name.clone());
                }
            }
            if gone_cells.len() == before {
                break;
            }
        }
        for name in &gone_cells {
            self.inner.delete_cell(name)?;
        }
        self.inner.delete_factory(definition)?;
        self.known_factories.remove(&definition);
        self.known_revisions
            .retain(|(factory, _)| *factory != definition);
        Ok(went)
    }

    /// Inserts a new cell, failing if the name already exists.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] if the cell exists or on an environment
    /// failure.
    pub fn insert_cell(&mut self, cell: &Cell) -> Result<u64, SdkError> {
        reject_reserved(&cell.name)?;
        Ok(self.inner.put_cell(cell, InsertPolicy::Insert)?)
    }

    /// Inserts or overwrites a cell unconditionally.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn save_cell(&mut self, cell: &Cell) -> Result<u64, SdkError> {
        reject_reserved(&cell.name)?;
        if self.reject_placed(&cell.name, Some(cell))? {
            return Ok(self.inner.version(&cell.name)?.unwrap_or_default());
        }
        Ok(self.inner.put_cell(cell, InsertPolicy::Force)?)
    }

    /// Refuses to replace a plain cell a published result places: the result
    /// is immutable, and so must be what it places.
    ///
    /// Writing the same content again is no replacement: it returns `true`, and
    /// the caller writes nothing. `replacement` is `None` for a removal.
    fn reject_placed(&self, name: &str, replacement: Option<&Cell>) -> Result<bool, SdkError> {
        let Some(stored) = self.inner.cell(name)? else {
            return Ok(false);
        };
        // Placed by a published result directly, or through plain cells,
        // as staging looks through them.
        let mut placed = false;
        let mut stack = vec![name.to_owned()];
        let mut seen = BTreeSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            for parent in self.inner.parents_of(&current)? {
                match parse_cell_name(&parent) {
                    Some((_, key)) if self.inner.artifact(key)?.is_some() => {
                        placed = true;
                        break;
                    }
                    _ => stack.push(parent),
                }
            }
            if placed {
                break;
            }
        }
        if !placed {
            return Ok(false);
        }
        match replacement {
            Some(cell) if same_content(&stored.cell, cell) => Ok(true),
            _ => Err(SdkError::PlacedCell(name.to_owned())),
        }
    }

    /// Loads a cell, applies `edit`, and saves it, replacing only if the stored
    /// version still matches what was loaded. Concurrent edits are therefore
    /// refused rather than silently overwritten. Returns the new version.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::NotFound`] if the cell is absent, or
    /// [`SdkError::Db`] on a version conflict or environment failure.
    pub fn update_cell<F>(&mut self, name: &str, edit: F) -> Result<u64, SdkError>
    where
        F: FnOnce(&mut Cell),
    {
        let stored = self
            .inner
            .cell(name)?
            .ok_or_else(|| SdkError::NotFound(name.to_owned()))?;
        let mut cell = stored.cell;
        edit(&mut cell);
        if self.reject_placed(name, Some(&cell))? {
            return Ok(stored.version);
        }
        Ok(self
            .inner
            .put_cell(&cell, InsertPolicy::ReplaceIfVersion(stored.version))?)
    }

    /// Deletes a cell.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on a decode or environment failure.
    pub fn delete_cell(&mut self, name: &str) -> Result<bool, SdkError> {
        // An artifact's cell must not be orphaned here; a pure orphan cell (no
        // artifact vouches for it) may be swept.
        if let Some((_, key)) = parse_cell_name(name) {
            if self.inner.artifact(key)?.is_some() {
                return Err(SdkError::ReservedCellName(name.to_owned()));
            }
        }
        // Nor may a plain cell a published result places go.
        self.reject_placed(name, None)?;
        Ok(self.inner.delete_cell(name)?)
    }

    /// Records library units.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn set_units(&mut self, units: Units) -> Result<(), SdkError> {
        self.inner.set_units(units)?;
        Ok(())
    }

    /// Commits all changes atomically.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn commit(self) -> Result<(), SdkError> {
        // A transaction that wrote nothing commits nothing: no revision, no
        // fsync.
        if self.inner.is_dirty() {
            self.inner.commit()?;
        } else {
            self.inner.abort()?;
        }
        Ok(())
    }

    /// Discards all changes.
    ///
    /// # Errors
    ///
    /// Returns [`SdkError::Db`] on an environment failure.
    pub fn abort(self) -> Result<(), SdkError> {
        self.inner.abort()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdsf_types::{ParamSpec, ParamType, ParamValue};
    use quickcheck_macros::quickcheck;

    struct NoReads;

    impl Reads for NoReads {
        fn factories_named(&self, _: DefinitionKind, _: &str) -> Result<Vec<String>, DbError> {
            Ok(Vec::new())
        }
        fn factory(&self, _: DefinitionId) -> Result<Option<FactoryRecord>, DbError> {
            Ok(None)
        }
        fn revision(
            &self,
            _: DefinitionId,
            _: CodeHash,
        ) -> Result<Option<DefinitionMeta>, DbError> {
            Ok(None)
        }
        fn artifact(&self, _: CellKey) -> Result<Option<Artifact>, DbError> {
            Ok(None)
        }
        fn artifact_head(&self, _: CellKey) -> Result<Option<(Artifact, Vec<u8>)>, DbError> {
            Ok(None)
        }
        fn artifact_exists(&self, _: CellKey) -> Result<bool, DbError> {
            Ok(false)
        }
        fn artifact_deps(&self, _: CellKey) -> Result<Option<ArtifactDeps>, DbError> {
            Ok(None)
        }
        fn candidates(&self, _: DefinitionId, _: CellKey) -> Result<Vec<CellKey>, DbError> {
            Ok(Vec::new())
        }
        fn cell(&self, _: &str) -> Result<Option<StoredCell>, DbError> {
            Ok(None)
        }
        fn cell_exists(&self, _: &str) -> Result<bool, DbError> {
            Ok(false)
        }
    }

    fn params(pairs: &[(&str, ParamValue)]) -> Params {
        let mut out = Params::new();
        for (name, value) in pairs {
            out.set(*name, value.clone());
        }
        out
    }

    #[test]
    fn canonical_fast_path_matches_the_schema_resolution() {
        let schema = vec![
            ParamSpec {
                name: "width".into(),
                ty: ParamType::Float,
                default: None,
            },
            ParamSpec {
                name: "count".into(),
                ty: ParamType::Int,
                default: Some(ParamValue::Int(1)),
            },
            ParamSpec {
                name: "note".into(),
                ty: ParamType::Any,
                default: None,
            },
        ];
        let reads = NoReads;
        let current = Current::default();
        let resolver = Resolver {
            reads: &reads,
            current: &current,
        };
        let cases = [
            params(&[
                ("width", ParamValue::Float(2.0)),
                ("count", ParamValue::Int(2)),
            ]),
            params(&[("width", ParamValue::Int(2)), ("count", ParamValue::Int(2))]),
            params(&[
                ("width", ParamValue::Float(2.0)),
                ("count", ParamValue::Float(2.0)),
            ]),
            params(&[
                ("width", ParamValue::Float(2.0)),
                ("count", ParamValue::Float(2.5)),
            ]),
            params(&[("width", ParamValue::Str("wide".into()))]),
            params(&[("unknown", ParamValue::Int(1))]),
            params(&[("note", ParamValue::Sequence(vec![ParamValue::Int(1)]))]),
            params(&[
                ("width", ParamValue::Float(2.0)),
                ("count", ParamValue::Int(2)),
                ("note", ParamValue::Bool(true)),
            ]),
        ];
        for case in &cases {
            let canonical = resolver.canonicalize(Some(&schema), case, 0).unwrap();
            let fast = resolver
                .canonicalize_unchanged(Some(&schema), case, 0)
                .unwrap();
            assert_eq!(fast, canonical == *case, "case: {:?}", case.summary());
            let cow = resolver.canonicalize_cow(Some(&schema), case, 0).unwrap();
            assert_eq!(cow.as_ref(), &canonical);
        }
    }

    #[test]
    fn canonical_fast_path_keeps_builtin_references_borrowed() {
        let schema = vec![ParamSpec {
            name: "cross_section".into(),
            ty: ParamType::CrossSection,
            default: None,
        }];
        let mut reference = Reference::builtin(1, 0, 500);
        reference.definition = gdsf_types::definition::BUILTIN_CROSS_SECTION.to_owned();
        let case = params(&[("cross_section", ParamValue::CrossSection(reference))]);
        let reads = NoReads;
        let current = Current::default();
        let resolver = Resolver {
            reads: &reads,
            current: &current,
        };
        let cow = resolver.canonicalize_cow(Some(&schema), &case, 0).unwrap();
        assert!(matches!(cow, Cow::Borrowed(_)));
    }

    /// The allocation-free canonicalization check agrees with the full
    /// canonicalizer for arbitrary schemas, values and nested references.
    #[quickcheck]
    fn qc_canonical_fast_path_matches_schema_resolution(
        specs: Vec<(u8, bool)>,
        values: Vec<(u8, u8, i64)>,
    ) -> bool {
        let ty = |code: u8| match code % 10 {
            0 => ParamType::Int,
            1 => ParamType::Float,
            2 => ParamType::Str,
            3 => ParamType::Bool,
            4 => ParamType::CrossSection,
            5 => ParamType::Cell,
            6 => ParamType::Sequence,
            7 => ParamType::Any,
            8 => ParamType::Map,
            _ => ParamType::Layer,
        };
        let default_for = |ty: ParamType| match ty {
            ParamType::Int => ParamValue::Int(3),
            ParamType::Float => ParamValue::Float(2.5),
            ParamType::Str => ParamValue::Str("d".into()),
            ParamType::Bool => ParamValue::Bool(true),
            ParamType::CrossSection | ParamType::Cell => ParamValue::Str("s".into()),
            ParamType::Sequence => ParamValue::Sequence(Vec::new()),
            ParamType::Any => ParamValue::Int(1),
            ParamType::Map => ParamValue::Map(BTreeMap::new()),
            ParamType::Layer => ParamValue::Str("l".into()),
        };
        let schema: Vec<ParamSpec> = specs
            .into_iter()
            .take(4)
            .enumerate()
            .map(|(index, (code, has_default))| {
                let ty = ty(code);
                ParamSpec {
                    name: format!("p{index}"),
                    ty,
                    default: has_default.then(|| default_for(ty)),
                }
            })
            .collect();
        let mut params = Params::new();
        for (key_code, value_code, data) in values.into_iter().take(5) {
            let key = if key_code % 5 == 4 {
                "extra".to_owned()
            } else {
                format!("p{}", key_code % 4)
            };
            let bounded = i64::from(u8::try_from(data.rem_euclid(100)).unwrap());
            let reference = |definition: &str, data: i64| {
                let mut nested = Params::new();
                match data.rem_euclid(3) {
                    0 => {}
                    1 => {
                        nested.set("inner", ParamValue::Int(2));
                    }
                    _ => {
                        nested.set("inner", ParamValue::Float(2.0));
                    }
                }
                Reference::new(definition, nested)
            };
            let value = match value_code % 10 {
                0 => ParamValue::None,
                1 => ParamValue::Int(data.rem_euclid(100)),
                2 if data.rem_euclid(2) == 0 => ParamValue::Float(bounded as f64),
                2 => ParamValue::Float(bounded as f64 + 0.5),
                3 => ParamValue::Str(format!("s{data}")),
                4 => ParamValue::Bool(data.rem_euclid(2) == 0),
                5 => ParamValue::Sequence(vec![
                    ParamValue::Int(data.rem_euclid(7)),
                    ParamValue::Float(1.25),
                    ParamValue::Str("x".into()),
                ]),
                6 => ParamValue::Map(BTreeMap::from([("k".to_owned(), ParamValue::Int(1))])),
                7 => {
                    let definition = if data.rem_euclid(4) == 0 {
                        gdsf_types::definition::BUILTIN_CROSS_SECTION
                    } else {
                        "demo.ref"
                    };
                    ParamValue::CrossSection(reference(definition, data))
                }
                8 => {
                    let definition = if data.rem_euclid(4) == 0 {
                        gdsf_types::definition::BUILTIN_CROSS_SECTION
                    } else {
                        "demo.ref"
                    };
                    ParamValue::Cell(reference(definition, data))
                }
                _ => ParamValue::Str("layer1".into()),
            };
            params.set(key, value);
        }
        let ref_id = gdsf_types::definition_id("demo.ref");
        let meta = DefinitionMeta::new(
            "demo.ref",
            DefinitionKind::Primitive,
            vec![ParamSpec {
                name: "inner".into(),
                ty: ParamType::Float,
                default: Some(ParamValue::Float(2.0)),
            }],
            CodeHash(1),
        );
        let mut revisions = Revisions::new();
        revisions.insert(ref_id, meta.code_hash);
        let current = Current {
            revisions: std::sync::Arc::new(revisions),
            fallback_to_latest: false,
            schemas: std::sync::Arc::new(BTreeMap::from([(ref_id, meta)])),
            ..Current::default()
        };
        let reads = NoReads;
        let resolver = Resolver {
            reads: &reads,
            current: &current,
        };
        let Ok(canonical) = resolver.canonicalize(Some(&schema), &params, 0) else {
            return false;
        };
        let Ok(unchanged) = resolver.canonicalize_unchanged(Some(&schema), &params, 0) else {
            return false;
        };
        let Ok(cow) = resolver.canonicalize_cow(Some(&schema), &params, 0) else {
            return false;
        };
        unchanged == (canonical == params)
            && cow.as_ref() == &canonical
            && matches!(cow, Cow::Borrowed(_)) == unchanged
    }
}
