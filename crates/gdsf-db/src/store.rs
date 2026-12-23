//! The durable store: sessions, versions, insert policies, and indexes.
//!
//! Built on a memory-mapped, transactional key/value environment (LMDB). The
//! environment gives us, without hand-rolling a file format:
//!
//! - a single on-disk store with a small lock sidecar,
//! - all-or-nothing commits,
//! - readers on a consistent snapshot that never block the writer (and across
//!   processes on one machine),
//! - crash safety: an interrupted write leaves the last committed state.
//!
//! Cells are keyed by name. Each stored value is a `u64` version prefix
//! followed by the columnar encoding from [`crate::encode`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::backend::{Backend, ReadView, SeedRows, Table, WriteView};
use crate::encode::{decode_cell, encode_cell, EncodeError};
use crate::spatial::SpatialIndex;
use gdsf_types::{
    Artifact, ArtifactDeps, Bbox, Cell, CellId, CellKey, CheckKind, CheckRecord, CodeHash,
    ContextId, ContextRecord, DefinitionId, DefinitionKind, DefinitionMeta, Element, FactoryRecord,
    FileInput, Library, NameBinding, Params, ProcessKind, Units,
};

/// Reserved virtual address space for the memory map. This is address space,
/// not disk: the file grows on demand. LMDB is native-only, so the reservation
/// is too.
#[cfg(not(target_family = "wasm"))]
const MAP_SIZE: usize = 1 << 34;

const KEY_FORMAT: &[u8] = b"format.version";
/// How many write transactions have committed changes to the store: each one
/// reads it and writes it back plus one, inside its own transaction, so every
/// process (and both runtimes on the web) counts the same.
const KEY_REVISION: &[u8] = b"revision";
const KEY_LIBRARY_NAME: &[u8] = b"library.name";
const KEY_LIBRARY_VERSION: &[u8] = b"library.version";
const KEY_UNITS_USER: &[u8] = b"units.db_in_user";
const KEY_UNITS_METERS: &[u8] = b"units.db_in_meters";
/// The store's on-disk format version, recorded under [`KEY_FORMAT`]. This is the
/// **single** compatibility gate: [`Store::open`] reads it and rejects a
/// mismatch with [`DbError::UnsupportedFormat`], so a caller can regenerate
/// rather than discover an incompatibility on the first read. Bump it when the
/// store's on-disk format changes (cell records, the factory, revision,
/// artifact and call tables, keys). Cell records carry only [`crate::encode`]'s magic
/// bytes, not their own version. 14: cells built by `gdsf_sdk::Component`
/// store their real bounds,
/// which a component read back trusts, so older stores (empty bounds) are
/// regenerated. 18: a parameter value can be an unset `None`,
/// which adds a tag to `ParamValue`'s encoding. 19: an artifact carries the
/// circuit its factory recorded,
/// so `RecordedCircuit` is a new field in its postcard encoding. 22: a module
/// carries its schematic notes,
/// so `Module`'s postcard encoding gained a `notes` field and an older store
/// cannot be read field-for-field. 23: a parameter spec no longer carries
/// `min`/`max` — a bound lives on the parameter's own annotation — so
/// `ParamSpec`'s postcard encoding lost two fields. 24: an instance may carry a
/// chosen headline parameter, a new
/// `headline` field on `Instance`. 25: modules persist authored schematic wire
/// corners. 30: an instance may carry an **array
/// reference**, a new `array` field on
/// `Instance` and `CircuitInstance`. 31: a relative placement's `mirror` is a
/// three-state value (a bool, a **number** — gdsfactory's own-axis mirror — or
/// nothing), not a bool. 32: the merge of two lineages that both left 24 — the
/// authored wire corners (25) and the array field and three-state mirror (30,
/// 31) — so the store holds both and no earlier version describes it. 33: an
/// artifact carries the process it was built in, so a call
/// keys by context and a context-blind store is not served. 34: a `process`
/// row is a typed `ProcessEntry`, canonically JSON-encoded, not the Python
/// interchange. 35: a material is data, so the materials entry is typed too.
/// 36: an instance may be **pinned to the canvas**, a new `pinned` field on
/// `Instance` and `CircuitInstance`.
/// 37: a route's `materializer` is a **reference**, not a copied config.
/// 42: an unannotated parameter with a `None` default is **unconstrained**
/// (`ParamType::Any`), so a stored declaration's schema is re-declared rather
/// than kept from the old inference.
/// 43: modules persist per-field schematic text offsets.
/// 44: a recorded circuit's schematic placements are seeded on the schematic
/// grid, not copied from layout nanometres.
/// 45: merge the Circulox simulation artifacts with the other version 43/44 changes.
/// 46: a materializer's config carries its declared `domain` and
/// `handles_junctions`, drops `applies_to`, and is a single `Materializer` (a
/// factory name and its params), not a kind plus its config.
/// 47: a module's layout facet carries freehand route sketches, a new
/// `sketches` field on `LayoutFacet`. Always serialized (no `skip`): a
/// `LayoutFacet` rides in a `Module`, which is postcard-encoded here, and
/// postcard cannot skip a field and read it back. A materializer config also
/// carries its `route_spacing`/`width` in database units,
/// new fields on `Materializer`, which rides in an artifact's `Payload`.
/// 50: a `DefinitionMeta` carries the factory's declared `tags`, a new
/// field on the postcard-encoded revision record.
/// 51: the `checks` table.
/// 52: instances and interface ports own both facets' placements and label offsets.
/// 53: `PortSpec` gains an optional `layout: Option<LayoutPortPlacement>`.
/// 54: schematic net flags on Module and global terminals.
/// 55: `NetGraph` gains `rippers: Vec<TapAnchor>` for explicit bus taps.
/// 56: a cross-section and a port carry a domain, a port an `info` map.
/// 57: an off-grid boundary carries its exact points, an off-grid port its exact
/// position (issue #29).
/// 58: a cross-section carries per-band simplification tolerances
/// (gdsfactory's `cladding_simplify`).
/// 59: an exact sref carries its exact placement origin.
/// 64: artifacts carry cell and profile bindings; meta indexes factory leaves.
/// 67: artifacts include transitive external file fingerprints.
/// 68: artifacts record PDK-scoped profile choices.
/// 70: boundaries own exterior and interior contours, with sparse exact samples.
/// 71: symbolic factory bindings replay in the inherited build context.
const FORMAT_VERSION: u32 = 72;
const KEY_PROCESS: &[u8] = b"process";
/// Stream version written when a store has never recorded one.
const DEFAULT_LIBRARY_VERSION: i16 = 600;

/// Errors from the store.
#[derive(Debug, thiserror::Error)]
pub enum DbError {
    /// The LMDB environment (native only) reported an error.
    #[cfg(not(target_family = "wasm"))]
    #[error(transparent)]
    Lmdb(#[from] heed::Error),
    /// The substrate reported an error (a table host, or a backend without a
    /// dedicated variant).
    #[error("store backend error: {0}")]
    Backend(String),
    /// A stored value could not be decoded.
    #[error(transparent)]
    Encode(#[from] EncodeError),
    /// Assembling a library from stored cells failed.
    #[error(transparent)]
    Ingest(#[from] gdsf_types::IngestError),
    /// A cell with that name is already stored.
    #[error("cell {0:?} already exists")]
    AlreadyExists(String),
    /// No cell with that name is stored.
    #[error("cell {0:?} does not exist")]
    MissingCell(String),
    /// The stored version did not match the expected one.
    #[error("version conflict for cell {name:?}: expected {expected}, found {found}")]
    VersionConflict {
        /// Cell name.
        name: String,
        /// Version the caller loaded.
        expected: u64,
        /// Version currently stored.
        found: u64,
    },
    /// The store has no units recorded yet.
    #[error("store has no units recorded")]
    MissingUnits,
    /// An I/O error, e.g. while writing a compacted copy.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The store was written by an incompatible format version.
    #[error("store format version {found} is not supported (expected {expected})")]
    UnsupportedFormat {
        /// The version recorded in the store.
        found: u32,
        /// The version this build understands.
        expected: u32,
    },
    /// The same store is already open in this process. LMDB forbids opening an
    /// environment twice at once.
    #[error("store at {0:?} is already open in this process")]
    AlreadyOpen(PathBuf),
}

impl DbError {
    /// Whether the store was written by an incompatible format, so regenerating
    /// it (deleting and recreating) is the fix.
    #[must_use]
    pub fn is_format_mismatch(&self) -> bool {
        matches!(self, DbError::UnsupportedFormat { .. })
    }
}

/// How [`WriteTxn::put_cell`] should treat an existing cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertPolicy {
    /// Insert a new cell; fail if the name already exists.
    Insert,
    /// Replace the stored cell only if its version equals `expected`; fail on
    /// a mismatch or if the cell is absent. This is the default the design
    /// recommends.
    ReplaceIfVersion(u64),
    /// Overwrite whatever is stored.
    Force,
}

/// A cell read from the store, with its version.
#[derive(Clone, Debug)]
pub struct StoredCell {
    /// Stored version.
    pub version: u64,
    /// The decoded cell.
    pub cell: Cell,
}

/// Content a fresh store starts with: its units and factory declarations.
/// Written in the same transaction that creates the tables and stamps the
/// format version, so opening a new project costs one commit. An existing,
/// compatible store ignores it.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreInit<'a> {
    /// Library units to record.
    pub units: Option<Units>,
    /// Factory declarations to register.
    pub definitions: &'a [DefinitionMeta],
}

/// The canonical paths of stores currently open in this process. LMDB must not
/// open the same environment twice, so this enforces the invariant the
/// `unsafe` block below relies on and turns a second open into an error.
fn open_paths() -> &'static Mutex<HashSet<PathBuf>> {
    static OPEN: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    OPEN.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Gives the table host a store at a path uses, for targets with no LMDB.
pub type HostFactory =
    dyn Fn(&Path) -> Option<std::sync::Arc<dyn crate::backend::TableHost>> + Send + Sync;

fn host_factory() -> &'static std::sync::RwLock<Option<Box<HostFactory>>> {
    static FACTORY: OnceLock<std::sync::RwLock<Option<Box<HostFactory>>>> = OnceLock::new();
    FACTORY.get_or_init(|| std::sync::RwLock::new(None))
}

/// Registers where stores opened by path keep their rows on a target with no
/// LMDB:
/// on the web, the page's shared tables. A path the factory
/// declines gets a store of this process only. Natively, `Store::open` is
/// LMDB and ignores it.
pub fn set_table_host(factory: Box<HostFactory>) {
    *host_factory().write().expect("host factory poisoned") = Some(factory);
}

#[cfg_attr(not(target_family = "wasm"), allow(dead_code))]
fn registered_host(path: &Path) -> Option<std::sync::Arc<dyn crate::backend::TableHost>> {
    host_factory()
        .read()
        .expect("host factory poisoned")
        .as_ref()
        .and_then(|factory| factory(path))
}

/// Empties a table host, so a store over it can be recreated at the current
/// format.
/// Used where there is no filesystem to delete — the web's page tables — and would
/// be a no-op on a fresh host.
///
/// # Errors
///
/// Returns [`DbError::Backend`] when the host cannot be read or written.
pub fn clear_table_host(host: &dyn crate::backend::TableHost) -> Result<(), DbError> {
    let read = host.read();
    let mut batch: crate::backend::Batch = Vec::new();
    for code in 0..8u8 {
        let rows = read.scan(code, &[]).map_err(DbError::Backend)?;
        batch.extend(rows.into_iter().map(|(key, _)| (code, key, None)));
    }
    // Drop the read view before writing: a host may hold a lock for it.
    drop(read);
    if !batch.is_empty() {
        host.apply(batch).map_err(DbError::Backend)?;
    }
    Ok(())
}

/// The store.
///
/// Native builds use LMDB;
/// wasm builds use a table host.
/// The engine is invisible above [`crate::backend`].
pub struct Store {
    /// The canonical path, when the backend is on disk. The open-path registry
    /// keeps LMDB environments from being opened twice in one process; an
    /// in-memory backend has none.
    path: Option<PathBuf>,
    backend: Box<dyn Backend>,
}

impl Store {
    /// Opens (creating if needed) the store at `path`.
    ///
    /// On native targets this is an LMDB environment. On wasm there is no
    /// LMDB: the store keeps its rows in the table host registered for `path`
    /// ([`set_table_host`]; on the web, the page's shared tables), else in a
    /// fresh in-memory host of this process.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::Lmdb`] (native) if the environment cannot be opened,
    /// [`DbError::AlreadyOpen`] if this process already has the store open, or
    /// [`DbError::UnsupportedFormat`] if the store was written by an
    /// incompatible format version.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let init = StoreInit::default();
        Self::open_with(path, &init)
    }

    /// [`Store::open`], seeding a fresh store with `init` in its creating
    /// transaction. An existing, compatible store ignores `init`.
    ///
    /// # Errors
    ///
    /// As [`Store::open`].
    pub fn open_with(path: impl AsRef<Path>, init: &StoreInit<'_>) -> Result<Self, DbError> {
        #[cfg(not(target_family = "wasm"))]
        {
            Self::open_lmdb_with(path, init)
        }
        #[cfg(target_family = "wasm")]
        {
            // The table host registered for this path (the page's shared
            // tables on the web), else a store of this process only.
            let host = registered_host(path.as_ref())
                .unwrap_or_else(|| std::sync::Arc::new(crate::backend::MemoryHost::new()));
            Self::open_host_with(host, init)
        }
    }

    /// Opens an in-memory store of this process: a
    /// [`MemoryHost`](crate::MemoryHost). Tests and tools use it natively.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::UnsupportedFormat`] on a format mismatch (never, for
    /// a fresh store).
    pub fn open_memory() -> Result<Self, DbError> {
        Self::open_host(std::sync::Arc::new(crate::backend::MemoryHost::new()))
    }

    /// Opens a store over a table host.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::Backend`] if the host cannot be read or written, or
    /// [`DbError::UnsupportedFormat`] if it holds another format version.
    pub fn open_host(host: std::sync::Arc<dyn crate::backend::TableHost>) -> Result<Self, DbError> {
        let init = StoreInit::default();
        Self::open_host_with(host, &init)
    }

    /// [`Store::open_host`], seeding a fresh store with `init` in its creating
    /// transaction. An existing, compatible store ignores `init`.
    ///
    /// # Errors
    ///
    /// As [`Store::open_host`].
    pub fn open_host_with(
        host: std::sync::Arc<dyn crate::backend::TableHost>,
        init: &StoreInit<'_>,
    ) -> Result<Self, DbError> {
        let backend: Box<dyn Backend> = Box::new(crate::backend::HostBackend::new(host));
        let store = Self {
            path: None,
            backend,
        };
        store.initialize(init)?;
        Ok(store)
    }

    /// Opens `path`, clearing and recreating the store when its format is
    /// incompatible, and
    /// returns whether it was reset. The store is a derived cache, so a
    /// mismatch is a rebuild, never a migration.
    ///
    /// # Errors
    ///
    /// As [`Store::open`], plus the error of clearing the old store.
    pub fn open_or_reset(path: impl AsRef<Path>) -> Result<(Self, bool), DbError> {
        let init = StoreInit::default();
        Self::open_or_reset_with(path, &init)
    }

    /// [`Store::open_or_reset`], seeding a fresh or regenerated store with
    /// `init` in its creating transaction.
    ///
    /// # Errors
    ///
    /// As [`Store::open_or_reset`].
    pub fn open_or_reset_with(
        path: impl AsRef<Path>,
        init: &StoreInit<'_>,
    ) -> Result<(Self, bool), DbError> {
        let path = path.as_ref();
        match Self::open_with(path, init) {
            Ok(store) => Ok((store, false)),
            Err(DbError::UnsupportedFormat { .. }) => {
                Self::reset(path)?;
                Ok((Self::open_with(path, init)?, true))
            }
            Err(error) => Err(error),
        }
    }

    /// Empties the store at `path`, so the next [`Store::open`] recreates it at
    /// the current format. A
    /// native store resets only its LMDB files, preserving local settings and
    /// other files in the directory; a target with no filesystem clears
    /// the table host registered for the path (the web's page tables). An
    /// unregistered path needs nothing: its next store is a fresh in-memory
    /// host.
    fn reset(path: &Path) -> Result<(), DbError> {
        #[cfg(not(target_family = "wasm"))]
        {
            for name in ["data.mdb", "lock.mdb"] {
                match std::fs::remove_file(path.join(name)) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(DbError::from(error)),
                }
            }
            Ok(())
        }
        #[cfg(target_family = "wasm")]
        {
            match registered_host(path) {
                Some(host) => clear_table_host(&*host),
                None => Ok(()),
            }
        }
    }

    /// Opens (creating if needed) the LMDB environment at `path`.
    ///
    /// # Errors
    ///
    /// See [`Store::open`].
    #[cfg(not(target_family = "wasm"))]
    pub fn open_lmdb(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let init = StoreInit::default();
        Self::open_lmdb_with(path, &init)
    }

    /// [`Store::open_lmdb`], seeding a fresh store with `init` in its creating
    /// transaction. An existing, compatible store ignores `init`.
    ///
    /// # Errors
    ///
    /// See [`Store::open`].
    #[cfg(not(target_family = "wasm"))]
    pub fn open_lmdb_with(path: impl AsRef<Path>, init: &StoreInit<'_>) -> Result<Self, DbError> {
        let path = path.as_ref();
        std::fs::create_dir_all(path)?;
        let canonical = dunce::canonicalize(path)?;

        {
            let mut open = open_paths().lock().expect("open-path registry poisoned");
            if !open.insert(canonical.clone()) {
                return Err(DbError::AlreadyOpen(canonical));
            }
        }

        let result = (|| {
            // SAFETY: `open_lmdb_with` records the canonical path in
            // `open_paths` before reaching here and `Drop` removes it, so this
            // process opens a given environment at most once.
            let backend = unsafe {
                crate::backend::LmdbBackend::open_with_seed(&canonical, MAP_SIZE, &mut |view| {
                    Ok(initialize_rows(view, init)?.unwrap_or_default())
                })?
            };
            Ok(Self {
                path: Some(canonical.clone()),
                backend: Box::new(backend),
            })
        })();

        if result.is_err() {
            open_paths()
                .lock()
                .expect("open-path registry poisoned")
                .remove(&canonical);
        }
        result
    }

    /// Reads the format version and rejects a mismatch, writing the current
    /// version on first open. This is the single compatibility gate. A store
    /// that holds rows but records no version is one an older engine wrote:
    /// it is refused too, rather than stamped current. On a missing version
    /// with no rows, `init` is written in the same transaction.
    fn initialize(&self, init: &StoreInit<'_>) -> Result<(), DbError> {
        let view = self.backend.read()?;
        let rows = initialize_rows(&*view, init)?;
        drop(view);
        if rows.is_none() {
            return Ok(());
        }
        let mut write = self.backend.write()?;
        let rows = match initialize_rows(&*write, init)? {
            Some(rows) => rows,
            None => {
                write.abort()?;
                return Ok(());
            }
        };
        for (table, key, value) in &rows {
            write.put(*table, key, value)?;
        }
        write.commit()
    }

    /// Begins a read session on a consistent snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if a transaction cannot be started.
    pub fn read(&self) -> Result<Session<'_>, DbError> {
        Ok(Session {
            view: self.backend.read()?,
        })
    }

    /// Begins a write transaction. Only one may be active at a time.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if a transaction cannot be started.
    pub fn write(&self) -> Result<WriteTxn<'_>, DbError> {
        Ok(WriteTxn {
            view: self.backend.write()?,
            dirty: false,
        })
    }

    /// The store's revision: how many write transactions have committed
    /// changes to it, in any process. A transaction that writes nothing does
    /// not move it, so it tells whether something wrote.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if the store cannot be read.
    pub fn revision(&self) -> Result<u64, DbError> {
        let view = self.backend.read()?;
        read_revision_row(&*view)
    }

    /// Every row of every table as `(table code, key, value)`, for a host that
    /// mirrors the whole store — the container's browser replica.
    /// Codes match the page's (`wire` and the `gdsfTables` externs).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if the store cannot be read.
    pub fn dump_rows(&self) -> Result<crate::backend::Batch, DbError> {
        let view = self.backend.read()?;
        let mut out = crate::backend::Batch::new();
        for table in Table::all() {
            for (key, value) in view.iter(table)? {
                out.push((table.code(), key, Some(value)));
            }
        }
        Ok(out)
    }

    /// Applies a batch of raw rows in one transaction — the client replica's
    /// forwarded writes. `None`
    /// deletes. The revision moves once, as for any committing write.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::Backend`] if a table code is unknown or the
    /// transaction fails.
    pub fn apply_batch(&self, batch: crate::backend::Batch) -> Result<(), DbError> {
        let mut txn = self.write()?;
        for (code, key, value) in batch {
            let table = Table::from_code(code)
                .ok_or_else(|| DbError::Backend(format!("unknown table code {code}")))?;
            match value {
                Some(value) => txn.put(table, &key, &value)?,
                None => {
                    txn.delete(table, &key)?;
                }
            }
        }
        txn.commit()
    }

    /// Empties the store **in place**, keeping only the format version, so an
    /// environment change can invalidate every cached result without closing
    /// and reopening the store.
    /// The store is a derived cache, so this is a rebuild, not a migration.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if a table cannot be read or the transaction fails.
    pub fn clear(&self) -> Result<(), DbError> {
        let mut write = self.backend.write()?;
        for table in Table::all() {
            for (key, _) in write.iter(table)? {
                write.delete(table, &key)?;
            }
        }
        // The format version is the store's identity, not a result: keep it, so
        // a cleared store is not mistaken for an older engine's.
        write.put(Table::Meta, KEY_FORMAT, &FORMAT_VERSION.to_le_bytes())?;
        write.commit()
    }

    /// Writes a compacted copy of the store to `destination`, reclaiming space
    /// from overwritten and deleted entries. This is the explicit cleanup step.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if the copy fails or the backend cannot compact.
    pub fn compact_to(&self, destination: impl AsRef<Path>) -> Result<(), DbError> {
        self.backend.compact_to(destination.as_ref())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            open_paths()
                .lock()
                .expect("open-path registry poisoned")
                .remove(path);
        }
    }
}

/// A consistent, read-only view of the store.
pub struct Session<'env> {
    view: Box<dyn ReadView + 'env>,
}

impl Session<'_> {
    /// The store's revision in this snapshot: how many write transactions had
    /// committed when the snapshot began.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] if a transaction cannot be read.
    pub fn snapshot_revision(&self) -> Result<u64, DbError> {
        read_revision_row(&*self.view)
    }

    /// The stored version of a cell, if present.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn version(&self, name: &str) -> Result<Option<u64>, DbError> {
        match self.view.get(Table::Cells, name.as_bytes())? {
            Some(value) => Ok(Some(split(&value)?.0)),
            None => Ok(None),
        }
    }

    /// Reads a cell by name.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn cell(&self, name: &str) -> Result<Option<StoredCell>, DbError> {
        match self.view.get(Table::Cells, name.as_bytes())? {
            Some(value) => {
                let (version, data) = split(&value)?;
                let cell = decode_cell(CellId::new(0), data)?;
                Ok(Some(StoredCell { version, cell }))
            }
            None => Ok(None),
        }
    }

    /// Whether a cell named `name` is stored, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn cell_exists(&self, name: &str) -> Result<bool, DbError> {
        Ok(self.view.get(Table::Cells, name.as_bytes())?.is_some())
    }

    /// All stored cell names, sorted.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment or UTF-8 failure.
    pub fn names(&self) -> Result<Vec<String>, DbError> {
        let mut names = Vec::new();
        for (key, _) in self.view.iter(Table::Cells)? {
            names.push(
                std::str::from_utf8(&key)
                    .map_err(|_| DbError::Encode(EncodeError::Utf8))?
                    .to_owned(),
            );
        }
        names.sort();
        Ok(names)
    }

    /// Number of stored cells.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn cell_count(&self) -> Result<usize, DbError> {
        self.view.len(Table::Cells)
    }

    /// Reads an opaque named document (e.g. a schematic project blob).
    ///
    /// Documents are stored as opaque bytes; encoding is the caller's concern
    /// (the schematic editor uses `postcard`).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn document(&self, name: &str) -> Result<Option<Vec<u8>>, DbError> {
        Ok(self
            .view
            .get(Table::Documents, name.as_bytes())?
            .map(|value| value.into_owned()))
    }

    /// Names of all stored documents, sorted.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment or UTF-8 failure.
    pub fn document_names(&self) -> Result<Vec<String>, DbError> {
        let mut names = Vec::new();
        for (key, _) in self.view.iter(Table::Documents)? {
            names.push(
                std::str::from_utf8(&key)
                    .map_err(|_| DbError::Encode(EncodeError::Utf8))?
                    .to_owned(),
            );
        }
        names.sort();
        Ok(names)
    }

    /// One stored process structure: the canonical bytes of
    /// the structure `kind` at `fingerprint`, a content hash.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn process(&self, kind: ProcessKind, fingerprint: u64) -> Result<Option<Vec<u8>>, DbError> {
        Ok(self
            .view
            .get(Table::Process, &process_key(kind, fingerprint))?
            .map(|value| value.into_owned()))
    }

    /// The fingerprints of every stored structure of `kind`, sorted.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn process_fingerprints(&self, kind: ProcessKind) -> Result<Vec<u64>, DbError> {
        let mut out = Vec::new();
        for (key, _) in self.view.prefix_iter(Table::Process, &[kind.code()])? {
            if let Some(bytes) = key.get(1..9) {
                out.push(u64::from_be_bytes(bytes.try_into().expect("eight bytes")));
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// A stored process binding, by context id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn context(&self, id: u64) -> Result<Option<ContextRecord>, DbError> {
        read_context(&*self.view, id)
    }

    /// Every stored process binding, ordered by context id.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn contexts(&self) -> Result<Vec<(u64, ContextRecord)>, DbError> {
        let mut out = Vec::new();
        for (key, value) in self.view.iter(Table::Contexts)? {
            let id = u64::from_be_bytes(key.as_slice().try_into().map_err(|_| {
                DbError::Encode(EncodeError::Definition(
                    "context key is not eight bytes".into(),
                ))
            })?);
            out.push((id, decode_context(&value)?));
        }
        out.sort_by_key(|(id, _)| *id);
        Ok(out)
    }

    /// A factory's row by id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn factory(&self, id: DefinitionId) -> Result<Option<FactoryRecord>, DbError> {
        read_factory(&*self.view, id)
    }

    /// Qualified factories of this kind with this leaf, in lexical order.
    ///
    /// # Errors
    /// Returns [`DbError`] on a read or UTF-8 failure.
    pub fn factories_named(
        &self,
        kind: DefinitionKind,
        name: &str,
    ) -> Result<Vec<String>, DbError> {
        read_factories_named(&*self.view, kind, name)
    }

    /// Every factory, ordered by id.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn factories(&self) -> Result<Vec<FactoryRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self.view.iter(Table::Factories)? {
            out.push(decode_factory(&value)?);
        }
        Ok(out)
    }

    /// One revision of a factory: its declaration at `fingerprint`.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn revision(
        &self,
        factory: DefinitionId,
        fingerprint: CodeHash,
    ) -> Result<Option<DefinitionMeta>, DbError> {
        read_revision(&*self.view, factory, fingerprint)
    }

    /// Every revision of a factory, ordered by fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn revisions(&self, factory: DefinitionId) -> Result<Vec<DefinitionMeta>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self
            .view
            .prefix_iter(Table::Revisions, &factory.0.to_be_bytes())?
        {
            out.push(decode_definition(&value)?);
        }
        Ok(out)
    }

    /// A factory's latest registered revision, for browsing: its declaration.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn definition(&self, id: DefinitionId) -> Result<Option<DefinitionMeta>, DbError> {
        match self.factory(id)? {
            Some(factory) => self.revision(id, factory.latest),
            None => Ok(None),
        }
    }

    /// Every factory's latest registered revision, ordered by factory id.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn definitions(&self) -> Result<Vec<DefinitionMeta>, DbError> {
        let mut out = Vec::new();
        for factory in self.factories()? {
            if let Some(meta) = self.revision(factory.id, factory.latest)? {
                out.push(meta);
            }
        }
        Ok(out)
    }

    /// An artifact by id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact(&self, id: CellKey) -> Result<Option<Artifact>, DbError> {
        read_artifact(&*self.view, id)
    }

    /// An artifact without its recorded circuit, plus the unparsed circuit
    /// bytes: for a reader that validates or inspects provenance without
    /// decoding the circuit payload.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_head(&self, id: CellKey) -> Result<Option<(Artifact, Vec<u8>)>, DbError> {
        read_artifact_head(&*self.view, id)
    }

    /// The factory and parameters of an artifact, without decoding the rest.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_identity(
        &self,
        id: CellKey,
    ) -> Result<Option<(DefinitionId, Params)>, DbError> {
        read_artifact_identity(&*self.view, id)
    }

    /// Whether an artifact `id` is stored, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn artifact_exists(&self, id: CellKey) -> Result<bool, DbError> {
        Ok(self
            .view
            .get(Table::Artifacts, &id.0.to_be_bytes())?
            .is_some())
    }

    /// An artifact's validity inputs, without decoding its payload or circuit.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_deps(&self, id: CellKey) -> Result<Option<ArtifactDeps>, DbError> {
        read_artifact_deps(&*self.view, id)
    }

    /// Every artifact, ordered by id.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifacts(&self) -> Result<Vec<(CellKey, Artifact)>, DbError> {
        let mut out = Vec::new();
        for (key, value) in self.view.iter(Table::Artifacts)? {
            out.push((CellKey(be_u64(&key)), decode_artifact(&value)?));
        }
        Ok(out)
    }

    /// The candidates published for a call, oldest first.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn candidates(
        &self,
        factory: DefinitionId,
        call: CellKey,
    ) -> Result<Vec<CellKey>, DbError> {
        read_candidates(&*self.view, factory, call)
    }

    /// Every artifact published for a factory, across all its calls.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn factory_artifacts(&self, factory: DefinitionId) -> Result<Vec<CellKey>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self
            .view
            .prefix_iter(Table::Calls, &factory.0.to_be_bytes())?
        {
            out.extend(decode_candidates(&value)?);
        }
        Ok(out)
    }

    /// Every call row: `(factory, call key, candidates)`.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn calls(&self) -> Result<Vec<(DefinitionId, CellKey, Vec<CellKey>)>, DbError> {
        let mut out = Vec::new();
        for (key, value) in self.view.iter(Table::Calls)? {
            if key.len() != 16 {
                continue;
            }
            out.push((
                DefinitionId(be_u64(&key[..8])),
                CellKey(be_u64(&key[8..])),
                decode_candidates(&value)?,
            ));
        }
        Ok(out)
    }

    /// A check record by its key.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn check(
        &self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<Option<CheckRecord>, DbError> {
        read_check(&*self.view, checked, kind, input_hash)
    }

    /// Every check record, ordered by key (checked, then kind, then hash).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn checks(&self) -> Result<Vec<CheckRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self.view.iter(Table::Checks)? {
            out.push(decode_check(&value)?);
        }
        Ok(out)
    }

    /// The check records for one artifact, ordered by (kind, hash).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn checks_for(&self, checked: CellKey) -> Result<Vec<CheckRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self
            .view
            .prefix_iter(Table::Checks, &checked.0.to_be_bytes())?
        {
            out.push(decode_check(&value)?);
        }
        Ok(out)
    }

    /// The process selected by the last publication, for native readers.
    ///
    /// # Errors
    /// Returns a database error on a failed metadata read.
    pub fn selected_context(&self) -> Result<Option<u64>, DbError> {
        Ok(self
            .view
            .get(Table::Meta, KEY_PROCESS)?
            .map(|bytes| be_u64(bytes.as_ref())))
    }

    /// The library units recorded in the store.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::MissingUnits`] if none are recorded.
    pub fn units(&self) -> Result<Units, DbError> {
        let user = self.view.get(Table::Meta, KEY_UNITS_USER)?;
        let meters = self.view.get(Table::Meta, KEY_UNITS_METERS)?;
        match (user, meters) {
            (Some(user), Some(meters)) => Ok(Units {
                db_in_user: f64::from_le_bytes(
                    user.as_ref()
                        .try_into()
                        .map_err(|_| DbError::MissingUnits)?,
                ),
                db_in_meters: f64::from_le_bytes(
                    meters
                        .as_ref()
                        .try_into()
                        .map_err(|_| DbError::MissingUnits)?,
                ),
            }),
            _ => Err(DbError::MissingUnits),
        }
    }

    /// Names of cells that reference `child` (the reverse-reference index).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn parents_of(&self, child: &str) -> Result<Vec<String>, DbError> {
        match self.view.get(Table::Parents, child.as_bytes())? {
            Some(bytes) => Ok(decode_names(&bytes).into_iter().collect()),
            None => Ok(Vec::new()),
        }
    }

    /// Names of cells with a boundary or path on the given layer.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn cells_using_layer(&self, layer: i16, datatype: i16) -> Result<Vec<String>, DbError> {
        let mut out = Vec::new();
        for name in self.names()? {
            let value = self
                .view
                .get(Table::Cells, name.as_bytes())?
                .ok_or_else(|| DbError::MissingCell(name.clone()))?;
            let cell = decode_cell(CellId::new(0), split(&value)?.1)?;
            if cell.uses_layer(layer, datatype) {
                out.push(name);
            }
        }
        Ok(out)
    }

    /// The `(name, bbox)` pairs of all stored cells.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn cell_bboxes(&self) -> Result<Vec<(String, Bbox)>, DbError> {
        let names = self.names()?;
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let value = self
                .view
                .get(Table::Cells, name.as_bytes())?
                .ok_or_else(|| DbError::MissingCell(name.clone()))?;
            let cell = decode_cell(CellId::new(0), split(&value)?.1)?;
            out.push((name, cell.bbox));
        }
        Ok(out)
    }

    /// Builds a spatial index over the stored cells' bounding boxes.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn spatial_index(&self) -> Result<SpatialIndex, DbError> {
        Ok(SpatialIndex::build(self.cell_bboxes()?))
    }

    /// Assembles the whole store into a [`Library`], assigning cell ids in
    /// sorted-name order and resolving reference targets. Units default to
    /// [`Units::default`] when the store never recorded any (e.g. a store
    /// authored only through the Python SDK).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn library(&self) -> Result<Library, DbError> {
        let names = self.names()?;
        let mut cells = Vec::with_capacity(names.len());
        let mut by_name = HashMap::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            let value = self
                .view
                .get(Table::Cells, name.as_bytes())?
                .ok_or_else(|| DbError::MissingCell(name.clone()))?;
            let id = CellId::new(u32::try_from(index).expect("cell count fits u32"));
            let cell = decode_cell(id, split(&value)?.1)?;
            by_name.insert(name.clone(), id);
            cells.push(cell);
        }
        for cell in &mut cells {
            for element in &mut cell.elements {
                match element {
                    Element::Sref(sref) => sref.target = by_name.get(&sref.sname).copied(),
                    Element::Aref(aref) => aref.target = by_name.get(&aref.sname).copied(),
                    _ => {}
                }
            }
        }
        let name = self
            .view
            .get(Table::Meta, KEY_LIBRARY_NAME)?
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_else(|| "library".to_owned());
        let version = self
            .view
            .get(Table::Meta, KEY_LIBRARY_VERSION)?
            .and_then(|bytes| bytes.as_ref().try_into().ok())
            .map_or(DEFAULT_LIBRARY_VERSION, i16::from_le_bytes);
        let units = self.units().unwrap_or_default();
        Ok(Library::from_cells(name, version, [0; 12], units, cells)?)
    }
}

/// A mutable transaction. Changes become visible to readers only on
/// [`WriteTxn::commit`].
pub struct WriteTxn<'env> {
    view: Box<dyn WriteView + 'env>,
    /// Whether this transaction has written anything.
    dirty: bool,
}

impl WriteTxn<'_> {
    /// Writes a row.
    fn put(&mut self, table: Table, key: &[u8], value: &[u8]) -> Result<(), DbError> {
        self.dirty = true;
        self.view.put(table, key, value)
    }

    /// Removes a row, returning whether it existed.
    fn delete(&mut self, table: Table, key: &[u8]) -> Result<bool, DbError> {
        self.dirty = true;
        self.view.delete(table, key)
    }
    /// The stored version of a cell within this transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn version(&self, name: &str) -> Result<Option<u64>, DbError> {
        match self.view.get(Table::Cells, name.as_bytes())? {
            Some(value) => Ok(Some(split(&value)?.0)),
            None => Ok(None),
        }
    }

    /// Reads a cell by name within this transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn cell(&self, name: &str) -> Result<Option<StoredCell>, DbError> {
        match self.view.get(Table::Cells, name.as_bytes())? {
            Some(value) => {
                let (version, data) = split(&value)?;
                let cell = decode_cell(CellId::new(0), data)?;
                Ok(Some(StoredCell { version, cell }))
            }
            None => Ok(None),
        }
    }

    /// Whether a cell named `name` is stored, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn cell_exists(&self, name: &str) -> Result<bool, DbError> {
        Ok(self.view.get(Table::Cells, name.as_bytes())?.is_some())
    }

    /// A factory's row, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn factory(&self, id: DefinitionId) -> Result<Option<FactoryRecord>, DbError> {
        read_factory(&*self.view, id)
    }

    /// Qualified factories of this kind with this leaf, in lexical order.
    ///
    /// # Errors
    /// Returns [`DbError`] on a read or UTF-8 failure.
    pub fn factories_named(
        &self,
        kind: DefinitionKind,
        name: &str,
    ) -> Result<Vec<String>, DbError> {
        read_factories_named(&*self.view, kind, name)
    }

    /// One revision of a factory, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn revision(
        &self,
        factory: DefinitionId,
        fingerprint: CodeHash,
    ) -> Result<Option<DefinitionMeta>, DbError> {
        read_revision(&*self.view, factory, fingerprint)
    }

    /// An artifact, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact(&self, id: CellKey) -> Result<Option<Artifact>, DbError> {
        read_artifact(&*self.view, id)
    }

    /// An artifact without its recorded circuit, plus the unparsed circuit
    /// bytes: for a reader that validates or inspects provenance without
    /// decoding the circuit payload.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_head(&self, id: CellKey) -> Result<Option<(Artifact, Vec<u8>)>, DbError> {
        read_artifact_head(&*self.view, id)
    }

    /// The factory and parameters of an artifact, without decoding the rest.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_identity(
        &self,
        id: CellKey,
    ) -> Result<Option<(DefinitionId, Params)>, DbError> {
        read_artifact_identity(&*self.view, id)
    }

    /// Whether an artifact `id` is stored, without decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn artifact_exists(&self, id: CellKey) -> Result<bool, DbError> {
        Ok(self
            .view
            .get(Table::Artifacts, &id.0.to_be_bytes())?
            .is_some())
    }

    /// An artifact's validity inputs, without decoding its payload or circuit.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifact_deps(&self, id: CellKey) -> Result<Option<ArtifactDeps>, DbError> {
        read_artifact_deps(&*self.view, id)
    }

    /// The candidates for a call, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn candidates(
        &self,
        factory: DefinitionId,
        call: CellKey,
    ) -> Result<Vec<CellKey>, DbError> {
        read_candidates(&*self.view, factory, call)
    }

    /// A check record, read inside the transaction.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn check(
        &self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<Option<CheckRecord>, DbError> {
        read_check(&*self.view, checked, kind, input_hash)
    }

    /// Every check record, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn checks(&self) -> Result<Vec<CheckRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self.view.iter(Table::Checks)? {
            out.push(decode_check(&value)?);
        }
        Ok(out)
    }

    /// The check records for one artifact, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn checks_for(&self, checked: CellKey) -> Result<Vec<CheckRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self
            .view
            .prefix_iter(Table::Checks, &checked.0.to_be_bytes())?
        {
            out.push(decode_check(&value)?);
        }
        Ok(out)
    }

    /// Records the library units.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn set_units(&mut self, units: Units) -> Result<(), DbError> {
        self.put(
            Table::Meta,
            KEY_UNITS_USER,
            &units.db_in_user.to_le_bytes()[..],
        )?;
        self.put(
            Table::Meta,
            KEY_UNITS_METERS,
            &units.db_in_meters.to_le_bytes()[..],
        )?;
        Ok(())
    }

    /// The recorded units, read inside the transaction; `None` when the store
    /// has none yet.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn units(&self) -> Result<Option<Units>, DbError> {
        let user = self.view.get(Table::Meta, KEY_UNITS_USER)?;
        let meters = self.view.get(Table::Meta, KEY_UNITS_METERS)?;
        Ok(match (user, meters) {
            (Some(user), Some(meters)) => {
                match (user.as_ref().try_into(), meters.as_ref().try_into()) {
                    (Ok(user), Ok(meters)) => Some(Units {
                        db_in_user: f64::from_le_bytes(user),
                        db_in_meters: f64::from_le_bytes(meters),
                    }),
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// Records the library name.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn set_library_name(&mut self, name: &str) -> Result<(), DbError> {
        self.put(Table::Meta, KEY_LIBRARY_NAME, name.as_bytes())?;
        Ok(())
    }

    /// Inserts or replaces a cell under `policy`, returning the new version.
    ///
    /// # Errors
    ///
    /// Returns [`DbError::AlreadyExists`], [`DbError::MissingCell`], or
    /// [`DbError::VersionConflict`] when the policy is not satisfied, or a
    /// [`DbError`] on an environment failure.
    pub fn put_cell(&mut self, cell: &Cell, policy: InsertPolicy) -> Result<u64, DbError> {
        let (existing_version, old_refs) =
            match self.view.get(Table::Cells, cell.name.as_bytes())? {
                Some(value) => {
                    let (version, data) = split(&value)?;
                    let old = forward_refs(&decode_cell(CellId::new(0), data)?);
                    (Some(version), old)
                }
                None => (None, BTreeSet::new()),
            };

        let new_version = match policy {
            InsertPolicy::Insert => {
                if existing_version.is_some() {
                    return Err(DbError::AlreadyExists(cell.name.clone()));
                }
                1
            }
            InsertPolicy::ReplaceIfVersion(expected) => match existing_version {
                Some(found) if found == expected => found + 1,
                Some(found) => {
                    return Err(DbError::VersionConflict {
                        name: cell.name.clone(),
                        expected,
                        found,
                    })
                }
                None => return Err(DbError::MissingCell(cell.name.clone())),
            },
            InsertPolicy::Force => existing_version.map_or(1, |version| version + 1),
        };

        let new_refs = forward_ref_names(cell);
        for child in &old_refs {
            if !new_refs.contains(child.as_str()) {
                self.remove_parent(child, &cell.name)?;
            }
        }
        for child in &new_refs {
            if !old_refs.contains(*child) {
                self.add_parent(child, &cell.name)?;
            }
        }

        let encoded = encode_cell(cell);
        let mut value = Vec::with_capacity(8 + encoded.len());
        value.extend_from_slice(&new_version.to_le_bytes());
        value.extend_from_slice(&encoded);
        self.put(Table::Cells, cell.name.as_bytes(), value.as_slice())?;
        Ok(new_version)
    }

    /// Writes an opaque named document, replacing any existing value.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn put_document(&mut self, name: &str, bytes: &[u8]) -> Result<(), DbError> {
        self.put(Table::Documents, name.as_bytes(), bytes)?;
        Ok(())
    }

    /// Removes a named document, returning whether one was present.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_document(&mut self, name: &str) -> Result<bool, DbError> {
        self.delete(Table::Documents, name.as_bytes())
    }

    /// Writes one process structure: its canonical
    /// bytes under `(kind, fingerprint)`. An entry is content-addressed, so
    /// the caller writes one only when it is new.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn put_process(
        &mut self,
        kind: ProcessKind,
        fingerprint: u64,
        bytes: &[u8],
    ) -> Result<(), DbError> {
        self.put(Table::Process, &process_key(kind, fingerprint), bytes)
    }

    /// Writes a process binding, by context id.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn put_context(&mut self, id: u64, record: &ContextRecord) -> Result<(), DbError> {
        let bytes = postcard::to_allocvec(record)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        self.put(Table::Meta, KEY_PROCESS, &id.to_be_bytes())?;
        self.put(Table::Contexts, &id.to_be_bytes(), &bytes)
    }

    /// Writes a factory's row (its name, kind and latest revision), replacing
    /// any existing one.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn put_factory(&mut self, factory: &FactoryRecord) -> Result<(), DbError> {
        let bytes = postcard::to_allocvec(factory)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        if let Some(old) = self.factory(factory.id)? {
            if old.kind != factory.kind || old.name != factory.name {
                self.delete(Table::Meta, &factory_leaf_key(&old))?;
            }
        }
        self.put(
            Table::Meta,
            &factory_leaf_key(factory),
            factory.name.as_bytes(),
        )?;
        self.put(Table::Factories, &factory.id.0.to_be_bytes(), &bytes)
    }

    /// Writes a revision: a factory's declaration at its fingerprint. A
    /// revision is immutable, so the caller writes one only when it is new.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn put_revision(&mut self, meta: &DefinitionMeta) -> Result<(), DbError> {
        let bytes = postcard::to_allocvec(meta)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        self.put(
            Table::Revisions,
            &pair_key(meta.id.0, meta.code_hash.0),
            &bytes,
        )
    }

    /// Writes an artifact under its id. An artifact is
    /// immutable, so the caller writes one only when it is new.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn put_artifact(&mut self, id: CellKey, artifact: &Artifact) -> Result<(), DbError> {
        let bytes = postcard::to_allocvec(artifact)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        self.put(Table::Artifacts, &id.0.to_be_bytes(), &bytes)
    }

    /// Names of cells that reference `child`, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn parents_of(&self, child: &str) -> Result<Vec<String>, DbError> {
        match self.view.get(Table::Parents, child.as_bytes())? {
            Some(bytes) => Ok(decode_names(&bytes).into_iter().collect()),
            None => Ok(Vec::new()),
        }
    }

    /// Makes `id` a call's newest candidate: appended, or moved to the end if
    /// it is already one; nothing is written when it is already the newest.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn add_candidate(
        &mut self,
        factory: DefinitionId,
        call: CellKey,
        id: CellKey,
    ) -> Result<(), DbError> {
        let mut candidates = self.candidates(factory, call)?;
        if candidates.last() == Some(&id) {
            return Ok(());
        }
        candidates.retain(|candidate| *candidate != id);
        candidates.push(id);
        let bytes = postcard::to_allocvec(&candidates.iter().map(|key| key.0).collect::<Vec<_>>())
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        self.put(Table::Calls, &pair_key(factory.0, call.0), &bytes)
    }

    /// Removes a factory: its row and every revision. Its artifacts and calls
    /// are the caller's to remove (cleanup decides what is reachable).
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_factory(&mut self, id: DefinitionId) -> Result<bool, DbError> {
        let revisions: Vec<Vec<u8>> = self
            .view
            .prefix_iter(Table::Revisions, &id.0.to_be_bytes())?
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        for key in revisions {
            self.delete(Table::Revisions, &key)?;
        }
        if let Some(old) = self.factory(id)? {
            self.delete(Table::Meta, &factory_leaf_key(&old))?;
        }
        self.delete(Table::Factories, &id.0.to_be_bytes())
    }

    /// All stored cell names, sorted, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment or UTF-8 failure.
    pub fn names(&self) -> Result<Vec<String>, DbError> {
        let mut names = Vec::new();
        for (key, _) in self.view.iter(Table::Cells)? {
            names.push(
                std::str::from_utf8(&key)
                    .map_err(|_| DbError::Encode(EncodeError::Utf8))?
                    .to_owned(),
            );
        }
        names.sort();
        Ok(names)
    }

    /// Every factory, ordered by id, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn factories(&self) -> Result<Vec<FactoryRecord>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self.view.iter(Table::Factories)? {
            out.push(decode_factory(&value)?);
        }
        Ok(out)
    }

    /// Every revision of a factory, ordered by fingerprint, read inside the
    /// transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn revisions(&self, factory: DefinitionId) -> Result<Vec<DefinitionMeta>, DbError> {
        let mut out = Vec::new();
        for (_, value) in self
            .view
            .prefix_iter(Table::Revisions, &factory.0.to_be_bytes())?
        {
            out.push(decode_definition(&value)?);
        }
        Ok(out)
    }

    /// Every artifact, ordered by id, read inside the transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn artifacts(&self) -> Result<Vec<(CellKey, Artifact)>, DbError> {
        let mut out = Vec::new();
        for (key, value) in self.view.iter(Table::Artifacts)? {
            out.push((CellKey(be_u64(&key)), decode_artifact(&value)?));
        }
        Ok(out)
    }

    /// Removes one revision, returning whether it was present.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_revision(
        &mut self,
        factory: DefinitionId,
        fingerprint: CodeHash,
    ) -> Result<bool, DbError> {
        self.delete(Table::Revisions, &pair_key(factory.0, fingerprint.0))
    }

    /// Removes an artifact row, returning whether one was present. The cell a
    /// cell artifact names is the caller's to remove.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_artifact(&mut self, id: CellKey) -> Result<bool, DbError> {
        self.delete(Table::Artifacts, &id.0.to_be_bytes())
    }

    /// Writes a check record under its key. A record is
    /// rewritable, so this replaces one already there; the caller writes it
    /// with the tags in the state it wants.
    ///
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an encode or environment failure.
    pub fn put_check(&mut self, record: &CheckRecord) -> Result<(), DbError> {
        let bytes = postcard::to_allocvec(record)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        self.put(
            Table::Checks,
            &check_key(record.checked, record.kind, &record.input_hash),
            &bytes,
        )
    }

    /// Removes a check record, returning whether one was present.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_check(
        &mut self,
        checked: CellKey,
        kind: CheckKind,
        input_hash: &[u8; 32],
    ) -> Result<bool, DbError> {
        self.delete(Table::Checks, &check_key(checked, kind, input_hash))
    }

    /// Removes every check record for one artifact, returning how many were
    /// removed.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_checks_for(&mut self, checked: CellKey) -> Result<usize, DbError> {
        let keys: Vec<Vec<u8>> = self
            .view
            .prefix_iter(Table::Checks, &checked.0.to_be_bytes())?
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        let mut removed = 0;
        for key in keys {
            if self.delete(Table::Checks, &key)? {
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Removes a call row, returning whether one was present.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn delete_call(&mut self, factory: DefinitionId, call: CellKey) -> Result<bool, DbError> {
        self.delete(Table::Calls, &pair_key(factory.0, call.0))
    }

    /// Every call row: `(factory, call key, candidates)`, read inside the
    /// transaction.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn calls(&self) -> Result<Vec<(DefinitionId, CellKey, Vec<CellKey>)>, DbError> {
        let mut out = Vec::new();
        for (key, value) in self.view.iter(Table::Calls)? {
            if key.len() != 16 {
                continue;
            }
            out.push((
                DefinitionId(be_u64(&key[..8])),
                CellKey(be_u64(&key[8..])),
                decode_candidates(&value)?,
            ));
        }
        Ok(out)
    }

    /// Inserts every cell of a library, replacing existing ones, and records
    /// its name and units.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn put_library(&mut self, library: &Library) -> Result<(), DbError> {
        self.set_library_name(&library.name)?;
        self.put(
            Table::Meta,
            KEY_LIBRARY_VERSION,
            &library.version.to_le_bytes()[..],
        )?;
        self.set_units(library.units)?;
        for cell in library.cells() {
            self.put_cell(cell, InsertPolicy::Force)?;
        }
        Ok(())
    }

    /// Deletes a cell, returning whether it existed.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on a decode or environment failure.
    pub fn delete_cell(&mut self, name: &str) -> Result<bool, DbError> {
        let existing: Option<Vec<u8>> = self
            .view
            .get(Table::Cells, name.as_bytes())?
            .map(|value| value.into_owned());
        let Some(value) = existing else {
            return Ok(false);
        };
        for child in forward_refs(&decode_cell(CellId::new(0), split(&value)?.1)?) {
            self.remove_parent(&child, name)?;
        }
        self.delete(Table::Cells, name.as_bytes())?;
        Ok(true)
    }

    /// Whether the transaction has written anything yet.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Commits all changes atomically.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn commit(self) -> Result<(), DbError> {
        let mut view = self.view;
        if self.dirty {
            let next = read_revision_row(&*view)? + 1;
            view.put(Table::Meta, KEY_REVISION, &next.to_le_bytes())?;
        }
        view.commit()
    }

    /// Discards all changes.
    ///
    /// # Errors
    ///
    /// Returns [`DbError`] on an environment failure.
    pub fn abort(self) -> Result<(), DbError> {
        self.view.abort()
    }

    fn add_parent(&mut self, child: &str, parent: &str) -> Result<(), DbError> {
        let mut set = match self.view.get(Table::Parents, child.as_bytes())? {
            Some(bytes) => decode_names(&bytes),
            None => BTreeSet::new(),
        };
        set.insert(parent.to_owned());
        let encoded = encode_names(&set);
        self.put(Table::Parents, child.as_bytes(), &encoded)?;
        Ok(())
    }

    fn remove_parent(&mut self, child: &str, parent: &str) -> Result<(), DbError> {
        let mut set = match self.view.get(Table::Parents, child.as_bytes())? {
            Some(bytes) => decode_names(&bytes),
            None => return Ok(()),
        };
        set.remove(parent);
        if set.is_empty() {
            self.delete(Table::Parents, child.as_bytes())?;
        } else {
            let encoded = encode_names(&set);
            self.put(Table::Parents, child.as_bytes(), &encoded)?;
        }
        Ok(())
    }
}

/// Decodes a stored definition record.
fn decode_definition(bytes: &[u8]) -> Result<DefinitionMeta, DbError> {
    postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))
}

fn validate_format(bytes: &[u8]) -> Result<(), DbError> {
    let raw: [u8; 4] = bytes.try_into().map_err(|_| DbError::UnsupportedFormat {
        found: 0,
        expected: FORMAT_VERSION,
    })?;
    let found = u32::from_le_bytes(raw);
    if found != FORMAT_VERSION {
        return Err(DbError::UnsupportedFormat {
            found,
            expected: FORMAT_VERSION,
        });
    }
    Ok(())
}

/// The rows that register `init`'s units and definitions, as a fresh store
/// would hold them after `Transaction::register` and `set_units`.
fn seed_rows(init: &StoreInit<'_>) -> Result<SeedRows, DbError> {
    let mut rows: BTreeMap<(Table, Vec<u8>), Vec<u8>> = BTreeMap::new();
    if let Some(units) = init.units {
        rows.insert(
            (Table::Meta, KEY_UNITS_USER.to_vec()),
            units.db_in_user.to_le_bytes().to_vec(),
        );
        rows.insert(
            (Table::Meta, KEY_UNITS_METERS.to_vec()),
            units.db_in_meters.to_le_bytes().to_vec(),
        );
    }
    let mut revisions = HashSet::new();
    let mut factories: HashMap<DefinitionId, FactoryRecord> = HashMap::new();
    for meta in init.definitions {
        if revisions.insert((meta.id, meta.code_hash)) {
            let bytes = postcard::to_allocvec(meta)
                .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
            rows.insert(
                (
                    Table::Revisions,
                    pair_key(meta.id.0, meta.code_hash.0).to_vec(),
                ),
                bytes,
            );
        }
        let record = FactoryRecord {
            id: meta.id,
            name: meta.name.clone(),
            kind: meta.kind,
            latest: meta.code_hash,
        };
        if let Some(old) = factories.get(&meta.id) {
            if old == &record {
                continue;
            }
            if old.kind != record.kind || old.name != record.name {
                rows.remove(&(Table::Meta, factory_leaf_key(old).to_vec()));
            }
        }
        let bytes = postcard::to_allocvec(&record)
            .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
        let leaf = factory_leaf_key(&record).to_vec();
        rows.insert((Table::Meta, leaf), record.name.as_bytes().to_vec());
        rows.insert(
            (Table::Factories, record.id.0.to_be_bytes().to_vec()),
            bytes,
        );
        factories.insert(record.id, record);
    }
    Ok(rows
        .into_iter()
        .map(|((table, key), value)| (table, key, value))
        .collect())
}

/// Validates the store's format version, or returns the rows that stamp and
/// seed a fresh store when no version is recorded yet.
fn initialize_rows(view: &dyn ReadView, init: &StoreInit<'_>) -> Result<Option<SeedRows>, DbError> {
    match view.get(Table::Meta, KEY_FORMAT)? {
        Some(bytes) => {
            validate_format(&bytes)?;
            Ok(None)
        }
        None => {
            // A store with no recorded version but with rows is one this
            // engine did not write: an older store from before the gate.
            // Refuse it, rather than stamp it current and meet its
            // old-format artifacts later as a decode error.
            let has_rows = view.len(Table::Factories)? > 0
                || view.len(Table::Cells)? > 0
                || view.len(Table::Artifacts)? > 0;
            if has_rows {
                return Err(DbError::UnsupportedFormat {
                    found: 0,
                    expected: FORMAT_VERSION,
                });
            }
            let seed = seed_rows(init)?;
            let mut rows = Vec::with_capacity(seed.len() + 2);
            rows.push((
                Table::Meta,
                KEY_FORMAT.to_vec(),
                FORMAT_VERSION.to_le_bytes().to_vec(),
            ));
            if !seed.is_empty() {
                let next = read_revision_row(view)? + 1;
                rows.push((
                    Table::Meta,
                    KEY_REVISION.to_vec(),
                    next.to_le_bytes().to_vec(),
                ));
            }
            rows.extend(seed);
            Ok(Some(rows))
        }
    }
}

/// A 16-byte key of two big-endian `u64`s, so a prefix scan by the first
/// returns its rows in order of the second.
fn pair_key(first: u64, second: u64) -> [u8; 16] {
    let mut key = [0u8; 16];
    key[..8].copy_from_slice(&first.to_be_bytes());
    key[8..].copy_from_slice(&second.to_be_bytes());
    key
}

/// A big-endian `u64` from (the first eight of) `bytes`.
fn be_u64(bytes: &[u8]) -> u64 {
    let mut buffer = [0u8; 8];
    let take = bytes.len().min(8);
    buffer[..take].copy_from_slice(&bytes[..take]);
    u64::from_be_bytes(buffer)
}

// Keep the index in the same transaction as the factory. Hash the leaf
// for bounded keys; check the actual leaf as well when reading a bucket.
fn factory_leaf_prefix(kind: DefinitionKind, name: &str) -> [u8; 10] {
    let mut key = [0; 10];
    key[0] = b'F';
    key[1] = kind as u8;
    key[2..].copy_from_slice(&gdsf_types::definition_id(name).0.to_be_bytes());
    key
}

fn factory_leaf_key(factory: &FactoryRecord) -> [u8; 18] {
    let mut key = [0; 18];
    key[..10].copy_from_slice(&factory_leaf_prefix(
        factory.kind,
        gdsf_types::conventions::leaf(&factory.name),
    ));
    key[10..].copy_from_slice(&factory.id.0.to_be_bytes());
    key
}

fn read_factories_named(
    view: &dyn ReadView,
    kind: DefinitionKind,
    name: &str,
) -> Result<Vec<String>, DbError> {
    let mut names = Vec::new();
    for (_, bytes) in view.prefix_iter(Table::Meta, &factory_leaf_prefix(kind, name))? {
        let qualified = String::from_utf8(bytes).map_err(|_| DbError::Encode(EncodeError::Utf8))?;
        if gdsf_types::conventions::leaf(&qualified) == name {
            names.push(qualified);
        }
    }
    names.sort();
    Ok(names)
}

fn decode_factory(bytes: &[u8]) -> Result<FactoryRecord, DbError> {
    postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))
}

fn decode_artifact(bytes: &[u8]) -> Result<Artifact, DbError> {
    postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))
}

fn decode_candidates(bytes: &[u8]) -> Result<Vec<CellKey>, DbError> {
    let keys: Vec<u64> = postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
    Ok(keys.into_iter().map(CellKey).collect())
}

/// A process entry's key: a kind byte then a big-endian fingerprint, so a
/// prefix scan by kind returns one structure's entries in fingerprint order.
fn process_key(kind: ProcessKind, fingerprint: u64) -> [u8; 9] {
    let mut key = [0u8; 9];
    key[0] = kind.code();
    key[1..].copy_from_slice(&fingerprint.to_be_bytes());
    key
}

fn decode_context(bytes: &[u8]) -> Result<ContextRecord, DbError> {
    postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))
}

fn read_context(view: &dyn ReadView, id: u64) -> Result<Option<ContextRecord>, DbError> {
    match view.get(Table::Contexts, &id.to_be_bytes())? {
        Some(bytes) => Ok(Some(decode_context(&bytes)?)),
        None => Ok(None),
    }
}

fn read_factory(view: &dyn ReadView, id: DefinitionId) -> Result<Option<FactoryRecord>, DbError> {
    match view.get(Table::Factories, &id.0.to_be_bytes())? {
        Some(bytes) => Ok(Some(decode_factory(&bytes)?)),
        None => Ok(None),
    }
}

fn read_revision(
    view: &dyn ReadView,
    factory: DefinitionId,
    fingerprint: CodeHash,
) -> Result<Option<DefinitionMeta>, DbError> {
    match view.get(Table::Revisions, &pair_key(factory.0, fingerprint.0))? {
        Some(bytes) => Ok(Some(decode_definition(&bytes)?)),
        None => Ok(None),
    }
}

fn read_artifact(view: &dyn ReadView, id: CellKey) -> Result<Option<Artifact>, DbError> {
    match view.get(Table::Artifacts, &id.0.to_be_bytes())? {
        Some(bytes) => Ok(Some(decode_artifact(&bytes)?)),
        None => Ok(None),
    }
}

fn decode_artifact_head(bytes: &[u8]) -> Result<(Artifact, &[u8]), DbError> {
    Artifact::decode_without_circuit(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error)))
}

fn read_artifact_head(
    view: &dyn ReadView,
    id: CellKey,
) -> Result<Option<(Artifact, Vec<u8>)>, DbError> {
    match view.get(Table::Artifacts, &id.0.to_be_bytes())? {
        Some(bytes) => {
            let (artifact, tail) = decode_artifact_head(&bytes)?;
            Ok(Some((artifact, tail.to_vec())))
        }
        None => Ok(None),
    }
}

fn read_artifact_identity(
    view: &dyn ReadView,
    id: CellKey,
) -> Result<Option<(DefinitionId, Params)>, DbError> {
    match view.get(Table::Artifacts, &id.0.to_be_bytes())? {
        Some(bytes) => Ok(Some(
            Artifact::decode_identity(&bytes)
                .map_err(|error| DbError::Encode(EncodeError::Definition(error)))?,
        )),
        None => Ok(None),
    }
}

/// The leading fields of postcard-encoded [`Artifact`], in declaration order.
/// Postcard is positional, so decoding these and discarding the rest stops
/// before the payload and circuit.
#[derive(serde::Deserialize)]
struct ArtifactPrefix {
    _factory: DefinitionId,
    _revision: CodeHash,
    _context: ContextId,
    _params: Params,
    _consumed: Vec<CellKey>,
    inputs: Vec<(DefinitionId, CodeHash)>,
    files: Vec<FileInput>,
    _extra: Vec<(DefinitionId, CodeHash)>,
    bindings: Vec<NameBinding>,
}

fn decode_artifact_deps(bytes: &[u8]) -> Result<ArtifactDeps, DbError> {
    let (prefix, _): (ArtifactPrefix, &[u8]) = postcard::take_from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))?;
    Ok(ArtifactDeps {
        inputs: prefix.inputs,
        files: prefix.files,
        bindings: prefix.bindings,
    })
}

fn read_artifact_deps(view: &dyn ReadView, id: CellKey) -> Result<Option<ArtifactDeps>, DbError> {
    match view.get(Table::Artifacts, &id.0.to_be_bytes())? {
        Some(bytes) => Ok(Some(decode_artifact_deps(&bytes)?)),
        None => Ok(None),
    }
}

/// A check record's key: the checked artifact, the kind, then the fingerprint,
/// so one artifact's checks scan in kind then hash order.
fn check_key(checked: CellKey, kind: CheckKind, input_hash: &[u8; 32]) -> [u8; 41] {
    let mut key = [0u8; 41];
    key[..8].copy_from_slice(&checked.0.to_be_bytes());
    key[8] = kind.code();
    key[9..].copy_from_slice(input_hash);
    key
}

fn decode_check(bytes: &[u8]) -> Result<CheckRecord, DbError> {
    postcard::from_bytes(bytes)
        .map_err(|error| DbError::Encode(EncodeError::Definition(error.to_string())))
}

fn read_check(
    view: &dyn ReadView,
    checked: CellKey,
    kind: CheckKind,
    input_hash: &[u8; 32],
) -> Result<Option<CheckRecord>, DbError> {
    match view.get(Table::Checks, &check_key(checked, kind, input_hash))? {
        Some(bytes) => Ok(Some(decode_check(&bytes)?)),
        None => Ok(None),
    }
}

fn read_candidates(
    view: &dyn ReadView,
    factory: DefinitionId,
    call: CellKey,
) -> Result<Vec<CellKey>, DbError> {
    match view.get(Table::Calls, &pair_key(factory.0, call.0))? {
        Some(bytes) => decode_candidates(&bytes),
        None => Ok(Vec::new()),
    }
}

fn split(value: &[u8]) -> Result<(u64, &[u8]), DbError> {
    if value.len() < 8 {
        return Err(DbError::Encode(EncodeError::Truncated));
    }
    let mut version = [0u8; 8];
    version.copy_from_slice(&value[..8]);
    Ok((u64::from_le_bytes(version), &value[8..]))
}

fn forward_refs(cell: &Cell) -> BTreeSet<String> {
    forward_ref_names(cell)
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn forward_ref_names(cell: &Cell) -> BTreeSet<&str> {
    cell.elements
        .iter()
        .filter_map(|element| match element {
            Element::Sref(sref) => Some(sref.sname.as_str()),
            Element::Aref(aref) => Some(aref.sname.as_str()),
            _ => None,
        })
        .collect()
}

fn encode_names(names: &BTreeSet<String>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(
        &u32::try_from(names.len())
            .expect("name count fits u32")
            .to_le_bytes(),
    );
    for name in names {
        out.extend_from_slice(
            &u32::try_from(name.len())
                .expect("name length fits u32")
                .to_le_bytes(),
        );
        out.extend_from_slice(name.as_bytes());
    }
    out
}

fn decode_names(bytes: &[u8]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if bytes.len() < 4 {
        return out;
    }
    let count = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    let mut position = 4;
    for _ in 0..count {
        if position + 4 > bytes.len() {
            break;
        }
        let length = u32::from_le_bytes(bytes[position..position + 4].try_into().unwrap()) as usize;
        position += 4;
        if position + length > bytes.len() {
            break;
        }
        if let Ok(name) = std::str::from_utf8(&bytes[position..position + length]) {
            out.insert(name.to_owned());
        }
        position += length;
    }
    out
}

/// The stored revision; a store that never committed a change reads 0.
fn read_revision_row(view: &dyn ReadView) -> Result<u64, DbError> {
    Ok(match view.get(Table::Meta, KEY_REVISION)? {
        Some(bytes) => u64::from_le_bytes(bytes.as_ref().try_into().unwrap_or([0; 8])),
        None => 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MemoryHost;
    use quickcheck_macros::quickcheck;
    use std::sync::Arc;

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn resetting_an_old_store_preserves_local_files() {
        let dir = tempfile::tempdir().unwrap();
        let settings = dir.path().join("settings.json");
        std::fs::write(&settings, r#"{"editor":{"vim":true}}"#).unwrap();
        let local_dir = dir.path().join("local");
        std::fs::create_dir(&local_dir).unwrap();
        std::fs::write(local_dir.join("keep.txt"), "keep me").unwrap();
        let store = Store::open(dir.path()).unwrap();
        let mut write = store.backend.write().unwrap();
        write
            .put(Table::Meta, KEY_FORMAT, &0u32.to_le_bytes())
            .unwrap();
        write.put(Table::Factories, b"old", b"artifact").unwrap();
        write.commit().unwrap();
        drop(store);

        let (store, reset) = Store::open_or_reset(dir.path()).unwrap();
        assert!(reset);
        assert_eq!(
            store.backend.read().unwrap().len(Table::Factories).unwrap(),
            0
        );
        assert_eq!(
            std::fs::read_to_string(settings).unwrap(),
            r#"{"editor":{"vim":true}}"#
        );
        assert_eq!(
            std::fs::read_to_string(local_dir.join("keep.txt")).unwrap(),
            "keep me"
        );
        drop(store);
        assert!(!Store::open_or_reset(dir.path()).unwrap().1);
    }

    #[test]
    fn a_store_with_rows_but_no_version_is_refused() {
        // A store an older engine wrote has rows but no `format.version`: the
        // gate must refuse it, not stamp it current.
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let store = Store::open_host(host.clone()).unwrap();
        let mut write = store.backend.write().unwrap();
        write.put(Table::Factories, b"x", b"y").unwrap();
        write.commit().unwrap();
        let mut write = store.backend.write().unwrap();
        write.delete(Table::Meta, KEY_FORMAT).unwrap();
        write.commit().unwrap();
        drop(store);
        assert!(matches!(
            Store::open_host(host),
            Err(DbError::UnsupportedFormat { found: 0, .. })
        ));
    }

    #[test]
    fn a_fresh_store_records_the_current_version() {
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let store = Store::open_host(host.clone()).unwrap();
        drop(store);
        assert!(Store::open_host(host).is_ok());
    }

    #[test]
    fn a_snapshot_revision_stays_at_its_start() {
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let store = Store::open_host(host).unwrap();
        let snapshot = store.read().unwrap();
        assert_eq!(snapshot.snapshot_revision().unwrap(), 0);
        let mut write = store.write().unwrap();
        write.put(Table::Meta, b"key", b"value").unwrap();
        write.commit().unwrap();
        assert_eq!(snapshot.snapshot_revision().unwrap(), 0);
        assert_eq!(store.revision().unwrap(), 1);
        assert_eq!(store.read().unwrap().snapshot_revision().unwrap(), 1);
    }

    #[test]
    fn a_seeded_open_writes_units_and_definitions_in_one_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seeded");
        let straight = DefinitionMeta::new(
            "demo.straight",
            DefinitionKind::Primitive,
            vec![],
            CodeHash(7),
        );
        let mzi = DefinitionMeta::new("demo.mzi", DefinitionKind::Primitive, vec![], CodeHash(9));
        let units = Units {
            db_in_user: 2e-3,
            db_in_meters: 2e-9,
        };
        let defs = [straight.clone(), mzi.clone()];
        let init = StoreInit {
            units: Some(units),
            definitions: &defs,
        };
        let store = Store::open_with(&path, &init).unwrap();
        assert_eq!(store.revision().unwrap(), 1, "the seed commits once");
        let read = store.read().unwrap();
        assert_eq!(read.units().unwrap(), units);
        assert_eq!(
            read.definition(straight.id).unwrap(),
            Some(straight.clone())
        );
        assert_eq!(
            read.revision(mzi.id, mzi.code_hash).unwrap(),
            Some(mzi.clone())
        );
        assert_eq!(
            read.factories_named(DefinitionKind::Primitive, "mzi")
                .unwrap(),
            ["demo.mzi"]
        );
        drop(read);
        drop(store);

        let changed = [DefinitionMeta::new(
            "demo.changed",
            DefinitionKind::Primitive,
            vec![],
            CodeHash(1),
        )];
        let next = StoreInit {
            units: Some(Units::default()),
            definitions: &changed,
        };
        let store = Store::open_with(&path, &next).unwrap();
        assert_eq!(
            store.revision().unwrap(),
            1,
            "an existing store ignores the seed"
        );
        let read = store.read().unwrap();
        assert_eq!(read.units().unwrap(), units);
        assert_eq!(read.definition(mzi.id).unwrap(), Some(mzi));
        assert!(read
            .definition(gdsf_types::definition_id("demo.changed"))
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_seeded_host_open_writes_the_same_content() {
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let meta = DefinitionMeta::new(
            "demo.pad",
            DefinitionKind::CrossSection,
            vec![],
            CodeHash(3),
        );
        let defs = [meta.clone()];
        let units = Units {
            db_in_user: 1e-3,
            db_in_meters: 1e-9,
        };
        let init = StoreInit {
            units: Some(units),
            definitions: &defs,
        };
        let store = Store::open_host_with(host.clone(), &init).unwrap();
        assert_eq!(store.revision().unwrap(), 1);
        let read = store.read().unwrap();
        assert_eq!(read.units().unwrap(), units);
        assert_eq!(read.definition(meta.id).unwrap(), Some(meta.clone()));
        assert_eq!(
            read.factories_named(DefinitionKind::CrossSection, "pad")
                .unwrap(),
            ["demo.pad"]
        );
        drop(read);
        drop(store);
        let store = Store::open_host(host).unwrap();
        assert_eq!(store.revision().unwrap(), 1);
        assert_eq!(
            store.read().unwrap().definition(meta.id).unwrap(),
            Some(meta)
        );
    }

    #[test]
    fn clear_empties_every_table_but_the_format_version() {
        // An environment change invalidates every cached result: the store is
        // emptied in place, keeping only its identity.
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let store = Store::open_host(host.clone()).unwrap();
        let mut write = store.backend.write().unwrap();
        write.put(Table::Factories, b"f", b"1").unwrap();
        write.put(Table::Revisions, b"r", b"2").unwrap();
        write.put(Table::Artifacts, b"a", b"3").unwrap();
        write.put(Table::Cells, b"c", b"4").unwrap();
        write.put(Table::Meta, KEY_UNITS_USER, b"nm").unwrap();
        write.commit().unwrap();
        store.clear().unwrap();
        let read = store.backend.read().unwrap();
        for table in [
            Table::Factories,
            Table::Revisions,
            Table::Artifacts,
            Table::Cells,
        ] {
            assert_eq!(read.len(table).unwrap(), 0, "{table:?} not emptied");
        }
        assert!(read.get(Table::Meta, KEY_FORMAT).unwrap().is_some());
        drop(read);
        drop(store);
        // The cleared store is still current, not mistaken for an old engine's.
        assert!(Store::open_host(host).is_ok());
    }

    #[test]
    fn artifact_deps_matches_the_full_artifact() {
        let mut params = Params::new();
        params.set("length", gdsf_types::ParamValue::Float(3.0));
        let files = vec![FileInput {
            path: "input.gds".into(),
            digest: Some(9),
        }];
        let bindings = vec![NameBinding::QualifiedCell {
            name: "demo.child".into(),
            present: true,
        }];
        let extra = vec![(DefinitionId(7), CodeHash(8))];
        let mut names = std::collections::BTreeMap::new();
        names.insert(DefinitionId(2), "demo.child".to_owned());
        let artifact = Artifact {
            factory: DefinitionId(1),
            revision: CodeHash(2),
            context: ContextId(3),
            params,
            consumed: vec![CellKey(4), CellKey(5)],
            inputs: vec![
                (DefinitionId(1), CodeHash(2)),
                (DefinitionId(2), CodeHash(3)),
            ],
            files: files.clone(),
            extra,
            bindings: bindings.clone(),
            payload: gdsf_types::Payload::Cell,
            circuit: Some(gdsf_types::RecordedCircuit {
                module: gdsf_types::Module {
                    name: "demo.top".into(),
                    ..Default::default()
                },
                names,
                derived_from: Some(gdsf_types::Reference::new("demo.schematic", Params::new())),
            }),
        };
        let bytes = postcard::to_allocvec(&artifact).unwrap();
        let deps = decode_artifact_deps(&bytes).unwrap();
        assert_eq!(
            deps,
            ArtifactDeps {
                inputs: artifact.inputs.clone(),
                files,
                bindings,
            }
        );
        assert_eq!(decode_artifact(&bytes).unwrap(), artifact);
    }

    #[test]
    fn dump_rows_round_trips_through_apply_batch() {
        // The container's replica: the server dumps every table and the client
        // applies a batch back.
        let host: Arc<dyn crate::backend::TableHost> = Arc::new(MemoryHost::new());
        let store = Store::open_host(host).unwrap();
        store
            .apply_batch(vec![
                (0, b"cell".to_vec(), Some(b"value".to_vec())),
                (7, b"call".to_vec(), Some(b"other".to_vec())),
            ])
            .unwrap();
        let dump = store.dump_rows().unwrap();
        assert!(dump.iter().any(|(code, key, value)| {
            *code == 0 && key == b"cell" && value.as_deref() == Some(b"value".as_slice())
        }));
        assert!(dump
            .iter()
            .any(|(code, key, _)| *code == 7 && key == b"call"));
        // A `None` deletes: the row gone from a fresh dump.
        store
            .apply_batch(vec![(0, b"cell".to_vec(), None)])
            .unwrap();
        let dump = store.dump_rows().unwrap();
        assert!(!dump.iter().any(|(_, key, _)| key == b"cell"));
    }

    #[test]
    fn a_module_with_a_route_group_round_trips_through_postcard() {
        // `Module` is postcard-encoded in the store (a realization's recorded
        // circuit). Postcard is **positional**, so a
        // `skip_serializing_if` on a `LayoutFacet` field would omit it on write
        // while the reader still expects it: "hit the end of buffer" (format 49).
        //
        let empty = gdsf_types::Module {
            name: "c".to_owned(),
            ..gdsf_types::Module::default()
        };
        let bytes = postcard::to_allocvec(&empty).unwrap();
        let back: gdsf_types::Module = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, empty, "an empty layout facet is written, not skipped");

        let mut grouped = empty;
        grouped.layout.route_groups.push(gdsf_types::RouteGroup {
            id: "g1".to_owned(),
            name: "bus A".to_owned(),
            nets: vec!["n1".to_owned()],
            sketch: Some(gdsf_types::Sketch {
                id: "g1-hint".to_owned(),
                points: vec![[0, 0], [10, 0]],
                width: 2_000,
            }),
        });
        let bytes = postcard::to_allocvec(&grouped).unwrap();
        let back: gdsf_types::Module = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, grouped);
    }

    #[test]
    fn owner_presentation_round_trips_through_postcard() {
        use gdsf_types::{ModuleBuilder, Params, Placement, PortSpec, RelativePlacement};
        let mut module = ModuleBuilder::new("test")
            .port(PortSpec::new(
                "in",
                gdsf_types::PortBinding::rectangle(1, 0, 500),
            ))
            .place_at(
                "a",
                gdsf_types::definition_id("test.cell"),
                Params::new(),
                Placement {
                    origin: [10, 20],
                    strans: None,
                },
            )
            .build();
        let instance = &mut module.body.instances[0];
        instance.layout = Some(Placement {
            origin: [1000, 2000],
            strans: None,
        });
        instance.relative = Some(RelativePlacement::default());
        instance
            .schematic_text_offsets
            .labels
            .insert("name".into(), [1.0, 2.0]);
        instance
            .layout_text_offsets
            .ports
            .insert("o1".into(), [3.0, 4.0]);
        module.interface.ports[0].text_offset = Some([5.0, 6.0]);
        module.interface.ports[0].layout_text_offset = Some([7.0, 8.0]);
        for mirror in [
            gdsf_types::Mirror::Flag(false),
            gdsf_types::Mirror::OwnAxis(12.0),
        ] {
            module.body.instances[0].relative.as_mut().unwrap().mirror = mirror;
            let bytes = postcard::to_allocvec(&module).unwrap();
            let back: gdsf_types::Module = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(back, module);
        }
    }

    #[quickcheck]
    fn qc_artifact_deps_matches_the_full_artifact(
        meta: (u64, u64, u64, String, Vec<u64>, Vec<(u64, u64)>),
        rest: (
            Vec<(String, Option<u64>)>,
            Vec<(u64, u64)>,
            Vec<String>,
            bool,
            bool,
            Option<String>,
            Vec<(u64, String)>,
        ),
    ) -> bool {
        use gdsf_types::{
            ContextId, FileInput, NameBinding, ParamValue, Params, Payload, RecordedCircuit,
        };
        let (factory, revision, context, param_key, consumed, inputs) = meta;
        let (files, extra, bindings, payload_extra, has_circuit, circuit_name, circuit_names) =
            rest;
        let bounded = |text: String| -> String { text.chars().take(24).collect() };
        let mut params = Params::new();
        let key = bounded(param_key);
        if !key.is_empty() {
            params.set(key, ParamValue::Int(i64::try_from(factory % 1000).unwrap()));
        }
        let artifact = Artifact {
            factory: DefinitionId(factory),
            revision: CodeHash(revision),
            context: ContextId(context),
            params,
            consumed: consumed.into_iter().take(4).map(CellKey).collect(),
            inputs: inputs
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            files: files
                .into_iter()
                .take(4)
                .map(|(path, digest)| FileInput {
                    path: bounded(path),
                    digest,
                })
                .collect(),
            extra: extra
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            bindings: bindings
                .into_iter()
                .take(4)
                .map(|name| NameBinding::QualifiedCell {
                    name: bounded(name),
                    present: true,
                })
                .collect(),
            payload: if payload_extra {
                Payload::Simulation {
                    format: "demo.v1".to_owned(),
                    bytes: vec![u8::try_from(factory % 256).unwrap(); 3],
                }
            } else {
                Payload::Cell
            },
            circuit: has_circuit.then(|| RecordedCircuit {
                module: gdsf_types::Module {
                    name: bounded(circuit_name.unwrap_or_default()),
                    ..gdsf_types::Module::default()
                },
                names: circuit_names
                    .into_iter()
                    .take(3)
                    .map(|(id, name)| (DefinitionId(id), bounded(name)))
                    .collect(),
                derived_from: None,
            }),
        };
        let store = Store::open_memory().unwrap();
        let id = CellKey(factory.rotate_left(17) ^ revision ^ context);
        {
            let mut write = store.write().unwrap();
            write.put_artifact(id, &artifact).unwrap();
            write.commit().unwrap();
        }
        let read = store.read().unwrap();
        let expected = ArtifactDeps {
            inputs: artifact.inputs.clone(),
            files: artifact.files.clone(),
            bindings: artifact.bindings.clone(),
        };
        matches!(
            read.artifact_deps(id),
            Ok(Some(deps)) if deps == expected
        ) && read.artifact(id).ok().flatten() == Some(artifact)
    }
    #[test]
    fn artifact_head_matches_the_full_artifact() {
        let mut params = Params::new();
        params.set("length", gdsf_types::ParamValue::Float(3.0));
        let artifact = Artifact {
            factory: DefinitionId(1),
            revision: CodeHash(2),
            context: ContextId(3),
            params,
            consumed: vec![CellKey(4)],
            inputs: vec![(DefinitionId(1), CodeHash(2))],
            files: Vec::new(),
            extra: Vec::new(),
            bindings: Vec::new(),
            payload: gdsf_types::Payload::Cell,
            circuit: Some(gdsf_types::RecordedCircuit {
                module: gdsf_types::Module {
                    name: "demo.top".into(),
                    ..Default::default()
                },
                names: std::collections::BTreeMap::new(),
                derived_from: None,
            }),
        };
        let bytes = postcard::to_allocvec(&artifact).unwrap();
        let (head, tail) = decode_artifact_head(&bytes).unwrap();
        let mut expected = artifact.clone();
        expected.circuit = None;
        assert_eq!(head, expected);
        assert_eq!(Artifact::decode_circuit(tail).unwrap(), artifact.circuit);
        let (factory, params) = Artifact::decode_identity(&bytes).unwrap();
        assert_eq!(
            (factory, params),
            (artifact.factory, artifact.params.clone())
        );
        assert_eq!(decode_artifact(&bytes).unwrap(), artifact);
    }

    #[quickcheck]
    fn qc_artifact_head_identity_and_deps_match_full(
        meta: (u64, u64, u64, String, Vec<u64>, Vec<(u64, u64)>),
        rest: (
            Vec<(String, Option<u64>)>,
            Vec<(u64, u64)>,
            Vec<String>,
            bool,
            bool,
            Option<String>,
            Vec<(u64, String)>,
        ),
    ) -> bool {
        use gdsf_types::{
            ContextId, FileInput, NameBinding, ParamValue, Params, Payload, RecordedCircuit,
        };
        let (factory, revision, context, param_key, consumed, inputs) = meta;
        let (files, extra, bindings, payload_extra, has_circuit, circuit_name, circuit_names) =
            rest;
        let bounded = |text: String| -> String { text.chars().take(24).collect() };
        let mut params = Params::new();
        let key = bounded(param_key);
        if !key.is_empty() {
            params.set(key, ParamValue::Int(i64::try_from(factory % 1000).unwrap()));
        }
        let artifact = Artifact {
            factory: DefinitionId(factory),
            revision: CodeHash(revision),
            context: ContextId(context),
            params,
            consumed: consumed.into_iter().take(4).map(CellKey).collect(),
            inputs: inputs
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            files: files
                .into_iter()
                .take(4)
                .map(|(path, digest)| FileInput {
                    path: bounded(path),
                    digest,
                })
                .collect(),
            extra: extra
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            bindings: bindings
                .into_iter()
                .take(4)
                .map(|name| NameBinding::QualifiedCell {
                    name: bounded(name),
                    present: true,
                })
                .collect(),
            payload: if payload_extra {
                Payload::Simulation {
                    format: "demo.v1".to_owned(),
                    bytes: vec![u8::try_from(factory % 256).unwrap(); 3],
                }
            } else {
                Payload::Cell
            },
            circuit: has_circuit.then(|| RecordedCircuit {
                module: gdsf_types::Module {
                    name: bounded(circuit_name.unwrap_or_default()),
                    ..gdsf_types::Module::default()
                },
                names: circuit_names
                    .into_iter()
                    .take(3)
                    .map(|(id, name)| (DefinitionId(id), bounded(name)))
                    .collect(),
                derived_from: None,
            }),
        };
        let store = Store::open_memory().unwrap();
        let id = CellKey(factory.rotate_left(17) ^ revision ^ context);
        {
            let mut write = store.write().unwrap();
            write.put_artifact(id, &artifact).unwrap();
            write.commit().unwrap();
        }
        let read = store.read().unwrap();
        let mut expected = artifact.clone();
        expected.circuit = None;
        let Ok(full) = read.artifact(id) else {
            return false;
        };
        let Ok(head) = read.artifact_head(id) else {
            return false;
        };
        let Ok(identity) = read.artifact_identity(id) else {
            return false;
        };
        let Ok(deps) = read.artifact_deps(id) else {
            return false;
        };
        let expected_deps = ArtifactDeps {
            inputs: artifact.inputs.clone(),
            files: artifact.files.clone(),
            bindings: artifact.bindings.clone(),
        };
        full == Some(artifact.clone())
            && head.as_ref().is_some_and(|(head_artifact, tail)| {
                *head_artifact == expected
                    && Artifact::decode_circuit(tail).ok() == Some(artifact.circuit.clone())
            })
            && identity == Some((artifact.factory, artifact.params.clone()))
            && deps == Some(expected_deps)
    }
}
