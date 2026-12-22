//! The store's substrate: a small byte-table API, with one implementation per
//! engine.
//!
//! `gdsf-db` is written against [`ReadView`]/[`WriteView`] — `get`, `put`,
//! `delete`, `iter`, `prefix_iter`, `len` over eight named byte tables — so the
//! same `Store`/`Session`/`WriteTxn` logic, columnar encoding and format
//! version run on either substrate:
//!
//! - **LMDB** (`heed`) natively, the durable multi-process substrate, the only
//!   database engine, and
//! - a **table host** everywhere else: rows per
//!   table and an atomic batch apply, in process ([`MemoryHost`]) or, on the
//!   web, the page's shared tables.
//!
//! Only the substrate differs; nothing above this module knows which engine is
//! underneath.

use std::borrow::Cow;

use crate::store::DbError;

/// One of the store's eleven named byte tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Table {
    Cells,
    Meta,
    Parents,
    Documents,
    Factories,
    Revisions,
    Artifacts,
    Calls,
    Process,
    Contexts,
    Checks,
}

impl Table {
    /// The table's stable numeric code, as a table host keys it.
    pub(crate) fn code(self) -> u8 {
        match self {
            Table::Cells => 0,
            Table::Meta => 1,
            Table::Parents => 2,
            Table::Documents => 3,
            Table::Factories => 4,
            Table::Revisions => 5,
            Table::Artifacts => 6,
            Table::Calls => 7,
            Table::Process => 8,
            Table::Contexts => 9,
            Table::Checks => 10,
        }
    }

    /// Every table, in code order.
    pub(crate) fn all() -> [Table; 11] {
        [
            Table::Cells,
            Table::Meta,
            Table::Parents,
            Table::Documents,
            Table::Factories,
            Table::Revisions,
            Table::Artifacts,
            Table::Calls,
            Table::Process,
            Table::Contexts,
            Table::Checks,
        ]
    }

    /// A table from its stable code, or `None` if no table has it.
    pub(crate) fn from_code(code: u8) -> Option<Table> {
        Self::all().into_iter().find(|table| table.code() == code)
    }
}

/// Render any backend error as a [`DbError`]. The engines' error types are rich
/// but the store treats them uniformly.
#[cfg(not(target_family = "wasm"))]
fn backend<T, E: std::fmt::Display>(result: Result<T, E>) -> Result<T, DbError> {
    result.map_err(|error| DbError::Backend(error.to_string()))
}

/// A consistent, read-only view of the tables.
/// A table's `(key, value)` pairs, ordered by key.
pub type Rows = Vec<(Vec<u8>, Vec<u8>)>;

pub(crate) trait ReadView {
    /// Reads a value, borrowed from the view where the engine allows it.
    fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError>;
    /// Every `(key, value)` pair in a table, ordered by key.
    fn iter(&self, table: Table) -> Result<Rows, DbError>;
    /// Every pair whose key starts with `prefix`, ordered by key.
    fn prefix_iter(&self, table: Table, prefix: &[u8]) -> Result<Rows, DbError>;
    /// The number of pairs in a table.
    fn len(&self, table: Table) -> Result<usize, DbError>;
}

/// A mutable view. Reads through it see the transaction's own uncommitted
/// writes.
pub(crate) trait WriteView: ReadView {
    /// Inserts or replaces a value.
    fn put(&mut self, table: Table, key: &[u8], value: &[u8]) -> Result<(), DbError>;
    /// Removes a value, returning whether one was present.
    fn delete(&mut self, table: Table, key: &[u8]) -> Result<bool, DbError>;
    /// Commits all changes atomically.
    fn commit(self: Box<Self>) -> Result<(), DbError>;
    /// Discards all changes.
    fn abort(self: Box<Self>) -> Result<(), DbError>;
}

/// A store's durable (or in-memory) substrate.
pub(crate) trait Backend: Send + Sync {
    /// Begins a read view on a consistent snapshot.
    fn read(&self) -> Result<Box<dyn ReadView + '_>, DbError>;
    /// Begins a write view. Only one may be active at a time.
    fn write(&self) -> Result<Box<dyn WriteView + '_>, DbError>;
    /// Writes a compacted copy to `destination`, where the engine supports it.
    fn compact_to(&self, _destination: &std::path::Path) -> Result<(), DbError> {
        Err(DbError::Backend(
            "compaction is not supported by this backend".to_owned(),
        ))
    }
}

// ---------------------------------------------------------------------------
// Table hosts — every store that is not LMDB
// ---------------------------------------------------------------------------

/// A batch of writes, in order: `(table code, key, Some(value))` puts the value,
/// `(table code, key, None)` deletes the key.
pub type Batch = Vec<(u8, Vec<u8>, Option<Vec<u8>>)>;

/// Where a store that is not LMDB keeps its rows: the eight tables, by
/// [`Table::code`], and an atomic batch apply. The in-process
/// [`MemoryHost`] is one; on the web the page's shared tables are another.
pub trait TableHost: Send + Sync {
    /// A view of the tables: a snapshot where the host can provide one, else
    /// live.
    fn read(&self) -> Box<dyn TableRead + '_>;
    /// Applies a batch atomically: a reader sees all of it or none of it.
    ///
    /// # Errors
    ///
    /// Returns a message if the host could not apply it (nothing is applied).
    fn apply(&self, batch: Batch) -> Result<(), String>;
}

/// A read view of a [`TableHost`].
pub trait TableRead {
    /// A row's value.
    ///
    /// # Errors
    ///
    /// Returns a message if the host cannot be read.
    fn get(&self, table: u8, key: &[u8]) -> Result<Option<Vec<u8>>, String>;
    /// Every row whose key starts with `prefix` (all rows for an empty one),
    /// ordered by key.
    ///
    /// # Errors
    ///
    /// Returns a message if the host cannot be read.
    fn scan(&self, table: u8, prefix: &[u8]) -> Result<Rows, String>;
    /// The number of rows in a table.
    ///
    /// # Errors
    ///
    /// Returns a message if the host cannot be read.
    fn len(&self, table: u8) -> Result<usize, String>;
}

/// The in-process table host: a sorted map per table, shared copy-on-write, so
/// a read view is a snapshot a later commit does not change.
#[derive(Default)]
pub struct MemoryHost {
    tables: std::sync::RwLock<std::sync::Arc<Tables>>,
}

type Tables = [std::collections::BTreeMap<Vec<u8>, Vec<u8>>; 11];

impl MemoryHost {
    /// An empty host.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

struct MemoryRead(std::sync::Arc<Tables>);

fn table_index(table: u8) -> Result<usize, String> {
    let index = usize::from(table);
    if index < 11 {
        Ok(index)
    } else {
        Err(format!("unknown table code {table}"))
    }
}

impl TableRead for MemoryRead {
    fn get(&self, table: u8, key: &[u8]) -> Result<Option<Vec<u8>>, String> {
        Ok(self.0[table_index(table)?].get(key).cloned())
    }

    fn scan(&self, table: u8, prefix: &[u8]) -> Result<Rows, String> {
        Ok(self.0[table_index(table)?]
            .range(prefix.to_vec()..)
            .take_while(|(key, _)| key.starts_with(prefix))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect())
    }

    fn len(&self, table: u8) -> Result<usize, String> {
        Ok(self.0[table_index(table)?].len())
    }
}

impl TableHost for MemoryHost {
    fn read(&self) -> Box<dyn TableRead + '_> {
        let tables = self.tables.read().expect("tables poisoned");
        Box::new(MemoryRead(std::sync::Arc::clone(&tables)))
    }

    fn apply(&self, batch: Batch) -> Result<(), String> {
        for (table, _, _) in &batch {
            table_index(*table)?;
        }
        let mut guard = self.tables.write().expect("tables poisoned");
        // Copies the tables only while a reader still holds the old ones.
        let tables = std::sync::Arc::make_mut(&mut guard);
        for (table, key, value) in batch {
            let rows = &mut tables[usize::from(table)];
            match value {
                Some(value) => {
                    rows.insert(key, value);
                }
                None => {
                    rows.remove(&key);
                }
            }
        }
        Ok(())
    }
}

/// The byte-table seam over a [`TableHost`]: a write transaction buffers its
/// writes (reads through it see them) and commits them as one batch; one
/// writer at a time, as with LMDB.
pub(crate) struct HostBackend {
    host: std::sync::Arc<dyn TableHost>,
    writer: std::sync::Mutex<()>,
}

impl HostBackend {
    pub(crate) fn new(host: std::sync::Arc<dyn TableHost>) -> Self {
        HostBackend {
            host,
            writer: std::sync::Mutex::new(()),
        }
    }
}

fn hosted<T>(result: Result<T, String>) -> Result<T, DbError> {
    result.map_err(DbError::Backend)
}

struct HostRead<'a> {
    view: Box<dyn TableRead + 'a>,
}

impl ReadView for HostRead<'_> {
    fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError> {
        Ok(hosted(self.view.get(table.code(), key))?.map(Cow::Owned))
    }

    fn iter(&self, table: Table) -> Result<Rows, DbError> {
        hosted(self.view.scan(table.code(), &[]))
    }

    fn prefix_iter(&self, table: Table, prefix: &[u8]) -> Result<Rows, DbError> {
        hosted(self.view.scan(table.code(), prefix))
    }

    fn len(&self, table: Table) -> Result<usize, DbError> {
        hosted(self.view.len(table.code()))
    }
}

struct HostWrite<'a> {
    host: &'a dyn TableHost,
    base: Box<dyn TableRead + 'a>,
    /// The transaction's writes: the latest per key, `None` a delete.
    pending: std::collections::BTreeMap<(u8, Vec<u8>), Option<Vec<u8>>>,
    _writer: std::sync::MutexGuard<'a, ()>,
}

impl HostWrite<'_> {
    /// The rows of `table` starting with `prefix`, with this transaction's
    /// writes applied.
    fn merged(&self, table: Table, prefix: &[u8]) -> Result<Rows, DbError> {
        let code = table.code();
        let mut rows: std::collections::BTreeMap<Vec<u8>, Vec<u8>> =
            hosted(self.base.scan(code, prefix))?.into_iter().collect();
        for ((pending_table, key), value) in self.pending.range((code, prefix.to_vec())..) {
            if *pending_table != code || !key.starts_with(prefix) {
                break;
            }
            match value {
                Some(value) => {
                    rows.insert(key.clone(), value.clone());
                }
                None => {
                    rows.remove(key);
                }
            }
        }
        Ok(rows.into_iter().collect())
    }
}

impl ReadView for HostWrite<'_> {
    fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError> {
        if let Some(value) = self.pending.get(&(table.code(), key.to_vec())) {
            return Ok(value.as_deref().map(Cow::Borrowed));
        }
        Ok(hosted(self.base.get(table.code(), key))?.map(Cow::Owned))
    }

    fn iter(&self, table: Table) -> Result<Rows, DbError> {
        self.merged(table, &[])
    }

    fn prefix_iter(&self, table: Table, prefix: &[u8]) -> Result<Rows, DbError> {
        self.merged(table, prefix)
    }

    fn len(&self, table: Table) -> Result<usize, DbError> {
        let code = table.code();
        let mut len = hosted(self.base.len(code))?;
        for ((pending_table, key), value) in &self.pending {
            if *pending_table != code {
                continue;
            }
            let existed = hosted(self.base.get(code, key))?.is_some();
            match (existed, value.is_some()) {
                (false, true) => len += 1,
                (true, false) => len -= 1,
                _ => {}
            }
        }
        Ok(len)
    }
}

impl WriteView for HostWrite<'_> {
    fn put(&mut self, table: Table, key: &[u8], value: &[u8]) -> Result<(), DbError> {
        self.pending
            .insert((table.code(), key.to_vec()), Some(value.to_vec()));
        Ok(())
    }

    fn delete(&mut self, table: Table, key: &[u8]) -> Result<bool, DbError> {
        let present = self.get(table, key)?.is_some();
        self.pending.insert((table.code(), key.to_vec()), None);
        Ok(present)
    }

    fn commit(self: Box<Self>) -> Result<(), DbError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let batch: Batch = self
            .pending
            .into_iter()
            .map(|((table, key), value)| (table, key, value))
            .collect();
        hosted(self.host.apply(batch))
    }

    fn abort(self: Box<Self>) -> Result<(), DbError> {
        Ok(())
    }
}

impl Backend for HostBackend {
    fn read(&self) -> Result<Box<dyn ReadView + '_>, DbError> {
        Ok(Box::new(HostRead {
            view: self.host.read(),
        }))
    }

    fn write(&self) -> Result<Box<dyn WriteView + '_>, DbError> {
        let guard = self.writer.lock().expect("writer poisoned");
        Ok(Box::new(HostWrite {
            host: &*self.host,
            base: self.host.read(),
            pending: std::collections::BTreeMap::new(),
            _writer: guard,
        }))
    }
}

// ---------------------------------------------------------------------------
// LMDB — the native substrate
// ---------------------------------------------------------------------------

#[cfg(not(target_family = "wasm"))]
mod lmdb {
    use std::borrow::Cow;

    use heed::types::Bytes;
    use heed::{Database, Env, EnvOpenOptions, RoTxn, RwTxn, WithTls};

    use super::{backend, Backend, DbError, ReadView, Table, WriteView};

    type BytesDb = Database<Bytes, Bytes>;

    /// The eleven LMDB databases, opened once per environment.
    pub(crate) struct Dbs {
        cells: BytesDb,
        meta: BytesDb,
        parents: BytesDb,
        documents: BytesDb,
        factories: BytesDb,
        revisions: BytesDb,
        artifacts: BytesDb,
        calls: BytesDb,
        process: BytesDb,
        contexts: BytesDb,
        checks: BytesDb,
    }

    impl Dbs {
        fn table(&self, table: Table) -> BytesDb {
            match table {
                Table::Cells => self.cells,
                Table::Meta => self.meta,
                Table::Parents => self.parents,
                Table::Documents => self.documents,
                Table::Factories => self.factories,
                Table::Revisions => self.revisions,
                Table::Artifacts => self.artifacts,
                Table::Calls => self.calls,
                Table::Process => self.process,
                Table::Contexts => self.contexts,
                Table::Checks => self.checks,
            }
        }
    }

    /// The LMDB environment: one data file plus a lock sidecar, memory-mapped.
    ///
    /// A generous reader table, but LMDB's default per-thread slot caching:
    /// `MDB_NOTLS` was tried and reverted, because it makes every read
    /// transaction take the reader table's lock, so concurrent reads stop
    /// scaling (about 7-9x slower on eight threads,
    /// `crates/gdsf-sdk/tests/concurrency.rs`). The cost is that a process
    /// killed mid-read leaves its slots (one per reader thread) occupied — on
    /// Windows LMDB cannot reclaim a dead reader at all, its probe opening the
    /// process without `SYNCHRONIZE` — so the large table is the guard against
    /// `MDB_READERS_FULL`.
    pub(crate) struct LmdbBackend {
        pub(crate) env: Env,
        dbs: Dbs,
    }

    /// Rows to write when an environment is created: the store stamps its
    /// format and initial content inside the table-creation transaction.
    pub(crate) type SeedRows = Vec<(Table, Vec<u8>, Vec<u8>)>;

    /// A read view over an open write transaction, for seeding a freshly
    /// created environment before its first commit.
    struct LmdbSnapshot<'a, 'env> {
        txn: &'a RwTxn<'env>,
        dbs: &'a Dbs,
    }

    impl ReadView for LmdbSnapshot<'_, '_> {
        fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError> {
            Ok(self.dbs.table(table).get(self.txn, key)?.map(Cow::Borrowed))
        }

        fn iter(&self, table: Table) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).iter(self.txn)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn prefix_iter(
            &self,
            table: Table,
            prefix: &[u8],
        ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).prefix_iter(self.txn, prefix)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn len(&self, table: Table) -> Result<usize, DbError> {
            Ok(usize::try_from(self.dbs.table(table).len(self.txn)?).expect("len fits usize"))
        }
    }

    impl LmdbBackend {
        /// Opens (creating if needed) the environment at `path`, reserving
        /// `map_size` of address space and creating the eleven tables.
        ///
        /// # Safety note: this opens an environment; the caller must ensure a
        /// given path is open at most once in the process. [`super::super::Store::open`]
        /// enforces that with its open-path registry.
        #[cfg(test)]
        pub(crate) unsafe fn open(
            path: &std::path::Path,
            map_size: usize,
        ) -> Result<Self, DbError> {
            Self::open_with_seed(path, map_size, &mut |_| Ok(Vec::new()))
        }

        /// [`Self::open`], running `prepare` inside the table-creation write
        /// transaction when the environment has no complete set of tables yet.
        /// An existing complete environment opens its tables on a read
        /// transaction and writes nothing.
        pub(crate) unsafe fn open_with_seed(
            path: &std::path::Path,
            map_size: usize,
            prepare: &mut dyn FnMut(&dyn ReadView) -> Result<SeedRows, DbError>,
        ) -> Result<Self, DbError> {
            let mut options = EnvOpenOptions::new();
            options.map_size(map_size);
            options.max_dbs(11);
            // 126 is LMDB's default; 1024 leaves room for many killed readers
            // whose slots cannot be reclaimed on Windows.
            options.max_readers(1024);
            let env = options.open(path)?;

            let mut wtxn = env.write_txn()?;
            let dbs = Dbs {
                cells: env.create_database(&mut wtxn, Some("cells"))?,
                meta: env.create_database(&mut wtxn, Some("meta"))?,
                parents: env.create_database(&mut wtxn, Some("parents"))?,
                documents: env.create_database(&mut wtxn, Some("documents"))?,
                factories: env.create_database(&mut wtxn, Some("factories"))?,
                revisions: env.create_database(&mut wtxn, Some("revisions"))?,
                artifacts: env.create_database(&mut wtxn, Some("artifacts"))?,
                calls: env.create_database(&mut wtxn, Some("calls"))?,
                process: env.create_database(&mut wtxn, Some("process"))?,
                contexts: env.create_database(&mut wtxn, Some("contexts"))?,
                checks: env.create_database(&mut wtxn, Some("checks"))?,
            };
            let rows = {
                let snapshot = LmdbSnapshot {
                    txn: &wtxn,
                    dbs: &dbs,
                };
                prepare(&snapshot)?
            };
            for (table, key, value) in rows {
                dbs.table(table).put(&mut wtxn, &key, &value)?;
            }
            wtxn.commit()?;
            Ok(Self { env, dbs })
        }
    }

    impl Backend for LmdbBackend {
        fn read(&self) -> Result<Box<dyn ReadView + '_>, DbError> {
            let txn = match self.env.read_txn() {
                Err(heed::Error::Mdb(heed::MdbError::ReadersFull)) => {
                    // A killed worker can leave its reader slots occupied.
                    // Reclaim only dead readers, then retry once; a table of
                    // live readers must still report exhaustion.
                    self.env.clear_stale_readers()?;
                    self.env.read_txn()?
                }
                result => result?,
            };
            Ok(Box::new(LmdbRead {
                txn,
                dbs: &self.dbs,
            }))
        }

        fn write(&self) -> Result<Box<dyn WriteView + '_>, DbError> {
            Ok(Box::new(LmdbWrite {
                txn: self.env.write_txn()?,
                dbs: &self.dbs,
            }))
        }

        fn compact_to(&self, destination: &std::path::Path) -> Result<(), DbError> {
            std::fs::create_dir_all(destination)?;
            // Never over an existing store (its own path included): that
            // would truncate a live map.
            let target = destination.join("data.mdb");
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)?;
            if let Err(error) = self
                .env
                .copy_to_file(&mut file, heed::CompactionOption::Enabled)
            {
                // Not a half-written copy that would refuse every retry.
                drop(file);
                let _ = std::fs::remove_file(&target);
                return Err(error.into());
            }
            Ok(())
        }
    }

    struct LmdbRead<'env> {
        txn: RoTxn<'env, WithTls>,
        dbs: &'env Dbs,
    }

    impl ReadView for LmdbRead<'_> {
        fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError> {
            Ok(self
                .dbs
                .table(table)
                .get(&self.txn, key)?
                .map(Cow::Borrowed))
        }

        fn iter(&self, table: Table) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).iter(&self.txn)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn prefix_iter(
            &self,
            table: Table,
            prefix: &[u8],
        ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).prefix_iter(&self.txn, prefix)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn len(&self, table: Table) -> Result<usize, DbError> {
            Ok(usize::try_from(self.dbs.table(table).len(&self.txn)?).expect("len fits usize"))
        }
    }

    struct LmdbWrite<'env> {
        txn: RwTxn<'env>,
        dbs: &'env Dbs,
    }

    impl ReadView for LmdbWrite<'_> {
        fn get(&self, table: Table, key: &[u8]) -> Result<Option<Cow<'_, [u8]>>, DbError> {
            Ok(self
                .dbs
                .table(table)
                .get(&self.txn, key)?
                .map(Cow::Borrowed))
        }

        fn iter(&self, table: Table) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).iter(&self.txn)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn prefix_iter(
            &self,
            table: Table,
            prefix: &[u8],
        ) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
            let mut out = Vec::new();
            for entry in self.dbs.table(table).prefix_iter(&self.txn, prefix)? {
                let (key, value) = entry?;
                out.push((key.to_vec(), value.to_vec()));
            }
            Ok(out)
        }

        fn len(&self, table: Table) -> Result<usize, DbError> {
            Ok(usize::try_from(self.dbs.table(table).len(&self.txn)?).expect("len fits usize"))
        }
    }

    impl WriteView for LmdbWrite<'_> {
        fn put(&mut self, table: Table, key: &[u8], value: &[u8]) -> Result<(), DbError> {
            self.dbs.table(table).put(&mut self.txn, key, value)?;
            Ok(())
        }

        fn delete(&mut self, table: Table, key: &[u8]) -> Result<bool, DbError> {
            Ok(self.dbs.table(table).delete(&mut self.txn, key)?)
        }

        fn commit(self: Box<Self>) -> Result<(), DbError> {
            backend(self.txn.commit())
        }

        fn abort(self: Box<Self>) -> Result<(), DbError> {
            self.txn.abort();
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::{BufRead, BufReader, Write};
        use std::process::{Command, Stdio};

        #[test]
        fn reader_process() {
            let Some(path) = std::env::var_os("GDSF_DB_READER_PROBE") else {
                return;
            };
            let store = unsafe { LmdbBackend::open(path.as_ref(), 16 * 1024 * 1024) }.unwrap();
            let (ready, readers) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for _ in 0..store.env.max_readers() {
                    let ready = ready.clone();
                    let env = &store.env;
                    scope.spawn(move || {
                        let _txn = env.read_txn().unwrap();
                        ready.send(()).unwrap();
                        loop {
                            std::thread::park();
                        }
                    });
                }
                for _ in 0..store.env.max_readers() {
                    readers.recv().unwrap();
                }
                println!("readers ready");
                std::io::stdout().flush().unwrap();
            });
        }

        /// Many threads reading one environment all make progress and see a
        /// consistent value. The SDK lets one process build on several threads, and with `MDB_NOTLS` every read
        /// transaction claims and releases its slot under the reader table's
        /// short lock, so the readers must not serialize on it. Prints the
        /// throughput under `--nocapture`; it does not assert a wall-clock
        /// bound, so a busy machine cannot fail it.
        #[test]
        fn concurrent_readers_make_progress() {
            let dir = tempfile::tempdir().unwrap();
            let store = unsafe { LmdbBackend::open(dir.path(), 64 * 1024 * 1024) }.unwrap();
            let mut txn = store.write().unwrap();
            txn.put(Table::Meta, b"key", b"value").unwrap();
            txn.commit().unwrap();

            let threads = 8;
            let per_thread = 2_000;
            let started = std::time::Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    let store = &store;
                    scope.spawn(move || {
                        for _ in 0..per_thread {
                            let read = store.read().unwrap();
                            assert_eq!(
                                read.get(Table::Meta, b"key").unwrap().as_deref(),
                                Some(&b"value"[..]),
                            );
                        }
                    });
                }
            });
            let reads = threads * per_thread;
            let elapsed = started.elapsed();
            eprintln!(
                "concurrent_readers_make_progress: {reads} reads on {threads} threads in \
                 {elapsed:?} ({:.0} reads/s)",
                reads as f64 / elapsed.as_secs_f64(),
            );
        }

        /// The child of [`concurrent_processes_read`]: reads the store
        /// `GDSF_DB_READER_BENCH` points at `GDSF_DB_READER_BENCH_READS` times.
        #[test]
        fn reader_bench_child() {
            let Some(path) = std::env::var_os("GDSF_DB_READER_BENCH") else {
                return;
            };
            let store = unsafe { LmdbBackend::open(path.as_ref(), 64 * 1024 * 1024) }.unwrap();
            let reads: u32 = std::env::var("GDSF_DB_READER_BENCH_READS")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(2_000);
            for _ in 0..reads {
                let read = store.read().unwrap();
                assert_eq!(
                    read.get(Table::Meta, b"key").unwrap().as_deref(),
                    Some(&b"value"[..]),
                );
            }
        }

        /// Several processes reading one store at once, a host's shape: a
        /// realize is its own `gdsf` subprocess and native runs several at
        /// once. Tracks that the
        /// reader table does not serialize them into a crawl; it asserts only
        /// that every process finishes, so it cannot flake on timing.
        #[test]
        fn concurrent_processes_read() {
            let dir = tempfile::tempdir().unwrap();
            let store = unsafe { LmdbBackend::open(dir.path(), 64 * 1024 * 1024) }.unwrap();
            let mut txn = store.write().unwrap();
            txn.put(Table::Meta, b"key", b"value").unwrap();
            txn.commit().unwrap();

            let processes = 8;
            let reads = 2_000;
            let started = std::time::Instant::now();
            let children: Vec<_> = (0..processes)
                .map(|_| {
                    Command::new(std::env::current_exe().unwrap())
                        .args([
                            "--exact",
                            "backend::lmdb::tests::reader_bench_child",
                            "--nocapture",
                        ])
                        .env("GDSF_DB_READER_BENCH", dir.path())
                        .env("GDSF_DB_READER_BENCH_READS", reads.to_string())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                        .unwrap()
                })
                .collect();
            for mut child in children {
                assert!(child.wait().unwrap().success(), "a reader process failed");
            }
            let elapsed = started.elapsed();
            let total = processes * reads;
            eprintln!(
                "concurrent_processes_read: {total} reads over {processes} processes in \
                 {elapsed:?} ({:.0} reads/s)",
                total as f64 / elapsed.as_secs_f64(),
            );
        }

        #[test]
        // LMDB's Windows dead-reader probe calls `WaitForSingleObject` on a
        // handle opened without `SYNCHRONIZE`, so the call fails and a dead
        // reader is read as alive; `clear_stale_readers` reclaims nothing. The
        // store still opens and reads; only this forced-exhaustion recovery is
        // unavailable until the vendored LMDB requests the right access.
        #[cfg_attr(windows, ignore = "LMDB cannot reclaim dead readers on Windows")]
        fn read_recovers_slots_from_a_killed_process() {
            let dir = tempfile::tempdir().unwrap();
            let store = unsafe { LmdbBackend::open(dir.path(), 16 * 1024 * 1024) }.unwrap();
            let mut txn = store.write().unwrap();
            txn.put(Table::Meta, b"survives", b"value").unwrap();
            txn.commit().unwrap();

            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "backend::lmdb::tests::reader_process",
                    "--nocapture",
                ])
                .env("GDSF_DB_READER_PROBE", dir.path())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            while lines.next().expect("reader process exited").unwrap() != "readers ready" {}

            // Live readers must not be reclaimed, even when the table is full.
            let live_readers_full = matches!(
                store.read(),
                Err(DbError::Lmdb(heed::Error::Mdb(heed::MdbError::ReadersFull)))
            );
            child.kill().unwrap();
            child.wait().unwrap();
            assert!(live_readers_full);

            // Prove the killed process left the table full before exercising recovery.
            assert!(matches!(
                store.env.read_txn(),
                Err(heed::Error::Mdb(heed::MdbError::ReadersFull))
            ));
            let read = store
                .read()
                .expect("reclaim readers left by the killed process");
            assert_eq!(
                read.get(Table::Meta, b"survives").unwrap().as_deref(),
                Some(&b"value"[..])
            );
        }
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) use lmdb::LmdbBackend;
