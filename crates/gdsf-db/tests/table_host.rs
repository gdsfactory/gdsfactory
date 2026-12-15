//! The table host: the store over the in-process
//! [`MemoryHost`] and over a host of the test's own, exercised natively so the
//! seam the web uses is covered where the test suite runs.

use std::sync::{Arc, Mutex};

use gdsf_db::{Batch, InsertPolicy, MemoryHost, Rows, Store, TableHost, TableRead};
use gdsf_types::{Bbox, Cell, CellId};

fn empty_cell(name: &str) -> Cell {
    Cell {
        id: CellId::new(0),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    }
}

#[test]
fn memory_host_round_trips_a_cell() {
    let store = Store::open_memory().expect("open in-memory store");
    {
        let mut txn = store.write().expect("write txn");
        let version = txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
        assert_eq!(version, 1);
        txn.commit().unwrap();
    }
    let session = store.read().expect("read txn");
    assert_eq!(session.names().unwrap(), vec!["a".to_owned()]);
    assert_eq!(session.cell_count().unwrap(), 1);
    let stored = session.cell("a").unwrap().expect("cell present");
    assert_eq!(stored.version, 1);
    assert_eq!(stored.cell.name, "a");
}

#[test]
fn memory_host_commits_atomically() {
    let store = Store::open_memory().expect("open in-memory store");
    {
        let mut txn = store.write().expect("write txn");
        txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
        txn.abort().unwrap();
    }
    // An aborted transaction leaves nothing behind.
    let session = store.read().expect("read txn");
    assert_eq!(session.cell_count().unwrap(), 0);
}

#[test]
fn memory_host_tracks_versions() {
    let store = Store::open_memory().expect("open in-memory store");
    {
        let mut txn = store.write().expect("write txn");
        txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
        txn.commit().unwrap();
    }
    {
        let mut txn = store.write().expect("write txn");
        let version = txn
            .put_cell(&empty_cell("a"), InsertPolicy::ReplaceIfVersion(1))
            .unwrap();
        assert_eq!(version, 2);
        txn.commit().unwrap();
    }
    let session = store.read().expect("read txn");
    assert_eq!(session.version("a").unwrap(), Some(2));
}

#[test]
fn a_reader_keeps_its_snapshot_across_a_commit() {
    let store = Store::open_memory().unwrap();
    let mut txn = store.write().unwrap();
    txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
    txn.commit().unwrap();
    let before = store.read().unwrap();
    let mut txn = store.write().unwrap();
    txn.put_cell(&empty_cell("b"), InsertPolicy::Force).unwrap();
    txn.delete_cell("a").unwrap();
    txn.commit().unwrap();
    assert_eq!(
        before.names().unwrap(),
        vec!["a".to_owned()],
        "the old snapshot"
    );
    assert_eq!(store.read().unwrap().names().unwrap(), vec!["b".to_owned()]);
}

#[test]
fn a_write_transaction_sees_its_own_writes() {
    let store = Store::open_memory().unwrap();
    let mut txn = store.write().unwrap();
    txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
    txn.put_cell(&empty_cell("b"), InsertPolicy::Force).unwrap();
    txn.commit().unwrap();
    let mut txn = store.write().unwrap();
    txn.put_cell(&empty_cell("c"), InsertPolicy::Force).unwrap();
    assert!(txn.delete_cell("a").unwrap());
    assert!(
        !txn.delete_cell("a").unwrap(),
        "already deleted in this transaction"
    );
    assert_eq!(txn.names().unwrap(), vec!["b".to_owned(), "c".to_owned()]);
    txn.commit().unwrap();
    let session = store.read().unwrap();
    assert_eq!(
        session.names().unwrap(),
        vec!["b".to_owned(), "c".to_owned()]
    );
    assert_eq!(session.cell_count().unwrap(), 2);
}

/// A host of the test's own over a [`MemoryHost`], recording each batch.
#[derive(Default)]
struct Recording {
    inner: MemoryHost,
    batches: Mutex<Vec<usize>>,
}

impl TableHost for Recording {
    fn read(&self) -> Box<dyn TableRead + '_> {
        self.inner.read()
    }

    fn apply(&self, batch: Batch) -> Result<(), String> {
        self.batches.lock().unwrap().push(batch.len());
        self.inner.apply(batch)
    }
}

#[test]
fn a_commit_is_one_batch_to_the_host() {
    let host = Arc::new(Recording::default());
    let store = Store::open_host(host.clone()).unwrap();
    let opened = host.batches.lock().unwrap().len();
    let mut txn = store.write().unwrap();
    txn.put_cell(&empty_cell("a"), InsertPolicy::Force).unwrap();
    txn.put_cell(&empty_cell("b"), InsertPolicy::Force).unwrap();
    txn.commit().unwrap();
    let batches = host.batches.lock().unwrap().clone();
    assert_eq!(batches.len(), opened + 1, "one apply per commit");
    // A second store over the same host sees the same rows.
    let other = Store::open_host(host.clone()).unwrap();
    assert_eq!(
        other.read().unwrap().names().unwrap(),
        vec!["a".to_owned(), "b".to_owned()]
    );
    let rows: Rows = host.read().scan(0, b"").unwrap();
    assert_eq!(rows.len(), 2, "the cells table holds both");
}

#[test]
fn clearing_a_table_host_empties_every_table() {
    let host = MemoryHost::new();
    host.apply(vec![
        (0, b"a".to_vec(), Some(b"1".to_vec())),
        (1, b"b".to_vec(), Some(b"2".to_vec())),
    ])
    .unwrap();
    assert_eq!(host.read().len(0).unwrap(), 1);
    assert_eq!(host.read().len(1).unwrap(), 1);

    gdsf_db::clear_table_host(&host).unwrap();

    assert_eq!(host.read().len(0).unwrap(), 0);
    assert_eq!(host.read().len(1).unwrap(), 0);
}

#[test]
fn open_or_reset_opens_a_fresh_store_and_keeps_its_format() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store");
    let (store, reset) = Store::open_or_reset(&path).unwrap();
    assert!(!reset, "a fresh path is not a reset");
    drop(store);
    let (_store, reset) = Store::open_or_reset(&path).unwrap();
    assert!(!reset, "the recorded format is current");
}
