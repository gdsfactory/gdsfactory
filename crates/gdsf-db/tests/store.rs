//! Store behaviour: durability, versions, policies, snapshots, cleanup.

use gdsf_db::{DbError, InsertPolicy, Store, WriteTxn};
use gdsf_types::{Bbox, Boundary, Cell, CellId, Element, Sref, Strans, Units};

#[test]
fn cell_leaf_index_tracks_committed_declarations() {
    use gdsf_types::{definition_id, CodeHash, DefinitionKind, FactoryRecord};

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let factory = |name: &str| FactoryRecord {
        id: definition_id(name),
        name: name.to_owned(),
        kind: DefinitionKind::Primitive,
        latest: CodeHash(1),
    };
    let mut txn = store.write().unwrap();
    for name in ["z.pad", "a.pad", "b.pads", "a.pad"] {
        txn.put_factory(&factory(name)).unwrap();
    }
    assert_eq!(
        txn.factories_named(DefinitionKind::Primitive, "pad")
            .unwrap(),
        ["a.pad", "z.pad"]
    );
    txn.commit().unwrap();
    let mut txn = store.write().unwrap();
    txn.put_factory(&FactoryRecord {
        kind: DefinitionKind::CrossSection,
        ..factory("z.pad")
    })
    .unwrap();
    txn.delete_factory(definition_id("a.pad")).unwrap();
    txn.commit().unwrap();
    let read = store.read().unwrap();
    assert!(read
        .factories_named(DefinitionKind::Primitive, "pad")
        .unwrap()
        .is_empty());
    assert_eq!(
        read.factories_named(DefinitionKind::CrossSection, "pad")
            .unwrap(),
        ["z.pad"]
    );
    assert_eq!(
        read.factories_named(DefinitionKind::Primitive, "pads")
            .unwrap(),
        ["b.pads"]
    );
}

fn boundary_cell(name: &str) -> Cell {
    Cell {
        id: CellId::new(0),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry: vec![0, 0, 10, 0, 10, 10, 0, 10, 0, 0].into(),
            props: vec![],
        })],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox {
            min: [0, 0],
            max: [10, 10],
        },
    }
}

fn reference_cell(name: &str, child: &str) -> Cell {
    Cell {
        id: CellId::new(0),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Sref(Sref {
            elflags: None,
            plex: None,
            sname: child.to_owned(),
            target: None,
            strans: Some(Strans::default()),
            origin: [0, 0],
            props: vec![],
            exact: None,
        })],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox {
            min: [0, 0],
            max: [10, 10],
        },
    }
}

fn units() -> Units {
    Units {
        db_in_user: 1e-3,
        db_in_meters: 1e-9,
    }
}

fn layer_cell(name: &str, layer: i16) -> Cell {
    let mut cell = boundary_cell(name);
    if let Element::Boundary(boundary) = &mut cell.elements[0] {
        boundary.layer = layer;
    }
    cell
}

fn insert(txn: &mut WriteTxn<'_>, cell: &Cell, policy: InsertPolicy) -> u64 {
    txn.put_cell(cell, policy).expect("put_cell")
}

#[test]
fn cells_using_layer_filters_by_layer() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    insert(&mut txn, &layer_cell("one", 1), InsertPolicy::Insert);
    insert(&mut txn, &layer_cell("two", 2), InsertPolicy::Insert);
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(session.cells_using_layer(1, 0).unwrap(), vec!["one"]);
    assert_eq!(session.cells_using_layer(2, 0).unwrap(), vec!["two"]);
    assert!(session.cells_using_layer(3, 0).unwrap().is_empty());
}

#[test]
fn reader_in_another_process_keeps_its_snapshot() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
    txn.commit().unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_store_probe"))
        .arg(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn probe");
    let mut stdin = child.stdin.take().expect("stdin");
    let mut lines = BufReader::new(child.stdout.take().expect("stdout")).lines();

    let first = lines.next().expect("first line").expect("read line");
    assert_eq!(first, "1", "probe sees the seeded cell");

    // The writer commits in this process while the probe holds its snapshot.
    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("b"), InsertPolicy::Insert);
    txn.commit().unwrap();
    writeln!(stdin, "go").expect("signal probe");

    let second = lines.next().expect("second line").expect("read line");
    let saw_b = lines.next().expect("third line").expect("read line");
    assert_eq!(second, "1", "probe snapshot is unchanged across processes");
    assert_eq!(saw_b, "false");
    child.wait().expect("wait");

    assert_eq!(store.read().unwrap().cell_count().unwrap(), 2);
}

#[test]
fn writes_reopens_and_reads_back() {
    let dir = tempfile::tempdir().unwrap();
    {
        let store = Store::open(dir.path()).unwrap();
        let mut txn = store.write().unwrap();
        txn.set_units(units()).unwrap();
        txn.set_library_name("proj").unwrap();
        insert(&mut txn, &boundary_cell("pad"), InsertPolicy::Insert);
        insert(
            &mut txn,
            &reference_cell("top", "pad"),
            InsertPolicy::Insert,
        );
        txn.commit().unwrap();
    }

    let store = Store::open(dir.path()).unwrap();
    let session = store.read().unwrap();
    assert_eq!(session.cell_count().unwrap(), 2);
    assert_eq!(session.units().unwrap(), units());
    assert_eq!(session.version("pad").unwrap(), Some(1));

    let stored = session.cell("pad").unwrap().expect("pad present");
    assert_eq!(stored.version, 1);
    assert_eq!(stored.cell.count(gdsf_types::ElementKind::Boundary), 1);

    // The assembled library resolves the reference and computes tops.
    let library = session.library().unwrap();
    assert_eq!(library.name, "proj");
    assert_eq!(library.cells().len(), 2);
    let top = library.cell_by_name("top").unwrap();
    let pad = library.cell_by_name("pad").unwrap();
    assert_eq!(top.elements[0].target(), Some(pad.id));
    assert_eq!(library.tops(), &[top.id]);
}

#[test]
fn version_conflict_is_refused_and_matching_version_replaces() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();

    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
    txn.commit().unwrap();

    // A stale expected version is refused.
    let mut txn = store.write().unwrap();
    let error = txn
        .put_cell(&boundary_cell("a"), InsertPolicy::ReplaceIfVersion(999))
        .unwrap_err();
    assert!(matches!(error, DbError::VersionConflict { found: 1, .. }));
    txn.abort().unwrap();

    // The correct version replaces, bumping to 2.
    let mut txn = store.write().unwrap();
    let version = insert(
        &mut txn,
        &boundary_cell("a"),
        InsertPolicy::ReplaceIfVersion(1),
    );
    txn.commit().unwrap();
    assert_eq!(version, 2);
    assert_eq!(store.read().unwrap().version("a").unwrap(), Some(2));
}

#[test]
fn insert_fails_if_exists_and_force_overwrites() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();

    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
    let error = txn
        .put_cell(&boundary_cell("a"), InsertPolicy::Insert)
        .unwrap_err();
    assert!(matches!(error, DbError::AlreadyExists(_)));
    let version = insert(&mut txn, &boundary_cell("a"), InsertPolicy::Force);
    txn.commit().unwrap();

    assert_eq!(version, 2);
    assert_eq!(store.read().unwrap().version("a").unwrap(), Some(2));
}

#[test]
fn reader_keeps_a_snapshot_while_the_writer_commits() {
    use std::sync::mpsc;
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(Store::open(dir.path()).unwrap());

    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
    txn.commit().unwrap();

    // LMDB keeps one reader slot per thread, so the snapshot reader lives on
    // its own thread (the same mechanism that gives separate processes their
    // own snapshots).
    let (ready_tx, ready_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let reader = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            let session = store.read().unwrap();
            assert_eq!(session.cell_count().unwrap(), 1);
            let revision = session.snapshot_revision().unwrap();
            ready_tx.send(revision).unwrap();
            go_rx.recv().unwrap();
            // After the writer commits, this snapshot is unchanged.
            assert_eq!(session.snapshot_revision().unwrap(), revision);
            assert_eq!(session.cell_count().unwrap(), 1);
            assert!(session.cell("b").unwrap().is_none());
        })
    };

    let before = ready_rx.recv().unwrap();
    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("b"), InsertPolicy::Insert);
    txn.commit().unwrap();
    go_tx.send(()).unwrap();
    reader.join().unwrap();

    // A fresh session sees the committed state.
    let after = store.read().unwrap();
    assert_eq!(after.snapshot_revision().unwrap(), before + 1);
    assert_eq!(after.cell_count().unwrap(), 2);
    assert!(after.cell("b").unwrap().is_some());
}

#[test]
fn aborted_write_leaves_no_trace() {
    let dir = tempfile::tempdir().unwrap();
    {
        let store = Store::open(dir.path()).unwrap();
        let mut txn = store.write().unwrap();
        insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
        // Simulate an interrupted write: never commit.
        txn.abort().unwrap();
    }

    let store = Store::open(dir.path()).unwrap();
    let session = store.read().unwrap();
    assert_eq!(session.cell_count().unwrap(), 0);
    assert!(session.cell("a").unwrap().is_none());
}

#[test]
fn cleanup_compacts_and_preserves_data() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();

    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("a"), InsertPolicy::Insert);
    for _ in 0..50 {
        insert(&mut txn, &boundary_cell("a"), InsertPolicy::Force);
    }
    insert(&mut txn, &boundary_cell("b"), InsertPolicy::Insert);
    txn.commit().unwrap();
    assert!(store.read().unwrap().cell("a").unwrap().is_some());

    let compacted = dir.path().join("compacted");
    store.compact_to(&compacted).unwrap();

    let reopened = Store::open(&compacted).unwrap();
    let session = reopened.read().unwrap();
    assert_eq!(session.cell_count().unwrap(), 2);
    assert_eq!(session.version("a").unwrap(), Some(51));
}

#[test]
fn reverse_reference_index_tracks_edits() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();

    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("child"), InsertPolicy::Insert);
    insert(
        &mut txn,
        &reference_cell("parent", "child"),
        InsertPolicy::Insert,
    );
    txn.commit().unwrap();

    assert_eq!(
        store.read().unwrap().parents_of("child").unwrap(),
        vec!["parent".to_owned()]
    );

    // Replace the parent so it no longer references child.
    let mut txn = store.write().unwrap();
    insert(&mut txn, &boundary_cell("parent"), InsertPolicy::Force);
    txn.commit().unwrap();
    assert!(store
        .read()
        .unwrap()
        .parents_of("child")
        .unwrap()
        .is_empty());

    // Re-add the reference, then delete the parent.
    let mut txn = store.write().unwrap();
    insert(
        &mut txn,
        &reference_cell("parent", "child"),
        InsertPolicy::Force,
    );
    txn.commit().unwrap();
    assert_eq!(
        store.read().unwrap().parents_of("child").unwrap(),
        vec!["parent".to_owned()]
    );

    let mut txn = store.write().unwrap();
    assert!(txn.delete_cell("parent").unwrap());
    txn.commit().unwrap();
    assert!(store
        .read()
        .unwrap()
        .parents_of("child")
        .unwrap()
        .is_empty());
    assert_eq!(store.read().unwrap().cell_count().unwrap(), 1);
}

#[test]
fn ingests_a_real_file_into_the_store() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/gdsfactory-test-data/gds/mzi.gds");
    let bytes = std::fs::read(&path).expect("read mzi.gds (run `just init`)");
    let library = gdsf_types::ingest(&bytes).expect("ingest");

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    txn.put_library(&library).unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(session.cell_count().unwrap(), library.cells().len());
    let reloaded = session.library().unwrap();
    assert_eq!(reloaded.cells().len(), library.cells().len());
    let mzi = reloaded
        .cell_by_name("mzi_gdsfactorypcomponentspmzispmzi_DL10_LY2_LX0p1_Bbend_7527f8b6")
        .unwrap();
    assert_eq!(mzi.count(gdsf_types::ElementKind::Sref), 16);
}

#[test]
fn documents_round_trip_as_opaque_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    txn.put_document("project", b"hello postcard").unwrap();
    txn.put_document("other", b"x").unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(
        session.document("project").unwrap().as_deref(),
        Some(&b"hello postcard"[..])
    );
    assert_eq!(session.document("missing").unwrap(), None);
    assert_eq!(session.document_names().unwrap(), vec!["other", "project"]);
    drop(session);

    let mut txn = store.write().unwrap();
    assert!(txn.delete_document("project").unwrap());
    assert!(!txn.delete_document("project").unwrap());
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(session.document("project").unwrap(), None);
    assert_eq!(session.document_names().unwrap(), vec!["other"]);
}

#[test]
fn process_and_context_round_trip() {
    use gdsf_types::{ContextRecord, ProcessKind};
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    txn.put_process(ProcessKind::LayerMap, 7, b"{\"WG\":[1,0]}")
        .unwrap();
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(ProcessKind::LayerMap, 7);
    txn.put_context(42, &ContextRecord::new("demo", entries))
        .unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(
        session
            .process(ProcessKind::LayerMap, 7)
            .unwrap()
            .as_deref(),
        Some(&b"{\"WG\":[1,0]}"[..])
    );
    assert_eq!(session.process(ProcessKind::LayerMap, 8).unwrap(), None);
    assert_eq!(
        session.process_fingerprints(ProcessKind::LayerMap).unwrap(),
        vec![7]
    );
    let record = session.context(42).unwrap().unwrap();
    assert_eq!(record.name, "demo");
    assert_eq!(record.fingerprint(ProcessKind::LayerMap), Some(7));
    assert_eq!(session.contexts().unwrap().len(), 1);
}

#[test]
fn opening_the_same_store_twice_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    // LMDB must not open an environment twice in one process.
    let error = match Store::open(dir.path()) {
        Ok(_) => panic!("second open should be refused"),
        Err(error) => error,
    };
    assert!(matches!(error, DbError::AlreadyOpen(_)));
    drop(store);
    // Once the first handle is gone, it can be opened again.
    let reopened = Store::open(dir.path()).unwrap();
    assert!(reopened.read().is_ok());
}

#[test]
fn artifacts_and_calls_round_trip() {
    use gdsf_types::{
        cell_name, definition_id, Artifact, CodeHash, DefinitionKind, DefinitionMeta,
        FactoryRecord, ParamValue, Params, Payload,
    };

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();

    let factory = definition_id("demo.mzi");
    let meta = DefinitionMeta::new(
        "demo.mzi",
        DefinitionKind::Primitive,
        Vec::new(),
        CodeHash(7),
    );
    let mut params = Params::new();
    params.set("n", ParamValue::Int(2));
    let mut module = gdsf_types::Module::default();
    let (from, to) = (
        gdsf_types::Terminal::Interface("a".into()),
        gdsf_types::Terminal::Interface("b".into()),
    );
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n".into(),
        terminals: vec![from.clone(), to.clone()],
    });
    let mut graph = gdsf_types::NetGraph::between(from, to, vec![], None);
    graph.edges[0].free = true;
    graph
        .split(0, 0, 0.5, &|port| match port {
            gdsf_types::Terminal::Interface(name) if name == "a" => Some(([0, 0], 0.)),
            _ => Some(([100, 0], 180.)),
        })
        .unwrap();
    assert_eq!(
        graph.edges[0].to_direction,
        Some(gdsf_types::Cardinal::West)
    );
    assert_eq!(
        graph.edges[1].from_direction,
        Some(gdsf_types::Cardinal::East)
    );
    module.networks.insert("n".into(), graph.clone());
    graph.materializer = Some(gdsf_types::builtin_materializer_reference());
    module.layout.networks.insert("n".into(), graph);
    let artifact = Artifact {
        factory,
        revision: CodeHash(7),
        context: gdsf_types::ContextId(0),
        params,
        consumed: vec![],
        inputs: vec![(factory, CodeHash(7))],
        files: Vec::new(),
        extra: Vec::new(),
        bindings: Vec::new(),
        payload: Payload::Cell,
        circuit: Some(gdsf_types::RecordedCircuit {
            module,
            names: Default::default(),
            derived_from: None,
        }),
    };
    let id = artifact.id();

    let mut txn = store.write().unwrap();
    txn.put_factory(&FactoryRecord {
        id: factory,
        name: meta.name.clone(),
        kind: meta.kind,
        latest: meta.code_hash,
    })
    .unwrap();
    txn.put_revision(&meta).unwrap();
    txn.put_artifact(id, &artifact).unwrap();
    txn.add_candidate(factory, artifact.call_key(), id).unwrap();
    txn.add_candidate(factory, artifact.call_key(), id).unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    assert_eq!(session.artifact(id).unwrap(), Some(artifact.clone()));
    assert_eq!(session.definition(factory).unwrap(), Some(meta.clone()));
    assert_eq!(session.revision(factory, CodeHash(7)).unwrap(), Some(meta));
    assert_eq!(
        session.candidates(factory, artifact.call_key()).unwrap(),
        vec![id],
        "a candidate is listed once"
    );
    assert_eq!(session.factory_artifacts(factory).unwrap(), vec![id]);
    assert!(session
        .factory_artifacts(definition_id("demo.other"))
        .unwrap()
        .is_empty());
    drop(session);

    // The cell a cell artifact holds is an ordinary row here: removing the
    // pair together is the SDK's job.
    let name = cell_name("demo.mzi", id);
    let mut txn = store.write().unwrap();
    txn.put_cell(&boundary_cell(&name), InsertPolicy::Insert)
        .unwrap();
    txn.commit().unwrap();
    let mut txn = store.write().unwrap();
    assert!(txn.delete_cell(&name).unwrap());
    assert!(txn.delete_artifact(id).unwrap());
    txn.commit().unwrap();
    assert!(store.read().unwrap().artifact(id).unwrap().is_none());
}

#[test]
fn check_records_round_trip_and_scan_by_artifact() {
    use gdsf_types::{CellKey, CheckKind, CheckRecord, CheckReport, CheckStatus};

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let checked = CellKey(7);
    let record = |kind, hash, status| CheckRecord {
        checked,
        kind,
        input_hash: hash,
        status,
        tool_version: "test".to_owned(),
        report: CheckReport {
            format: "test.v1".to_owned(),
            bytes: b"problems".to_vec(),
        },
        tags: [(0, vec!["viewed".to_owned()])].into_iter().collect(),
        remote: None,
        created_at: "now".to_owned(),
    };

    let mut txn = store.write().unwrap();
    txn.put_check(&record(
        CheckKind::Connectivity,
        [1; 32],
        CheckStatus::Failed,
    ))
    .unwrap();
    txn.put_check(&record(CheckKind::Lvs, [2; 32], CheckStatus::Passed))
        .unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    let read = session
        .check(checked, CheckKind::Connectivity, &[1; 32])
        .unwrap()
        .expect("the record is there");
    assert_eq!(read.report.bytes, b"problems");
    assert_eq!(read.tags.get(&0), Some(&vec!["viewed".to_owned()]));
    assert!(session
        .check(checked, CheckKind::Connectivity, &[9; 32])
        .unwrap()
        .is_none());

    // One artifact's records scan together, in kind order.
    let for_artifact = session.checks_for(checked).unwrap();
    assert_eq!(for_artifact.len(), 2);
    assert_eq!(for_artifact[0].kind, CheckKind::Connectivity);
    assert_eq!(for_artifact[1].kind, CheckKind::Lvs);
    assert!(session.checks_for(CellKey(8)).unwrap().is_empty());
    drop(session);

    // Rewritable: the same key replaces in place.
    let mut txn = store.write().unwrap();
    txn.put_check(&record(
        CheckKind::Connectivity,
        [1; 32],
        CheckStatus::Passed,
    ))
    .unwrap();
    txn.commit().unwrap();
    let session = store.read().unwrap();
    assert_eq!(session.checks().unwrap().len(), 2);
    assert_eq!(
        session
            .check(checked, CheckKind::Connectivity, &[1; 32])
            .unwrap()
            .unwrap()
            .status,
        CheckStatus::Passed
    );
    drop(session);

    let mut txn = store.write().unwrap();
    assert_eq!(txn.delete_checks_for(checked).unwrap(), 2);
    assert!(!txn.delete_check(checked, CheckKind::Lvs, &[2; 32]).unwrap());
    txn.commit().unwrap();
    assert!(store.read().unwrap().checks().unwrap().is_empty());
}
