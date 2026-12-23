//! The store's invariants and its resolution rules: `Session::verify` finds
//! every structural break, the SDK's operations never make one, and a call
//! resolves to the candidate whose recorded inputs are current.

use std::path::Path;

use gdsf_sdk::gdsf_db::{InsertPolicy, Store};
use gdsf_sdk::{Build, Current, Invariant, Output, Project};
use gdsf_types::{
    cell_name, definition_id, Bbox, Cell, CellId, CellKey, CodeHash, ContextId, DefinitionKind,
    DefinitionMeta, Element, ParamSpec, ParamType, ParamValue, Params, Revisions, Sref,
};

/// A definition with an optional `width` parameter, default 500.
fn definition(name: &str, code_hash: u64) -> DefinitionMeta {
    DefinitionMeta::new(
        name,
        DefinitionKind::Primitive,
        vec![ParamSpec {
            name: "width".to_owned(),
            ty: ParamType::Int,
            default: Some(ParamValue::Int(500)),
        }],
        CodeHash(code_hash),
    )
}

/// An empty cell for the store to name.
fn empty_cell() -> Cell {
    Cell {
        id: CellId::new(0),
        name: String::new(),
        timestamps: [0; 12],
        elements: vec![],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    }
}

/// A cell for the store to name that places `name` at `key`, so the store
/// derives that it consumed it.
fn placing(name: &str, key: CellKey) -> Cell {
    let mut cell = empty_cell();
    cell.elements.push(Element::Sref(Sref {
        elflags: None,
        plex: None,
        sname: cell_name(name, key),
        target: None,
        strans: None,
        origin: [0, 0],
        props: vec![],
        exact: None,
    }));
    cell
}

/// A cell that places the plain cell `name`.
fn placing_plain(name: &str) -> Cell {
    let mut cell = placing("x", CellKey(0));
    if let Element::Sref(sref) = &mut cell.elements[0] {
        name.clone_into(&mut sref.sname);
    }
    cell
}

/// `cell` as a content-addressed route cell `<base>@<content address>`.
fn route(base: &str, mut cell: Cell) -> Cell {
    cell.name = base.to_owned();
    cell.name = gdsf_sdk::content_addressed_name(&cell);
    cell
}

/// Declares a revision: it becomes the factory's latest.
fn define(project: &Project, name: &str, code_hash: u64) -> DefinitionMeta {
    let meta = definition(name, code_hash);
    project.register(std::slice::from_ref(&meta)).unwrap();
    meta
}

fn width(value: i64) -> Params {
    let mut params = Params::new();
    params.set("width", ParamValue::Int(value));
    params
}

/// Builds `cell` as `meta` at `params` and publishes it: one build.
fn build(project: &Project, meta: &DefinitionMeta, params: &Params, cell: Cell) -> CellKey {
    let mut build = Build::new();
    let id = project
        .session()
        .unwrap()
        .stage(
            &mut build,
            meta,
            params,
            Output::Cell(cell),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    project.publish(&build).unwrap();
    id
}

/// Writes **directly to the store**, bypassing the SDK: the states these tests
/// need cannot be produced through it.
fn raw(path: &Path, edit: impl FnOnce(&mut gdsf_sdk::gdsf_db::WriteTxn<'_>)) {
    let store = Store::open(path).expect("open the raw store");
    let mut txn = store.write().expect("write");
    edit(&mut txn);
    txn.commit().expect("commit");
}

fn verify(path: &Path) -> Vec<Invariant> {
    Project::open(path)
        .unwrap()
        .session()
        .unwrap()
        .verify()
        .unwrap()
}

#[test]
fn a_consistent_store_verifies_clean() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let top = build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", key),
    );

    let session = project.session().unwrap();
    assert_eq!(session.verify().unwrap(), Vec::new());
    assert_eq!(
        session.current_key(parent.id, &Params::new()).unwrap(),
        Some(top)
    );
    assert!(session.cell(&cell_name("demo.mzi", top)).unwrap().is_some());
}

#[test]
fn omitted_defaults_name_the_same_call() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.straight", 1);
    let key = build(&project, &meta, &Params::new(), empty_cell());
    let session = project.session().unwrap();
    assert_eq!(
        session.current_key(meta.id, &width(500)).unwrap(),
        Some(key)
    );
    assert_eq!(session.current_key(meta.id, &width(300)).unwrap(), None);
}

#[test]
fn an_orphan_cell_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    drop(Project::open(&path).unwrap());
    let mut cell = empty_cell();
    cell.name = cell_name("demo.straight", CellKey(42));
    raw(&path, |txn| {
        txn.put_cell(&cell, InsertPolicy::Force).unwrap();
    });
    assert!(verify(&path).contains(&Invariant::CellWithoutArtifact { cell: cell.name }));
}

#[test]
fn an_artifact_without_its_cell_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let meta = define(&project, "demo.straight", 1);
    let key = build(&project, &meta, &Params::new(), empty_cell());
    drop(project);
    raw(&path, |txn| {
        txn.delete_cell(&cell_name("demo.straight", key)).unwrap();
    });
    assert!(verify(&path).contains(&Invariant::ArtifactWithoutCell {
        factory: meta.id,
        key
    }));
    // And it is no hit: a lookup rebuilds rather than serve nothing.
    let project = Project::open(&path).unwrap();
    assert!(project
        .session()
        .unwrap()
        .realized_cell(meta.id, &Params::new())
        .unwrap()
        .is_none());
}

#[test]
fn a_forgotten_child_leaves_its_consumer_dangling() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let top = build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", key),
    );
    let mut txn = project.transaction().unwrap();
    assert!(txn.forget_artifact(key).unwrap());
    txn.commit().unwrap();
    let found = project.session().unwrap().verify().unwrap();
    assert!(found.contains(&Invariant::DanglingConsumed {
        key: top,
        consumed: key
    }));
    assert!(found.contains(&Invariant::DanglingReference {
        cell: cell_name("demo.mzi", top),
        reference: cell_name("demo.straight", key),
    }));
}

#[test]
fn an_artifact_without_its_revision_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let old = define(&project, "demo.straight", 1);
    let key = build(&project, &old, &Params::new(), empty_cell());
    define(&project, "demo.straight", 2);
    drop(project);
    raw(&path, |txn| {
        txn.delete_revision(old.id, old.code_hash).unwrap();
    });
    assert!(verify(&path).contains(&Invariant::ArtifactWithoutRevision {
        factory: old.id,
        revision: old.code_hash,
        key
    }));
}

#[test]
fn a_stray_candidate_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let meta = define(&project, "demo.straight", 1);
    build(&project, &meta, &Params::new(), empty_cell());
    let call = gdsf_types::call_key(meta.id, ContextId(0), &width(500));
    drop(project);
    raw(&path, |txn| {
        txn.add_candidate(meta.id, call, CellKey(7)).unwrap();
    });
    assert!(verify(&path).contains(&Invariant::StrayCandidate {
        factory: meta.id,
        call,
        candidate: CellKey(7)
    }));
    // A stray candidate is skipped, not served.
    let project = Project::open(&path).unwrap();
    assert!(project
        .session()
        .unwrap()
        .realized_cell(meta.id, &Params::new())
        .unwrap()
        .is_some());
}

#[test]
fn a_new_revision_keeps_the_old_artifact_and_a_revert_hits_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let one = define(&project, "demo.straight", 1);
    let first = build(&project, &one, &Params::new(), empty_cell());

    let two = define(&project, "demo.straight", 2);
    assert_eq!(
        project
            .session()
            .unwrap()
            .current_key(one.id, &Params::new())
            .unwrap(),
        None,
        "the latest revision has no artifact yet"
    );
    let second = build(&project, &two, &Params::new(), empty_cell());
    assert_ne!(first, second);
    let session = project.session().unwrap();
    assert_eq!(
        session.current_key(one.id, &Params::new()).unwrap(),
        Some(second)
    );
    assert_eq!(session.realizations(one.id).unwrap().len(), 2);
    drop(session);

    // A process still running the first revision resolves its own artifact:
    // nothing was replaced.
    let mut revisions = Revisions::new();
    revisions.insert(one.id, one.code_hash);
    project.set_current(Current::declared(revisions));
    assert_eq!(
        project
            .session()
            .unwrap()
            .current_key(one.id, &Params::new())
            .unwrap(),
        Some(first)
    );
    project.set_current(Current::default());
    assert!(project.session().unwrap().verify().unwrap().is_empty());
}

#[test]
fn file_inputs_invalidate_both_staged_and_stored_ancestors() {
    use gdsf_sdk::{gdsf_scan::fingerprint::digest, StageInputs};
    use gdsf_types::FileInput;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shape");
    let project = Project::open(dir.path().join("store")).unwrap();
    let leaf = define(&project, "demo.leaf", 1);
    let parent = define(&project, "demo.parent", 2);
    let mut ids = Vec::new();
    for bytes in [b"one", b"two"] {
        std::fs::write(&path, bytes).unwrap();
        let mut staged = Build::new();
        let session = project.session().unwrap();
        let input = FileInput {
            path: path.to_str().unwrap().to_owned(),
            digest: Some(digest(bytes)),
        };
        let id = session
            .stage_with_inputs(
                &mut staged,
                &leaf,
                &width(2),
                Output::Cell(empty_cell()),
                StageInputs {
                    files: &[input.clone(), input.clone()],
                    ..StageInputs::default()
                },
                &Default::default(),
            )
            .unwrap();
        let key = session
            .stage(
                &mut staged,
                &parent,
                &width(2),
                Output::Cell(placing(&leaf.name, id)),
                &[],
                &Default::default(),
            )
            .unwrap();
        assert_eq!(staged.get(key).unwrap().artifact.files, [input]);
        // A measurement can read a file without placing its imported cell.
        // Even with identical bytes, the consumer and its parent need the
        // decoder revision that interpreted the interface.
        let decoder = definition_id(gdsf_types::definition::BUILTIN_IMPORT_CELL);
        for id in [id, key] {
            let mut old = staged.get(id).unwrap().artifact.clone();
            assert!(session.is_current(&old).unwrap());
            let (_, revision) = old
                .inputs
                .iter_mut()
                .find(|(factory, _)| *factory == decoder)
                .unwrap();
            *revision = CodeHash(revision.0.wrapping_sub(1));
            assert!(!session.is_current(&old).unwrap());
            old.inputs.retain(|(factory, _)| *factory != decoder);
            assert!(!session.is_current(&old).unwrap());
        }
        let lookup = || {
            session
                .lookup(&staged, parent.id, &width(2))
                .unwrap()
                .map(|hit| hit.id)
        };
        assert_eq!(lookup(), Some(key));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(lookup(), None);
        std::fs::write(&path, bytes).unwrap();
        drop(session);
        project.publish(&staged).unwrap();
        ids.push((id, key));
    }
    assert_ne!(ids[0].0, ids[1].0);
    assert_ne!(ids[0].1, ids[1].1);
    // An older candidate becomes current again when its input is restored.
    let session = project.session().unwrap();
    std::fs::write(&path, b"one").unwrap();
    assert_eq!(
        session
            .lookup(&Build::new(), parent.id, &width(2))
            .unwrap()
            .unwrap()
            .id,
        ids[0].1
    );
}

#[test]
fn a_changed_child_invalidates_its_consumers() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", key),
    );
    define(&project, "demo.straight", 2);
    let session = project.session().unwrap();
    assert_eq!(
        session.current_key(parent.id, &Params::new()).unwrap(),
        None
    );
}

#[test]
fn a_declared_caller_does_not_trust_a_factory_it_does_not_know() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", key),
    );

    let mut revisions = Revisions::new();
    revisions.insert(parent.id, parent.code_hash);
    project.set_current(Current::declared(revisions.clone()));
    assert_eq!(
        project
            .session()
            .unwrap()
            .current_key(parent.id, &Params::new())
            .unwrap(),
        None,
        "the child's revision is unknown, so the candidate is not current"
    );
    // The unknown input is reported with its declaration, so the caller can
    // observe it from its source file.
    let unknown = project
        .session()
        .unwrap()
        .unknown_inputs(parent.id, &Params::new())
        .unwrap();
    assert_eq!(unknown, vec![child.clone()]);
    // Over the latest revisions, the child falls back to its latest.
    project.set_current(Current::over_latest(revisions));
    assert!(project
        .session()
        .unwrap()
        .current_key(parent.id, &Params::new())
        .unwrap()
        .is_some());
}

#[test]
fn a_hit_and_a_republish_write_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.straight", 1);
    build(&project, &meta, &Params::new(), empty_cell());
    let before = project.revision().unwrap();

    let session = project.session().unwrap();
    assert!(session
        .lookup(&Build::new(), meta.id, &Params::new())
        .unwrap()
        .is_some());
    drop(session);
    // Publishing what the store already holds, and re-declaring an unchanged
    // revision, commit nothing.
    build(&project, &meta, &Params::new(), empty_cell());
    assert_eq!(project.register(&[meta]).unwrap(), 0);
    assert_eq!(project.revision().unwrap(), before);
}

#[test]
fn reset_empties_the_store_and_forgets_current() {
    // An environment change cannot be seen by a fingerprint, so a host empties
    // the store and forgets what it resolved against.
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.straight", 1);
    build(&project, &meta, &Params::new(), empty_cell());
    assert!(!project.session().unwrap().definitions().unwrap().is_empty());
    assert!(project.revision().unwrap() > 0);

    project.reset().unwrap();

    let session = project.session().unwrap();
    assert!(session.definitions().unwrap().is_empty());
    assert!(session
        .lookup(&Build::new(), meta.id, &Params::new())
        .unwrap()
        .is_none());
    drop(session);
    assert_eq!(*project.current(), Current::default());
    // The store is still open and usable: a later registration lands.
    assert_eq!(project.register(&[definition("demo.mzi", 1)]).unwrap(), 1);
}

#[test]
fn cleanup_keeps_what_current_artifacts_reach() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let old_child = build(&project, &child, &Params::new(), empty_cell());
    let old_top = build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", old_child),
    );
    let kept = build(&project, &child, &width(300), empty_cell());

    // The child changes; the parent is rebuilt on the new child.
    let child = define(&project, "demo.straight", 2);
    let new_child = build(&project, &child, &Params::new(), empty_cell());
    let new_top = build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", new_child),
    );

    let report = project.cleanup(&[kept]).unwrap();
    assert_eq!(report.artifacts, 2, "the old parent and the old child go");
    assert_eq!(
        report.revisions, 0,
        "the old child revision is still named by `kept`"
    );
    let session = project.session().unwrap();
    assert!(session.artifact(old_top).unwrap().is_none());
    assert!(session.artifact(old_child).unwrap().is_none());
    assert!(session.artifact(kept).unwrap().is_some());
    assert!(session.artifact(new_top).unwrap().is_some());
    assert!(session.artifact(new_child).unwrap().is_some());
    assert!(session.verify().unwrap().is_empty());
    drop(session);

    let report = project.cleanup(&[]).unwrap();
    assert_eq!(report.artifacts, 1);
    assert_eq!(report.revisions, 1);
    assert!(project.session().unwrap().verify().unwrap().is_empty());
}

#[test]
fn a_reference_to_a_missing_cell_is_found() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let mut cell = placing("demo.gone", CellKey(9));
    cell.name = "top".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&cell).unwrap();
    txn.commit().unwrap();
    assert!(project
        .session()
        .unwrap()
        .verify()
        .unwrap()
        .contains(&Invariant::DanglingReference {
            cell: "top".to_owned(),
            reference: cell_name("demo.gone", CellKey(9)),
        }));
}

#[test]
fn an_artifact_cell_cannot_be_written_or_deleted_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.straight", 1);
    let key = build(&project, &meta, &Params::new(), empty_cell());
    let mut txn = project.transaction().unwrap();
    assert!(txn.delete_cell(&cell_name("demo.straight", key)).is_err());
    let mut cell = empty_cell();
    cell.name = cell_name("demo.straight", key);
    assert!(txn.save_cell(&cell).is_err());
}

/// A small deterministic RNG, so the state machine is reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn random_sequences_leave_the_store_consistent() {
    for seed in 0..4u64 {
        let dir = tempfile::tempdir().unwrap();
        let project = Project::open(dir.path().join("p")).unwrap();
        let mut metas = vec![
            define(&project, "demo.a", 1),
            define(&project, "demo.b", 1),
            define(&project, "demo.c", 1),
        ];
        let param_sets = [Params::new(), width(300)];

        let mut rng = Rng(seed.wrapping_mul(2_654_435_761).max(1));
        for step in 0..150 {
            let index = rng.below(metas.len() as u64) as usize;
            let meta = metas[index].clone();
            let params = param_sets[rng.below(param_sets.len() as u64) as usize].clone();
            match rng.below(6) {
                // Build it, placing another factory's current cell if there is one.
                0 | 1 => {
                    let other = &metas[rng.below(metas.len() as u64) as usize];
                    let cell = match project
                        .session()
                        .unwrap()
                        .current_key(other.id, &Params::new())
                        .unwrap()
                    {
                        Some(key) if other.id != meta.id => placing(&other.name, key),
                        _ => empty_cell(),
                    };
                    build(&project, &meta, &params, cell);
                }
                // Forget it, unless something consumes it.
                2 => {
                    let mut txn = project.transaction().unwrap();
                    txn.forget(meta.id, &params).unwrap();
                    txn.commit().unwrap();
                    // Forgetting a consumed artifact dangles its consumer by
                    // design; clean up so the walk below stays meaningful.
                    project.cleanup(&[]).unwrap();
                }
                // A code change: a new revision.
                3 | 4 => metas[index] = define(&project, &meta.name, rng.below(9) + 1),
                // Cleanup.
                _ => {
                    project.cleanup(&[]).unwrap();
                }
            }

            let session = project.session().unwrap();
            let found: Vec<Invariant> = session
                .verify()
                .unwrap()
                .into_iter()
                .filter(|found| {
                    !matches!(
                        found,
                        Invariant::DanglingConsumed { .. } | Invariant::DanglingReference { .. }
                    )
                })
                .collect();
            assert!(
                found.is_empty(),
                "seed {seed}, step {step} ({:?}): {found:?}",
                metas[index].name
            );

            // A read is unambiguous: the served cell is the current artifact's.
            for meta in &metas {
                for params in &param_sets {
                    if let Some(cell) = session.realized_cell(meta.id, params).unwrap() {
                        let current = session
                            .current_key(meta.id, params)
                            .unwrap()
                            .expect("a served cell has a current key");
                        assert_eq!(cell.name, cell_name(&meta.name, current));
                    }
                }
            }
        }
    }
}

#[test]
fn the_store_keeps_a_definition_the_scan_does_not_know() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.library", 1);
    build(&project, &meta, &Params::new(), empty_cell());
    let mut scanned = Revisions::new();
    scanned.insert(definition_id("demo.other"), CodeHash(3));
    project.set_current(Current::over_latest(scanned));
    assert!(project
        .session()
        .unwrap()
        .realized_cell(meta.id, &Params::new())
        .unwrap()
        .is_some());
}

#[test]
fn a_result_placing_an_unknown_artifact_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let parent = define(&project, "demo.mzi", 1);
    let mut build = Build::new();
    let error = project
        .session()
        .unwrap()
        .stage(
            &mut build,
            &parent,
            &Params::new(),
            Output::Cell(placing("demo.elsewhere", CellKey(5))),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::ForeignReference(_)),
        "{error}"
    );
    let error = project
        .session()
        .unwrap()
        .stage(
            &mut build,
            &parent,
            &Params::new(),
            Output::Cell(empty_cell()),
            &[CellKey(5)],
            &std::collections::HashMap::new(),
        )
        .unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::ForeignReference(_)),
        "{error}"
    );
}

#[test]
fn what_a_plain_cell_places_is_consumed_and_kept() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let circuit = define(&project, "demo.circuit", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    // A route cell: plain, placing the child artifact.
    let mut route = placing("demo.straight", key);
    route.name = "route.net".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&route).unwrap();
    txn.commit().unwrap();
    let mut top = empty_cell();
    top.elements = placing("route.net", CellKey(0)).elements;
    let id = build(&project, &circuit, &Params::new(), top);
    let artifact = project.session().unwrap().artifact(id).unwrap().unwrap();
    assert_eq!(
        artifact.consumed,
        vec![key],
        "looked through the route cell"
    );
    assert!(artifact.inputs.contains(&(child.id, child.code_hash)));

    // The child changes and is rebuilt: the circuit is stale, but the route
    // cell still places the old child, so cleanup keeps it.
    let child = define(&project, "demo.straight", 2);
    build(&project, &child, &Params::new(), empty_cell());
    project.cleanup(&[]).unwrap();
    let session = project.session().unwrap();
    assert!(session.artifact(key).unwrap().is_some());
    assert!(
        session.verify().unwrap().is_empty(),
        "{:?}",
        session.verify()
    );
}

#[test]
fn forgetting_a_factory_takes_what_was_built_from_it() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let top = build(
        &project,
        &parent,
        &Params::new(),
        placing("demo.straight", key),
    );
    let mut txn = project.transaction().unwrap();
    assert_eq!(txn.forget_definition(child.id).unwrap(), 2);
    txn.commit().unwrap();
    let session = project.session().unwrap();
    assert!(session.artifact(top).unwrap().is_none());
    assert!(session.verify().unwrap().is_empty());
}

#[test]
fn a_content_addressed_cell_goes_when_nothing_kept_places_it() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let circuit = define(&project, "demo.circuit", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let placed = route("route.net", placing("demo.straight", key));
    let mut orphan = placing("demo.straight", key);
    orphan.ports = vec![];
    orphan
        .elements
        .extend(placing("demo.straight", key).elements);
    let orphan = route("route.net", orphan);
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&placed).unwrap();
    txn.insert_cell(&orphan).unwrap();
    txn.commit().unwrap();
    let mut top = empty_cell();
    top.elements = placing(&placed.name, CellKey(0)).elements;
    build(&project, &circuit, &Params::new(), top);

    let report = project.cleanup(&[]).unwrap();
    assert_eq!(report.cells, 1, "only the route nothing places goes");
    let session = project.session().unwrap();
    assert!(session.cell(&placed.name).unwrap().is_some());
    assert!(session.cell(&orphan.name).unwrap().is_none());
    assert!(session.verify().unwrap().is_empty());
}

#[test]
fn rebuilding_an_artifact_makes_it_the_newest_candidate() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.circuit", 1);
    let mut first = empty_cell();
    first.ports = Vec::new();
    let a = build(&project, &meta, &Params::new(), first.clone());
    // A different result of the same call (say, a route that failed).
    let mut other = empty_cell();
    other.elements = placing("demo.circuit", a).elements;
    let b = build(&project, &meta, &Params::new(), other);
    assert_eq!(
        project
            .session()
            .unwrap()
            .current_key(meta.id, &Params::new())
            .unwrap(),
        Some(b)
    );
    // Building the first result again makes it the one served.
    build(&project, &meta, &Params::new(), first);
    assert_eq!(
        project
            .session()
            .unwrap()
            .current_key(meta.id, &Params::new())
            .unwrap(),
        Some(a)
    );
}

#[test]
fn a_plain_cell_a_result_places_is_checked_and_kept() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.wrap", 1);
    let mut build_missing = Build::new();
    let error = project
        .session()
        .unwrap()
        .stage(
            &mut build_missing,
            &meta,
            &Params::new(),
            Output::Cell(placing("imported", CellKey(0))),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::ForeignReference(_)),
        "{error}"
    );

    let mut imported = empty_cell();
    imported.name = "imported".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&imported).unwrap();
    txn.commit().unwrap();
    build(
        &project,
        &meta,
        &Params::new(),
        placing("imported", CellKey(0)),
    );
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&imported)
        .expect("the same content again is no replacement");
    let mut changed = imported.clone();
    changed.elements = placing("other", CellKey(0)).elements;
    let error = txn.save_cell(&changed).unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::PlacedCell(_)),
        "{error}"
    );
    let error = txn.delete_cell("imported").unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::PlacedCell(_)),
        "{error}"
    );
}

#[test]
fn a_root_cell_keeps_what_its_routes_place() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let route = route("route.net", placing("demo.straight", key));
    let mut top = placing(&route.name, CellKey(0));
    top.name = "top".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&route).unwrap();
    txn.insert_cell(&top).unwrap();
    txn.commit().unwrap();
    // The child changes: its old artifact is not current, but "top" keeps it
    // through its route.
    define(&project, "demo.straight", 2);
    project.cleanup(&[]).unwrap();
    let session = project.session().unwrap();
    assert!(session.artifact(key).unwrap().is_some());
    assert!(session.cell(&route.name).unwrap().is_some());
    assert!(session.verify().unwrap().is_empty());
}

#[test]
fn identical_content_is_recognised_whatever_the_element_order() {
    use gdsf_types::{Boundary, Element};
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.wrap", 1);
    let child = define(&project, "demo.straight", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let boundary = |x: i32| {
        Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry: vec![x, 0, x + 1, 0, x + 1, 1, x, 1, x, 0].into(),
            props: vec![],
        })
    };
    // Plain `outer` places plain `inner`, which places the child artifact;
    // elements of mixed kinds, which the store regroups.
    let mut inner = placing("demo.straight", key);
    inner.name = "inner".to_owned();
    inner.elements.insert(0, boundary(0));
    inner.elements.push(boundary(5));
    let mut outer = placing("inner", CellKey(0));
    outer.name = "outer".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&inner).unwrap();
    txn.save_cell(&outer).unwrap();
    txn.commit().unwrap();
    build(
        &project,
        &meta,
        &Params::new(),
        placing("outer", CellKey(0)),
    );

    let mut txn = project.transaction().unwrap();
    txn.save_cell(&inner)
        .expect("identical, in another order than stored");
    let mut changed = inner.clone();
    changed.elements.push(boundary(9));
    let error = txn.save_cell(&changed).unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::PlacedCell(_)),
        "placed through a plain cell: {error}"
    );
    assert!(txn.delete_cell("inner").is_err());
}

#[test]
fn negative_zero_is_zero_when_comparing_content() {
    use gdsf_types::{Element, Strans};
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = define(&project, "demo.wrap", 1);
    let child = define(&project, "demo.straight", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let with_angle = |angle: f64| {
        let mut cell = placing("demo.straight", key);
        cell.name = "inner".to_owned();
        if let Element::Sref(sref) = &mut cell.elements[0] {
            sref.strans = Some(Strans {
                reflection: false,
                abs_mag: false,
                abs_angle: false,
                mag: 1.0,
                angle,
            });
        }
        cell
    };
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&with_angle(-0.0)).unwrap();
    txn.commit().unwrap();
    build(
        &project,
        &meta,
        &Params::new(),
        placing("inner", CellKey(0)),
    );
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&with_angle(0.0))
        .expect("-0.0 and 0.0 are the same angle");
}

#[test]
fn cleanup_refuses_while_a_build_holds_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let lock = project.build_lock().unwrap();
    let error = project.cleanup(&[]).unwrap_err();
    assert!(matches!(error, gdsf_sdk::SdkError::Busy), "{error}");
    drop(lock);
    project.cleanup(&[]).expect("no build is running");
}

#[test]
fn a_publish_refuses_what_a_cleanup_removed_meanwhile() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let parent = define(&project, "demo.mzi", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    // Staged against the child, then the child goes (a new revision and a
    // cleanup), then the build publishes.
    let mut staged = Build::new();
    project
        .session()
        .unwrap()
        .stage(
            &mut staged,
            &parent,
            &Params::new(),
            Output::Cell(placing("demo.straight", key)),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    define(&project, "demo.straight", 2);
    project.cleanup(&[]).unwrap();
    let error = project.publish(&staged).unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::ForeignReference(_)),
        "{error}"
    );
    assert!(project.session().unwrap().verify().unwrap().is_empty());
}

#[test]
fn compaction_never_overwrites_a_store() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    define(&project, "demo.straight", 1);
    assert!(project.compact_to(&path).is_err(), "not over itself");
    assert!(project
        .session()
        .unwrap()
        .definition(gdsf_types::definition_id("demo.straight"))
        .unwrap()
        .is_some());
    project.compact_to(dir.path().join("copy")).unwrap();
}

#[test]
fn stale_staged_finds_what_a_cleanup_left_dangling_transitively() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let middle = define(&project, "demo.arm", 1);
    let top = define(&project, "demo.mzi", 1);
    let other = define(&project, "demo.pad", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let session = project.session().unwrap();
    let mut staged = Build::new();
    let arm = session
        .stage(
            &mut staged,
            &middle,
            &Params::new(),
            Output::Cell(placing("demo.straight", key)),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    let mzi = session
        .stage(
            &mut staged,
            &top,
            &Params::new(),
            Output::Cell(placing("demo.arm", arm)),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    let pad = session
        .stage(
            &mut staged,
            &other,
            &Params::new(),
            Output::Cell(empty_cell()),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    drop(session);
    let mut txn = project.transaction().unwrap();
    txn.forget_artifact(key).unwrap();
    txn.commit().unwrap();
    let stale = project.session().unwrap().stale_staged(&staged).unwrap();
    assert!(
        stale.contains(&arm) && stale.contains(&mzi),
        "and what was built on it"
    );
    assert!(!stale.contains(&pad));
    assert_eq!(project.publish(&staged.without(&stale)).unwrap(), 1);
}

#[test]
fn a_user_cell_shaped_like_a_route_is_not_one() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let mut mine = empty_cell();
    mine.name = "mine@0123456789abcdef".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&mine).unwrap();
    txn.commit().unwrap();
    let report = project.cleanup(&[]).unwrap();
    assert_eq!(report.cells, 0, "its content does not hash to its name");
    assert!(project
        .session()
        .unwrap()
        .cell("mine@0123456789abcdef")
        .unwrap()
        .is_some());
}

#[test]
fn forgetting_a_factory_takes_the_routes_that_reach_it_through_routes() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let inner = route("route.inner", placing("demo.straight", key));
    let outer = route("route.outer", placing_plain(&inner.name));
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&inner).unwrap();
    txn.insert_cell(&outer).unwrap();
    txn.commit().unwrap();
    let mut txn = project.transaction().unwrap();
    txn.forget_definition(child.id).unwrap();
    txn.commit().unwrap();
    let session = project.session().unwrap();
    assert!(session.cell(&inner.name).unwrap().is_none());
    assert!(session.cell(&outer.name).unwrap().is_none());
    assert!(session.verify().unwrap().is_empty());
}

#[test]
fn a_publish_refuses_a_plain_cell_replaced_since_staging() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child = define(&project, "demo.straight", 1);
    let meta = define(&project, "demo.wrap", 1);
    let key = build(&project, &child, &Params::new(), empty_cell());
    let mut imported = empty_cell();
    imported.name = "imported".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&imported).unwrap();
    txn.commit().unwrap();
    let mut staged = Build::new();
    project
        .session()
        .unwrap()
        .stage(
            &mut staged,
            &meta,
            &Params::new(),
            Output::Cell(placing_plain("imported")),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    // Replaced before the build publishes: it now places the child, which
    // the staged result did not consume.
    let mut replaced = placing("demo.straight", key);
    replaced.name = "imported".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&replaced).unwrap();
    txn.commit().unwrap();
    let error = project.publish(&staged).unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::ForeignReference(_)),
        "{error}"
    );
}

#[test]
fn an_import_in_other_units_is_refused_once_the_store_holds_cells() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let mut mine = empty_cell();
    mine.name = "mine".to_owned();
    let mut txn = project.transaction().unwrap();
    txn.save_cell(&mine).unwrap();
    txn.commit().unwrap();
    let bytes = project.export_gds().unwrap();
    let mut library = gdsf_types::ingest(&bytes).unwrap();
    library.units.db_in_meters *= 2.0;
    let other = gdsf_types::to_gds(&library).unwrap();
    let error = project.import_gds(&other).unwrap_err();
    assert!(
        matches!(error, gdsf_sdk::SdkError::UnitsMismatch(_)),
        "{error}"
    );
    project.import_gds(&bytes).expect("the store's own units");
    let fresh = Project::open(dir.path().join("q")).unwrap();
    fresh
        .import_gds(&other)
        .expect("an empty store takes the file's units");
}

/// A result is current only in the build that made it: another build's results
/// and results stored before builds were recorded are not reused, and are
/// left in place for the build that made them.
#[test]
fn results_of_another_build_are_not_current() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let build_factory = definition_id("gdsf.builtin.build");
    let (meta, id, artifact) = {
        let project = Project::open(&path).unwrap();
        let meta = define(&project, "demo.leaf", 1);
        let id = build(&project, &meta, &Params::new(), empty_cell());
        let artifact = project.session().unwrap().artifact(id).unwrap().unwrap();
        (meta, id, artifact)
    };
    assert!(artifact
        .inputs
        .iter()
        .any(|(factory, _)| *factory == build_factory));
    assert!(artifact
        .extra
        .iter()
        .any(|(factory, _)| *factory == build_factory));

    let hit = || {
        let project = Project::open(&path).unwrap();
        let session = project.session().unwrap();
        session
            .lookup(&Build::new(), meta.id, &Params::new())
            .unwrap()
            .map(|hit| hit.id)
    };
    assert_eq!(hit(), Some(id));

    let mut other = artifact.clone();
    for (factory, revision) in other.inputs.iter_mut().chain(other.extra.iter_mut()) {
        if *factory == build_factory {
            *revision = CodeHash(revision.0.wrapping_add(1));
        }
    }
    assert_ne!(other.id(), id, "the build is part of the artifact id");
    let mut legacy = artifact.clone();
    legacy
        .inputs
        .retain(|(factory, _)| *factory != build_factory);
    legacy
        .extra
        .retain(|(factory, _)| *factory != build_factory);
    assert_ne!(legacy.id(), id);

    let call = gdsf_types::call_key(meta.id, ContextId(0), &Params::new());
    for stored in [&other, &legacy] {
        let stored_id = stored.id();
        raw(&path, |txn| {
            txn.put_artifact(stored_id, stored).unwrap();
            txn.add_candidate(meta.id, call, stored_id).unwrap();
        });
        let project = Project::open(&path).unwrap();
        let session = project.session().unwrap();
        assert!(!session.is_current(stored).unwrap());
        // The newer candidate belongs to another build (or predates build
        // identity), so lookup falls back to the current candidate.
        assert_eq!(
            session
                .lookup(&Build::new(), meta.id, &Params::new())
                .unwrap()
                .map(|hit| hit.id),
            Some(id)
        );
    }
}

/// Imported cells are compiled results too: their artifact carries the build
/// identity, and a result without it is not current.
#[test]
fn imported_cells_record_the_build_identity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let bytes = {
        let project = Project::open(&path).unwrap();
        let mut seed = empty_cell();
        seed.name = "seed".to_owned();
        let mut txn = project.transaction().unwrap();
        txn.save_cell(&seed).unwrap();
        txn.commit().unwrap();
        project.export_gds().unwrap()
    };
    let build_factory = definition_id("gdsf.builtin.build");
    let library = gdsf_types::ingest(&bytes).unwrap();
    let components =
        gdsf_sdk::Component::from_imported_library(&library, 0x5eed, true, false).unwrap();
    let mut build = Build::new();
    components[0].stage_imports(&mut build);
    let import_factory = definition_id(gdsf_types::definition::BUILTIN_IMPORT_CELL);
    let artifact = &build
        .staged()
        .iter()
        .find(|staged| staged.artifact.factory == import_factory)
        .expect("the imported cell is an artifact")
        .artifact;
    assert!(artifact
        .inputs
        .iter()
        .any(|(factory, _)| *factory == build_factory));
    assert!(artifact
        .extra
        .iter()
        .any(|(factory, _)| *factory == build_factory));
    let project = Project::open(&path).unwrap();
    let session = project.session().unwrap();
    assert!(session.is_current(artifact).unwrap());
    let mut legacy = artifact.clone();
    legacy
        .inputs
        .retain(|(factory, _)| *factory != build_factory);
    legacy
        .extra
        .retain(|(factory, _)| *factory != build_factory);
    assert!(!session.is_current(&legacy).unwrap());
}

/// A declared factory cannot shadow the executable's build identity.
#[test]
fn declared_revision_cannot_shadow_build_identity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p");
    let project = Project::open(&path).unwrap();
    let meta = define(&project, "demo.leaf", 1);
    let id = build(&project, &meta, &Params::new(), empty_cell());
    let mut revisions = Revisions::new();
    revisions.insert(meta.id, meta.code_hash);
    revisions.insert(definition_id("gdsf.builtin.build"), CodeHash(0xdead_beef));
    project.set_current(Current::declared(revisions));
    let session = project.session().unwrap();
    assert_eq!(
        session
            .lookup(&Build::new(), meta.id, &Params::new())
            .unwrap()
            .map(|hit| hit.id),
        Some(id)
    );
}
