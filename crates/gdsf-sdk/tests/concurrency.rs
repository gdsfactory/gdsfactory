//! Tracks the store's concurrent read path without the GIL.
//!
//! A compose hits the store once per reference, and every hit is its own read
//! transaction (`Session::session_for` clones the `Current` and calls
//! `Store::read`), so several native builds at once — a host runs each as a
//! `gdsf` subprocess, and it does not refuse a second build —
//! contend on LMDB's reader table. The Python benchmark cannot show it: the
//! extension holds the GIL except in `module_fingerprint`, so its Rust calls
//! serialize, and the bench runs one worker at a time anyway. This measures the
//! path in pure Rust, where threads really run in parallel and several
//! processes share one store.
//!
//! The tests print throughput under `--nocapture`; they assert only that every
//! hit succeeds, so a busy machine cannot flake them.

use gdsf_sdk::Project;
use gdsf_types::{Bbox, Boundary, Cell, CellId, Element};

const CHILDREN: usize = 32;

/// A tunable count: `GDSF_SDK_COMPOSE_<NAME>` overrides the default, so the
/// same instrument can sweep one thread to many, or one hit to many.
fn count(name: &str, default: usize) -> usize {
    std::env::var(format!("GDSF_SDK_COMPOSE_{name}"))
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn leaf(name: &str) -> Cell {
    Cell {
        id: CellId::new(0),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            exact: None,
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            xy: vec![0, 0, 1000, 0, 1000, 1000, 0, 1000, 0, 0],
            props: vec![],
        })],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    }
}

/// Authors the `CHILDREN` leaf cells and returns their names.
fn author(project: &Project) -> Vec<String> {
    let names: Vec<String> = (0..CHILDREN).map(|i| format!("leaf_{i}")).collect();
    let mut txn = project.transaction().unwrap();
    for name in &names {
        txn.insert_cell(&leaf(name)).unwrap();
    }
    txn.commit().unwrap();
    names
}

/// `iterations` store hits, each in its own read transaction: what one compose
/// reference costs when it is a hit.
fn compose_hits(project: &Project, names: &[String], iterations: usize) {
    for index in 0..iterations {
        let session = project.session().unwrap();
        let cell = session.require_cell(&names[index % names.len()]).unwrap();
        assert_eq!(cell.elements.len(), 1);
    }
}

/// The child of [`concurrent_compose_processes`]: hits the store at
/// `GDSF_SDK_COMPOSE_CHILD` `GDSF_SDK_COMPOSE_HITS` times, in its own process.
#[test]
fn compose_hit_child() {
    let Some(path) = std::env::var_os("GDSF_SDK_COMPOSE_CHILD") else {
        return;
    };
    let Some(hits) = std::env::var("GDSF_SDK_COMPOSE_HITS")
        .ok()
        .and_then(|value| value.parse().ok())
    else {
        return;
    };
    let project = Project::open(path).unwrap();
    let names: Vec<String> = (0..CHILDREN).map(|i| format!("leaf_{i}")).collect();
    compose_hits(&project, &names, hits);
}

/// One store, eight threads: the store's reads run in parallel with no GIL.
#[test]
fn concurrent_compose_threads() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let names = author(&project);
    compose_hits(&project, &names, CHILDREN);

    let threads = count("THREADS", 8);
    let hits_per_thread = count("HITS_PER_THREAD", 2_000);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let project = &project;
            let names = &names;
            scope.spawn(move || compose_hits(project, names, hits_per_thread));
        }
    });
    let elapsed = started.elapsed();
    let hits = threads * hits_per_thread;
    eprintln!(
        "concurrent_compose_threads: {hits} hits on {threads} threads in {elapsed:?} \
         ({:.0} hits/s)",
        hits as f64 / elapsed.as_secs_f64(),
    );
}

/// One store, eight processes: a host's shape, several builds at once.
#[test]
fn concurrent_compose_processes() {
    use std::process::{Command, Stdio};

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    author(&project);
    drop(project);

    let started = std::time::Instant::now();
    let processes = count("PROCESSES", 8);
    let hits_per_process = count("HITS_PER_PROCESS", 8_000);
    let children: Vec<_> = (0..processes)
        .map(|_| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "compose_hit_child", "--nocapture"])
                .env("GDSF_SDK_COMPOSE_CHILD", dir.path().join("p"))
                .env("GDSF_SDK_COMPOSE_HITS", hits_per_process.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for mut child in children {
        assert!(child.wait().unwrap().success(), "a compose process failed");
    }
    let elapsed = started.elapsed();
    let hits = processes * hits_per_process;
    eprintln!(
        "concurrent_compose_processes: {hits} hits over {processes} processes in {elapsed:?} \
         ({:.0} hits/s)",
        hits as f64 / elapsed.as_secs_f64(),
    );
}
