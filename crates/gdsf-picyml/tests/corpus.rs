//! The demo corpus parses.
//!
//! Every `*.pic.yml` under `tests/fixtures/circuits/` (a copy of the demo
//! project's circuits) is read with the model. The
//! Jinja-templated documents are out of scope, and one document is genuinely
//! malformed YAML (a broken flow mapping), so the test pins those exceptions
//! and requires everything else to parse.
//!

use std::fs;
use std::path::{Path, PathBuf};

/// The corpus, sorted by file name.
fn corpus() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/circuits");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("the circuit corpus fixture")
        .map(|entry| entry.expect("a readable entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".pic.yml"))
        })
        .collect();
    files.sort();
    files
}

#[test]
fn the_demo_corpus_parses() {
    let mut parsed = 0usize;
    let mut jinja = 0usize;
    let mut failures: Vec<(String, String)> = Vec::new();

    for path in corpus() {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = fs::read_to_string(&path).expect("a readable document");
        // Jinja templates are out of scope.
        if text.contains("{%") || text.contains("{{") {
            jinja += 1;
            continue;
        }
        match serde_yaml::from_str::<gdsf_picyml::Netlist>(&text) {
            Ok(_) => parsed += 1,
            Err(error) => failures.push((name, error.to_string())),
        }
    }

    let failed: Vec<&str> = failures.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        failed,
        vec!["mzi_ubcpdk.pic.yml"],
        "unexpected parse failures: {failures:#?}"
    );
    assert_eq!(jinja, 3, "the Jinja documents");
    assert_eq!(parsed, 49, "the documents that parse");
}

#[test]
fn the_corpus_loads_recursively() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/circuits");
    let (netlists, failures) = gdsf_picyml::load_recursive(&dir);
    // The folder loader is total: the Jinja documents and the malformed one are
    // reported, the rest load keyed by stem.
    assert_eq!(netlists.len(), 49);
    assert_eq!(failures.len(), 4);
    assert!(netlists.contains_key("pads"));
    assert!(!netlists.contains_key("mzi_ubcpdk"));
}
