//! Project-authored symbols: an SVG under the package's `symbols/`, named by the
//! declaring decorator.

use gdsf_project::symbols::{save_circuit_with, Files};
use gdsf_types::SymbolLibrary;
use std::fs;
use std::path::Path;

#[derive(Default)]
struct MemoryFiles(std::cell::RefCell<std::collections::BTreeMap<std::path::PathBuf, String>>);

impl gdsf_project::symbols::Files for MemoryFiles {
    fn read(&self, path: &Path) -> Result<String, String> {
        self.0
            .borrow()
            .get(path)
            .cloned()
            .ok_or_else(|| "missing file".into())
    }

    fn write(&self, path: &Path, contents: &str) -> Result<(), String> {
        self.0
            .borrow_mut()
            .insert(path.to_owned(), contents.to_owned());
        Ok(())
    }
}

#[test]
fn symbols_round_trip_without_a_native_filesystem() {
    use gdsf_project::symbols::{load_value_with, save_with, Files};
    let files = MemoryFiles::default();
    let root = Path::new("/browser-project");
    let source_file = Path::new("pkg/cells.py");
    files
        .write(
            &root.join(source_file),
            "from gdsfactory import cell\n@cell\ndef thing():\n    return None\n",
        )
        .unwrap();
    let mut symbol = capacitor();
    symbol.ports[1].position = [101, 53];
    let save = |symbol: &gdsf_types::Symbol| {
        save_with(
            root,
            "pkg.cells.thing",
            source_file,
            "thing",
            "cell",
            "thing.svg",
            symbol,
            &files,
        )
        .unwrap()
    };
    assert_eq!(save(&symbol), "symbols/thing.svg");
    symbol.ports.truncate(1);
    symbol.ports[0].position = [8, 9];
    save(&symbol);
    let source = files.read(&root.join(source_file)).unwrap();
    assert!(source.contains("symbol=\"symbols/thing.svg\""), "{source}");
    let project = gdsf_project::open_sources(
        root,
        &gdsf_project::Sources {
            name: Some("pkg".into()),
            files: vec![
                ("pkg/__init__.py".into(), String::new()),
                ("pkg/cells.py".into(), source),
            ],
        },
    );
    let symbols = gdsf_project::symbols::load_with(&project, &files).unwrap();
    assert_eq!(
        symbols["pkg.cells.thing"].port("n").unwrap().position,
        [101, 53]
    );
    let loaded = load_value_with(root, "pkg.cells.thing", "symbols/thing.svg", &files)
        .unwrap()
        .unwrap();
    assert_eq!(loaded.port("p").unwrap().position, [8, 9]);
    assert_eq!(loaded.port("n").unwrap().position, [101, 53]);
    assert_eq!(loaded.drawing, capacitor().drawing);
}

fn write(root: &Path, relative: &str, text: &str) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn project(root: &Path, body: &str) {
    write(root, "pkg/__init__.py", "");
    write(root, "pkg/cells.py", body);
}

/// The bundled capacitor, for a realistic drawing and ports.
fn capacitor() -> gdsf_types::Symbol {
    SymbolLibrary::embedded().get("capacitor").unwrap().clone()
}

#[test]
fn save_writes_the_package_symbol_and_rewrites_a_bare_decorator() {
    let root = tempfile::tempdir().unwrap();
    project(
        root.path(),
        "import gdsfactory\n\n\n@gdsfactory.cell\ndef thing():\n    return None\n",
    );
    let value = gdsf_project::symbols::save(
        root.path(),
        "pkg.cells.thing",
        Path::new("pkg/cells.py"),
        "thing",
        "cell",
        "thing.svg",
        &capacitor(),
    )
    .unwrap();
    assert_eq!(value, "symbols/thing.svg");
    assert!(root.path().join("pkg/symbols/thing.svg").is_file());
    let source = fs::read_to_string(root.path().join("pkg/cells.py")).unwrap();
    assert!(
        source.contains(r#"@gdsfactory.cell(symbol="symbols/thing.svg")"#),
        "{source}"
    );

    // The decorator is the reference: the project scan resolves it.
    let scanned = gdsf_project::open(root.path()).unwrap();
    let loaded = gdsf_project::symbols::load(&scanned).unwrap();
    assert_eq!(loaded["pkg.cells.thing"].drawing, capacitor().drawing);
    assert_eq!(loaded["pkg.cells.thing"].ports, capacitor().ports);
}

#[test]
fn save_replaces_an_existing_symbol_argument() {
    let root = tempfile::tempdir().unwrap();
    project(
        root.path(),
        "import gdsfactory\n\n\n@gdsfactory.cell(symbol=\"bend\")\ndef thing():\n    return None\n",
    );
    gdsf_project::symbols::save(
        root.path(),
        "pkg.cells.thing",
        Path::new("pkg/cells.py"),
        "thing",
        "cell",
        "thing.svg",
        &capacitor(),
    )
    .unwrap();
    let source = fs::read_to_string(root.path().join("pkg/cells.py")).unwrap();
    assert!(
        source.contains(r#"@gdsfactory.cell(symbol="symbols/thing.svg")"#),
        "{source}"
    );
    assert!(!source.contains("\"bend\""), "{source}");
}

#[test]
fn saving_a_smaller_variant_preserves_dormant_anchors() {
    let root = tempfile::tempdir().unwrap();
    project(
        root.path(),
        "import gdsfactory\n\n\n@gdsfactory.cell\ndef varying():\n    return None\n",
    );
    let mut full = capacitor();
    full.ports[1].position = [101, 53];
    let save = |symbol: &gdsf_types::Symbol| {
        gdsf_project::symbols::save(
            root.path(),
            "pkg.cells.varying",
            Path::new("pkg/cells.py"),
            "varying",
            "cell",
            "varying.svg",
            symbol,
        )
        .unwrap()
    };
    save(&full);
    let mut smaller = full.clone();
    smaller.ports.truncate(1);
    smaller.ports[0].position = [8, 9];
    save(&smaller);

    let scanned = gdsf_project::open(root.path()).unwrap();
    let loaded = gdsf_project::symbols::load(&scanned).unwrap();
    assert_eq!(
        loaded["pkg.cells.varying"].port("p").unwrap().position,
        [8, 9]
    );
    assert_eq!(
        loaded["pkg.cells.varying"].port("n").unwrap().position,
        [101, 53]
    );
}

#[test]
fn circuit_symbols_round_trip_through_project_files() {
    let files = MemoryFiles::default();
    let root = Path::new("/browser-project");
    let source_file = Path::new("pkg/circuits/mzi.json");
    // An empty `nets` is valid but not what the schema writes, so it
    // surviving shows the document is edited, not re-serialized (unknown
    // fields are rejected).
    let original = serde_json::json!({"gdsf": "circuit", "schema_version": 1, "nets": []});
    files
        .write(&root.join(source_file), &original.to_string())
        .unwrap();
    save_circuit_with(
        root,
        "pkg.circuits.mzi",
        source_file,
        "mzi.svg",
        &capacitor(),
        &files,
    )
    .unwrap();
    let saved = files.read(&root.join(source_file)).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(document["symbol"], "symbols/mzi.svg");
    document.as_object_mut().unwrap().remove("symbol");
    assert_eq!(document, original, "only the symbol reference changes");
    let project = gdsf_project::open_sources(
        root,
        &gdsf_project::Sources {
            name: Some("pkg".into()),
            files: vec![
                ("pkg/__init__.py".into(), String::new()),
                (source_file.to_string_lossy().into_owned(), saved),
            ],
        },
    );
    assert_eq!(
        project.circuits[0].symbol.as_deref(),
        Some("symbols/mzi.svg")
    );
    let loaded = gdsf_project::symbols::load_with(&project, &files).unwrap();
    assert_eq!(loaded["pkg.circuits.mzi"].ports, capacitor().ports);
    assert!(save_circuit_with(
        root,
        "pkg.circuits.mzi",
        source_file,
        "../bad.svg",
        &capacitor(),
        &files
    )
    .is_err());
}

#[test]
fn saved_symbol_filenames_are_portable_to_windows() {
    let root = tempfile::tempdir().unwrap();
    project(
        root.path(),
        "import gdsfactory\n\n\n@gdsfactory.cell\ndef thing():\n    return None\n",
    );
    for bad in [
        "CON.svg",
        "NUL.port.svg",
        "COM1.svg",
        "bad:name.svg",
        "bad?name.svg",
        "<bad>.svg",
        "trailing .svg",
        "../bad.svg",
        "",
    ] {
        assert!(
            gdsf_project::symbols::save(
                root.path(),
                "pkg.cells.thing",
                Path::new("pkg/cells.py"),
                "thing",
                "cell",
                bad,
                &capacitor(),
            )
            .is_err(),
            "{bad:?} must be refused"
        );
    }
    assert!(!root.path().join("pkg/symbols").exists());
}

#[test]
fn declare_names_a_built_in_without_writing_a_copy() {
    use gdsf_project::symbols::declare_with;
    let root = tempfile::tempdir().unwrap();
    project(
        root.path(),
        "import gdsfactory\n\n\n@gdsfactory.cell\ndef thing():\n    return None\n",
    );
    declare_with(
        root.path(),
        Path::new("pkg/cells.py"),
        "thing",
        "cell",
        "straight",
        &gdsf_project::symbols::NativeFiles,
    )
    .unwrap();
    let source = fs::read_to_string(root.path().join("pkg/cells.py")).unwrap();
    assert!(
        source.contains(r#"@gdsfactory.cell(symbol="straight")"#),
        "{source}"
    );
    assert!(
        !root.path().join("pkg/symbols").exists(),
        "no SVG is written"
    );
}

#[test]
fn declare_circuit_names_a_built_in_and_keeps_metadata() {
    use gdsf_project::symbols::declare_circuit_with;
    let files = MemoryFiles::default();
    let root = Path::new("/browser-project");
    let source_file = Path::new("pkg/circuits/mzi.json");
    // An empty `nets` is valid but not what the schema writes, so it
    // surviving shows the document is edited, not re-serialized (unknown
    // fields are rejected).
    let original = serde_json::json!({"gdsf": "circuit", "schema_version": 1, "nets": []});
    files
        .write(&root.join(source_file), &original.to_string())
        .unwrap();
    declare_circuit_with(root, source_file, "straight", &files).unwrap();
    let saved = files.read(&root.join(source_file)).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(document["symbol"], "straight");
    document.as_object_mut().unwrap().remove("symbol");
    assert_eq!(document, original, "only the symbol reference changes");
}
