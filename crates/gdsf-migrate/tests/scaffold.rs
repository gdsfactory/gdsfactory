//! The scaffolder over a fixture gdsfactory-9 package.
//!

use std::path::{Path, PathBuf};

use gdsf_migrate::{run, Options};

/// A tiny gdsfactory-9-shaped project: an engine import, a `LayerViews(path)`,
/// and a stale compiled `__init__`.
fn project() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    std::fs::write(root.join("pyproject.toml"), "[project]\nname = \"pkg\"\n").unwrap();
    let pkg = root.join("pkg");
    std::fs::create_dir_all(pkg.join("pdk")).unwrap();
    std::fs::write(pkg.join("__init__.py"), "from pkg.tech import LAYER\n").unwrap();
    std::fs::write(
        pkg.join("tech.py"),
        "import kfactory as kf\nfrom gdsfactory.technology import LayerViews\n\n\
         PATH = type(\"P\", (), {\"lyp_yaml\": \"layers.yaml\"})()\n\
         LAYER_VIEWS = LayerViews(PATH.lyp_yaml)\n",
    )
    .unwrap();
    std::fs::write(pkg.join("cells.py"), "import klayout.db as kdb\n").unwrap();
    std::fs::write(pkg.join("pdk").join("__init__.cpython-312.so"), "stale").unwrap();
    std::fs::write(
        pkg.join("pdk").join("__init__.cpython-312-win_amd64.pyd"),
        "stale",
    )
    .unwrap();
    (dir, root)
}

fn files(root: &Path) -> String {
    let mut names: Vec<String> = std::fs::read_dir(root.join("pkg"))
        .unwrap()
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    names.sort();
    names.join("\n")
}

#[test]
fn a_check_reports_the_edits_without_writing() {
    let (_dir, root) = project();
    let report = run(
        &root,
        &Options {
            check: true,
            ..Options::default()
        },
    );

    assert_eq!(report.package, "pkg");
    let steps: Vec<&str> = report.applied.iter().map(|a| a.step.as_str()).collect();
    assert!(steps.contains(&"route-engine-import"), "{steps:?}");
    assert!(steps.contains(&"remove-stale-artifact"), "{steps:?}");
    // `--check` writes nothing.
    assert!(std::fs::read_to_string(root.join("pkg/tech.py"))
        .unwrap()
        .contains("import kfactory as kf"));
    assert!(root.join("pkg/pdk/__init__.cpython-312.so").exists());
    assert!(root
        .join("pkg/pdk/__init__.cpython-312-win_amd64.pyd")
        .exists());
}

#[test]
fn apply_routes_the_imports_and_removes_the_compiled_artifacts() {
    let (_dir, root) = project();
    let _ = run(&root, &Options::default());

    let tech = std::fs::read_to_string(root.join("pkg/tech.py")).unwrap();
    assert!(tech.contains("import gdsfactory.kf as kf"), "{tech}");
    // The constructor reads the file itself, so `LayerViews(path)` is untouched.
    assert!(tech.contains("LayerViews(PATH.lyp_yaml)"), "{tech}");
    assert!(std::fs::read_to_string(root.join("pkg/cells.py"))
        .unwrap()
        .contains("import gdsfactory.kdb as kdb"));
    assert!(!root.join("pkg/pdk/__init__.cpython-312.so").exists());
    assert!(!root
        .join("pkg/pdk/__init__.cpython-312-win_amd64.pyd")
        .exists());
    assert!(
        !files(&root).contains("__init__.cpython"),
        "{}",
        files(&root)
    );
}

#[test]
fn a_second_run_is_a_no_op() {
    let (_dir, root) = project();
    let _ = run(&root, &Options::default());

    let again = run(
        &root,
        &Options {
            check: true,
            ..Options::default()
        },
    );
    assert!(
        again.applied.is_empty(),
        "a second run should have nothing to do: {:?}",
        again.applied
    );
}

/// A failing realize says which cell it built and where it failed: the
/// package's first pcell, by default, with the Python traceback.
#[test]
fn a_failing_realize_names_its_cell_and_traceback() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    std::fs::write(root.join("pyproject.toml"), "[project]\nname = \"pkg\"\n").unwrap();
    let pkg = root.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(pkg.join("__init__.py"), "").unwrap();
    std::fs::write(
        pkg.join("cells.py"),
        "import gdsfactory as gf\n\n\n@gf.cell\ndef wire_corner() -> gf.Component:\n    \
         raise KeyError(\"unknown layer name 'M3'\")\n",
    )
    .unwrap();

    let report = run(
        &root,
        &Options {
            check: true,
            ..Options::default()
        },
    );

    assert!(report.error.is_none(), "{:?}", report.error);
    let gate = &report.gate;
    assert!(gate.realize.is_none());
    assert_eq!(
        gate.realize_definition.as_deref(),
        Some("pkg.cells.wire_corner")
    );
    assert!(gate.realize_error.is_some());
    let traceback = gate.realize_traceback.as_deref().unwrap_or_default();
    assert!(traceback.starts_with("Traceback"), "{traceback}");
}
