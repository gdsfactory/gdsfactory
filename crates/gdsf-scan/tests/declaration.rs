use std::fs;
use std::path::Path;

use gdsf_scan::layer_map_module;

fn write(root: &Path, rel: &str, body: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, body).unwrap();
}

#[test]
fn a_layer_map_in_a_test_fixture_is_not_the_packages() {
    // A package's own `LayerMap` is the process's; one in a `tests/` fixture is
    // the fixture's. Treating the latter as the package's makes a project that
    // only has tests a process it is not, and every layer name resolves wrong.
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(root, "pdk/__init__.py", "");
    write(
        root,
        "pdk/tech.py",
        "class LAYER(LayerMap):\n    WG = (1, 0)\n",
    );
    write(
        root,
        "tests/technology/test_layer_views.py",
        "class LAYER(LayerMap):\n    WG = (34, 0)\n",
    );

    assert_eq!(
        layer_map_module(root, &root.join("pdk")).as_deref(),
        Some("pdk.tech")
    );
    // A `tests/` walk finds no declaration: the fixture is not the package's.
    assert_eq!(layer_map_module(root, &root.join("tests")), None);
}
