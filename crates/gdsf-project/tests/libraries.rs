use std::fs;
use std::path::Path;

use gdsf_project::{
    default_active_library, list_store_dirs, open, store_dir, LibraryKind, LibrarySource,
    WorkspaceProjects, GENERIC_LIBRARY_ID,
};

fn write(root: &Path, rel: &str, body: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, body).unwrap();
}

#[test]
fn discovers_subpackage_libraries_like_cspdk() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(
        root,
        "pyproject.toml",
        r#"
[project]
name = "cspdk"

[tool.gdsfactory]
default_library = "cspdk.si220.cband"
"#,
    );
    write(root, "cspdk/__init__.py", "");
    write(root, "cspdk/_shared.py", "X = 1\n");
    write(root, "cspdk/si220/__init__.py", "");
    write(root, "cspdk/si220/cband/__init__.py", "");
    write(
        root,
        "cspdk/si220/cband/tech.py",
        "class LAYER(LayerMap):\n    WG = (1, 0)\n",
    );
    write(
        root,
        "cspdk/si220/cband/cells.py",
        "import gdsfactory as gf\n@gf.cell\ndef straight(): pass\n",
    );
    write(root, "cspdk/si500/__init__.py", "");
    write(root, "cspdk/si500/tech.py", "LAYER = LayerMap('si500')\n");
    write(
        root,
        "cspdk/si500/cells.py",
        "import gdsfactory as gf\n@gf.cell\ndef straight(): pass\n",
    );

    let project = open(root).unwrap();
    let ids: Vec<&str> = project.libraries.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, vec!["cspdk.si220.cband", "cspdk.si500"]);
    for lib in &project.libraries {
        assert_eq!(lib.kind, LibraryKind::TechOwning);
        assert_eq!(lib.store_id, lib.id);
        assert_eq!(lib.source, LibrarySource::Local);
        assert!(!lib.read_only);
    }
    assert_eq!(project.default_active_library(), "cspdk.si220.cband");
    assert_eq!(
        project
            .library_for("cspdk.si220.cband.cells.straight")
            .map(|l| l.id.as_str()),
        Some("cspdk.si220.cband")
    );
    assert_eq!(
        project
            .library_for("cspdk.si500.cells.straight")
            .map(|l| l.id.as_str()),
        Some("cspdk.si500")
    );
}

#[test]
fn discovers_sibling_top_level_packages_like_ph18da() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(
        root,
        "pyproject.toml",
        r#"
[project]
name = "ph18da"

[tool.hatch.build.targets.wheel]
packages = ["ph18da", "ph18dab", "ph18dac"]
"#,
    );
    for pkg in ["ph18da", "ph18dab", "ph18dac"] {
        write(root, &format!("{pkg}/__init__.py"), "");
        write(
            root,
            &format!("{pkg}/layers.py"),
            "class LAYER(LayerMap):\n    WG = (1, 0)\n",
        );
        write(
            root,
            &format!("{pkg}/cells.py"),
            "import gdsfactory as gf\n@gf.cell\ndef wg(): pass\n",
        );
    }
    // Nested sample project must still be ignored.
    write(
        root,
        "sample/pyproject.toml",
        "[project]\nname = \"sample\"\n",
    );
    write(
        root,
        "sample/myph18da/cells.py",
        "import gdsfactory as gf\n@gf.cell\ndef hidden(): pass\n",
    );

    let project = open(root).unwrap();
    let ids: Vec<&str> = project.libraries.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, vec!["ph18da", "ph18dab", "ph18dac"]);
    assert_eq!(project.pcells.len(), 3);
    assert!(!project.pcells.iter().any(|p| p.name.contains("hidden")));
    assert_eq!(project.default_active_library(), "ph18da");
}

#[test]
fn discovers_used_venv_dependencies_and_inherits_store() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(
        root,
        "pyproject.toml",
        r#"
[project]
name = "mycspdk"
dependencies = ["cspdk>=1.0", "pytz"]
"#,
    );
    write(root, "mycspdk/__init__.py", "");
    write(
        root,
        "mycspdk/sample.py",
        r#"
import gdsfactory as gf
import pytz
from cspdk.si220.cband import cells

@gf.cell
def my_mzi():
    return cells.straight()
"#,
    );

    // Fake .venv site-packages with:
    // 1. `cspdk` (imported, declares gdsfactory -> scanned, 2 tech subpackages)
    // 2. `pytz` (imported, NOT gdsfactory10 ecosystem -> gated out even though it
    //    declares fake tech, the documented gate: a PDK declares its framework)
    // 3. `unused_pdk` (NOT declared or imported -> never scanned)
    let sp = ".venv/lib/python3.12/site-packages";
    write(
        root,
        &format!("{sp}/cspdk-1.4.5.dist-info/METADATA"),
        "Metadata-Version: 2.1\nName: cspdk\nVersion: 1.4.5\nRequires-Dist: gdsfactory>=9\n",
    );
    write(
        root,
        &format!("{sp}/cspdk-1.4.5.dist-info/top_level.txt"),
        "cspdk\n",
    );
    write(root, &format!("{sp}/cspdk/__init__.py"), "");
    write(root, &format!("{sp}/cspdk/si220/__init__.py"), "");
    write(root, &format!("{sp}/cspdk/si220/cband/__init__.py"), "");
    write(
        root,
        &format!("{sp}/cspdk/si220/cband/tech.py"),
        "class LAYER(LayerMap):\n    WG = (1, 0)\n",
    );
    write(
        root,
        &format!("{sp}/cspdk/si220/cband/cells.py"),
        "import gdsfactory as gf\n@gf.cell\ndef straight(): pass\n",
    );
    write(root, &format!("{sp}/cspdk/si500/__init__.py"), "");
    write(
        root,
        &format!("{sp}/cspdk/si500/tech.py"),
        "class LAYER(LayerMap):\n    WG = (2, 0)\n",
    );
    write(
        root,
        &format!("{sp}/cspdk/si500/cells.py"),
        "import gdsfactory as gf\n@gf.cell\ndef bend(): pass\n",
    );

    write(
        root,
        &format!("{sp}/pytz-2025.1.dist-info/METADATA"),
        "Metadata-Version: 2.1\nName: pytz\nVersion: 2025.1\n",
    );
    write(root, &format!("{sp}/pytz/__init__.py"), "UTC = 'UTC'\n");
    write(
        root,
        &format!("{sp}/pytz/layers.py"),
        "LAYER = LayerMap('pytz')\n",
    );
    write(
        root,
        &format!("{sp}/pytz/cells.py"),
        "import gdsfactory as gf\n@gf.cell\ndef hidden(): pass\n",
    );

    write(
        root,
        &format!("{sp}/unused_pdk-1.0.dist-info/METADATA"),
        "Metadata-Version: 2.1\nName: unused_pdk\nVersion: 1.0\n",
    );
    write(root, &format!("{sp}/unused_pdk/__init__.py"), "");
    write(
        root,
        &format!("{sp}/unused_pdk/layers.py"),
        "LAYER = LayerMap('unused')\n",
    );
    write(
        root,
        &format!("{sp}/unused_pdk/cells.py"),
        "import gdsfactory as gf\n@gf.cell\ndef nope(): pass\n",
    );

    let dut = "cspdk.si220.cband.circuits.rlc_step";
    let bench_file = "cspdk/si220/cband/testbenches/rlc_step/step_response.json";
    let bench = include_str!("fixtures/step_response.json").replace("demo.circuits.rlc_step", dut);
    write(root, &format!("{sp}/{bench_file}"), &bench);
    write(
        root,
        &format!("{sp}/cspdk/si220/cband/circuits/rlc_step.json"),
        r#"{"gdsf": "circuit", "schema_version": 1}"#,
    );
    write(
        root,
        &format!("{sp}/cspdk/si220/cband/testbenches/invalid.json"),
        r#"{"gdsf": "testbench"}"#,
    );

    let project = open(root).unwrap();
    let ids: Vec<&str> = project.libraries.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(ids, vec!["mycspdk", "cspdk.si220.cband", "cspdk.si500"]);

    assert!(project.testbenches.is_empty());
    let [template] = project.dependencies.testbenches.as_slice() else {
        panic!("expected one valid installed testbench");
    };
    assert_eq!(
        template.name,
        "cspdk.si220.cband.testbenches.rlc_step.step_response"
    );
    assert_eq!(template.circuit, dut);
    assert_eq!(template.file, std::path::Path::new(bench_file));
    assert!(project
        .dependencies
        .circuits
        .iter()
        .any(|circuit| circuit.name == dut));

    // Local `mycspdk` is tech-inheriting and inherits `cspdk.si220.cband`'s store!
    let local = project.library_for("mycspdk.sample.my_mzi").unwrap();
    assert_eq!(local.kind, LibraryKind::TechInheriting);
    assert_eq!(local.source, LibrarySource::Local);
    assert!(!local.read_only);
    assert_eq!(local.store_id, "cspdk.si220.cband");

    // Venv libraries are read-only tech-owning.
    let cband = project
        .library_for("cspdk.si220.cband.cells.straight")
        .unwrap();
    assert_eq!(cband.kind, LibraryKind::TechOwning);
    assert_eq!(cband.source, LibrarySource::Venv);
    assert!(cband.read_only);
    assert_eq!(cband.store_id, "cspdk.si220.cband");

    // Dependency pcells include cspdk's cells, never the gated-out `pytz`
    // (which declares fake tech here) or `unused_pdk`.
    let dep_names: Vec<&str> = project
        .dependencies
        .pcells
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(
        dep_names,
        vec!["cspdk.si220.cband.cells.straight", "cspdk.si500.cells.bend",]
    );
    assert!(
        project
            .libraries
            .iter()
            .all(|lib| !lib.id.starts_with("pytz")),
        "a non-ecosystem import must not become a library"
    );
    assert_eq!(
        default_active_library(root, &project.libraries),
        "cspdk.si220.cband"
    );
}

#[test]
fn store_dir_and_workspace_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let s1 = store_dir(root, "cspdk.si220.cband");
    let s2 = store_dir(root, "ph18da");
    fs::create_dir_all(&s1).unwrap();
    fs::create_dir_all(&s2).unwrap();
    let listed = list_store_dirs(root);
    let ids: Vec<&str> = listed.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, vec!["cspdk.si220.cband", "ph18da"]);
    assert_eq!(
        store_dir(root, ".."),
        root.join(".gdsf/stores").join(GENERIC_LIBRARY_ID)
    );

    let ws_path = root.join("projects.json");
    let mut ws = WorkspaceProjects::default();
    ws.record(
        root.to_path_buf(),
        Some("demo".into()),
        Some("demo".into()),
        Some(true),
    );
    ws.save(&ws_path).unwrap();
    let loaded = WorkspaceProjects::load(&ws_path);
    assert_eq!(loaded.projects.len(), 1);
    assert_eq!(loaded.remembered_library(root), Some("demo"));
    assert!(loaded.projects[0].pinned);
}

#[test]
fn resolve_context_is_strict_and_deterministic() {
    use gdsf_project::{AmbiguityReason, ContextResolution};

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(
        root,
        "pyproject.toml",
        "[project]\nname = \"multi\"\n\n[tool.hatch.build.targets.wheel]\npackages = [\"pdk_a\", \"pdk_b\", \"mixed\"]\n",
    );
    write(root, "pdk_a/__init__.py", "");
    write(
        root,
        "pdk_a/tech.py",
        "from gdsfactory.technology import LayerMap\nclass LAYER(LayerMap):\n    WG = (1, 0)\n",
    );
    write(
        root,
        "pdk_a/cells.py",
        "import gdsfactory as gf\n@gf.cell\ndef straight():\n    return gf.Component()\n",
    );
    write(root, "pdk_b/__init__.py", "");
    write(
        root,
        "pdk_b/tech.py",
        "from gdsfactory.technology import LayerMap\nclass LAYER(LayerMap):\n    WG = (2, 0)\n",
    );
    write(
        root,
        "pdk_b/cells.py",
        "import gdsfactory as gf\n@gf.cell\ndef bend():\n    return gf.Component()\n",
    );
    // Case C: tech-inheriting library importing from TWO mismatching tech-owning PDKs.
    write(root, "mixed/__init__.py", "");
    write(
        root,
        "mixed/design.py",
        "import gdsfactory as gf\nfrom pdk_a.cells import straight\nfrom pdk_b.cells import bend\n@gf.cell\ndef combo():\n    return gf.Component()\n",
    );

    let project = open(root).unwrap();

    // Exact ownership: tech-owning definitions resolve to themselves.
    assert_eq!(
        project.resolve_context("pdk_a.cells.straight"),
        ContextResolution::Resolved {
            library: "pdk_a".into()
        }
    );
    assert_eq!(
        project.resolve_context("pdk_b.cells.bend"),
        ContextResolution::Resolved {
            library: "pdk_b".into()
        }
    );

    // Case B: loose target outside any library is strictly ambiguous across both PDKs.
    let loose = project.resolve_context("scratch");
    assert_eq!(
        loose,
        ContextResolution::Ambiguous {
            candidates: vec!["pdk_a".into(), "pdk_b".into()],
            reason: AmbiguityReason::LooseTarget,
        }
    );
    assert!(loose
        .guidance("scratch")
        .unwrap()
        .contains("Move it into a library"));

    // Case C: tech-inheriting library importing from both pdk_a and pdk_b is ambiguous
    // and directs the user to define a LayerMap.
    let mixed = project.resolve_context("mixed.design.combo");
    assert_eq!(
        mixed,
        ContextResolution::Ambiguous {
            candidates: vec!["pdk_a".into(), "pdk_b".into()],
            reason: AmbiguityReason::TechInheritingMultipleImports {
                library: "mixed".into()
            },
        }
    );
    assert!(mixed
        .guidance("mixed.design.combo")
        .unwrap()
        .contains("Define a LayerMap"));

    // Tie-breaker 1: [tool.gdsfactory].default_library resolves both Case B and Case C.
    write(
        root,
        "pyproject.toml",
        "[project]\nname = \"multi\"\n\n[tool.hatch.build.targets.wheel]\npackages = [\"pdk_a\", \"pdk_b\", \"mixed\"]\n\n[tool.gdsfactory]\ndefault_library = \"pdk_b\"\n",
    );
    assert_eq!(
        project.resolve_context("scratch"),
        ContextResolution::Resolved {
            library: "pdk_b".into()
        }
    );
    assert_eq!(
        project.resolve_context("mixed.design.combo"),
        ContextResolution::Resolved {
            library: "pdk_b".into()
        }
    );
}

#[test]
fn a_layer_map_in_a_test_module_is_not_the_projects_tech() {
    // A project with no top-level package scans the whole tree (the SDK-under-
    // test environment has no package of its own). A `LayerMap` in a `tests/`
    // fixture is not the project's tech: treating it as one makes the project
    // tech-owning, so its components build in a store the SDK's own cells (owned
    // by the generic library) do not live in, and every reference fails to
    // flatten.
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    write(root, "pyproject.toml", "[project]\nname = \"sdk-env\"\n");
    write(root, "tests/__init__.py", "");
    write(root, "tests/technology/__init__.py", "");
    write(
        root,
        "tests/technology/test_layer_views.py",
        "from gdsfactory.technology import LayerMap\nclass LAYER(LayerMap):\n    WG = (1, 0)\n",
    );

    let project = open(root).unwrap();
    assert_eq!(
        default_active_library(root, &project.libraries),
        GENERIC_LIBRARY_ID
    );

    // A `LayerMap` outside the dev dirs still claims the tech.
    write(root, "tech.py", "class LAYER(LayerMap):\n    WG = (1, 0)\n");
    let project = open(root).unwrap();
    assert!(project
        .libraries
        .iter()
        .any(|l| l.kind == LibraryKind::TechOwning));
}

#[test]
fn venv_package_fingerprint_matches_disk_closure_and_ignores_siblings() {
    // Both the project's venv dependency scanner (`scan_package`) and the Python
    // SDK (`gdsf_sdk::code::module_fingerprint`) go through
    // `gdsf_scan::fingerprint::disk_closure_cached`.
    // A venv package in `site-packages` must fingerprint within its own
    // top-level package, ignoring sibling packages like `numpy`.
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let sp = root.join(".venv/lib/python3.13/site-packages");
    write(
        &root,
        ".venv/lib/python3.13/site-packages/vpkg/__init__.py",
        "",
    );
    write(
        &root,
        ".venv/lib/python3.13/site-packages/vpkg/helpers.py",
        "W = 1\n",
    );
    write(
        &root,
        ".venv/lib/python3.13/site-packages/vpkg/cells.py",
        "import numpy.core\nimport gdsfactory as gf\nfrom vpkg.helpers import W\n@gf.cell\ndef pad():\n    return W, numpy.core.N\n",
    );
    write(
        &root,
        ".venv/lib/python3.13/site-packages/numpy/__init__.py",
        "",
    );
    write(
        &root,
        ".venv/lib/python3.13/site-packages/numpy/core.py",
        "N = 1\n",
    );

    let pkg_dir = sp.join("vpkg");
    let defs = gdsf_project::scan_package(&sp, &pkg_dir, "vpkg", LibrarySource::Venv);
    let pad = defs
        .pcells
        .iter()
        .find(|p| p.name == "vpkg.cells.pad")
        .expect("vpkg.cells.pad discovered");
    let expected = gdsf_scan::fingerprint::disk_closure(&sp, "vpkg/cells.py", false).unwrap();
    assert_eq!(pad.code_hash, expected.fingerprint);
    assert_eq!(
        expected
            .files
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>(),
        vec!["vpkg/cells.py", "vpkg/helpers.py"]
    );
}
