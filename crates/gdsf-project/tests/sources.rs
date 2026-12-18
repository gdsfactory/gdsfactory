//! In-memory scanning (`open_sources`), the filesystem-free counterpart of
//! `open` used by the web build.

use std::path::Path;

use gdsf_project::{open_sources, Sources};

const MODULE: &str = r#"
import gdsfactory

@gdsfactory.xsection
def strip(width=500):
    return gdsfactory.CrossSection("strip", [(1, -width // 2, width // 2)])

@gdsfactory.cell(symbol="straight")
def straight(length=10000, xs=strip(width=500)):
    component = gdsfactory.Component("straight")
    gdsfactory.extrude(component, xs, [(0, 0), (length, 0)])
    return component
"#;

#[test]
fn open_sources_scans_without_a_filesystem() {
    let sources = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/components.py".to_owned(), MODULE.to_owned())],
    };
    let project = open_sources("/project", &sources);
    assert_eq!(project.name.as_deref(), Some("demo"));
    assert_eq!(project.pcells.len(), 1);
    assert_eq!(project.pcells[0].name, "demo.components.straight");
    assert_eq!(project.cross_sections.len(), 1);
    assert_eq!(project.cross_sections[0].name, "demo.components.strip");
    assert!(project.circuits.is_empty());
    assert!(project.materializers.is_empty());
}

/// The built-in generic `gdsfactory` library is always part of a
/// sources-scanned project: the in-memory scan cannot walk the installed
/// package, but the library is always shipped.
#[test]
fn open_sources_always_lists_the_generic_library() {
    let sources = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/components.py".to_owned(), MODULE.to_owned())],
    };
    let project = open_sources("/project", &sources);
    let generic = project
        .libraries
        .iter()
        .find(|lib| lib.id == "gdsfactory")
        .expect("gdsfactory is always listed");
    assert!(generic.read_only);
    assert_eq!(generic.kind, gdsf_project::LibraryKind::TechOwning);
    assert_eq!(generic.source, gdsf_project::LibrarySource::Builtin);
    assert_eq!(generic.store_id, "gdsfactory");
    assert_eq!(generic.technology_module, None);
}

const MODELS_MODULE: &str = r#"
import gdsfactory

@gdsfactory.model(engine="sox", cells=["demo.components.straight"],
           ports={"o1": (0, 0, 180), "o2": (10, 0, 0)})
def straight(length=10.0, wl=1.55):
    return {("o1", "o2"): 1.0}
"#;

#[test]
fn open_sources_scans_models() {
    let sources = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/models.py".to_owned(), MODELS_MODULE.to_owned())],
    };
    let project = open_sources("/project", &sources);
    assert_eq!(project.models.len(), 1, "{:?}", project.models);
    let model = &project.models[0];
    assert_eq!(model.name, "demo.models.straight");
    assert_eq!(model.engine, "sox");
    assert_eq!(model.cells, vec!["demo.components.straight".to_owned()]);
    assert_eq!(model.ports.len(), 2);
    assert_eq!(model.ports[0].name, "o1");
    assert_eq!(model.ports[0].placement.as_deref(), Some("(0, 0, 180)"));
    // A model is neither a pcell nor a cross-section.
    assert!(project.pcells.is_empty());
    assert!(project.cross_sections.is_empty());
}

#[test]
fn open_sources_reports_what_it_cannot_parse() {
    let sources = Sources {
        name: None,
        files: vec![
            ("demo/broken.py".to_owned(), "def (".to_owned()),
            (
                "demo/ok.py".to_owned(),
                "@gdsfactory.cell\ndef f():\n    pass\n".to_owned(),
            ),
        ],
    };
    let project = open_sources("/project", &sources);

    // A source that does not parse is reported against its file, not fatal, and
    // the rest of the project is still read.
    assert_eq!(project.failed.len(), 1, "{:?}", project.failed);
    assert_eq!(project.failed[0].file, Path::new("demo/broken.py"));
    assert_eq!(project.pcells.len(), 1);
    assert_eq!(project.pcells[0].name, "demo.ok.f");
    // Every module is listed, broken or not: where a new definition can go.
    assert_eq!(
        project.modules,
        [Path::new("demo/broken.py"), Path::new("demo/ok.py")]
    );
}

#[test]
fn rescan_sources_keeps_what_a_broken_file_could_not_be_read_from() {
    let sources = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/components.py".to_owned(), MODULE.to_owned())],
    };
    let before = open_sources("/project", &sources);
    assert_eq!(before.pcells.len(), 1);
    assert!(before.failed.is_empty(), "{:?}", before.failed);

    // A botched edit: the module no longer parses. Its definitions must stay,
    // exactly as the filesystem `rescan` keeps them.
    let broken = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/components.py".to_owned(), "(((\n".to_owned())],
    };
    let after = before.rescan_sources(&broken);
    assert_eq!(after.failed.len(), 1, "{:?}", after.failed);
    assert_eq!(after.failed[0].file, Path::new("demo/components.py"));
    assert_eq!(
        after.pcells, before.pcells,
        "a source that cannot be read must not look deleted"
    );
    assert_eq!(
        after.pcells[0].code_hash, before.pcells[0].code_hash,
        "and keeps its hash, so the store does not invalidate the definition"
    );

    // A source that parses is replaced wholesale, so a removal still removes.
    let changed = Sources {
        name: Some("demo".to_owned()),
        files: vec![(
            "demo/components.py".to_owned(),
            "@gdsfactory.cell\ndef renamed():\n    pass\n".to_owned(),
        )],
    };
    let after = before.rescan_sources(&changed);
    assert!(after.failed.is_empty(), "{:?}", after.failed);
    assert_eq!(after.pcells.len(), 1);
    assert_eq!(after.pcells[0].name, "demo.components.renamed");
}

#[test]
fn package_dir_comes_from_the_scan() {
    // One package (a directory with an `__init__.py`), plus a top-level module
    // that is not in one.
    let sources = Sources {
        name: None,
        files: vec![
            ("demo/__init__.py".to_owned(), String::new()),
            ("demo/cells.py".to_owned(), "x = 1\n".to_owned()),
            ("top.py".to_owned(), "x = 1\n".to_owned()),
        ],
    };
    let project = open_sources("/project", &sources);
    assert_eq!(project.package_dir().as_deref(), Some(Path::new("demo")));

    // A directory without an `__init__.py` is not a package.
    let no_init = Sources {
        name: None,
        files: vec![("demo/cells.py".to_owned(), "x = 1\n".to_owned())],
    };
    assert_eq!(open_sources("/project", &no_init).package_dir(), None);

    // Two packages is ambiguous.
    let two = Sources {
        name: None,
        files: vec![
            ("a/__init__.py".to_owned(), String::new()),
            ("b/__init__.py".to_owned(), String::new()),
        ],
    };
    assert_eq!(open_sources("/project", &two).package_dir(), None);
}

/// A host-scanned package serializes to JSON, deserializes, and attaches to a
/// source-scanned project: the shape `just wasm-app` ships and the browser
/// re-reads, so the built-in `gdsfactory` library has real cells instead of
/// only a name.
#[test]
fn a_scanned_package_attaches_as_a_dependency_library() {
    let dir = tempfile::tempdir().unwrap();
    let import_root = dir.path();
    let pkg = import_root.join("fakepdk");
    std::fs::create_dir_all(pkg.join("cells")).unwrap();
    std::fs::write(pkg.join("__init__.py"), "").unwrap();
    std::fs::write(
        pkg.join("tech.py"),
        "from gdsfactory.technology.layer_map import LayerMap\n\
         LAYER = LayerMap('fakepdk', WG=(1, 0))\nTECH = Technology(layers=LAYER)\n",
    )
    .unwrap();
    std::fs::write(pkg.join("cells/__init__.py"), "").unwrap();
    std::fs::write(
        pkg.join("cells/wg.py"),
        "import gdsfactory as gf\n\n\n@gf.cell\ndef wg(length: float = 10.0):\n    return gf.Component('wg')\n",
    )
    .unwrap();

    let definitions = gdsf_project::scan_package(
        import_root,
        &pkg,
        "fakepdk",
        gdsf_project::LibrarySource::Builtin,
    );
    let json = serde_json::to_string(&definitions).unwrap();
    let parsed: gdsf_project::DependencyDefinitions = serde_json::from_str(&json).unwrap();

    let sources = Sources {
        name: Some("demo".to_owned()),
        files: vec![("demo/components.py".to_owned(), MODULE.to_owned())],
    };
    let mut project = open_sources("/project", &sources);
    project.attach_dependencies(parsed);

    let library = project
        .libraries
        .iter()
        .find(|lib| lib.id == "fakepdk")
        .expect("fakepdk is attached");
    assert!(library.read_only);
    assert_eq!(library.source, gdsf_project::LibrarySource::Builtin);
    assert_eq!(project.dependencies.pcells.len(), 1);
    assert_eq!(project.dependencies.pcells[0].name, "fakepdk.cells.wg.wg");
    assert!(project.library_for("fakepdk.cells.wg.wg").is_some());
}
