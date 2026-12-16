//! Scan a snapshot of the demo project (`tests/fixtures/demo/`, its
//! `pyproject.toml` and `demo/` package) for its `@cell` pcells.

use std::path::{Path, PathBuf};

use gdsf_project::{open, Param};

/// The items from a scan, asserting it reported no failures.
///
/// The fixtures here are all readable, so a failure would mean the scan is
/// wrong, not that the fixture is.
fn items<T>(scanned: (Vec<T>, Vec<gdsf_project::ScanFailure>)) -> Vec<T> {
    let (items, failed) = scanned;
    assert!(failed.is_empty(), "unexpected scan failures: {failed:?}");
    items
}

fn demo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/demo")
}

#[test]
fn finds_the_demo_pic_yml_netlists() {
    let project = open(demo_root()).expect("scan demo");
    // The corpus under the package's `circuits/` is discoverable, sorted.
    assert_eq!(project.pic_yml.len(), 53);
    assert!(project
        .pic_yml
        .iter()
        .all(|file| file.to_string_lossy().contains("circuits")));
    assert!(project
        .pic_yml
        .iter()
        .any(|file| file.ends_with("circuits/pads.pic.yml")));
    let mut sorted = project.pic_yml.clone();
    sorted.sort();
    assert_eq!(project.pic_yml, sorted);
}

#[test]
fn finds_the_demo_models_with_their_engine_and_cells() {
    let project = open(demo_root()).expect("scan demo");
    let names: Vec<&str> = project
        .models
        .iter()
        .map(|model| model.name.as_str())
        .collect();
    assert_eq!(names.len(), 31, "the demo's thirty-one models: {names:?}");
    for leaf in [
        "resistor",
        "capacitor",
        "inductor",
        "diode",
        "zener_diode",
        "ground",
        "voltage_source",
        "voltage_source_ac",
        "smooth_pulse",
        "pulse_voltage_source",
        "current_source",
        "optical_source",
        "optical_source_pulse",
        "nmos",
        "pmos",
        "opamp",
        "transmission_line",
        "straight",
        "bend_euler",
        "mmi1x2",
        "mmi2x2",
    ] {
        let model = project
            .models
            .iter()
            .find(|model| model.name == format!("demo.models.circulox.{leaf}"))
            .expect("the native Circulox model");
        assert_eq!(model.engine, "circulox");
        let cell = match leaf {
            "straight" => Some("demo.waveguides.straight.straight"),
            "bend_euler" => Some("demo.bends.bend_euler.bend_euler"),
            "mmi1x2" => Some("demo.mmis.mmi1x2.mmi1x2"),
            "mmi2x2" => Some("demo.mmis.mmi2x2.mmi2x2"),
            _ => None,
        };
        assert_eq!(
            model.cells,
            cell.into_iter().map(str::to_owned).collect::<Vec<_>>()
        );
    }
    // A model is not a pcell: it has no realization to expand.
    assert!(project
        .pcells
        .iter()
        .all(|pcell| pcell.name != "demo.models.circulox.bend_euler"));
}

#[test]
fn finds_the_demo_pcells_with_locations_and_params() {
    let project = open(demo_root()).expect("scan demo");
    // The module list holds modules without definitions too (`_geometry`).
    assert!(project
        .modules
        .iter()
        .any(|module| module == std::path::Path::new("demo/_geometry.py")));
    assert!(project
        .modules
        .iter()
        .any(|module| module == std::path::Path::new("demo/bends/bend_euler.py")));
    assert_eq!(project.name.as_deref(), Some("demo"));

    let names: Vec<&str> = project
        .pcells
        .iter()
        .map(|pcell| pcell.name.as_str())
        .collect();
    assert_eq!(names.len(), 377, "the demo's 377 pcells: {names:?}");
    for expected in [
        "demo.waveguides.straight.straight",
        "demo.bends.bend_euler.bend_euler",
        "demo.mmis.mmi1x2.mmi1x2",
        "demo.rings.ring_single.ring_single",
        "demo.mzis.mzi.mzi",
        "demo.texts.text_rectangular.text_rectangular",
    ] {
        assert!(names.contains(&expected), "{expected} is found: {names:?}");
    }

    let straight = project
        .pcells
        .iter()
        .find(|pcell| pcell.name == "demo.waveguides.straight.straight")
        .expect("the straight");
    assert_eq!(straight.function, "straight");
    assert_eq!(straight.file, Path::new("demo/waveguides/straight.py"));
    let source = std::fs::read_to_string(demo_root().join(&straight.file)).unwrap();
    // The decorator's own text, as the module spells it: the line the scan
    // records is a *location*, so it must be the source's line, quoting and all.
    let decorator = source
        .lines()
        .nth(straight.line - 1)
        .expect("the decorator's line");
    assert!(
        decorator.starts_with("@gf.cell(symbol=") && decorator.contains("straight"),
        "the location points to the decorator in the defining module: {decorator:?}"
    );
    assert!(
        project
            .circuits
            .iter()
            .any(|c| c.name == "demo.circuits.mzi"),
        "the demo circuit file is discovered"
    );
    assert!(
        project
            .cross_sections
            .iter()
            .any(|cross| cross.name == "demo.xsections.strip"),
        "the demo cross-section is discovered"
    );
    assert_eq!(
        straight.params,
        vec![
            Param {
                name: "length".to_owned(),
                annotation: Some("Annotated[float, gf.Range(1.0, 1000.0)]".to_owned()),
                default: Some("10.0".to_owned()),
                variadic: false,
            },
            Param {
                name: "npoints".to_owned(),
                annotation: Some("int".to_owned()),
                default: Some("2".to_owned()),
                variadic: false,
            },
            Param {
                name: "cross_section".to_owned(),
                // The source's declared type, which the inspector's field
                // follows, and its own text: a name, which the cell resolves
                // with `gdsfactory.get_cross_section`.
                annotation: Some("gf.cross_section.CrossSectionSpec".to_owned()),
                default: Some("\"strip\"".to_owned()),
                variadic: false,
            },
            Param {
                name: "width".to_owned(),
                annotation: Some("float | None".to_owned()),
                default: Some("None".to_owned()),
                variadic: false,
            },
            Param {
                // gdsfactory9 declares this inside `**kwargs: Unpack[ExtrusionPorts]`;
                // gdsfactory10 names the field explicitly.
                name: "port_type".to_owned(),
                annotation: Some("str | None".to_owned()),
                default: Some("None".to_owned()),
                variadic: false,
            },
        ]
    );
}

#[test]
fn annotated_and_variadic_parameters() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("cells.py"),
        "@gdsfactory.cell\ndef f(a, b: int = 3, *args, c: float = 1.0, **kw):\n    pass\n",
    )
    .unwrap();
    let pcells = items(gdsf_project::scan(directory.path()));
    assert_eq!(pcells.len(), 1);
    let params = &pcells[0].params;
    let names: Vec<&str> = params.iter().map(|param| param.name.as_str()).collect();
    assert_eq!(names, ["a", "b", "args", "c", "kw"]);
    assert_eq!(params[1].annotation.as_deref(), Some("int"));
    assert_eq!(params[1].default.as_deref(), Some("3"));
    assert_eq!(params[3].annotation.as_deref(), Some("float"));
}

#[test]
fn finds_circuit_files_and_derives_their_names() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::create_dir(directory.path().join("circuits")).unwrap();
    std::fs::write(
        directory.path().join("circuits/mzi.json"),
        r#"{ "gdsf": "circuit", "schema_version": 2 }"#,
    )
    .unwrap();
    // A JSON file without the marker is not a circuit.
    std::fs::write(directory.path().join("data.json"), r#"{ "hello": 1 }"#).unwrap();

    let circuits = items(gdsf_project::scan_circuits(directory.path()));
    assert_eq!(circuits.len(), 1);
    assert_eq!(circuits[0].name, "circuits.mzi");
    assert_eq!(circuits[0].file, Path::new("circuits/mzi.json"));

    let project = open(directory.path()).unwrap();
    assert!(project.circuits.iter().any(|c| c.name == "circuits.mzi"));
}

#[test]
fn scans_a_single_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cells.py");
    std::fs::write(
        &path,
        "@gdsfactory.cell\ndef f(a=1):\n    pass\n\n@gdsfactory.cell\ndef g():\n    pass\n",
    )
    .unwrap();

    let pcells = items(gdsf_project::scan_file(directory.path(), &path));
    let names: Vec<&str> = pcells.iter().map(|pcell| pcell.name.as_str()).collect();
    assert_eq!(names, ["cells.f", "cells.g"]);
    assert_eq!(pcells[0].file, Path::new("cells.py"));

    // A non-Python path yields nothing.
    let other = directory.path().join("notes.txt");
    std::fs::write(&other, "hello").unwrap();
    assert!(items(gdsf_project::scan_file(directory.path(), &other)).is_empty());
}

#[test]
fn reads_the_decorator_symbol() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("c.py"),
        "@gdsfactory.cell(symbol=\"bend\")\ndef b():\n    pass\n\n@gdsfactory.cell\ndef c():\n    pass\n",
    )
    .unwrap();
    let pcells = items(gdsf_project::scan(directory.path()));
    assert_eq!(pcells[0].symbol.as_deref(), Some("bend"));
    assert_eq!(pcells[1].symbol, None);

    let project = open(demo_root()).unwrap();
    let bend = project
        .pcells
        .iter()
        .find(|pcell| pcell.function == "bend_euler")
        .expect("bend_euler");
    assert_eq!(bend.symbol.as_deref(), Some("bend"));
}

#[test]
fn code_hash_tracks_the_source() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("c.py");
    std::fs::write(&path, "@gdsfactory.cell\ndef f(a=1):\n    return a\n").unwrap();
    let first = items(gdsf_project::scan(directory.path()))[0].code_hash;
    // Changing the decorator (adding `symbol=`) changes the source, and so the
    // hash the Python SDK computes from `inspect.getsource`.
    std::fs::write(
        &path,
        "@gdsfactory.cell(symbol=\"bend\")\ndef f(a=1):\n    return a\n",
    )
    .unwrap();
    let second = items(gdsf_project::scan(directory.path()))[0].code_hash;
    assert_ne!(first, second);
}

#[test]
fn a_pcell_spans_its_function() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("c.py"),
        "@gdsfactory.cell\ndef f(a=1):\n    return a\n\n\nx = 1\n",
    )
    .unwrap();
    let pcells = items(gdsf_project::scan(directory.path()));
    assert_eq!(pcells[0].line, 1);
    assert_eq!(
        pcells[0].end_line, 3,
        "the caret range is the function body"
    );
}

#[test]
fn pcells_in_reads_a_buffer() {
    let root = std::path::Path::new("/proj");
    let path = root.join("components.py");
    let pcells = gdsf_project::pcells_in(root, &path, "@gdsfactory.cell\ndef f():\n    return 1\n");
    assert_eq!(pcells.len(), 1);
    assert_eq!(pcells[0].name, "components.f");
    assert_eq!(pcells[0].line, 1);
    assert_eq!(pcells[0].end_line, 3);
}

#[test]
fn finds_cross_section_declarations() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("cs.py"),
        "@gdsfactory.xsection\ndef strip():\n    return gdsfactory.CrossSection('strip', [(1, -250, 250)])\n",
    )
    .unwrap();
    let cross_sections = items(gdsf_project::scan_cross_sections(directory.path()));
    assert_eq!(cross_sections.len(), 1);
    assert_eq!(cross_sections[0].name, "cs.strip");
    assert_eq!(cross_sections[0].file, Path::new("cs.py"));
    assert_eq!(cross_sections[0].line, 1);
    // And an undecorated function is not one.
    std::fs::write(
        directory.path().join("plain.py"),
        "def strip():\n    return 1\n",
    )
    .unwrap();
    assert_eq!(
        items(gdsf_project::scan_cross_sections(directory.path())).len(),
        1
    );
}

#[test]
fn finds_materializer_declarations() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("rt.py"),
        "@gdsfactory.materializer\ndef route():\n    return gdsfactory.Polygons(gdsfactory.rect(1, 500))\n",
    )
    .unwrap();
    let materializers = items(gdsf_project::scan_materializers(directory.path()));
    assert_eq!(materializers.len(), 1);
    assert_eq!(materializers[0].name, "rt.route");
    assert_eq!(materializers[0].file, Path::new("rt.py"));
    assert_eq!(materializers[0].line, 1);
}

#[test]
fn the_relevance_rule_is_root_relative() {
    use std::path::Path;

    use gdsf_project::is_relevant;

    // A root that is itself inside a dot-directory is still a project: only the
    // components **below** the root count, so the walk and a host's watcher
    // agree on what is source.
    let root = Path::new("/home/me/.local/share/proj");
    assert!(is_relevant(root, root));
    assert!(is_relevant(root, &root.join("pkg/components.py")));
    assert!(is_relevant(root, &root.join("mzi/circuits/mzi.json")));

    // The store, caches and build output are not project source — the store
    // especially, since a host writes it and the watcher must not react to it.
    assert!(!is_relevant(root, &root.join(".gdsf/data.mdb")));
    assert!(!is_relevant(
        root,
        &root.join("pkg/__pycache__/components.cpython-313.pyc")
    ));
    assert!(!is_relevant(root, &root.join("target/debug/gdsf")));
}

#[test]
fn a_file_with_a_syntax_error_still_scans_what_parses() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("cells.py"),
        "@gdsfactory.cell\ndef broken(\n\n\n@gdsfactory.cell\ndef good(a=1):\n    return a\n",
    )
    .unwrap();

    let (pcells, failed) = gdsf_project::scan(directory.path());
    let names: Vec<&str> = pcells.iter().map(|pcell| pcell.name.as_str()).collect();
    assert!(
        names.contains(&"cells.good"),
        "the parser recovers the statements around the error, got {names:?}"
    );
    assert_eq!(
        failed.len(),
        1,
        "and the file is still reported: {failed:?}"
    );
    assert_eq!(failed[0].file, Path::new("cells.py"));
    assert!(
        failed[0].message.starts_with("line "),
        "the message names a line: {}",
        failed[0].message
    );
}

#[test]
fn a_broken_file_keeps_the_definitions_of_the_previous_scan() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cells.py");
    std::fs::write(&path, "@gdsfactory.cell\ndef f(a=1):\n    return a\n").unwrap();
    let before = open(directory.path()).expect("scan");
    assert_eq!(before.pcells.len(), 1);

    // A file the parser can read nothing from — a botched edit, a rewrite in
    // progress, a conflict marker.
    std::fs::write(&path, "(((\n").unwrap();
    let after = before.rescan();

    assert_eq!(after.failed.len(), 1, "{:?}", after.failed);
    assert_eq!(after.failed[0].file, Path::new("cells.py"));
    assert_eq!(
        after.pcells, before.pcells,
        "a file that cannot be read must not look deleted"
    );
    assert_eq!(
        after.pcells[0].code_hash, before.pcells[0].code_hash,
        "and keeps its hash, so the store does not invalidate the definition"
    );
}

#[test]
fn a_clean_file_still_drops_a_removed_pcell() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cells.py");
    std::fs::write(
        &path,
        "@gdsfactory.cell\ndef f(a=1):\n    return a\n\n\n@gdsfactory.cell\ndef g():\n    pass\n",
    )
    .unwrap();
    let before = open(directory.path()).expect("scan");
    assert_eq!(before.pcells.len(), 2);

    std::fs::write(&path, "@gdsfactory.cell\ndef f(a=1):\n    return a\n").unwrap();
    let after = before.rescan();

    assert!(after.failed.is_empty(), "{:?}", after.failed);
    assert_eq!(
        after.pcells.len(),
        1,
        "a file that parses is replaced wholesale, so a removal still removes"
    );
    assert_eq!(after.pcells[0].name, "cells.f");
}

#[test]
fn a_broken_circuit_file_is_reported_and_kept() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::create_dir(directory.path().join("circuits")).unwrap();
    let path = directory.path().join("circuits/mzi.json");
    std::fs::write(&path, r#"{ "gdsf": "circuit", "schema_version": 2 }"#).unwrap();
    let before = open(directory.path()).expect("scan");
    assert_eq!(before.circuits.len(), 1);

    std::fs::write(
        &path,
        r#"{ "gdsf": "circuit", "schema_version": 2, "instances": [ "#,
    )
    .unwrap();
    let after = before.rescan();

    assert_eq!(after.failed.len(), 1, "{:?}", after.failed);
    assert_eq!(after.failed[0].file, Path::new("circuits/mzi.json"));
    assert_eq!(
        after.circuits, before.circuits,
        "a circuit declaration is not lost because its file is mid-save"
    );

    // A JSON file that is not a circuit is still none of our business.
    std::fs::write(directory.path().join("data.json"), "{ oops").unwrap();
    let after = after.rescan();
    assert_eq!(after.failed.len(), 1, "{:?}", after.failed);

    // A broken circuit is ours by its marker even where circuits do not live:
    // the marker is readable in the text though the file does not parse.
    std::fs::write(
        directory.path().join("handwritten.json"),
        r#"{ "gdsf": "circuit", "schema_version": 2, "instances": ["#,
    )
    .unwrap();
    let after = after.rescan();
    let files: Vec<&Path> = after
        .failed
        .iter()
        .map(|failure| failure.file.as_path())
        .collect();
    assert_eq!(
        files,
        [
            Path::new("circuits/mzi.json"),
            Path::new("handwritten.json")
        ],
        "the broken circuit is reported wherever it lives"
    );
}

#[test]
fn one_broken_file_does_not_hide_another() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("a.py"),
        "@gdsfactory.cell\ndef a():\n    pass\n",
    )
    .unwrap();
    let before = open(directory.path()).expect("scan");

    std::fs::write(directory.path().join("a.py"), "(((\n").unwrap();
    std::fs::write(
        directory.path().join("b.py"),
        "@gdsfactory.cell\ndef b():\n    pass\n",
    )
    .unwrap();
    let after = before.rescan();

    let names: Vec<&str> = after
        .pcells
        .iter()
        .map(|pcell| pcell.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["a.a", "b.b"],
        "the readable file is read and the broken one keeps its definition"
    );
}

#[test]
fn pcells_in_reads_a_buffer_mid_edit() {
    let root = Path::new("/proj");
    let path = root.join("components.py");
    let pcells = gdsf_project::pcells_in(
        root,
        &path,
        "@gdsfactory.cell\ndef f():\n    return 1\n\n\ndef broken(\n",
    );
    assert_eq!(pcells.len(), 1);
    assert_eq!(pcells[0].name, "components.f");
}

#[test]
fn a_root_that_cannot_be_walked_keeps_the_whole_previous_scan() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().to_path_buf();
    std::fs::write(
        root.join("cells.py"),
        "@gdsfactory.cell\ndef f():\n    pass\n",
    )
    .unwrap();
    let before = open(&root).expect("scan");
    assert_eq!(before.pcells.len(), 1);

    // The project is not there any more: the scan must report that it read
    // nothing, and keep every definition it had, rather than present an empty
    // project — which the store would read as "all of it was deleted".
    std::fs::remove_dir_all(&root).unwrap();
    let after = before.rescan();

    assert_eq!(after.pcells, before.pcells, "nothing may be lost");
    assert!(
        !after.failed.is_empty(),
        "and the empty walk has to be reported"
    );
}

#[cfg(unix)]
#[test]
fn a_directory_that_cannot_be_read_keeps_the_definitions_under_it() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().to_path_buf();
    let sub = root.join("sub");
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(
        sub.join("cells.py"),
        "@gdsfactory.cell\ndef f():\n    pass\n",
    )
    .unwrap();
    std::fs::write(
        root.join("top.py"),
        "@gdsfactory.cell\ndef top():\n    pass\n",
    )
    .unwrap();
    let before = open(&root).expect("scan");
    assert_eq!(before.pcells.len(), 2);

    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o000)).unwrap();
    let readable = std::fs::read_dir(&sub).is_ok();
    let after = before.rescan();
    // A root (or a filesystem without permissions) can still read it, so there
    // is nothing here to test.
    std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755)).unwrap();
    if readable {
        return;
    }

    let names: Vec<&str> = after.pcells.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        ["sub.cells.f", "top.top"],
        "an unreadable directory must keep its definitions, and not hide the rest"
    );
    assert!(
        after
            .failed
            .iter()
            .any(|failure| failure.file == Path::new("sub")),
        "and be reported: {:?}",
        after.failed
    );
}

#[test]
fn a_broken_file_keeps_its_cross_sections_and_materializers_too() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("route.py");
    let good = "@gdsfactory.xsection\ndef strip():\n    return gdsfactory.CrossSection('strip', [(1, -250, 250)])\n\n\n@gdsfactory.materializer\ndef route():\n    return gdsfactory.Polygons(gdsfactory.rect(1, 500))\n";
    std::fs::write(&path, good).unwrap();
    let before = open(directory.path()).expect("scan");
    assert_eq!(before.cross_sections.len(), 1);
    assert_eq!(before.materializers.len(), 1);

    std::fs::write(&path, "(((\n").unwrap();
    let after = before.rescan();

    assert_eq!(
        after.cross_sections, before.cross_sections,
        "a cross-section declaration is not lost while its file is broken"
    );
    assert_eq!(
        after.materializers, before.materializers,
        "nor a routing materializer"
    );
    assert_eq!(after.failed.len(), 1, "{:?}", after.failed);
}

#[test]
fn re_reading_one_file_keeps_what_it_could_not_read() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cells.py");
    let good =
        "@gdsfactory.cell\ndef f(a=1):\n    return a\n\n\n@gdsfactory.cell\ndef g():\n    pass\n";
    std::fs::write(&path, good).unwrap();
    let project = open(directory.path()).expect("scan");
    assert_eq!(project.pcells.len(), 2);

    // Saved mid-edit: the one-file read keeps both, so a broken buffer never
    // empties the browser's list for this file.
    std::fs::write(&path, "(((\n").unwrap();
    let (pcells, failed) = gdsf_project::rescan_file(directory.path(), &path, &project.pcells);
    assert_eq!(pcells, project.pcells, "nothing may be lost");
    assert_eq!(failed.len(), 1, "{failed:?}");

    // Saved cleanly again, with one pcell removed: the file is replaced
    // wholesale, so the removal is what the browser sees.
    std::fs::write(&path, "@gdsfactory.cell\ndef f(a=1):\n    return a\n").unwrap();
    let (pcells, failed) = gdsf_project::rescan_file(directory.path(), &path, &project.pcells);
    assert!(failed.is_empty(), "{failed:?}");
    assert_eq!(pcells.len(), 1);
    assert_eq!(pcells[0].name, "cells.f");
}

#[test]
fn re_reading_one_file_keeps_the_cross_sections_it_could_not_read() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cs.py");
    let good =
        "@gdsfactory.xsection\ndef strip():\n    return gdsfactory.CrossSection('strip', [(1, -250, 250)])\n";
    std::fs::write(&path, good).unwrap();
    let project = open(directory.path()).expect("scan");
    assert_eq!(project.cross_sections.len(), 1);

    std::fs::write(&path, "(((\n").unwrap();
    let (cross_sections, failed) =
        gdsf_project::rescan_cross_sections_file(directory.path(), &path, &project.cross_sections);
    assert_eq!(cross_sections, project.cross_sections);
    assert_eq!(failed.len(), 1, "{failed:?}");
}

#[test]
fn a_file_that_disappeared_drops_its_definitions() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("cells.py");
    std::fs::write(&path, "@gdsfactory.cell\ndef f():\n    pass\n").unwrap();
    let before = open(directory.path()).expect("scan");
    assert_eq!(before.pcells.len(), 1);

    // Gone, not broken. A deleted file drops its definitions — that is how a
    // removed pcell leaves the store — while a file that cannot be *read* keeps
    // them. Carrying over everything the new scan did not see
    // would leave a deleted definition current forever.
    std::fs::remove_file(&path).unwrap();
    let after = before.rescan();
    assert!(after.failed.is_empty(), "{:?}", after.failed);
    assert!(
        after.pcells.is_empty(),
        "a deleted file drops its definitions: {:?}",
        after.pcells
    );
}

#[test]
fn discovers_gsch_outside_circuits_without_parsing_it() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("schematics")).unwrap();
    std::fs::create_dir_all(dir.path().join(".venv")).unwrap();
    std::fs::write(dir.path().join("schematics/a.gsch"), "not JSON").unwrap();
    std::fs::write(dir.path().join("b.gsch"), "{}").unwrap();
    std::fs::write(dir.path().join(".venv/hidden.gsch"), "{}").unwrap();
    let scanned = open(dir.path()).unwrap();
    assert_eq!(
        scanned.gsch,
        [PathBuf::from("b.gsch"), PathBuf::from("schematics/a.gsch")]
    );
    assert!(scanned.failed.is_empty());
    let sources = gdsf_project::Sources {
        name: None,
        files: vec![
            ("b.gsch".into(), "{}".into()),
            ("schematics/a.gsch".into(), "not JSON".into()),
        ],
    };
    assert_eq!(
        gdsf_project::open_sources(dir.path(), &sources).gsch,
        scanned.gsch
    );
}
