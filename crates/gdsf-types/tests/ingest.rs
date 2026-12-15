//! Ingest tests against the vendored gdsfactory test data.
//!
//! Ground-truth cell counts and bounding boxes (in database units) were
//! produced independently with KLayout (`klayout.db`), not with this crate.

use std::path::{Path, PathBuf};

use gdsf_types::{Element, ElementKind, Library};

fn gds_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/gdsfactory-test-data/gds")
}

fn ingest_file(name: &str) -> Library {
    let path = gds_dir().join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e} (run `just init`)", path.display()));
    gdsf_types::ingest(&bytes).unwrap_or_else(|e| panic!("ingesting {name}: {e}"))
}

#[test]
fn ingests_every_gdsfactory_file() {
    let dir = gds_dir();
    assert!(
        dir.is_dir(),
        "test data missing at {} (run `just init`)",
        dir.display()
    );

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read test data directory")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "gds"))
        .collect();
    files.sort();
    assert_eq!(files.len(), 382, "expected 382 .gds files");

    let mut failures = Vec::new();
    for file in &files {
        let bytes = std::fs::read(file).expect("read gds file");
        if let Err(error) = gdsf_types::ingest(&bytes) {
            failures.push(format!("{}: {error}", file.display()));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} files failed to ingest:\n{}",
        failures.len(),
        files.len(),
        failures.join("\n")
    );
}

#[test]
fn bend_euler_matches_ground_truth() {
    let library = ingest_file("bend_euler.gds");

    assert_eq!(library.name, "library");
    assert_eq!(library.cells().len(), 1);
    let cell = library
        .cell_by_name("bend_euler_gdsfactorypcomponentspbendspbend_euler_RNone_387600b2")
        .expect("bend_euler cell");
    assert_eq!(cell.count(ElementKind::Boundary), 1);
    assert_eq!(cell.count(ElementKind::Path), 0);
    assert_eq!(cell.count(ElementKind::Sref), 0);
    assert_eq!(cell.count(ElementKind::Aref), 0);
    assert_eq!(cell.bbox.min, [0, -250]);
    assert_eq!(cell.bbox.max, [10_250, 10_000]);
    assert_eq!(library.tops(), &[cell.id]);
}

#[test]
fn array_reference_matches_ground_truth() {
    let library = ingest_file("array.gds");

    assert_eq!(library.cells().len(), 2);

    let pads = library
        .cell_by_name("pad_gdsfactorypcomponentsppadsppad_S100_100_LMTOP_BLNon_457de54c")
        .expect("pad cell");
    assert_eq!(pads.count(ElementKind::Boundary), 1);
    assert_eq!(pads.bbox.min, [-50_000, -50_000]);
    assert_eq!(pads.bbox.max, [50_000, 50_000]);

    let array = library
        .cell_by_name("array_gdsfactorypcomponentspcontainersparray_component__b1820754")
        .expect("array cell");
    assert_eq!(array.count(ElementKind::Aref), 1);
    assert_eq!(array.bbox.min, [-50_000, -50_000]);
    assert_eq!(array.bbox.max, [800_000, 50_000]);

    let aref = array
        .elements
        .iter()
        .find_map(|element| match element {
            Element::Aref(aref) => Some(aref),
            _ => None,
        })
        .expect("one aref");
    assert_eq!(aref.colrow, (6, 1));
    assert_eq!(aref.target, Some(pads.id));
}

#[test]
fn mzi_hierarchy_matches_ground_truth() {
    let library = ingest_file("mzi.gds");

    let mut names: Vec<&str> = library
        .cells()
        .iter()
        .map(|cell| cell.name.as_str())
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "bend_euler_gdsfactorypcomponentspbendspbend_euler_RNone_387600b2",
            "mmi1x2_gdsfactorypcomponentspmmispmmi1x2_WNone_WT1_LT10_1f097353",
            "mzi_gdsfactorypcomponentspmzispmzi_DL10_LY2_LX0p1_Bbend_7527f8b6",
            "straight_gdsfactorypcomponentspwaveguidespstraight_L0p1_2d7d3dfa",
            "straight_gdsfactorypcomponentspwaveguidespstraight_L2_N_815d3d03",
            "straight_gdsfactorypcomponentspwaveguidespstraight_L7_N_ecd9aecc",
        ]
    );

    let mzi = library
        .cell_by_name("mzi_gdsfactorypcomponentspmzispmzi_DL10_LY2_LX0p1_Bbend_7527f8b6")
        .expect("mzi cell");
    assert_eq!(mzi.count(ElementKind::Sref), 16);
    assert_eq!(mzi.bbox.min, [-10_000, -27_875]);
    assert_eq!(mzi.bbox.max, [81_100, 22_875]);
    assert_eq!(library.tops(), &[mzi.id]);

    // A rotated reference: mmi1x2 placed at x=71120 contributes its mirrored
    // extent, giving the 81100 maximum rather than 71120 + 15500.
    let mmi = library
        .cell_by_name("mmi1x2_gdsfactorypcomponentspmmispmmi1x2_WNone_WT1_LT10_1f097353")
        .expect("mmi1x2 cell");
    assert_eq!(mmi.bbox.max, [15_500, 1_250]);
}

/// A cell that places a structure the file does not define is refused, rather
/// than read into a component with a **dangling `Sref`/`Aref`**: a reference
/// that cannot be resolved is impossible at the reader.
#[test]
fn a_reference_to_an_undefined_structure_is_refused() {
    use gdsf_types::{to_gds, Bbox, Cell, CellId, IngestError, Sref, Units};

    let mut top = Cell {
        id: CellId::new(0),
        name: "top".to_owned(),
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    top.elements.push(Element::Sref(Sref {
        elflags: None,
        plex: None,
        sname: "missing".to_owned(),
        target: None,
        strans: None,
        origin: [0, 0],
        props: Vec::new(),
        exact: None,
    }));
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![top]).unwrap();
    let bytes = to_gds(&library).unwrap();
    let error = gdsf_types::ingest(&bytes).unwrap_err();
    assert!(
        matches!(&error, IngestError::UnknownReference(name) if name == "missing"),
        "{error}"
    );
}
