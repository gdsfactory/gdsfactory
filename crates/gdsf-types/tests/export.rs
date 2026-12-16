//! GDS export round-trip tests against the vendored gdsfactory test data.
//!
//! Each file is ingested, written back out with [`gdsf_types::to_gds`], and
//! re-ingested; the two libraries must be identical.

use std::path::{Path, PathBuf};

use gdsf_types::{ingest, to_gds, Library};

fn gds_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/gdsfactory-test-data/gds")
}

fn ingest_file(name: &str) -> Library {
    let path = gds_dir().join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e} (run `just init`)", path.display()));
    ingest(&bytes).unwrap_or_else(|e| panic!("ingesting {name}: {e}"))
}

#[test]
fn libraries_round_trip_through_gds() {
    for name in [
        "mzi.gds",
        "array.gds",
        "bend_euler.gds",
        "resistance_meander.gds",
        "mzi_lattice.gds",
        "ge_detector_straight_si_contacts.gds",
    ] {
        let original = ingest_file(name);
        let bytes = to_gds(&original).unwrap_or_else(|e| panic!("exporting {name}: {e}"));
        let reparsed =
            ingest(&bytes).unwrap_or_else(|e| panic!("re-ingesting exported {name}: {e}"));
        assert_eq!(original, reparsed, "round-trip mismatch for {name}");
    }
}

#[test]
fn exported_bytes_are_parseable_gds() {
    let library = ingest_file("mzi.gds");
    let bytes = to_gds(&library).expect("export");
    // A GDSII stream starts with the HEADER record (length 6, type 0x00, 0x02).
    assert_eq!(
        &bytes[..4],
        &[0x00, 0x06, 0x00, 0x02],
        "missing HEADER record"
    );
    assert!(bytes.len() > 100);
}

/// Twice the signed area of a closed flat ring `[x0, y0, …, x0, y0]`.
fn area2(xy: &[i32]) -> i128 {
    let points = xy.as_chunks::<2>().0;
    points
        .iter()
        .zip(points.iter().skip(1))
        .map(|(a, b)| i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1]))
        .sum()
}

/// A polygon larger than one GDS `XY` record (8190 points) is written as
/// several that each fit and together cover the same area (gdsfactory10#1070).
#[test]
fn an_oversized_polygon_is_fractured_to_fit_the_record_limit() {
    use gdsf_types::{Bbox, Boundary, Cell, CellId, Element, Units};

    // A 20 000-point disk of radius 500 µm, in nanometre database units.
    let points = 20_000;
    let mut xy: Vec<i32> = (0..points)
        .flat_map(|index| {
            let angle = std::f64::consts::TAU * f64::from(index) / f64::from(points);
            [
                (500_000.0 * angle.cos()).round() as i32,
                (500_000.0 * angle.sin()).round() as i32,
            ]
        })
        .collect();
    xy.extend([xy[0], xy[1]]);
    let original = area2(&xy);
    let props = vec![gdsf_types::Property {
        attr: 7,
        value: "kept".to_owned(),
    }];
    let cell = Cell {
        id: CellId::new(0),
        name: "disk".to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry: xy.into(),
            props: props.clone(),
        })],
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![cell]).unwrap();

    let bytes = to_gds(&library).expect("an oversized polygon writes");
    let read = ingest(&bytes).unwrap();
    let disk = read
        .cells()
        .iter()
        .find(|cell| cell.name == "disk")
        .unwrap();
    let pieces: Vec<&Boundary> = disk
        .elements
        .iter()
        .map(|element| match element {
            Element::Boundary(boundary) => boundary,
            other => panic!("only boundaries expected, got {other:?}"),
        })
        .collect();

    assert!(pieces.len() > 1, "{} pieces", pieces.len());
    for piece in &pieces {
        assert!(
            piece.geometry.exterior().xy.len() / 2 <= 8190,
            "{} points",
            piece.geometry.exterior().xy.len() / 2
        );
        assert_eq!((piece.layer, piece.datatype), (1, 0));
        assert_eq!(piece.props, props);
    }
    // The pieces tile the disk: their areas add up to its own, give or take the
    // rounding of each cut's crossings onto the 1 nm grid (well under 1 µm²).
    let total: i128 = pieces
        .iter()
        .map(|piece| area2(&piece.geometry.exterior().xy))
        .sum();
    assert!(
        (total - original).abs() < 2_000_000,
        "pieces cover {total}, the disk {original} (twice the area, nm²)"
    );
}
