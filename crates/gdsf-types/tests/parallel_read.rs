//! Parallel vs serial parity tests for GDS and OASIS readers (>64 KiB inputs).

use gdsf_types::model::{Boundary, Cell, CellId, Element, Library, Path, Property, Sref, Text};
use gdsf_types::{from_oasis, ingest, to_gds, to_oasis, Bbox, Info, Units};

fn large_library(with_refs: bool) -> Library {
    let mut cells = Vec::new();
    // 10 leaf cells x 600 elements = 6000 elements (>64 KiB GDS and OASIS, >4096 elements).
    for cell_idx in 0..10usize {
        let mut elements = Vec::with_capacity(600);
        for i in 0..450i32 {
            let x = i * 200;
            elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 1,
                datatype: 0,
                geometry: vec![x, 0, x + 100, 0, x + 100, 100, x, 100, x, 0].into(),
                props: Vec::new(),
            }));
        }
        for i in 0..100i32 {
            let x = i * 300;
            elements.push(Element::Path(Path {
                elflags: None,
                plex: None,
                layer: 2,
                datatype: 0,
                pathtype: Some(2),
                width: Some(200),
                bgn_extn: None,
                end_extn: None,
                xy: vec![x, 300, x + 150, 300, x + 150, 450],
                props: Vec::new(),
            }));
        }
        for i in 0..48i32 {
            let x = i * 250;
            elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 3,
                datatype: 1,
                geometry: vec![x, 600, x + 120, 600, x + 80, 720, x, 600].into(),
                // Give one cell properties so the fallback event-parser path is exercised too.
                props: if cell_idx == 3 && i == 0 {
                    vec![Property {
                        attr: 1,
                        value: "prop".to_owned(),
                    }]
                } else {
                    Vec::new()
                },
            }));
        }
        // Add a text element to one cell so mixed structures exercise fallback.
        if cell_idx == 5 {
            elements.push(Element::Text(Text {
                elflags: None,
                plex: None,
                layer: 66,
                texttype: 0,
                presentation: None,
                pathtype: None,
                width: None,
                strans: None,
                origin: [10, 20],
                string: "label".to_owned(),
                props: Vec::new(),
            }));
        }
        cells.push(Cell {
            id: CellId::new(cell_idx as u32),
            name: format!("leaf_{cell_idx}"),
            timestamps: [0; 12],
            elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        });
    }
    if with_refs {
        let mut top_elements = Vec::new();
        for cell_idx in 0..10usize {
            top_elements.push(Element::Sref(Sref {
                elflags: None,
                plex: None,
                sname: format!("leaf_{cell_idx}"),
                target: None,
                strans: None,
                origin: [cell_idx as i32 * 10_000, 0],
                exact: None,
                props: Vec::new(),
            }));
        }
        cells.push(Cell {
            id: CellId::new(10),
            name: "top".to_owned(),
            timestamps: [0; 12],
            elements: top_elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        });
    }
    Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), cells).unwrap()
}

#[test]
fn parallel_gds_ingest_matches_serial_with_and_without_refs() {
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for with_refs in [false, true] {
        let library = large_library(with_refs);
        let bytes = to_gds(&library).unwrap();
        assert!(
            bytes.len() > 64 * 1024,
            "expected >64 KiB GDS, got {} bytes",
            bytes.len()
        );

        let serial = serial_pool.install(|| ingest(&bytes).unwrap());
        let parallel = parallel_pool.install(|| ingest(&bytes).unwrap());
        assert_eq!(serial, parallel);
        // Re-exporting both must be byte-identical.
        assert_eq!(to_gds(&serial).unwrap(), to_gds(&parallel).unwrap());
    }
}

#[test]
fn parallel_oasis_read_matches_serial_with_and_without_refs() {
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for with_refs in [false, true] {
        let library = large_library(with_refs);
        let bytes = to_oasis(&library).unwrap();
        assert!(
            bytes.len() > 64 * 1024,
            "expected >64 KiB OASIS, got {} bytes",
            bytes.len()
        );

        let serial = serial_pool.install(|| from_oasis(&bytes).unwrap());
        let parallel = parallel_pool.install(|| from_oasis(&bytes).unwrap());
        assert_eq!(serial, parallel);
    }
}

#[test]
fn parallel_gds_ingest_matches_serial_errors_on_corrupt_large_inputs() {
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let valid = to_gds(&large_library(false)).unwrap();
    assert!(valid.len() > 64 * 1024);

    // 1. Truncated mid-stream
    let truncated = valid[..valid.len() - 17].to_vec();
    // 2. Non-empty ENDEL (replace first ENDEL 00 04 11 00 with length 6 + 2 pad bytes)
    let mut bad_endel = valid.clone();
    let pos = bad_endel
        .windows(4)
        .position(|w| w == [0x00, 0x04, 0x11, 0x00])
        .unwrap();
    bad_endel[pos + 1] = 0x06;
    bad_endel.splice(pos + 4..pos + 4, [0x00, 0x00]);
    // 3. Odd XY coordinate count (add 4 bytes to an XY record -> odd i32 count)
    let mut odd_xy = valid.clone();
    let xy_pos = odd_xy
        .windows(4)
        .position(|w| w == [0x00, 0x2C, 0x10, 0x03])
        .unwrap();
    odd_xy[xy_pos + 1] = 0x30;
    odd_xy.splice(xy_pos + 44..xy_pos + 44, [0, 0, 0, 0]);
    // 4. Corrupt record length (< 4)
    let mut bad_len = valid.clone();
    bad_len[pos] = 0x00;
    bad_len[pos + 1] = 0x02;

    for (label, data) in [
        ("truncated", truncated),
        ("bad_endel", bad_endel),
        ("odd_xy", odd_xy),
        ("bad_len", bad_len),
    ] {
        let s = serial_pool.install(|| ingest(&data));
        let p = parallel_pool.install(|| ingest(&data));
        assert_eq!(
            s.as_ref().map_err(ToString::to_string),
            p.as_ref().map_err(ToString::to_string),
            "parallel/serial mismatch on {label}"
        );
    }
}

#[test]
fn inline_five_point_contours_preserve_on_and_off_grid_transforms() {
    use gdsf_types::Contours;

    let rect = Contours::from(vec![0, 0, 100, 0, 100, 50, 0, 50, 0, 0]);
    assert_eq!(rect.exterior().points().len(), 5);
    let shifted = rect.transform(|[x, y]| [x + 10.0, y - 5.0]);
    assert!(!shifted.has_exact());
    assert_eq!(
        shifted.exterior().points(),
        &[[10, -5], [110, -5], [110, 45], [10, 45], [10, -5]]
    );

    let fractional = rect.transform(|[x, y]| [x + 0.25, y + 0.5]);
    assert!(fractional.has_exact());
    assert_eq!(fractional.exterior().points().len(), 5);
    assert_eq!(
        fractional.exterior().coordinates().next(),
        Some([0.25, 0.5])
    );
}

#[test]
fn streaming_gds_leaf_bboxes_match_serial_cell_by_cell() {
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let bytes = to_gds(&large_library(false)).unwrap();
    let serial = serial_pool.install(|| ingest(&bytes).unwrap());
    let parallel = parallel_pool.install(|| ingest(&bytes).unwrap());
    assert_eq!(serial.cells().len(), parallel.cells().len());
    for (sc, pc) in serial.cells().iter().zip(parallel.cells()) {
        assert_eq!(sc.name, pc.name);
        assert_eq!(sc.bbox, pc.bbox, "bbox mismatch for cell {}", sc.name);
    }
}

#[test]
fn oasis_pipeline_handoff_and_stop_on_properties_match_serial() {
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    // Case 1: Pure geometry cells (no properties, no name-table refs) -> every
    // completed cell before the last is handed off to the pipeline worker.
    let mut pure_cells = Vec::new();
    for cell_idx in 0..10usize {
        let mut elements = Vec::with_capacity(900);
        for i in 0..900i32 {
            let x = i * 200;
            elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 1,
                datatype: 0,
                geometry: vec![x, 0, x + 100, 0, x + 100, 100, x, 100, x, 0].into(),
                props: Vec::new(),
            }));
        }
        pure_cells.push(Cell {
            id: CellId::new(cell_idx as u32),
            name: format!("pure_{cell_idx}"),
            timestamps: [0; 12],
            elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        });
    }
    let pure_lib =
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), pure_cells).unwrap();
    let pure_bytes = to_oasis(&pure_lib).unwrap();
    assert!(pure_bytes.len() > 64 * 1024);
    let serial_pure = serial_pool.install(|| from_oasis(&pure_bytes).unwrap());
    let parallel_pure = parallel_pool.install(|| from_oasis(&pure_bytes).unwrap());
    assert_eq!(serial_pure, parallel_pure);

    // Case 2: Cells 0..3 are pure (handed off), cell 3 carries a Property
    // (stops the pipeline), cells 4..10 convert after parsing in file order.
    let mixed_bytes = to_oasis(&large_library(true)).unwrap();
    assert!(mixed_bytes.len() > 64 * 1024);
    let serial_mixed = serial_pool.install(|| from_oasis(&mixed_bytes).unwrap());
    let parallel_mixed = parallel_pool.install(|| from_oasis(&mixed_bytes).unwrap());
    assert_eq!(serial_mixed, parallel_mixed);
}
