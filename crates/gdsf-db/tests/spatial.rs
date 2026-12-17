//! Spatial index tests.

use gdsf_db::{InsertPolicy, SpatialIndex, Store};
use gdsf_types::{Bbox, Boundary, Cell, CellId, Element};

fn cell_with_box(name: &str, min: [i32; 2], max: [i32; 2]) -> Cell {
    Cell {
        id: CellId::new(0),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry: vec![
                min[0], min[1], max[0], min[1], max[0], max[1], min[0], max[1],
            ]
            .into(),
            props: vec![],
        })],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox { min, max },
    }
}

#[test]
fn grid_index_finds_overlapping_cells() {
    let entries = vec![
        (
            "a".to_owned(),
            Bbox {
                min: [0, 0],
                max: [100, 100],
            },
        ),
        (
            "b".to_owned(),
            Bbox {
                min: [1000, 1000],
                max: [1100, 1100],
            },
        ),
        (
            "c".to_owned(),
            Bbox {
                min: [50, 50],
                max: [150, 150],
            },
        ),
    ];
    let index = SpatialIndex::build(entries);
    assert_eq!(index.len(), 3);

    let mut hits = index.query_region(Bbox {
        min: [40, 40],
        max: [60, 60],
    });
    hits.sort_unstable();
    assert_eq!(hits, ["a", "c"]);

    let mut far = index.query_region(Bbox {
        min: [1040, 1040],
        max: [1060, 1060],
    });
    far.sort_unstable();
    assert_eq!(far, ["b"]);

    assert!(index
        .query_region(Bbox {
            min: [500, 500],
            max: [600, 600]
        })
        .is_empty());
}

#[test]
fn session_spatial_index_reflects_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut txn = store.write().unwrap();
    txn.put_cell(
        &cell_with_box("near", [0, 0], [100, 100]),
        InsertPolicy::Insert,
    )
    .unwrap();
    txn.put_cell(
        &cell_with_box("far", [10_000, 10_000], [10_100, 10_100]),
        InsertPolicy::Insert,
    )
    .unwrap();
    txn.commit().unwrap();

    let session = store.read().unwrap();
    let index = session.spatial_index().unwrap();
    let hits = index.query_region(Bbox {
        min: [50, 50],
        max: [60, 60],
    });
    assert_eq!(hits, ["near"]);
}

#[test]
fn a_large_cell_is_never_missed() {
    // `big` spans the whole extent, so it is too large to bucket and is kept
    // in the oversized list. A small query region inside it must still find it.
    let entries = vec![
        (
            "big".to_owned(),
            Bbox {
                min: [0, 0],
                max: [3200, 3200],
            },
        ),
        (
            "small".to_owned(),
            Bbox {
                min: [3000, 3000],
                max: [3100, 3100],
            },
        ),
    ];
    let index = SpatialIndex::build(entries);
    let mut hits = index.query_region(Bbox {
        min: [2950, 2950],
        max: [3050, 3050],
    });
    hits.sort_unstable();
    assert_eq!(hits, ["big", "small"]);
}
