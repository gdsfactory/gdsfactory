//! Columnar encode/decode round-trip tests.

use std::path::{Path, PathBuf};

use gdsf_db::{decode_cell, encode_cell, encode_cell_with};
use gdsf_types::{
    Aref, Boundary, Cell, Element, ElementKind, GdsBox, Node, Path as GdsPath, Port, Property,
    Sref, Strans, Text,
};

/// Nulls resolved reference targets, which the codec does not store.
fn clear_target(mut element: Element) -> Element {
    match &mut element {
        Element::Sref(sref) => sref.target = None,
        Element::Aref(aref) => aref.target = None,
        _ => {}
    }
    element
}

/// Reorders elements by kind, the order the codec uses, so a round-tripped
/// cell can be compared with its source.
fn normalize(cell: &Cell) -> Cell {
    const ORDER: [ElementKind; 7] = [
        ElementKind::Boundary,
        ElementKind::Path,
        ElementKind::Sref,
        ElementKind::Aref,
        ElementKind::Text,
        ElementKind::Node,
        ElementKind::Box,
    ];
    let mut elements = Vec::with_capacity(cell.elements.len());
    for kind in ORDER {
        for element in &cell.elements {
            if element.kind() == kind {
                elements.push(clear_target(element.clone()));
            }
        }
    }
    Cell {
        id: cell.id,
        name: cell.name.clone(),
        timestamps: cell.timestamps,
        elements,
        ports: cell.ports.clone(),
        info: cell.info.clone(),
        bbox: cell.bbox,
    }
}

fn round_trip(cell: &Cell) -> Cell {
    let bytes = encode_cell(cell);
    decode_cell(cell.id, &bytes).expect("decode")
}

#[test]
fn contour_ownership_and_exact_interiors_round_trip() {
    let mut cell = Cell {
        id: gdsf_types::CellId::new(0),
        name: "perforated".into(),
        timestamps: [0; 12],
        elements: vec![],
        ports: Vec::new(),
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    let square = |x: f64, r: f64| vec![[x - r, -r], [x + r, -r], [x + r, r], [x - r, r]];
    for contours in [
        vec![square(0., 10.), square(-4., 2.25), square(4., 1.)],
        vec![square(4., 0.5)],
    ] {
        cell.elements.push(Element::Boundary(Boundary {
            elflags: Some(3),
            plex: Some(42),
            layer: 1,
            datatype: 2,
            geometry: gdsf_types::Contours::checked(contours).unwrap(),
            props: vec![Property {
                attr: 7,
                value: "preserved".into(),
            }],
        }));
    }
    assert_eq!(round_trip(&cell), cell);
    let mut bytes = encode_cell(&cell);
    for length in 0..bytes.len() {
        assert!(decode_cell(cell.id, &bytes[..length]).is_err());
    }
    bytes.push(0);
    assert!(decode_cell(cell.id, &bytes).is_err());
}

fn gds_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/gdsfactory-test-data/gds")
}

#[test]
fn round_trips_all_gdsfactory_cells() {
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

    let mut cells_checked = 0usize;
    for file in &files {
        let bytes = std::fs::read(file).expect("read gds file");
        let library = gdsf_types::ingest(&bytes).expect("ingest");
        for cell in library.cells() {
            let decoded = round_trip(cell);
            assert_eq!(
                normalize(cell),
                normalize(&decoded),
                "round-trip mismatch for cell {:?} in {}",
                cell.name,
                file.display()
            );
            cells_checked += 1;
        }
    }
    assert!(
        cells_checked > 358,
        "expected many cells, saw {cells_checked}"
    );
}

#[test]
fn round_trips_every_element_kind_and_optional_field() {
    let cell = Cell {
        id: gdsf_types::CellId::new(7),
        name: "everything".to_owned(),
        timestamps: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        elements: vec![
            Element::Boundary(Boundary {
                elflags: Some(0x8000),
                plex: Some(42),
                layer: 3,
                datatype: 7,
                geometry: vec![0, 0, 10, 0, 10, 10, 0, 10, 0, 0].into(),
                props: vec![Property {
                    attr: 1,
                    value: "metal".to_owned(),
                }],
            }),
            Element::Path(GdsPath {
                elflags: None,
                plex: Some(5),
                layer: 4,
                datatype: 2,
                pathtype: Some(2),
                width: Some(100),
                bgn_extn: Some(10),
                end_extn: Some(20),
                xy: vec![0, 0, 1000, 0],
                props: vec![],
            }),
            Element::Sref(Sref {
                elflags: Some(1),
                plex: None,
                sname: "child".to_owned(),
                target: None,
                strans: Some(Strans {
                    reflection: true,
                    abs_mag: true,
                    abs_angle: false,
                    mag: 2.5,
                    angle: 90.0,
                }),
                origin: [100, 200],
                props: vec![],
                exact: None,
            }),
            Element::Aref(Aref {
                elflags: None,
                plex: None,
                sname: "child".to_owned(),
                target: None,
                strans: None,
                colrow: (3, 4),
                xy: vec![0, 0, 600, 0, 0, 400],
                props: vec![],
            }),
            Element::Text(Text {
                elflags: None,
                plex: None,
                layer: 9,
                texttype: 1,
                presentation: Some(0b1010),
                pathtype: Some(1),
                width: Some(50),
                strans: None,
                origin: [-5, 5],
                string: "hi ✓".to_owned(),
                props: vec![Property {
                    attr: 2,
                    value: "note".to_owned(),
                }],
            }),
            Element::Node(Node {
                elflags: None,
                plex: None,
                layer: 6,
                nodetype: 3,
                xy: vec![1, 2, 3, 4],
                props: vec![],
            }),
            Element::Box(GdsBox {
                elflags: None,
                plex: None,
                layer: 7,
                boxtype: 0,
                xy: vec![0, 0, 5, 0, 5, 5, 0, 5, 0, 0],
                props: vec![],
            }),
        ],
        ports: vec![Port {
            name: "o1".to_owned(),
            position: [10, 20],
            exact: None,
            angle: 180.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 500).bind(
                "components.strip".into(),
                gdsf_types::ProfileOrigin::new("components.strip", gdsf_types::CellKey(3)),
            ),
            mirror: false,
            domain: Default::default(),
            info: Default::default(),
        }],
        info: {
            use gdsf_types::InfoValue;
            let mut info = gdsf_types::Info::new();
            info.insert(
                "polarization".to_owned(),
                InfoValue::String("te".to_owned()),
            );
            info.insert("count".to_owned(), InfoValue::Int(2));
            info.insert("grid".to_owned(), InfoValue::Float(20.0));
            info.insert(
                "nested".to_owned(),
                InfoValue::Map({
                    let mut nested = std::collections::BTreeMap::new();
                    nested.insert("flag".to_owned(), InfoValue::Bool(true));
                    nested.insert(
                        "items".to_owned(),
                        InfoValue::List(vec![InfoValue::Int(1), InfoValue::Null]),
                    );
                    nested
                }),
            );
            info
        },
        bbox: gdsf_types::Bbox {
            min: [-5, -5],
            max: [1000, 400],
        },
    };

    assert_eq!(normalize(&cell), round_trip(&cell));
}

#[test]
fn round_trips_an_empty_cell() {
    let cell = Cell {
        id: gdsf_types::CellId::new(0),
        name: String::new(),
        timestamps: [0; 12],
        elements: vec![],
        ports: vec![],
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    assert_eq!(normalize(&cell), round_trip(&cell));
}

/// A cell with one port, for the port-domain tests.
fn one_port_cell(domain: gdsf_types::PortDomain, info: gdsf_types::Info) -> Cell {
    Cell {
        id: gdsf_types::CellId::new(0),
        name: "p".to_owned(),
        timestamps: [0; 12],
        elements: vec![],
        ports: vec![Port {
            name: "e1".to_owned(),
            position: [0, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::rectangle(2, 0, 900)
                .bind("components.cpw".into(), None),
            mirror: false,
            domain,
            info,
        }],
        info: gdsf_types::Info::new(),
        bbox: gdsf_types::Bbox::EMPTY,
    }
}

#[test]
fn a_port_domain_and_info_round_trip() {
    let mut info = gdsf_types::Info::new();
    info.insert(
        "port_type".to_owned(),
        gdsf_types::InfoValue::String("vertical_te".to_owned()),
    );
    let cell = one_port_cell(gdsf_types::PortDomain::Electrical, info);
    assert_eq!(normalize(&cell), round_trip(&cell));
}

#[test]
fn the_domain_is_addressed_and_the_info_is_not() {
    use gdsf_types::{Info, InfoValue, PortDomain};
    let address = |cell: &Cell| encode_cell_with(cell, false);
    let optical = one_port_cell(PortDomain::Optical, Info::new());
    let electrical = one_port_cell(PortDomain::Electrical, Info::new());
    assert_ne!(address(&optical), address(&electrical));
    let mut info = Info::new();
    info.insert("test_note".to_owned(), InfoValue::String("pad".to_owned()));
    let annotated = one_port_cell(PortDomain::Optical, info);
    assert_eq!(address(&optical), address(&annotated));
    assert_ne!(encode_cell(&optical), encode_cell(&annotated));
    let mut typed = optical.clone();
    typed.ports[0].set_port_type("special");
    assert_eq!(address(&typed), address(&optical));
    assert_ne!(encode_cell(&typed), encode_cell(&optical));
    let mut reflected = optical.clone();
    reflected.ports[0].mirror = true;
    assert_ne!(address(&reflected), address(&optical));
    let mut historical = optical.clone();
    let p = &mut historical.ports[0];
    p.cross_section = p.cross_section.bind(
        p.cross_section.label().into(),
        gdsf_types::ProfileOrigin::new("tracks.line", gdsf_types::CellKey(123)),
    );
    assert_eq!(address(&historical), address(&optical));
    assert_ne!(encode_cell(&historical), encode_cell(&optical));
    assert_eq!(normalize(&historical), round_trip(&historical));
}

#[test]
fn exact_sref_origin_round_trips_and_stale_exact_drops() {
    let exact_cell = Cell {
        id: gdsf_types::CellId::new(0),
        name: "exact_sref".to_owned(),
        timestamps: [0; 12],
        elements: vec![
            Element::Sref(Sref {
                elflags: None,
                plex: None,
                sname: "plain_child".to_owned(),
                target: None,
                strans: None,
                origin: [100, 200],
                props: vec![],
                exact: None,
            }),
            Element::Sref(Sref {
                elflags: None,
                plex: None,
                sname: "exact_child".to_owned(),
                target: None,
                strans: Some(Strans {
                    reflection: true,
                    abs_mag: false,
                    abs_angle: false,
                    mag: 1.0,
                    angle: 60.0,
                }),
                origin: [9267, 5350],
                props: vec![],
                exact: Some([9266.854, 5350.123]),
            }),
        ],
        ports: vec![],
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    assert_eq!(normalize(&exact_cell), round_trip(&exact_cell));

    // A stale exact origin (no longer rounding to `origin`) is dropped on encode.
    let mut stale = exact_cell;
    let Element::Sref(sref) = &mut stale.elements[1] else {
        panic!("expected sref");
    };
    sref.origin = [9999, 5350];
    let decoded = round_trip(&stale);
    let Element::Sref(decoded_sref) = &decoded.elements[1] else {
        panic!("expected sref");
    };
    assert_eq!(decoded_sref.exact, None);
    assert_eq!(decoded_sref.origin, [9999, 5350]);
}
