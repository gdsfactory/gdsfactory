//! OASIS writer and reader tests.
//!
//! - Libraries from the vendored gdsfactory test data round-trip through
//!   [`to_oasis`] and [`from_oasis`] (geometry, hierarchy, arrays, texts,
//!   element properties and KLayout context metadata).
//! - OASIS files written by KLayout (compressed `CBLOCK`s, name tables,
//!   repetitions, strict mode) read as their GDS sources.
//! - Hand-encoded records KLayout's writer never emits (trapezoids, compact
//!   trapezoids, circles, every point-list and repetition type, relative
//!   coordinates, modal reuse) read as KLayout reads them
//!   (`fixtures/oasis/shapes.json`, from `fixtures/oasis/generate.py`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gdsf_types::model::{Element, Library, Strans};
use gdsf_types::{from_oasis, ingest, to_oasis};

fn gds_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/gdsfactory-test-data/gds")
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oasis")
}

fn ingest_file(name: &str) -> Library {
    let path = gds_dir().join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e} (run `just init`)", path.display()));
    ingest(&bytes).unwrap_or_else(|e| panic!("ingesting {name}: {e}"))
}

/// A format-neutral element: what both GDS and OASIS carry.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
enum Item {
    Polygon(i16, i16, Vec<[i64; 2]>),
    /// Layer, datatype, points, width, begin/end extension, round.
    Path(i16, i16, Vec<[i64; 2]>, i64, i64, i64, bool),
    Text(i16, i16, String, [i64; 2]),
    /// Cell, reflection, angle, magnification, origin, array.
    Instance(
        String,
        bool,
        f64,
        f64,
        [i64; 2],
        Option<([i64; 2], i64, [i64; 2], i64)>,
    ),
    Property(i16, String),
}

/// Clockwise ring without closing, duplicate or collinear vertices, starting
/// at its smallest vertex.
fn ring(points: &[[i64; 2]]) -> Vec<[i64; 2]> {
    let mut p: Vec<[i64; 2]> = points.to_vec();
    if p.len() > 1 && p.first() == p.last() {
        p.pop();
    }
    p.dedup();
    loop {
        let n = p.len();
        if n < 3 {
            break;
        }
        let collinear = (0..n).find(|&i| {
            let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            i128::from(b[0] - a[0]) * i128::from(c[1] - b[1])
                == i128::from(b[1] - a[1]) * i128::from(c[0] - b[0])
        });
        match collinear {
            Some(i) => {
                p.remove(i);
            }
            None => break,
        }
    }
    let area: i128 = (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1])
        })
        .sum();
    if area > 0 {
        p.reverse();
    }
    if let Some(start) = (0..p.len()).min_by_key(|&i| p[i]) {
        p.rotate_left(start);
    }
    p
}

fn points(xy: &[i32]) -> Vec<[i64; 2]> {
    xy.as_chunks::<2>()
        .0
        .iter()
        .map(|p| [i64::from(p[0]), i64::from(p[1])])
        .collect()
}

/// Elements of every cell as sorted items; arrays expanded when `expand`.
fn items(library: &Library, expand: bool) -> BTreeMap<String, Vec<Item>> {
    let mut out = BTreeMap::new();
    for cell in library.cells() {
        let mut list = Vec::new();
        for element in &cell.elements {
            for p in element.props() {
                list.push(Item::Property(p.attr, p.value.clone()));
            }
            let strans = |s: Option<&Strans>| {
                let s = s.copied().unwrap_or_default();
                (s.reflection, s.angle.rem_euclid(360.0), s.mag)
            };
            match element {
                Element::Boundary(b) => {
                    list.push(Item::Polygon(
                        b.layer,
                        b.datatype,
                        ring(&points(b.geometry.exterior().xy)),
                    ));
                }
                Element::Box(b) => {
                    list.push(Item::Polygon(b.layer, b.boxtype, ring(&points(&b.xy))));
                }
                Element::Path(p) => {
                    let width = i64::from(p.width.unwrap_or(0));
                    let (bx, ex) = match p.pathtype.unwrap_or(0) {
                        1 | 2 => (width / 2, width / 2),
                        4 => (
                            i64::from(p.bgn_extn.unwrap_or(0)),
                            i64::from(p.end_extn.unwrap_or(0)),
                        ),
                        _ => (0, 0),
                    };
                    list.push(Item::Path(
                        p.layer,
                        p.datatype,
                        points(&p.xy),
                        width,
                        bx,
                        ex,
                        p.pathtype == Some(1),
                    ));
                }
                Element::Text(t) => list.push(Item::Text(
                    t.layer,
                    t.texttype,
                    t.string.clone(),
                    [i64::from(t.origin[0]), i64::from(t.origin[1])],
                )),
                Element::Sref(s) => {
                    let (r, a, m) = strans(s.strans.as_ref());
                    let o = [i64::from(s.origin[0]), i64::from(s.origin[1])];
                    list.push(Item::Instance(s.sname.clone(), r, a, m, o, None));
                }
                Element::Aref(a) => {
                    let (r, angle, m) = strans(a.strans.as_ref());
                    let xy = points(&a.xy);
                    let (n, k) = (i64::from(a.colrow.0), i64::from(a.colrow.1));
                    // A vector along an axis of count 1 places nothing, so it
                    // is canonicalized to zero: OASIS does not carry it and
                    // KLayout ignores it.
                    let col = if n > 1 {
                        [(xy[1][0] - xy[0][0]) / n, (xy[1][1] - xy[0][1]) / n]
                    } else {
                        [0, 0]
                    };
                    let row = if k > 1 {
                        [(xy[2][0] - xy[0][0]) / k, (xy[2][1] - xy[0][1]) / k]
                    } else {
                        [0, 0]
                    };
                    if expand {
                        for j in 0..k {
                            for i in 0..n {
                                let o = [
                                    xy[0][0] + i * col[0] + j * row[0],
                                    xy[0][1] + i * col[1] + j * row[1],
                                ];
                                list.push(Item::Instance(a.sname.clone(), r, angle, m, o, None));
                            }
                        }
                    } else {
                        list.push(Item::Instance(
                            a.sname.clone(),
                            r,
                            angle,
                            m,
                            xy[0],
                            Some((col, n, row, k)),
                        ));
                    }
                }
                Element::Node(_) => panic!("unexpected node"),
            }
        }
        list.sort_by(|a, b| a.partial_cmp(b).unwrap());
        out.insert(cell.name.clone(), list);
    }
    out
}

const TEST_DATA: [&str; 6] = [
    "mzi.gds",
    "array.gds",
    "bend_euler_s.gds",
    "resistance_meander.gds",
    "mzi_lattice.gds",
    "ge_detector_straight_si_contacts.gds",
];

#[test]
fn libraries_round_trip_through_oasis() {
    for name in TEST_DATA {
        let original = ingest_file(name);
        let bytes = to_oasis(&original).unwrap_or_else(|e| panic!("exporting {name}: {e}"));
        assert!(bytes.starts_with(b"%SEMI-OASIS\r\n"));
        let back = from_oasis(&bytes).unwrap_or_else(|e| panic!("reading back {name}: {e}"));
        let names = |l: &Library| l.cells().iter().map(|c| c.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&original), names(&back), "{name}");
        assert_eq!(original.units, back.units, "{name}");
        assert_eq!(original.tops(), back.tops(), "{name}");
        assert_eq!(items(&original, false), items(&back, false), "{name}");
        for (a, b) in original.cells().iter().zip(back.cells()) {
            assert_eq!(a.info, b.info, "{name}: {} info", a.name);
            assert_eq!(a.ports, b.ports, "{name}: {} ports", a.name);
            assert_eq!(a.bbox, b.bbox, "{name}: {}", a.name);
        }
    }
}

#[test]
fn klayout_oasis_reads_as_its_gds_source() {
    for (oas, gds) in [
        ("array.klayout.oas", "array.gds"),
        ("array.strict.klayout.oas", "array.gds"),
        ("mzi.klayout.oas", "mzi.gds"),
        (
            "ge_detector_straight_si_contacts.klayout.oas",
            "ge_detector_straight_si_contacts.gds",
        ),
    ] {
        let source = ingest_file(gds);
        let bytes = std::fs::read(fixtures().join(oas)).unwrap();
        let read = from_oasis(&bytes).unwrap_or_else(|e| panic!("reading {oas}: {e}"));
        assert_eq!(read.units, source.units, "{oas}");
        for source_cell in source.cells() {
            let read_cell = read
                .cell_by_name(&source_cell.name)
                .unwrap_or_else(|| panic!("{oas}: cell {:?} is missing", source_cell.name));
            assert_eq!(
                source_cell.info, read_cell.info,
                "{oas}: {} info",
                source_cell.name
            );
            assert_eq!(
                source_cell.ports, read_cell.ports,
                "{oas}: {} ports",
                source_cell.name
            );
        }
        let strip = |mut items: BTreeMap<String, Vec<Item>>| {
            // KLayout keeps GDS properties in OASIS only as standard
            // properties (strict mode); geometry is compared without them.
            for list in items.values_mut() {
                list.retain(|i| !matches!(i, Item::Property(..)));
            }
            items
        };
        assert_eq!(
            strip(items(&read, true)),
            strip(items(&source, true)),
            "{oas}"
        );
    }
}

/// Parses KLayout's `x,y;x,y` point text.
fn kl_points(text: &str) -> Vec<[i64; 2]> {
    text.split(';')
        .map(|p| {
            let (x, y) = p.split_once(',').unwrap();
            [x.trim().parse().unwrap(), y.trim().parse().unwrap()]
        })
        .collect()
}

/// KLayout's `r90`/`m45` rotation code and `*2` magnification.
fn kl_trans(parts: &[&str]) -> (bool, f64, f64, [i64; 2]) {
    let code = parts[0];
    let (reflection, angle) = match code.split_at(1) {
        ("r", a) => (false, a.parse::<f64>().unwrap()),
        ("m", a) => (true, 2.0 * a.parse::<f64>().unwrap()),
        _ => panic!("transform {code}"),
    };
    let (mag, rest) = match parts[1].strip_prefix('*') {
        Some(m) => (m.parse().unwrap(), &parts[2..]),
        None => (1.0, &parts[1..]),
    };
    let origin = kl_points(rest[0])[0];
    (reflection, angle.rem_euclid(360.0), mag, origin)
}

fn kl_item(layer: i16, datatype: i16, text: &str) -> Item {
    if layer < 0 {
        // `CHILD #0 r0 1000,5000 [15,0*4;0,0*1]`
        let (head, array) = match text.split_once(" [") {
            Some((h, a)) => (h, Some(a.trim_end_matches(']'))),
            None => (text, None),
        };
        let parts: Vec<&str> = head.split(' ').collect();
        let (r, a, m, o) = kl_trans(&parts[2..]);
        let array = array.map(|a| {
            let (first, second) = a.split_once(';').unwrap();
            let vector = |s: &str| {
                let (v, n) = s.split_once('*').unwrap();
                (kl_points(v)[0], n.parse::<i64>().unwrap())
            };
            let ((col, n), (row, k)) = (vector(first), vector(second));
            (col, n, row, k)
        });
        return Item::Instance(parts[0].to_owned(), r, a, m, o, array);
    }
    if let Some(rest) = text.strip_prefix("path (") {
        // `path (0,0;10,0) w=4 bx=3 ex=0 r=false`
        let (pts, fields) = rest.split_once(") ").unwrap();
        let value = |key: &str| {
            fields
                .split(' ')
                .find_map(|f| f.strip_prefix(key))
                .unwrap()
                .to_owned()
        };
        return Item::Path(
            layer,
            datatype,
            kl_points(pts),
            value("w=").parse().unwrap(),
            value("bx=").parse().unwrap(),
            value("ex=").parse().unwrap(),
            value("r=") == "true",
        );
    }
    if let Some(rest) = text.strip_prefix("text ('") {
        // `text ('label',r0 5,9000)`
        let (string, trans) = rest.split_once("',").unwrap();
        let parts: Vec<&str> = trans.trim_end_matches(')').split(' ').collect();
        let (_, _, _, origin) = kl_trans(&parts);
        return Item::Text(layer, datatype, string.to_owned(), origin);
    }
    let inner = text.trim_start_matches('(').trim_end_matches(')');
    Item::Polygon(layer, datatype, ring(&kl_points(inner)))
}

#[test]
fn hand_encoded_records_read_as_in_klayout() {
    let bytes = std::fs::read(fixtures().join("shapes.oas")).unwrap();
    let library = from_oasis(&bytes).unwrap();
    let rows: Vec<(String, i16, i16, String)> =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("shapes.json")).unwrap())
            .unwrap();
    let mut expected: BTreeMap<String, Vec<Item>> = BTreeMap::new();
    for (cell, layer, datatype, text) in rows {
        expected
            .entry(cell)
            .or_default()
            .push(kl_item(layer, datatype, &text));
    }
    for list in expected.values_mut() {
        list.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    let read = items(&library, false);
    assert_eq!(
        read.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (cell, list) in &expected {
        let got = &read[cell];
        for (a, b) in got.iter().zip(list) {
            assert_eq!(a, b, "cell {cell}");
        }
        assert_eq!(got.len(), list.len(), "cell {cell}");
    }
}

#[test]
fn unrepresentable_elements_are_errors() {
    use gdsf_types::model::{Node, Path as GdsPath};
    let mut library = ingest_file("mzi.gds");
    let top = library.tops()[0];
    let cell = &mut library.cells_mut()[top.index()];
    cell.elements.push(Element::Path(GdsPath {
        elflags: None,
        plex: None,
        layer: 1,
        datatype: 0,
        pathtype: Some(0),
        width: Some(5),
        bgn_extn: None,
        end_extn: None,
        xy: vec![0, 0, 10, 0],
        props: vec![],
    }));
    let error = to_oasis(&library).unwrap_err();
    assert!(error.to_string().contains("odd width"), "{error}");
    let cell = &mut library.cells_mut()[top.index()];
    cell.elements.pop();
    cell.elements.push(Element::Node(Node {
        elflags: None,
        plex: None,
        layer: 1,
        nodetype: 0,
        xy: vec![0, 0],
        props: vec![],
    }));
    let error = to_oasis(&library).unwrap_err();
    assert!(error.to_string().contains("NODE"), "{error}");
}

#[test]
fn oasis_text_must_be_a_string() {
    use gdsf_types::model::Text;
    for bad in ["\u{e9}\u{65e5}", "tab\there", "new\nline"] {
        let mut library = ingest_file("mzi.gds");
        let top = library.tops()[0];
        let cell = &mut library.cells_mut()[top.index()];
        cell.elements.push(Element::Text(Text {
            elflags: None,
            plex: None,
            layer: 66,
            texttype: 0,
            presentation: None,
            pathtype: None,
            width: None,
            strans: None,
            origin: [1000, 1000],
            string: bad.to_owned(),
            props: vec![],
        }));
        let error = to_oasis(&library).unwrap_err().to_string();
        assert!(
            error.contains("text") && error.contains("(66, 0)"),
            "{error}"
        );
    }
    let mut library = ingest_file("mzi.gds");
    let top = library.tops()[0];
    let cell = &mut library.cells_mut()[top.index()];
    cell.elements.push(Element::Text(Text {
        elflags: None,
        plex: None,
        layer: 66,
        texttype: 0,
        presentation: None,
        pathtype: None,
        width: None,
        strans: None,
        origin: [1000, 1000],
        string: "hello world".to_owned(),
        props: vec![],
    }));
    assert!(to_oasis(&library).is_ok());
}

#[test]
fn malformed_streams_are_errors() {
    assert!(from_oasis(b"not oasis").is_err());
    let library = ingest_file("array.gds");
    let bytes = to_oasis(&library).unwrap();
    // Truncated before END.
    assert!(from_oasis(&bytes[..bytes.len() - 300]).is_err());
}

#[test]
fn parallel_oasis_encode_matches_serial_byte_for_byte() {
    use gdsf_types::model::{Boundary, Cell, CellId, Path, Text};
    use gdsf_types::{Bbox, Info, Units};

    // 8 cells x 600 elements = 4800 elements (> OASIS_PARALLEL_MIN_ELEMENTS).
    let mut cells = Vec::new();
    for cell_idx in 0..8usize {
        let mut elements = Vec::with_capacity(600);
        for i in 0..500i32 {
            let x = i * 200;
            // Axis-aligned rectangle
            elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 1,
                datatype: 0,
                geometry: vec![x, 0, x + 100, 0, x + 100, 100, x, 100, x, 0].into(),
                props: Vec::new(),
            }));
        }
        for i in 0..50i32 {
            // Non-rectangular polygon
            let x = i * 300;
            elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 2,
                datatype: 1,
                geometry: vec![x, 200, x + 150, 200, x + 100, 350, x, 200].into(),
                props: Vec::new(),
            }));
        }
        for i in 0..49i32 {
            let x = i * 400;
            elements.push(Element::Path(Path {
                elflags: None,
                plex: None,
                layer: 3,
                datatype: 0,
                pathtype: Some(2),
                width: Some(200),
                bgn_extn: None,
                end_extn: None,
                xy: vec![x, 500, x + 200, 500, x + 200, 700],
                props: Vec::new(),
            }));
        }
        elements.push(Element::Text(Text {
            elflags: None,
            plex: None,
            layer: 66,
            texttype: 0,
            presentation: None,
            pathtype: None,
            width: None,
            strans: None,
            origin: [0, 0],
            string: format!("cell_{cell_idx}"),
            props: Vec::new(),
        }));
        cells.push(Cell {
            id: CellId::new(cell_idx as u32),
            name: format!("c_{cell_idx}"),
            timestamps: [0; 12],
            elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        });
    }
    let library =
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), cells).unwrap();

    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let serial = serial_pool.install(|| to_oasis(&library).unwrap());
    let parallel = parallel_pool.install(|| to_oasis(&library).unwrap());
    assert_eq!(serial, parallel);

    // Round-trip sanity check.
    let round_tripped = from_oasis(&parallel).unwrap();
    assert_eq!(round_tripped.cells().len(), 8);
    assert_eq!(round_tripped.cells()[0].elements.len(), 600);
}

#[test]
fn parallel_oasis_encode_reports_first_error_in_file_order() {
    use gdsf_types::model::{Boundary, Cell, CellId, Text};
    use gdsf_types::{Bbox, Info, Units};

    let mut cells = Vec::new();
    for cell_idx in 0..6usize {
        let mut elements = Vec::with_capacity(800);
        for i in 0..799i32 {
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
        // Inject distinct errors into cells 2 and 4; cell 2 must win.
        if cell_idx == 2 || cell_idx == 4 {
            elements.push(Element::Text(Text {
                elflags: None,
                plex: None,
                layer: cell_idx as i16,
                texttype: 0,
                presentation: None,
                pathtype: None,
                width: None,
                strans: None,
                origin: [0, 0],
                string: "bad\ttext".to_owned(),
                props: Vec::new(),
            }));
        }
        cells.push(Cell {
            id: CellId::new(cell_idx as u32),
            name: format!("c_{cell_idx}"),
            timestamps: [0; 12],
            elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        });
    }
    let library =
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), cells).unwrap();

    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let error = parallel_pool
        .install(|| to_oasis(&library).unwrap_err())
        .to_string();
    assert!(
        error.contains("(2, 0)"),
        "expected cell 2 error, got: {error}"
    );
}
