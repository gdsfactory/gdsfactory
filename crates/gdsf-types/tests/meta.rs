//! Reading KLayout's `$$$CONTEXT_INFO$$$` metadata.
//!

use gdsf_types::{
    ingest, parse_property, to_gds, to_gds_with_options, Bbox, Boundary, Cell, CellId, Element,
    GdsWriteOptions, InfoValue, Library, MetaValue, ParamValue, Params, Port, Property, Reference,
    Sref, Units,
};

fn boundary() -> Element {
    Element::Boundary(Boundary {
        elflags: None,
        plex: None,
        layer: 1,
        datatype: 0,
        geometry: vec![0, 0, 1, 0, 1, 1, 0, 1, 0, 0].into(),
        props: Vec::new(),
    })
}

fn cell(id: u32, name: &str, elements: Vec<Element>) -> Cell {
    Cell {
        id: CellId::new(id),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements,
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    }
}

fn context_entry(cell_name: &str, value: &str) -> Element {
    Element::Sref(Sref {
        elflags: None,
        plex: None,
        sname: cell_name.to_owned(),
        target: None,
        strans: None,
        origin: [0, 0],
        props: vec![Property {
            attr: 4,
            value: value.to_owned(),
        }],
        exact: None,
    })
}

#[test]
fn ingest_reads_the_context_cell_and_drops_it() {
    let context = cell(
        0,
        "$$$CONTEXT_INFO$$$",
        vec![context_entry(
            "child",
            "META('kfactory:info')={'answer'=>#42,'nested'=>{'b'=>true,'c'=>nil}}",
        )],
    );
    let library = Library::from_cells(
        "lib".to_owned(),
        0,
        [0; 12],
        Units::default(),
        vec![context, cell(1, "child", vec![boundary()])],
    )
    .unwrap();

    let bytes = to_gds(&library).unwrap();
    let read = ingest(&bytes).unwrap();

    // The magic cell is metadata, not a cell.
    assert!(
        read.cells()
            .iter()
            .all(|cell| cell.name != "$$$CONTEXT_INFO$$$"),
        "the context cell is not in the library"
    );

    // Its `kfactory:info` is attached to the cell its `SREF` names.
    let child = read
        .cells()
        .iter()
        .find(|cell| cell.name == "child")
        .expect("the child cell");
    assert_eq!(child.info.get("answer"), Some(&InfoValue::Int(42)));
    let Some(InfoValue::Map(nested)) = child.info.get("nested") else {
        panic!("a nested map");
    };
    assert_eq!(nested.get("b"), Some(&InfoValue::Bool(true)));
    assert_eq!(nested.get("c"), Some(&InfoValue::Null));
}

#[test]
fn a_cell_without_context_metadata_has_empty_info() {
    let library = Library::from_cells(
        "lib".to_owned(),
        0,
        [0; 12],
        Units::default(),
        vec![cell(0, "plain", vec![boundary()])],
    )
    .unwrap();
    let bytes = to_gds(&library).unwrap();
    let read = ingest(&bytes).unwrap();
    assert!(read.cells()[0].info.is_empty());
}

#[test]
fn to_gds_writes_the_context_cell_from_info() {
    let mut child = cell(0, "child", vec![boundary()]);
    child.info.insert("answer".to_owned(), InfoValue::Int(7));
    child.info.insert(
        "tags".to_owned(),
        InfoValue::List(vec![
            InfoValue::String("a".to_owned()),
            InfoValue::Bool(true),
        ]),
    );
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![child]).unwrap();

    // A round-trip through GDS carries the `info` back.
    let read = ingest(&to_gds(&library).unwrap()).unwrap();
    let child = read
        .cells()
        .iter()
        .find(|cell| cell.name == "child")
        .expect("the child cell");
    assert_eq!(child.info.get("answer"), Some(&InfoValue::Int(7)));
    assert_eq!(
        child.info.get("tags"),
        Some(&InfoValue::List(vec![
            InfoValue::String("a".to_owned()),
            InfoValue::Bool(true),
        ]))
    );
}

#[test]
fn the_context_cell_is_written_first() {
    // KLayout only recognises `$$$CONTEXT_INFO$$$` as layout metadata when it
    // is the first structure; written last it is read as an ordinary cell that
    // references everything, so it becomes the top and its (empty) geometry is
    // what a reader flattens.
    let mut child = cell(0, "child", vec![boundary()]);
    child.info.insert("answer".to_owned(), InfoValue::Int(7));
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![child]).unwrap();

    let bytes = to_gds(&library).unwrap();
    let names = structure_names(&bytes);
    assert_eq!(
        names.first().map(String::as_str),
        Some("$$$CONTEXT_INFO$$$")
    );
    assert_eq!(names.get(1).map(String::as_str), Some("child"));
}

/// Every structure name in a GDS byte stream, in order.
fn structure_names(bytes: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let mut position = 0;
    while position + 4 <= bytes.len() {
        let length = usize::from(u16::from_be_bytes([bytes[position], bytes[position + 1]]));
        let record = bytes[position + 2];
        let body = &bytes[position + 4..(position + length).min(bytes.len())];
        if record == 0x06 {
            let end = body
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(body.len());
            names.push(String::from_utf8_lossy(&body[..end]).into_owned());
        }
        position += length.max(4);
    }
    names
}

#[test]
fn writing_can_opt_out_of_metadata() {
    let mut child = cell(0, "child", vec![boundary()]);
    child.info.insert("answer".to_owned(), InfoValue::Int(7));
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![child]).unwrap();

    let bytes = to_gds_with_options(
        &library,
        &GdsWriteOptions {
            metadata: false,
            ..Default::default()
        },
    )
    .unwrap();
    let read = ingest(&bytes).unwrap();
    assert!(read.cells()[0].info.is_empty(), "no metadata was written");
}

/// Every `PROPVALUE` string in a GDS byte stream, in order.
fn property_values(bytes: &[u8]) -> Vec<String> {
    use gdsii::parser::{GdsEvent, GdsParser};
    GdsParser::new(bytes)
        .filter_map(|event| match event {
            Ok(GdsEvent::Property(property)) => Some(property.value.to_owned()),
            _ => None,
        })
        .collect()
}

#[test]
fn context_properties_have_distinct_attributes_on_one_reference() {
    use gdsii::parser::{GdsEvent, GdsParser};

    let mut child = cell(0, "child", vec![boundary()]);
    child.info.insert("length".into(), InfoValue::Float(2.0));
    let fixture = include_bytes!("fixtures/gdsfactory9_two_ports.gds");
    let imported = ingest(fixture).unwrap();
    child.ports = imported
        .cells()
        .iter()
        .find(|c| c.name == "two_ports")
        .unwrap()
        .ports
        .clone();
    let mut sibling = child.clone();
    sibling.name = "sibling".to_owned();
    sibling.id = CellId::new(1);
    let library = Library::from_cells(
        "lib".to_owned(),
        0,
        [0; 12],
        Units::default(),
        vec![child, sibling],
    )
    .unwrap();
    let options = GdsWriteOptions {
        settings: std::collections::BTreeMap::from([("child".to_owned(), Params::new())]),
        ..GdsWriteOptions::default()
    };
    let bytes = to_gds_with_options(&library, &options).unwrap();

    // Readers key properties by attribute. Our own ingest iterates all
    // records, so a native round trip alone would miss an overwrite.
    // Attributes are local to one element, not the whole context. Layout
    // declarations may also be present on a separate boundary.
    let mut attributes = std::collections::BTreeMap::new();
    let mut reference = None;
    for event in GdsParser::new(&bytes) {
        match event.unwrap() {
            GdsEvent::Element(gdsii::parser::Element::Sref(s)) => {
                assert!(attributes
                    .insert(s.sname, std::collections::BTreeSet::new())
                    .is_none());
                reference = attributes.get_mut(s.sname);
            }
            GdsEvent::Property(property) => {
                if let Some(seen) = reference.as_mut() {
                    assert!(
                        seen.insert(property.attr),
                        "duplicate attribute {}",
                        property.attr
                    );
                }
            }
            _ => reference = None,
        }
    }
    assert_eq!(attributes.len(), 2);
    assert_eq!(attributes["child"].len(), 4);
    assert_eq!(attributes["sibling"].len(), 3);
}

#[test]
fn to_gds_writes_cell_settings() {
    let mut params = Params::new();
    params.set("width", ParamValue::Float(2.0));
    params.set("count", ParamValue::Int(3));
    params.set(
        "sub",
        ParamValue::CrossSection(Reference::builtin(1, 0, 500)),
    );
    let library = Library::from_cells(
        "lib".to_owned(),
        0,
        [0; 12],
        Units::default(),
        vec![cell(0, "child", vec![boundary()])],
    )
    .unwrap();
    let options = GdsWriteOptions {
        settings: std::collections::BTreeMap::from([("child".to_owned(), params.clone())]),
        ..GdsWriteOptions::default()
    };
    let bytes = to_gds_with_options(&library, &options).unwrap();

    let value = property_values(&bytes)
        .into_iter()
        .find(|value| value.starts_with("META('kfactory:settings')"))
        .expect("the settings property was written");
    let (key, parsed) = parse_property(&value).unwrap();
    assert_eq!(key, "kfactory:settings");
    assert_eq!(parsed, MetaValue::from(&params));
}

#[test]
fn both_stream_formats_keep_port_properties() {
    use gdsf_types::{from_oasis, to_oasis, PortDomain};

    let mut child = cell(0, "sensor", vec![boundary()]);
    let port = Port {
        name: "probe".to_owned(),
        position: [1000, 2000],
        exact: None,
        angle: 45.0,
        cross_section: gdsf_types::Profile::rectangle(3, 1, 800),
        domain: PortDomain::Electrical,
        info: [
            ("port_type".into(), "sense".into()),
            ("gdsf:angle".into(), "note".into()),
            (
                "probe's label".into(),
                InfoValue::List(vec![InfoValue::Float(1.25), "μm".into(), true.into()]),
            ),
        ]
        .into(),
        mirror: true,
    };
    child.ports.push(port.clone());
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![child]).unwrap();
    for read in [
        ingest(&to_gds(&library).unwrap()).unwrap(),
        from_oasis(&to_oasis(&library).unwrap()).unwrap(),
    ] {
        assert_eq!(read.cells()[0].ports, std::slice::from_ref(&port));
    }
}

#[test]
fn to_gds_writes_ports() {
    let mut child = cell(0, "child", vec![boundary()]);
    child.ports = vec![Port {
        name: "o1".to_owned(),
        position: [0, 100],
        exact: None,
        angle: 180.0,
        cross_section: gdsf_types::Profile::rectangle(1, 5, 500),
        domain: Default::default(),
        info: Default::default(),
        mirror: false,
    }];
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![child]).unwrap();

    let read = ingest(&to_gds(&library).unwrap()).unwrap();
    let child = read
        .cells()
        .iter()
        .find(|cell| cell.name == "child")
        .expect("the child cell");
    assert_eq!(child.ports.len(), 1);
    assert_eq!(child.ports[0].name, "o1");
    assert_eq!(child.ports[0].position, [0, 100]);
    assert_eq!(child.ports[0].angle, 180.0);
    assert_eq!(
        child.ports[0].cross_section,
        gdsf_types::Profile::rectangle(1, 5, 500)
    );
}

#[test]
fn complex_transforms_use_microns_and_preserve_fractional_angles() {
    let units = Units {
        db_in_meters: 2e-9,
        db_in_user: 0.002,
    };
    let mut tile = cell(0, "rotated", vec![boundary()]);
    tile.ports.push(Port {
        name: "tip".to_owned(),
        position: [2000, -125],
        exact: None,
        angle: 90.25,
        cross_section: gdsf_types::Profile::rectangle(1, 5, 500),
        domain: Default::default(),
        info: Default::default(),
        mirror: false,
    });
    let library = Library::from_cells("lib".to_owned(), 0, [0; 12], units, vec![tile]).unwrap();
    let gds = to_gds(&library).unwrap();
    let oas = gdsf_types::to_oasis(&library).unwrap();
    for bytes in [&gds, &oas] {
        assert!(String::from_utf8_lossy(bytes).contains("[dcplxtrans:r90.25 *1 4,-0.25]"));
    }
    for read in [ingest(&gds).unwrap(), gdsf_types::from_oasis(&oas).unwrap()] {
        let port = &read.cells()[0].ports[0];
        assert_eq!(port.position, [2000, -125]);
        assert_eq!(port.angle, 90.25);
    }
}

#[test]
fn reflected_ports_use_the_mirror_axis_not_the_rotation_angle() {
    for (key, transform, angle) in [
        ("trans", "[trans:m0 4000,-250]", 0.0),
        ("trans", "[trans:m45 4000,-250]", 90.0),
        ("trans", "[trans:m135 4000,-250]", 270.0),
        ("dcplx_trans", "[dcplxtrans:m38.125 *1 4,-0.25]", 76.25),
    ] {
        let line =
            format!("META('p')={{'name'=>'in','cross_section'=>'strip','{key}'=>{transform}}}");
        let value = parse_property(&line).unwrap().1;
        let mut profiles = gdsf_types::ForeignProfiles::default();
        for entry in [
            "META('kfactory:layer_enclosure:e')={'main_layer'=>[layer:1/0]}",
            "META('kfactory:cross_section:strip')={'layer_enclosure'=>'e','width'=>#500}",
        ] {
            let (k, v) = parse_property(entry).unwrap();
            profiles.add(&k, &v);
        }
        let port = gdsf_types::port_from_meta_in(&value, &profiles).unwrap();
        assert_eq!(port.position, [4000, -250]);
        assert_eq!(port.angle, angle);
        assert!(port.mirror);
        let encoded = gdsf_types::port_to_meta(&port);
        assert!(gdsf_types::serialize_property("p", &encoded).contains(transform));
    }
}

#[test]
fn foreign_complex_transforms_do_not_require_native_metadata() {
    let value =
        parse_property("META('p')={'name'=>'in','cross_section'=>'strip','dcplx_trans'=>[dcplxtrans:r30.25 *1 4,-0.25]}")
            .unwrap()
            .1;
    let mut profiles = gdsf_types::ForeignProfiles::default();
    for entry in [
        "META('kfactory:layer_enclosure:e')={'main_layer'=>[layer:1/0]}",
        "META('kfactory:cross_section:strip')={'layer_enclosure'=>'e','width'=>#500}",
    ] {
        let (k, v) = parse_property(entry).unwrap();
        profiles.add(&k, &v);
    }
    let port = gdsf_types::port_from_meta_in(&value, &profiles).unwrap();
    assert_eq!(port.position, [4000, -250]);
    assert_eq!(port.angle, 30.25);
}

#[test]
fn declare_only_representable_inline_profiles() {
    use gdsf_types::{Band, CrossSection};
    let mut tile = cell(0, "tile", vec![boundary()]);
    for (i, bands) in [
        vec![Band::new(7, 3, -250, 250)],
        vec![Band::new(7, 3, -400, 400)],
        vec![Band::new(7, 3, -200, 300)],
        vec![Band::new(7, 3, -300, 300), Band::new(8, 0, -600, 600)],
    ]
    .into_iter()
    .enumerate()
    {
        let xs = CrossSection::new("line", bands);
        tile.ports.push(Port {
            name: format!("p{i}"),
            position: [0, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::new(xs.clone(), xs.name.clone(), None).unwrap(),
            domain: Default::default(),
            info: Default::default(),
            mirror: false,
        });
    }
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![tile]).unwrap();
    for bytes in [
        to_gds(&library).unwrap(),
        gdsf_types::to_oasis(&library).unwrap(),
    ] {
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(text.matches("kfactory:cross_section:").count(), 2);
        for width in [500, 800] {
            let key = format!("gdsf_L7_D3_W{width}");
            assert!(text.contains(&format!("kfactory:cross_section:{key}")));
            assert_eq!(
                text.matches(&format!("'cross_section'=>'{key}'")).count(),
                1
            );
        }
    }
}

#[test]
fn exported_port_profile_names_have_layout_declarations() {
    let mut tile = cell(0, "tile", vec![boundary()]);
    for (name, width) in [("a", 500), ("b", 700), ("c", 500)] {
        tile.ports.push(Port {
            name: name.to_owned(),
            position: [0, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::rectangle(1, 5, width),
            domain: Default::default(),
            info: Default::default(),
            mirror: false,
        });
    }
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), vec![tile]).unwrap();

    check_profile_declarations(&to_gds(&library).unwrap());
    check_profile_declarations(&gdsf_types::to_oasis(&library).unwrap());

    let options = GdsWriteOptions {
        metadata: false,
        ..Default::default()
    };
    for bytes in [
        to_gds_with_options(&library, &options).unwrap(),
        gdsf_types::to_oasis_with_options(&library, &options).unwrap(),
    ] {
        assert!(!String::from_utf8_lossy(&bytes).contains("kfactory:"));
    }
}

fn check_profile_declarations(bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes);
    assert_eq!(text.matches("kfactory:layer_enclosure:").count(), 1);
    assert!(text.contains("'main_layer'=>[layer:1/5]"));
    assert_eq!(text.matches("kfactory:cross_section:").count(), 2);
    for (width, uses) in [(500, 2), (700, 1)] {
        let profile = format!("gdsf_L1_D5_W{width}");
        assert!(text.contains(&format!("kfactory:cross_section:{profile}")));
        assert!(text.contains(&format!(
            "'layer_enclosure'=>'gdsf_L1_D5','width'=>#{width}"
        )));
        assert_eq!(
            text.matches(&format!("'cross_section'=>'{profile}'"))
                .count(),
            uses
        );
    }
}

/// A GDS written by gdsfactory 9.51 (`fixtures/gdsfactory9_two_ports.gds`):
/// `o1` 0.5 µm on 2/0 and `e1` 2.0 µm on 49/0. Each port names its profile
/// through layout-level `kfactory:cross_section:` and
/// `kfactory:layer_enclosure:` entries, which give it its layer and width.
#[test]
fn a_gdsfactory_port_reads_its_layer_and_width() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gdsfactory9_two_ports.gds");
    let library = ingest(&std::fs::read(path).unwrap()).unwrap();
    let cell = library
        .cells()
        .iter()
        .find(|cell| cell.name == "two_ports")
        .expect("the two_ports cell");
    let profile = |name: &str| {
        cell.ports
            .iter()
            .find(|port| port.name == name)
            .unwrap_or_else(|| panic!("port {name}"))
            .cross_section
            .clone()
    };
    assert_eq!(profile("o1"), gdsf_types::Profile::rectangle(2, 0, 500));
    assert_eq!(profile("e1"), gdsf_types::Profile::rectangle(49, 0, 2000));
}

fn with_context(lines: &[&str]) -> Vec<u8> {
    let mut entry = context_entry("tile", lines[0]);
    if let Element::Sref(sref) = &mut entry {
        for line in &lines[1..] {
            sref.props.push(Property {
                attr: 4,
                value: (*line).to_owned(),
            });
        }
    }
    let cells = vec![
        cell(0, "$$$CONTEXT_INFO$$$", vec![entry]),
        cell(1, "tile", vec![boundary()]),
    ];
    let library =
        Library::from_cells("lib".to_owned(), 0, [0; 12], Units::default(), cells).unwrap();
    to_gds(&library).unwrap()
}

/// Files of kfactory 0.x (gdsfactory 8) hold one entry per field of a port,
/// and the oldest ones spell the transform as a text.
#[test]
fn a_port_spread_over_one_entry_per_field_is_read() {
    for (trans, dcplx_trans) in [
        (
            "[trans:r180 0,-10800]",
            "[dcplxtrans:r315 *1 37.124,-37.124]",
        ),
        ("'r180 0,-10800'", "'r315 *1 37.124,-37.124'"),
    ] {
        let bytes = with_context(&[
            "META('kfactory:function_name')='tile'",
            "META('kfactory:info:length')=##12.5",
            "META('kfactory:ports:0:layer')=[layer:WG (3738/0)]",
            "META('kfactory:ports:0:name')='o1'",
            "META('kfactory:ports:0:port_type')='optical'",
            &format!("META('kfactory:ports:0:trans')={trans}"),
            "META('kfactory:ports:0:width')=#800",
            "META('kfactory:ports:0:info:row')=#3",
            "META('kfactory:ports:10:layer')=[layer:49/0]",
            "META('kfactory:ports:10:name')='e1'",
            "META('kfactory:ports:10:port_type')='electrical'",
            &format!("META('kfactory:ports:10:dcplx_trans')={dcplx_trans}"),
            "META('kfactory:ports:10:width')=#2000",
        ]);
        let library = ingest(&bytes).unwrap();
        let tile = &library.cells()[0];
        assert_eq!(tile.info["length"], InfoValue::Float(12.5));
        let [o1, e1] = tile.ports.as_slice() else {
            panic!("two ports, got {:?}", tile.ports)
        };
        assert_eq!(
            (o1.name.as_str(), o1.position, o1.angle),
            ("o1", [0, -10800], 180.0)
        );
        assert_eq!(
            o1.cross_section,
            gdsf_types::Profile::rectangle(3738, 0, 800)
        );
        assert_eq!(o1.port_type(), "optical");
        assert_eq!(o1.info["row"], InfoValue::Int(3));
        assert_eq!(
            (e1.name.as_str(), e1.position, e1.angle),
            ("e1", [37124, -37124], 315.0)
        );
        assert_eq!(
            e1.cross_section,
            gdsf_types::Profile::rectangle(49, 0, 2000)
        );
        assert_eq!(e1.port_type(), "electrical");
    }
}

#[test]
fn a_port_without_a_width_is_refused() {
    let bytes = with_context(&[
        "META('kfactory:ports:0:layer')=[layer:1/0]",
        "META('kfactory:ports:0:name')='o1'",
        "META('kfactory:ports:0:trans')=[trans:r0 0,0]",
    ]);
    assert!(ingest(&bytes).is_err());
}
