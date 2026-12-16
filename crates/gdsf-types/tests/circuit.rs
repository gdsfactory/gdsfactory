//! Circuit files: the marker that makes a file one, and telling a circuit that
//! does not parse from a JSON file that is not a circuit at all.

use gdsf_types::{CircuitFile, ModuleNet, NetGraph, Terminal};

#[test]
fn a_marker_is_what_makes_a_file_a_circuit() {
    assert!(CircuitFile::is_circuit(
        r#"{ "gdsf": "circuit", "schema_version": 1 }"#
    ));
    assert!(!CircuitFile::is_circuit(r#"{ "gdsf": "something" }"#));
    assert!(!CircuitFile::is_circuit(r#"{ "hello": 1 }"#));
}

#[test]
fn a_net_without_wires_is_a_valid_circuit() {
    // Connectivity lives in the netlist; the schematic facet's graph is
    // presentation and may be absent.
    let mut file: CircuitFile = serde_json::from_str(
        r#"{
        "gdsf":"circuit", "schema_version": 1, "instances":[
            {"name":"a","definition":"test.straight"},
            {"name":"b","definition":"test.straight"}
        ]
    }"#,
    )
    .unwrap();
    file.nets.push(ModuleNet {
        name: "n".into(),
        terminals: vec![
            Terminal::Port {
                instance: "a".into(),
                port: "o2".into(),
            },
            Terminal::Port {
                instance: "b".into(),
                port: "o1".into(),
            },
        ],
    });
    let text = file.to_json().unwrap();
    assert!(CircuitFile::parse(&text).is_ok(), "an unwired net parses");

    // A graph must still name a real net.
    file.schematic
        .networks
        .insert("ghost".into(), NetGraph::default());
    let text = file.to_json().unwrap();
    assert!(
        CircuitFile::parse(&text).is_err(),
        "a graph needs a real net"
    );
}

#[test]
fn a_broken_circuit_still_declares_itself() {
    // The case `declares_circuit` exists for: a circuit caught mid-save cannot
    // be parsed, so the marker is the only thing that says the file is ours.
    let half_written = r#"{ "gdsf": "circuit", "schema_version": 1, "instances": ["#;
    assert!(!CircuitFile::is_circuit(half_written));
    assert!(CircuitFile::declares_circuit(half_written));

    // A file that is not ours is not claimed, broken or not.
    assert!(!CircuitFile::declares_circuit(r#"{ "hello": 1 }"#));
    assert!(!CircuitFile::declares_circuit(r#"{ "hello": 1, "#));
    assert!(!CircuitFile::declares_circuit(
        r#"{ "gdsf": "other", "x": ["#
    ));
    assert!(!CircuitFile::declares_circuit(""));
    assert!(!CircuitFile::declares_circuit("[1, 2, 3]"));
}

#[test]
fn text_positions_survive_file_and_module_round_trips() {
    use gdsf_types::{definition_id, ModuleBuilder, Params};
    let mut module = ModuleBuilder::new("test")
        .place("R1", definition_id("test.resistor"), Params::new())
        .build();
    module.set_text_offset("component", "R1", "name", false, Some([125.5, -42.0]));
    let saved = CircuitFile::from_module(&module, |_| Some("test.resistor".into())).unwrap();
    assert!(saved.schematic.text_offsets.is_empty());
    let json = serde_json::to_string(&saved).unwrap();
    let loaded: CircuitFile = serde_json::from_str(&json).unwrap();
    assert_eq!(
        loaded
            .to_module("test")
            .text_offset("component", "R1", "name", false),
        Some([125.5, -42.0])
    );
    assert_eq!(
        loaded.instances[0]
            .schematic
            .as_ref()
            .unwrap()
            .text_offsets
            .labels["name"],
        [125.5, -42.0]
    );
}

fn presented_circuit() -> CircuitFile {
    CircuitFile::parse(r#"{
        "gdsf":"circuit", "schema_version": 1, "symbol":"resistor",
        "interface":[{"name":"in","cross_section":{"kind":"inherit"},
            "schematic":{"placement":{"position":[10,20],"angle":90.0},"text_offset":[1.0,2.0]},
            "layout_text_offset":[3.0,4.0]}],
        "instances":[{"name":"R1","definition":"test.resistor","params":{"resistance":100},
            "layout":{"origin":[1000,2000]},"relative":{"rotation":90.0},
            "layout_text_offsets":{"labels":{"name":[5.0,6.0]}},
            "schematic":{"placement":{"origin":[100,200]},"pinned":true,"headline":"resistance",
                "text_offsets":{"labels":{"name":[7.0,8.0]},"ports":{"p1":[9.0,10.0]}}}}],
        "nets":[{"name":"n1","terminals":[{"Interface":"in"},{"Port":{"instance":"R1","port":"p1"}}]}],
        "schematic":{"notes":[{"id":"note1","text":"hello"}]},
        "layout":{"text_offsets":{"nets":{"n1":[11.0,12.0]}}}
    }"#).unwrap()
}

#[test]
fn schematic_can_be_omitted_and_read_back_without_losing_layout() {
    use gdsf_types::NoSchematic;
    let file = presented_circuit();
    let full = serde_json::to_string(&file).unwrap();
    let stripped = serde_json::to_string(&NoSchematic(&file)).unwrap();
    assert!(!stripped.contains("schematic"));
    assert!(!stripped.contains("symbol"));
    assert!(!stripped.contains("pinned"));
    assert!(!stripped.contains("headline"));
    let decoded: CircuitFile = serde_json::from_str(&stripped).unwrap();
    assert_eq!(decoded.instances[0].layout, file.instances[0].layout);
    assert_eq!(decoded.instances[0].relative, file.instances[0].relative);
    assert_eq!(decoded.instances[0].params, file.instances[0].params);
    assert_eq!(
        decoded.instances[0].layout_text_offsets,
        file.instances[0].layout_text_offsets
    );
    assert_eq!(
        decoded.interface[0].layout_text_offset,
        file.interface[0].layout_text_offset
    );
    assert_eq!(decoded.layout, file.layout);
    assert!(decoded.instances[0].schematic.is_none());
    assert!(decoded.interface[0].schematic.is_none());
    assert!(decoded.schematic.notes.is_empty());
    assert_eq!(
        serde_json::to_string(&file).unwrap(),
        full,
        "serialization does not mutate the file or leak the flag"
    );
}

#[test]
fn omission_is_nested_thread_local_and_restored_after_errors() {
    use gdsf_types::NoSchematic;
    struct ThreadProbe<'a>(&'a CircuitFile);
    impl serde::Serialize for ThreadProbe<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            std::thread::spawn(|| {
                assert!(presented_circuit().to_json().unwrap().contains("schematic"))
            })
            .join()
            .unwrap();
            serde::Serialize::serialize(self.0, serializer)
        }
    }
    let file = presented_circuit();
    let payload = (NoSchematic(&file), ThreadProbe(&file), &file);
    let stripped = serde_json::to_string(&NoSchematic(payload)).unwrap();
    assert!(
        !stripped.contains("schematic"),
        "nested wrappers preserve the enclosing flag"
    );
    assert!(file.to_json().unwrap().contains("schematic"));
    struct Failure;
    impl serde::Serialize for Failure {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("expected test failure"))
        }
    }
    assert!(serde_json::to_string(&NoSchematic(Failure)).is_err());
    assert!(file.to_json().unwrap().contains("schematic"));
}

#[test]
fn owned_presentation_survives_module_conversion_and_rename() {
    let file = presented_circuit();
    let module = file.to_module("test");
    assert_eq!(
        module.body.instances[0].headline.as_deref(),
        Some("resistance")
    );
    let mut back = CircuitFile::from_module(&module, |_| Some("test.resistor".into())).unwrap();
    assert_eq!(back.instances, file.instances);
    assert_eq!(back.interface, file.interface);
    assert_eq!(back.layout, file.layout);
    assert_eq!(back.schematic, file.schematic);
    back.instances[0].name = "R2".into();
    let renamed = back.to_module("test");
    assert!(renamed
        .instance("R2")
        .is_some_and(|instance| instance.schematic.is_some()));
    assert!(!renamed
        .instance("R1")
        .is_some_and(|instance| instance.schematic.is_some()));
    assert_eq!(
        renamed
            .instance("R2")
            .unwrap()
            .schematic_text_offsets
            .labels["name"],
        [7.0, 8.0]
    );
    assert_eq!(
        renamed.instance("R2").unwrap().layout_text_offsets.labels["name"],
        [5.0, 6.0]
    );
    back.instances.clear();
    assert!(back.to_module("test").body.instances.is_empty());
}

#[test]
fn malformed_parameters_and_provenance_are_rejected_during_deserialization() {
    for value in [
        r#"{"kind":"cell","params":{}}"#,
        r#"{"kind":"cell","definition":"test.cell","params":{},"extra":1}"#,
        r#"[{"kind":"cell","params":{}}]"#,
    ] {
        let text = format!(
            r#"{{"gdsf":"circuit", "schema_version": 1,"instances":[{{"name":"a","definition":"test.cell","params":{{"value":{value}}}}}]}}"#
        );
        assert!(
            serde_json::from_str::<CircuitFile>(&text).is_err(),
            "{text}"
        );
    }
    assert!(serde_json::from_str::<CircuitFile>(
        r#"{"gdsf":"circuit", "schema_version": 1,"derived_from":{"params":{}}}"#
    )
    .is_err());
    assert!(serde_json::from_str::<CircuitFile>(r#"{"gdsf":"circuit", "schema_version": 1,"interface":[{"name":"p","cross_section":{"kind":"cell","definition":"test.cell"}}]}"#).is_err());
}

#[test]
fn nested_parameters_are_typed_and_round_trip_through_serde() {
    use gdsf_types::{CircuitParam, ParamValue};
    let text = r#"[null,true,500,0.5,"hello",{"width":3},{"kind":"cell","definition":"test.cell","params":{"xs":{"kind":"cross_section","definition":"test.strip","params":{"width":500}}}}]"#;
    let value: CircuitParam = serde_json::from_str(text).unwrap();
    let ParamValue::Sequence(items) = &value.0 else {
        panic!("expected sequence");
    };
    assert!(matches!(items[2], ParamValue::Int(500)));
    assert!(matches!(items[3],ParamValue::Float(v) if v == 0.5));
    assert!(matches!(items[6], ParamValue::Cell(_)));
    assert_eq!(
        serde_json::from_str::<CircuitParam>(&serde_json::to_string(&value).unwrap()).unwrap(),
        value
    );
}

#[test]
fn outdated_documents_are_never_repaired_as_current() {
    for old in [
        r#"{"gdsf":"circuit"}"#,
        r#"{"gdsf":"circuit","schema_version":99,"interface":[{"cross_section":{}}]}"#,
    ] {
        assert!(CircuitFile::parse(old)
            .unwrap_err()
            .to_string()
            .contains("schema_version 1"));
        assert!(CircuitFile::parse_repairing(old).is_err());
    }
}

#[test]
fn one_profile_syntax_for_terminals_and_nested_arguments() {
    let literal = serde_json::json!({"kind":"literal","dbu_m":1e-9,"bands":[[7,0,-300,300]],"core_bands":[0],"radius_min":8000,"domain":"Optical","label":"tracks.line","simplify":[]});
    let factory = serde_json::json!({"kind":"cross_section","definition":"tracks.wrap","params":{"base":literal}});
    let file = serde_json::json!({"gdsf":"circuit","schema_version":1,
        "interface":[{"name":"a","cross_section":factory,"mirror":false,"domain":"Electrical","info":{"port_type":"test","a":[3,true]}},{"name":"b","cross_section":literal}],
        "instances":[{"name":"s","definition":"cells.straight","params":{"xs":[literal,factory]}}]});
    let doc = CircuitFile::parse(&file.to_string()).unwrap();
    let out: serde_json::Value = serde_json::from_str(&doc.to_json().unwrap()).unwrap();
    assert_eq!(out["interface"], file["interface"]);
    assert_eq!(
        out["instances"][0]["params"],
        file["instances"][0]["params"]
    );
    assert_eq!(
        doc.to_module("top").interface.ports[0].attributes.mirror,
        Some(false)
    );
    let mut invalid = file;
    invalid["interface"][1]["cross_section"]["mirror"] = true.into();
    assert!(CircuitFile::parse(&invalid.to_string()).is_err());
}

#[test]
fn inherited_ports_are_explicit() {
    let file = CircuitFile::parse(r#"{"gdsf":"circuit", "schema_version": 1,"interface":[{"name":"p","cross_section":{"kind":"inherit"}}]}"#).unwrap();
    assert_eq!(
        file.interface[0].cross_section,
        gdsf_types::PortBinding::Inherit
    );
    assert!(file.to_json().unwrap().contains(r#""kind": "inherit""#));
}

#[test]
fn the_shared_module_serializes_without_schematic_data() {
    let module = presented_circuit().to_module("test");
    let text = serde_json::to_string(&gdsf_types::NoSchematic(&module)).unwrap();
    assert!(!text.contains("schematic"));
    assert!(!text.contains("headline"));
    assert!(!text.contains("pinned"));
    #[derive(serde::Deserialize)]
    struct Presentation {
        notes: Option<Vec<gdsf_types::Note>>,
    }
    let presentation: Presentation = serde_json::from_str(&text).unwrap();
    assert!(presentation.notes.is_none());
    let decoded: gdsf_types::Module = serde_json::from_str(&text).unwrap();
    assert_eq!(
        decoded.body.instances[0].layout,
        module.body.instances[0].layout
    );
    assert_eq!(decoded.layout, module.layout);
    assert_eq!(
        decoded.interface.ports[0].layout_text_offset,
        module.interface.ports[0].layout_text_offset
    );
    assert!(decoded.body.instances[0].schematic.is_none());
    assert!(decoded.body.instances[0].schematic_text_offsets.is_empty());
}

#[test]
fn reference_fields_reject_kinds_they_do_not_represent() {
    for kind in ["cell", "materializer"] {
        let text = format!(
            r#"{{"gdsf":"circuit", "schema_version": 1,"interface":[{{"name":"p","cross_section":{{"kind":"{kind}","definition":"test.strip"}}}}]}}"#
        );
        assert!(CircuitFile::parse(&text).is_err());
    }
    for kind in ["cell", "cross_section"] {
        let text = format!(
            r#"{{"gdsf":"circuit", "schema_version": 1,"layout":{{"networks":{{"n":{{"junctions":{{}},"edges":[],"materializer":{{"kind":"{kind}","definition":"test.route"}}}}}}}}}}"#
        );
        assert!(CircuitFile::parse(&text).is_err());
    }
}

#[test]
fn dictionary_discriminators_round_trip_without_becoming_references() {
    use gdsf_types::{CircuitParam, ParamValue};
    for entries in [
        std::collections::BTreeMap::from([("kind".into(), ParamValue::Str("custom".into()))]),
        std::collections::BTreeMap::from([
            ("kind".into(), ParamValue::Str("cell".into())),
            ("definition".into(), ParamValue::Str("test.cell".into())),
            ("params".into(), ParamValue::Map(Default::default())),
        ]),
        std::collections::BTreeMap::from([
            ("kind".into(), ParamValue::Str("map".into())),
            ("entries".into(), ParamValue::Map(Default::default())),
        ]),
    ] {
        let value = CircuitParam(ParamValue::Sequence(vec![ParamValue::Map(entries)]));
        let text = serde_json::to_string(&value).unwrap();
        assert_eq!(serde_json::from_str::<CircuitParam>(&text).unwrap(), value);
    }
}
