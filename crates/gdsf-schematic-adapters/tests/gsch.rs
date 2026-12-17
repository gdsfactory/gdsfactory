use gdsf_schematic_adapters::{from_gsch, gsch_format, Anchor, GschSchema, Resolver};
use gdsf_types::{CircuitFile, ParamValue, Terminal, Units};
use std::collections::BTreeMap;

fn convert(text: &str) -> gdsf_schematic_adapters::GschConversion {
    from_gsch(
        &gsch_format::from_str(text).unwrap(),
        GschSchema::Livewire,
        None,
        Units::default(),
    )
    .unwrap()
}

fn reopened(file: &CircuitFile) {
    assert_eq!(&CircuitFile::parse(&file.to_json().unwrap()).unwrap(), file);
}

#[test]
fn v2_livewire_ids_with_colons_and_route_connectivity_survive() {
    let imported = convert(include_str!(
        "../../gdsf-gsch/tests/fixtures/livewire_two_straights.gsch"
    ));
    assert_eq!(imported.circuit.instances.len(), 2);
    assert_eq!(imported.circuit.nets.len(), 1);
    assert_eq!(
        imported.circuit.nets[0].terminals,
        vec![
            Terminal::Port {
                instance: "uuid-A:M1".into(),
                port: "o2".into()
            },
            Terminal::Port {
                instance: "uuid-B:M2".into(),
                port: "o1".into()
            },
        ]
    );
    assert_eq!(
        imported.circuit.instances[1].layout.unwrap().origin,
        [30000, 0]
    );
    assert_eq!(
        imported.circuit.instances[0].params["length"],
        ParamValue::Int(20)
    );
    assert!(imported
        .report
        .unsupported
        .contains("poly_1.route_geometry"));
    reopened(&imported.circuit);
}

struct Pdk;
impl Resolver for Pdk {
    fn resolve(&self, component: &str) -> Option<String> {
        match component {
            "gf.components.straight" => Some("my_pdk.straight".into()),
            "child.gsch" => Some("circuits.child".into()),
            _ => None,
        }
    }
    fn anchors(&self, _: &str, _: &BTreeMap<String, ParamValue>) -> Option<Vec<Anchor>> {
        Some(vec![Anchor {
            port: "o1".into(),
            at: [0.0, 0.0],
            angle: 180.0,
            cross_section: Some(gdsf_types::PortBinding::rectangle(2, 0, 450)),
        }])
    }
}

#[test]
fn v2_attached_ports_preserve_interface_and_inherit_cross_section() {
    let doc = gsch_format::from_str(include_str!(
        "../../gdsf-gsch/tests/fixtures/livewire_port_markers.gsch"
    ))
    .unwrap();
    let imported = from_gsch(&doc, GschSchema::Livewire, Some(&Pdk), Units::default()).unwrap();
    assert_eq!(imported.circuit.instances[0].definition, "my_pdk.straight");
    assert!(imported.report.unknown_components.is_empty());
    assert_eq!(imported.circuit.nets.len(), 2);
    assert_eq!(imported.circuit.nets[0].name, "net_in");
    assert!(imported.circuit.nets[0]
        .terminals
        .contains(&Terminal::Interface("in".into())));
    assert_eq!(
        imported.circuit.interface[0].cross_section,
        gdsf_types::PortBinding::rectangle(2, 0, 450)
    );
    assert!(imported.report.unsupported.contains("out.cross_section"));
    reopened(&imported.circuit);
}

#[test]
fn mosaic_schema_selection_keeps_hierarchy_references_separate() {
    let doc = gsch_format::from_str(
        r#"{
        "top:X1":{"type":"ckt","name":"child1","model":"child.gsch","nets":{"a":"signal"}},
        "top:P1":{"type":"port","name":"input","nets":{"P":"signal"}},
        "child:R1":{"type":"resistor","name":"r","nets":{"a":"signal"}},
        "models:foo":{"type":"custom","props":{"expression":"x"}}
    }"#,
    )
    .unwrap();
    let imported = from_gsch(
        &doc,
        GschSchema::Mosaic("top"),
        Some(&Pdk),
        Units::default(),
    )
    .unwrap();
    assert_eq!(imported.circuit.instances.len(), 1);
    assert_eq!(imported.circuit.instances[0].definition, "circuits.child");
    assert_eq!(imported.circuit.nets[0].terminals.len(), 2);
    assert!(imported.report.unsupported.contains("models:foo"));
    let child = from_gsch(&doc, GschSchema::Mosaic("child"), None, Units::default()).unwrap();
    assert_eq!(child.circuit.instances[0].name, "r");
    assert!(from_gsch(&doc, GschSchema::Mosaic("missing"), None, Units::default()).is_err());
    reopened(&imported.circuit);
    reopened(&child.circuit);
}

#[test]
fn inline_nets_explicit_nets_aliases_and_attachments_merge_transitively() {
    let imported = convert(
        r#"{
        "a":{"type":"custom","_id":"alias-a","name":"A","nets":{"p":"signal"}},
        "b":{"type":"custom","name":"B"},
        "c":{"type":"custom","name":"C"},
        "n":{"type":"net","name":"other","ports":[{"component_id":"B","port_name":"p"},{"component_id":"C","port_name":"p"}]},
        "r":{"type":"polyline","terminals":{"start":["alias-a","p"],"finish":{"instance":"b","port":"p"}}}
    }"#,
    );
    assert_eq!(imported.circuit.nets.len(), 1);
    assert_eq!(imported.circuit.nets[0].name, "signal");
    assert_eq!(imported.circuit.nets[0].terminals.len(), 3);
    assert!(imported.report.merged_net_names.contains("other"));
    reopened(&imported.circuit);
}

#[test]
fn unsupported_geometry_and_dangling_references_are_reported() {
    let imported = convert(
        r#"{
        "a":{"type":"future-pdk","model":"unknown.factory"},
        "wire":{"type":"wire","rx":2,"ry":0},
        "via":{"type":"via"},
        "taper":{"type":"taper"},
        "r":{"type":"polyline","terminals":{"start":["a","p"],"finish":["missing","p"]}}
    }"#,
    );
    assert_eq!(imported.circuit.instances[0].definition, "unknown.factory");
    assert!(imported
        .report
        .unknown_components
        .contains("unknown.factory"));
    for key in ["wire", "via", "taper", "r.route_geometry"] {
        assert!(imported.report.unsupported.contains(key));
    }
    assert!(imported.report.invalid_references.contains("missing,p"));
    assert!(imported.circuit.nets.is_empty());
    reopened(&imported.circuit);
}

#[test]
fn v2_bbox_centre_rotation_and_reflection_convert_to_layout_origin() {
    let imported = convert(
        r#"{"a":{"type":"straight","x":2,"y":3,
        "irl_x":100,"irl_y":200,"irl_orientation":90,"irl_flip":true,
        "bbox_xmin":0,"bbox_ymin":2,"bbox_width":20,"bbox_height":4}}"#,
    );
    let instance = &imported.circuit.instances[0];
    let placement = instance.layout.unwrap();
    assert_eq!(placement.origin, [104000, -190000]);
    assert_eq!(placement.strans.unwrap().angle, 270.0);
    assert!(placement.strans.unwrap().reflection);
    assert_eq!(
        instance
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .unwrap()
            .origin,
        [120, 180]
    );
    reopened(&imported.circuit);
}

#[test]
fn mosaic_transform_nested_params_notes_and_arrays_roundtrip() {
    let imported = convert(
        r#"{
        "a":{"type":"custom","x":1,"y":-2,"transform":[0,1,1,0,0,0],
            "array":{"columns":2,"rows":3,"column_pitch":30,"row_pitch":40},
            "props":{"options":{"a":[1,true,null]},"width":0.45}},
        "text":{"type":"text","x":2,"y":3,"text":"hello"}
    }"#,
    );
    let instance = &imported.circuit.instances[0];
    assert_eq!(instance.array.columns, 2);
    assert_eq!(instance.array.rows, 3);
    let placement = instance.schematic.as_ref().unwrap().placement.unwrap();
    assert_eq!(placement.strans.unwrap().angle, 90.0);
    assert!(placement.strans.unwrap().reflection);
    assert!(instance.layout.is_none());
    assert_eq!(imported.circuit.schematic.notes[0].text, "hello");
    reopened(&imported.circuit);
}

#[test]
fn ambiguous_aliases_and_names_do_not_silently_rewire() {
    for text in [
        r#"{"a":{"type":"custom","name":"same"},"b":{"type":"custom","name":"same"}}"#,
        r#"{"a":{"type":"custom","id":"b"},"b":{"type":"custom"}}"#,
        r#"{"a":{"type":"port","name":"same"},"b":{"type":"port","name":"same"}}"#,
    ] {
        assert!(from_gsch(
            &gsch_format::from_str(text).unwrap(),
            GschSchema::Livewire,
            None,
            Units::default()
        )
        .is_err());
    }
}

#[test]
fn conversion_is_deterministic_and_leaves_document_unchanged() {
    let doc = gsch_format::from_str(include_str!(
        "../../gdsf-gsch/tests/fixtures/livewire_port_markers.gsch"
    ))
    .unwrap();
    let original = doc.clone();
    let first = from_gsch(&doc, GschSchema::Livewire, None, Units::default()).unwrap();
    for _ in 0..10 {
        let second = from_gsch(&doc, GschSchema::Livewire, None, Units::default()).unwrap();
        assert_eq!(first.circuit, second.circuit);
        assert_eq!(first.report, second.report);
    }
    assert_eq!(doc, original);
}

#[test]
fn unsupported_transforms_and_overflow_are_reported_without_saturating() {
    let imported = convert(
        r#"{
        "a":{"type":"custom","transform":[2,0,0,1,0,0]},
        "b":{"type":"custom","x":1e20,"irl_x":1e20,"irl_y":0}
    }"#,
    );
    for key in ["a.schematic_placement", "b.schematic_placement"] {
        assert!(imported.report.unsupported.contains(key));
    }
    assert!(imported.report.unplaced.contains("b"));
    reopened(&imported.circuit);
}

#[test]
fn legacy_array_port_suffixes_address_native_elements() {
    let imported = convert(
        r#"{
        "a":{"type":"custom","array":{"columns":3,"rows":2},"nets":{"o1_2_3":"edge","o2":"first"}},
        "b":{"type":"custom","nets":{"p":"edge"}}
    }"#,
    );
    assert!(imported
        .circuit
        .nets
        .iter()
        .any(|net| net.terminals.contains(&Terminal::Port {
            instance: "a<2.1>".into(),
            port: "o1".into()
        })));
    assert!(imported
        .circuit
        .nets
        .iter()
        .any(|net| net.terminals.contains(&Terminal::Port {
            instance: "a<0.0>".into(),
            port: "o2".into()
        })));
    reopened(&imported.circuit);
}

#[test]
fn net_order_and_merge_names_do_not_depend_on_hashmap_iteration() {
    let text = r#"{
        "a":{"type":"custom","nets":{"q":"second","p":"first"}},
        "b":{"type":"custom","nets":{"p":"third","q":"second"}},
        "port":{"type":"port","nets":{"P":"first","Q":"third"}}
    }"#;
    let first = convert(text);
    for _ in 0..30 {
        let second = convert(text);
        assert_eq!(first.circuit, second.circuit);
        assert_eq!(first.report, second.report);
    }
    reopened(&first.circuit);
}

#[test]
fn equivalent_array_port_aliases_are_deduplicated() {
    let imported =
        convert(r#"{"a":{"type":"custom","array":{"columns":2},"nets":{"p":"n","p_1_1":"n"}}}"#);
    assert_eq!(imported.circuit.nets[0].terminals.len(), 1);
    reopened(&imported.circuit);
}

#[test]
fn layout_units_do_not_change_schematic_spacing() {
    let doc = gsch_format::from_str(r#"{"a":{"type":"custom","x":2,"y":3,"irl_x":4,"irl_y":5}}"#)
        .unwrap();
    let units = Units {
        db_in_meters: 1e-8,
        db_in_user: 0.01,
    };
    let imported = from_gsch(&doc, GschSchema::Livewire, None, units).unwrap();
    let default_units = from_gsch(&doc, GschSchema::Livewire, None, Units::default()).unwrap();
    assert_eq!(
        imported.circuit.instances[0].schematic,
        default_units.circuit.instances[0].schematic
    );
    let instance = &imported.circuit.instances[0];
    assert_eq!(instance.layout.unwrap().origin, [400, -500]);
    assert_eq!(
        instance
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .unwrap()
            .origin,
        [120, 180]
    );
    reopened(&imported.circuit);
    assert!(from_gsch(
        &doc,
        GschSchema::Livewire,
        None,
        Units {
            db_in_meters: 0.0,
            db_in_user: 0.0
        }
    )
    .is_err());
}

#[test]
fn v2_mosaic_fixture_imports_components_and_reports_geometric_wires() {
    let doc = gsch_format::from_str(include_str!(
        "../../gdsf-gsch/tests/fixtures/mosaic_lowpass.gsch"
    ))
    .unwrap();
    let imported = from_gsch(&doc, GschSchema::Mosaic("lpf"), None, Units::default()).unwrap();
    assert_eq!(imported.circuit.instances.len(), 3);
    let placement = |name: &str| {
        imported
            .circuit
            .instance(name)
            .unwrap()
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .unwrap()
    };
    let c1 = placement("C1");
    assert_eq!(c1.origin, [240, 300]);
    let c1_strans = c1.strans.unwrap();
    assert_eq!((c1_strans.angle, c1_strans.reflection), (90.0, false));
    let rl_strans = placement("RL").strans.unwrap();
    assert_eq!((rl_strans.angle, rl_strans.reflection), (180.0, true));
    assert!(imported.report.unsupported.contains("lpf:N1"));
    assert!(imported.report.unsupported.contains("lpf:N2"));
    assert!(imported.circuit.nets.is_empty());
    reopened(&imported.circuit);
}

#[test]
fn native_name_and_array_conflicts_are_rejected_before_returning_a_circuit() {
    for (text, expected) in [
        (
            r#"{"p":{"type":"port","name":"data[1:0]"},"q":{"type":"port","name":"data[0]"}}"#,
            "overlaps wire",
        ),
        (
            r#"{"a":{"type":"custom","name":"inv[1:0]","array":{"columns":2}}}"#,
            "cannot also be an array",
        ),
        (
            r#"{"a":{"type":"custom","name":"inv[1:0]"},"b":{"type":"custom","name":"inv[0]"}}"#,
            "overlaps instance",
        ),
    ] {
        let error = from_gsch(
            &gsch_format::from_str(text).unwrap(),
            GschSchema::Livewire,
            None,
            Units::default(),
        )
        .unwrap_err();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn disjoint_native_bus_names_remain_importable() {
    let imported = convert(
        r#"{"p":{"type":"port","name":"data[1:0]"},"q":{"type":"port","name":"data[3:2]"},"a":{"type":"custom","name":"inv[1:0]"}}"#,
    );
    assert_eq!(imported.circuit.interface.len(), 2);
    assert_eq!(imported.circuit.instances[0].name, "inv[1:0]");
    reopened(&imported.circuit);
}

#[test]
fn repeated_legacy_ground_markers_join_native_ground_without_interface_ports() {
    let imported = convert(
        r#"{
            "a":{"type":"custom","nets":{"n":"left"}},
            "b":{"type":"custom","nets":{"n":"right"}},
            "g1":{"type":"port","variant":"ground","name":"GND","nets":{"P":"left"}},
            "g2":{"type":"port","variant":"ground","name":"GND","nets":{"P":"right"}},
            "r":{"type":"polyline","terminals":{"start":["GND","P"],"finish":["b","p"]}}
        }"#,
    );
    assert!(imported.circuit.interface.is_empty());
    assert_eq!(imported.circuit.nets.len(), 1);
    let terminals = &imported.circuit.nets[0].terminals;
    assert_eq!(terminals.len(), 4);
    assert_eq!(
        terminals.iter().filter(|t| **t == Terminal::Ground).count(),
        1
    );
    assert!(terminals.contains(&Terminal::Port {
        instance: "a".into(),
        port: "n".into()
    }));
    assert!(terminals.contains(&Terminal::Port {
        instance: "b".into(),
        port: "n".into()
    }));
    for key in ["g1.ground_presentation", "g2.ground_presentation"] {
        assert!(imported.report.unsupported.contains(key));
    }
    reopened(&imported.circuit);
}

#[test]
fn structural_groups_are_reported_without_instances_or_connectivity() {
    let imported = convert(
        r#"{
        "a":{"type":"custom","model":"pdk.a","nets":{"p":"left"}},
        "b":{"type":"custom","model":"pdk.b","nets":{"p":"right"}},
        "g":{"type":"group","name":"a","members":["a","b"],"nets":{"p":"left","q":"right"}}
    }"#,
    );
    assert_eq!(imported.circuit.instances.len(), 2);
    assert_eq!(imported.circuit.nets.len(), 2);
    assert!(imported.report.unsupported.contains("g"));
    assert!(!imported.report.unknown_components.contains("group"));
    reopened(&imported.circuit);
}

#[test]
fn attached_ports_prefer_realized_cross_sections_over_schematic_anchors() {
    struct RealizedPdk;
    impl Resolver for RealizedPdk {
        fn resolve(&self, _: &str) -> Option<String> {
            Some("pdk.straight".into())
        }
        fn anchors(&self, _: &str, _: &BTreeMap<String, ParamValue>) -> Option<Vec<Anchor>> {
            Some(vec![Anchor {
                port: "o1".into(),
                at: [0., 0.],
                angle: 180.,
                cross_section: None,
            }])
        }
        fn realized(&self, _: &str, _: &BTreeMap<String, ParamValue>) -> Option<Vec<Anchor>> {
            Some(vec![Anchor {
                port: "o1".into(),
                at: [0., 0.],
                angle: 180.,
                cross_section: Some(gdsf_types::PortBinding::rectangle(31, 0, 900)),
            }])
        }
    }
    let doc = gsch_format::from_str(
        r#"{
        "a":{"type":"straight","model":"pdk.straight"},
        "p":{"type":"port","name":"in","attached_port":{"component_id":"a","port_name":"o1"}}
    }"#,
    )
    .unwrap();
    let imported = from_gsch(
        &doc,
        GschSchema::Livewire,
        Some(&RealizedPdk),
        Units::default(),
    )
    .unwrap();
    assert_eq!(
        imported.circuit.interface[0].cross_section,
        gdsf_types::PortBinding::rectangle(31, 0, 900)
    );
    assert!(!imported.report.unsupported.contains("p.cross_section"));
    reopened(&imported.circuit);
}
