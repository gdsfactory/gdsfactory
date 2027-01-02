//! Adapter behaviour.
//!

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use gdsf_schematic_adapters::{
    from_dschematic, from_picyml, kfnetlist, to_pic_yml, Anchor, Resolver,
};
use gdsf_types::{Terminal, Units};

/// A resolver with two facing ports on the x axis.
struct Fixture;

impl Resolver for Fixture {
    fn resolve(&self, component: &str) -> Option<String> {
        if component == "mystery" {
            None
        } else {
            Some(format!("demo.{component}.{component}"))
        }
    }

    fn anchors(
        &self,
        _definition: &str,
        _params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        Some(vec![
            Anchor {
                port: "o1".to_owned(),
                at: [0.0, 0.0],
                angle: 180.0,
                cross_section: None,
            },
            Anchor {
                port: "o2".to_owned(),
                at: [1000.0, 0.0],
                angle: 0.0,
                cross_section: None,
            },
        ])
    }

    fn realized(
        &self,
        definition: &str,
        params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        self.anchors(definition, params)
    }
}

/// A resolver with schematic anchors but no realization.
struct SchematicOnly;

impl Resolver for SchematicOnly {
    fn resolve(&self, component: &str) -> Option<String> {
        Some(format!("demo.{component}.{component}"))
    }

    fn anchors(
        &self,
        _definition: &str,
        _params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        Some(vec![
            Anchor {
                port: "o1".to_owned(),
                at: [0.0, 0.0],
                angle: 180.0,
                cross_section: None,
            },
            Anchor {
                port: "o2".to_owned(),
                at: [1000.0, 0.0],
                angle: 0.0,
                cross_section: None,
            },
        ])
    }
}

/// A resolver whose moving port cannot meet the anchor in a quarter turn.
struct Skewed;

impl Resolver for Skewed {
    fn resolve(&self, component: &str) -> Option<String> {
        Some(format!("demo.{component}.{component}"))
    }

    fn anchors(
        &self,
        _definition: &str,
        _params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        Some(vec![
            Anchor {
                port: "o1".to_owned(),
                at: [0.0, 0.0],
                angle: 180.0,
                cross_section: None,
            },
            Anchor {
                port: "o2".to_owned(),
                at: [1000.0, 0.0],
                angle: 30.0,
                cross_section: None,
            },
        ])
    }

    fn realized(
        &self,
        definition: &str,
        params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        self.anchors(definition, params)
    }
}

fn picyml(text: &str) -> gdsf_picyml::Netlist {
    serde_yaml::from_str(text).expect("a netlist")
}

fn has_port(net: &gdsf_types::ModuleNet, instance: &str, port: &str) -> bool {
    net.terminals.iter().any(|terminal| {
        matches!(terminal, Terminal::Port { instance: i, port: p } if i == instance && p == port)
    })
}

#[test]
fn a_connection_derives_both_facets() {
    let netlist = picyml(
        r"
instances:
  a:
    component: straight
  b:
    component: straight
connections:
  a,o2: b,o1
ports:
  o1: a,o1
",
    );
    let conversion = from_picyml(&netlist, Some(&Fixture), Units::default());
    // Importing carries the netlist and placements, not wires.
    conversion
        .circuit
        .validate_wiring()
        .expect("an unwired import is valid");
    assert!(conversion.circuit.schematic.networks.is_empty());
    let circuit = &conversion.circuit;

    assert_eq!(circuit.instances.len(), 2);
    assert!(circuit
        .instances
        .iter()
        .all(|instance| instance.definition.starts_with("demo.")));

    // `b` anchors at the origin; `a` is moved onto it, overriding nothing.
    assert_eq!(
        circuit
            .instance("b")
            .unwrap()
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .as_ref()
            .unwrap()
            .origin,
        [0, 0]
    );
    // Schematic attaches with a gap; layout abuts.
    assert_eq!(
        circuit
            .instance("a")
            .unwrap()
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .as_ref()
            .unwrap()
            .origin,
        [-1020, 0]
    );
    assert_eq!(
        circuit
            .instance("a")
            .unwrap()
            .layout
            .as_ref()
            .unwrap()
            .origin,
        [-1000, 0]
    );

    // The connection is a net.
    assert!(circuit
        .nets
        .iter()
        .any(|net| has_port(net, "a", "o2") && has_port(net, "b", "o1")));
    // The exposed port is an interface terminal on a net with its instance port.
    assert!(circuit.nets.iter().any(|net| {
        net.terminals
            .iter()
            .any(|terminal| matches!(terminal, Terminal::Interface(name) if name == "o1"))
            && has_port(net, "a", "o1")
    }));
}

#[test]
fn layout_needs_a_realization() {
    // The schematic anchors place the schematic facet; without a realization the
    // layout stays unplaced.
    let netlist = picyml(
        "instances:\n  a: {component: straight}\n  b: {component: straight}\nconnections:\n  a,o2: b,o1\n",
    );
    let conversion = from_picyml(&netlist, Some(&SchematicOnly), Units::default());
    assert!(conversion
        .circuit
        .instance("a")
        .is_some_and(|i| i.schematic.as_ref().is_some_and(|s| s.placement.is_some())));
    assert!(!conversion
        .circuit
        .instance("a")
        .is_some_and(|i| i.layout.is_some()));
    assert!(conversion.report.unplaced.contains("a"));
}

#[test]
fn an_island_whose_links_all_move_one_end_is_rooted() {
    // Both links move one end, so neither instance is a root by the connection
    // rule. One end is rooted at the origin and the other attaches to it.
    let netlist = picyml(
        "instances:\n  a: {component: straight}\n  b: {component: straight}\nconnections:\n  a,o2: b,o1\n  b,o2: a,o1\n",
    );
    let conversion = from_picyml(&netlist, Some(&Fixture), Units::default());
    let circuit = &conversion.circuit;
    assert!(conversion.report.unplaced.is_empty());
    for name in ["a", "b"] {
        assert!(circuit
            .instance(name)
            .is_some_and(|i| i.schematic.as_ref().is_some_and(|s| s.placement.is_some())));
        assert!(circuit.instance(name).is_some_and(|i| i.layout.is_some()));
    }
    assert_eq!(
        circuit
            .instance("b")
            .unwrap()
            .layout
            .as_ref()
            .unwrap()
            .origin,
        [0, 0]
    );
}

#[test]
fn an_unattachable_instance_with_anchors_sits_at_the_origin() {
    // The ports cannot meet in a quarter turn, so the connection cannot place
    // `a`. With a realization available, its reserved port positions come from
    // the origin, as gdsfactory leaves an unplaced reference.
    let netlist = picyml(
        "instances:\n  a: {component: straight}\n  b: {component: straight}\nconnections:\n  a,o2: b,o1\n",
    );
    let conversion = from_picyml(&netlist, Some(&Skewed), Units::default());
    let circuit = &conversion.circuit;
    assert!(conversion.report.unplaced.contains("a"));
    assert_eq!(
        circuit
            .instance("a")
            .unwrap()
            .layout
            .as_ref()
            .unwrap()
            .origin,
        [0, 0]
    );
    assert_eq!(
        circuit
            .instance("a")
            .unwrap()
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .as_ref()
            .unwrap()
            .origin,
        [0, 0]
    );
}

#[test]
fn instance_settings_become_params() {
    // gdsfactory keeps settings on the instance and on a nested component spec;
    // both must reach the circuit's parameters.
    let netlist =
        picyml("instances:\n  a:\n    component: straight\n    settings:\n      length: 2.5\n");
    let conversion = from_picyml(&netlist, None, Units::default());
    assert_eq!(
        conversion.circuit.instances[0]
            .params
            .get("length")
            .and_then(|v| match v {
                gdsf_types::ParamValue::Float(v) => Some(*v),
                gdsf_types::ParamValue::Int(v) => Some(*v as f64),
                _ => None,
            }),
        Some(2.5)
    );
    // The realization helper carries the same parameters.
    let realizations = gdsf_schematic_adapters::picyml_realizations(&netlist, &Fixture);
    assert_eq!(realizations.len(), 1);
    assert_eq!(realizations[0].0, "demo.straight.straight");
    assert_eq!(
        realizations[0]
            .1
            .get("length")
            .and_then(gdsf_types::ParamValue::as_f64),
        Some(2.5)
    );
}

#[test]
fn a_hub_joins_into_one_net() {
    // Two connections that share `a,o2` are one three-terminal net.
    let netlist = picyml(
        "instances:\n  a: {component: straight}\n  b: {component: straight}\n  c: {component: straight}\nconnections:\n  a,o2: b,o1\nnets:\n  - p1: a,o2\n    p2: c,o1\n",
    );
    let conversion = from_picyml(&netlist, None, Units::default());
    assert!(conversion
        .circuit
        .nets
        .iter()
        .any(|net| net.terminals.len() == 3));
}

#[test]
fn exclusions_are_reported_not_dropped() {
    let netlist = picyml(
        r"
instances:
  a:
    component: mystery
  b:
    component: straight
    array:
      columns: 2
      column_pitch: 10
placements:
  a:
    xmin: b,east
",
    );
    let conversion = from_picyml(&netlist, Some(&Fixture), Units::default());
    assert!(conversion.report.unknown_components.contains("mystery"));
    assert_eq!(conversion.report.arrays.len(), 1);
    assert!(conversion.report.relative_placements.contains("a"));
    // The unknown component is kept as a dangling reference, not an error.
    assert_eq!(conversion.circuit.instances[0].definition, "mystery");
}

#[test]
fn without_a_resolver_the_lowering_is_store_free() {
    let netlist = picyml(
        r"
instances:
  a:
    component: straight
connections:
  a,o2: b,o1
",
    );
    let conversion = from_picyml(&netlist, None, Units::default());
    assert_eq!(conversion.circuit.instances[0].definition, "straight");
    // No anchors: the layout stays unplaced, and nothing is reported as unknown.
    assert!(conversion.report.unknown_components.is_empty());
    assert!(conversion.report.unplaced.contains("a"));
}

#[test]
fn lowers_a_dschematic() {
    let document = r"
instances:
  a: {component: straight}
  b: {component: straight}
placements:
  a: {x: 0, y: 0}
  b: {x: 10, y: 0}
nets:
  - net:
      - {instance: a, port: o2}
      - {instance: b, port: o1}
ports:
  o1: {instance: a, port: o1}
";
    let schematic: gdsf_dschematic::Schematic =
        serde_yaml::from_str(document).expect("a schematic");
    let conversion = from_dschematic(&schematic, Some(&Fixture), Units::default());

    assert_eq!(conversion.circuit.instances.len(), 2);
    // Explicit placements are microns and seed both facets.
    assert_eq!(
        conversion
            .circuit
            .instance("b")
            .unwrap()
            .layout
            .as_ref()
            .unwrap()
            .origin,
        [10_000, 0]
    );
    assert_eq!(
        conversion
            .circuit
            .instance("b")
            .unwrap()
            .schematic
            .as_ref()
            .unwrap()
            .placement
            .as_ref()
            .unwrap()
            .origin,
        [10_000, 0]
    );
    // The connection plus the exposed port.
    assert_eq!(conversion.circuit.nets.len(), 2);
}

#[test]
fn the_kfactory_fixtures_lower() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gdsf-dschematic/tests/fixtures");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("the fixture folder")
        .map(|entry| entry.expect("a readable entry").path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("dsch"))
        .collect();
    files.sort();
    let mut lowered = 0usize;
    for path in files {
        let text = fs::read_to_string(&path).expect("a readable fixture");
        let schematic: gdsf_dschematic::Schematic =
            serde_yaml::from_str(&text).expect("a kfactory schematic");
        let conversion = from_dschematic(&schematic, Some(&Fixture), Units::default());
        gdsf_types::CircuitFile::parse(&conversion.circuit.to_json().unwrap())
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert!(
            !conversion.circuit.instances.is_empty(),
            "{}: no instances",
            path.display()
        );
        lowered += 1;
    }
    assert_eq!(lowered, 37);
}

/// The corpus lowers without panicking.
#[test]
fn the_corpus_lowers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/circuits");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("the circuit corpus fixture")
        .map(|entry| entry.expect("a readable entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".pic.yml"))
        })
        .collect();
    files.sort();

    let mut lowered = 0usize;
    for path in files {
        let text = fs::read_to_string(&path).expect("a readable document");
        if text.contains("{%") || text.contains("{{") {
            continue;
        }
        let Ok(netlist) = serde_yaml::from_str::<gdsf_picyml::Netlist>(&text) else {
            continue; // the genuinely malformed document
        };
        let conversion = from_picyml(&netlist, Some(&Fixture), Units::default());
        gdsf_types::CircuitFile::parse(&conversion.circuit.to_json().unwrap())
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        // Every non-empty document keeps its instances under a resolved or
        // written definition.
        assert!(conversion
            .circuit
            .instances
            .iter()
            .all(|instance| !instance.definition.is_empty()));
        if !conversion.circuit.instances.is_empty() {
            lowered += 1;
        }
    }
    assert!(lowered >= 45, "lowered only {lowered}");
}

/// A resolver that keeps a component name as written, so a qualified export
/// round-trips without re-prefixing, with two facing anchors.
struct Identity;

impl Resolver for Identity {
    fn resolve(&self, component: &str) -> Option<String> {
        Some(component.to_owned())
    }

    fn anchors(
        &self,
        _definition: &str,
        _params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        Some(vec![
            Anchor {
                port: "o1".to_owned(),
                at: [0.0, 0.0],
                angle: 180.0,
                cross_section: None,
            },
            Anchor {
                port: "o2".to_owned(),
                at: [1000.0, 0.0],
                angle: 0.0,
                cross_section: None,
            },
        ])
    }

    fn realized(
        &self,
        definition: &str,
        params: &BTreeMap<String, gdsf_types::ParamValue>,
    ) -> Option<Vec<Anchor>> {
        self.anchors(definition, params)
    }
}

fn instance_keys(circuit: &gdsf_types::CircuitFile) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = circuit
        .instances
        .iter()
        .map(|instance| (instance.name.clone(), instance.definition.clone()))
        .collect();
    out.sort();
    out
}

fn net_keys(circuit: &gdsf_types::CircuitFile) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = circuit
        .nets
        .iter()
        .map(|net| {
            let mut terminals: Vec<String> = net
                .terminals
                .iter()
                .map(|terminal| match terminal {
                    Terminal::Port { instance, port } => format!("{instance}.{port}"),
                    Terminal::Interface(name) => format!("iface:{name}"),
                    Terminal::Open => "open".to_owned(),
                    Terminal::Ground => "ground".to_owned(),
                    Terminal::Global(name) => format!("global:{name}"),
                    Terminal::Tap { bus, slice } => format!("tap:{bus}[{slice}]"),
                })
                .collect();
            terminals.sort();
            terminals
        })
        .collect();
    out.sort();
    out
}

/// A circuit exports to a flat `.pic.yml` and a kfnetlist, and the `.pic.yml`
/// lowers back to the same logical part.
///
#[test]
fn a_circuit_exports_to_pic_yml_and_kfnetlist() {
    let netlist = picyml(
        r"
instances:
  a:
    component: demo.straight.straight
    settings:
      length: 10
  b:
    component: demo.bend_euler.bend_euler
placements:
  a:
    x: 5
    y: 6
    rotation: 90
connections:
  b,o1: a,o2
ports:
  o1: a,o1
",
    );
    let source = from_picyml(&netlist, Some(&Identity), Units::default()).circuit;

    // `.pic.yml`: the instances, their settings and placement, the net as a
    // chain, and the interface port.
    let (yaml, report) = to_pic_yml(&source, Units::default()).expect("serializes");
    assert!(report.is_empty(), "{report:?}");
    let exported: gdsf_picyml::Netlist = serde_yaml::from_str(&yaml).expect("a netlist");
    assert_eq!(exported.instances.len(), 2);
    assert_eq!(
        exported.instances["a"].settings["length"],
        gdsf_types::Setting::Int(10)
    );
    assert!(exported.connections.is_empty());
    assert_eq!(exported.nets.len(), 1);
    assert_eq!(
        exported.nets[0].p1,
        gdsf_picyml::InstancePort::new("a", "o2")
    );
    assert_eq!(
        exported.nets[0].p2,
        gdsf_picyml::InstancePort::new("b", "o1")
    );
    assert_eq!(
        exported.ports[&"o1".to_owned()],
        gdsf_picyml::InstancePort::new("a", "o1")
    );
    assert_eq!(
        exported.placements["a"]["x"],
        gdsf_types::Setting::Float(5.0)
    );
    assert_eq!(
        exported.placements["a"]["rotation"],
        gdsf_types::Setting::Float(90.0)
    );

    // Lowering the export back reproduces the logical part.
    let back = from_picyml(&exported, Some(&Identity), Units::default()).circuit;
    assert_eq!(instance_keys(&back), instance_keys(&source));
    assert_eq!(net_keys(&back), net_keys(&source));

    // kfnetlist: the structural shape, `kcl`/`component` split at the package.
    let (netlist, report) = kfnetlist::from_circuit(&source);
    assert!(report.is_empty(), "{report:?}");
    assert_eq!(netlist.instances["a"].kcl, "demo");
    assert_eq!(netlist.instances["a"].component, "straight.straight");
    assert_eq!(
        netlist.instances["a"].array,
        kfnetlist::Array { na: 1, nb: 1 }
    );
    assert_eq!(
        netlist.ports,
        vec![kfnetlist::Port {
            name: "o1".to_owned()
        }]
    );
    // The JSON has kfnetlist 0.3's `to_dict` keys.
    let (json, _) = kfnetlist::to_json(&source).expect("serializes");
    let decoded: kfnetlist::Netlist = serde_json::from_str(&json).expect("valid netlist");
    assert_eq!(decoded, netlist);
}

#[test]
fn only_unrouted_nets_can_override_a_schematic_placement() {
    let netlist = picyml(
        r"
instances:
  a: {component: straight}
  b: {component: straight}
  c: {component: straight}
placements:
  a: {x: 10, y: 20}
  c: {x: 50, y: 20}
connections:
  b,o1: c,o2
routes:
  wire:
    links:
      a,o2: c,o1
",
    );
    let units = Units::default();
    let mut source = from_picyml(&netlist, Some(&Identity), units).circuit;
    // Only schematic placements remain for the two movable instances.
    source.instance_mut("a").unwrap().layout = None;
    source.instance_mut("b").unwrap().layout = None;
    let (text, report) = to_pic_yml(&source, units).unwrap();
    assert_eq!(report.routes, 1);
    let exported = picyml(&text);
    assert_eq!(exported.connections, netlist.connections);
    assert_eq!(exported.nets.len(), 2);
    let back = from_picyml(&exported, Some(&Identity), units).circuit;
    assert_eq!(net_keys(&back), net_keys(&source));
    assert_eq!(
        back.instance("a").unwrap().layout.unwrap().origin,
        [10_000, 20_000]
    );
    assert_eq!(
        back.instance("b").unwrap().layout.unwrap().origin,
        [51_000, 20_000]
    );
}

/// The `nets` list and each net's chain are unordered: the same connectivity
/// walked another way writes the same `.pic.yml`.
///
/// Without this a rebuild rewrites a recorded export whose nets happen to be
/// walked in another order.
///
#[test]
fn the_net_list_is_deterministic() {
    let netlist = picyml(
        r"
instances:
  a:
    component: demo.straight.straight
  b:
    component: demo.bend_euler.bend_euler
  c:
    component: demo.straight.straight
connections:
  a,o2: b,o1
  b,o2: c,o1
ports:
  o1: a,o1
  o2: c,o2
",
    );
    let mut circuit = from_picyml(&netlist, Some(&Identity), Units::default()).circuit;
    let (first, _) = to_pic_yml(&circuit, Units::default()).expect("serializes");
    // The same connectivity, walked the other way: the list of nets and the
    // terminals within each net are reversed.
    circuit.nets.reverse();
    for net in &mut circuit.nets {
        net.terminals.reverse();
    }
    let (second, _) = to_pic_yml(&circuit, Units::default()).expect("serializes");
    assert_eq!(first, second);
}

/// A circuit exports to a kfactory `Schematic` and lowers back to the same
/// logical part.
///
#[test]
fn a_circuit_exports_to_dschematic() {
    let netlist = picyml(
        r"
instances:
  a:
    component: demo.straight.straight
    settings:
      length: 10
  b:
    component: demo.bend_euler.bend_euler
placements:
  a:
    x: 5
    y: 6
    rotation: 90
connections:
  b,o1: a,o2
ports:
  o1: a,o1
",
    );
    let source = from_picyml(&netlist, Some(&Identity), Units::default()).circuit;
    let (schematic, report) =
        gdsf_schematic_adapters::dschematic::from_circuit(&source, Units::default());
    assert!(report.is_empty(), "{report:?}");

    // The serialized shape: microns, the instance, the placement and the port.
    let text = serde_json::to_string(&schematic).expect("serializes");
    let decoded: gdsf_dschematic::Schematic = serde_json::from_str(&text).expect("valid schematic");
    assert_eq!(decoded, schematic);
    assert_eq!(decoded.unit, Some(gdsf_dschematic::Unit::Um));
    assert_eq!(decoded.instances["a"].component, "demo.straight.straight");
    assert!(
        matches!(decoded.placements["a"].x, Some(gdsf_dschematic::XSource::Coord(x)) if x == 5.0)
    );

    // It lowers back to the same logical part.
    let back = from_dschematic(&schematic, Some(&Identity), Units::default()).circuit;
    assert_eq!(instance_keys(&back), instance_keys(&source));
    assert_eq!(net_keys(&back), net_keys(&source));

    // YAML serializes.
    let (yaml, _) = gdsf_schematic_adapters::dschematic::to_yaml(&source, Units::default())
        .expect("serializes");
    assert!(yaml.contains("instances:"), "{yaml}");
}

/// Circuit → pcell generation transcribes the layout facet as code.
///
#[test]
fn generating_a_pcell_transcribes_the_circuit() {
    let text = r#"{
  "gdsf": "circuit", "schema_version": 1,
  "interface": [
    {
      "name": "o1",
      "cross_section":{"kind":"inherit"}
    }
  ],
  "instances": [
    {
      "name": "b1",
      "definition": "demo.bends.bend_euler",
      "params": {
        "angle": 90.0,
        "cross_section": {
          "kind": "cross_section",
          "definition": "demo.xsections.strip",
          "params": {
            "layer": "WG",
            "width": 0.5
          }
        }
      },
      "layout": {
        "origin": [
          2800,
          -1315
        ],
        "strans": null
      }
    },
    {
      "name": "s1",
      "definition": "demo.waveguides.straight",
      "params": {},
      "layout": {
        "origin": [
          5000,
          0
        ],
        "strans": {
          "reflection": false,
          "abs_mag": false,
          "abs_angle": false,
          "mag": 1.0,
          "angle": 180.0
        }
      }
    }
  ],
  "nets": [
    {
      "name": "n1",
      "terminals": [
        {
          "Interface": "o1"
        },
        {
          "Port": {
            "instance": "b1",
            "port": "o2"
          }
        },
        {
          "Port": {
            "instance": "s1",
            "port": "o1"
          }
        }
      ]
    },
    {
      "name": "n3",
      "terminals": [
        {
          "Port": {
            "instance": "b1",
            "port": "o1"
          }
        },
        {
          "Port": {
            "instance": "s1",
            "port": "o2"
          }
        }
      ]
    }
  ],
  "layout": {
    "networks": {
      "n3": {
        "junctions": {},
        "edges": [
          {
            "from": {
              "Port": {
                "Port": {
                  "instance": "b1",
                  "port": "o1"
                }
              }
            },
            "to": {
              "Port": {
                "Port": {
                  "instance": "s1",
                  "port": "o2"
                }
              }
            },
            "waypoints": []
          }
        ],
        "materializer": {
          "kind": "materializer",
          "definition": "demo.routing.optical",
          "params": {}
        }
      },
      "n1": {
        "junctions": {},
        "edges": [
          {
            "from": {
              "Port": {
                "Port": {
                  "instance": "b1",
                  "port": "o2"
                }
              }
            },
            "to": {
              "Port": {
                "Port": {
                  "instance": "s1",
                  "port": "o1"
                }
              }
            },
            "waypoints": [
              [
                4000,
                0
              ]
            ]
          }
        ],
        "materializer": {
          "kind": "materializer",
          "definition": "gdsf.builtin.polygons",
          "params": {}
        }
      }
    }
  },
  "schematic": {
    "networks": {
      "n1": {
        "junctions": {},
        "edges": [
          {
            "from": {
              "Port": {
                "Interface": "o1"
              }
            },
            "to": {
              "Port": {
                "Port": {
                  "instance": "b1",
                  "port": "o2"
                }
              }
            },
            "waypoints": []
          },
          {
            "from": {
              "Port": {
                "Port": {
                  "instance": "b1",
                  "port": "o2"
                }
              }
            },
            "to": {
              "Port": {
                "Port": {
                  "instance": "s1",
                  "port": "o1"
                }
              }
            },
            "waypoints": []
          }
        ],
        "materializer": null
      },
      "n3": {
        "junctions": {},
        "edges": [
          {
            "from": {
              "Port": {
                "Port": {
                  "instance": "b1",
                  "port": "o1"
                }
              }
            },
            "to": {
              "Port": {
                "Port": {
                  "instance": "s1",
                  "port": "o2"
                }
              }
            },
            "waypoints": []
          }
        ],
        "materializer": null
      }
    }
  }
}"#;
    let file = gdsf_types::CircuitFile::parse(text).expect("a circuit");
    let (source, report) =
        gdsf_schematic_adapters::to_python(&file, "demo.circuits.mzi", "mzi", Units::default());

    assert!(report.is_empty(), "{report:?}");
    for expected in [
        "from demo.bends import bend_euler as bend_euler",
        "from demo.routing import optical as optical",
        "optical.configure()",
        "from demo.waveguides import straight as straight",
        "from demo.xsections import strip as strip",
        "@gf.cell(schematic=\"demo/circuits/mzi.json\")",
        "def mzi():",
        "b1 = component.add_ref(",
        "bend_euler(",
        "strip(",
        "x=2.8",
        "y=-1.315",
        "angle=90",
        "name=\"b1\"",
        "s1 = component.add_ref(",
        "angle=180",
        "component.add_port(\"o1\", port=b1[\"o2\"])",
        "gf.route(",
        "b1[\"o2\"]",
        "s1[\"o1\"]",
        "[(4, 0)], free=False)",
    ] {
        assert!(
            source.contains(expected),
            "missing {expected:?} in:\n{source}"
        );
    }
}

#[test]
fn python_export_keeps_junction_to_junction_edges_and_unions_each_net() {
    use gdsf_types::{CircuitFile, Endpoint, GraphEdge, NetGraph, Terminal};
    let mut file = CircuitFile::parse(r#"{
        "gdsf": "circuit", "schema_version": 1,
        "instances": [{"name": "a", "definition": "test.cells.straight", "layout": {"origin": [0,0]}},
            {"name": "b", "definition": "test.cells.straight", "layout": {"origin": [3000,0]}}]
    }"#).unwrap();
    let port = |instance: &str| Terminal::Port {
        instance: instance.into(),
        port: "o1".into(),
    };
    file.nets.push(gdsf_types::ModuleNet {
        name: "n".into(),
        terminals: vec![port("a"), port("b")],
    });
    file.schematic.networks.insert(
        "n".into(),
        NetGraph::between(port("a"), port("b"), vec![], None),
    );
    let endpoints = [
        Endpoint::Port(port("a")),
        Endpoint::Junction("j1".into()),
        Endpoint::Junction("j2".into()),
        Endpoint::Port(port("b")),
    ];
    file.layout.networks.insert(
        "n".into(),
        NetGraph {
            junctions: [("j1".into(), [1000, 0]), ("j2".into(), [2000, 0])].into(),
            edges: endpoints
                .windows(2)
                .map(|pair| GraphEdge {
                    from: pair[0].clone(),
                    to: pair[1].clone(),
                    waypoints: vec![],
                    free: false,
                    from_direction: matches!(pair[0], Endpoint::Junction(_))
                        .then_some(gdsf_types::Cardinal::East),
                    to_direction: matches!(pair[1], Endpoint::Junction(_))
                        .then_some(gdsf_types::Cardinal::West),
                })
                .collect(),
            materializer: Some(gdsf_types::builtin_materializer_reference()),
            rippers: Vec::new(),
        },
    );
    file.validate_wiring().unwrap();
    let (source, report) =
        gdsf_schematic_adapters::to_python(&file, "test.circuits.graph", "graph", Units::default());
    assert!(report.is_empty(), "{report:?}");
    assert_eq!(source.matches("    gf.route(\n").count(), 3, "{source}");
    // The middle edge receives both remote hands, not two copies of the
    // first terminal's profile with the direction-dependent default hand.
    assert!(source.contains("gf.Port(center=(1, 0), orientation=0, cross_section=a[\"o1\"].cross_section, mirror=a[\"o1\"].mirror)"), "{source}");
    assert!(source.contains("gf.Port(center=(2, 0), orientation=180, cross_section=a[\"o1\"].cross_section, mirror=b[\"o1\"].mirror)"), "{source}");
    assert!(source.contains("gf.route_spine((1, 0, 0), (2, 0, 180), [], free=False, from_direction=\"east\", to_direction=\"west\")"), "{source}");
    assert!(
        source.contains("component.absorb(component.add_ref(gf.merge(_graph_n)))"),
        "{source}"
    );
}

/// A projection scales a circuit's database-unit placements by the **store's**
/// grid, not a hardcoded 1000 (issue #158): on a
/// 10 nm grid, 10 000 dbu is 100 µm rather than 10 µm.
///
#[test]
fn a_non_default_grid_scales_a_projection() {
    use gdsf_schematic_adapters::{circuit_placements, circuit_to_netlist};
    use gdsf_types::{CircuitFile, CircuitInstance, Placement};

    // A 10 nm grid: half as many database units per micron as the default.
    let ten_nm = Units {
        db_in_user: 1e-3,
        db_in_meters: 1e-8,
    };
    let mut circuit = CircuitFile::empty();
    circuit.instances = vec![CircuitInstance {
        name: "a".to_owned(),
        definition: "demo.straight".to_owned(),
        params: Default::default(),
        array: Default::default(),
        virtual_: false,
        layout: None,
        layout_text_offsets: Default::default(),
        relative: None,
        schematic: None,
    }];
    circuit
        .instance_mut("a")
        .unwrap()
        .schematic
        .get_or_insert_with(Default::default)
        .placement = Some(Placement {
        origin: [10_000, 0],
        strans: None,
    });
    assert_eq!(circuit_placements(&circuit, ten_nm)["a"], (100.0, 0.0));
    assert_eq!(
        circuit_placements(&circuit, Units::default())["a"],
        (10.0, 0.0)
    );
    let (netlist, _report) = circuit_to_netlist(&circuit, ten_nm);
    assert_eq!(netlist.placements["a"]["x"].as_f64(), Some(100.0));
}

#[test]
fn an_invalid_reference_parameter_is_reported_instead_of_panicking() {
    let netlist = picyml("instances:\n  a:\n    component: straight\n    settings:\n      length: 2.5\n      xs: {kind: cell, params: {}}\n");
    assert!(gdsf_schematic_adapters::picyml_realizations(&netlist, &Identity).is_empty());
    let conversion = from_picyml(&netlist, None, Units::default());
    assert!(conversion.report.invalid_parameters.contains("a.xs"));
    assert!(!conversion.report.is_empty());
    assert!(!conversion.circuit.instances[0].params.contains_key("xs"));
    assert_eq!(
        conversion.circuit.instances[0].params["length"],
        gdsf_types::ParamValue::Float(2.5)
    );
    assert!(gdsf_types::CircuitFile::parse(&conversion.circuit.to_json().unwrap()).is_ok());
}

#[test]
fn python_export_preserves_a_single_element_parameter_sequence() {
    let netlist = picyml("instances:\n  a:\n    component: test.cells.straight\n    settings:\n      widths: [0.5]\n");
    let conversion = from_picyml(&netlist, None, Units::default());
    let (source, _) = gdsf_schematic_adapters::to_python(
        &conversion.circuit,
        "test.circuit",
        "circuit",
        Units::default(),
    );
    assert!(source.contains("widths=(0.5,)"), "{source}");
}

#[test]
fn circuit_schema_round_trips_through_yaml_with_schematic_omission() {
    use gdsf_types::{
        CircuitFile, ModuleBuilder, NoSchematic, ParamValue, Params, Placement, PortSpec,
        Reference, RelativePlacement, Terminal,
    };
    // YAML's standard recursive map adapter represents nested externally tagged
    // enums (graph endpoints and terminals) as ordinary singleton maps.
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Document(#[serde(with = "serde_yaml::with::singleton_map_recursive")] CircuitFile);

    let mut params = Params::new();
    params.set(
        "settings",
        ParamValue::Sequence(vec![
            ParamValue::None,
            ParamValue::Bool(true),
            ParamValue::Float(0.5),
        ]),
    );
    params.set(
        "child",
        ParamValue::Cell(Reference::new("test.child", Params::new())),
    );
    params.set(
        "dictionary",
        ParamValue::Map(BTreeMap::from([
            ("kind".into(), ParamValue::Str("cell".into())),
            (
                "definition".into(),
                ParamValue::Str("a dictionary, not a reference".into()),
            ),
        ])),
    );
    let mut module = ModuleBuilder::new("test")
        .port(PortSpec::new(
            "in",
            gdsf_types::PortBinding::rectangle(1, 0, 500),
        ))
        .place_at(
            "a",
            gdsf_types::definition_id("test.cell"),
            params,
            Placement {
                origin: [10, 20],
                strans: None,
            },
        )
        .net(
            "n",
            vec![
                Terminal::Interface("in".into()),
                Terminal::Port {
                    instance: "a".into(),
                    port: "o1".into(),
                },
            ],
        )
        .build();
    let instance = &mut module.body.instances[0];
    instance.layout = Some(Placement {
        origin: [1000, 2000],
        strans: None,
    });
    instance.relative = Some(RelativePlacement {
        mirror: gdsf_types::Mirror::OwnAxis(0.0),
        ..Default::default()
    });
    module.set_text_offset("component", "a", "name", false, Some([1.0, 2.0]));
    module.set_text_offset("net", "n", "name", true, Some([3.0, 4.0]));
    let terminals = &module.body.nets[0].terminals;
    module.networks.insert(
        "n".into(),
        gdsf_types::NetGraph::between(terminals[0].clone(), terminals[1].clone(), vec![], None),
    );
    module.layout.networks.insert(
        "n".into(),
        gdsf_types::NetGraph::between(
            terminals[0].clone(),
            terminals[1].clone(),
            vec![[500, 0]],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );
    let file = CircuitFile::from_module(&module, |_| Some("test.cell".into())).unwrap();
    let text = serde_yaml::to_string(&Document(file.clone())).unwrap();
    let back: Document = serde_yaml::from_str(&text).unwrap();
    assert_eq!(back.0, file);
    back.0.validate_wiring().unwrap();
    let stripped = serde_yaml::to_string(&NoSchematic(Document(file.clone()))).unwrap();
    assert!(!stripped.contains("schematic"));
    let back: Document = serde_yaml::from_str(&stripped).unwrap();
    assert_eq!(back.0.layout, file.layout);
    assert_eq!(back.0.instances[0].layout, file.instances[0].layout);
    assert_eq!(back.0.instances[0].params, file.instances[0].params);
    assert!(back.0.schematic.is_empty());
    assert!(back.0.instances[0].schematic.is_none());
}

#[test]
fn dictionary_kind_fields_survive_all_exports() {
    use gdsf_types::{CircuitParam, ParamValue, Params, Reference};
    let source = from_picyml(&picyml("instances:\n  a:\n    component: straight\n    settings:\n      settings: {kind: custom}\n"), None, Units::default()).circuit;
    for kind in ["custom", "cell", "cross_section", "map"] {
        for complete in [false, true] {
            let mut entries = BTreeMap::from([("kind".into(), ParamValue::Str(kind.into()))]);
            if complete {
                entries.insert("definition".into(), ParamValue::Str("test.literal".into()));
                entries.insert("params".into(), ParamValue::Map(BTreeMap::new()));
            }
            if kind == "map" {
                entries.insert("entries".into(), ParamValue::Map(BTreeMap::new()));
            }
            let literal = ParamValue::Map(entries);
            let mut imported = source.clone();
            imported.instances[0]
                .params
                .insert("settings".into(), literal.clone());
            imported.instances[0]
                .params
                .insert("nested".into(), ParamValue::Sequence(vec![literal.clone()]));
            let mut params = Params::new();
            params.set("settings", literal);
            imported.instances[0].params.insert(
                "reference".into(),
                ParamValue::Cell(Reference::new("test.child", params)),
            );
            let (pic, _) = gdsf_schematic_adapters::circuit_to_netlist(&imported, Units::default());
            let decoded = from_picyml(&pic, None, Units::default());
            assert!(decoded.report.invalid_parameters.is_empty());
            assert_eq!(
                decoded.circuit.instances[0].params,
                imported.instances[0].params
            );
            let (yaml, _) = to_pic_yml(&imported, Units::default()).unwrap();
            let decoded = from_picyml(&picyml(&yaml), None, Units::default()).circuit;
            assert_eq!(decoded.instances[0].params, imported.instances[0].params);
            let (kf, _) = kfnetlist::from_circuit(&imported);
            for (name, setting) in &kf.instances["a"].settings {
                let text = serde_json::to_string(setting).unwrap();
                let decoded: CircuitParam = serde_json::from_str(&text).unwrap();
                assert_eq!(decoded.0, imported.instances[0].params[name]);
            }
            let (ds, _) =
                gdsf_schematic_adapters::dschematic::from_circuit(&imported, Units::default());
            let decoded = from_dschematic(&ds, None, Units::default());
            assert!(decoded.report.invalid_parameters.is_empty());
            assert_eq!(
                decoded.circuit.instances[0].params,
                imported.instances[0].params
            );
            let native = imported.to_json().unwrap();
            assert_eq!(
                gdsf_types::CircuitFile::parse(&native).unwrap().instances[0].params,
                imported.instances[0].params
            );
        }
    }
}

#[test]
fn to_python_retains_literal_grid_history_and_terminal_overrides() {
    let circuit = gdsf_types::CircuitFile::parse(
        r#"{"gdsf":"circuit","schema_version":1,
        "interface":[{"name":"p","cross_section":{"kind":"literal","domain":"Optical","dbu_m":1e-9,
        "bands":[[1,0,-250,250]],"core_bands":[0],"radius_min":10,"simplify":[[0,2]],
        "origin":"demo.line$0000000000000001"},"layout":{"position":[0,0]},
        "mirror":false,"info":{"custom":[true,null]}}]}"#,
    )
    .unwrap();
    let (source, _) =
        gdsf_schematic_adapters::to_python(&circuit, "top", "top", gdsf_types::Units::default());
    for fragment in [
        "gf.get_cross_section({",
        "demo.line$0000000000000001",
        "dbu_m",
        "simplify",
        "mirror=False",
        r#"info={"custom": [True, None]}"#,
    ] {
        assert!(source.contains(fragment), "{source}");
    }
}

#[test]
fn to_python_emits_placed_interface_port_and_inward_route_spine() {
    use gdsf_types::{
        builtin_materializer_reference, CircuitFile, CircuitInstance, CircuitPort,
        LayoutPortPlacement, ModuleNet, NetGraph, Placement, Terminal,
    };

    let mut circuit = CircuitFile::empty();
    circuit.interface.push(CircuitPort {
        attributes: Default::default(),
        name: "in".into(),
        cross_section: gdsf_types::PortBinding::Inherit,
        schematic: None,
        layout: Some(LayoutPortPlacement::new([0, 0], 180.0)),
        layout_text_offset: None,
    });
    circuit.instances.push(CircuitInstance {
        name: "s1".into(),
        definition: "demo.straight".into(),
        params: BTreeMap::new(),
        array: Default::default(),
        virtual_: false,
        layout: Some(Placement {
            origin: [10_000, 0],
            strans: None,
        }),
        layout_text_offsets: Default::default(),
        relative: None,
        schematic: None,
    });
    circuit.nets.push(ModuleNet {
        name: "n1".into(),
        terminals: vec![
            Terminal::Interface("in".into()),
            Terminal::Port {
                instance: "s1".into(),
                port: "o1".into(),
            },
        ],
    });
    circuit.layout.networks.insert(
        "n1".into(),
        NetGraph::between(
            Terminal::Interface("in".into()),
            Terminal::Port {
                instance: "s1".into(),
                port: "o1".into(),
            },
            vec![],
            Some(builtin_materializer_reference()),
        ),
    );

    let (source, report) =
        gdsf_schematic_adapters::to_python(&circuit, "top", "top", Units::default());
    assert_eq!(report.unlinked_ports, 0, "{source}");
    assert_eq!(report.routes, 0, "{source}");
    assert!(
        source.contains("component.add_port(\n        \"in\","),
        "{source}"
    );
    assert!(source.contains("center=(0, 0)"), "{source}");
    assert!(source.contains("orientation=180"), "{source}");
    assert!(
        source.contains("cross_section=s1[\"o1\"].cross_section"),
        "{source}"
    );
    assert!(
        source.contains("component.ports[\"in\"].inward()"),
        "{source}"
    );
    assert!(
        source.contains("gf.route_spine((0, 0, 0), s1[\"o1\"]"),
        "{source}"
    );
}

#[test]
fn buses_and_explicit_taps_expand_per_wire_across_all_exports() {
    let mut circuit = gdsf_types::CircuitFile::empty();
    circuit.interface =
        vec![
            gdsf_types::PortSpec::new("d[1:0]", gdsf_types::PortBinding::rectangle(1, 0, 500))
                .into(),
        ];
    let reg = gdsf_types::CircuitInstance {
        name: "r".into(),
        definition: "demo.reg".into(),
        params: Default::default(),
        array: Default::default(),
        virtual_: false,
        layout: Some(gdsf_types::Placement {
            origin: [0, 0],
            strans: None,
        }),
        layout_text_offsets: Default::default(),
        relative: None,
        schematic: None,
    };
    let mut load = reg.clone();
    load.name = "u".into();
    load.definition = "demo.load".into();
    load.layout = Some(gdsf_types::Placement {
        origin: [10_000, 0],
        strans: None,
    });
    circuit.instances = vec![reg, load];
    circuit.nets = vec![
        gdsf_types::ModuleNet {
            name: "d[1:0]".into(),
            terminals: vec![
                Terminal::Interface("d[1:0]".into()),
                Terminal::Port {
                    instance: "r".into(),
                    port: "q[1:0]".into(),
                },
            ],
        },
        gdsf_types::ModuleNet {
            name: "tap0".into(),
            terminals: vec![
                Terminal::Port {
                    instance: "u".into(),
                    port: "in".into(),
                },
                Terminal::Tap {
                    bus: "d[1:0]".into(),
                    slice: "0".parse().unwrap(),
                },
            ],
        },
    ];
    let text = circuit.to_json().unwrap();
    let parsed = gdsf_types::CircuitFile::parse(&text).unwrap();

    // .pic.yml export emits per-wire ports and nets.
    let (pic, report) = gdsf_schematic_adapters::circuit_to_netlist(&parsed, Units::default());
    assert!(report.is_empty(), "{report:?}");
    assert!(pic.ports.contains_key("d[1]"));
    assert!(pic.ports.contains_key("d[0]"));
    assert_eq!(pic.nets.len(), 1);

    // kfnetlist export expands per wire.
    let (kf, kf_report) = kfnetlist::from_circuit(&parsed);
    assert!(kf_report.is_empty(), "{kf_report:?}");
    assert_eq!(kf.nets.len(), 2);
    assert_eq!(kf.ports.len(), 2);

    // dschematic export expands per wire.
    let (ds, ds_report) =
        gdsf_schematic_adapters::dschematic::from_circuit(&parsed, Units::default());
    assert!(ds_report.is_empty(), "{ds_report:?}");
    assert!(ds.ports.contains_key("d[1]"));
    assert!(ds.ports.contains_key("d[0]"));

    // Python pcell generation emits one add_port per bus wire.
    let (py, py_report) =
        gdsf_schematic_adapters::to_python(&parsed, "demo.circuits.bus", "bus", Units::default());
    assert!(py_report.is_empty(), "{py_report:?}");
    assert!(
        py.contains(r#"component.add_port("d[1]", port=r["q[1]"], cross_section=gf.get_cross_section({"kind": "literal""#),
        "{py}"
    );
    assert!(
        py.contains(r#"component.add_port("d[0]", port=r["q[0]"], cross_section=gf.get_cross_section({"kind": "literal""#),
        "{py}"
    );
}

#[test]
fn picyml_connections_to_undeclared_instances_are_reported_not_dangling() {
    let netlist = picyml(
        r#"
instances:
  a:
    component: straight
connections:
  a,o2: ghost,o1
"#,
    );
    let conv = from_picyml(&netlist, None, Units::default());
    assert!(conv.report.unknown_instances.contains("ghost"));
    // The lowered circuit contains no dangling terminal and parses strictly.
    let json = conv.circuit.to_json().unwrap();
    gdsf_types::CircuitFile::parse(&json).unwrap();
}

/// An iterated instance exports as its copies: `ff[1:0].q`
/// fans out onto `q[1:0]` and `ff[1:0].clk` broadcasts onto `clk`.
#[test]
fn an_iterated_instance_exports_as_its_copies() {
    let json = r#"{"gdsf":"circuit", "schema_version": 1,
        "interface":[
            {"name":"q[1:0]","cross_section":{"kind":"inherit"}},
            {"name":"clk","cross_section":{"kind":"inherit"}}],
        "instances":[
            {"name":"ff[1:0]","definition":"demo.dff","layout":{"origin":[0,0]}},
            {"name":"gen","definition":"demo.clk","layout":{"origin":[0,0]}}],
        "nets":[
            {"name":"q[1:0]","terminals":[{"Interface":"q[1:0]"},{"Port":{"instance":"ff[1:0]","port":"q"}}]},
            {"name":"clk","terminals":[{"Port":{"instance":"gen","port":"out"}},{"Port":{"instance":"ff[1:0]","port":"clk"}}]}]}"#;
    let circuit = gdsf_types::CircuitFile::parse(json).expect("a circuit");
    let netlist = gdsf_schematic_adapters::circuit_netlist(&circuit);
    let names: Vec<&str> = netlist.instances.keys().map(String::as_str).collect();
    assert_eq!(names, ["ff[1]", "ff[0]", "gen"]);
    let (exported, _) = gdsf_schematic_adapters::circuit_to_netlist(&circuit, Units::default());
    assert!(exported.instances.contains_key("ff[0]"));
    assert!(!exported.instances.contains_key("ff[1:0]"));
    // gen.out and both copies' clk are one chained net.
    let on_clk = |instance: &str, port: &str| {
        netlist.nets.iter().any(|net| {
            [&net.p1, &net.p2]
                .iter()
                .any(|end| end.instance == instance && end.port == port)
        })
    };
    assert!(on_clk("gen", "out") && on_clk("ff[1]", "clk") && on_clk("ff[0]", "clk"));
    assert!(on_clk("ff[1]", "q") || netlist.ports.values().any(|p| p.instance == "ff[1]"));
}
