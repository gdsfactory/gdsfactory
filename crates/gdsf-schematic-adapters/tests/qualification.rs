//! `.pic.yml` import qualification.
//!
//! The representative documents under `gdsf-picyml`'s
//! `tests/fixtures/qualification/` (a known-good circuit, mirrored and rotated
//! placements, a named route) are lowered, saved as circuit JSON and reopened.
//! The instances, placements, connectivity and the route's name and endpoints
//! hold on both sides of the save, and what the lowering cannot carry is
//! reported rather than lost.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use gdsf_schematic_adapters::{from_picyml, Anchor, Conversion, Report, Resolver};
use gdsf_types::{CircuitFile, Endpoint, ParamValue, Placement, Terminal, Units};

/// A resolver with each fixture component's port anchors, in database units.
struct Components;

fn anchor(port: &str, at: [f64; 2], angle: f64) -> Anchor {
    Anchor {
        port: port.to_owned(),
        at,
        angle,
        cross_section: None,
    }
}

impl Resolver for Components {
    fn resolve(&self, component: &str) -> Option<String> {
        Some(format!("demo.{component}.{component}"))
    }

    fn anchors(
        &self,
        definition: &str,
        _params: &BTreeMap<String, ParamValue>,
    ) -> Option<Vec<Anchor>> {
        match definition {
            "demo.mmi1x2.mmi1x2" => Some(vec![
                anchor("o1", [0.0, 0.0], 180.0),
                anchor("o2", [10_000.0, 625.0], 0.0),
                anchor("o3", [10_000.0, -625.0], 0.0),
            ]),
            "demo.straight.straight" => Some(vec![
                anchor("o1", [0.0, 0.0], 180.0),
                anchor("o2", [10_000.0, 0.0], 0.0),
            ]),
            "demo.bend_circular.bend_circular" => Some(vec![
                anchor("o1", [0.0, 0.0], 180.0),
                anchor("o2", [10_000.0, 10_000.0], 90.0),
            ]),
            _ => None,
        }
    }

    fn realized(
        &self,
        definition: &str,
        params: &BTreeMap<String, ParamValue>,
    ) -> Option<Vec<Anchor>> {
        self.anchors(definition, params)
    }
}

/// Lowers a qualification fixture with the realizing resolver.
fn import(name: &str) -> Conversion {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../gdsf-picyml/tests/fixtures/qualification")
        .join(name);
    let text = fs::read_to_string(&path).expect("a qualification fixture");
    let netlist: gdsf_picyml::Netlist = serde_yaml::from_str(&text).expect("a netlist");
    from_picyml(&netlist, Some(&Components), Units::default())
}

/// Saves a circuit as a host does (`to_json`) and reopens it, checking the
/// reopened file is the same circuit and saves to the same bytes.
fn save_and_reopen(circuit: &CircuitFile) -> CircuitFile {
    let saved = circuit.to_json().expect("the circuit saves");
    let reopened = CircuitFile::parse(&saved).expect("the saved circuit reopens");
    assert_eq!(&reopened, circuit, "reopening changes nothing");
    assert_eq!(
        reopened.to_json().expect("the reopened circuit saves"),
        saved,
        "saving again is stable"
    );
    reopened
}

fn port(instance: &str, port: &str) -> Terminal {
    Terminal::Port {
        instance: instance.to_owned(),
        port: port.to_owned(),
    }
}

fn instance_names(circuit: &CircuitFile) -> BTreeSet<&str> {
    circuit
        .instances
        .iter()
        .map(|instance| instance.name.as_str())
        .collect()
}

/// An instance's layout and schematic placements.
fn placements(circuit: &CircuitFile, name: &str) -> (Option<Placement>, Option<Placement>) {
    let instance = circuit
        .instances
        .iter()
        .find(|instance| instance.name == name)
        .unwrap_or_else(|| panic!("{name} is imported"));
    (
        instance.layout,
        instance
            .schematic
            .as_ref()
            .and_then(|schematic| schematic.placement),
    )
}

/// An explicit placement: the origin in database units, the rotation and the
/// reflection, the same in both facets.
fn assert_explicit(circuit: &CircuitFile, name: &str, origin: [i32; 2], angle: f64, mirror: bool) {
    let (layout, schematic) = placements(circuit, name);
    let layout = layout.unwrap_or_else(|| panic!("{name} has a layout placement"));
    assert_eq!(layout.origin, origin, "{name} origin");
    let strans = layout.strans.unwrap_or_default();
    assert_eq!(strans.angle, angle, "{name} rotation");
    assert_eq!(strans.reflection, mirror, "{name} mirror");
    assert_eq!(
        schematic,
        Some(layout),
        "{name}: one placement seeds both facets"
    );
}

/// A terminal as the netlist spells it: `instance,port`, or an interface name.
fn key(terminal: &Terminal) -> String {
    match terminal {
        Terminal::Port { instance, port } => format!("{instance},{port}"),
        Terminal::Interface(name) => name.clone(),
        other => format!("{other:?}"),
    }
}

/// The nets as sets of terminal keys, keyed by net name.
fn nets(circuit: &CircuitFile) -> BTreeMap<String, BTreeSet<String>> {
    circuit
        .nets
        .iter()
        .map(|net| (net.name.clone(), net.terminals.iter().map(key).collect()))
        .collect()
}

fn keys<const N: usize>(terminals: [&str; N]) -> BTreeSet<String> {
    terminals.into_iter().map(str::to_owned).collect()
}

fn check_known_good(circuit: &CircuitFile) {
    assert_eq!(
        instance_names(circuit),
        BTreeSet::from(["arm", "combiner", "splitter"])
    );
    let arm = circuit
        .instances
        .iter()
        .find(|instance| instance.name == "arm")
        .unwrap();
    assert_eq!(arm.definition, "demo.straight.straight");
    assert_eq!(
        arm.params.get("length").and_then(ParamValue::as_f64),
        Some(20.0)
    );

    assert_explicit(circuit, "splitter", [0, 0], 0.0, false);
    assert_explicit(circuit, "combiner", [100_000, 0], 180.0, false);
    // The connection places `arm`: its `o1` abuts the splitter's `o2` in the
    // layout, and sits a small gap from it in the schematic.
    let (layout, schematic) = placements(circuit, "arm");
    assert_eq!(layout.unwrap().origin, [10_000, 625]);
    let schematic = schematic.expect("arm has a schematic placement");
    assert_eq!(schematic.origin[1], 625);
    assert!(
        schematic.origin[0] > 10_000,
        "a schematic gap: {schematic:?}"
    );

    let connected: Vec<BTreeSet<String>> = nets(circuit).into_values().collect();
    assert!(
        connected.contains(&keys(["arm,o1", "splitter,o2"])),
        "{connected:?}"
    );
    assert!(
        connected.contains(&keys(["o1", "splitter,o1"])),
        "{connected:?}"
    );
    assert!(
        connected.contains(&keys(["o2", "combiner,o1"])),
        "{connected:?}"
    );
    assert_eq!(connected.len(), 3);
    let interface: Vec<&str> = circuit
        .interface
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    assert_eq!(interface, ["o1", "o2"]);
}

#[test]
fn a_known_good_circuit_survives_import_and_save() {
    let conversion = import("known_good.pic.yml");
    assert_eq!(conversion.report, Report::default(), "nothing is lost");
    check_known_good(&conversion.circuit);
    check_known_good(&save_and_reopen(&conversion.circuit));
}

fn check_mirrored_rotated(circuit: &CircuitFile) {
    // A placement with only a mirror or only a rotation applies at the origin.
    assert_explicit(circuit, "mirrored", [0, 0], 0.0, true);
    assert_explicit(circuit, "rotated", [0, 0], 90.0, false);
    assert_explicit(circuit, "both", [50_000, -20_000], 270.0, true);
    // A port-name mirror is not carried, but its position and rotation are.
    assert_explicit(circuit, "port_mirrored", [100_000, 30_000], 90.0, false);
    assert!(circuit.nets.is_empty());
}

#[test]
fn mirrored_and_rotated_placements_survive_import_and_save() {
    let conversion = import("mirrored_rotated.pic.yml");
    assert_eq!(
        conversion.report,
        Report {
            relative_placements: BTreeSet::from(["port_mirrored".to_owned()]),
            ..Report::default()
        },
        "only the port-name mirror is reported"
    );
    check_mirrored_rotated(&conversion.circuit);
    check_mirrored_rotated(&save_and_reopen(&conversion.circuit));
}

const ROUTE: &str = "bus-left,o2-right,o1";

fn check_named_route(circuit: &CircuitFile) {
    assert_eq!(instance_names(circuit), BTreeSet::from(["left", "right"]));
    // A route link is a net, not a placement: both instances keep their own.
    assert_explicit(circuit, "left", [0, 0], 0.0, false);
    assert_explicit(circuit, "right", [200_000, 50_000], 0.0, false);

    // The route's name is the net's, as gdsfactory names it.
    assert_eq!(
        nets(circuit),
        BTreeMap::from([(ROUTE.to_owned(), keys(["left,o2", "right,o1"]),)])
    );
    // Its layout geometry keeps the name and both endpoints; the strategy is
    // not run, so the route has no authored waypoints.
    let networks: Vec<&str> = circuit.layout.networks.keys().map(String::as_str).collect();
    assert_eq!(networks, [ROUTE]);
    let graph = &circuit.layout.networks[ROUTE];
    assert_eq!(graph.edges.len(), 1);
    let edge = &graph.edges[0];
    assert_eq!(edge.from, Endpoint::Port(port("left", "o2")));
    assert_eq!(edge.to, Endpoint::Port(port("right", "o1")));
    assert!(edge.waypoints.is_empty());
    assert!(graph.materializer.is_some());
}

#[test]
fn a_named_route_survives_import_and_save() {
    let conversion = import("named_route.pic.yml");
    assert_eq!(
        conversion.report,
        Report {
            routing_strategies: BTreeSet::from(["bus".to_owned()]),
            ..Report::default()
        },
        "the unrun strategy is reported"
    );
    check_named_route(&conversion.circuit);
    check_named_route(&save_and_reopen(&conversion.circuit));
}
