//! The SVG symbol library: parsing and port extraction.

use gdsf_types::{
    layout_symbol_mismatches, parse_svg, parse_svg_screen, PortAnchor, Symbol, SymbolError,
    SymbolLibrary, SymbolPort,
};

#[test]
fn embedded_library_parses_every_bundled_symbol() {
    let library = SymbolLibrary::embedded();
    let names: Vec<&str> = library.names().collect();
    assert!(
        names.len() >= 41,
        "expected the full glyph set, found {}",
        names.len()
    );
    // The full set, one per `design/svg` glyph (the `mmi-1x2`/`splitter-1x2`
    // files are renamed to match their components).
    for name in [
        "bend",
        "capacitor",
        "coupler",
        "coupler-ring",
        "crossing",
        "detector",
        "diode",
        "emitter",
        "grating-coupler",
        "ground",
        "inductor",
        "isource",
        "led",
        "mmi1x2",
        "mmi2x2",
        "modulator",
        "mzi1x2",
        "mzi2x2",
        "nmos",
        "nmosb",
        "npn",
        "photodiode",
        "pmos",
        "pmosb",
        "pnp",
        "port",
        "resistor",
        "ring-double",
        "ring-single",
        "sbend",
        "spiral",
        "splitter",
        "straight",
        "supply",
        "taper",
        "terminator",
        "transition",
        "vsource",
        "wave",
    ] {
        let symbol = library
            .get(name)
            .unwrap_or_else(|| panic!("missing bundled symbol {name:?}"));
        assert!(
            !symbol.ports.is_empty(),
            "legacy symbol {name} lost its ports"
        );
    }
    for name in names {
        let symbol = library
            .get(name)
            .unwrap_or_else(|| panic!("symbol {name:?} is in the library"));
        assert!(!symbol.drawing.is_empty(), "{name} has no drawing");
        assert!(symbol.size[0] > 0.0 && symbol.size[1] > 0.0);
    }
}

#[test]
fn a_port_stub_gives_anchor_direction_and_semantics() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 20">
        <line x1="0" y1="10" x2="10" y2="10"/>
        <line class="port" x1="0" y1="10" x2="-4" y2="10"
              data-name="o1" data-direction="input" data-domain="waveguide" data-width="500"/>
    </svg>"#;
    let symbol = parse_svg("test", svg).expect("parses");

    assert_eq!(symbol.size, [40.0, 20.0]);
    let port = symbol.port("o1").expect("o1");
    assert_eq!(port.position, [0, 10]);
    assert_eq!(port.angle, 180.0);
    // The port stub is not part of the drawing.
    assert_eq!(symbol.drawing.len(), 1);
}

#[test]
fn a_port_orientation_snaps_to_the_nearest_quarter_turn() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <line class="port" x1="5" y1="5" x2="5" y2="1" data-name="up"/>
        <line class="port" x1="5" y1="5" x2="9" y2="9" data-name="diag"/>
    </svg>"#;
    let symbol = parse_svg("test", svg).expect("parses");
    // The SVG is y-down; the parsed symbol is y-up, so the angles flip.
    assert_eq!(symbol.port("up").expect("up").angle, 90.0);
    // (4, 4) is closest to a 45-degree diagonal, snapped to 90.
    assert_eq!(symbol.port("diag").expect("diag").angle, 270.0);
}

#[test]
fn a_closed_subpath_is_marked_closed() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <path d="M0,0 L10,0 L10,10 Z"/>
        <path d="M0,0 L5,5"/>
        <circle cx="5" cy="5" r="2"/>
        <rect x="1" y="1" width="2" height="2"/>
    </svg>"#;
    let symbol = parse_svg("test", svg).expect("parses");
    assert!(symbol.drawing[0].closed);
    assert!(!symbol.drawing[1].closed);
    assert!(symbol.drawing[2].closed);
    assert!(symbol.drawing[3].closed);
    assert_eq!(symbol.drawing[0].points[0], [0.0, 10.0]);
}

#[test]
fn a_curve_is_flattened_between_its_endpoints() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">
        <path d="M0,10 C0,0 20,0 20,10"/>
    </svg>"#;
    let symbol = parse_svg("test", svg).expect("parses");
    let points = &symbol.drawing[0].points;
    assert_eq!(points[0], [0.0, 10.0]);
    assert_eq!(*points.last().unwrap(), [20.0, 10.0]);
    assert!(points.len() > 2);
}

#[test]
fn the_coupler_ring_bus_and_north_taps_do_not_cross() {
    let library = SymbolLibrary::embedded();
    let symbol = library.get("coupler-ring").expect("coupler-ring");
    // The through bus and the U-shaped north-tap path remain separated.
    let a = &symbol.drawing[0].points;
    let b = &symbol.drawing[1].points;
    let a_min = a.iter().map(|point| point[1]).fold(f64::INFINITY, f64::min);
    let a_max = a
        .iter()
        .map(|point| point[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let b_min = b.iter().map(|point| point[1]).fold(f64::INFINITY, f64::min);
    let b_max = b
        .iter()
        .map(|point| point[1])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        a_max < b_min || b_max < a_min,
        "the bus and north-tap path overlap in y and cross (a {a_min}..{a_max}, b {b_min}..{b_max})"
    );
}

#[test]
fn a_degenerate_arc_contributes_no_drawing() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <path d="M5,5 A3,3 0 0 1 5,5"/>
    </svg>"#;
    let symbol = parse_svg("test", svg).expect("parses");
    // The arc's endpoints coincide, so the path never reaches two points.
    assert!(symbol.drawing.is_empty());
}

#[test]
fn the_screen_parser_does_not_flip_y() {
    // The same viewBox point stays put in `parse_svg_screen`, while `parse_svg`
    // mirrors it into the world's y-up convention.
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <path d="M0,0 L10,0"/>
    </svg>"#;
    let screen = parse_svg_screen("test", svg).expect("parses");
    assert_eq!(screen.drawing[0].points[0], [0.0, 0.0]);
    let world = parse_svg("test", svg).expect("parses");
    assert_eq!(world.drawing[0].points[0], [0.0, 10.0]);
}

#[test]
fn duplicate_or_unnamed_ports_are_rejected() {
    let duplicate = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <line class="port" x1="0" y1="0" x2="1" y2="0" data-name="o1"/>
        <line class="port" x1="0" y1="1" x2="1" y2="1" data-name="o1"/>
    </svg>"#;
    assert!(matches!(
        parse_svg("test", duplicate),
        Err(SymbolError::Invalid(_, _))
    ));

    let unnamed = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">
        <line class="port" x1="0" y1="0" x2="1" y2="0"/>
    </svg>"#;
    assert!(matches!(
        parse_svg("test", unnamed),
        Err(SymbolError::Invalid(_, _))
    ));
}

fn anchor(name: &str, position: [f64; 2], angle: f64) -> PortAnchor {
    PortAnchor {
        name: name.to_owned(),
        position,
        angle,
    }
}

fn mmi_anchors(west_first: &str, west_second: &str) -> Symbol {
    let port = |name: &str, y: i32| SymbolPort {
        name: name.to_owned(),
        position: [0, y],
        angle: 180.0,
    };
    Symbol {
        name: "mmi".to_owned(),
        size: [1.0, 1.0],
        drawing: Vec::new(),
        ports: vec![port(west_first, 0), port(west_second, 10)],
    }
}

#[test]
fn a_layout_matches_a_symbol_with_the_same_clockwise_order() {
    let layout = [
        anchor("o1", [0.0, -10.0], 180.0),
        anchor("o2", [0.0, 10.0], 180.0),
    ];
    assert!(layout_symbol_mismatches(&layout, &mmi_anchors("o1", "o2")).is_empty());
}

#[test]
fn a_swapped_west_pair_disagrees_with_the_symbol() {
    // The layout numbers `o1` at the bottom; the symbol draws it at the top.
    let layout = [
        anchor("o1", [0.0, -10.0], 180.0),
        anchor("o2", [0.0, 10.0], 180.0),
    ];
    let mismatch = layout_symbol_mismatches(&layout, &mmi_anchors("o2", "o1"));
    assert_eq!(mismatch.len(), 1, "{mismatch:?}");
    assert!(mismatch[0].contains("clockwise order"), "{mismatch:?}");
}

#[test]
fn a_port_on_the_wrong_edge_is_reported_by_edge() {
    let layout = [anchor("o2", [0.0, 10.0], 90.0)];
    let symbol = Symbol {
        name: "crossing".to_owned(),
        size: [1.0, 1.0],
        drawing: Vec::new(),
        ports: vec![SymbolPort {
            name: "o2".to_owned(),
            position: [10, 0],
            angle: 0.0,
        }],
    };
    let mismatch = layout_symbol_mismatches(&layout, &symbol);
    assert_eq!(mismatch.len(), 1, "{mismatch:?}");
    assert!(mismatch[0].contains("layout faces north, symbol faces east"));
}

#[test]
fn a_layout_port_missing_from_the_symbol_is_reported() {
    let layout = [
        anchor("o1", [0.0, -10.0], 180.0),
        anchor("o2", [0.0, 10.0], 180.0),
        anchor("e1", [20.0, 0.0], 0.0),
    ];
    assert_eq!(
        layout_symbol_mismatches(&layout, &mmi_anchors("o1", "o2")),
        ["e1: missing from symbol"]
    );
}

#[test]
fn an_extra_symbol_anchor_is_reported() {
    let layout = [anchor("o1", [0.0, -10.0], 180.0)];
    assert_eq!(
        layout_symbol_mismatches(&layout, &mmi_anchors("o1", "o2")),
        ["o2: extra symbol anchor (absent from layout)"]
    );
}

#[test]
fn disjoint_interfaces_do_not_pass_vacuously() {
    let layout = [anchor("e1", [0.0, -10.0], 180.0)];
    assert_eq!(
        layout_symbol_mismatches(&layout, &mmi_anchors("o1", "o2")),
        [
            "e1: missing from symbol",
            "o1: extra symbol anchor (absent from layout)",
            "o2: extra symbol anchor (absent from layout)",
        ]
    );
}

#[test]
fn only_two_portless_interfaces_match() {
    let empty = Symbol::default();
    assert!(layout_symbol_mismatches(&[], &empty).is_empty());
    assert!(!layout_symbol_mismatches(&[], &mmi_anchors("o1", "o2")).is_empty());
    assert!(!layout_symbol_mismatches(&[anchor("e1", [0.0, 0.0], 0.0)], &empty).is_empty());
}
