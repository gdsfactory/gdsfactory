use gdsf_types::{symbol_placement::PortDomain, symbols::PRESET_CATEGORIES, SymbolLibrary};
use std::collections::BTreeSet;
#[test]
fn the_gallery_uses_five_populated_domain_categories_and_neutral_names() {
    let lib = SymbolLibrary::embedded();
    assert_eq!(
        PRESET_CATEGORIES,
        ["Photonics", "Quantum", "RF", "MEMS", "Analog"]
    );
    let mut ids = BTreeSet::new();
    let mut labels = BTreeSet::new();
    for p in lib.presets() {
        assert!(PRESET_CATEGORIES.contains(&p.category.as_str()));
        assert!(!p.name.contains("photonflux"));
        assert!(!p.label.to_lowercase().contains("photonflux"));
        assert!(ids.insert(&p.name));
        assert!(labels.insert((&p.category, p.label.to_lowercase())));
        assert!(lib.get(&p.name).is_some(), "{}", p.name);
    }
    for category in PRESET_CATEGORIES {
        assert!(
            lib.presets().iter().any(|p| p.category == category),
            "{category} is empty"
        );
    }
}
#[test]
fn the_gallery_is_label_sorted() {
    let lib = SymbolLibrary::embedded();
    let labels: Vec<&str> = lib.presets().iter().map(|p| p.label.as_str()).collect();
    let mut sorted = labels.clone();
    sorted.sort_by_key(|label| label.to_lowercase());
    assert_eq!(labels, sorted, "presets are not label-sorted");
    // The legacy name is a real gallery row now, on its own metadata.
    assert!(lib.presets().iter().any(|p| p.name == "mzi1x2"));
}
#[test]
fn presets_do_not_repeat_identical_normalized_line_art() {
    let lib = SymbolLibrary::embedded();
    let mut seen = std::collections::BTreeMap::new();
    let mut duplicates = Vec::new();
    for p in lib.presets() {
        let s = lib.get(&p.name).unwrap();
        let (min, max) = s.drawing_bounds().unwrap();
        let span = (max[0] - min[0]).max(max[1] - min[1]);
        let mut edges = BTreeSet::new();
        for shape in &s.drawing {
            let mut points = shape.points.clone();
            if shape.closed && !points.is_empty() {
                points.push(points[0]);
            }
            for edge in points.windows(2) {
                let mut pair = edge
                    .iter()
                    .map(|p| {
                        [
                            ((p[0] - min[0]) / span * 1000.).round() as i32,
                            ((p[1] - min[1]) / span * 1000.).round() as i32,
                        ]
                    })
                    .collect::<Vec<_>>();
                pair.sort();
                if pair[0] != pair[1] {
                    edges.insert(pair);
                }
            }
        }
        let signature = format!("{edges:?}");
        if let Some(other) = seen.insert(signature, p.name.clone()) {
            duplicates.push((other, p.name.clone()));
        }
    }
    // `mzi1x2` is a deliberate copy of `splitter` — a legacy name a project
    // still declares — so that one pair shares art; every other pair differs.
    let allowed = [("mzi1x2", "splitter")];
    let unexpected: Vec<_> = duplicates
        .iter()
        .filter(|(a, b)| {
            let pair = (a.as_str(), b.as_str());
            !(allowed.contains(&pair) || allowed.contains(&(pair.1, pair.0)))
        })
        .collect();
    assert!(unexpected.is_empty(), "duplicate line art: {unexpected:?}");
}
#[test]
fn predefined_port_anchors_meet_the_drawing() {
    let lib = SymbolLibrary::embedded();
    let mut missing = Vec::new();
    for id in lib.presets().iter().map(|p| p.name.as_str()) {
        let s = lib.get(id).unwrap();
        // These cells contain closed/portless layout geometry, not terminals.
        if matches!(id, "text" | "ring-closed" | "ring-pn-core" | "grating-loss") {
            assert!(s.ports.is_empty());
        } else {
            assert!(!s.ports.is_empty(), "preset {id} has no pins");
        }
        for port in &s.ports {
            let touches = s.drawing.iter().any(|shape| {
                let mut points = shape.points.clone();
                if shape.closed && !points.is_empty() {
                    points.push(points[0]);
                }
                points.windows(2).any(|edge| {
                    let a = edge[0];
                    let b = edge[1];
                    let d = [b[0] - a[0], b[1] - a[1]];
                    let len = d[0] * d[0] + d[1] * d[1];
                    let t = if len == 0. {
                        0.
                    } else {
                        ((f64::from(port.position[0]) - a[0]) * d[0]
                            + (f64::from(port.position[1]) - a[1]) * d[1])
                            / len
                    }
                    .clamp(0., 1.);
                    (f64::from(port.position[0]) - a[0] - t * d[0])
                        .hypot(f64::from(port.position[1]) - a[1] - t * d[1])
                        <= 0.5_f64.hypot(0.5) + 0.001 // one-unit anchor rounding
                })
            });
            if !touches {
                missing.push(format!("{id}.{}", port.name));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "floating predefined anchors: {missing:?}"
    );
}

#[test]
fn multi_terminal_presets_expose_each_drawn_terminal() {
    let library = SymbolLibrary::embedded();
    for (id, expected) in [
        ("fiber-array", 6),
        ("optical-switch", 4),
        ("tunable-coupler", 4),
        ("waveguide-loop-array", 12),
        ("modulator", 3),
        ("coupler", 4),
        ("mmi1x2", 3),
        ("mmi2x2", 4),
        ("iq-modulator", 6),
        ("coherent-receiver", 4),
        ("inductive-coupler", 4),
        ("controlled-not", 4),
    ] {
        assert_eq!(library.get(id).unwrap().ports.len(), expected, "{id}");
    }
    let domains = gdsf_types::symbol_placement::preset_domains("modulator");
    assert_eq!(domains["o1"], PortDomain::Optical);
    assert_eq!(domains["o2"], PortDomain::Optical);
    assert_eq!(domains["e1"], PortDomain::Electrical);
}

#[test]
fn delay_paths_are_continuous_open_curves_between_their_two_anchors() {
    let library = SymbolLibrary::embedded();
    for id in ["spiral", "circular-spiral", "serpentine-delay"] {
        let symbol = library.get(id).unwrap();
        assert_eq!(symbol.ports.len(), 2, "{id}");
        assert_eq!(
            symbol.drawing.len(),
            1,
            "{id}: branched or disconnected path"
        );
        let shape = &symbol.drawing[0];
        assert!(!shape.closed, "{id}");
        assert_eq!(
            shape.points.first(),
            Some(&symbol.ports[0].position.map(f64::from)),
            "{id}"
        );
        assert_eq!(
            shape.points.last(),
            Some(&symbol.ports[1].position.map(f64::from)),
            "{id}"
        );
        let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        let edges: Vec<_> = shape.points.windows(2).collect();
        for (i, a) in edges.iter().enumerate() {
            for b in edges.iter().skip(i + 2) {
                let crosses = cross(a[0], a[1], b[0]) * cross(a[0], a[1], b[1]) < -1e-10
                    && cross(b[0], b[1], a[0]) * cross(b[0], b[1], a[1]) < -1e-10;
                assert!(!crosses, "{id}: delay path crosses itself");
            }
        }
    }
}

#[test]
fn bundled_line_art_keeps_its_presentation_in_external_svg_editors() {
    let library = SymbolLibrary::embedded();
    for id in library.names() {
        let source = library.source(id).unwrap();
        let document = roxmltree::Document::parse(source).unwrap();
        // Editors may import root children into an existing document, losing
        // root presentation. Each primitive must remain visible on its own.
        for node in document.descendants().filter(|node| {
            matches!(
                node.tag_name().name(),
                "path" | "line" | "rect" | "circle" | "polygon" | "polyline"
            )
        }) {
            assert_eq!(node.attribute("fill"), Some("none"), "{id}");
            assert_eq!(node.attribute("stroke"), Some("black"), "{id}");
            assert_eq!(node.attribute("stroke-width"), Some("1"), "{id}");
        }
    }
}
