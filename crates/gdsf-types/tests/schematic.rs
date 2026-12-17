//! UI-agnostic schematic layout: interfaces, symbols and routes.

use gdsf_types::{
    orthogonal_route, symbol_for, Interface, PortSpec, Side, SYMBOL_HEIGHT, SYMBOL_WIDTH,
};

fn spec(name: &str) -> PortSpec {
    PortSpec::new(name, gdsf_types::PortBinding::rectangle(1, 0, 500))
}

#[test]
fn symbol_layout_places_unplaced_ports_along_the_bottom() {
    let interface = Interface::new(vec![spec("a"), spec("b"), spec("p")]);
    let symbol = symbol_for(&interface);

    assert_eq!(symbol.size[0], SYMBOL_WIDTH);
    assert!(symbol.size[1] >= SYMBOL_HEIGHT);

    // Every placement-less port sits on the bottom edge (y = 0), facing down.
    for name in ["a", "b", "p"] {
        let port = symbol.port(name).unwrap();
        assert_eq!(port.position[1], 0);
        assert_eq!(port.angle, 270.0);
    }
    // Distributed left to right.
    assert!(symbol.port("a").unwrap().position[0] < symbol.port("b").unwrap().position[0]);
}

#[test]
fn a_pinned_port_overrides_the_default_side() {
    let interface = Interface::new(vec![
        spec("o1"),
        spec("o2").pinned(Side::Bottom, Some(40.0)),
    ]);
    let symbol = symbol_for(&interface);

    let o2 = symbol.port("o2").unwrap();
    assert_eq!(o2.position, [40, 0]);
    assert_eq!(o2.angle, 270.0);
    assert_eq!(symbol.ports.len(), 2);
}

#[test]
fn an_exact_position_fixes_the_port_and_sizes_the_box() {
    let interface = Interface::new(vec![
        spec("o1").placed([0.0, 40.0], 180.0),
        spec("o2").placed([200.0, 120.0], 0.0),
    ]);
    let symbol = symbol_for(&interface);

    assert_eq!(symbol.size, [200.0, 120.0]);
    assert_eq!(symbol.port("o1").unwrap().position, [0, 40]);
    assert_eq!(symbol.port("o1").unwrap().angle, 180.0);
    assert_eq!(symbol.port("o2").unwrap().position, [200, 120]);
}

#[test]
fn orthogonal_routes_are_straight_or_z_shaped() {
    assert_eq!(
        orthogonal_route([0.0, 0.0], [10.0, 0.0]),
        vec![[0.0, 0.0], [10.0, 0.0]]
    );
    assert_eq!(
        orthogonal_route([0.0, 0.0], [10.0, 10.0]),
        vec![[0.0, 0.0], [5.0, 0.0], [5.0, 10.0], [10.0, 10.0]]
    );
}
