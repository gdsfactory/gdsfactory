use gdsf_types::{symbol_edit::layout_ports, Shape, Symbol, SymbolPort};
fn port(name: &str, position: [f64; 2], angle: f64) -> SymbolPort {
    SymbolPort {
        name: name.into(),
        position: position.map(|value| value.round() as i32),
        angle,
    }
}
#[test]
fn layout_ports_keep_relative_geometry_negative_origins_and_exact_angles() {
    let layout = Symbol {
        name: "layout".into(),
        size: [100., 40.],
        drawing: vec![Shape {
            layer: None,
            filled: false,
            points: vec![[-40., -10.], [60., -10.], [60., 30.], [-40., 30.]],
            closed: true,
        }],
        ports: vec![
            port("left", [-40., 0.], 180.),
            port("top", [10., 30.], 45.),
            port("right", [60., 10.], 0.),
        ],
    };
    let ports = layout_ports(&layout, [120., 80.]);
    assert_eq!(ports[0].position, [0, 28]);
    assert_eq!(ports[1].position, [60, 64]);
    assert_eq!(ports[2].position, [120, 40]);
    assert_eq!(
        ports.iter().map(|p| p.angle).collect::<Vec<_>>(),
        [180., 45., 0.]
    );
}
#[test]
fn port_only_and_single_port_layouts_have_finite_centered_positions() {
    let layout = Symbol {
        ports: vec![port("p", [20., -40.], -90.)],
        ..Default::default()
    };
    let p = layout_ports(&layout, [120., 80.]);
    assert_eq!(p[0].position, [60, 40]);
    assert_eq!(p[0].angle, 270.);
    assert!(layout_ports(&Symbol::default(), [120., 80.]).is_empty());
}
