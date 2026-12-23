//! A port's physical aperture survives both interface reversal and trunk splits.
use gdsf_sdk::{Project, RouteMaterializationRequest};
use gdsf_types::{
    boolean::{combine_polygons, Op},
    definition_id, Band, Bbox, Cardinal, Cell, CellId, CodeHash, Contours, CrossSection,
    DefinitionKind, DefinitionMeta, Element, Endpoint, GraphEdge, Instance, Module, ModuleNet,
    NetGraph, Params, Placement, Port, PortBinding, PortSpec, Profile, Terminal,
};

fn terminal(port: &str) -> Terminal {
    Terminal::Port {
        instance: "part".into(),
        port: port.into(),
    }
}

fn fixture(flipped: bool) -> (Project, Module) {
    let project = Project::open_memory().unwrap();
    let definition = definition_id("test.pads");
    let xs = CrossSection::new(
        "pair",
        vec![Band::new(1, 0, -250, 250), Band::new(2, 0, 250, 750)],
    );
    let profile = Profile::new(xs, "pair".into(), None).unwrap();
    let ports = [
        ("a", [0, 0], 0., flipped),
        ("b", [100000, 0], 180., !flipped),
        ("south1", [30000, -50000], 90., false),
        ("south2", [70000, -50000], 90., true),
        ("north1", [30000, 50000], 270., false),
        ("north2", [70000, 50000], 270., true),
    ]
    .into_iter()
    .map(|(name, position, angle, mirror)| Port {
        name: name.into(),
        position,
        angle,
        mirror,
        cross_section: profile.clone(),
        exact: None,
        domain: Default::default(),
        info: Default::default(),
    })
    .collect();
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&DefinitionMeta::new(
        "test.pads",
        DefinitionKind::Primitive,
        vec![],
        CodeHash(1),
    ))
    .unwrap();
    txn.realize(
        definition,
        CodeHash(1),
        &Params::new(),
        &Cell {
            id: CellId::new(0),
            name: "pads".into(),
            timestamps: [0; 12],
            elements: vec![],
            ports,
            info: Default::default(),
            bbox: Bbox::EMPTY,
        },
    )
    .unwrap();
    txn.commit().unwrap();
    let mut module = Module::default();
    module.body.instances.push(Instance {
        name: "part".into(),
        definition,
        params: Params::new(),
        array: Default::default(),
        headline: None,
        pinned: false,
        virtual_: false,
        schematic: None,
        layout: Some(Placement {
            origin: [0, 0],
            strans: None,
        }),
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    (project, module)
}

fn band(elements: &[Element]) -> Vec<Contours> {
    elements
        .iter()
        .filter_map(|e| match e {
            Element::Boundary(b) if b.layer == 2 => Some(b.geometry.clone()),
            _ => None,
        })
        .collect()
}

fn verify(
    project: &Project,
    module: &Module,
    start: i32,
    flipped: bool,
) -> RouteMaterializationRequest {
    let session = project.session().unwrap();
    let direct = session.compose_layout(module, "top").unwrap().unwrap();
    let request = session.route_materialization_request(module, "n").unwrap();
    let expected = band(&direct.elements);
    assert_eq!(expected.len(), 1, "all taps must reach the same conductor");
    let (lo, hi) = if flipped { (250, 750) } else { (-750, -250) };
    let trunk: Contours = vec![start, lo, 100000, lo, 100000, hi, start, hi, start, lo].into();
    assert!(combine_polygons(&[trunk], &expected, Op::Not).is_empty());
    if module.interface.ports.is_empty() {
        // A missing branch must not pass the one-region check either.
        let end = if flipped { 50000 } else { -50000 };
        for x in [30000_i32, 70000] {
            assert!(expected[0]
                .exterior()
                .points()
                .iter()
                .any(|p| { p[1] == end && p[0].abs_diff(x) == 750 }));
        }
    } else {
        let port = direct.ports.iter().find(|p| p.name == "in").unwrap();
        assert_eq!((port.angle, port.mirror), (180., !flipped));
    }
    drop(session);
    project
        .store_route_materialization(&request, vec![])
        .unwrap();
    let session = project.session().unwrap();
    let stored = session
        .route_materialization(&request)
        .unwrap()
        .unwrap()
        .cell
        .unwrap();
    let cached = session.compose_layout(module, "cached").unwrap().unwrap();
    for cell in [stored, cached] {
        assert!(combine_polygons(&expected, &band(&cell.elements), Op::Xor).is_empty());
    }
    request
}

fn reverse(edge: &mut GraphEdge) {
    std::mem::swap(&mut edge.from, &mut edge.to);
    std::mem::swap(&mut edge.from_direction, &mut edge.to_direction);
    edge.waypoints.reverse();
}

#[test]
fn placed_interface_turns_inward_only_for_routing() {
    for (native, reflection) in [(false, false), (false, true), (true, false), (true, true)] {
        let (project, mut module) = fixture(native);
        module.body.instances[0].layout.as_mut().unwrap().strans = Some(gdsf_types::Strans {
            reflection,
            ..Default::default()
        });
        let flipped = native ^ reflection;
        let input = Terminal::Interface("in".into());
        module
            .interface
            .ports
            .push(PortSpec::new("in", PortBinding::Inherit).with_layout([10000, 0], 180.));
        module.body.nets.push(ModuleNet {
            name: "n".into(),
            terminals: vec![input.clone(), terminal("b")],
        });
        let mut graph = NetGraph::between(
            input,
            terminal("b"),
            vec![],
            Some(gdsf_types::builtin_materializer_reference()),
        );
        for side in 0..2 {
            module.layout.networks.insert("n".into(), graph.clone());
            let request = verify(&project, &module, 10000, flipped);
            let frame = request.frames[0][side].as_ref().unwrap();
            assert_eq!((frame.angle, frame.mirror), (0., flipped));
            reverse(&mut graph.edges[0]);
        }
    }
}

fn tapped(module: &mut Module, north: [bool; 2]) {
    let mut terminals = vec![terminal("a"), terminal("b")];
    let mut graph = NetGraph::between(
        terminal("a"),
        terminal("b"),
        vec![],
        Some(gdsf_types::builtin_materializer_reference()),
    );
    let anchor = |t: &Terminal| {
        if *t == terminal("a") {
            Some(([0, 0], 0.))
        } else {
            Some(([100000, 0], 180.))
        }
    };
    let first = graph.split(0, 0, 0.3, &anchor).unwrap();
    let second = graph.split(1, 0, 4. / 7., &anchor).unwrap();
    for (i, junction) in [first, second].into_iter().enumerate() {
        let (name, dir) = if north[i] {
            ("north", Cardinal::North)
        } else {
            ("south", Cardinal::South)
        };
        let port = terminal(&format!("{name}{}", i + 1));
        terminals.push(port.clone());
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(port),
            to: junction,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(dir),
        });
    }
    module.body.nets.push(ModuleNet {
        name: "n".into(),
        terminals,
    });
    module.layout.networks.insert("n".into(), graph);
}

#[test]
fn two_taps_keep_the_trunk_continuous_in_either_order() {
    for flipped in [false, true] {
        let (project, mut module) = fixture(flipped);
        tapped(&mut module, [flipped; 2]);
        let original = module.layout.networks["n"].clone();
        for mask in 0..8 {
            let mut graph = original.clone();
            for (i, edge) in graph.edges.iter_mut().take(3).enumerate() {
                if mask & (1 << i) != 0 {
                    reverse(edge);
                }
            }
            graph.edges.reverse();
            module.layout.networks.insert("n".into(), graph);
            let request = verify(&project, &module, 0, flipped);
            let middle = &request.frames[3];
            assert_eq!(
                middle[0].as_ref().unwrap().mirror,
                flipped ^ (mask & 2 != 0)
            );
            assert_ne!(
                middle[0].as_ref().unwrap().mirror,
                middle[1].as_ref().unwrap().mirror
            );
        }
    }
}

#[test]
fn a_run_without_a_terminal_cannot_choose_a_side_by_point_order() {
    let (project, mut module) = fixture(false);
    tapped(&mut module, [false, false]);
    // The horizontal stretch now ends at two elbows without a through arm.
    let edges = &mut module.layout.networks.get_mut("n").unwrap().edges;
    edges.remove(2);
    edges.remove(0);
    let session = project.session().unwrap();
    let err = session
        .route_materialization_request(&module, "n")
        .unwrap_err();
    assert!(err.to_string().contains("no terminal determines"), "{err}");
}

#[test]
fn a_tap_on_the_far_side_cannot_silently_stop_short() {
    let (project, mut module) = fixture(false);
    tapped(&mut module, [true, false]);
    let session = project.session().unwrap();
    for _ in 0..2 {
        for err in [
            session
                .route_materialization_request(&module, "n")
                .unwrap_err(),
            session.compose_layout(&module, "top").unwrap_err(),
        ] {
            assert!(err.to_string().contains("tap cannot reach"), "{err}");
        }
        for edge in &mut module.layout.networks.get_mut("n").unwrap().edges {
            reverse(edge);
        }
    }
}
