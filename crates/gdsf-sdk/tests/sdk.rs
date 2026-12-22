//! SDK end-to-end flow: open, import, read, update, commit, query.

use std::path::Path;

use gdsf_sdk::{Project, SdkError};
use gdsf_types::{Bbox, Boundary, Element};

/// gdsfactory 10 names its reference cells with a mangled suffix; these are the
/// top cells of the two vendored files the flows import.
const MZI: &str = "mzi_gdsfactorypcomponentspmzispmzi_DL10_LY2_LX0p1_Bbend_7527f8b6";
const ARRAY: &str = "array_gdsfactorypcomponentspcontainersparray_component__b1820754";

fn test_data(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/gdsfactory-test-data/gds")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {name}: {e} (run `just init`)"))
}

#[test]
fn import_read_update_flow() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();

    let count = project.import_gds(&test_data("mzi.gds")).unwrap();
    assert_eq!(count, 6);

    let session = project.session().unwrap();
    assert_eq!(session.cell_count().unwrap(), 6);
    assert_eq!(session.version(MZI).unwrap(), Some(1));
    let before = session.require_cell(MZI).unwrap().elements.len();
    drop(session);

    // Load, modify and save; the default policy checks the version.
    let mut txn = project.transaction().unwrap();
    let version = txn
        .update_cell(MZI, |cell| {
            cell.elements.push(Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 99,
                datatype: 0,
                geometry: vec![0, 0, 1, 0, 1, 1, 0, 1, 0, 0].into(),
                props: vec![],
            }));
        })
        .unwrap();
    txn.commit().unwrap();
    assert_eq!(version, 2);

    let session = project.session().unwrap();
    assert_eq!(session.version(MZI).unwrap(), Some(2));
    assert_eq!(
        session.require_cell(MZI).unwrap().elements.len(),
        before + 1
    );
}

#[test]
fn import_then_read_whole_library() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    project.import_gds(&test_data("mzi.gds")).unwrap();

    let library = project.session().unwrap().library().unwrap();
    assert_eq!(library.cells().len(), 6);
    let mzi = library.cell_by_name(MZI).unwrap();
    assert_eq!(mzi.count(gdsf_types::ElementKind::Sref), 16);
}

#[test]
fn missing_cell_reports_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let error = project.session().unwrap().require_cell("nope").unwrap_err();
    assert!(matches!(error, SdkError::NotFound(_)));
}

#[test]
fn overlapping_uses_the_spatial_index() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    project.import_gds(&test_data("array.gds")).unwrap();

    let session = project.session().unwrap();
    let hits = session
        .overlapping(Bbox {
            min: [0, 0],
            max: [1000, 1000],
        })
        .unwrap();
    assert!(hits.contains(&ARRAY.to_owned()));

    let none = session
        .overlapping(Bbox {
            min: [10_000_000, 10_000_000],
            max: [10_001_000, 10_001_000],
        })
        .unwrap();
    assert!(none.is_empty());
}

#[test]
fn export_gds_round_trips_a_project() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();
    project.import_gds(&test_data("mzi.gds")).unwrap();

    let bytes = project.export_gds().unwrap();

    // Re-import the exported bytes into a fresh project; the cell set matches.
    let copy = Project::open(dir.path().join("copy.gdsf")).unwrap();
    copy.import_gds(&bytes).unwrap();
    assert_eq!(
        project.session().unwrap().names().unwrap(),
        copy.session().unwrap().names().unwrap()
    );
}

#[test]
fn export_oasis_round_trips_a_project() {
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();
    project.import_gds(&test_data("mzi.gds")).unwrap();

    let bytes = project.export_oasis().unwrap();
    assert!(bytes.starts_with(gdsf_types::oasis::MAGIC));

    // `import_gds` dispatches on the magic, so the OASIS bytes come back as
    // the same cell set.
    let copy = Project::open(dir.path().join("copy.gdsf")).unwrap();
    copy.import_gds(&bytes).unwrap();
    assert_eq!(
        project.session().unwrap().names().unwrap(),
        copy.session().unwrap().names().unwrap()
    );
}

#[test]
fn import_gds_reads_a_klayout_oasis_file() {
    // A KLayout-written OASIS stream, read through the SDK's magic dispatch.
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../gdsf-types/tests/fixtures/oasis/mzi.klayout.oas");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();
    let count = project.import_gds(&bytes).unwrap();
    assert!(count > 0);
    assert!(project
        .session()
        .unwrap()
        .names()
        .unwrap()
        .iter()
        .any(|name| name.contains("mzi")));
}

#[test]
fn export_cell_gds_writes_only_the_cells_closure() {
    use std::collections::{BTreeMap, BTreeSet};

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();
    project.import_gds(&test_data("mzi.gds")).unwrap();

    let session = project.session().unwrap();
    let library = session.library().unwrap();
    let by_name: BTreeMap<&str, &gdsf_types::Cell> = library
        .cells()
        .iter()
        .map(|cell| (cell.name.as_str(), cell))
        .collect();
    let mut closure = BTreeSet::new();
    let mut pending = vec![MZI.to_owned()];
    while let Some(name) = pending.pop() {
        if !closure.insert(name.clone()) {
            continue;
        }
        for element in &by_name[name.as_str()].elements {
            match element {
                Element::Sref(sref) => pending.push(sref.sname.clone()),
                Element::Aref(aref) => pending.push(aref.sname.clone()),
                _ => {}
            }
        }
    }

    let oasis = session.export_cell_oasis_named(MZI, None).unwrap();
    let oasis_library = gdsf_types::from_oasis(&oasis).unwrap();
    let oasis_names: BTreeSet<String> = oasis_library
        .cells()
        .iter()
        .map(|cell| cell.name.clone())
        .collect();
    assert_eq!(
        oasis_names, closure,
        "OASIS includes only the selected cell closure"
    );
    let bytes = session.export_cell_gds(MZI).unwrap();
    drop(session);

    // The exported GDS holds exactly the closure, `mzi` first.
    let exported = gdsf_types::ingest(&bytes).unwrap();
    let names: BTreeSet<String> = exported
        .cells()
        .iter()
        .map(|cell| cell.name.clone())
        .collect();
    assert_eq!(names, closure);
    assert_eq!(
        exported.cells().first().map(|cell| cell.name.as_str()),
        Some(MZI)
    );
}

#[test]
fn definitions_round_trip_through_the_store() {
    use gdsf_types::{CodeHash, DefinitionKind, DefinitionMeta};

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let meta = DefinitionMeta::new("rect", DefinitionKind::Primitive, vec![], CodeHash(42));

    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.commit().unwrap();

    let session = project.session().unwrap();
    let stored = session.definition(meta.id).unwrap().unwrap();
    assert_eq!(stored, meta);
    assert_eq!(session.definitions().unwrap().len(), 1);
    drop(session);

    // Removing a definition is a group operation: the schema goes with
    // everything it produced.
    let mut txn = project.transaction().unwrap();
    txn.forget_definition(meta.id).unwrap();
    txn.commit().unwrap();
    assert!(project.session().unwrap().definitions().unwrap().is_empty());
}

/// Overwrites the store's recorded format version with an old one, as if it had
/// been written by an earlier build.
fn make_incompatible(path: &Path) {
    let env = unsafe {
        heed::EnvOpenOptions::new()
            .max_dbs(6)
            .map_size(1 << 34)
            .open(path)
            .unwrap()
    };
    let mut wtxn = env.write_txn().unwrap();
    let meta = env
        .create_database::<heed::types::Bytes, heed::types::Bytes>(&mut wtxn, Some("meta"))
        .unwrap();
    meta.put(&mut wtxn, b"format.version".as_slice(), &0u32.to_le_bytes())
        .unwrap();
    wtxn.commit().unwrap();
}

#[test]
fn an_incompatible_store_is_regenerated() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chip.gdsf");

    // A store written by this build, then doctored to look older.
    drop(Project::open(&path).unwrap());
    make_incompatible(&path);
    assert!(Project::open(&path).is_err(), "mismatch should be refused");

    let (project, reset) = Project::open_or_regenerate(&path).unwrap();
    assert!(reset, "the incompatible store should be regenerated");
    assert_eq!(project.session().unwrap().cell_count().unwrap(), 0);
}

#[test]
fn a_realization_records_its_provenance() {
    use gdsf_types::{
        definition_id, Bbox, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, ParamValue,
        Params, Provenance,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    let definition = definition_id("demo.mzi");
    let meta = DefinitionMeta::new("demo.mzi", DefinitionKind::Primitive, vec![], CodeHash(9));
    let mut params = Params::new();
    params.set("n", ParamValue::Int(2));
    let provenance = Provenance {
        definition,
        params,
        code_hash: CodeHash(9),
        dependencies: vec![],
        context: gdsf_types::ContextId(0),
    };
    let key = provenance.cell_key();

    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    // A realization is written as one group: the cell, the provenance and the
    // dependency record together.
    txn.realize(
        provenance.definition,
        provenance.code_hash,
        &provenance.params,
        &Cell {
            id: CellId::new(0),
            name: String::new(),
            timestamps: [0; 12],
            elements: Vec::new(),
            ports: Vec::new(),
            info: Default::default(),
            bbox: Bbox::EMPTY,
        },
    )
    .unwrap();
    txn.commit().unwrap();

    let session = project.session().unwrap();
    assert_eq!(
        session.realization(definition, key).unwrap(),
        Some(provenance.clone())
    );
    assert_eq!(
        session.realizations(definition).unwrap(),
        vec![(key, provenance)]
    );
    assert!(session
        .realizations(definition_id("demo.bend"))
        .unwrap()
        .is_empty());
}

#[test]
fn a_realized_interface_is_read_back_from_the_cells_ports() {
    use gdsf_types::{
        cell_name, definition_id, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta,
        ParamValue, Params, Port, Provenance,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    let name = "demo.mmi";
    let definition = definition_id(name);
    let meta = DefinitionMeta::new(
        name,
        DefinitionKind::Primitive,
        vec![gdsf_types::ParamSpec::required(
            "width",
            gdsf_types::ParamType::Int,
        )],
        CodeHash(1),
    );

    // A realization at a non-default parameter, to prove the interface is
    // matched by resolved parameters.
    let mut given = Params::new();
    given.set("width", ParamValue::Int(3));
    let params = given.clone();
    let provenance = Provenance {
        definition,
        params: params.clone(),
        code_hash: CodeHash(1),
        dependencies: vec![],
        context: gdsf_types::ContextId(0),
    };
    let key = provenance.cell_key();
    let stored_name = cell_name(name, key);

    let cell = Cell {
        id: CellId::new(0),
        name: stored_name,
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: vec![Port {
            name: "o1".to_owned(),
            position: [0, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 500),
            mirror: false,
            domain: Default::default(),
            info: Default::default(),
        }],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };

    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.realize(
        provenance.definition,
        provenance.code_hash,
        &provenance.params,
        &cell,
    )
    .unwrap();
    txn.commit().unwrap();

    let session = project.session().unwrap();
    let interface = session
        .realized_interface(definition, &given)
        .unwrap()
        .expect("interface");
    assert_eq!(interface.names().collect::<Vec<_>>(), ["o1"]);
    assert_eq!(
        interface.port("o1").unwrap().cross_section,
        gdsf_types::PortBinding::rectangle(1, 0, 500)
    );

    // Model-only settings must not change which geometry an instance uses.
    let mut instance_params = given.clone();
    instance_params.set("neff", ParamValue::Float(2.4));
    instance_params.set("wl", ParamValue::Float(1.55));
    assert!(session
        .realized_cell(definition, &instance_params)
        .unwrap()
        .is_some());
    assert_eq!(
        session
            .realized_interface(definition, &instance_params)
            .unwrap()
            .unwrap()
            .names()
            .collect::<Vec<_>>(),
        ["o1"]
    );
    // Generic artifact lookup still distinguishes full calls.
    assert!(session
        .lookup(&gdsf_sdk::Build::new(), definition, &instance_params)
        .unwrap()
        .is_none());

    // A parameter set with no stored realization yields nothing.
    let mut other = Params::new();
    other.set("width", ParamValue::Int(99));
    assert!(session
        .realized_interface(definition, &other)
        .unwrap()
        .is_none());
}

#[test]
fn an_artifact_records_what_it_consumed_and_its_inputs() {
    use gdsf_sdk::{Build, Output};
    use gdsf_types::{definition_id, Band, CodeHash, CrossSection, ParamValue, Params};

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    let parent = definition_id("demo.mzi");
    let mut params = Params::new();
    params.set("n", ParamValue::Int(2));

    // Placement is structural; profile consumption is recorded at the call, not inferred from a port.
    let schema = |name: &str, kind: gdsf_types::DefinitionKind, hash: u64| {
        gdsf_types::DefinitionMeta::new(
            name,
            kind,
            vec![gdsf_types::ParamSpec {
                name: "n".to_owned(),
                ty: gdsf_types::ParamType::Int,
                default: None,
            }],
            CodeHash(hash),
        )
    };
    let empty =
        |ports: Vec<gdsf_types::Port>, elements: Vec<gdsf_types::Element>| gdsf_types::Cell {
            id: gdsf_types::CellId::new(0),
            name: String::new(),
            timestamps: [0; 12],
            elements,
            ports,
            info: Default::default(),
            bbox: gdsf_types::Bbox::EMPTY,
        };
    let mzi = schema("demo.mzi", gdsf_types::DefinitionKind::Primitive, 7);
    let mmi = schema("demo.mmi", gdsf_types::DefinitionKind::Primitive, 8);
    let strip = schema("demo.strip", gdsf_types::DefinitionKind::CrossSection, 9);
    project
        .register(&[mzi.clone(), mmi.clone(), strip.clone()])
        .unwrap();

    let session = project.session().unwrap();
    let mut build = Build::new();
    let profile = session
        .stage(
            &mut build,
            &strip,
            &params,
            Output::CrossSection(CrossSection::new(
                "demo.strip",
                vec![Band::new(1, 0, -250, 250)],
            )),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    let child = session
        .stage(
            &mut build,
            &mmi,
            &params,
            Output::Cell(empty(Vec::new(), Vec::new())),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    let placed = gdsf_types::Element::Sref(gdsf_types::Sref {
        elflags: None,
        plex: None,
        sname: gdsf_types::cell_name("demo.mmi", child),
        target: None,
        strans: None,
        origin: [0, 0],
        props: Vec::new(),
        exact: None,
    });
    let port = gdsf_types::Port {
        name: "o1".to_owned(),
        position: [0, 0],
        exact: None,
        angle: 180.0,
        cross_section: gdsf_types::Profile::rectangle(1, 0, 500).bind(
            "demo.strip".into(),
            gdsf_types::ProfileOrigin::new("demo.strip", profile),
        ),
        mirror: false,
        domain: Default::default(),
        info: Default::default(),
    };
    let key = session
        .stage(
            &mut build,
            &mzi,
            &params,
            Output::Cell(empty(vec![port], vec![placed])),
            &[profile],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    // The build sees its own staged artifacts before they are published.
    assert_eq!(
        session.lookup(&build, parent, &params).unwrap().unwrap().id,
        key
    );
    assert!(session.resolve(parent, &params).unwrap().is_none());
    drop(session);
    assert_eq!(project.publish(&build).unwrap(), 3);
    assert_eq!(
        project.publish(&build).unwrap(),
        0,
        "publishing again adds nothing"
    );

    let session = project.session().unwrap();
    let (id, artifact) = session.resolve(parent, &params).unwrap().unwrap();
    assert_eq!(id, key);
    let mut consumed = vec![child, profile];
    consumed.sort_unstable();
    assert_eq!(artifact.consumed, consumed);
    assert_eq!(
        artifact.inputs,
        vec![
            (parent, CodeHash(7)),
            (definition_id("demo.mmi"), CodeHash(8)),
            (definition_id("demo.strip"), CodeHash(9)),
        ]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
    );
    assert!(
        session.verify().unwrap().is_empty(),
        "{:?}",
        session.verify()
    );
    drop(session);

    // A new revision of the child makes the parent's artifact stale, without
    // touching it: it is still stored, just not current.
    project
        .register(&[schema(
            "demo.mmi",
            gdsf_types::DefinitionKind::Primitive,
            80,
        )])
        .unwrap();
    let session = project.session().unwrap();
    assert!(session.resolve(parent, &params).unwrap().is_none());
    assert!(session.artifact(key).unwrap().is_some());
    drop(session);

    // Forgetting the definition removes what it produced.
    let mut txn = project.transaction().unwrap();
    assert_eq!(txn.forget_definition(parent).unwrap(), 1);
    txn.commit().unwrap();
    assert!(project.session().unwrap().artifact(key).unwrap().is_none());
}

#[test]
fn a_layout_facet_composes_and_exports_as_gds() {
    use gdsf_types::{
        cell_name, definition_id, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Instance,
        Module, Params, Placement, Provenance,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    // A realized child cell at the default parameters.
    let child_name = "demo.mmi";
    let child_id = definition_id(child_name);
    let meta = DefinitionMeta::new(child_name, DefinitionKind::Primitive, vec![], CodeHash(1));
    let provenance = Provenance {
        definition: child_id,
        params: Params::new(),
        code_hash: CodeHash(1),
        dependencies: vec![],
        context: gdsf_types::ContextId(0),
    };
    let stored = cell_name(child_name, provenance.cell_key());
    let child = Cell {
        id: CellId::new(0),
        name: stored,
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: vec![
            gdsf_types::Port {
                name: "o1".to_owned(),
                position: [0, 0],
                exact: None,
                angle: 180.0,
                cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
                mirror: false,
                domain: Default::default(),
                info: Default::default(),
            },
            gdsf_types::Port {
                name: "o2".to_owned(),
                position: [100, 0],
                exact: None,
                angle: 0.0,
                cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
                mirror: false,
                domain: Default::default(),
                info: Default::default(),
            },
        ],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.realize(
        provenance.definition,
        provenance.code_hash,
        &provenance.params,
        &child,
    )
    .unwrap();
    txn.commit().unwrap();

    // A module placing the child and routing a net.
    let mut module = Module {
        name: "top".to_owned(),
        ..Module::default()
    };
    module.body.instances.push(Instance {
        array: Default::default(),
        name: "c1".to_owned(),
        definition: child_id,
        params: Params::new(),
        headline: None,
        virtual_: false,
        pinned: false,
        schematic: None,
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.instance_mut("c1").unwrap().layout = Some(Placement {
        origin: [100, 200],
        strans: None,
    });
    module.layout.networks.insert(
        "n1".to_owned(),
        gdsf_types::NetGraph::between(
            gdsf_types::Terminal::Port {
                instance: "c1".to_owned(),
                port: "o1".to_owned(),
            },
            gdsf_types::Terminal::Port {
                instance: "c1".to_owned(),
                port: "o2".to_owned(),
            },
            vec![[150, 200]],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n1".into(),
        terminals: module.layout.networks["n1"]
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| endpoint.port().cloned())
            .collect(),
    });

    let session = project.session().unwrap();
    let composed = session
        .compose_layout(&module, "top")
        .unwrap()
        .expect("composed");
    assert_eq!(
        composed.elements.len(),
        2,
        "one reference and one route box"
    );
    assert!(composed
        .elements
        .iter()
        .any(|element| matches!(element, Element::Sref(_))));
    assert!(composed
        .elements
        .iter()
        .any(|element| matches!(element, Element::Boundary(_))));
    assert!(
        !composed.bbox.is_empty(),
        "the composed cell carries its own box, so a viewer culls by it"
    );

    let bytes = session
        .export_layout(&module, "top")
        .unwrap()
        .expect("gds bytes");
    let library = gdsf_types::ingest(&bytes).unwrap();
    let top = library.cell_by_name("top").expect("top cell");
    assert!(top
        .elements
        .iter()
        .any(|element| matches!(element, Element::Sref(_))));
    assert!(top
        .elements
        .iter()
        .any(|element| matches!(element, Element::Boundary(_))));
}

#[test]
fn a_composed_layout_carries_its_interface_ports() {
    use gdsf_types::{
        cell_name, definition_id, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Instance,
        Module, ModuleNet, Params, Placement, PortSpec, Provenance, Strans, Terminal,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child_name = "demo.mmi";
    let child_id = definition_id(child_name);
    let meta = DefinitionMeta::new(child_name, DefinitionKind::Primitive, vec![], CodeHash(1));
    let provenance = Provenance {
        definition: child_id,
        params: Params::new(),
        code_hash: CodeHash(1),
        dependencies: vec![],
        context: gdsf_types::ContextId(0),
    };
    let port = |name: &str, position: [i32; 2], angle: f64| gdsf_types::Port {
        name: name.to_owned(),
        position,
        exact: None,
        angle,
        cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
        mirror: false,
        domain: Default::default(),
        info: Default::default(),
    };
    let child = Cell {
        id: CellId::new(0),
        name: cell_name(child_name, provenance.cell_key()),
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: vec![port("o1", [0, 0], 180.0), port("o2", [100, 0], 0.0)],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.realize(
        provenance.definition,
        provenance.code_hash,
        &provenance.params,
        &child,
    )
    .unwrap();
    txn.commit().unwrap();

    // `c1` is turned a quarter, and its `o2` is exposed as `out`; `in` is on
    // no net, so it has nowhere to sit.
    let mut module = Module {
        name: "top".to_owned(),
        ..Module::default()
    };
    module.body.instances.push(Instance {
        array: Default::default(),
        name: "c1".to_owned(),
        definition: child_id,
        params: Params::new(),
        headline: None,
        virtual_: false,
        pinned: false,
        schematic: None,
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.instance_mut("c1").unwrap().layout = Some(Placement {
        origin: [100, 200],
        strans: Some(Strans {
            angle: 90.0,
            ..Strans::default()
        }),
    });
    let xs = gdsf_types::Profile::rectangle(1, 0, 10);
    module.interface.ports.push(PortSpec::new(
        "out".to_owned(),
        gdsf_types::PortBinding::literal(xs.clone()),
    ));
    module.interface.ports.push(PortSpec::new(
        "in".to_owned(),
        gdsf_types::PortBinding::literal(xs.clone()),
    ));
    module.body.nets.push(ModuleNet {
        name: "n1".into(),
        terminals: vec![
            Terminal::Interface("out".to_owned()),
            Terminal::Port {
                instance: "c1".to_owned(),
                port: "o2".to_owned(),
            },
        ],
    });

    let session = project.session().unwrap();
    let composed = session
        .compose_layout(&module, "top")
        .unwrap()
        .expect("composed");
    assert_eq!(
        composed.ports.len(),
        1,
        "only the wired interface port: {:?}",
        composed.ports
    );
    let out = &composed.ports[0];
    assert_eq!(out.name, "out");
    assert_eq!(out.position, [100, 300], "where c1.o2 landed");
    assert!(
        (out.angle - 90.0).abs() < 1e-9,
        "turned with c1: {}",
        out.angle
    );
    assert_eq!(out.cross_section, xs);
}

#[test]
fn composing_a_layout_refuses_an_unrealized_instance() {
    use gdsf_types::{
        definition_id, CodeHash, DefinitionKind, DefinitionMeta, Instance, Module, Params,
        Placement,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    // The definition is there, but no realization and no cell are.
    let child_name = "demo.missing";
    let child_id = definition_id(child_name);
    let meta = DefinitionMeta::new(child_name, DefinitionKind::Primitive, vec![], CodeHash(1));
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.commit().unwrap();

    let mut module = Module {
        name: "top".to_owned(),
        ..Module::default()
    };
    module.body.instances.push(Instance {
        array: Default::default(),
        name: "c1".to_owned(),
        definition: child_id,
        params: Params::new(),
        headline: None,
        virtual_: false,
        pinned: false,
        schematic: None,
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.instance_mut("c1").unwrap().layout = Some(Placement {
        origin: [0, 0],
        strans: None,
    });

    // A layout with a hole must be an error, not a silently smaller circuit.
    let session = project.session().unwrap();
    let error = session.compose_layout(&module, "top").unwrap_err();
    assert!(
        matches!(&error, SdkError::Unrealized(name) if name == "c1"),
        "got {error:?}"
    );
}

#[test]
fn cross_sections_round_trip() {
    use gdsf_sdk::{Build, Output};
    use gdsf_types::{
        definition_id, Band, CodeHash, CrossSection, CrossSectionRealization, DefinitionKind,
        DefinitionMeta, ParamValue, Params,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();

    let name = "demo.strip";
    let definition = definition_id(name);
    let meta = DefinitionMeta::new(name, DefinitionKind::CrossSection, vec![], CodeHash(1));
    let mut params = Params::new();
    params.set("width", ParamValue::Int(500));
    let profile = CrossSection::new(
        name,
        vec![Band::new(1, 0, -250, 250), Band::new(2, 0, -3000, 3000)],
    );
    let realization = CrossSectionRealization {
        params: params.clone(),
        cross_section: profile.clone(),
    };

    project.register(std::slice::from_ref(&meta)).unwrap();
    let mut build = Build::new();
    project
        .session()
        .unwrap()
        .stage(
            &mut build,
            &meta,
            &params,
            Output::CrossSection(profile.clone()),
            &[],
            &std::collections::HashMap::new(),
        )
        .unwrap();
    project.publish(&build).unwrap();

    let session = project.session().unwrap();
    assert_eq!(
        session.cross_section(definition, &params).unwrap(),
        Some(profile.clone())
    );
    let listed = session.cross_sections(definition).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].1, realization);
    // A different parameter set has no realization.
    let mut other = Params::new();
    other.set("width", ParamValue::Int(300));
    assert!(session.cross_section(definition, &other).unwrap().is_none());
    let key = listed[0].0;
    drop(session);

    let mut txn = project.transaction().unwrap();
    assert!(txn.forget_artifact(key).unwrap());
    assert!(!txn.forget_artifact(key).unwrap());
    txn.commit().unwrap();
    assert!(project
        .session()
        .unwrap()
        .cross_sections(definition)
        .unwrap()
        .is_empty());
}

#[test]
fn a_component_route_references_its_materialized_cell() {
    use gdsf_types::Module;
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let mut txn = project.transaction().unwrap();
    txn.insert_cell(&gdsf_types::Cell {
        id: gdsf_types::CellId::new(0),
        name: "route.r".to_owned(),
        timestamps: [0; 12],
        elements: vec![],
        ports: vec![],
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    })
    .unwrap();
    txn.commit().unwrap();

    let mut module = Module {
        name: "c".to_owned(),
        ..Module::default()
    };
    module.layout.networks.insert(
        "n1".to_owned(),
        gdsf_types::NetGraph::between(
            gdsf_types::Terminal::Port {
                instance: "x".to_owned(),
                port: "o1".to_owned(),
            },
            gdsf_types::Terminal::Port {
                instance: "x".to_owned(),
                port: "o2".to_owned(),
            },
            vec![[50, 0]],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n1".into(),
        terminals: module.layout.networks["n1"]
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| endpoint.port().cloned())
            .collect(),
    });
    let session = project.session().unwrap();
    let mut component_routes = BTreeMap::new();
    component_routes.insert(
        "n1".to_owned(),
        gdsf_sdk::RouteMaterialization::Cell("route.r".to_owned()),
    );
    let composed = session
        .compose_layout_with(&module, "top", &component_routes)
        .unwrap()
        .expect("composed");
    assert!(composed
        .elements
        .iter()
        .any(|element| matches!(element, Element::Sref(sref) if sref.sname == "route.r")));

    // The export includes the route cell and the composed top.
    let bytes = session
        .export_layout_with(&module, "top", &component_routes)
        .unwrap()
        .expect("exported");
    let names: Vec<String> = gdsf_types::ingest(&bytes)
        .unwrap()
        .cells()
        .iter()
        .map(|cell| cell.name.clone())
        .collect();
    assert!(names.contains(&"route.r".to_owned()), "{names:?}");
    assert!(names.contains(&"top".to_owned()), "{names:?}");
}

#[test]
fn two_taps_materialize_the_junction_to_junction_edge_and_union_the_net() {
    use gdsf_types::{
        Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Endpoint, GraphEdge, Instance,
        Module, ModuleNet, NetGraph, Params, Placement, Port, Terminal,
    };
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let definition = gdsf_types::definition_id("test.four_ports");
    let terminals: Vec<_> = ["a", "b", "c", "d"]
        .into_iter()
        .map(|port| Terminal::Port {
            instance: "part".into(),
            port: port.into(),
        })
        .collect();
    let mut ports: Vec<_> = [
        ("a", [0, 0], 0.0),
        ("b", [100, 0], 180.0),
        ("c", [30, 100], 270.0),
        ("d", [70, -100], 90.0),
    ]
    .into_iter()
    .map(|(name, position, angle)| Port {
        name: name.into(),
        position,
        exact: None,
        angle,
        cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
        mirror: false,
        domain: Default::default(),
        info: Default::default(),
    })
    .collect();
    let mut incompatible = ports[0].clone();
    incompatible.name = "wide".into();
    incompatible.cross_section = gdsf_types::Profile::rectangle(1, 0, 20);
    ports.push(incompatible);
    let cell = Cell {
        id: CellId::new(0),
        name: "four_ports".into(),
        timestamps: [0; 12],
        elements: vec![],
        ports: ports.clone(),
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&DefinitionMeta::new(
        "test.four_ports",
        DefinitionKind::Primitive,
        vec![],
        CodeHash(1),
    ))
    .unwrap();
    txn.realize(definition, CodeHash(1), &Params::new(), &cell)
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
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.instance_mut("part").unwrap().layout = Some(Placement {
        origin: [0, 0],
        strans: None,
    });
    module.body.nets.push(ModuleNet {
        name: "n".into(),
        terminals: terminals.clone(),
    });
    let anchor = |terminal: &Terminal| match terminal {
        Terminal::Port { port, .. } => ports
            .iter()
            .find(|item| &item.name == port)
            .map(|p| (p.position, p.angle)),
        _ => None,
    };
    let mut graph = NetGraph::between(
        terminals[0].clone(),
        terminals[1].clone(),
        vec![],
        Some(gdsf_types::builtin_materializer_reference()),
    );
    let first = graph.split(0, 0, 0.3, &anchor).unwrap();
    let second = graph.split(1, 0, 4.0 / 7.0, &anchor).unwrap();
    assert_eq!(graph.edges[1].from, first);
    assert_eq!(graph.edges[1].to, second);
    for (terminal, junction, access) in [
        (terminals[2].clone(), first, gdsf_types::Cardinal::North),
        (terminals[3].clone(), second, gdsf_types::Cardinal::South),
    ] {
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal),
            to: junction,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(access),
        });
    }
    assert!(graph.complete(&terminals));
    module.layout.networks.insert("n".into(), graph);
    let session = project.session().unwrap();
    let composed = session.compose_layout(&module, "top").unwrap().unwrap();
    let polygons: Vec<_> = composed
        .elements
        .iter()
        .filter_map(|element| match element {
            Element::Boundary(boundary) => Some(boundary),
            _ => None,
        })
        .collect();
    assert_eq!(
        polygons.len(),
        1,
        "the branches and trunk form one polygon region"
    );
    let points: Vec<_> = polygons[0]
        .geometry
        .exterior()
        .xy
        .as_chunks::<2>()
        .0
        .iter()
        .collect();
    let area2: i64 = points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(a, b)| i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1]))
        .sum();
    assert_eq!(
        area2.abs(),
        2 * 2900,
        "overlaps at the two junctions are counted once"
    );

    for key in ["n", "n:1"] {
        let overrides = std::collections::BTreeMap::from([(
            key.into(),
            gdsf_sdk::RouteMaterialization::Placed(vec![]),
        )]);
        assert!(session
            .compose_layout_with(&module, "top", &overrides)
            .unwrap_err()
            .to_string()
            .contains("must use its polygon materializer for every edge"));
    }

    let request = session.route_materialization_request(&module, "n").unwrap();
    let expected: Vec<_> = polygons
        .into_iter()
        .cloned()
        .map(Element::Boundary)
        .collect();
    drop(session);
    let key = project
        .store_route_materialization(&request, vec![])
        .unwrap();
    assert_eq!(
        key,
        project
            .store_route_materialization(&request, vec![])
            .unwrap()
    );
    let session = project.session().unwrap();
    let cached = session
        .route_materialization(&request)
        .unwrap()
        .unwrap()
        .cell
        .unwrap();
    assert_eq!(
        cached.elements, expected,
        "stored junction union is the same geometry as composition"
    );
    let composed = session.compose_layout(&module, "top").unwrap().unwrap();
    assert_eq!(
        composed
            .elements
            .iter()
            .filter(|element| matches!(element, Element::Boundary(_)))
            .cloned()
            .collect::<Vec<_>>(),
        cached.elements
    );
    let mut renamed = module.clone();
    renamed.name = "another_circuit".into();
    renamed.body.nets[0].name = "renamed".into();
    let graph = renamed.layout.networks.remove("n").unwrap();
    renamed.layout.networks.insert("renamed".into(), graph);
    assert_eq!(
        request.key(),
        session
            .route_materialization_request(&renamed, "renamed")
            .unwrap()
            .key()
    );
    // An unrelated, unbuilt part cannot block the route's independent request.
    renamed.body.instances.push(Instance {
        name: "broken".into(),
        definition: gdsf_types::definition_id("missing"),
        params: Params::new(),
        array: Default::default(),
        headline: None,
        pinned: false,
        virtual_: false,
        schematic: None,
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    assert_eq!(
        request,
        session
            .route_materialization_request(&renamed, "renamed")
            .unwrap()
    );

    // A same-medium width change is reconciled by the built-in polygon
    // materializer at the narrowest core, not refused: the
    // existing 10-wide ports win over the added 20-wide one, so the composed
    // geometry is unchanged from the all-10 case above.
    module.body.nets[0].terminals.push(Terminal::Port {
        instance: "part".into(),
        port: "wide".into(),
    });
    let widened = session.compose_layout(&module, "top").unwrap().unwrap();
    assert_eq!(widened.elements, composed.elements);
}

#[test]
fn a_builtin_route_necks_to_the_narrowest_core() {
    use gdsf_types::{
        Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Instance, Module, ModuleNet,
        NetGraph, Params, Placement, Port, Terminal,
    };
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let definition = gdsf_types::definition_id("test.two_widths");
    let ports: Vec<Port> = [("a", [0, 0], 0.0, 20), ("b", [100, 0], 180.0, 10)]
        .into_iter()
        .map(|(name, position, angle, width)| Port {
            name: name.into(),
            position,
            exact: None,
            angle,
            cross_section: gdsf_types::Profile::rectangle(1, 0, width),
            mirror: false,
            domain: Default::default(),
            info: Default::default(),
        })
        .collect();
    let cell = Cell {
        id: CellId::new(0),
        name: "two_widths".into(),
        timestamps: [0; 12],
        elements: vec![],
        ports: ports.clone(),
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&DefinitionMeta::new(
        "test.two_widths",
        DefinitionKind::Primitive,
        vec![],
        CodeHash(1),
    ))
    .unwrap();
    txn.realize(definition, CodeHash(1), &Params::new(), &cell)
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
        layout: None,
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.instance_mut("part").unwrap().layout = Some(Placement {
        origin: [0, 0],
        strans: None,
    });
    let terminals = vec![
        Terminal::Port {
            instance: "part".into(),
            port: "a".into(),
        },
        Terminal::Port {
            instance: "part".into(),
            port: "b".into(),
        },
    ];
    module.body.nets.push(ModuleNet {
        name: "n".into(),
        terminals: terminals.clone(),
    });
    module.layout.networks.insert(
        "n".into(),
        NetGraph::between(
            terminals[0].clone(),
            terminals[1].clone(),
            vec![],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );
    let session = project.session().unwrap();
    let request = session.route_materialization_request(&module, "n").unwrap();
    assert_eq!(
        request.profile.core().unwrap().width(),
        10,
        "the narrowest core wins"
    );
    assert_eq!(
        request.ends,
        vec![[
            gdsf_types::Profile::rectangle(1, 0, 20),
            gdsf_types::Profile::rectangle(1, 0, 10)
        ]],
        "each edge keeps its own end cross-sections"
    );
    let composed = session.compose_layout(&module, "top").unwrap().unwrap();
    let widths: Vec<i32> = composed
        .elements
        .iter()
        .filter_map(|element| match element {
            Element::Boundary(boundary) => {
                let ys: Vec<i32> = boundary
                    .geometry
                    .exterior()
                    .xy
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|point| point[1])
                    .collect();
                Some(ys.iter().max().copied().unwrap_or(0) - ys.iter().min().copied().unwrap_or(0))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        widths,
        vec![10],
        "the request and the composition sweep the narrowest core"
    );
}

#[test]
fn stored_route_materializations_track_inputs_references_and_deletion() {
    use gdsf_sdk::RouteMaterializationRequest;
    use gdsf_types::*;
    let project = Project::open_memory().unwrap();
    let mut request = RouteMaterializationRequest {
        spines: vec![vec![[0, 0], [100, 0], [100, 100]]],
        profile: CrossSection::new("", vec![Band::new(1, 0, -5, 5), Band::new(2, 0, 10, 20)]),

        frames: vec![[None, None]],
        ends: vec![[
            gdsf_types::Profile::rectangle(1, 0, 10),
            gdsf_types::Profile::rectangle(1, 0, 10),
        ]],
        config: Materializer {
            name: gdsf_types::BUILTIN_MATERIALIZER.to_owned(),
            params: "{}".to_owned(),
            radius: None,
            route_spacing: None,
            width: None,
            domain: None,
            handles_junctions: true,
        },
        units: Units::default(),
        context: ContextId(0),
        consumed: vec![],
        is_builtin: true,
    };
    let key = project
        .store_route_materialization(&request, vec![])
        .unwrap();
    assert_eq!(
        key,
        project
            .store_route_materialization(&request, vec![])
            .unwrap()
    );
    let session = project.session().unwrap();
    let hit = session.route_materialization(&request).unwrap().unwrap();
    let cell = hit.cell.unwrap();
    assert_eq!(cell.elements.len(), 2, "all profile bands are preserved");
    assert_ne!(cell.bbox, Bbox::EMPTY);
    for change in [0, 1, 2, 3, 4] {
        let mut changed = request.clone();
        match change {
            0 => changed.spines[0][1][0] += 10,
            1 => changed.profile.bands[0].max += 1,
            2 => changed.config.domain = Some("optical".to_owned()),
            3 => changed.ends[0][1] = gdsf_types::Profile::rectangle(1, 0, 20),
            _ => changed.units.db_in_user *= 2.0,
        }
        assert_ne!(request.key(), changed.key());
        assert!(session.route_materialization(&changed).unwrap().is_none());
    }
    drop(session);
    let mut txn = project.transaction().unwrap();
    txn.forget_artifact(key).unwrap();
    txn.commit().unwrap();
    assert!(project
        .session()
        .unwrap()
        .route_materialization(&request)
        .unwrap()
        .is_none());
    assert_eq!(
        project
            .store_route_materialization(&request, vec![])
            .unwrap(),
        key
    );

    // A component result stores real references and their dependencies.
    let meta = DefinitionMeta::new("test.bend", DefinitionKind::Primitive, vec![], CodeHash(1));
    let mut txn = project.transaction().unwrap();
    txn.register(&meta).unwrap();
    let child = txn
        .realize(meta.id, meta.code_hash, &Params::new(), &cell)
        .unwrap();
    txn.commit().unwrap();
    let name = cell_name(&meta.name, child);
    request.config.name = "test.bend".to_owned();
    request.config.params = "{}".to_owned();
    request.config.radius = Some(20);
    request.is_builtin = false;
    let placed = Element::Sref(Sref {
        elflags: None,
        plex: None,
        sname: name,
        target: None,
        strans: Some(Strans {
            angle: 90.0,
            reflection: true,
            ..Strans::default()
        }),
        origin: [100, 200],
        props: vec![],
        exact: None,
    });
    let component_key = project
        .store_route_materialization(&request, vec![placed.clone()])
        .unwrap();
    let session = project.session().unwrap();
    let hit = session.route_materialization(&request).unwrap().unwrap();
    assert!(hit.artifact.consumed.contains(&child));
    assert!(
        matches!(&hit.cell.unwrap().elements[0], Element::Sref(s) if s.origin == [100,200] && s.strans.unwrap().reflection)
    );
    drop(session);
    // A removed child must not leave an apparently valid partial footprint.
    let mut txn = project.transaction().unwrap();
    txn.forget_artifact(child).unwrap();
    txn.commit().unwrap();
    assert!(project
        .session()
        .unwrap()
        .route_materialization(&request)
        .unwrap()
        .is_none());
    assert!(project
        .store_route_materialization(&request, vec![placed.clone()])
        .is_err());
    let mut txn = project.transaction().unwrap();
    txn.realize(meta.id, meta.code_hash, &Params::new(), &cell)
        .unwrap();
    txn.commit().unwrap();
    assert_eq!(
        project
            .store_route_materialization(&request, vec![placed])
            .unwrap(),
        component_key
    );
    project
        .register(&[DefinitionMeta {
            code_hash: CodeHash(2),
            ..meta
        }])
        .unwrap();
    assert!(project
        .session()
        .unwrap()
        .route_materialization(&request)
        .unwrap()
        .is_none());
}

#[test]
fn project_export_cell_gds_is_one_top_cell_with_its_ports() {
    use std::collections::BTreeSet;

    use gdsf_types::{Cell, CellId, Library, Port, Sref, Units};

    let rectangle = |layer: i16| {
        Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer,
            datatype: 0,
            geometry: vec![0, 0, 4000, 0, 4000, 1000, 0, 1000, 0, 0].into(),
            props: vec![],
        })
    };
    let port = |name: &str, position: [i32; 2], angle: f64| Port {
        name: name.to_owned(),
        position,
        exact: None,
        angle,
        cross_section: gdsf_types::Profile::rectangle(49, 0, 1000),
        mirror: false,
        domain: Default::default(),
        info: Default::default(),
    };
    let cell = |id: u32, name: &str, elements: Vec<Element>, ports: Vec<Port>| Cell {
        id: CellId::new(id),
        name: name.to_owned(),
        timestamps: [0; 12],
        elements,
        ports,
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    // `top` places `strip` and carries two ports; `other` is unrelated.
    let strip = cell(0, "strip", vec![rectangle(49)], vec![]);
    let other = cell(1, "other", vec![rectangle(1)], vec![]);
    let top = cell(
        2,
        "top",
        vec![Element::Sref(Sref {
            elflags: None,
            plex: None,
            sname: "strip".to_owned(),
            target: Some(CellId::new(0)),
            strans: None,
            origin: [0, 0],
            props: vec![],
            exact: None,
        })],
        vec![port("o1", [0, 500], 180.0), port("o2", [4000, 500], 0.0)],
    );
    let library = Library::from_cells(
        "chip".to_owned(),
        600,
        [0; 12],
        Units::default(),
        vec![strip, other, top],
    )
    .unwrap();
    let bytes = gdsf_types::to_gds(&library).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("chip.gdsf")).unwrap();
    project.import_gds(&bytes).unwrap();

    let exported = project.export_cell_gds("top", None).unwrap();
    let read = gdsf_types::ingest(&exported).unwrap();

    // Only the cell and what it places are written, and the cell is the one
    // top cell.
    let names: BTreeSet<&str> = read.cells().iter().map(|cell| cell.name.as_str()).collect();
    assert_eq!(names, BTreeSet::from(["strip", "top"]));
    assert_eq!(read.tops().len(), 1);
    assert_eq!(read.cell(read.tops()[0]).name, "top");

    // The kfactory port metadata is written, so the ports come back.
    let ports: Vec<(&str, [i32; 2], f64)> = read
        .cell_by_name("top")
        .unwrap()
        .ports
        .iter()
        .map(|port| (port.name.as_str(), port.position, port.angle))
        .collect();
    assert_eq!(
        ports,
        vec![("o1", [0, 500], 180.0), ("o2", [4000, 500], 0.0)]
    );

    // A cell that is not stored is reported, not written empty.
    assert!(matches!(
        project.export_cell_gds("nope", None).unwrap_err(),
        SdkError::NotFound(_)
    ));
}

/// A net whose ports carry no resolvable profile **refuses** rather than
/// sweeping at `builtin(1, 0, 0)`'s zero width.
#[test]
fn a_net_without_a_resolved_port_profile_refuses() {
    use gdsf_types::Module;
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let mut module = Module {
        name: "c".to_owned(),
        ..Module::default()
    };
    module.layout.networks.insert(
        "n1".to_owned(),
        gdsf_types::NetGraph::between(
            gdsf_types::Terminal::Port {
                instance: "x".to_owned(),
                port: "o1".to_owned(),
            },
            gdsf_types::Terminal::Port {
                instance: "x".to_owned(),
                port: "o2".to_owned(),
            },
            vec![[50, 0]],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n1".into(),
        terminals: module.layout.networks["n1"]
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| endpoint.port().cloned())
            .collect(),
    });
    let session = project.session().unwrap();
    match session.compose_layout_with(&module, "top", &BTreeMap::new()) {
        Err(SdkError::Routing(message)) => {
            assert!(message.contains("no resolved port profile"), "{message}")
        }
        _ => panic!("a profile-less net must refuse"),
    }
}

#[test]
fn compose_layout_routes_to_placed_interface_port_and_exposes_outward_angle() {
    use gdsf_types::{
        cell_name, definition_id, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Instance,
        Module, Params, Placement, Provenance,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let child_name = "components.wg";
    let child_id = definition_id(child_name);
    let meta = DefinitionMeta::new(child_name, DefinitionKind::Primitive, vec![], CodeHash(1));
    let provenance = Provenance {
        definition: child_id,
        code_hash: CodeHash(1),
        params: Params::new(),
        dependencies: vec![],
        context: gdsf_types::ContextId(0),
    };
    let child = Cell {
        id: CellId::new(0),
        name: cell_name(child_name, provenance.cell_key()),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry: vec![0, -5, 100, -5, 100, 5, 0, 5, 0, -5].into(),
            props: Vec::new(),
        })],
        ports: vec![
            gdsf_types::Port {
                name: "o1".to_owned(),
                position: [0, 0],
                exact: None,
                angle: 180.0,
                cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
                mirror: false,
                domain: gdsf_types::PortDomain::Optical,
                info: Default::default(),
            },
            gdsf_types::Port {
                name: "o2".to_owned(),
                position: [100, 0],
                exact: None,
                angle: 0.0,
                cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
                mirror: false,
                domain: Default::default(),
                info: Default::default(),
            },
        ],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&meta).unwrap();
    txn.realize(
        provenance.definition,
        provenance.code_hash,
        &provenance.params,
        &child,
    )
    .unwrap();
    txn.commit().unwrap();

    // Place `c1` at (100, 0) so `c1.o1` sits at (100, 0) facing 180° (west).
    // Place interface port `in` at (0, 0) facing 180° (west, outward from the cell),
    // with an explicit request to inherit `c1.o1`'s profile.
    // Leave interface port `out` unplaced (promoted onto `c1.o2`).
    let mut module = Module {
        name: "top".to_owned(),
        ..Module::default()
    };
    module.interface.ports.push(
        gdsf_types::PortSpec::new("in", gdsf_types::PortBinding::Inherit)
            .with_layout([0, 0], 180.0),
    );
    module.interface.ports.push(gdsf_types::PortSpec::new(
        "out",
        gdsf_types::PortBinding::rectangle(1, 0, 10),
    ));
    module.body.instances.push(Instance {
        array: Default::default(),
        name: "c1".to_owned(),
        definition: child_id,
        params: Params::new(),
        headline: None,
        virtual_: false,
        pinned: false,
        schematic: None,
        layout: Some(Placement {
            origin: [100, 0],
            strans: None,
        }),
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n_in".into(),
        terminals: vec![
            gdsf_types::Terminal::Interface("in".into()),
            gdsf_types::Terminal::Port {
                instance: "c1".into(),
                port: "o1".into(),
            },
        ],
    });
    module.body.nets.push(gdsf_types::ModuleNet {
        name: "n_out".into(),
        terminals: vec![
            gdsf_types::Terminal::Interface("out".into()),
            gdsf_types::Terminal::Port {
                instance: "c1".into(),
                port: "o2".into(),
            },
        ],
    });
    module.layout.networks.insert(
        "n_in".into(),
        gdsf_types::NetGraph::between(
            gdsf_types::Terminal::Interface("in".into()),
            gdsf_types::Terminal::Port {
                instance: "c1".into(),
                port: "o1".into(),
            },
            vec![],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );

    let session = project.session().unwrap();
    // `module_port` exposes the inward routing angle (0°, facing east into the cell).
    let routing_port = session
        .module_port(&module, &gdsf_types::Terminal::Interface("in".into()))
        .unwrap()
        .expect("placed interface port resolves");
    assert_eq!(routing_port.position, [0, 0]);
    assert_eq!(routing_port.angle, 0.0);
    assert_eq!(
        routing_port.cross_section,
        gdsf_types::Profile::rectangle(1, 0, 10)
    );
    // An unplaced (promoted) interface port still resolves to None as a route endpoint.
    assert!(session
        .module_port(&module, &gdsf_types::Terminal::Interface("out".into()))
        .unwrap()
        .is_none());

    let composed = session
        .compose_layout(&module, "top")
        .unwrap()
        .expect("composed");
    assert!(composed
        .elements
        .iter()
        .any(|element| matches!(element, Element::Boundary(_))));
    let in_port = composed
        .ports
        .iter()
        .find(|p| p.name == "in")
        .expect("placed interface port emitted");
    assert_eq!(in_port.position, [0, 0]);
    assert_eq!(in_port.angle, 180.0);
    assert_eq!(
        in_port.cross_section,
        gdsf_types::Profile::rectangle(1, 0, 10)
    );
    let out_port = composed
        .ports
        .iter()
        .find(|p| p.name == "out")
        .expect("promoted interface port emitted");
    assert_eq!(out_port.position, [200, 0]);
    assert_eq!(out_port.angle, 0.0);

    check_magnified_ports(&session, module.clone());

    // A literal is an assertion, not permission to silently substitute
    // whatever terminal happens to be first on the net.
    module.interface.ports[1].cross_section = gdsf_types::PortBinding::rectangle(1, 0, 0);
    let err = session.compose_layout(&module, "top").unwrap_err();
    assert!(err.to_string().contains("disagrees with promoted port out"));

    let terminal = gdsf_types::Terminal::Interface("in".into());
    module.interface.ports[0].cross_section = gdsf_types::PortBinding::InheritFrom {
        instance: "c1".into(),
        port: "o2".into(),
    };
    assert!(session
        .module_port(&module, &terminal)
        .unwrap_err()
        .to_string()
        .contains("missing inherited profile"));
    let mut binding = gdsf_types::PortBinding::rectangle(1, 0, 10);
    module.interface.ports[0].attributes.domain = Some(gdsf_types::PortDomain::Electrical);
    module.interface.ports[0].cross_section = binding.clone();
    for error in [
        session
            .route_materialization_request(&module, "n_in")
            .unwrap_err(),
        session.compose_layout(&module, "top").unwrap_err(),
    ] {
        assert!(
            error
                .to_string()
                .contains("incompatible route port domains"),
            "{error}"
        );
    }
    if let gdsf_types::PortBinding::Explicit(gdsf_types::CrossSectionSpec::Literal {
        dbu_m, ..
    }) = &mut binding
    {
        *dbu_m = 1e-8;
    }
    module.interface.ports[0].cross_section = binding;
    assert!(session
        .module_port(&module, &terminal)
        .unwrap_err()
        .to_string()
        .contains("incompatible profile grid"));
}

fn check_magnified_ports(session: &gdsf_sdk::Session<'_>, mut magnified: gdsf_types::Module) {
    // A promoted port and a routed interface must inherit the aperture
    // of the placed instance, including its magnification.
    magnified.body.instances[0].layout.as_mut().unwrap().strans = Some(gdsf_types::Strans {
        mag: 2.0,
        ..Default::default()
    });
    magnified.interface.ports[1].cross_section = gdsf_types::PortBinding::InheritFrom {
        instance: "c1".into(),
        port: "o2".into(),
    };
    let scaled = session
        .compose_layout(&magnified, "scaled")
        .unwrap()
        .unwrap();
    assert_eq!(scaled.ports.len(), 2);
    for port in &scaled.ports {
        assert_eq!(port.cross_section.primary().width(), 20);
    }
    assert_eq!(
        scaled
            .ports
            .iter()
            .find(|p| p.name == "out")
            .unwrap()
            .position,
        [300, 0]
    );

    // An invalid anchor cannot supply a route endpoint or place its neighbour.
    let anchor = gdsf_types::Terminal::Port {
        instance: "c1".into(),
        port: "o2".into(),
    };
    magnified.body.instances[0].layout.as_mut().unwrap().strans = Some(gdsf_types::Strans {
        mag: 0.0,
        ..Default::default()
    });
    assert!(matches!(
        session.module_port(&magnified, &anchor),
        Err(SdkError::Component(
            gdsf_sdk::ComponentError::InvalidPortScale
        ))
    ));
    let mut neighbour = magnified.body.instances[0].clone();
    neighbour.name = "c2".into();
    neighbour.layout = None;
    magnified.body.instances.push(neighbour);
    magnified.interface.ports.clear();
    magnified.layout.networks.clear();
    magnified.body.nets = vec![gdsf_types::ModuleNet {
        name: "join".into(),
        terminals: vec![
            anchor,
            gdsf_types::Terminal::Port {
                instance: "c2".into(),
                port: "o1".into(),
            },
        ],
    }];
    assert!(matches!(
        session.compose_layout(&magnified, "invalid"),
        Err(SdkError::Component(
            gdsf_sdk::ComponentError::InvalidPortScale
        ))
    ));
}

#[test]
fn a_bus_interface_and_explicit_tap_compose_to_per_wire_layout_ports_and_routes() {
    use gdsf_types::{
        BusSlice, Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Instance, Module,
        ModuleNet, NetGraph, Params, Placement, Port, PortSpec, Terminal,
    };
    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let reg_def = gdsf_types::definition_id("test.register");
    let leaf_def = gdsf_types::definition_id("test.leaf");
    let reg_ports: Vec<_> = (0..4)
        .map(|bit| Port {
            name: format!("q[{bit}]"),
            position: [0, 100 * bit],
            exact: None,
            angle: 180.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
            mirror: false,
            domain: Default::default(),
            info: Default::default(),
        })
        .collect();
    let reg_cell = Cell {
        id: CellId::new(0),
        name: "register".into(),
        timestamps: [0; 12],
        elements: vec![],
        ports: reg_ports,
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    let leaf_cell = Cell {
        id: CellId::new(0),
        name: "leaf".into(),
        timestamps: [0; 12],
        elements: vec![],
        ports: vec![Port {
            name: "in".into(),
            position: [0, 0],
            exact: None,
            angle: 0.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 10),
            mirror: false,
            domain: Default::default(),
            info: Default::default(),
        }],
        info: Default::default(),
        bbox: gdsf_types::Bbox::EMPTY,
    };
    let mut txn = project.transaction().unwrap();
    txn.put_definition(&DefinitionMeta::new(
        "test.register",
        DefinitionKind::Primitive,
        vec![],
        CodeHash(1),
    ))
    .unwrap();
    txn.put_definition(&DefinitionMeta::new(
        "test.leaf",
        DefinitionKind::Primitive,
        vec![],
        CodeHash(1),
    ))
    .unwrap();
    txn.realize(reg_def, CodeHash(1), &Params::new(), &reg_cell)
        .unwrap();
    txn.realize(leaf_def, CodeHash(1), &Params::new(), &leaf_cell)
        .unwrap();
    txn.commit().unwrap();

    let mut module = Module::default();
    module.interface.ports.push(PortSpec::new(
        "d[3:0]",
        gdsf_types::PortBinding::rectangle(1, 0, 10),
    ));
    module.body.instances.push(Instance {
        name: "r".into(),
        definition: reg_def,
        params: Params::new(),
        array: Default::default(),
        headline: None,
        pinned: false,
        virtual_: false,
        schematic: None,
        layout: Some(Placement {
            origin: [1000, 0],
            strans: None,
        }),
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.body.instances.push(Instance {
        name: "tap_load".into(),
        definition: leaf_def,
        params: Params::new(),
        array: Default::default(),
        headline: None,
        pinned: false,
        virtual_: false,
        schematic: None,
        layout: Some(Placement {
            origin: [500, 200],
            strans: None,
        }),
        relative: None,
        schematic_text_offsets: Default::default(),
        layout_text_offsets: Default::default(),
    });
    module.body.nets.push(ModuleNet {
        name: "d[3:0]".into(),
        terminals: vec![
            Terminal::Interface("d[3:0]".into()),
            Terminal::Port {
                instance: "r".into(),
                port: "q[3:0]".into(),
            },
        ],
    });
    module.body.nets.push(ModuleNet {
        name: "bit2".into(),
        terminals: vec![
            Terminal::Port {
                instance: "tap_load".into(),
                port: "in".into(),
            },
            Terminal::Tap {
                bus: "d[3:0]".into(),
                slice: BusSlice::single(2),
            },
        ],
    });
    module.layout.networks.insert(
        "d[2]".into(),
        NetGraph::between(
            Terminal::Port {
                instance: "r".into(),
                port: "q[2]".into(),
            },
            Terminal::Port {
                instance: "tap_load".into(),
                port: "in".into(),
            },
            vec![],
            Some(gdsf_types::builtin_materializer_reference()),
        ),
    );

    let session = project.session().unwrap();
    // Per-wire materialization request resolves through bus_nets.
    let req = session
        .route_materialization_request(&module, "d[2]")
        .unwrap();
    assert_eq!(req.spines.len(), 1);
    // Composition produces one physical port per wire in bus order.
    let composed = session.compose_layout(&module, "top").unwrap().unwrap();
    let placed: Vec<_> = composed
        .ports
        .iter()
        .map(|port| (port.name.as_str(), port.position))
        .collect();
    assert_eq!(
        placed,
        [
            ("d[3]", [1000, 300]),
            ("d[2]", [1000, 200]),
            ("d[1]", [1000, 100]),
            ("d[0]", [1000, 0]),
        ]
    );
}

#[test]
fn lookup_head_defers_the_recorded_circuit() {
    use gdsf_sdk::{Build, Component, HitCircuit, Output};
    use gdsf_types::{
        Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Module, Params, Pin,
        RecordedCircuit,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let name = "demo.pad";
    let meta = DefinitionMeta::new(name, DefinitionKind::Primitive, Vec::new(), CodeHash(1));
    project.register(&[meta.clone()]).unwrap();
    let cell = Cell {
        id: CellId::new(0),
        name: String::new(),
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let mut module = Module {
        name: name.to_owned(),
        ..Module::default()
    };
    module.interface.pins.push(Pin {
        name: "p".to_owned(),
        ports: vec!["o1".to_owned()],
    });
    let recorded = RecordedCircuit {
        module: module.clone(),
        names: Default::default(),
        derived_from: None,
    };
    let mut build = Build::new();
    let key = {
        let session = project.session().unwrap();
        session
            .stage(
                &mut build,
                &meta,
                &Params::new(),
                Output::Realized(cell, recorded.clone()),
                &[],
                &std::collections::HashMap::new(),
            )
            .unwrap()
    };
    project.publish(&build).unwrap();

    let session = project.session().unwrap();
    let hit = session
        .lookup_head(&Build::new(), meta.id, &Params::new())
        .unwrap()
        .unwrap();
    assert_eq!(hit.id, key);
    assert!(hit.artifact.circuit.is_none());
    let HitCircuit::Encoded(bytes) = hit.circuit.unwrap() else {
        panic!("a store hit carries the encoded circuit field");
    };
    let mut component = Component::from_cell(hit.cell.unwrap());
    assert!(component.pins().is_empty());
    component.adopt_recorded_deferred(bytes);
    assert_eq!(component.pins().len(), 1);
    assert_eq!(
        component.module(name).0.interface.pins,
        module.interface.pins
    );
    assert_eq!(component.pins(), module.interface.pins);
    assert_eq!(session.display_name(key).unwrap().as_deref(), Some("pad"));

    let call = session.call_key_for(meta.id, &Params::new()).unwrap();
    let at = session
        .lookup_head_at(&Build::new(), meta.id, call)
        .unwrap()
        .unwrap();
    assert_eq!(at.id, hit.id);
    assert_eq!(at.artifact, hit.artifact);
    let HitCircuit::Encoded(bytes) = at.circuit.unwrap() else {
        panic!("a store hit carries the encoded circuit field");
    };
    let mut direct = Component::from_cell(at.cell.unwrap());
    direct.adopt_recorded_deferred(bytes);
    assert_eq!(direct.circuit(name).0.pins, module.interface.pins);
    let full = session
        .lookup(&Build::new(), meta.id, &Params::new())
        .unwrap()
        .unwrap();
    assert_eq!(full.id, hit.id);
    assert_eq!(full.artifact.circuit, Some(recorded));
}

#[test]
fn stored_display_name_does_not_decode_the_circuit() {
    use gdsf_sdk::{Build, Output};
    use gdsf_types::{
        Cell, CellId, CodeHash, DefinitionKind, DefinitionMeta, Module, ParamSpec, ParamType,
        ParamValue, Params, Payload, RecordedCircuit,
    };

    let dir = tempfile::tempdir().unwrap();
    let project = Project::open(dir.path().join("p")).unwrap();
    let name = "demo.strip";
    let meta = DefinitionMeta::new(
        name,
        DefinitionKind::Primitive,
        vec![ParamSpec {
            name: "length".into(),
            ty: ParamType::Float,
            default: Some(ParamValue::Float(10.0)),
        }],
        CodeHash(1),
    );
    project.register(&[meta.clone()]).unwrap();
    let mut params = Params::new();
    params.set("length", ParamValue::Float(20.0));
    let cell = Cell {
        id: CellId::new(0),
        name: String::new(),
        timestamps: [0; 12],
        elements: Vec::new(),
        ports: Vec::new(),
        info: Default::default(),
        bbox: Bbox::EMPTY,
    };
    let recorded = RecordedCircuit {
        module: Module {
            name: name.to_owned(),
            ..Module::default()
        },
        names: Default::default(),
        derived_from: None,
    };
    let mut build = Build::new();
    let key = {
        let session = project.session().unwrap();
        session
            .stage(
                &mut build,
                &meta,
                &params,
                Output::Realized(cell, recorded),
                &[],
                &std::collections::HashMap::new(),
            )
            .unwrap()
    };
    project.publish(&build).unwrap();
    let session = project.session().unwrap();
    assert_eq!(
        session.display_name(key).unwrap().as_deref(),
        Some("strip_L20")
    );
    let artifact = session.artifact(key).unwrap().unwrap();
    assert_eq!(artifact.payload, Payload::Cell);
}
