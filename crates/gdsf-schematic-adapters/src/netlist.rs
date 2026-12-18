//! gdsfactory10's `CircuitFile` as the LVS comparison netlist.
//!
//! The LVS engine compares a flat [`ExtractedNetlist`] (instances by name and
//! component, pairwise nets, top-level ports). This projects a circuit onto it
//! directly — no `.pic.yml` round-trip — so an LVS engine need not depend on
//! this crate and the projection stays wasm-safe.
//!

use std::collections::{BTreeMap, HashSet};

use indexmap::IndexMap;

use gdsf_netlist::{
    simplify_cell_name, ExtractedNetlist, InstancePort, Net, Schematic, SchematicPlacements,
    HIERARCHY_SEPARATOR,
};
use gdsf_types::{
    parse_cell_name, CircuitFile, DefinitionId, Params, RecordedCircuit, Terminal, Transform, Units,
};

// A physical array is one reference in the circuit but one comparison
// instance per placement. Its terminal suffix is one-based row/column;
// layout extraction names instances by zero-based column/row.
fn element_name(base: &str, array: gdsf_types::Array, column: i16, row: i16) -> String {
    if array.is_single() {
        base.to_owned()
    } else {
        format!("{base}<{}.{}>", column - 1, row - 1)
    }
}

fn element_transforms(circuit: &CircuitFile, scale: f64) -> BTreeMap<String, Transform> {
    let mut transforms = BTreeMap::new();
    for instance in &circuit.instances {
        let Some(place) = instance
            .layout
            .as_ref()
            .or_else(|| instance.schematic.as_ref()?.placement.as_ref())
        else {
            continue;
        };
        let base = Transform::from_strans(&place.strans.unwrap_or_default(), place.origin);
        let array = instance.array;
        let [dx, dy] = array.pitch_in_dbu(scale);
        for (row, column) in array.elements() {
            let at = base.apply_f([f64::from(column - 1) * dx, f64::from(row - 1) * dy]);
            transforms.insert(
                element_name(&instance.name, array, column, row),
                Transform { t: at, ..base },
            );
        }
    }
    transforms
}

/// The comparison netlist for a circuit.
///
/// Each `CircuitInstance` becomes `name -> component`, each net's instance
/// terminals are chained pairwise, and an interface terminal names the
/// instance port it lands on. A component name is simplified the way layout
/// extraction simplifies a cell name, so the two sides compare equal.
#[must_use]
pub fn circuit_netlist(circuit: &CircuitFile) -> ExtractedNetlist {
    // Per-wire consumers see an iterated instance as its copies.
    let blasted = circuit.with_iterated_copies();
    let circuit = &blasted;
    let instances: IndexMap<String, String> = circuit
        .instances
        .iter()
        .flat_map(|instance| {
            instance.array.elements().map(move |(row, column)| {
                (
                    element_name(&instance.name, instance.array, column, row),
                    simplify_cell_name(&instance.definition),
                )
            })
        })
        .collect();

    let mut nets: Vec<Net> = Vec::new();
    let mut ports: IndexMap<String, InstancePort> = IndexMap::new();
    // A netlist is per wire: buses and taps expand once via `bus_nets`.
    for net in &gdsf_types::bus_nets(&circuit.nets) {
        let mut members: Vec<InstancePort> = Vec::new();
        let mut interface: Option<String> = None;
        for terminal in &net.terminals {
            match terminal {
                Terminal::Port { instance, port } => {
                    let array = circuit
                        .instance(instance)
                        .map(|i| i.array)
                        .unwrap_or_default();
                    let (child, column, row) = array.element_port(port).unwrap_or((port, 1, 1));
                    members.push(InstancePort::new(
                        element_name(instance, array, column, row),
                        child,
                    ));
                }
                Terminal::Interface(name) if interface.is_none() => {
                    interface = Some(name.clone());
                }
                Terminal::Interface(_)
                | Terminal::Open
                | Terminal::Ground
                | Terminal::Global(_)
                | Terminal::Tap { .. } => {}
            }
        }
        if let (Some(name), Some(first)) = (interface.as_ref(), members.first()) {
            let source = circuit
                .interface
                .iter()
                .find(|spec| spec.name == *name)
                .and_then(|spec| {
                    members
                        .iter()
                        .find(|p| spec.cross_section.accepts_source(&p.instance, &p.port))
                })
                .unwrap_or(first);
            ports.insert(name.clone(), source.clone());
        }
        for pair in members.windows(2) {
            nets.push(Net {
                p1: pair[0].clone(),
                p2: pair[1].clone(),
            });
        }
    }

    ExtractedNetlist {
        instances,
        nets,
        ports,
    }
}

/// The layout placements of a circuit, in microns, keyed by instance name.
///
/// The **layout** facet is the physical placement composed into the realized
/// cell, so it is what the layout extraction's positions match; the schematic
/// facet is only the editor's drawing. A layout placement is preferred, with
/// the schematic one as a fallback.
#[must_use]
pub fn circuit_placements(circuit: &CircuitFile, units: Units) -> SchematicPlacements {
    // Per-wire consumers see an iterated instance as its copies.
    let blasted = circuit.with_iterated_copies();
    let circuit = &blasted;
    let dbu_per_um = units.dbu_per_um();
    element_transforms(circuit, dbu_per_um)
        .into_iter()
        .map(|(name, at)| (name, (at.t[0] / dbu_per_um, at.t[1] / dbu_per_um)))
        .collect()
}

/// The schematic a flat LVS run compares: the circuit's netlist and
/// placements, with no hierarchy to expand.
#[must_use]
pub fn circuit_schematic(circuit: &CircuitFile, units: Units) -> Schematic {
    Schematic {
        netlist: circuit_netlist(circuit),
        placements: circuit_placements(circuit, units),
        cells_to_expand: std::collections::HashSet::new(),
    }
}

/// The circuit a layout store cell name belongs to: the qualified name before
/// a `$<key>` suffix.
fn circuit_name_of(component: &str) -> &str {
    parse_cell_name(component).map_or(component, |(name, _)| name)
}

/// The comparison netlist of a circuit, with each instance's component
/// resolved to the layout's store cell name.
fn resolved_netlist(
    circuit: &CircuitFile,
    resolve: &impl Fn(DefinitionId, &Params, &str) -> Option<String>,
) -> ExtractedNetlist {
    let module = circuit.to_module("lvs");
    let mut resolved = circuit.clone();
    for (instance, module_instance) in resolved
        .instances
        .iter_mut()
        .zip(module.body.instances.iter())
    {
        let qualified = instance.definition.clone();
        if let Some(layout_name) = resolve(
            module_instance.definition,
            &module_instance.params,
            &qualified,
        ) {
            instance.definition = simplify_cell_name(&layout_name);
        }
    }
    circuit_netlist(&resolved)
}

/// The gdsfactory10 hierarchy flattener: it expands instances that are themselves
/// circuits, prefixes their children with [`gdsf_netlist::HIERARCHY_SEPARATOR`],
/// composes their global placements, and records the child cell names to expand
/// on the layout side.
#[derive(Default)]
struct Flat {
    instances: IndexMap<String, String>,
    nets: Vec<Net>,
    ports: IndexMap<String, InstancePort>,
    placements: SchematicPlacements,
    cells_to_expand: HashSet<String>,
}

impl Flat {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        netlist: &ExtractedNetlist,
        circuit: &CircuitFile,
        prefix: &str,
        parent: Transform,
        circuits: &BTreeMap<String, CircuitFile>,
        netlists: &BTreeMap<String, ExtractedNetlist>,
        depth: usize,
        dbu_per_um: f64,
    ) {
        if depth > 32 {
            return;
        }
        let placements = element_transforms(circuit, dbu_per_um);
        for (name, component) in &netlist.instances {
            let full = format!("{prefix}{name}");
            let child_transform =
                parent.compose(placements.get(name).unwrap_or(&Transform::IDENTITY));
            let global = child_transform.t;
            self.placements.insert(
                full.clone(),
                (global[0] / dbu_per_um, global[1] / dbu_per_um),
            );

            let child = circuit_name_of(component);
            if let (Some(child_circuit), Some(child_netlist)) =
                (circuits.get(child), netlists.get(child))
            {
                self.cells_to_expand.insert(component.clone());
                self.add(
                    child_netlist,
                    child_circuit,
                    &format!("{full}{HIERARCHY_SEPARATOR}"),
                    child_transform,
                    circuits,
                    netlists,
                    depth + 1,
                    dbu_per_um,
                );
                continue;
            }
            self.instances.insert(full, component.clone());
        }

        for net in &netlist.nets {
            self.nets.push(Net {
                p1: self.resolve(netlist, &net.p1, prefix, netlists),
                p2: self.resolve(netlist, &net.p2, prefix, netlists),
            });
        }
        for (port, instance_port) in &netlist.ports {
            self.ports.insert(
                port.clone(),
                self.resolve(netlist, instance_port, prefix, netlists),
            );
        }
    }

    /// Resolve a port through the child circuit's interface to the concrete
    /// instance port it names.
    fn resolve(
        &self,
        netlist: &ExtractedNetlist,
        instance_port: &InstancePort,
        prefix: &str,
        netlists: &BTreeMap<String, ExtractedNetlist>,
    ) -> InstancePort {
        let full = format!("{prefix}{}", instance_port.instance);
        if let Some(component) = netlist.instances.get(&instance_port.instance) {
            if let Some(child) = netlists.get(circuit_name_of(component)) {
                if let Some(inner) = child.ports.get(&instance_port.port) {
                    return self.resolve(
                        child,
                        inner,
                        &format!("{full}{HIERARCHY_SEPARATOR}"),
                        netlists,
                    );
                }
            }
        }
        InstancePort::new(full, instance_port.port.clone())
    }
}

/// Flatten `top` and its child circuits into one schematic, expanding every
/// instance that names a circuit in `circuits`.
///
/// This mirrors the upstream engine's `flatten_recursive`: the schematic side
/// becomes one netlist with prefixed instance names, and `cells_to_expand`
/// names the layout cells the extraction must expand to match. Placements are
/// composed so instance mapping still works by position. A definition the map
/// does not hold stays a leaf.
#[must_use]
pub fn flatten_circuits(
    top: &CircuitFile,
    circuits: &BTreeMap<String, CircuitFile>,
    resolve: &impl Fn(DefinitionId, &Params, &str) -> Option<String>,
    units: Units,
) -> Schematic {
    let dbu_per_um = units.dbu_per_um();
    let mut netlists: BTreeMap<String, ExtractedNetlist> = BTreeMap::new();
    for (name, circuit) in circuits {
        netlists.insert(name.clone(), resolved_netlist(circuit, resolve));
    }
    let top_netlist = resolved_netlist(top, resolve);

    let mut flat = Flat::default();
    flat.add(
        &top_netlist,
        top,
        "",
        Transform::IDENTITY,
        circuits,
        &netlists,
        0,
        dbu_per_um,
    );
    Schematic {
        netlist: ExtractedNetlist {
            instances: flat.instances,
            nets: flat.nets,
            ports: flat.ports,
        },
        placements: flat.placements,
        cells_to_expand: flat.cells_to_expand,
    }
}

///
/// The circuit names a definition (`demo.waveguides.straight.straight`); the
/// GDS `SREF` names the store cell (`…$<key>`). `resolve` turns an instance's
/// definition and parameters into that store cell name (through the store); a
/// definition it cannot resolve keeps the circuit's own name.
/// # Errors
///
/// Returns the [`CircuitFile::from_recorded`] error when the record cannot
/// name one of its definitions or carries invalid bus nets.
pub fn layout_schematic(
    recorded: &RecordedCircuit,
    resolve: impl Fn(DefinitionId, &Params, &str) -> Option<String>,
) -> Result<CircuitFile, gdsf_types::CircuitError> {
    let mut circuit = CircuitFile::from_recorded(recorded)?;
    let module = circuit.to_module("lvs");
    for (instance, module_instance) in circuit
        .instances
        .iter_mut()
        .zip(module.body.instances.iter())
    {
        let qualified = recorded
            .names
            .get(&module_instance.definition)
            .cloned()
            .unwrap_or_else(|| instance.definition.clone());
        if let Some(layout_name) = resolve(
            module_instance.definition,
            &module_instance.params,
            &qualified,
        ) {
            // A layout cell name is simplified when it is extracted, so name it
            // that way here too.
            instance.definition = simplify_cell_name(&layout_name);
        }
    }
    Ok(circuit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdsf_types::{CircuitInstance, ModuleNet, Placement};

    fn circuit(instance_def: &str, at: [i32; 2]) -> CircuitFile {
        let mut circuit = CircuitFile::empty();
        circuit.instances = vec![CircuitInstance {
            array: Default::default(),
            name: "a".to_owned(),
            definition: instance_def.to_owned(),
            params: Default::default(),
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
            origin: at,
            strans: None,
        });
        circuit
    }

    /// The child places two straights; the top places the child.
    #[test]
    fn comparison_expands_array_positions_and_element_ports() {
        let mut file = circuit("pad", [1000, 2000]);
        file.instances[0].array = gdsf_types::Array {
            columns: 3,
            rows: 2,
            column_pitch: 10.0,
            row_pitch: 30.0,
        };
        file.nets.push(ModuleNet {
            name: "out".into(),
            terminals: vec![
                Terminal::Interface("out".into()),
                Terminal::Port {
                    instance: "a".into(),
                    port: "e3_2_3".into(),
                },
            ],
        });
        let flat = flatten_circuits(&file, &BTreeMap::new(), &resolve, Units::default());
        assert_eq!(flat.netlist.instances.len(), 6);
        assert_eq!(flat.netlist.ports["out"], InstancePort::new("a<2.1>", "e3"));
        assert_eq!(flat.placements["a<2.1>"], (21.0, 32.0));
        assert_eq!(flat.placements, circuit_placements(&file, Units::default()));
    }

    fn top_and_child() -> (CircuitFile, BTreeMap<String, CircuitFile>) {
        let leaf = |name: &str, at: [i32; 2]| {
            (
                name.to_owned(),
                CircuitInstance {
                    array: Default::default(),
                    name: name.to_owned(),
                    definition: "demo.straight".to_owned(),
                    params: Default::default(),
                    virtual_: false,
                    layout: None,
                    layout_text_offsets: Default::default(),
                    relative: None,
                    schematic: None,
                },
                at,
            )
        };
        let (a_name, a, a_at) = leaf("a", [0, 0]);
        let (b_name, b, b_at) = leaf("b", [10_000, 0]);

        let mut child = CircuitFile::empty();
        child.instances = vec![a, b];
        child.nets = vec![
            ModuleNet {
                name: "n".to_owned(),
                terminals: vec![
                    Terminal::Port {
                        instance: a_name.clone(),
                        port: "o2".to_owned(),
                    },
                    Terminal::Port {
                        instance: b_name.clone(),
                        port: "o1".to_owned(),
                    },
                ],
            },
            ModuleNet {
                name: "i1".to_owned(),
                terminals: vec![
                    Terminal::Interface("o1".to_owned()),
                    Terminal::Port {
                        instance: a_name.clone(),
                        port: "o1".to_owned(),
                    },
                ],
            },
            ModuleNet {
                name: "i2".to_owned(),
                terminals: vec![
                    Terminal::Interface("o2".to_owned()),
                    Terminal::Port {
                        instance: b_name.clone(),
                        port: "o2".to_owned(),
                    },
                ],
            },
        ];
        child
            .instance_mut(&a_name.clone())
            .unwrap()
            .schematic
            .get_or_insert_with(Default::default)
            .placement = Some(Placement {
            origin: a_at,
            strans: None,
        });
        child
            .instance_mut(&b_name.clone())
            .unwrap()
            .schematic
            .get_or_insert_with(Default::default)
            .placement = Some(Placement {
            origin: b_at,
            strans: None,
        });

        let mut top = CircuitFile::empty();
        top.instances = vec![CircuitInstance {
            array: Default::default(),
            name: "c1".to_owned(),
            definition: "demo.circuits.child".to_owned(),
            params: Default::default(),
            virtual_: false,
            layout: None,
            layout_text_offsets: Default::default(),
            relative: None,
            schematic: None,
        }];
        top.nets = vec![ModuleNet {
            name: "t".to_owned(),
            terminals: vec![
                Terminal::Interface("o1".to_owned()),
                Terminal::Port {
                    instance: "c1".to_owned(),
                    port: "o1".to_owned(),
                },
            ],
        }];
        top.instance_mut("c1")
            .unwrap()
            .schematic
            .get_or_insert_with(Default::default)
            .placement = Some(Placement {
            origin: [100_000, 0],
            strans: None,
        });

        let mut circuits = BTreeMap::new();
        circuits.insert("demo.circuits.child".to_owned(), child);
        (top, circuits)
    }

    fn resolve(_definition: DefinitionId, _params: &Params, qualified: &str) -> Option<String> {
        match qualified {
            "demo.straight" => Some("demo.straight$fedcba9876543210".to_owned()),
            "demo.circuits.child" => Some("demo.circuits.child$0123456789abcdef".to_owned()),
            _ => None,
        }
    }

    #[test]
    fn flattening_expands_a_child_circuit_and_its_placements() {
        let (top, circuits) = top_and_child();
        let schematic = flatten_circuits(&top, &circuits, &resolve, Units::default());
        // Simplified, like the projection: the extraction compares a
        // simplified cell name, so the expansion set holds one too.
        assert!(
            schematic.cells_to_expand.contains("demo.circuits.child"),
            "{:?}",
            schematic.cells_to_expand
        );
        // Simplified: a store key is a hash, not a component name, so the
        // netlist names the same component the layout's extraction does.
        assert_eq!(schematic.netlist.instances["c1~a"], "demo.straight");
        assert_eq!(schematic.netlist.instances["c1~b"], "demo.straight");
        assert_eq!(schematic.netlist.instances.len(), 2);
        // The child's internal net survives, prefixed.
        assert!(schematic.netlist.nets.iter().any(|net| {
            net.p1 == InstancePort::new("c1~a", "o2") && net.p2 == InstancePort::new("c1~b", "o1")
        }));
        // The top interface resolves through the child's interface ports.
        assert_eq!(
            schematic.netlist.ports["o1"],
            InstancePort::new("c1~a", "o1")
        );
        // Placements compose to global microns.
        assert_eq!(schematic.placements["c1"], (100.0, 0.0));
        assert_eq!(schematic.placements["c1~a"], (100.0, 0.0));
        assert_eq!(schematic.placements["c1~b"], (110.0, 0.0));
    }

    #[test]
    fn a_bus_with_explicit_taps_flattens_to_one_net_per_wire() {
        let leaf = |name: &str| CircuitInstance {
            array: Default::default(),
            name: name.to_owned(),
            definition: "demo.straight".to_owned(),
            params: Default::default(),
            virtual_: false,
            layout: None,
            layout_text_offsets: Default::default(),
            relative: None,
            schematic: None,
        };
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.to_owned(),
            port: p.to_owned(),
        };
        let mut child = CircuitFile::empty();
        child.interface = vec![gdsf_types::PortSpec::new(
            "d[3:0]",
            gdsf_types::PortBinding::rectangle(1, 0, 500),
        )
        .into()];
        child.instances = vec![leaf("r")];
        child.nets = vec![ModuleNet {
            name: "d[3:0]".to_owned(),
            terminals: vec![
                Terminal::Interface("d[3:0]".to_owned()),
                port("r", "i[3:0]"),
            ],
        }];

        let mut top = CircuitFile::empty();
        top.instances = vec![
            CircuitInstance {
                definition: "demo.circuits.child".to_owned(),
                ..leaf("c1")
            },
            leaf("lo"),
            leaf("hi"),
        ];
        top.nets = vec![
            ModuleNet {
                name: "bus[3:0]".to_owned(),
                terminals: vec![port("c1", "d[3:0]")],
            },
            ModuleNet {
                name: "lo_tap".to_owned(),
                terminals: vec![
                    port("lo", "q[1:0]"),
                    Terminal::Tap {
                        bus: "bus[3:0]".to_owned(),
                        slice: "1:0".parse().unwrap(),
                    },
                ],
            },
            ModuleNet {
                name: "hi_tap".to_owned(),
                terminals: vec![
                    port("hi", "q[1:0]"),
                    Terminal::Tap {
                        bus: "bus[3:0]".to_owned(),
                        slice: "3:2".parse().unwrap(),
                    },
                ],
            },
        ];
        let mut circuits = BTreeMap::new();
        circuits.insert("demo.circuits.child".to_owned(), child);
        let schematic = flatten_circuits(&top, &circuits, &resolve, Units::default());
        let joined = |a: InstancePort, b: InstancePort| {
            schematic
                .netlist
                .nets
                .iter()
                .any(|net| (net.p1 == a && net.p2 == b) || (net.p1 == b && net.p2 == a))
        };
        assert!(
            joined(
                InstancePort::new("c1~r", "i[0]"),
                InstancePort::new("lo", "q[0]")
            ),
            "{:?}",
            schematic.netlist.nets
        );
        assert!(
            joined(
                InstancePort::new("c1~r", "i[3]"),
                InstancePort::new("hi", "q[1]")
            ),
            "{:?}",
            schematic.netlist.nets
        );
        assert_eq!(
            schematic.netlist.nets.len(),
            4,
            "{:?}",
            schematic.netlist.nets
        );
    }

    #[test]
    fn a_flat_circuit_flattens_to_itself() {
        let flat = circuit("demo.straight", [0, 0]);
        let schematic = flatten_circuits(&flat, &BTreeMap::new(), &resolve, Units::default());
        assert!(schematic.cells_to_expand.is_empty());
        assert_eq!(schematic.netlist.instances["a"], "demo.straight");
        assert_eq!(schematic.placements["a"], (0.0, 0.0));
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use gdsf_types::Placement;

    #[test]
    fn the_layout_facet_placement_wins() {
        let mut circuit = CircuitFile::empty();
        circuit.instances = vec![gdsf_types::CircuitInstance {
            array: Default::default(),
            name: "a".to_owned(),
            definition: "demo.straight".to_owned(),
            params: Default::default(),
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
            origin: [1_000, 2_000],
            strans: None,
        });
        circuit.instance_mut("a").unwrap().layout = Some(Placement {
            origin: [10_000, 20_000],
            strans: None,
        });
        assert_eq!(
            circuit_placements(&circuit, Units::default())["a"],
            (10.0, 20.0)
        );
    }
}
