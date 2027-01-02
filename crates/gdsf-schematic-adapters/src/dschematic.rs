//! Lowering kfactory's `Schematic`/`DSchematic`.
//!

use gdsf_dschematic::{
    Net, NetMember, Orientation, Placement, Port, Schematic, Unit, XSource, YSource,
};

use crate::draft::{Draft, DraftInstance, DraftLink, DraftPort, DraftTerminal, Explicit};
use crate::Resolver;

/// Lowers a kfactory schematic.
pub(crate) fn lower(schematic: &Schematic, resolver: Option<&dyn Resolver>, units: f64) -> Draft {
    let mut draft = Draft::new();
    draft.units = units;
    draft.name = schematic.name.clone();

    // A `DSchematic` is in microns; a `Schematic` in database units.
    let database_units = matches!(schematic.unit, Some(Unit::Dbu));
    let placement_scale = if database_units { 1.0 / units } else { 1.0 };
    let port_scale = if database_units { 1.0 } else { units };

    for (name, instance) in &schematic.instances {
        // An array reference is one placement repeated, with no wrapper cell; a
        // two-pitch-vector (`Grid`) array is not orthogonal, so it is reported
        // and left unplaced.
        let mut array = gdsf_types::Array::default();
        let mut skip = false;
        if let Some(repetition) = &instance.array {
            draft
                .report
                .arrays
                .insert(format!("{name}: {repetition:?}"));
            match repetition {
                gdsf_dschematic::Array::Regular {
                    columns,
                    rows,
                    column_pitch,
                    row_pitch,
                } => {
                    array = gdsf_types::Array {
                        columns: i16::try_from(*columns).unwrap_or(i16::MAX),
                        rows: i16::try_from(*rows).unwrap_or(i16::MAX),
                        column_pitch: *column_pitch * placement_scale,
                        row_pitch: *row_pitch * placement_scale,
                    };
                }
                gdsf_dschematic::Array::Grid { .. } => skip = true,
            }
        }
        if instance.is_virtual {
            draft.report.virtual_instances.insert(name.clone());
        }
        let definition = resolve_or_report(&mut draft, resolver, &instance.component);
        let (params, invalid) = crate::parameters(&instance.settings);
        draft
            .report
            .invalid_parameters
            .extend(invalid.into_iter().map(|key| format!("{name}.{key}")));
        draft.instances.push(DraftInstance {
            name: name.clone(),
            definition,
            params,
            array,
            skip,
            virtual_: instance.is_virtual,
        });
    }

    for net in &schematic.nets {
        match net {
            Net::Route { route, net } => {
                draft.report.routing_strategies.insert(route.clone());
                add_chain(&mut draft, net);
            }
            Net::Virtual { net, .. } | Net::Connection { net } => {
                add_chain(&mut draft, net);
            }
        }
    }

    for (name, placement) in &schematic.placements {
        match parse_explicit(placement, placement_scale) {
            Ok(Some(explicit)) => {
                draft.explicit.insert(name.clone(), explicit);
            }
            Ok(None) => {}
            Err(()) => {
                draft.report.relative_placements.insert(name.clone());
            }
        }
    }

    for (name, port) in &schematic.ports {
        let lowered = lower_port(name, port, port_scale, &mut draft);
        draft.ports.push(lowered);
    }

    draft.report.pins = schematic.pins.len();
    draft.report.constraints = schematic.constraints.len();
    draft
}

fn lower_port(name: &str, port: &Port, scale: f64, draft: &mut Draft) -> DraftPort {
    match port {
        Port::Ref(reference) => DraftPort {
            name: name.to_owned(),
            terminal: Some(DraftTerminal::Instance {
                instance: reference.instance.clone(),
                port: reference.port.clone(),
            }),
            cross_section: None,
            position: None,
            angle: None,
        },
        Port::Array(reference) => DraftPort {
            name: name.to_owned(),
            terminal: Some(DraftTerminal::Instance {
                instance: format!("{}<{}.{}>", reference.instance, reference.ia, reference.ib),
                port: reference.port.clone(),
            }),
            cross_section: None,
            position: None,
            angle: None,
        },
        Port::Explicit(explicit) => {
            let position = match (&explicit.x, &explicit.y) {
                (XSource::Coord(x), YSource::Coord(y)) => Some([x * scale, y * scale]),
                _ => {
                    draft.report.relative_placements.insert(name.to_owned());
                    None
                }
            };
            let angle = match &explicit.orientation {
                Orientation::Degrees(angle) => Some(*angle),
                Orientation::Port(_) => {
                    draft.report.relative_placements.insert(name.to_owned());
                    None
                }
            };
            DraftPort {
                name: name.to_owned(),
                terminal: None,
                cross_section: Some(explicit.cross_section.clone()),
                position,
                angle,
            }
        }
    }
}

fn resolve_or_report(
    draft: &mut Draft,
    resolver: Option<&dyn Resolver>,
    component: &str,
) -> String {
    match resolver {
        Some(resolver) => match resolver.resolve(component) {
            Some(definition) => definition,
            None => {
                draft.report.unknown_components.insert(component.to_owned());
                component.to_owned()
            }
        },
        None => component.to_owned(),
    }
}

fn to_terminal(member: &NetMember) -> DraftTerminal {
    match member {
        NetMember::Ref(reference) => DraftTerminal::Instance {
            instance: reference.instance.clone(),
            port: reference.port.clone(),
        },
        NetMember::Array(reference) => DraftTerminal::Instance {
            instance: format!("{}<{}.{}>", reference.instance, reference.ia, reference.ib),
            port: reference.port.clone(),
        },
        NetMember::Port(port) => DraftTerminal::Interface(port.name.clone()),
    }
}

/// Chains a net's members: each is attached from the previous.
fn add_chain(draft: &mut Draft, members: &[NetMember]) {
    let terminals: Vec<DraftTerminal> = members.iter().map(to_terminal).collect();
    for pair in terminals.windows(2) {
        let anchor = pair[0].clone();
        let moved = pair[1].clone();
        draft.links.push(DraftLink {
            moved,
            anchor,
            places: true,
            overrides: false,
        });
    }
}

/// An explicit placement, or an error when it names another instance.
fn parse_explicit(placement: &Placement, scale: f64) -> Result<Option<Explicit>, ()> {
    if placement.anchor.is_some() {
        return Err(());
    }
    let x = source_x(placement.x.as_ref(), scale)?;
    let y = source_y(placement.y.as_ref(), scale)?;
    let dx = placement.dx * scale;
    let dy = placement.dy * scale;
    if x.is_none() && y.is_none() && dx == 0.0 && dy == 0.0 {
        return Ok(None);
    }
    let rotation = match &placement.orientation {
        None => 0.0,
        Some(Orientation::Degrees(angle)) => *angle,
        Some(Orientation::Port(_)) => return Err(()),
    };
    Ok(Some(Explicit {
        position: [x.unwrap_or(0.0) + dx, y.unwrap_or(0.0) + dy],
        rotation,
        mirror: placement.mirror,
    }))
}

fn source_x(source: Option<&XSource>, scale: f64) -> Result<Option<f64>, ()> {
    match source {
        None => Ok(None),
        Some(XSource::Coord(value)) => Ok(Some(value * scale)),
        Some(_) => Err(()),
    }
}

fn source_y(source: Option<&YSource>, scale: f64) -> Result<Option<f64>, ()> {
    match source {
        None => Ok(None),
        Some(YSource::Coord(value)) => Ok(Some(value * scale)),
        Some(_) => Err(()),
    }
}
