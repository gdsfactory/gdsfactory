//! Direct lowering of the legacy Mosaic/Livewire model, independent of PIC YAML.
use std::collections::{BTreeMap, BTreeSet};

use gdsf_gsch::{Component, ComponentType, Document, Entry};
use gdsf_types::{
    CircuitFile, CircuitInstance, CircuitInstanceSchematic, CircuitParam, CircuitPort,
    CircuitPortSchematic, ModuleNet, Placement, PortPlacement, Strans, Terminal, Units,
};

use crate::Resolver;

/// Import diagnostics. Unsupported content is identified by source entry/field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GschReport {
    pub unknown_components: BTreeSet<String>,
    pub invalid_parameters: BTreeSet<String>,
    pub invalid_references: BTreeSet<String>,
    pub unsupported: BTreeSet<String>,
    pub unplaced: BTreeSet<String>,
    /// Named nets joined by explicit connectivity; the first name is retained.
    pub merged_net_names: BTreeSet<String>,
}

/// Choose a flat Livewire document or one schema in a multi-schema Mosaic file.
#[derive(Clone, Copy, Debug)]
pub enum GschSchema<'a> {
    Livewire,
    Mosaic(&'a str),
}

/// One selected schema and its import diagnostics.
#[derive(Clone, Debug)]
pub struct GschConversion {
    pub circuit: CircuitFile,
    pub report: GschReport,
}

/// Convert one schema without reading, realizing or writing any project files.
///
/// `schema` explicitly distinguishes Livewire IDs (which may contain `:`) from
/// Mosaic's `schema:entry` keys. Instance names use authored names, falling back
/// to entry keys. Subcircuit models remain references for the host resolver;
/// they are never flattened or loaded here.
/// Schematic grid coordinates use 60 schematic units per grid unit. Livewire physical
/// coordinates are microns in a y-down frame. Layout placement is emitted only
/// when both physical coordinates exist. Route geometry is reported, not run.
///
/// Returns an error for missing schemas, ambiguous names/aliases or invalid units.
/// Missing definitions and unsupported entries are retained/reported instead.
pub fn from_gsch(
    document: &Document,
    schema: GschSchema<'_>,
    resolver: Option<&dyn Resolver>,
    units: Units,
) -> Result<GschConversion, String> {
    if !units.dbu_per_um().is_finite() || units.dbu_per_um() <= 0.0 {
        return Err("invalid database units".into());
    }
    let entries: BTreeMap<_, _> = document
        .iter()
        .filter(|(key, _)| !key.starts_with("models:") && key.as_str() != "models")
        .filter(|(key, _)| match schema {
            GschSchema::Livewire => true,
            GschSchema::Mosaic(name) => key
                .split_once(':')
                .is_some_and(|(prefix, _)| prefix == name),
        })
        .collect();
    if matches!(schema, GschSchema::Mosaic(_)) && entries.is_empty() {
        return Err("selected Mosaic schema has no entries".into());
    }
    let mut circuit = CircuitFile::empty();
    let mut report = GschReport::default();
    for key in document
        .keys()
        .filter(|key| key.starts_with("models:") || key.as_str() == "models")
    {
        report.unsupported.insert(key.clone());
    }
    let mut aliases = BTreeMap::<String, Terminal>::new();
    let mut names = BTreeSet::new();
    let mut arrays = BTreeMap::new();
    for (&key, &entry) in &entries {
        if is_group(entry) {
            report.unsupported.insert(key.clone());
            continue;
        }
        if let Some(component) = entry.as_component() {
            let name = component
                .name
                .as_deref()
                .filter(|name| !name.is_empty())
                .unwrap_or(key)
                .to_string();
            if !names.insert(name.clone()) {
                return Err(format!("duplicate instance name {name:?}"));
            }
            let fallback = serde_json::to_value(entry.component_type().unwrap()).unwrap();
            let written = component
                .model
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback.as_str().unwrap());
            let definition = resolver
                .and_then(|resolver| resolver.resolve(written))
                .unwrap_or_else(|| {
                    report.unknown_components.insert(written.into());
                    written.into()
                });
            let params: BTreeMap<String, gdsf_types::ParamValue> = component
                .props
                .iter()
                .flatten()
                .filter_map(|(key, value)| {
                    match serde_json::from_value::<CircuitParam>(value.clone()) {
                        Ok(value) => Some((key.clone(), value.0)),
                        Err(_) => {
                            report.invalid_parameters.insert(format!("{name}.{key}"));
                            None
                        }
                    }
                })
                .collect();
            let schematic = schematic_placement(component);
            if schematic.is_none() {
                report
                    .unsupported
                    .insert(format!("{key}.schematic_placement"));
            }
            let layout = physical_placement(component, units);
            if layout.is_none() {
                report.unplaced.insert(name.clone());
            }
            let array = if let Some(array) = component.array {
                if array.columns == 0
                    || array.rows == 0
                    || !array.column_pitch.is_finite()
                    || !array.row_pitch.is_finite()
                {
                    return Err(format!("invalid array on {key:?}"));
                }
                gdsf_types::schematic::Array {
                    columns: i16::try_from(array.columns)
                        .map_err(|_| format!("array columns out of range on {key:?}"))?,
                    rows: i16::try_from(array.rows)
                        .map_err(|_| format!("array rows out of range on {key:?}"))?,
                    column_pitch: array.column_pitch,
                    row_pitch: array.row_pitch,
                }
            } else {
                Default::default()
            };
            if let Some(array) = component.array.filter(|array| !array.is_scalar()) {
                let base_ports = resolver
                    .and_then(|resolver| resolver.anchors(&definition, &params))
                    .map(|anchors| {
                        anchors
                            .into_iter()
                            .map(|anchor| anchor.port)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                arrays.insert(name.clone(), (array, base_ports));
            }
            circuit.instances.push(CircuitInstance {
                name: name.clone(),
                definition,
                params,
                array,
                virtual_: false,
                layout,
                layout_text_offsets: Default::default(),
                relative: None,
                schematic: Some(CircuitInstanceSchematic {
                    placement: schematic,
                    ..Default::default()
                }),
            });
            for alias in [
                Some(key.as_str()),
                component.id.as_deref(),
                component.name.as_deref(),
            ]
            .into_iter()
            .flatten()
            .filter(|alias| !alias.is_empty())
            {
                insert_alias(
                    &mut aliases,
                    alias,
                    Terminal::Port {
                        instance: name.clone(),
                        port: String::new(),
                    },
                )?;
            }
            if component.variant.is_some() {
                report.unsupported.insert(format!("{key}.variant"));
            }
            if component.nature.is_some() {
                report.unsupported.insert(format!("{key}.nature"));
            }
            if component.template.is_some() {
                report.unsupported.insert(format!("{key}.template"));
            }
        } else if let Entry::Port(port) = entry {
            if port.variant.as_deref() == Some("ground") {
                for alias in [Some(key.as_str()), port.id.as_deref(), port.name.as_deref()]
                    .into_iter()
                    .flatten()
                    .filter(|alias| !alias.is_empty())
                {
                    insert_alias(&mut aliases, alias, Terminal::Ground)?;
                }
                report
                    .unsupported
                    .insert(format!("{key}.ground_presentation"));
                continue;
            }
            let name = port
                .name
                .as_deref()
                .filter(|name| !name.is_empty())
                .unwrap_or(key)
                .to_string();
            if circuit.interface.iter().any(|port| port.name == name) {
                return Err(format!("duplicate interface port {name:?}"));
            }
            // Infer the cross-section through an attached, resolved instance when possible.
            let cross_section = port.attached_port.as_ref().and_then(|attached| {
                let component = entries.iter().find_map(|(key, entry)| {
                    let component = entry.as_component()?;
                    (key.as_str() == attached.component_id
                        || component.id.as_deref() == Some(&attached.component_id)
                        || component.name.as_deref() == Some(&attached.component_id))
                    .then_some(component)
                })?;
                let written = component.model.as_deref()?;
                let resolver = resolver?;
                let definition = resolver.resolve(written)?;
                let params = component
                    .props
                    .iter()
                    .flatten()
                    .filter_map(|(name, value)| {
                        serde_json::from_value::<CircuitParam>(value.clone())
                            .ok()
                            .map(|v| (name.clone(), v.0))
                    })
                    .collect();
                resolver
                    .realized(&definition, &params)
                    .into_iter()
                    .flatten()
                    .chain(resolver.anchors(&definition, &params).into_iter().flatten())
                    .find_map(|anchor| {
                        (anchor.port == attached.port_name)
                            .then_some(anchor.cross_section)
                            .flatten()
                    })
            });
            if cross_section.is_none() {
                report.unsupported.insert(format!("{key}.cross_section"));
            }
            circuit.interface.push(CircuitPort {
                attributes: Default::default(),
                name: name.clone(),
                cross_section: cross_section.unwrap_or(gdsf_types::PortBinding::Inherit),
                schematic: Some(CircuitPortSchematic {
                    placement: schematic_point([port.x, port.y]).map(|position| PortPlacement {
                        position: Some(position),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                layout: None,
                layout_text_offset: None,
            });
            for alias in [Some(key.as_str()), port.id.as_deref(), port.name.as_deref()]
                .into_iter()
                .flatten()
                .filter(|alias| !alias.is_empty())
            {
                insert_alias(&mut aliases, alias, Terminal::Interface(name.clone()))?;
            }
            if circuit
                .interface
                .last()
                .unwrap()
                .schematic
                .as_ref()
                .unwrap()
                .placement
                .is_none()
            {
                report
                    .unsupported
                    .insert(format!("{key}.schematic_placement"));
            }
            if port.nature.is_some() {
                report.unsupported.insert(format!("{key}.nature"));
            }
            if port.transform.is_some() {
                report.unsupported.insert(format!("{key}.transform"));
            }
            if port.irl_x.is_some() || port.irl_y.is_some() {
                report.unsupported.insert(format!("{key}.layout"));
            }
            if port.props.is_some() || port.variant.is_some() {
                report.unsupported.insert(format!("{key}.properties"));
            }
        }
    }
    let mut groups: Vec<(Option<String>, Vec<Terminal>)> = Vec::new();
    for (&key, &entry) in &entries {
        if is_group(entry) {
            report.unsupported.insert(key.clone());
            continue;
        }
        if let Some(component) = entry.as_component() {
            for (port, net) in component.nets.iter().flatten().collect::<BTreeMap<_, _>>() {
                add_named(&mut groups, net, terminal(&aliases, key, port, &mut report));
            }
            if let Some(attached) = &component.attached_port {
                let a = terminal(&aliases, key, "P", &mut report);
                let b = terminal(
                    &aliases,
                    &attached.component_id,
                    &attached.port_name,
                    &mut report,
                );
                add_link(&mut groups, a, b);
            }
        } else {
            match entry {
                Entry::Port(port) => {
                    for net in port
                        .nets
                        .iter()
                        .flatten()
                        .collect::<BTreeMap<_, _>>()
                        .values()
                    {
                        add_named(&mut groups, net, terminal(&aliases, key, "P", &mut report));
                    }
                    if let Some(attached) = &port.attached_port {
                        let a = terminal(&aliases, key, "P", &mut report);
                        let b = terminal(
                            &aliases,
                            &attached.component_id,
                            &attached.port_name,
                            &mut report,
                        );
                        add_link(&mut groups, a, b);
                    }
                }
                Entry::Net(net) => {
                    let name = net.name.as_deref().or(net.id.as_deref()).unwrap_or(key);
                    for port in &net.ports {
                        add_named(
                            &mut groups,
                            name,
                            terminal(&aliases, &port.component_id, &port.port_name, &mut report),
                        );
                    }
                    if net.ports.is_empty() {
                        report.unsupported.insert(format!("{key}.empty_net"));
                    }
                    if net.route_type.is_some() {
                        report.unsupported.insert(format!("{key}.routeType"));
                    }
                }
                Entry::Polyline(polyline) => {
                    let a = polyline
                        .terminals
                        .as_ref()
                        .and_then(|t| t.start.as_ref())
                        .and_then(|t| {
                            let (id, port) = t.resolve();
                            terminal(&aliases, id, port, &mut report)
                        });
                    let b = polyline
                        .terminals
                        .as_ref()
                        .and_then(|t| t.finish.as_ref())
                        .and_then(|t| {
                            let (id, port) = t.resolve();
                            terminal(&aliases, id, port, &mut report)
                        });
                    if a.is_none() || b.is_none() {
                        report.invalid_references.insert(format!("{key}.terminals"));
                    }
                    if let Some(name) = &polyline.net {
                        add_named(&mut groups, name, a);
                        add_named(&mut groups, name, b);
                    } else {
                        add_link(&mut groups, a, b);
                    }
                    report.unsupported.insert(format!("{key}.route_geometry"));
                }
                Entry::Text(text) => {
                    if let (Some(value), Some(position)) = (
                        text.extra.get("text").and_then(|v| v.as_str()),
                        schematic_point([text.x, text.y]),
                    ) {
                        circuit.schematic.notes.push(gdsf_types::schematic::Note {
                            id: key.clone(),
                            text: value.into(),
                            position,
                        });
                    } else {
                        report.unsupported.insert(key.clone());
                    }
                }
                _ => {
                    report.unsupported.insert(key.clone());
                }
            }
        }
    }
    // Legacy array ports use one-based <port>_<row>_<column> suffixes.
    // CircuitFile addresses the corresponding zero-based instance element.
    for (_, terminals) in &mut groups {
        for terminal in terminals.iter_mut() {
            if let Terminal::Port { instance, port } = terminal {
                if let Some((array, base_ports)) = arrays.get(instance) {
                    let (base, column, row) = array.port_indices(port, base_ports);
                    let base = base.to_string();
                    *instance = format!("{instance}<{column}.{row}>");
                    *port = base;
                }
            }
        }
    }
    for (_, terminals) in &mut groups {
        let mut seen = std::collections::HashSet::new();
        terminals.retain(|terminal| seen.insert(terminal.clone()));
    }
    // Explicit nets, inline nets, attachments and route endpoints all describe
    // connectivity. Merge overlapping groups to a fixed point, deterministically.
    let mut index = 0;
    while index < groups.len() {
        let mut other = index + 1;
        while other < groups.len() {
            if groups[index]
                .1
                .iter()
                .any(|terminal| groups[other].1.contains(terminal))
            {
                let (name, terminals) = groups.remove(other);
                if groups[index].0.is_none() {
                    groups[index].0 = name;
                } else if name.is_some() && groups[index].0 != name {
                    report.merged_net_names.insert(name.unwrap());
                }
                for terminal in terminals {
                    if !groups[index].1.contains(&terminal) {
                        groups[index].1.push(terminal);
                    }
                }
                other = index + 1;
            } else {
                other += 1;
            }
        }
        index += 1;
    }
    let mut used: BTreeSet<_> = groups.iter().filter_map(|(name, _)| name.clone()).collect();
    for (name, terminals) in groups {
        if terminals.is_empty() {
            continue;
        }
        let name = name.unwrap_or_else(|| {
            let mut index = 1;
            loop {
                let name = format!("n{index}");
                if used.insert(name.clone()) {
                    break name;
                }
                index += 1;
            }
        });
        circuit.nets.push(ModuleNet { name, terminals });
    }
    circuit.validate().map_err(|error| error.to_string())?;
    Ok(GschConversion { circuit, report })
}

fn is_group(entry: &Entry) -> bool {
    matches!(entry, Entry::Component(ComponentType::Other(kind), _) if kind == "group")
}

fn insert_alias(
    aliases: &mut BTreeMap<String, Terminal>,
    key: &str,
    terminal: Terminal,
) -> Result<(), String> {
    if let Some(previous) = aliases.insert(key.into(), terminal.clone()) {
        if previous != terminal {
            return Err(format!("ambiguous entry alias {key:?}"));
        }
    }
    Ok(())
}

fn terminal(
    aliases: &BTreeMap<String, Terminal>,
    id: &str,
    port: &str,
    report: &mut GschReport,
) -> Option<Terminal> {
    if port.is_empty() {
        report
            .invalid_references
            .insert(format!("{id},<empty port>"));
        return None;
    }
    match aliases.get(id) {
        Some(Terminal::Port { instance, .. }) => Some(Terminal::Port {
            instance: instance.clone(),
            port: port.into(),
        }),
        Some(terminal) => Some(terminal.clone()),
        None => {
            report.invalid_references.insert(format!("{id},{port}"));
            None
        }
    }
}

fn add_named(
    groups: &mut Vec<(Option<String>, Vec<Terminal>)>,
    name: &str,
    terminal: Option<Terminal>,
) {
    if let Some(terminal) = terminal {
        if let Some((_, terminals)) = groups
            .iter_mut()
            .find(|(key, _)| key.as_deref() == Some(name))
        {
            if !terminals.contains(&terminal) {
                terminals.push(terminal);
            }
        } else {
            groups.push((Some(name.into()), vec![terminal]));
        }
    }
}

fn add_link(
    groups: &mut Vec<(Option<String>, Vec<Terminal>)>,
    a: Option<Terminal>,
    b: Option<Terminal>,
) {
    if let (Some(a), Some(b)) = (a, b) {
        groups.push((None, if a == b { vec![a] } else { vec![a, b] }));
    }
}

fn point(at: [f64; 2], units: Units) -> Option<[i32; 2]> {
    Some([units.um_to_dbu(at[0]).ok()?, units.um_to_dbu(at[1]).ok()?])
}

// Three legacy grid units clear the editor's 120-unit symbol width and stay
// on its 20-unit snap grid. Physical layout units never set schematic spacing.
fn schematic_point(at: [f64; 2]) -> Option<[i32; 2]> {
    let scaled = at.map(|value| (value * 60.0).round());
    scaled
        .iter()
        .all(|value| value.is_finite() && *value >= i32::MIN as f64 && *value <= i32::MAX as f64)
        .then(|| scaled.map(|value| value as i32))
}

fn schematic_placement(component: &Component) -> Option<Placement> {
    let (angle, mirror) = if let Some([a, b, c, d, e, f]) = component.transform {
        // The native placement cannot represent shear, scaling or translation.
        if (a * a + b * b - 1.0).abs() > 1e-9
            || (c * c + d * d - 1.0).abs() > 1e-9
            || (a * c + b * d).abs() > 1e-9
            || e != 0.0
            || f != 0.0
        {
            return None;
        }
        (b.atan2(a).to_degrees(), a * d - b * c < 0.0)
    } else {
        (
            component.orientation.unwrap_or(0.0),
            component.mirror.unwrap_or(false),
        )
    };
    if !angle.is_finite() {
        return None;
    }
    Some(Placement {
        origin: schematic_point([component.x, component.y])?,
        strans: Some(Strans {
            angle,
            reflection: mirror,
            ..Default::default()
        }),
    })
}

// Ported from v2's component_placement, preserving its centre-to-origin math.
fn physical_placement(component: &Component, units: Units) -> Option<Placement> {
    let (x, y) = (component.irl_x?, component.irl_y?);
    let angle = component.irl_orientation.map_or_else(
        || component.orientation.unwrap_or(0.0),
        |angle| (-angle).rem_euclid(360.0),
    );
    if !angle.is_finite() {
        return None;
    }
    let mirror = component.irl_flip.or(component.mirror).unwrap_or(false);
    let local_x = component
        .bbox_xmin
        .map_or(0.0, |x| x + component.bbox_width.unwrap_or(0.0) / 2.0);
    let local_y = component
        .bbox_ymin
        .map_or(0.0, |y| y + component.bbox_height.unwrap_or(0.0) / 2.0)
        * if mirror { -1.0 } else { 1.0 };
    let (sin, cos) = angle.to_radians().sin_cos();
    Some(Placement {
        origin: point(
            [
                x - cos * local_x + sin * local_y,
                -y - sin * local_x - cos * local_y,
            ],
            units,
        )?,
        strans: Some(Strans {
            angle,
            reflection: mirror,
            ..Default::default()
        }),
    })
}
