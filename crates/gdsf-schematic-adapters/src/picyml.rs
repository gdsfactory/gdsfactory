//! Lowering gdsfactory's `.pic.yml`.
//!

use std::collections::BTreeMap;

use gdsf_picyml::{ComponentSpec, Instance, InstancePort, Netlist};
use gdsf_types::Setting;
use gdsf_types::{Coordinate, RelativePlacement};
use indexmap::IndexMap;

use crate::draft::{Draft, DraftInstance, DraftLink, DraftPort, DraftTerminal, Explicit};
use crate::Resolver;

/// Lowers a gdsfactory netlist.
pub(crate) fn lower(netlist: &Netlist, resolver: Option<&dyn Resolver>, units: f64) -> Draft {
    let mut draft = Draft::new();
    draft.units = units;
    draft.name = netlist
        ._extra
        .get("name")
        .and_then(Setting::as_str)
        .map(str::to_owned);

    // An instance that is an array, by name: a terminal written against one of
    // its elements (`sa1<2.0>,o2`) names that element's port.
    let mut arrayed: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (name, instance) in &netlist.instances {
        // An `array:` instance is an **array reference**: one
        // placement the instance's own placement repeats in a grid, with **no
        // wrapper cell**. It is not an array pcell — `components.array` is a
        // different component that wraps a repetition in a cell of its own.
        //
        let array = match &instance.array {
            Some(repetition) => {
                draft.report.arrays.insert(format!(
                    "{name}: {}x{}",
                    repetition.columns, repetition.rows
                ));
                arrayed.insert(name.clone(), (repetition.columns, repetition.rows));
                gdsf_types::Array {
                    columns: i16::try_from(repetition.columns).unwrap_or(i16::MAX),
                    rows: i16::try_from(repetition.rows).unwrap_or(i16::MAX),
                    column_pitch: f64::from(repetition.column_pitch),
                    row_pitch: f64::from(repetition.row_pitch),
                }
            }
            None => gdsf_types::Array::default(),
        };
        if instance.is_virtual {
            draft.report.virtual_instances.insert(name.clone());
        }
        let (component, settings) = instance_spec(instance);
        let (params, invalid) = crate::parameters(&settings);
        draft
            .report
            .invalid_parameters
            .extend(invalid.into_iter().map(|key| format!("{name}.{key}")));
        let definition = resolve_or_report(&mut draft, resolver, &component);
        draft.instances.push(DraftInstance {
            name: name.clone(),
            definition,
            params,
            array,
            skip: false,
            virtual_: instance.is_virtual,
        });
    }

    for (source, destination) in &netlist.connections {
        add_link(&mut draft, source, destination, &arrayed, true);
    }
    for (route, bundle) in &netlist.routes {
        draft.report.routing_strategies.insert(route.clone());
        for (source, destination) in &bundle.links {
            // A route's link is a net, not a placement: gdsfactory draws it
            // between ports that are already placed.
            add_route(&mut draft, route, source, destination, &arrayed);
        }
    }
    for net in &netlist.nets {
        add_link(&mut draft, &net.p1, &net.p2, &arrayed, false);
    }

    for (name, placement) in &netlist.placements {
        let parsed = parse_explicit(placement);
        // A port-name mirror is reported, while the rest of the placement
        // (position, rotation, anchors) still applies.
        if matches!(parsed, Ok((_, true))) {
            draft.report.relative_placements.insert(name.clone());
        }
        match parsed.map(|(parsed, _)| parsed) {
            Ok(Parsed::Explicit(explicit)) => {
                draft.explicit.insert(name.clone(), explicit);
            }
            Ok(Parsed::Relative(relative)) => {
                draft.report.relative_placements.insert(name.clone());
                draft.relatives.insert(name.clone(), *relative);
            }
            Ok(Parsed::Nothing) => {}
            Err(()) => {
                draft.report.relative_placements.insert(name.clone());
            }
        }
    }

    for (name, port) in &netlist.ports {
        draft.ports.push(DraftPort {
            name: name.clone(),
            terminal: Some(to_terminal(port, &arrayed)),
            cross_section: None,
            position: None,
            angle: None,
        });
    }

    draft
}

/// The head factory name and the merged parameters of one instance: the nested
/// component spec's settings plus the instance's own (gdsfactory keeps both).
pub(crate) fn instance_spec(instance: &Instance) -> (String, BTreeMap<String, Setting>) {
    let (name, mut params) = flatten(&instance.component);
    for (key, value) in &instance.settings {
        params.insert(key.clone(), value.clone());
    }
    (name, params)
}

/// The head factory name and the parameters of a component spec.
fn flatten(spec: &ComponentSpec) -> (String, BTreeMap<String, Setting>) {
    match spec {
        ComponentSpec::Named(name) => (name.clone(), BTreeMap::new()),
        ComponentSpec::Nested {
            component,
            settings,
        } => {
            let (name, mut params) = flatten(component);
            for (key, value) in settings {
                params.insert(key.clone(), value.clone());
            }
            (name, params)
        }
    }
}

/// Resolves a component name, keeping the written name as a dangling reference
/// when a resolver is present but does not know it.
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

fn to_terminal(port: &InstancePort, arrayed: &BTreeMap<String, (usize, usize)>) -> DraftTerminal {
    let (instance, port) = element_of(port, arrayed);
    DraftTerminal::Instance { instance, port }
}

/// An arrayed-instance reference (`sa1<2.0>,o2`) names **one element**: that
/// element's port, `<port>_<row>_<col>`, 1-based — the element index *is* the
/// port name. A plain `sa1,o2` is itself.
///
fn element_of(port: &InstancePort, arrayed: &BTreeMap<String, (usize, usize)>) -> (String, String) {
    let Some((base, column, row)) = split_arrayed(&port.instance) else {
        return (port.instance.clone(), port.port.clone());
    };
    let Some(&(columns, rows)) = arrayed.get(base) else {
        return (port.instance.clone(), port.port.clone());
    };
    if column >= columns || row >= rows {
        return (port.instance.clone(), port.port.clone());
    }
    (
        base.to_owned(),
        format!("{}_{}_{}", port.port, row + 1, column + 1),
    )
}

/// `sa1<2.0>` -> `("sa1", 2, 0)`: gdsfactory's `_parse_maybe_arrayed_instance`
/// (column `.` row). Anything else is not an arrayed reference.
fn split_arrayed(spec: &str) -> Option<(&str, usize, usize)> {
    let (base, index) = spec.split_once('<')?;
    let index = index.strip_suffix('>')?;
    let (column, row) = index.split_once('.')?;
    Some((base, column.parse().ok()?, row.parse().ok()?))
}

/// The port names a `.pic.yml` terminal's port part names.
///
/// gdsfactory's rule: at most one `-`, an inclusive **directional** range —
/// `o1-3` is `o1, o2, o3` and `o3-1` is `o3, o2, o1` — the prefix taken from
/// the first name's trailing digits and the suffix from the last name's leading
/// ones. A name without a dash is itself; `None` when the
/// spec is not a range gdsfactory would expand.
///
fn port_names(spec: &str) -> Option<Vec<String>> {
    let Some((first, last)) = spec.split_once('-') else {
        return Some(vec![spec.to_owned()]);
    };
    if last.contains('-') {
        return None;
    }
    let prefix = first.trim_end_matches(|c: char| c.is_ascii_digit());
    let start: usize = first[prefix.len()..].parse().ok()?;
    let suffix = last.trim_start_matches(|c: char| c.is_ascii_digit());
    let end: usize = last[..last.len() - suffix.len()].parse().ok()?;
    let step = if end >= start { 1 } else { -1 };
    let mut names = Vec::new();
    let mut index = start as i64;
    while index != end as i64 + step {
        names.push(format!("{prefix}{index}{suffix}"));
        index += step;
    }
    Some(names)
}

/// A link's **port pairs**: a directional range on either end expands into one
/// pair per port, zipped in order, as gdsfactory's `transform_connections_dict`
/// does. The net a pair becomes is named `<route>-<from>-<to>`
/// ([draft](crate::draft)), which is exactly the key the Python route runner
/// hands back — so only the expanded form can be replaced by its own route cell.
fn link_pairs(
    source: &InstancePort,
    destination: &InstancePort,
) -> Vec<(InstancePort, InstancePort)> {
    let (Some(from), Some(to)) = (port_names(&source.port), port_names(&destination.port)) else {
        return vec![(source.clone(), destination.clone())];
    };
    if from.len() != to.len() {
        // Two ranges of different lengths: leave the spec as written rather than
        // pairing the wrong ports.
        return vec![(source.clone(), destination.clone())];
    }
    from.into_iter()
        .zip(to)
        .map(|(port, anchor)| {
            (
                InstancePort::new(source.instance.clone(), port),
                InstancePort::new(destination.instance.clone(), anchor),
            )
        })
        .collect()
}

fn add_link(
    draft: &mut Draft,
    source: &InstancePort,
    destination: &InstancePort,
    arrayed: &BTreeMap<String, (usize, usize)>,
    overrides: bool,
) {
    for (source, destination) in link_pairs(source, destination) {
        let moved = to_terminal(&source, arrayed);
        let anchor = to_terminal(&destination, arrayed);
        draft.links.push(DraftLink {
            moved,
            anchor,
            places: true,
            overrides,
        });
    }
}

/// A route bundle's link: a net and a route, but not a placement.
fn add_route(
    draft: &mut Draft,
    route: &str,
    source: &InstancePort,
    destination: &InstancePort,
    arrayed: &BTreeMap<String, (usize, usize)>,
) {
    for (source, destination) in link_pairs(source, destination) {
        let moved = to_terminal(&source, arrayed);
        let anchor = to_terminal(&destination, arrayed);
        draft.links.push(DraftLink {
            moved: moved.clone(),
            anchor: anchor.clone(),
            places: false,
            overrides: false,
        });
        draft.routes.push((route.to_owned(), moved, anchor));
    }
}

/// What a `placements:` entry asks for.
enum Parsed {
    /// Nothing: no placement key at all.
    Nothing,
    /// An absolute placement of numbers.
    Explicit(Explicit),
    /// A placement with a port, a bbox edge or a coordinate that names another
    /// instance. An instance whose relative placement
    /// asks for no coordinate is placed by its connection instead.
    ///
    Relative(Box<RelativePlacement>),
}

/// An explicit placement, a relative one, or an error when a value is neither a
/// number nor an `instance,anchor` reference. The flag is set when a port-name
/// `mirror` was dropped (gdsfactory10 does not carry that axis).
fn parse_explicit(placement: &IndexMap<String, Setting>) -> Result<(Parsed, bool), ()> {
    let rotation = number_or_none(placement.get("rotation"))?.unwrap_or(0.0);
    // gdsfactory's three spellings (`read/from_yaml.py`): a bool, a **number**
    // (whose value it ignores — the mirror is about the instance's own vertical
    // line), or a port name.
    let mut port_mirror = false;
    let mirror = match placement.get("mirror") {
        None => gdsf_types::Mirror::Flag(false),
        Some(Setting::Bool(mirror)) => gdsf_types::Mirror::Flag(*mirror),
        Some(value @ (Setting::Int(_) | Setting::Float(_))) => {
            gdsf_types::Mirror::OwnAxis(value.as_f64().unwrap())
        }
        // A port name is a mirror axis gdsfactory10 does not carry: it is reported,
        // and the placement applies unmirrored.
        Some(Setting::Str(_)) => {
            port_mirror = true;
            gdsf_types::Mirror::Flag(false)
        }
        Some(_) => return Err(()),
    };
    let port = match placement.get("port") {
        None => None,
        Some(Setting::Str(port)) => Some(port.clone()),
        Some(_) => return Err(()),
    };
    let x = coordinate(placement.get("x"))?;
    let y = coordinate(placement.get("y"))?;
    let dx = coordinate(placement.get("dx"))?;
    let dy = coordinate(placement.get("dy"))?;
    let xmin = coordinate(placement.get("xmin"))?;
    let xmax = coordinate(placement.get("xmax"))?;
    let ymin = coordinate(placement.get("ymin"))?;
    let ymax = coordinate(placement.get("ymax"))?;
    let has_edge = xmin.is_some() || xmax.is_some() || ymin.is_some() || ymax.is_some();
    // A **numeric** mirror is about the instance's own placed line, which only
    // the composition can compute, so it goes the relative way even when the
    // coordinates are plain numbers ([`gdsf_types::Mirror::OwnAxis`]).
    let own_axis = matches!(mirror, gdsf_types::Mirror::OwnAxis(_));
    let relative = own_axis
        || port.is_some()
        || has_edge
        || [&x, &y, &dx, &dy]
            .iter()
            .any(|value| matches!(value, Some(Coordinate::Anchor { .. })));
    if relative {
        let relative = Parsed::Relative(Box::new(RelativePlacement {
            rotation,
            mirror,
            port,
            x,
            y,
            xmin,
            xmax,
            ymin,
            ymax,
            dx: number(dx),
            dy: number(dy),
        }));
        return Ok((relative, port_mirror));
    }
    let x = number(x);
    let y = number(y);
    let dx = number(dx);
    let dy = number(dy);
    // Only a placement that asks for nothing is nothing: a `rotation` or a
    // `mirror` alone applies at the origin, as gdsfactory's does.
    if x == 0.0
        && y == 0.0
        && dx == 0.0
        && dy == 0.0
        && rotation == 0.0
        && !mirror.is_on()
        && placement.get("x").is_none()
        && placement.get("y").is_none()
    {
        return Ok((Parsed::Nothing, port_mirror));
    }
    let explicit = Parsed::Explicit(Explicit {
        position: [x + dx, y + dy],
        rotation,
        mirror: mirror.is_on(),
    });
    Ok((explicit, port_mirror))
}

/// A coordinate's value in microns: a number, or 0 for a reference (which the
/// relative path resolves).
fn number(value: Option<Coordinate>) -> f64 {
    match value {
        Some(Coordinate::Value(value)) => value,
        _ => 0.0,
    }
}

/// A plain numeric value, `Ok(None)` when absent.
fn number_or_none(value: Option<&Setting>) -> Result<Option<f64>, ()> {
    match value {
        None => Ok(None),
        Some(value @ (Setting::Int(_) | Setting::Float(_))) => Ok(value.as_f64()),
        Some(_) => Err(()),
    }
}

/// A coordinate as written: a number, or an `instance,anchor` reference.
fn coordinate(value: Option<&Setting>) -> Result<Option<Coordinate>, ()> {
    match value {
        None => Ok(None),
        Some(value @ (Setting::Int(_) | Setting::Float(_))) => {
            value.as_f64().map(Coordinate::Value).map(Some).ok_or(())
        }
        Some(Setting::Str(text)) => match text.split_once(',') {
            Some((instance, anchor)) => Ok(Some(Coordinate::Anchor {
                instance: instance.to_owned(),
                anchor: anchor.to_owned(),
            })),
            None => Err(()),
        },
        Some(_) => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_port_range_expands_directionally() {
        assert_eq!(
            port_names("o1-3"),
            Some(vec!["o1".to_owned(), "o2".to_owned(), "o3".to_owned()])
        );
        assert_eq!(
            port_names("o3-1"),
            Some(vec!["o3".to_owned(), "o2".to_owned(), "o1".to_owned()])
        );
        // A name without a dash is itself; `o1-o3` is not a range gdsfactory
        // expands, so the caller keeps it as written.
        assert_eq!(port_names("o2"), Some(vec!["o2".to_owned()]));
        assert_eq!(port_names("o1-o3"), None);
    }

    #[test]
    fn a_link_pairs_two_ranges_in_order() {
        let pairs = link_pairs(
            &InstancePort::new("left", "o1-3"),
            &InstancePort::new("right", "o3-1"),
        );
        let ports: Vec<(&str, &str)> = pairs
            .iter()
            .map(|(from, to)| (from.port.as_str(), to.port.as_str()))
            .collect();
        assert_eq!(ports, vec![("o1", "o3"), ("o2", "o2"), ("o3", "o1")]);

        // No range (or mismatched ones) stays one pair, as written.
        assert_eq!(
            link_pairs(&InstancePort::new("a", "o1"), &InstancePort::new("b", "o2")).len(),
            1
        );
        assert_eq!(
            link_pairs(
                &InstancePort::new("a", "o1-3"),
                &InstancePort::new("b", "o2")
            )
            .len(),
            1
        );
    }
}
