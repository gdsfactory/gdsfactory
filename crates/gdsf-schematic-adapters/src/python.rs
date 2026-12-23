//! Generating a pcell from a [`CircuitFile`] as Python construction code.
//!
//! The projection is the counterpart of the netlist exporters: the circuit file
//! is the source, and the output is ordinary gdsfactory10 source that builds the same
//! component — an `add_ref` per placed instance, an `add_port` per interface
//! port, and a `gf.route` per layout route. References to project factories
//! (a cell or cross-section parameter, a route's materializer branches) are
//! emitted as calls to the factory itself, imported from its module; the
//! generated file never names the circuit's JSON at runtime.
//!
//! What the transcription cannot carry is reported, never silently dropped
//! (the "total, but reported" rule): an `Open` route terminal, a
//! route end that resolves to no port, and an interface port that lands on
//! none.
//!

use std::collections::{BTreeMap, BTreeSet};

use crate::ExportReport;
use gdsf_types::{
    CircuitFile, Endpoint, ParamValue, Reference, Terminal, Units, BUILTIN_MATERIALIZER,
};

/// The reserved definition name of the built-in layer + width cross-section.
const BUILTIN_CROSS_SECTION: &str = "gdsf.builtin.rect";

/// The generated source for `circuit`, as a module defining `function_name` and
/// pointing its `schematic` path at `circuit_name`. The second value says what
/// the projection could not carry; the same notes are in the generated header.
///
#[must_use]
pub fn to_python(
    circuit: &CircuitFile,
    circuit_name: &str,
    function_name: &str,
    units: Units,
) -> (String, ExportReport) {
    // Each copy of an iterated instance is placed on its own.
    let blasted = circuit.with_iterated_copies();
    let circuit = &blasted;
    let dbu_per_um = units.dbu_per_um();
    let mut report = ExportReport::default();
    let mut notes: Vec<String> = Vec::new();

    // One Python variable per instance name; sanitized so dots and dashes read
    // as identifiers, deduplicated so two odd names cannot collide.
    let mut used: BTreeSet<String> = ["component", "gdsf", function_name]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut vars: BTreeMap<String, String> = BTreeMap::new();
    for instance in &circuit.instances {
        let mut var = sanitize(&instance.name);
        while !used.insert(var.clone()) {
            var.push('_');
        }
        vars.insert(instance.name.clone(), var);
    }

    // Every referenced factory, including nested cell/cross-section parameters,
    // so the file imports exactly the attributes it calls.
    let mut factories: BTreeSet<String> = BTreeSet::new();
    for terminal in &circuit.interface {
        if let gdsf_types::PortBinding::Explicit(gdsf_types::CrossSectionSpec::Factory(r)) =
            &terminal.cross_section
        {
            collect_factories_reference(r, &mut factories);
        }
    }
    for instance in &circuit.instances {
        if module_of(&instance.definition).is_some() {
            factories.insert(instance.definition.clone());
        }
        for value in instance.params.values() {
            collect_factories_param(value, &mut factories);
        }
    }
    for graph in circuit.layout.networks.values() {
        if let Some(materializer) = &graph.materializer {
            collect_factories_config(materializer, &mut factories);
        }
    }

    // Import factory attributes directly: a package may re-export a function
    // with the same name as its module, hiding dotted module attribute access.
    let aliases: BTreeMap<String, String> = factories
        .into_iter()
        .map(|definition| {
            let mut alias = definition.rsplit_once('.').unwrap().1.to_owned();
            while !used.insert(alias.clone()) {
                alias.push('_');
            }
            (definition, alias)
        })
        .collect();

    // A placed interface port sits at its explicit layout coordinate and
    // outward orientation; an unplaced one (scalar or bus) is
    // promoted per wire onto the instance port its wire net joins.
    let expanded_nets = gdsf_types::bus_nets(&circuit.nets);
    let placed_interfaces: BTreeMap<String, gdsf_types::LayoutPortPlacement> = circuit
        .interface
        .iter()
        .flat_map(|spec| {
            let layout = spec.layout;
            gdsf_types::wires(&spec.name)
                .into_iter()
                .filter_map(move |wire| Some((wire, layout?)))
        })
        .collect();
    let mut interface_partner: BTreeMap<String, (String, String)> = BTreeMap::new();
    for spec in &circuit.interface {
        for wire in gdsf_types::wires(&spec.name) {
            match partner_of(&expanded_nets, &wire, &spec.cross_section) {
                Some((instance, port)) => {
                    interface_partner.insert(wire, (instance, port));
                }
                None if !placed_interfaces.contains_key(&wire) => {
                    report.unlinked_ports += 1;
                    notes.push(format!("interface port {wire} lands on no instance port"));
                }
                None => {}
            }
        }
    }

    // Placed instances, in file order; an unplaced instance contributes nothing
    // (the composer skips it) and is left as a comment.
    let placed: BTreeSet<String> = circuit
        .layout_placements()
        .map(|(name, _)| name.clone())
        .collect();

    // --- The body (built first, so its notes reach the header) ------------
    let mut body = String::new();
    body.push_str(&format!(
        "    component = gf.Component({})\n",
        py_str(function_name)
    ));

    for instance in &circuit.instances {
        if !placed.contains(&instance.name) {
            body.push_str(&format!(
                "\n    # {} has no layout placement; skipped.\n",
                instance.name
            ));
            continue;
        }
        let placement = instance.layout.as_ref().unwrap();
        let definition = factory_call(
            &instance.definition,
            instance
                .params
                .iter()
                .map(|(name, value)| (name.clone(), param_value(value, 12, &aliases, dbu_per_um)))
                .collect(),
            8,
            &aliases,
            dbu_per_um,
        );
        let mut args: Vec<(String, String)> = vec![
            (
                "x".to_owned(),
                fmt_f64(microns(placement.origin[0], dbu_per_um)),
            ),
            (
                "y".to_owned(),
                fmt_f64(microns(placement.origin[1], dbu_per_um)),
            ),
        ];
        if let Some(strans) = placement.strans {
            if strans.angle != 0.0 {
                args.push(("angle".to_owned(), fmt_f64(strans.angle)));
            }
            if strans.reflection {
                args.push(("reflection".to_owned(), "True".to_owned()));
            }
            if strans.mag != 1.0 {
                args.push(("mag".to_owned(), fmt_f64(strans.mag)));
            }
        }
        args.push(("name".to_owned(), py_str(&instance.name)));
        let var = &vars[&instance.name];
        body.push_str(&format!(
            "\n    {var} = component.add_ref(\n        {definition},\n{}    )\n",
            render_kwargs(&args, 8)
        ));
    }

    for spec in &circuit.interface {
        for wire in gdsf_types::wires(&spec.name) {
            let explicit = match &spec.cross_section {
                gdsf_types::PortBinding::Explicit(xs) => {
                    Some(reference_call(&xs.reference(), 8, &aliases, dbu_per_um))
                }
                _ => None,
            };
            let mut overrides = Vec::new();
            if let Some(domain) = spec.attributes.domain {
                overrides.push(("domain".to_owned(), py_str(domain.name())));
            }
            if let Some(mirror) = spec.attributes.mirror {
                overrides.push((
                    "mirror".to_owned(),
                    if mirror { "True" } else { "False" }.to_owned(),
                ));
            }
            if !spec.attributes.info.is_empty() {
                let port = serde_json::to_value(spec).expect("validated circuit terminal");
                overrides.push(("info".to_owned(), json_literal(&port["info"])));
                if let Some(kind) = port["info"]["port_type"].as_str() {
                    overrides.push(("port_type".to_owned(), py_str(kind)));
                }
            }
            if let Some(layout_pos) = spec.layout {
                let mut args = vec![
                    (
                        "center".to_owned(),
                        format!(
                            "({}, {})",
                            fmt_f64(microns(layout_pos.position[0], dbu_per_um)),
                            fmt_f64(microns(layout_pos.position[1], dbu_per_um)),
                        ),
                    ),
                    ("orientation".to_owned(), fmt_f64(layout_pos.angle)),
                ];
                if let Some(xs) = explicit {
                    args.push(("cross_section".into(), xs));
                } else if let Some((instance, port)) = interface_partner
                    .get(&wire)
                    .filter(|(instance, _)| placed.contains(instance))
                {
                    let source = format!("{}[{}]", vars[instance], py_str(port));
                    args.push(("cross_section".into(), format!("{source}.cross_section")));
                    if spec.attributes.domain.is_none() {
                        args.push(("domain".into(), format!("{source}.domain")));
                    }
                    if spec.attributes.mirror.is_none() {
                        args.push(("mirror".into(), format!("{source}.mirror")));
                    }
                    if spec.attributes.info.is_empty() {
                        args.push(("info".into(), format!("dict({source}.info)")));
                    }
                }
                args.extend(overrides);
                body.push_str(&format!(
                    "\n    component.add_port(\n        {},\n{}    )\n",
                    py_str(&wire),
                    render_kwargs(&args, 8)
                ));
                continue;
            }
            let Some((instance, port)) = interface_partner.get(&wire) else {
                continue;
            };
            if !placed.contains(instance) {
                continue;
            }
            let var = &vars[instance];
            if let Some(xs) = explicit {
                overrides.push(("cross_section".into(), xs));
            }
            let suffix = overrides
                .into_iter()
                .map(|(k, v)| format!(", {k}={v}"))
                .collect::<String>();
            body.push_str(&format!(
                "\n    component.add_port({}, port={var}[{}]{suffix})\n",
                py_str(&wire),
                py_str(port)
            ));
        }
    }

    for (name, graph) in &circuit.layout.networks {
        let Some(materializer) = &graph.materializer else {
            report.routes += graph.edges.len();
            notes.push(format!("graph {name} has no materializer; skipped"));
            continue;
        };
        let profile_port = expanded_nets
            .iter()
            .find(|net| &net.name == name)
            .and_then(|net| {
                net.terminals.iter().find_map(|terminal| {
                    terminal_expr(
                        terminal,
                        &vars,
                        &interface_partner,
                        &placed_interfaces,
                        &placed,
                    )
                })
            });
        let port_expr = |endpoint: &Endpoint| match endpoint {
            Endpoint::Port(port) => {
                terminal_expr(port, &vars, &interface_partner, &placed_interfaces, &placed)
            }
            Endpoint::Junction(_) => None,
        };
        let spine_expr =
            |endpoint: &Endpoint, direction: Option<gdsf_types::Cardinal>| match endpoint {
                Endpoint::Port(Terminal::Interface(name)) => {
                    if let Some(layout_pos) = placed_interfaces.get(name) {
                        Some(format!(
                            "({}, {}, {})",
                            fmt_f64(microns(layout_pos.position[0], dbu_per_um)),
                            fmt_f64(microns(layout_pos.position[1], dbu_per_um)),
                            fmt_f64(layout_pos.routing_angle()),
                        ))
                    } else {
                        terminal_expr(
                            &Terminal::Interface(name.clone()),
                            &vars,
                            &interface_partner,
                            &placed_interfaces,
                            &placed,
                        )
                    }
                }
                Endpoint::Port(port) => {
                    terminal_expr(port, &vars, &interface_partner, &placed_interfaces, &placed)
                }
                Endpoint::Junction(id) => graph.junctions.get(id).map(|point| {
                    format!(
                        "({}, {}, {})",
                        fmt_f64(microns(point[0], dbu_per_um)),
                        fmt_f64(microns(point[1], dbu_per_um)),
                        direction.map_or("None".into(), |direction| fmt_f64(direction.angle()))
                    )
                }),
            };
        let mut target = "component".to_owned();
        if !graph.junctions.is_empty() {
            target = format!("_graph_{}", sanitize(name));
            while !used.insert(target.clone()) {
                target.push('_');
            }
            body.push_str(&format!(
                "\n    {target} = gf.Component({})\n",
                py_str(name)
            ));
        }
        let through = graph.through_terminals();
        for (index, edge) in graph.edges.iter().enumerate() {
            let (Some(from_spine), Some(to_spine)) = (
                spine_expr(&edge.from, edge.from_direction),
                spine_expr(&edge.to, edge.to_direction),
            ) else {
                report.unlinked_ports += 1;
                report.routes += 1;
                notes.push(format!(
                    "graph {name} edge {index} has an unresolved endpoint; skipped"
                ));
                continue;
            };
            let mut access = String::new();
            for (key, direction) in [
                ("from_direction", edge.from_direction),
                ("to_direction", edge.to_direction),
            ] {
                if let Some(direction) = direction {
                    access.push_str(&format!(
                        ", {key}={}",
                        serde_json::to_string(&direction).unwrap()
                    ));
                }
            }
            let config = materializer_call(materializer, 8, &aliases, dbu_per_um);
            let waypoints: Vec<String> = edge
                .waypoints
                .iter()
                .map(|point| {
                    format!(
                        "({}, {})",
                        fmt_f64(microns(point[0], dbu_per_um)),
                        fmt_f64(microns(point[1], dbu_per_um))
                    )
                })
                .collect();
            let materializer_arg = config
                .map(|config| format!("        {config},\n"))
                .unwrap_or_default();
            // A through-junction borrows only the distant terminal's hand.
            // Its position, access direction and the net profile stay local.
            let end_expr = |endpoint: &Endpoint,
                            direction: Option<gdsf_types::Cardinal>,
                            side: usize| {
                let Endpoint::Junction(id) = endpoint else {
                    return port_expr(endpoint);
                };
                let profile = format!("{}.cross_section", profile_port.as_ref()?);
                let Some(terminal) = through[index][side] else {
                    return Some(profile);
                };
                let source = terminal_expr(
                    terminal,
                    &vars,
                    &interface_partner,
                    &placed_interfaces,
                    &placed,
                )?;
                let [x, y] = *graph.junctions.get(id)?;
                Some(format!("gf.Port(center=({}, {}), orientation={}, cross_section={profile}, mirror={source}.mirror)",
                    fmt_f64(microns(x, dbu_per_um)), fmt_f64(microns(y, dbu_per_um)), fmt_f64(direction?.angle())))
            };
            if let (Some(from_end), Some(to_end)) = (
                end_expr(&edge.from, edge.from_direction, 0),
                end_expr(&edge.to, edge.to_direction, 1),
            ) {
                body.push_str(&format!(
                    "\n    gf.route(\n        {target},\n        gf.Spine(\n            gf.route_spine({from_spine}, {to_spine}, [{}], free={}{access}),\n            {from_end},\n            {to_end},\n        ),\n{materializer_arg}    )\n",
                    waypoints.join(", "), if edge.free { "True" } else { "False" }
                ));
            } else {
                report.routes += 1;
                notes.push(format!(
                    "graph {name} has no resolvable profile port; skipped edge {index}"
                ));
            }
        }
        if !graph.junctions.is_empty() {
            body.push_str(&format!(
                "\n    component.absorb(component.add_ref(gf.merge({target})))\n"
            ));
        }
    }

    body.push_str("\n    return component\n");

    // --- The module header, now that every note is known -------------------
    let mut out = String::new();
    out.push_str(&format!(
        "\"\"\"Generated from circuit `{circuit_name}`.\n\n\
         This is ordinary gdsfactory10 source: edit it freely. It transcribes the\n\
         circuit's layout facet as explicit `add_ref` / `add_port` /\n\
         `gf.route` calls.\n"
    ));
    if !notes.is_empty() {
        out.push_str("\nWhat the transcription could not carry:\n\n");
        for note in &notes {
            out.push_str(&format!("- {note}\n"));
        }
    }
    out.push_str("\"\"\"\n\n");
    out.push_str("import gdsfactory as gf\n");
    for (definition, alias) in &aliases {
        let (module, attribute) = definition.rsplit_once('.').unwrap();
        out.push_str(&format!("from {module} import {attribute} as {alias}\n"));
    }
    out.push_str("\n\n");
    let schematic_path =
        gdsf_types::conventions::file_for(std::path::Path::new(""), circuit_name, "json")
            .map(|path| path.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| circuit_name.to_owned());
    out.push_str(&format!(
        "@gf.cell(schematic={})\n",
        py_str(&schematic_path)
    ));
    out.push_str(&format!("def {function_name}():\n"));
    out.push_str(&body);

    (out, report)
}

/// The instance port an interface port lands on, if any
/// (`interface:port` is one net with one instance port).
fn partner_of(
    nets: &[gdsf_types::ModuleNet],
    name: &str,
    binding: &gdsf_types::PortBinding,
) -> Option<(String, String)> {
    for net in nets {
        let has_interface = net
            .terminals
            .iter()
            .any(|terminal| matches!(terminal, Terminal::Interface(port) if port == name));
        if !has_interface {
            continue;
        }
        for terminal in &net.terminals {
            if let Terminal::Port { instance, port } = terminal {
                if binding.accepts_source(instance, port) {
                    return Some((instance.clone(), port.clone()));
                }
            }
        }
    }
    None
}

/// A terminal as a Python port expression, if it resolves to one.
fn terminal_expr(
    terminal: &Terminal,
    vars: &BTreeMap<String, String>,
    interface_partner: &BTreeMap<String, (String, String)>,
    placed_interfaces: &BTreeMap<String, gdsf_types::LayoutPortPlacement>,
    placed: &BTreeSet<String>,
) -> Option<String> {
    match terminal {
        Terminal::Port { instance, port } => {
            let var = vars.get(instance)?;
            placed
                .contains(instance)
                .then(|| format!("{var}[{}]", py_str(port)))
        }
        Terminal::Interface(name) => {
            if placed_interfaces.contains_key(name) {
                return Some(format!("component.ports[{}].inward()", py_str(name)));
            }
            let (instance, port) = interface_partner.get(name)?;
            let var = vars.get(instance)?;
            placed
                .contains(instance)
                .then(|| format!("{var}[{}]", py_str(port)))
        }
        Terminal::Open => None,
        // Reference terminals and bus taps are not Python port expressions, like `Open`.
        Terminal::Ground | Terminal::Global(_) | Terminal::Tap { .. } => None,
    }
}

/// The `gf.route` materializer argument for a materializer **reference**: the referenced factory call, or `None` for the built-in
/// fallback — `gf.route` then sweeps the route's own profile.
///
fn materializer_call(
    reference: &Reference,
    indent: usize,
    aliases: &BTreeMap<String, String>,
    dbu_per_um: f64,
) -> Option<String> {
    if reference.definition == BUILTIN_MATERIALIZER {
        return None;
    }
    // A materializer's **factory** face is `.configure`: the
    // bare factory call runs the body (checked), which is not a route config.
    // `gf.route` takes the configured materializer.
    //
    let kwargs: Vec<(String, String)> = reference
        .params
        .iter()
        .map(|(name, value)| {
            (
                name.to_owned(),
                param_value(value, indent + 4, aliases, dbu_per_um),
            )
        })
        .collect();
    let (module, attr) = reference.definition.rsplit_once('.')?;
    let name = aliases
        .get(&reference.definition)
        .cloned()
        .unwrap_or_else(|| format!("{module}.{attr}"));
    Some(call(&format!("{name}.configure"), &[], &kwargs, indent))
}

fn collect_factories_config(reference: &Reference, factories: &mut BTreeSet<String>) {
    collect_factories_reference(reference, factories);
}

fn collect_factories_reference(reference: &Reference, factories: &mut BTreeSet<String>) {
    if module_of(&reference.definition).is_some() {
        factories.insert(reference.definition.clone());
    }
    for (_, value) in reference.params.iter() {
        collect_factories_param(value, factories);
    }
}

fn collect_factories_param(value: &ParamValue, factories: &mut BTreeSet<String>) {
    match value {
        ParamValue::CrossSection(reference) | ParamValue::Cell(reference) => {
            collect_factories_reference(reference, factories);
        }
        ParamValue::Sequence(values) => {
            for value in values {
                collect_factories_param(value, factories);
            }
        }
        ParamValue::Map(map) => {
            for value in map.values() {
                collect_factories_param(value, factories);
            }
        }
        _ => {}
    }
}

/// The module path of a qualified definition, or `None` for a bare name or a
/// built-in.
fn module_of(definition: &str) -> Option<String> {
    if definition.starts_with("gdsf.builtin.") {
        return None;
    }
    definition
        .rsplit_once('.')
        .map(|(module, _)| module.to_owned())
}

/// A typed reference as the factory call it names.
fn reference_call(
    reference: &Reference,
    indent: usize,
    aliases: &BTreeMap<String, String>,
    dbu_per_um: f64,
) -> String {
    if matches!(
        gdsf_types::CrossSectionSpec::from_reference(reference),
        gdsf_types::CrossSectionSpec::Literal { .. }
    ) {
        // Reuse the authored representation, including grid, tolerances and
        // history. Rebuilding from micron widths loses those distinctions.
        let parameter = gdsf_types::CircuitParam(ParamValue::CrossSection(reference.clone()));
        let value = serde_json::to_value(parameter).expect("validated literal");
        return format!("gf.get_cross_section({})", json_literal(&value));
    }
    if reference.definition == gdsf_types::BUILTIN_INLINE_CROSS_SECTION {
        if let Some(profile) = gdsf_types::builtin_profile(reference) {
            return inline_cross_section_call(&profile, indent, dbu_per_um);
        }
    }
    let kwargs: Vec<(String, String)> = reference
        .params
        .iter()
        .map(|(name, value)| {
            (
                name.to_owned(),
                param_value(value, indent + 4, aliases, dbu_per_um),
            )
        })
        .collect();
    factory_call(&reference.definition, kwargs, indent, aliases, dbu_per_um)
}

/// `gf.CrossSection(...)` from an inline built-in cross-section's database-unit
/// parameters.
fn inline_cross_section_call(
    profile: &gdsf_types::CrossSection,
    indent: usize,
    dbu_per_um: f64,
) -> String {
    let bands: Vec<String> = profile
        .bands
        .iter()
        .map(|band| {
            format!(
                "(({}, {}), {}, {})",
                band.layer,
                band.datatype,
                fmt_f64(microns(band.min, dbu_per_um)),
                fmt_f64(microns(band.max, dbu_per_um)),
            )
        })
        .collect();
    let positional = vec![py_str(&profile.name), format!("[{}]", bands.join(", "))];
    let mut kwargs = Vec::new();
    if profile.core_bands != [0] {
        let cores: Vec<String> = profile.core_bands.iter().map(usize::to_string).collect();
        kwargs.push(("core_bands".to_owned(), format!("[{}]", cores.join(", "))));
    }
    if profile.radius_min != 0 {
        kwargs.push((
            "radius_min".to_owned(),
            fmt_f64(profile.radius_min as f64 / dbu_per_um),
        ));
    }
    if profile.domain != gdsf_types::PortDomain::Unspecified {
        kwargs.push(("domain".to_owned(), py_str(profile.domain.name())));
    }
    call("gf.CrossSection", &positional, &kwargs, indent)
}

/// A call to `definition` with keyword arguments, resolving the built-in
/// profile and a bare name (which has no module to import) specially.
fn factory_call(
    definition: &str,
    kwargs: Vec<(String, String)>,
    indent: usize,
    aliases: &BTreeMap<String, String>,
    dbu_per_um: f64,
) -> String {
    if definition == BUILTIN_CROSS_SECTION {
        return builtin_call(&kwargs, dbu_per_um);
    }
    match definition.rsplit_once('.') {
        Some((module, attr)) => {
            let name = aliases
                .get(definition)
                .cloned()
                .unwrap_or_else(|| format!("{module}.{attr}"));
            call(&name, &[], &kwargs, indent)
        }
        None => {
            let mut args = vec![py_str(definition)];
            args.extend(kwargs.iter().map(|(key, value)| format!("{key}={value}")));
            format!("gf.get_component({})", args.join(", "))
        }
    }
}

/// `gf.rect((layer, datatype), width)` from a built-in profile's reference
/// parameters (its width is in database units, `rect` takes microns).
fn builtin_call(kwargs: &[(String, String)], dbu_per_um: f64) -> String {
    let get = |name: &str| {
        kwargs
            .iter()
            .find(|(key, _)| key == name)
            .map_or_else(|| "0".to_owned(), |(_, value)| value.clone())
    };
    let layer = get("layer");
    let datatype = get("datatype");
    let width = kwargs
        .iter()
        .find(|(key, _)| key == "width")
        .and_then(|(_, value)| value.parse::<f64>().ok())
        .map_or_else(|| "0".to_owned(), |width| fmt_f64(width / dbu_per_um));
    format!("gf.rect(({layer}, {datatype}), {width})")
}

/// Renders a call: flat when it fits, else positional and keywords one per line.
fn call(name: &str, positional: &[String], kwargs: &[(String, String)], indent: usize) -> String {
    let mut flat_parts = positional.to_vec();
    flat_parts.extend(kwargs.iter().map(|(key, value)| format!("{key}={value}")));
    let flat = format!("{name}({})", flat_parts.join(", "));
    if indent + flat.chars().count() <= 88 {
        return flat;
    }
    let mut out = format!("{name}(\n");
    for argument in positional {
        out.push_str(&format!("{}{argument},\n", " ".repeat(indent + 4)));
    }
    for (key, value) in kwargs {
        out.push_str(&format!("{}{key}={value},\n", " ".repeat(indent + 4)));
    }
    out.push_str(&format!("{})", " ".repeat(indent)));
    out
}

/// Renders keyword arguments for the outer `add_ref` call, each on its own line
/// at `indent`.
fn render_kwargs(kwargs: &[(String, String)], indent: usize) -> String {
    kwargs
        .iter()
        .map(|(key, value)| format!("{}{key}={value},\n", " ".repeat(indent)))
        .collect()
}

fn json_literal(value: &serde_json::Value) -> String {
    use serde_json::Value;
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => py_str(s),
        Value::Array(xs) => format!(
            "[{}]",
            xs.iter().map(json_literal).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_str(k), json_literal(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// A typed parameter value as a Python literal.
fn param_value(
    value: &ParamValue,
    indent: usize,
    aliases: &BTreeMap<String, String>,
    dbu_per_um: f64,
) -> String {
    match value {
        ParamValue::None => "None".to_owned(),
        ParamValue::Int(value) => value.to_string(),
        ParamValue::Float(value) => fmt_f64(*value),
        ParamValue::Str(text) => py_str(text),
        ParamValue::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
        ParamValue::CrossSection(reference) | ParamValue::Cell(reference) => {
            reference_call(reference, indent, aliases, dbu_per_um)
        }
        ParamValue::Sequence(values) => {
            let parts: Vec<String> = values
                .iter()
                .map(|value| param_value(value, indent, aliases, dbu_per_um))
                .collect();
            format!(
                "({}{})",
                parts.join(", "),
                if parts.len() == 1 { "," } else { "" }
            )
        }
        ParamValue::Map(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, value)| {
                    format!(
                        "{}: {}",
                        py_str(key),
                        param_value(value, indent, aliases, dbu_per_um)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// `value` database units as microns.
fn microns(database_units: i32, dbu_per_um: f64) -> f64 {
    f64::from(database_units) / dbu_per_um
}

/// A float as the shortest Python literal that reads back the same number.
fn fmt_f64(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

/// A Python string literal (double-quoted, with the common escapes).
fn py_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(character),
        }
    }
    out.push('"');
    out
}

/// A valid Python identifier from an instance name (dots and dashes become
/// underscores); a leading digit is prefixed.
fn sanitize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            out.push(character);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.starts_with(|character: char| character.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}
