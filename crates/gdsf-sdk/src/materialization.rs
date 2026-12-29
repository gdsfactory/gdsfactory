//! Independent stored route results shared by composition and footprint drawing.
use super::*;
use gdsf_types::{ParamSpec, ParamType};

const FACTORY: &str = "gdsf.internal.route_materialization";

fn meta() -> DefinitionMeta {
    DefinitionMeta::new(
        FACTORY,
        DefinitionKind::Composite,
        vec![ParamSpec::required("request", ParamType::Str)],
        CodeHash(5),
    )
}

/// Fully resolved routing inputs; unrelated circuit instances are deliberately absent.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteMaterializationRequest {
    pub spines: Vec<Vec<[i32; 2]>>,
    pub profile: CrossSection,
    /// Each edge's end cross-sections, `[from, to]`: an endpoint port's own
    /// cross-section, or the reconciled sweep at a
    /// junction. A declared materializer sees these, so it can transition
    /// between cross-sections.
    ///
    pub ends: Vec<[gdsf_types::Profile; 2]>,
    /// Routing frames in edge order. A through-junction can inherit the
    /// hand of a distant terminal, but uses its own position and heading.
    pub frames: Vec<[Option<EndpointFrame>; 2]>,
    pub config: Materializer,
    pub units: Units,
    pub consumed: Vec<CellKey>,
    pub context: ContextId,
    /// Whether this is the reserved built-in materializer. Only the built-in
    /// is swept in Rust; a declared materializer is realized by its Python
    /// function and supplies its own elements.
    ///
    pub is_builtin: bool,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct EndpointFrame {
    pub position: [i32; 2],
    pub exact: Option<[f64; 2]>,
    pub angle: f64,
    pub mirror: bool,
    pub domain: gdsf_types::PortDomain,
}
impl RouteMaterializationRequest {
    fn params(&self) -> Params {
        let mut params = Params::new();
        params.set("request", ParamValue::Str(serde_json::json!({
            "version": meta().code_hash, "spines": self.spines, "profile": self.profile,
            "ends": self.ends,"frames":self.frames,
            "config": self.config, "units": [self.units.db_in_user, self.units.db_in_meters],
            "is_builtin": self.is_builtin,
            "consumed": self.consumed, "context": self.context,
        }).to_string()));
        params
    }

    /// Stable request identity for coalescing work and rejecting late UI results.
    pub fn key(&self) -> CellKey {
        call_key(meta().id, self.context, &self.params())
    }

    /// Whether Rust sweeps this route. Only the built-in materializer does;
    /// every declared one runs its own function.
    ///
    pub fn polygons(&self) -> bool {
        self.is_builtin
    }
}

/// Resolve the same routing frames for stored footprints, declared
/// materializers and direct layout composition. Follow graph reservations,
/// not edge order or coincident points on different runs.
pub(super) fn routing_frames(
    graph: &gdsf_types::NetGraph,
    ports: &std::collections::HashMap<Terminal, Port>,
    profile: &CrossSection,
    builtin: bool,
) -> Result<Vec<[Option<EndpointFrame>; 2]>, SdkError> {
    use gdsf_types::Endpoint;
    let through =
        (!graph.junctions.is_empty() && profile.is_asymmetric()).then(|| graph.through_terminals());
    let mut frames = Vec::with_capacity(graph.edges.len());
    for (index, edge) in graph.edges.iter().enumerate() {
        let ends = [
            (&edge.from, edge.from_direction),
            (&edge.to, edge.to_direction),
        ];
        let pair = [0, 1].map(|side| {
            let (endpoint, direction) = ends[side];
            match endpoint {
                Endpoint::Port(t) => ports.get(t).map(|p| EndpointFrame {
                    position: p.position,
                    exact: p.exact,
                    angle: p.angle,
                    mirror: p.mirror,
                    domain: p.domain,
                }),
                Endpoint::Junction(id) => {
                    let terminal = through.as_ref()?[index][side]?;
                    Some(EndpointFrame {
                        position: graph.junctions[id],
                        exact: None,
                        angle: direction?.angle(),
                        mirror: ports.get(terminal)?.mirror,
                        domain: profile.domain,
                    })
                }
            }
        });
        if through.is_some() && pair.iter().all(Option::is_none) {
            return Err(SdkError::Routing(format!(
                "no terminal determines asymmetric handedness through junctions on edge {index}"
            )));
        }
        if through.is_some() && builtin {
            for (side, (endpoint, direction)) in ends.into_iter().enumerate() {
                let (Endpoint::Junction(id), Some(dir), Some(frame)) =
                    (endpoint, direction, &pair[side])
                else {
                    continue;
                };
                // A T has one vacant arm. The tap ends at the centreline:
                // it cannot reach a band entirely on the vacant side of
                // the trunk. Only a custom junction could bridge that gap.
                if let [vacant] = graph.available(id).as_slice() {
                    let [x, y] = dir.vector();
                    let positive = if frame.mirror { [-y, x] } else { [y, -x] };
                    let opposite = [-positive[0], -positive[1]];
                    for band in &profile.bands {
                        if (positive == vacant.vector() && band.min > 0)
                            || (opposite == vacant.vector() && band.max < 0)
                        {
                            return Err(SdkError::Routing(format!(
                                "junction {id}: tap cannot reach offset band on {}/{}",
                                band.layer, band.datatype
                            )));
                        }
                    }
                }
            }
        }
        frames.push(pair);
    }
    Ok(frames)
}

/// Sweep the same physical side regardless of edge order. An end terminal
/// faces against travel. Never change the graph.
pub(super) fn sweep_route(
    spine: &[[i32; 2]],
    profile: &CrossSection,
    frames: &[Option<EndpointFrame>; 2],
) -> Result<Vec<Element>, SdkError> {
    let reversed;
    let mut samples = spine;
    if profile.is_asymmetric() {
        let [start, end] = frames
            .each_ref()
            .map(|frame| frame.as_ref().map(|f| f.mirror));
        if start.is_some() && start == end {
            return Err(SdkError::Routing(
                "incompatible handedness at asymmetric route terminals".into(),
            ));
        }
        if start.unwrap_or(end == Some(false)) {
            reversed = spine.iter().rev().copied().collect::<Vec<_>>();
            samples = &reversed;
        }
    }
    Ok(try_extrude(
        samples,
        profile,
        None,
        &[],
        &[],
        &[],
        None,
        None,
        &[],
        None,
        false,
    )
    .map_err(|message| SdkError::Routing(message.into()))?
    .elements)
}

// A wildcard terminal does not bridge two different known domains.
// Check effective domains, not the defaults on the frozen cross-sections.
pub(super) fn check_sweep_domains<'a>(
    ports: impl Iterator<Item = &'a Port>,
) -> Result<(), SdkError> {
    let mut known = ports
        .map(|port| port.domain)
        .filter(|domain| *domain != gdsf_types::PortDomain::Unspecified);
    if let Some(first) = known.next() {
        if known.any(|domain| domain != first) {
            return Err(SdkError::Routing("incompatible route port domains".into()));
        }
    }
    Ok(())
}

impl Session<'_> {
    /// Resolve only the routed net's prerequisites; a complete circuit build is unnecessary.
    pub fn route_materialization_request(
        &self,
        module: &Module,
        name: &str,
    ) -> Result<RouteMaterializationRequest, SdkError> {
        let graph = module
            .layout
            .networks
            .get(name)
            .ok_or_else(|| SdkError::Routing(format!("no route {name}")))?;
        let wire_nets = gdsf_types::bus_nets(&module.body.nets);
        let net = wire_nets
            .iter()
            .find(|net| net.name == name)
            .ok_or_else(|| SdkError::Routing(format!("unknown net {name}")))?;
        graph
            .validate(&net.terminals, true)
            .map_err(SdkError::Routing)?;
        let materializer = graph
            .materializer
            .as_ref()
            .ok_or_else(|| SdkError::Routing("missing materializer".into()))?;
        let config = self
            .materializer_at(materializer)?
            .ok_or_else(|| SdkError::Routing("materializer is not realized".into()))?;
        if !graph.junctions.is_empty() && !config.handles_junctions {
            return Err(SdkError::Routing(
                "junctions require a materializer that handles junctions".into(),
            ));
        }
        let mut consumed = BTreeSet::new();
        let mut consume = |reference: &Reference| -> Result<(), SdkError> {
            if !reference.is_builtin() && builtin_materializer(reference).is_none() {
                let hit = self
                    .lookup(
                        &Build::new(),
                        definition_id(&reference.definition),
                        &reference.params,
                    )?
                    .ok_or_else(|| {
                        SdkError::Routing(format!("{} is not realized", reference.definition))
                    })?;
                consumed.insert(hit.id);
            }
            Ok(())
        };
        consume(materializer)?;
        let builtin = builtin_materializer(materializer).is_some();
        let mut ports = std::collections::HashMap::new();
        let mut resolved = Vec::new();
        for terminal in graph
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| endpoint.port())
        {
            if ports.contains_key(terminal) {
                continue;
            }
            if let Terminal::Interface(name) = terminal {
                if let Some(gdsf_types::PortBinding::Explicit(
                    gdsf_types::CrossSectionSpec::Factory(r),
                )) = module
                    .interface
                    .ports
                    .iter()
                    .find(|p| &p.name == name)
                    .map(|p| &p.cross_section)
                {
                    consume(r)?;
                }
            }
            let port = self.module_port(module, terminal)?.ok_or_else(|| {
                SdkError::Routing(format!("route endpoint {terminal:?} is not realized"))
            })?;
            resolved.push(port.cross_section.value().clone());
            ports.insert(terminal.clone(), port);
        }
        if builtin {
            check_sweep_domains(ports.values())?;
        }
        if resolved.is_empty() {
            return Err(SdkError::Routing("route has no profile".into()));
        }
        // The built-in sweeps one profile, so its ends must unify. A declared
        // materializer validates its own ends at realization; its profile is only the junction/fallback cross-section.
        let profile = match unify_route_profile(&resolved, builtin) {
            Some(unified) => unified,
            None if !builtin => {
                unify_route_profile(&resolved, true).unwrap_or_else(|| resolved[0].clone())
            }
            None => {
                return Err(SdkError::Routing(
                    "incompatible route cross-sections".into(),
                ))
            }
        };
        let junction = gdsf_types::Profile::new(profile.clone(), String::new(), None)
            .map_err(|e| SdkError::Routing(e.into()))?;
        let end = |endpoint: &gdsf_types::routing_graph::Endpoint| -> gdsf_types::Profile {
            endpoint
                .port()
                .and_then(|terminal| ports.get(terminal))
                .map_or_else(|| junction.clone(), |port| port.cross_section.clone())
        };
        let ends = graph
            .edges
            .iter()
            .map(|edge| [end(&edge.from), end(&edge.to)])
            .collect();
        let frames = routing_frames(graph, &ports, &profile, builtin)?;
        // Endpoint revisions invalidate the result even if their ports happen to stay put.
        for terminal in ports.keys() {
            if let Terminal::Port { instance, .. } = terminal {
                if let Some(instance) = module
                    .body
                    .instances
                    .iter()
                    .find(|item| &item.name == instance)
                {
                    if let Some(hit) = self.lookup_layout(instance.definition, &instance.params)? {
                        consumed.insert(hit.id);
                    }
                }
            }
        }
        let anchors = |port: &Terminal| ports.get(port).map(|port| (port.position, port.angle));
        graph
            .validate_geometry(&anchors)
            .map_err(SdkError::Routing)?;
        let spines = (0..graph.edges.len())
            .map(|i| {
                graph
                    .spine(i, &anchors)
                    .ok_or_else(|| SdkError::Routing("unresolved route spine".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RouteMaterializationRequest {
            spines,
            config,
            units: match self.units() {
                Ok(units) => units,
                Err(SdkError::Db(DbError::MissingUnits)) => Units::default(),
                Err(error) => return Err(error),
            },
            context: self.current.context,
            profile,
            ends,
            frames,
            consumed: consumed.into_iter().collect(),
            is_builtin: builtin || materializer.is_builtin(),
        })
    }

    /// A current route result, including its original polygons and references.
    pub fn route_materialization(
        &self,
        request: &RouteMaterializationRequest,
    ) -> Result<Option<Hit>, SdkError> {
        let hit = self.lookup(&Build::new(), meta().id, &request.params())?;
        if let Some(hit) = &hit {
            if hit.artifact.revision != meta().code_hash || hit.cell.is_none() {
                return Ok(None);
            }
            let mut pending = hit.artifact.consumed.clone();
            let mut seen = BTreeSet::new();
            while let Some(key) = pending.pop() {
                if !seen.insert(key) {
                    continue;
                }
                let Some(artifact) = self.artifact(key)? else {
                    return Ok(None);
                };
                if !self.is_current(&artifact)? {
                    return Ok(None);
                }
                if artifact.payload == Payload::Cell {
                    let Some(definition) = self.definition(artifact.factory)? else {
                        return Ok(None);
                    };
                    if self.cell(&cell_name(&definition.name, key))?.is_none() {
                        return Ok(None);
                    }
                }
                pending.extend(artifact.consumed);
            }
            let mut cells = vec![hit.cell.clone().unwrap()];
            let mut seen = BTreeSet::new();
            while let Some(cell) = cells.pop() {
                if !seen.insert(cell.name.clone()) {
                    continue;
                }
                for element in cell.elements {
                    let name = match element {
                        Element::Sref(s) => s.sname,
                        Element::Aref(a) => a.sname,
                        _ => continue,
                    };
                    let Some(child) = self.cell(&name)? else {
                        return Ok(None);
                    };
                    cells.push(child);
                }
            }
        }
        Ok(hit)
    }
}

impl Project {
    /// Publish an independent route result. Polygon sweeps are produced here;
    /// component routes supply the placements returned by their real materializer.
    pub fn store_route_materialization(
        &self,
        request: &RouteMaterializationRequest,
        component_elements: Vec<Element>,
    ) -> Result<CellKey, SdkError> {
        self.register(&[meta()])?;
        let session = self.session()?;
        if request.context != session.current.context {
            return Err(SdkError::Routing(
                "route context changed during materialization".into(),
            ));
        }
        if let Some(hit) = session.route_materialization(request)? {
            return Ok(hit.id);
        }
        for key in &request.consumed {
            let artifact = session
                .artifact(*key)?
                .ok_or_else(|| SdkError::ForeignReference(format!("artifact {:016x}", key.0)))?;
            if !session.is_current(&artifact)? {
                return Err(SdkError::Routing(
                    "route inputs changed during materialization".into(),
                ));
            }
        }
        let mut elements = if request.polygons() {
            let mut polygons = Vec::new();
            for (index, spine) in request.spines.iter().enumerate() {
                let frames = request.frames.get(index).ok_or_else(|| {
                    SdkError::Routing(format!("missing routing frames for edge {index}"))
                })?;
                polygons.extend(sweep_route(spine, &request.profile, frames)?);
            }
            polygons
        } else {
            component_elements
        };
        if request.polygons() {
            boolean::merge_elements(&mut elements, None);
        }
        if elements.is_empty() {
            return Err(SdkError::Routing(
                "materialization produced no geometry".into(),
            ));
        }
        let cell = Cell {
            id: CellId::new(0),
            name: FACTORY.into(),
            timestamps: [0; 12],
            elements,
            ports: vec![],
            info: Default::default(),
            bbox: Bbox::EMPTY,
        };
        // Resolve only this result's closure; an unrelated broken cell must not
        // prevent a route from materializing.
        let mut library = vec![cell];
        let mut indices = BTreeMap::from([(FACTORY.to_owned(), CellId::new(0))]);
        let mut index = 0;
        while index < library.len() {
            let names: Vec<_> = library[index]
                .elements
                .iter()
                .filter_map(|element| match element {
                    Element::Sref(s) => Some(s.sname.clone()),
                    Element::Aref(a) => Some(a.sname.clone()),
                    _ => None,
                })
                .collect();
            for name in names {
                if indices.contains_key(&name) {
                    continue;
                }
                let mut child = session
                    .cell(&name)?
                    .ok_or_else(|| SdkError::ForeignReference(name.clone()))?;
                child.id = CellId::new(library.len() as u32);
                indices.insert(name, child.id);
                library.push(child);
            }
            index += 1;
        }
        for cell in &mut library {
            for element in &mut cell.elements {
                match element {
                    Element::Sref(s) => s.target = indices.get(&s.sname).copied(),
                    Element::Aref(a) => a.target = indices.get(&a.sname).copied(),
                    _ => {}
                }
            }
        }
        gdsf_types::ingest::compute_bboxes(&mut library)?;
        let cell = library.remove(0);
        let mut build = Build::new();
        let key = session.stage(
            &mut build,
            &meta(),
            &request.params(),
            Output::Cell(cell),
            &request.consumed,
            &Default::default(),
        )?;
        drop(session);
        self.publish(&build)?;
        Ok(key)
    }
}
