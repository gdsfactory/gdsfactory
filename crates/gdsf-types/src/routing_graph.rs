//! The shared schematic/layout routing graph.
//!
//! A graph owns junction positions and one layout materializer. Cross-sections
//! belong to its logical ports, never to an individual edge or junction.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::bus::{check_bus_nets, check_net_widths, net_wire_names, validate_tap_slice, BusSlice};
use crate::{Cardinal, Reference, Terminal};

/// An edge endpoint's node identity. Its access direction is stored on the edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Endpoint {
    Port(Terminal),
    Junction(String),
}

impl Endpoint {
    /// The logical terminal, if this endpoint is a port.
    pub fn port(&self) -> Option<&Terminal> {
        match self {
            Self::Port(port) => Some(port),
            Self::Junction(_) => None,
        }
    }
}

/// A two-endpoint path with authored interior points in the facet's units.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from: Endpoint,
    pub to: Endpoint,
    pub waypoints: Vec<[i32; 2]>,
    /// Literal polyline rather than Manhattan endpoint repair.
    #[serde(default)]
    pub free: bool,
    /// Outward access reservations; required exactly at junction endpoints.
    #[serde(default)]
    pub from_direction: Option<Cardinal>,
    #[serde(default)]
    pub to_direction: Option<Cardinal>,
}

/// Schematic anchor position for a [`Terminal::Tap`] ripper on a bus wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TapAnchor {
    /// The bus net being tapped.
    pub bus: String,
    /// The slice taken from `bus` (`7:4` or `3`).
    pub slice: BusSlice,
    /// Position of the ripper on the bus spine, in schematic units.
    pub position: [i32; 2],
}

/// One logical net's geometry in one facet.
///
/// No fields are skipped: these values are also postcard-encoded in the store.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NetGraph {
    pub junctions: BTreeMap<String, [i32; 2]>,
    pub edges: Vec<GraphEdge>,
    pub materializer: Option<Reference>,
    /// Schematic ripper anchor positions for [`Terminal::Tap`] endpoints.
    #[serde(default)]
    pub rippers: Vec<TapAnchor>,
}

/// A resolved endpoint. Edge anchors apply the persisted junction access angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphAnchor {
    pub position: [i32; 2],
    pub angle: Option<f64>,
}

/// A segment of the rendered spine, with the same index commands and picks use.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GraphSegment {
    pub index: usize,
    pub from: [i32; 2],
    pub to: [i32; 2],
    pub axis: &'static str,
    pub draggable: bool,
}

impl NetGraph {
    /// A graph for an initial port-to-port connection.
    pub fn between(
        from: Terminal,
        to: Terminal,
        waypoints: Vec<[i32; 2]>,
        materializer: Option<Reference>,
    ) -> Self {
        Self {
            junctions: BTreeMap::new(),
            edges: vec![GraphEdge {
                from: Endpoint::Port(from),
                to: Endpoint::Port(to),
                free: crate::routing::inferred_free(&waypoints),
                waypoints,
                from_direction: None,
                to_direction: None,
            }],
            materializer,
            rippers: Vec::new(),
        }
    }

    /// The stored ripper anchor for `(bus, slice)`, if any.
    #[must_use]
    pub fn ripper(&self, bus: &str, slice: BusSlice) -> Option<&TapAnchor> {
        self.rippers
            .iter()
            .find(|anchor| anchor.bus == bus && anchor.slice == slice)
    }

    /// Mutable reference to the stored ripper anchor for `(bus, slice)`.
    pub fn ripper_mut(&mut self, bus: &str, slice: BusSlice) -> Option<&mut TapAnchor> {
        self.rippers
            .iter_mut()
            .find(|anchor| anchor.bus == bus && anchor.slice == slice)
    }

    /// Inserts or updates the ripper anchor position for `(bus, slice)`.
    pub fn set_ripper(&mut self, bus: impl Into<String>, slice: BusSlice, position: [i32; 2]) {
        let bus = bus.into();
        if let Some(existing) = self.ripper_mut(&bus, slice) {
            existing.position = position;
        } else {
            self.rippers.push(TapAnchor {
                bus,
                slice,
                position,
            });
        }
    }

    /// Removes the ripper anchor for `(bus, slice)`.
    pub fn remove_ripper(&mut self, bus: &str, slice: BusSlice) {
        self.rippers
            .retain(|anchor| !(anchor.bus == bus && anchor.slice == slice));
    }

    /// Resolve a port from the active facet, a tap ripper, or a junction from this graph.
    pub fn anchor(
        &self,
        endpoint: &Endpoint,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Option<GraphAnchor> {
        match endpoint {
            Endpoint::Port(terminal @ Terminal::Tap { bus, slice }) => self
                .ripper(bus, *slice)
                .map(|anchor| GraphAnchor {
                    position: anchor.position,
                    angle: None,
                })
                .or_else(|| {
                    port(terminal).map(|(position, angle)| GraphAnchor {
                        position,
                        angle: Some(angle),
                    })
                }),
            Endpoint::Port(terminal) => port(terminal).map(|(position, angle)| GraphAnchor {
                position,
                angle: Some(angle),
            }),
            Endpoint::Junction(id) => self.junctions.get(id).map(|&position| GraphAnchor {
                position,
                angle: None,
            }),
        }
    }

    /// The exact spine used for drawing, queries, picking and editing.
    pub fn spine(
        &self,
        edge: usize,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Option<Vec<[i32; 2]>> {
        let edge = self.edges.get(edge)?;
        let from = self.anchor(&edge.from, port)?;
        let to = self.anchor(&edge.to, port)?;
        let spine = crate::routing::edge_spine(
            from.position,
            edge.from_direction.map(Cardinal::angle).or(from.angle),
            to.position,
            edge.to_direction.map(Cardinal::angle).or(to.angle),
            &edge.waypoints,
            edge.free,
        );
        if edge.from_direction.is_none() && edge.to_direction.is_none() {
            return Some(spine);
        }
        let interiors = spine
            .get(1..spine.len().saturating_sub(1))
            .unwrap_or_default()
            .to_vec();
        crate::junction::repair(
            spine,
            from.position,
            to.position,
            &interiors,
            edge.from_direction,
            edge.to_direction,
        )
    }

    /// Terminal behind each end of a run, looking through any number of
    /// straight-through junctions. A tap perpendicular to the trunk must not
    /// dictate its hand. A side without a terminal stays unconstrained.
    pub fn through_terminals(&self) -> Vec<[Option<&Terminal>; 2]> {
        let ends = |index: usize| {
            let edge = &self.edges[index];
            [
                (&edge.from, edge.from_direction),
                (&edge.to, edge.to_direction),
            ]
        };
        let mut arms = BTreeMap::new();
        for index in 0..self.edges.len() {
            for (side, (endpoint, direction)) in ends(index).into_iter().enumerate() {
                if let (Endpoint::Junction(id), Some(direction)) = (endpoint, direction) {
                    arms.insert((id, direction.vector()), (index, side));
                }
            }
        }
        // Walk away from each terminal. Entering a neighbour at its `to`
        // instead of its `from` automatically accounts for reversed edges.
        let mut sources = vec![[None; 2]; self.edges.len()];
        for index in 0..self.edges.len() {
            for (side, (endpoint, _)) in ends(index).into_iter().enumerate() {
                let Endpoint::Port(port) = endpoint else {
                    continue;
                };
                let mut at = (index, side);
                while sources[at.0][at.1].is_none() {
                    sources[at.0][at.1] = Some(port);
                    let (Endpoint::Junction(id), Some(dir)) = ends(at.0)[1 - at.1] else {
                        break;
                    };
                    let [x, y] = dir.vector();
                    let Some(&next) = arms.get(&(id, [-x, -y])) else {
                        break;
                    };
                    at = next;
                }
            }
        }
        sources
    }

    /// Directions available for a new attachment, in deterministic ranking order.
    pub fn available(&self, junction: &str) -> Vec<Cardinal> {
        Cardinal::ALL
            .into_iter()
            .filter(|direction| {
                !self.edges.iter().any(|edge| {
                    [
                        (&edge.from, edge.from_direction),
                        (&edge.to, edge.to_direction),
                    ]
                    .into_iter()
                    .any(|(endpoint, occupied)| {
                        endpoint == &Endpoint::Junction(junction.into())
                            && occupied == Some(*direction)
                    })
                })
            })
            .collect()
    }

    /// Resolve the persisted access angle of one edge endpoint for routing.
    pub fn edge_anchor(
        &self,
        edge: usize,
        from: bool,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Option<GraphAnchor> {
        let edge = self.edges.get(edge)?;
        let (endpoint, direction) = if from {
            (&edge.from, edge.from_direction)
        } else {
            (&edge.to, edge.to_direction)
        };
        let mut anchor = self.anchor(endpoint, port)?;
        if matches!(endpoint, Endpoint::Junction(_)) {
            anchor.angle = Some(direction?.angle());
        }
        Some(anchor)
    }

    /// Shared post-repair geometry validation, used by edits and materialization.
    pub fn validate_geometry(
        &self,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Result<(), String> {
        use crate::junction::{approaches, contact, simple, Contact, Crossing};
        let terminals: Vec<_> = self
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| endpoint.port().cloned())
            .collect();
        self.validate(&terminals, self.materializer.is_some())?;
        let spines: Vec<_> = (0..self.edges.len()).map(|i| self.spine(i, port)
            .ok_or_else(|| format!("edge {i} has an unresolved endpoint or cannot preserve its access direction")))
            .collect::<Result<_, _>>()?;
        for (i, (edge, spine)) in self.edges.iter().zip(&spines).enumerate() {
            if !approaches(spine, edge.from_direction, edge.to_direction) || !simple(spine) {
                return Err(format!(
                    "edge {i} violates its access direction or intersects itself"
                ));
            }
            for (j, other) in self.edges.iter().enumerate().skip(i + 1) {
                let shared: Vec<_> = [&edge.from, &edge.to]
                    .into_iter()
                    .filter(|a| *a == &other.from || *a == &other.to)
                    .filter_map(|a| self.anchor(a, port).map(|a| Crossing::at(a.position)))
                    .collect();
                for a in spine.windows(2) {
                    for b in spines[j].windows(2) {
                        match contact(a[0], a[1], b[0], b[1]) {
                            Some(Contact::Overlap) => {
                                return Err(format!(
                                    "edges {i} and {j} overlap before their junction"
                                ))
                            }
                            Some(Contact::Point(point))
                                if !shared.is_empty() && !shared.contains(&point) =>
                            {
                                return Err(format!(
                                    "edges {i} and {j} meet away from their shared junction"
                                ))
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Explicit legacy migration. Never called by deserialization or normal opening.
    /// Infer only unambiguous cardinal approaches, preserving every existing spine.
    pub fn migrate_access_directions(
        &self,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Result<Self, String> {
        let mut next = self.clone();
        for (index, edge) in next.edges.iter_mut().enumerate() {
            let spine = self.spine(index, port).ok_or_else(|| {
                format!("edge {index} needs repair: unresolved anchor or invalid approach")
            })?;
            if spine.len() < 2 {
                return Err(format!("edge {index} needs repair: zero-length approach"));
            }
            for (endpoint, direction, a, b) in [
                (&edge.from, &mut edge.from_direction, spine[0], spine[1]),
                (
                    &edge.to,
                    &mut edge.to_direction,
                    spine[spine.len() - 1],
                    spine[spine.len() - 2],
                ),
            ] {
                if matches!(endpoint, Endpoint::Junction(_)) && direction.is_none() {
                    *direction = Some(Cardinal::between(a, b).ok_or_else(|| {
                        format!("edge {index} needs repair: non-cardinal junction approach")
                    })?);
                }
            }
        }
        next.validate_geometry(port)
            .map_err(|error| format!("junction migration needs repair: {error}"))?;
        for index in 0..self.edges.len() {
            if self.spine(index, port) != next.spine(index, port) {
                return Err(format!(
                    "edge {index} needs repair: assigning access would change its path"
                ));
            }
        }
        Ok(next)
    }

    /// Check structural integrity and membership without requiring full layout
    /// routing. Completeness is checked separately for schematic graphs.
    pub fn validate(&self, terminals: &[Terminal], layout: bool) -> Result<(), String> {
        if layout != self.materializer.is_some() {
            return Err(if layout {
                "layout graph requires a materializer".into()
            } else {
                "schematic graph cannot have a materializer".into()
            });
        }
        if layout && !self.rippers.is_empty() {
            return Err("layout graph cannot store bus ripper anchors".into());
        }
        let mut seen_rippers = HashSet::new();
        for anchor in &self.rippers {
            if !seen_rippers.insert((anchor.bus.as_str(), anchor.slice)) {
                return Err(format!(
                    "duplicate ripper anchor for {}[{}]",
                    anchor.bus, anchor.slice
                ));
            }
            let expected = Terminal::Tap {
                bus: anchor.bus.clone(),
                slice: anchor.slice,
            };
            if !terminals.contains(&expected) {
                return Err(format!(
                    "ripper anchor {}[{}] has no matching tap terminal on its net",
                    anchor.bus, anchor.slice
                ));
            }
        }
        let mut reservations = HashSet::new();
        let mut positions = HashSet::new();
        for position in self.junctions.values() {
            if !positions.insert(position) {
                return Err("two junctions occupy the same position".into());
            }
        }
        for (index, edge) in self.edges.iter().enumerate() {
            for (endpoint, direction) in [
                (&edge.from, edge.from_direction),
                (&edge.to, edge.to_direction),
            ] {
                match (endpoint, direction) {
                    (Endpoint::Junction(id), Some(direction)) => {
                        if !reservations.insert((id, direction)) {
                            return Err(format!("junction {id} access {direction:?} is already occupied"));
                        }
                    }
                    (Endpoint::Junction(id), None) => return Err(format!("junction {id} has no reserved access direction; migrate the circuit explicitly")),
                    (Endpoint::Port(_), Some(_)) => return Err("port endpoints cannot store junction access directions".into()),
                    _ => {}
                }
            }
            if !edge.free && crate::routing::inferred_free(&edge.waypoints) {
                return Err(format!(
                    "edge {index} has diagonal interior waypoints but is not free"
                ));
            }
            if edge.from == edge.to {
                return Err(format!("edge {index} has identical endpoints"));
            }
            for endpoint in [&edge.from, &edge.to] {
                match endpoint {
                    Endpoint::Port(Terminal::Open | Terminal::Ground | Terminal::Global(_)) => {
                        return Err(format!("edge {index} ends on a non-geometric terminal"));
                    }
                    Endpoint::Port(Terminal::Tap { .. }) if layout => {
                        return Err(format!("layout edge {index} cannot end on a bus tap"));
                    }
                    Endpoint::Port(port) if !terminals.contains(port) => {
                        return Err(format!("edge {index} has a port outside its logical net"));
                    }
                    Endpoint::Port(Terminal::Tap { bus, slice })
                        if self.ripper(bus, *slice).is_none() =>
                    {
                        return Err(format!(
                            "edge {index} ends on tap {bus}[{slice}] with no ripper anchor"
                        ));
                    }
                    Endpoint::Junction(id) if !self.junctions.contains_key(id) => {
                        return Err(format!("edge {index} refers to missing junction {id:?}"));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Graph reachability, independent of coordinates or coincident crossings.
    pub fn connected(&self, from: &Endpoint, to: &Endpoint) -> bool {
        let mut seen = HashSet::from([from.clone()]);
        let mut pending = vec![from.clone()];
        while let Some(endpoint) = pending.pop() {
            if &endpoint == to {
                return true;
            }
            for edge in &self.edges {
                let other = if edge.from == endpoint {
                    &edge.to
                } else if edge.to == endpoint {
                    &edge.from
                } else {
                    continue;
                };
                if seen.insert(other.clone()) {
                    pending.push(other.clone());
                }
            }
        }
        false
    }

    /// Whether every supplied drawable terminal is connected. Zero or one
    /// drawable terminal needs no wire.
    pub fn complete(&self, terminals: &[Terminal]) -> bool {
        let Some(first) = terminals.first() else {
            return true;
        };
        let first = Endpoint::Port(first.clone());
        terminals
            .iter()
            .skip(1)
            .all(|terminal| self.connected(&first, &Endpoint::Port(terminal.clone())))
    }

    /// Merge geometry after the caller has validated port profiles and chosen
    /// one materializer. Colliding junction IDs never conflate positions.
    pub fn merge_geometry(&mut self, mut other: Self) {
        let mut rename = BTreeMap::new();
        for (id, position) in other.junctions {
            let new_id = if self.junctions.contains_key(&id) {
                self.fresh_junction()
            } else {
                id.clone()
            };
            self.junctions.insert(new_id.clone(), position);
            rename.insert(id, new_id);
        }
        for edge in &mut other.edges {
            for endpoint in [&mut edge.from, &mut edge.to] {
                if let Endpoint::Junction(id) = endpoint {
                    if let Some(new_id) = rename.get(id) {
                        *id = new_id.clone();
                    }
                }
            }
        }
        self.edges.extend(other.edges);
        for anchor in other.rippers {
            if self.ripper(&anchor.bus, anchor.slice).is_none() {
                self.rippers.push(anchor);
            }
        }
    }

    /// Remove edges whose ports left the logical net and unused junctions.
    pub fn retain_ports(&mut self, terminals: &[Terminal]) {
        self.edges.retain(|edge| {
            [&edge.from, &edge.to]
                .iter()
                .all(|endpoint| endpoint.port().is_none_or(|port| terminals.contains(port)))
        });
        let used: HashSet<_> = self
            .edges
            .iter()
            .flat_map(|edge| [&edge.from, &edge.to])
            .filter_map(|endpoint| match endpoint {
                Endpoint::Junction(id) => Some(id.clone()),
                Endpoint::Port(_) => None,
            })
            .collect();
        self.junctions.retain(|id, _| used.contains(id));
        self.rippers.retain(|anchor| {
            terminals.contains(&Terminal::Tap {
                bus: anchor.bus.clone(),
                slice: anchor.slice,
            })
        });
    }

    fn fresh_junction(&self) -> String {
        (1..)
            .map(|index| format!("j{index}"))
            .find(|id| !self.junctions.contains_key(id))
            .expect("available junction name")
    }

    /// Split a rendered segment at a grid-representable point. At an edge's
    /// endpoint, reuse that endpoint instead of creating a zero-length edge.
    /// Validation is performed before the graph is changed.
    pub fn split(
        &mut self,
        edge: usize,
        segment: usize,
        t: f64,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Result<Endpoint, String> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err("tap fraction must be finite and between 0 and 1".into());
        }
        let spine = self
            .spine(edge, port)
            .ok_or("edge or endpoint is unavailable")?;
        let pair = spine
            .windows(2)
            .nth(segment)
            .ok_or("segment index is out of range")?;
        let delta = [
            i64::from(pair[1][0]) - i64::from(pair[0][0]),
            i64::from(pair[1][1]) - i64::from(pair[0][1]),
        ];
        // A diagonal is snapped along its integer lattice, never off the edge.
        let (mut a, mut b) = (delta[0].abs(), delta[1].abs());
        while b != 0 {
            (a, b) = (b, a % b);
        }
        if a == 0 {
            return Err("cannot tap a zero-length segment".into());
        }
        let steps = (t * a as f64).round() as i64;
        let point = [
            (i64::from(pair[0][0]) + delta[0] / a * steps) as i32,
            (i64::from(pair[0][1]) + delta[1] / a * steps) as i32,
        ];
        let original = &self.edges[edge];
        if segment == 0 && point == spine[0] {
            return Ok(original.from.clone());
        }
        if segment + 2 == spine.len() && point == spine[spine.len() - 1] {
            return Ok(original.to.clone());
        }
        if let Some((id, _)) = self.junctions.iter().find(|(_, at)| **at == point) {
            return Ok(Endpoint::Junction(id.clone()));
        }
        let id = self.fresh_junction();
        let endpoint = Endpoint::Junction(id.clone());
        let mut left = spine[..=segment].to_vec();
        left.push(point);
        let mut right = vec![point];
        right.extend_from_slice(&spine[segment + 1..]);
        let left = crate::routing::simplify_spine(&left);
        let right = crate::routing::simplify_spine(&right);
        let left_direction = Cardinal::between(point, left[left.len() - 2])
            .ok_or("a diagonal tap needs a cardinal approach authored first")?;
        let right_direction = Cardinal::between(point, right[1])
            .ok_or("a diagonal tap needs a cardinal approach authored first")?;
        if left_direction == right_direction {
            return Err("tap approaches overlap".into());
        }
        let after = GraphEdge {
            from: endpoint.clone(),
            to: original.to.clone(),
            waypoints: right[1..right.len() - 1].to_vec(),
            free: original.free,
            from_direction: Some(right_direction),
            to_direction: original.to_direction,
        };
        let mut proposed = self.clone();
        proposed.edges[edge].to = endpoint.clone();
        proposed.edges[edge].to_direction = Some(left_direction);
        proposed.edges[edge].waypoints = left[1..left.len() - 1].to_vec();
        proposed.edges.insert(edge + 1, after);
        proposed.junctions.insert(id, point);
        if proposed.spine(edge, port).as_ref() != Some(&left)
            || proposed.spine(edge + 1, port).as_ref() != Some(&right)
        {
            return Err("this tap cannot preserve the edge geometry".into());
        }
        *self = proposed;
        Ok(endpoint)
    }

    /// A tentative segment edit. The caller uses the identical result for
    /// preview and commit; failed edits cannot partly mutate the graph.
    pub fn slid_edge(
        &self,
        edge: usize,
        segment: usize,
        delta: i32,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Result<GraphEdge, String> {
        let mut spine = self
            .spine(edge, port)
            .ok_or("edge or endpoint is unavailable")?;
        let last = spine.len().saturating_sub(2);
        if segment > last {
            return Err("segment is out of range".into());
        }
        let [a, b] = slide_segment(
            spine[segment],
            spine[segment + 1],
            segment.checked_sub(1).map(|index| spine[index]),
            spine.get(segment + 2).copied(),
            delta,
        )?;
        spine[segment] = a;
        spine[segment + 1] = b;
        // A collapsed neighbour leaves a redundant waypoint; simplify so the
        // jog (or U-bump) is gone from the stored geometry, not merely hidden
        // by the drawn spine.
        //
        let spine = crate::routing::simplify_spine(&spine);
        let mut result = self.edges[edge].clone();
        result.waypoints = spine
            .get(1..spine.len().saturating_sub(1))
            .unwrap_or_default()
            .to_vec();
        if !self.junctions.is_empty() {
            let mut proposed = self.clone();
            proposed.edges[edge] = result.clone();
            proposed.validate_geometry(port)?;
        }
        Ok(result)
    }

    /// The grid-representable point a fraction `t` along the edge's rendered
    /// segment lies nearest, for a detour's start or end.
    ///
    pub fn tap_point(
        &self,
        edge: usize,
        segment: usize,
        t: f64,
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Option<[i32; 2]> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return None;
        }
        let spine = self.spine(edge, port)?;
        let pair = spine.windows(2).nth(segment)?;
        Some(lattice_point(pair[0], pair[1], t))
    }

    /// Replace the sub-path of `edge` between the points at (`from_segment`,
    /// `from_t`) and (`to_segment`, `to_t`) — fractions along the drawn spine —
    /// with `waypoints`, which must run from the first point to the second. The
    /// two stubs outside the span are kept, so the edge's endpoints and
    /// directions are unchanged; the two cut points become ordinary waypoints
    /// (or vanish, if collinear), and no junction is created.
    ///
    /// Only a port-to-port or junction-to-port edge is accepted: a
    /// junction-to-junction edge is between two branches and refuses.
    ///
    pub fn detour(
        &self,
        edge: usize,
        from: (usize, f64),
        to: (usize, f64),
        waypoints: &[[i32; 2]],
        port: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    ) -> Result<GraphEdge, String> {
        let Some(current) = self.edges.get(edge) else {
            return Err("edge index is out of range".into());
        };
        let junctions = [&current.from, &current.to]
            .iter()
            .filter(|endpoint| matches!(endpoint, Endpoint::Junction(_)))
            .count();
        if junctions > 1 {
            return Err("a detour is not allowed between two junctions".into());
        }
        let spine = self
            .spine(edge, port)
            .ok_or("edge or endpoint is unavailable")?;
        let cut = |(segment, t): (usize, f64)| -> Result<[i32; 2], String> {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err("detour fraction must be finite and between 0 and 1".into());
            }
            let pair = spine
                .windows(2)
                .nth(segment)
                .ok_or("segment index is out of range")?;
            Ok(lattice_point(pair[0], pair[1], t))
        };
        let (mut from, mut to) = (from, to);
        let (mut start, mut end) = (cut(from)?, cut(to)?);
        if start == end {
            return Err("a detour needs two different points".into());
        }
        // A detour runs forward along the edge. The editor draws from the
        // clicked start to the clicked end, so when the end lies earlier along
        // the edge the span is just the other way round: swap it and reverse
        // the drawn path (the user may start at either end of the loop).
        let mut drawn = waypoints.to_vec();
        if from > to {
            std::mem::swap(&mut from, &mut to);
            std::mem::swap(&mut start, &mut end);
            drawn.reverse();
        }
        if drawn.first() != Some(&start) || drawn.last() != Some(&end) {
            return Err("the drawn path must run from the start point to the end point".into());
        }
        let mut path: Vec<[i32; 2]> = spine[..=from.0].to_vec();
        path.extend_from_slice(&drawn);
        path.extend_from_slice(&spine[to.0 + 1..]);
        let path = crate::routing::simplify_spine(&path);
        let mut result = current.clone();
        result.waypoints = path
            .get(1..path.len().saturating_sub(1))
            .unwrap_or_default()
            .to_vec();
        result.free |= crate::routing::inferred_free(&result.waypoints);
        if !self.junctions.is_empty() {
            let mut proposed = self.clone();
            proposed.edges[edge] = result.clone();
            proposed.validate_geometry(port)?;
        }
        Ok(result)
    }
}

/// Describe every rendered segment, including non-draggable endpoint legs.
pub fn graph_segments(spine: &[[i32; 2]]) -> Vec<GraphSegment> {
    spine
        .windows(2)
        .enumerate()
        .map(|(index, pair)| {
            let axis = if pair[0][1] == pair[1][1] {
                "horizontal"
            } else if pair[0][0] == pair[1][0] {
                "vertical"
            } else {
                "free"
            };
            GraphSegment {
                index,
                from: pair[0],
                to: pair[1],
                axis,
                draggable: index > 0
                    && index + 2 < spine.len()
                    && axis != "free"
                    && slide_segment(
                        pair[0],
                        pair[1],
                        Some(spine[index - 1]),
                        Some(spine[index + 2]),
                        0,
                    )
                    .is_ok(),
            }
        })
        .collect()
}

/// The grid-representable point a fraction `t` along a segment lies nearest:
/// snapped along the segment's integer lattice, never off it (the same rule a
/// tap uses).
///
fn lattice_point(a: [i32; 2], b: [i32; 2], t: f64) -> [i32; 2] {
    let delta = [
        i64::from(b[0]) - i64::from(a[0]),
        i64::from(b[1]) - i64::from(a[1]),
    ];
    let (mut x, mut y) = (delta[0].abs(), delta[1].abs());
    while y != 0 {
        (x, y) = (y, x % y);
    }
    if x == 0 {
        return a;
    }
    let steps = (t * x as f64).round() as i64;
    [
        (i64::from(a[0]) + delta[0] / x * steps) as i32,
        (i64::from(a[1]) + delta[1] / x * steps) as i32,
    ]
}

/// Slide a Manhattan segment along its normal; both endpoints move together.
/// The neighbouring segments may stretch, collapse, or reverse — a U-turn's top
/// edge can be dragged right past its legs into an inverted U, and an S/Z turn's
/// middle past its ends — so only a non-Manhattan segment, a non-perpendicular
/// neighbour, or coordinate overflow is refused. A collapsed or redundant
/// corner is left to `simplify_spine`. Zero is accepted for
/// preview and capability queries; commands reject no-ops.
///
pub fn slide_segment(
    a: [i32; 2],
    b: [i32; 2],
    previous: Option<[i32; 2]>,
    next: Option<[i32; 2]>,
    delta: i32,
) -> Result<[[i32; 2]; 2], String> {
    if a == b {
        return Err("segment has zero length".into());
    }
    let normal = if a[1] == b[1] {
        1
    } else if a[0] == b[0] {
        0
    } else {
        return Err("segment is not Manhattan".into());
    };
    let along = 1 - normal;
    if previous.is_some_and(|p| p[along] != a[along]) || next.is_some_and(|p| p[along] != b[along])
    {
        return Err("neighbouring segments must be perpendicular".into());
    }
    let value = a[normal].checked_add(delta).ok_or("coordinate overflow")?;
    let (mut a, mut b) = (a, b);
    a[normal] = value;
    b[normal] = value;
    Ok([a, b])
}

/// Whether `point` lies on the segment `a..b` (exact for orthogonal segments,
/// within 1 grid unit for diagonal free segments).
#[must_use]
pub fn point_on_segment(point: [i32; 2], a: [i32; 2], b: [i32; 2]) -> bool {
    let dx = i64::from(b[0]) - i64::from(a[0]);
    let dy = i64::from(b[1]) - i64::from(a[1]);
    if dx == 0 && dy == 0 {
        return point == a;
    }
    if dx == 0 {
        return point[0] == a[0] && point[1] >= a[1].min(b[1]) && point[1] <= a[1].max(b[1]);
    }
    if dy == 0 {
        return point[1] == a[1] && point[0] >= a[0].min(b[0]) && point[0] <= a[0].max(b[0]);
    }
    let px = i64::from(point[0]) - i64::from(a[0]);
    let py = i64::from(point[1]) - i64::from(a[1]);
    let dot = px * dx + py * dy;
    let len2 = dx * dx + dy * dy;
    if dot < 0 || dot > len2 {
        return false;
    }
    let cross = px * dy - py * dx;
    cross * cross <= len2
}

/// Whether `point` lies on any segment of `spine`.
#[must_use]
pub fn point_on_spine(point: [i32; 2], spine: &[[i32; 2]]) -> bool {
    spine
        .windows(2)
        .any(|segment| point_on_segment(point, segment[0], segment[1]))
}

/// Slide any wire-point flags sitting on segment `from..to` by `delta`.
pub fn slide_flags_on_segment(
    flags: &mut [crate::NetFlag],
    from: [i32; 2],
    to: [i32; 2],
    delta: [i32; 2],
) {
    for flag in flags {
        if let crate::FlagAnchor::Point(point) = &mut flag.anchor {
            if point_on_segment(*point, from, to) {
                if let (Some(x), Some(y)) = (
                    point[0].checked_add(delta[0]),
                    point[1].checked_add(delta[1]),
                ) {
                    *point = [x, y];
                }
            }
        }
    }
}

/// The first `n<k>` net name not already in `nets`.
#[must_use]
pub fn unused_net_name(nets: &[crate::ModuleNet]) -> String {
    (1..)
        .map(|index| format!("n{index}"))
        .find(|name| !nets.iter().any(|net| &net.name == name))
        .expect("an unused net name")
}

fn is_reference_terminal(terminal: &Terminal) -> bool {
    matches!(terminal, Terminal::Ground | Terminal::Global(_))
}

fn push_unique_flag(flags: &mut Vec<crate::NetFlag>, incoming: crate::NetFlag) {
    if let Some(existing) = flags.iter_mut().find(|flag| flag.anchor == incoming.anchor) {
        if incoming.angle.is_some() {
            existing.angle = incoming.angle;
        }
    } else {
        flags.push(incoming);
    }
}

/// Merge net `absorbed` into net `survivor`, checking layout materializer and
/// global-net conflicts before mutating.
fn merge_named_nets(
    module: &mut crate::Module,
    absorbed: &str,
    survivor: &str,
    materializer: Option<Reference>,
) -> Result<String, String> {
    if absorbed == survivor {
        return Ok(survivor.to_owned());
    }
    let absorbed_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == absorbed)
        .ok_or_else(|| format!("no net {absorbed:?}"))?;
    let survivor_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == survivor)
        .ok_or_else(|| format!("no net {survivor:?}"))?;
    let absorbed_global = crate::global_of(&module.body.nets[absorbed_index]).map(str::to_owned);
    let survivor_global = crate::global_of(&module.body.nets[survivor_index]).map(str::to_owned);
    if let (Some(first), Some(second)) = (&absorbed_global, &survivor_global) {
        if first != second {
            return Err(format!("{first} and {second} are different globals"));
        }
    }
    let left = module
        .layout
        .networks
        .get(survivor)
        .and_then(|graph| graph.materializer.as_ref());
    let right = module
        .layout
        .networks
        .get(absorbed)
        .and_then(|graph| graph.materializer.as_ref());
    if materializer.is_none() && matches!((left, right), (Some(a), Some(b)) if a != b) {
        return Err("nets have different layout materializers; choose one before joining".into());
    }
    let absorbed_net = module.body.nets.remove(absorbed_index);
    let target = module
        .body
        .nets
        .iter_mut()
        .find(|net| net.name == survivor)
        .expect("survivor net exists");
    for terminal in absorbed_net.terminals {
        let terminal = match terminal {
            Terminal::Global(_) => crate::canonical_global_terminal(survivor),
            other => other,
        };
        if !target.terminals.contains(&terminal) {
            target.terminals.push(terminal);
        }
    }
    for networks in [&mut module.networks, &mut module.layout.networks] {
        if let Some(graph) = networks.remove(absorbed) {
            if let Some(existing) = networks.get_mut(survivor) {
                existing.merge_geometry(graph);
            } else {
                networks.insert(survivor.to_owned(), graph);
            }
        }
    }
    if let Some(incoming_flags) = module.flags.remove(absorbed) {
        let entry = module.flags.entry(survivor.to_owned()).or_default();
        for flag in incoming_flags {
            push_unique_flag(entry, flag);
        }
    }
    module.text_offsets.nets.remove(absorbed);
    module.layout.text_offsets.nets.remove(absorbed);
    if let Some(reference) = materializer {
        if let Some(graph) = module.layout.networks.get_mut(survivor) {
            graph.materializer = Some(reference);
        }
    }
    Ok(survivor.to_owned())
}

/// Join logical terminals and reconcile both facet maps in the same edit.
/// The caller validates port profiles and supplies a materializer override when
/// a polygon join requires one. A materializer or global conflict is checked
/// before edits.
pub fn connect_nets(
    module: &mut crate::Module,
    from: Terminal,
    to: Terminal,
    materializer: Option<Reference>,
) -> Result<String, String> {
    if from == to {
        return Err("a connection needs two different ports".into());
    }
    let owner = |terminal: &Terminal| {
        module
            .body
            .nets
            .iter()
            .find(|net| net.terminals.contains(terminal))
            .map(|net| net.name.clone())
    };
    let (mut a, mut b) = (owner(&from), owner(&to));
    let global_of_net = |net_name: &Option<String>| {
        let net = module
            .body
            .nets
            .iter()
            .find(|net| Some(&net.name) == net_name.as_ref())?;
        crate::global_of(net).map(str::to_owned)
    };
    match (global_of_net(&a), global_of_net(&b)) {
        (Some(first), Some(second)) if first != second => {
            return Err(format!("{first} and {second} are different globals"));
        }
        (None, Some(_)) => std::mem::swap(&mut a, &mut b),
        _ => {}
    }
    let name = a
        .as_ref()
        .or(b.as_ref())
        .cloned()
        .unwrap_or_else(|| unused_net_name(&module.body.nets));
    let other = b.filter(|other| other != &name);
    // Validate width agreement and tap invariants before mutating.
    {
        let mut combined_terminals = module
            .body
            .nets
            .iter()
            .find(|net| net.name == name)
            .map_or_else(Vec::new, |net| net.terminals.clone());
        if let Some(other) = &other {
            if let Some(other_net) = module.body.nets.iter().find(|net| &net.name == other) {
                for terminal in &other_net.terminals {
                    if !combined_terminals.contains(terminal) {
                        combined_terminals.push(terminal.clone());
                    }
                }
            }
        }
        for terminal in [&from, &to] {
            if !combined_terminals.contains(terminal) {
                combined_terminals.push(terminal.clone());
            }
        }
        let candidate = crate::ModuleNet {
            name: name.clone(),
            terminals: combined_terminals,
        };
        check_net_widths(&candidate).map_err(|err| format!("net {name:?}: {err}"))?;
        if let Some(other) = &other {
            let mut candidate_nets: Vec<crate::ModuleNet> = module
                .body
                .nets
                .iter()
                .filter(|net| &net.name != other)
                .cloned()
                .collect();
            if let Some(slot) = candidate_nets.iter_mut().find(|net| net.name == name) {
                *slot = candidate;
            } else {
                candidate_nets.push(candidate);
            }
            for net in &mut candidate_nets {
                for terminal in &mut net.terminals {
                    if let Terminal::Tap { bus, .. } = terminal {
                        if bus == other {
                            *bus = name.clone();
                        }
                    }
                }
            }
            check_bus_nets(&candidate_nets)?;
        }
    }
    if let Some(other) = &other {
        merge_named_nets(module, other, &name, materializer.clone())?;
        rewrite_tap_bus_refs(module, other, &name);
    }
    if let Some(net) = module.body.nets.iter_mut().find(|net| net.name == name) {
        for terminal in [from, to] {
            if !net.terminals.contains(&terminal) {
                net.terminals.push(terminal);
            }
        }
    } else {
        module.body.nets.push(crate::ModuleNet {
            name: name.clone(),
            terminals: vec![from, to],
        });
    }
    if let Some(reference) = materializer {
        if let Some(graph) = module.layout.networks.get_mut(&name) {
            graph.materializer = Some(reference);
        }
    }
    Ok(name)
}

/// Build an adjacency map over `Endpoint` for `graph` edges plus an optional
/// virtual clique linking all flagged ports and flagged wire points.
fn build_net_adjacency(
    graph: Option<&NetGraph>,
    flags: &[crate::NetFlag],
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
    join_flags: bool,
) -> std::collections::HashMap<Endpoint, Vec<Endpoint>> {
    let mut adjacent: std::collections::HashMap<Endpoint, Vec<Endpoint>> =
        std::collections::HashMap::new();
    if let Some(graph) = graph {
        for edge in &graph.edges {
            adjacent
                .entry(edge.from.clone())
                .or_default()
                .push(edge.to.clone());
            adjacent
                .entry(edge.to.clone())
                .or_default()
                .push(edge.from.clone());
        }
    }
    if join_flags {
        let mut flagged_nodes: Vec<Endpoint> = Vec::new();
        for flag in flags {
            match &flag.anchor {
                crate::FlagAnchor::Port(terminal) => {
                    flagged_nodes.push(Endpoint::Port(terminal.clone()));
                }
                crate::FlagAnchor::Point(point) => {
                    if let Some(graph) = graph {
                        for (index, edge) in graph.edges.iter().enumerate() {
                            if graph
                                .spine(index, anchor)
                                .is_some_and(|spine| point_on_spine(*point, &spine))
                            {
                                flagged_nodes.push(edge.from.clone());
                            }
                        }
                    }
                }
            }
        }
        if let Some((first, rest)) = flagged_nodes.split_first() {
            for other in rest {
                adjacent
                    .entry(first.clone())
                    .or_default()
                    .push(other.clone());
                adjacent
                    .entry(other.clone())
                    .or_default()
                    .push(first.clone());
            }
        }
    }
    adjacent
}

fn reachable_in(
    adjacent: &std::collections::HashMap<Endpoint, Vec<Endpoint>>,
    from: &Endpoint,
    to: &Endpoint,
) -> bool {
    if from == to {
        return true;
    }
    let mut seen = HashSet::from([from.clone()]);
    let mut pending = vec![from.clone()];
    while let Some(node) = pending.pop() {
        if &node == to {
            return true;
        }
        if let Some(neighbors) = adjacent.get(&node) {
            for neighbor in neighbors {
                if seen.insert(neighbor.clone()) {
                    pending.push(neighbor.clone());
                }
            }
        }
    }
    false
}

/// Reconcile a net in `next` after its schematic `graph` and/or `flags` were
/// edited (an edge cut or flag deletion), following
fn reconcile_schematic_net(
    next: &mut crate::Module,
    net_index: usize,
    name: &str,
    graph: Option<NetGraph>,
    flags: Vec<crate::NetFlag>,
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<Vec<String>, String> {
    let net = next.body.nets[net_index].clone();
    // Retain wire-point flags only if they still sit on a remaining edge.
    let flags: Vec<crate::NetFlag> = flags
        .into_iter()
        .filter(|flag| match &flag.anchor {
            crate::FlagAnchor::Port(_) => true,
            crate::FlagAnchor::Point(point) => graph.as_ref().is_some_and(|g| {
                (0..g.edges.len()).any(|i| {
                    g.spine(i, anchor)
                        .is_some_and(|spine| point_on_spine(*point, &spine))
                })
            }),
        })
        .collect();
    let flagged_port = |port: &Terminal| {
        flags
            .iter()
            .any(|flag| matches!(&flag.anchor, crate::FlagAnchor::Port(t) if t == port))
    };

    // A layout route draws the net physically, so a schematic edit never
    // removes it, splits the net, or drops a port the route still uses.
    if let Some(layout) = next.layout.networks.get(name).cloned() {
        let drawn = |port: &Terminal| {
            flagged_port(port)
                || layout
                    .edges
                    .iter()
                    .chain(graph.iter().flat_map(|g| &g.edges))
                    .any(|edge| edge.from.port() == Some(port) || edge.to.port() == Some(port))
        };
        let mut ports: Vec<Terminal> = net
            .terminals
            .iter()
            .filter(|port| drawn(port))
            .cloned()
            .collect();
        let nothing_drawn = ports.is_empty();
        ports.extend(
            net.terminals
                .iter()
                .filter(|terminal| is_reference_terminal(terminal))
                .cloned(),
        );
        next.body.nets.remove(net_index);
        next.networks.remove(name);
        next.flags.remove(name);
        if nothing_drawn {
            next.layout.networks.remove(name);
            return Ok(vec![]);
        }
        if let Some(mut part) = graph {
            part.retain_ports(&ports);
            part.validate(&ports, false)?;
            part.validate_geometry(anchor)?;
            if !part.edges.is_empty() {
                next.networks.insert(name.to_owned(), part);
            }
        }
        let kept_flags: Vec<crate::NetFlag> = flags
            .into_iter()
            .filter(|flag| match &flag.anchor {
                crate::FlagAnchor::Port(t) => ports.contains(t),
                crate::FlagAnchor::Point(_) => true,
            })
            .collect();
        if !kept_flags.is_empty() {
            next.flags.insert(name.to_owned(), kept_flags);
        }
        next.body.nets.insert(
            net_index,
            crate::ModuleNet {
                name: name.to_owned(),
                terminals: ports,
            },
        );
        return Ok(vec![name.to_owned()]);
    }

    // No layout route exists: schematic edges + flags determine what survives.
    let drawn_in_schematic = |port: &Terminal| {
        flagged_port(port)
            || graph.as_ref().is_some_and(|g| {
                g.edges
                    .iter()
                    .any(|edge| edge.from.port() == Some(port) || edge.to.port() == Some(port))
            })
    };
    let kept: Vec<Terminal> = net
        .terminals
        .iter()
        .filter(|port| drawn_in_schematic(port))
        .cloned()
        .collect();
    let adjacent = build_net_adjacency(graph.as_ref(), &flags, anchor, true);
    let mut groups: Vec<Vec<Terminal>> = vec![];
    for port in &kept {
        let endpoint = Endpoint::Port(port.clone());
        if let Some(group) = groups
            .iter_mut()
            .find(|group| reachable_in(&adjacent, &Endpoint::Port(group[0].clone()), &endpoint))
        {
            group.push(port.clone());
        } else {
            groups.push(vec![port.clone()]);
        }
    }
    let group_has_flag = |group: &Vec<Terminal>| -> bool {
        flags.iter().any(|flag| match &flag.anchor {
            crate::FlagAnchor::Port(t) => group.contains(t),
            crate::FlagAnchor::Point(point) => graph.as_ref().is_some_and(|g| {
                g.edges.iter().enumerate().any(|(i, edge)| {
                    g.spine(i, anchor)
                        .is_some_and(|spine| point_on_spine(*point, &spine))
                        && group
                            .iter()
                            .any(|p| g.connected(&Endpoint::Port(p.clone()), &edge.from))
                })
            }),
        })
    };
    groups.sort_by_key(|group| !group_has_flag(group));

    next.body.nets.remove(net_index);
    next.networks.remove(name);
    next.flags.remove(name);
    let mut names = vec![];
    for (position, mut ports) in groups.into_iter().enumerate() {
        let group_name = if position == 0 {
            ports.extend(
                net.terminals
                    .iter()
                    .filter(|terminal| is_reference_terminal(terminal))
                    .cloned(),
            );
            name.to_owned()
        } else {
            (1..)
                .map(|n| format!("n{n}"))
                .find(|candidate| {
                    !next.body.nets.iter().any(|net| &net.name == candidate)
                        && !names.contains(candidate)
                })
                .unwrap()
        };
        let mut group_graph = None;
        if let Some(ref g) = graph {
            let mut part = g.clone();
            part.edges.retain(|edge| {
                ports
                    .iter()
                    .filter(|t| !is_reference_terminal(t))
                    .any(|p| g.connected(&Endpoint::Port(p.clone()), &edge.from))
            });
            part.retain_ports(&ports);
            part.validate(&ports, false)?;
            part.validate_geometry(anchor)?;
            if !part.edges.is_empty() {
                group_graph = Some(part);
            }
        }
        let group_flags: Vec<crate::NetFlag> = flags
            .iter()
            .filter(|flag| match &flag.anchor {
                crate::FlagAnchor::Port(t) => ports.contains(t),
                crate::FlagAnchor::Point(point) => group_graph.as_ref().is_some_and(|part| {
                    (0..part.edges.len()).any(|i| {
                        part.spine(i, anchor)
                            .is_some_and(|spine| point_on_spine(*point, &spine))
                    })
                }),
            })
            .cloned()
            .collect();
        next.body.nets.insert(
            net_index + position,
            crate::ModuleNet {
                name: group_name.clone(),
                terminals: ports,
            },
        );
        if let Some(part) = group_graph {
            next.networks.insert(group_name.clone(), part);
        }
        if !group_flags.is_empty() {
            next.flags.insert(group_name.clone(), group_flags);
        }
        names.push(group_name);
    }
    Ok(names)
}

/// Remove a schematic edge and split its logical net by remaining graph and
/// flag connectivity. A singleton becomes disconnected unless flagged or
/// routed. Surviving groups retain their authored geometry and flags; the first
/// (preferring a flagged group) retains the name and subsequent groups receive
/// unused `n<number>` names. No mutation occurs on error.
pub fn unwire_edge(
    module: &mut crate::Module,
    name: &str,
    index: usize,
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<Vec<String>, String> {
    let net_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == name)
        .ok_or_else(|| format!("no net {name:?}"))?;
    let mut graph = module
        .networks
        .get(name)
        .cloned()
        .ok_or_else(|| format!("no stored wires for {name:?}"))?;
    if index >= graph.edges.len() {
        return Err(format!("edge {index} is out of range for {name}"));
    }
    let removed = graph.edges.remove(index);
    let touched: Vec<_> = [&removed.from, &removed.to]
        .into_iter()
        .filter_map(|end| {
            if let Endpoint::Junction(id) = end {
                Some(id.clone())
            } else {
                None
            }
        })
        .collect();
    collapse_cut_junctions(&mut graph, &touched, anchor)?;
    let mut next = module.clone();
    let flags = next.flags.get(name).cloned().unwrap_or_default();
    let graph = (!graph.edges.is_empty()).then_some(graph);
    let names = reconcile_schematic_net(&mut next, net_index, name, graph, flags, anchor)?;
    *module = next;
    Ok(names)
}

/// Remove the route between `ports`: every graph edge touching one of them,
/// with the junctions the cut leaves behind collapsed exactly as an unwire
/// does. The net and the other facet's drawing are the caller's to keep.
///
pub fn remove_edges_at_ports(
    graph: &mut NetGraph,
    ports: &[Terminal],
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<(), String> {
    let touches = |end: &Endpoint| end.port().is_some_and(|port| ports.contains(port));
    let touched: Vec<String> = graph
        .edges
        .iter()
        .filter(|edge| touches(&edge.from) || touches(&edge.to))
        .flat_map(|edge| [&edge.from, &edge.to])
        .filter_map(|end| match end {
            Endpoint::Junction(id) => Some(id.clone()),
            Endpoint::Port(_) => None,
        })
        .collect();
    graph
        .edges
        .retain(|edge| !touches(&edge.from) && !touches(&edge.to));
    collapse_cut_junctions(graph, &touched, anchor)
}

/// Clean up junctions affected by a cut, preserving the actual path of joined edges.
fn collapse_cut_junctions(
    graph: &mut NetGraph,
    touched: &[String],
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<(), String> {
    let mut pending: std::collections::BTreeSet<_> = touched.iter().cloned().collect();
    while let Some(id) = pending.pop_first() {
        let node = Endpoint::Junction(id.clone());
        let incident: Vec<_> = graph
            .edges
            .iter()
            .enumerate()
            .filter(|(_, edge)| edge.from == node || edge.to == node)
            .map(|(i, _)| i)
            .collect();
        match incident.as_slice() {
            [] => {
                graph.junctions.remove(&id);
            }
            [index] => {
                // A junction left with one edge is a would-be two-junction, so
                // its remaining edge goes too; the neighbor may cascade.
                let edge = graph.edges.remove(*index);
                for end in [edge.from, edge.to] {
                    if let Endpoint::Junction(other) = end {
                        if other != id {
                            pending.insert(other);
                        }
                    }
                }
                graph.junctions.remove(&id);
            }
            [a, b] => {
                let left = &graph.edges[*a];
                let right = &graph.edges[*b];
                let (from, from_direction) = if left.to == node {
                    (&left.from, left.from_direction)
                } else {
                    (&left.to, left.to_direction)
                };
                let (to, to_direction) = if right.from == node {
                    (&right.to, right.to_direction)
                } else {
                    (&right.from, right.from_direction)
                };
                // A two-edge loop needs both nodes; it cannot become a self-edge.
                if from == to {
                    continue;
                }
                let mut path = graph
                    .spine(*a, anchor)
                    .ok_or("cannot resolve the remaining wire")?;
                if left.from == node {
                    path.reverse();
                }
                let mut tail = graph
                    .spine(*b, anchor)
                    .ok_or("cannot resolve the remaining wire")?;
                if right.to == node {
                    tail.reverse();
                }
                path.extend_from_slice(&tail[1..]);
                let path = crate::simplify_spine(&path);
                let joined = GraphEdge {
                    from: from.clone(),
                    to: to.clone(),
                    waypoints: path[1..path.len() - 1].to_vec(),
                    free: left.free || right.free,
                    from_direction,
                    to_direction,
                };
                graph.edges[*a] = joined;
                graph.edges.remove(*b);
                graph.junctions.remove(&id);
                if graph.spine(*a, anchor).as_ref() != Some(&path) {
                    return Err("joining the remaining wires would change their path".into());
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Rename the logical net, its global terminal (if any), schematic drawings
/// and flags, explicit bus tap references, and per-wire layout routes, route
/// groups and label offsets atomically.
pub fn rename_net(module: &mut crate::Module, old: &str, new: &str) -> Result<(), String> {
    if old == new {
        return Ok(());
    }
    if new.is_empty() || module.body.nets.iter().any(|net| net.name == new) {
        return Err(format!("net name {new:?} is empty or already used"));
    }
    let index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == old)
        .ok_or_else(|| format!("no net {old:?}"))?;
    let old_width =
        check_net_widths(&module.body.nets[index]).map_err(|err| format!("net {old:?}: {err}"))?;
    // Validate the renamed net and all explicit taps referencing it before mutating.
    let mut candidate_nets = module.body.nets.clone();
    candidate_nets[index].name = new.to_owned();
    for net in &mut candidate_nets {
        for terminal in &mut net.terminals {
            if let Terminal::Tap { bus, .. } = terminal {
                if bus == old {
                    *bus = new.to_owned();
                }
            }
        }
    }
    check_bus_nets(&candidate_nets)?;

    let old_wires = net_wire_names(old, old_width);
    let new_wires = net_wire_names(new, old_width);

    let net = &mut module.body.nets[index];
    net.name = new.to_owned();
    let had_global = net
        .terminals
        .iter()
        .any(|terminal| matches!(terminal, Terminal::Global(_)));
    if had_global {
        net.terminals
            .retain(|terminal| !matches!(terminal, Terminal::Global(_)));
        let replacement = crate::canonical_global_terminal(new);
        if !net.terminals.contains(&replacement) {
            net.terminals.push(replacement);
        }
    }
    if let Some(graph) = module.networks.remove(old) {
        module.networks.insert(new.to_owned(), graph);
    }
    if let Some(flags) = module.flags.remove(old) {
        module.flags.insert(new.to_owned(), flags);
    }
    if let Some(offset) = module.text_offsets.nets.remove(old) {
        module.text_offsets.nets.insert(new.to_owned(), offset);
    }
    rewrite_tap_bus_refs(module, old, new);

    // Move per-wire layout graphs, label offsets and route-group members safely
    // in two passes so index re-ordering never clobbers a sibling wire.
    let wire_map: BTreeMap<String, String> = old_wires
        .into_iter()
        .zip(new_wires)
        .filter(|(from, to)| from != to)
        .collect();
    if !wire_map.is_empty() {
        let moved_graphs: Vec<(String, NetGraph)> = wire_map
            .iter()
            .filter_map(|(from, to)| {
                module
                    .layout
                    .networks
                    .remove(from)
                    .map(|graph| (to.clone(), graph))
            })
            .collect();
        for (to, graph) in moved_graphs {
            module.layout.networks.insert(to, graph);
        }
        let moved_offsets: Vec<(String, [f64; 2])> = wire_map
            .iter()
            .filter_map(|(from, to)| {
                module
                    .layout
                    .text_offsets
                    .nets
                    .remove(from)
                    .map(|offset| (to.clone(), offset))
            })
            .collect();
        for (to, offset) in moved_offsets {
            module.layout.text_offsets.nets.insert(to, offset);
        }
        for group in &mut module.layout.route_groups {
            for member in &mut group.nets {
                if let Some(renamed) = wire_map.get(member) {
                    *member = renamed.clone();
                }
            }
        }
    }
    Ok(())
}

/// Promote `net_name` to a global net (or canonical [`Terminal::Ground`] when
/// `global_name` or `net_name` is a ground name such as `"0"`, `"GND"`, or
/// `"Ground"`). If `global_name` names another existing net,
/// merges into it while refusing two different globals. Nothing changes on error.
pub fn make_net_global(
    module: &mut crate::Module,
    net_name: &str,
    global_name: Option<&str>,
) -> Result<String, String> {
    if global_name == Some("") {
        return Err("a global net needs a name".into());
    }
    let mut edited = module.clone();
    if !edited.body.nets.iter().any(|net| net.name == net_name) {
        return Err(format!("no net {net_name:?}"));
    }
    let target = global_name.unwrap_or(net_name);
    if target != net_name {
        if edited.body.nets.iter().any(|net| net.name == target) {
            merge_named_nets(&mut edited, net_name, target, None)?;
        } else {
            rename_net(&mut edited, net_name, target)?;
        }
    }
    let net = edited
        .body
        .nets
        .iter_mut()
        .find(|net| net.name == target)
        .expect("target net exists");
    let canonical = crate::canonical_global_terminal(target);
    match &canonical {
        Terminal::Ground => {
            net.terminals
                .retain(|terminal| !matches!(terminal, Terminal::Global(_)));
            if !net.terminals.contains(&Terminal::Ground) {
                net.terminals.push(Terminal::Ground);
            }
        }
        Terminal::Global(expected) => {
            if let Some(existing) = crate::global_of(net) {
                if existing != expected {
                    return Err(format!("{existing} and {expected} are different globals"));
                }
            } else {
                net.terminals.push(canonical);
            }
        }
        _ => unreachable!(),
    }
    *module = edited;
    Ok(target.to_owned())
}

/// Plant a schematic net flag on a pin or wire point.
/// The net takes `target_name` (or keeps its own name when `None`), renaming
/// or merging into an existing net of that name. With `global`, also promotes
/// the net via [`make_net_global`] (canonicalizing ground names to
/// [`Terminal::Ground`]). Nothing changes on error.
pub fn plant_net_flag(
    module: &mut crate::Module,
    anchor: crate::FlagAnchor,
    current_net: Option<&str>,
    target_name: Option<&str>,
    angle: Option<f64>,
    global: bool,
) -> Result<String, String> {
    if target_name == Some("") {
        return Err("a net flag needs a name".into());
    }
    if let crate::FlagAnchor::Port(terminal) = &anchor {
        if !matches!(terminal, Terminal::Port { .. } | Terminal::Interface(_)) {
            return Err("a net flag can only attach to a port or a wire".into());
        }
    }
    let mut edited = module.clone();
    let source_net = match current_net {
        Some(name) => {
            let net = edited
                .body
                .nets
                .iter()
                .find(|net| net.name == name)
                .ok_or_else(|| format!("no net {name:?}"))?;
            if let crate::FlagAnchor::Port(terminal) = &anchor {
                if !net.terminals.contains(terminal) {
                    return Err(format!("net {name:?} does not carry that port"));
                }
            }
            name.to_owned()
        }
        None => {
            let crate::FlagAnchor::Port(terminal) = &anchor else {
                return Err("a wire flag needs its net".into());
            };
            if let Some(existing) = edited
                .body
                .nets
                .iter()
                .find(|net| net.terminals.contains(terminal))
            {
                existing.name.clone()
            } else {
                let fresh = unused_net_name(&edited.body.nets);
                edited.body.nets.push(crate::ModuleNet {
                    name: fresh.clone(),
                    terminals: vec![terminal.clone()],
                });
                fresh
            }
        }
    };
    push_unique_flag(
        edited.flags.entry(source_net.clone()).or_default(),
        crate::NetFlag { anchor, angle },
    );
    let final_name = if let Some(target) = target_name {
        if target == source_net {
            source_net
        } else if edited.body.nets.iter().any(|net| net.name == target) {
            merge_named_nets(&mut edited, &source_net, target, None)?
        } else {
            rename_net(&mut edited, &source_net, target)?;
            target.to_owned()
        }
    } else {
        source_net
    };
    if global {
        make_net_global(&mut edited, &final_name, None)?;
    }
    *module = edited;
    Ok(final_name)
}

/// Remove one schematic net flag and reconcile the net's connectivity.
/// Nothing changes on error.
pub fn remove_net_flag(
    module: &mut crate::Module,
    net_name: &str,
    flag_index: usize,
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<Vec<String>, String> {
    let net_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == net_name)
        .ok_or_else(|| format!("no net {net_name:?}"))?;
    let mut flags = module
        .flags
        .get(net_name)
        .cloned()
        .ok_or_else(|| format!("{net_name:?} has no net flags"))?;
    if flag_index >= flags.len() {
        return Err(format!("flag {flag_index} is out of range for {net_name}"));
    }
    flags.remove(flag_index);
    let mut next = module.clone();
    let graph = next.networks.get(net_name).cloned();
    let names = reconcile_schematic_net(&mut next, net_index, net_name, graph, flags, anchor)?;
    *module = next;
    Ok(names)
}

/// Re-label one schematic net flag with KiCad / Virtuoso semantics:
/// - If the flag's physically wired component is only part of `net_name` (other
///   unwired flagged pieces remain on `net_name`), detaches that component and
///   its flags and moves or merges them into `new_name` (leaving the rest of
///   `net_name` untouched). Refuses splitting a layout-routed net.
/// - If `net_name` has only that one wired component, renames or merges the
///   whole net into `new_name`.
///
/// Nothing changes on error.
pub fn relabel_net_flag(
    module: &mut crate::Module,
    net_name: &str,
    flag_index: usize,
    new_name: &str,
    anchor: &impl Fn(&Terminal) -> Option<([i32; 2], f64)>,
) -> Result<String, String> {
    if new_name.is_empty() {
        return Err("a net flag needs a name".into());
    }
    if new_name == net_name {
        return Ok(net_name.to_owned());
    }
    let net_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == net_name)
        .ok_or_else(|| format!("no net {net_name:?}"))?;
    let flags = module
        .flags
        .get(net_name)
        .cloned()
        .ok_or_else(|| format!("{net_name:?} has no net flags"))?;
    let chosen = flags
        .get(flag_index)
        .cloned()
        .ok_or_else(|| format!("flag {flag_index} is out of range for {net_name}"))?;

    let mut edited = module.clone();
    let graph = edited.networks.get(net_name).cloned();
    let wire_only = build_net_adjacency(graph.as_ref(), &[], anchor, false);

    // Determine seed endpoints for the chosen flag's physically wired component.
    let seeds: Vec<Endpoint> = match &chosen.anchor {
        crate::FlagAnchor::Port(terminal) => vec![Endpoint::Port(terminal.clone())],
        crate::FlagAnchor::Point(point) => graph
            .as_ref()
            .map(|g| {
                g.edges
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        g.spine(*i, anchor)
                            .is_some_and(|spine| point_on_spine(*point, &spine))
                    })
                    .map(|(_, edge)| edge.from.clone())
                    .collect()
            })
            .unwrap_or_default(),
    };
    let in_detached = |endpoint: &Endpoint| {
        seeds
            .iter()
            .any(|seed| reachable_in(&wire_only, seed, endpoint))
    };

    let all_ports: Vec<Terminal> = edited.body.nets[net_index]
        .terminals
        .iter()
        .filter(|terminal| !is_reference_terminal(terminal))
        .cloned()
        .collect();
    let mut detached_ports = Vec::new();
    let mut staying_ports = Vec::new();
    for port in &all_ports {
        if in_detached(&Endpoint::Port(port.clone())) {
            detached_ports.push(port.clone());
        } else {
            staying_ports.push(port.clone());
        }
    }

    // Whole net is one wired component (or seeds covered every port): rename or merge.
    if staying_ports.is_empty() || detached_ports.is_empty() {
        let result = if edited.body.nets.iter().any(|net| net.name == new_name) {
            merge_named_nets(&mut edited, net_name, new_name, None)?
        } else {
            rename_net(&mut edited, net_name, new_name)?;
            new_name.to_owned()
        };
        *module = edited;
        return Ok(result);
    }

    // Detaching a subset of a layout-routed net would split an authored route.
    if edited.layout.networks.contains_key(net_name) {
        return Err(format!(
            "{net_name} has a layout route; unroute it before splitting a flag onto another net"
        ));
    }

    // Partition graph edges and flags between staying and detached components.
    let mut staying_graph = None;
    let mut detached_graph = None;
    if let Some(ref g) = graph {
        let mut stay = g.clone();
        stay.edges.retain(|edge| !in_detached(&edge.from));
        stay.retain_ports(&staying_ports);
        stay.validate(&staying_ports, false)?;
        stay.validate_geometry(anchor)?;
        if !stay.edges.is_empty() {
            staying_graph = Some(stay);
        }

        let mut det = g.clone();
        det.edges.retain(|edge| in_detached(&edge.from));
        det.retain_ports(&detached_ports);
        det.validate(&detached_ports, false)?;
        det.validate_geometry(anchor)?;
        if !det.edges.is_empty() {
            detached_graph = Some(det);
        }
    }

    let mut staying_flags = Vec::new();
    let mut detached_flags = Vec::new();
    for (idx, flag) in flags.into_iter().enumerate() {
        let belongs_detached = idx == flag_index
            || match &flag.anchor {
                crate::FlagAnchor::Port(t) => detached_ports.contains(t),
                crate::FlagAnchor::Point(point) => detached_graph.as_ref().is_some_and(|det| {
                    (0..det.edges.len()).any(|i| {
                        det.spine(i, anchor)
                            .is_some_and(|spine| point_on_spine(*point, &spine))
                    })
                }),
            };
        if belongs_detached {
            detached_flags.push(flag);
        } else {
            staying_flags.push(flag);
        }
    }

    // Update the staying net (keeps its name and reference terminals).
    let refs: Vec<Terminal> = edited.body.nets[net_index]
        .terminals
        .iter()
        .filter(|terminal| is_reference_terminal(terminal))
        .cloned()
        .collect();
    staying_ports.extend(refs);
    edited.body.nets[net_index].terminals = staying_ports;
    edited.networks.remove(net_name);
    if let Some(stay) = staying_graph {
        edited.networks.insert(net_name.to_owned(), stay);
    }
    edited.flags.remove(net_name);
    if !staying_flags.is_empty() {
        edited.flags.insert(net_name.to_owned(), staying_flags);
    }

    // Move or merge the detached piece into `new_name`.
    if let Some(target_net) = edited.body.nets.iter_mut().find(|net| net.name == new_name) {
        for port in detached_ports {
            if !target_net.terminals.contains(&port) {
                target_net.terminals.push(port);
            }
        }
        if let Some(det) = detached_graph {
            if let Some(existing) = edited.networks.get_mut(new_name) {
                existing.merge_geometry(det);
            } else {
                edited.networks.insert(new_name.to_owned(), det);
            }
        }
        let entry = edited.flags.entry(new_name.to_owned()).or_default();
        for flag in detached_flags {
            push_unique_flag(entry, flag);
        }
    } else {
        edited.body.nets.push(crate::ModuleNet {
            name: new_name.to_owned(),
            terminals: detached_ports,
        });
        if let Some(det) = detached_graph {
            edited.networks.insert(new_name.to_owned(), det);
        }
        if !detached_flags.is_empty() {
            edited.flags.insert(new_name.to_owned(), detached_flags);
        }
    }

    *module = edited;
    Ok(new_name.to_owned())
}

/// Retargets an explicit [`Terminal::Tap`] on `net_name` from `old_slice` to
/// `new_slice` in one validated edit, keeping its schematic ripper anchor in sync.
pub fn set_tap_slice(
    module: &mut crate::Module,
    net_name: &str,
    bus: &str,
    old_slice: BusSlice,
    new_slice: BusSlice,
) -> Result<(), String> {
    if old_slice == new_slice {
        return Ok(());
    }
    let net_index = module
        .body
        .nets
        .iter()
        .position(|net| net.name == net_name)
        .ok_or_else(|| format!("no net {net_name:?}"))?;
    let bus_net = module
        .body
        .nets
        .iter()
        .find(|net| net.name == bus)
        .ok_or_else(|| format!("no bus net {bus:?}"))?;
    let bus_width = check_net_widths(bus_net).map_err(|err| format!("net {bus:?}: {err}"))?;
    let old_terminal = Terminal::Tap {
        bus: bus.to_owned(),
        slice: old_slice,
    };
    let new_terminal = Terminal::Tap {
        bus: bus.to_owned(),
        slice: new_slice,
    };
    let term_pos = module.body.nets[net_index]
        .terminals
        .iter()
        .position(|t| t == &old_terminal)
        .ok_or_else(|| format!("net {net_name:?} has no tap {bus}[{old_slice}]"))?;
    if module.body.nets[net_index]
        .terminals
        .contains(&new_terminal)
    {
        return Err(format!("net {net_name:?} already taps {bus}[{new_slice}]"));
    }
    validate_tap_slice(bus, bus_width, old_slice.width(), new_slice)?;

    let old_wire_names: Vec<String> = {
        let all_wires = net_wire_names(bus, bus_width);
        old_slice
            .indices()
            .filter_map(|idx| crate::bus::net_index_position(bus, bus_width, idx))
            .filter_map(|pos| all_wires.get(pos).cloned())
            .collect()
    };

    module.body.nets[net_index].terminals[term_pos] = new_terminal.clone();
    if let Some(graph) = module.networks.get_mut(net_name) {
        for edge in &mut graph.edges {
            for endpoint in [&mut edge.from, &mut edge.to] {
                if endpoint == &Endpoint::Port(old_terminal.clone()) {
                    *endpoint = Endpoint::Port(new_terminal.clone());
                }
            }
        }
        if let Some(anchor) = graph.ripper_mut(bus, old_slice) {
            anchor.slice = new_slice;
        }
    }
    // Moving a tap detaches its terminals from the old bus wires, so any
    // layout route drawn on those wires is invalidated.
    for wire in old_wire_names {
        module.layout.networks.remove(&wire);
    }
    Ok(())
}

fn rewrite_tap_bus_refs(module: &mut crate::Module, old: &str, new: &str) {
    for net in &mut module.body.nets {
        for terminal in &mut net.terminals {
            if let Terminal::Tap { bus, .. } = terminal {
                if bus == old {
                    *bus = new.to_owned();
                }
            }
        }
    }
    for graph in module.networks.values_mut() {
        for edge in &mut graph.edges {
            for endpoint in [&mut edge.from, &mut edge.to] {
                if let Endpoint::Port(Terminal::Tap { bus, .. }) = endpoint {
                    if bus == old {
                        *bus = new.to_owned();
                    }
                }
            }
        }
        for anchor in &mut graph.rippers {
            if anchor.bus == old {
                anchor.bus = new.to_owned();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terminal(name: &str) -> Terminal {
        Terminal::Interface(name.into())
    }

    fn anchors(port: &Terminal) -> Option<([i32; 2], f64)> {
        match port {
            Terminal::Interface(name) if name == "a" => Some(([0, 0], 0.0)),
            Terminal::Interface(name) if name == "b" => Some(([100, 0], 180.0)),
            Terminal::Interface(name) if name == "c" => Some(([30, 50], 270.0)),
            Terminal::Interface(name) if name == "d" => Some(([70, 50], 270.0)),
            _ => None,
        }
    }

    #[test]
    fn t_and_cross_reservations_are_unique_reusable_and_migratable() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let junction = graph.split(0, 0, 0.3, &anchors).unwrap();
        assert_eq!(graph.available("j1"), [Cardinal::North, Cardinal::South]);
        let branch = GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: junction.clone(),
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        };
        graph.edges.push(branch);
        graph.validate_geometry(&anchors).unwrap();
        assert_eq!(graph.available("j1"), [Cardinal::South]);
        let anchors = |port: &Terminal| {
            if port == &terminal("d") {
                Some(([30, -50], 90.))
            } else {
                anchors(port)
            }
        };
        assert_eq!(graph.split(0, 0, 1., &anchors).unwrap(), junction);
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("d")),
            to: junction,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::South),
        });
        graph.validate_geometry(&anchors).unwrap();
        assert_eq!(graph.junctions.len(), 1);
        assert!(graph.available("j1").is_empty());
        graph.edges.push(graph.edges[2].clone());
        assert!(graph
            .validate_geometry(&anchors)
            .unwrap_err()
            .contains("already occupied"));
        graph.edges.pop();
        let cross = graph.clone();
        graph.edges.pop();
        assert_eq!(graph.available("j1"), [Cardinal::South]);
        let mut legacy = cross.clone();
        for edge in &mut legacy.edges {
            edge.from_direction = None;
            edge.to_direction = None;
        }
        assert_eq!(legacy.migrate_access_directions(&anchors).unwrap(), cross);
        assert_eq!(
            legacy.edges[0].to_direction, None,
            "migration preserves its input"
        );
    }

    #[test]
    fn early_joins_and_shared_approach_overlaps_are_invalid() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let junction = graph.split(0, 0, 0.5, &anchors).unwrap();
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: junction,
            waypoints: vec![[30, 0], [40, 0], [40, 10], [50, 10]],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        });
        assert!(graph.validate_geometry(&anchors).is_err());
        let mut legacy = graph.clone();
        for edge in &mut legacy.edges {
            edge.from_direction = None;
            edge.to_direction = None;
        }
        assert!(legacy.migrate_access_directions(&anchors).is_err());
    }

    #[test]
    fn diagonal_taps_are_atomic_and_cardinal_free_taps_preserve_interior_geometry() {
        let mut graph =
            NetGraph::between(terminal("a"), terminal("b"), vec![[20, 0], [40, 60]], None);
        let before = graph.clone();
        assert!(graph
            .split(0, 1, 0.5, &anchors)
            .unwrap_err()
            .contains("cardinal"));
        assert_eq!(graph, before);
        let endpoint = graph.split(0, 0, 0.5, &anchors).unwrap();
        assert_eq!(endpoint, Endpoint::Junction("j1".into()));
        assert_eq!(graph.spine(0, &anchors).unwrap(), [[0, 0], [10, 0]]);
        assert_eq!(
            graph.spine(1, &anchors).unwrap(),
            [[10, 0], [20, 0], [40, 60], [100, 0]]
        );
        assert_eq!(graph.edges[0].to_direction, Some(Cardinal::West));
        assert_eq!(graph.edges[1].from_direction, Some(Cardinal::East));
        assert!(graph.edges.iter().all(|edge| edge.free));
        let json = serde_json::to_string(&graph).unwrap();
        assert_eq!(serde_json::from_str::<NetGraph>(&json).unwrap(), graph);
        graph.junctions.insert("j1".into(), [12, 15]);
        for i in 0..2 {
            let edge = &graph.edges[i];
            assert!(crate::junction::approaches(
                &graph.spine(i, &anchors).unwrap(),
                edge.from_direction,
                edge.to_direction
            ));
        }
    }

    #[test]
    fn two_taps_preserve_the_trunk_and_share_one_materializer() {
        let materializer = crate::builtin_materializer_reference();
        let mut graph = NetGraph::between(
            terminal("a"),
            terminal("b"),
            vec![],
            Some(materializer.clone()),
        );
        let first = graph.split(0, 0, 0.3, &anchors).unwrap();
        let second = graph.split(1, 0, 4.0 / 7.0, &anchors).unwrap();
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: first,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        });
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("d")),
            to: second,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        });
        assert_eq!(graph.spine(0, &anchors).unwrap(), [[0, 0], [30, 0]]);
        assert_eq!(graph.spine(1, &anchors).unwrap(), [[30, 0], [70, 0]]);
        assert_eq!(graph.spine(2, &anchors).unwrap(), [[70, 0], [100, 0]]);
        assert_eq!(graph.materializer, Some(materializer));
        let terminals = [terminal("a"), terminal("b"), terminal("c"), terminal("d")];
        graph.validate(&terminals, true).unwrap();
        assert!(graph.complete(&terminals));
        let json = serde_json::to_string(&graph).unwrap();
        assert_eq!(serde_json::from_str::<NetGraph>(&json).unwrap(), graph);
    }

    #[test]
    fn moving_a_junction_retains_reserved_approaches() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let junction = graph.split(0, 0, 0.3, &anchors).unwrap();
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: junction.clone(),
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        });
        let Endpoint::Junction(id) = junction else {
            panic!("expected a junction")
        };
        let before = graph.edges.clone();
        graph.junctions.insert(id, [40, 20]);
        assert_eq!(
            graph.edges, before,
            "moving a junction preserves authored interiors"
        );
        for edge in 0..3 {
            let spine = graph.spine(edge, &anchors).unwrap();
            assert!(spine.first() == Some(&[40, 20]) || spine.last() == Some(&[40, 20]));
            assert!(spine
                .windows(2)
                .all(|pair| pair[0][0] == pair[1][0] || pair[0][1] == pair[1][1]));
        }
    }

    #[test]
    fn merging_renames_colliding_junctions_without_connecting_them() {
        let mut left = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        left.split(0, 0, 0.3, &anchors).unwrap();
        let mut right = NetGraph::between(terminal("c"), terminal("d"), vec![], None);
        right.split(0, 0, 0.5, &anchors).unwrap();
        assert!(left.junctions.contains_key("j1") && right.junctions.contains_key("j1"));
        left.merge_geometry(right);
        assert_eq!(left.junctions.len(), 2);
        assert_eq!(left.junctions["j1"], [30, 0]);
        assert_eq!(left.junctions["j2"], [50, 50]);
        let terminals = [terminal("a"), terminal("b"), terminal("c"), terminal("d")];
        left.validate(&terminals, false).unwrap();
        assert!(!left.complete(&terminals));
        left.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("b")),
            to: Endpoint::Port(terminal("c")),
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: None,
        });
        assert!(left.complete(&terminals));
    }

    #[test]
    fn query_indices_edit_the_rendered_interior_and_slide_neighbours() {
        let graph = NetGraph::between(
            terminal("a"),
            terminal("b"),
            vec![[20, 0], [20, 40], [80, 40], [80, 0]],
            None,
        );
        let spine = graph.spine(0, &anchors).unwrap();
        let segments = graph_segments(&spine);
        assert_eq!(segments.len(), 5);
        assert!(!segments[0].draggable && !segments[4].draggable);
        assert!(segments[1..4].iter().all(|s| s.draggable));
        assert_eq!(segments[1].axis, "vertical");
        let moved = graph.slid_edge(0, segments[1].index, 10, &anchors).unwrap();
        assert_eq!(moved.waypoints[0], [30, 0]);
        assert_eq!(moved.waypoints[1], [30, 40]);
        // A slide may collapse a neighbouring jog to zero — the redundant
        // waypoint goes with it — or carry it right past into a reversed leg.
        let folded = graph.slid_edge(0, 1, -20, &anchors).unwrap();
        assert_eq!(folded.waypoints, vec![[0, 40], [80, 40], [80, 0]]);
        let reversed = graph.slid_edge(0, 1, -30, &anchors).unwrap();
        assert_eq!(
            reversed.waypoints,
            vec![[-10, 0], [-10, 40], [80, 40], [80, 0]]
        );
        let end = graph.slid_edge(0, 0, 10, &anchors).unwrap();
        assert_eq!(end.waypoints[0], [20, 10]);
        assert_eq!(graph.spine(0, &anchors).unwrap(), spine);
    }

    #[test]
    fn a_detour_replaces_a_span_with_a_drawn_path() {
        // A straight edge a(0,0)->b(100,0); cut at x=30 and x=70 and draw a
        // rectangular bump between them.
        let graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let bump = [[30, 0], [30, 20], [70, 20], [70, 0]];
        let edge = graph
            .detour(0, (0, 0.3), (0, 0.7), &bump, &anchors)
            .unwrap();
        assert_eq!(edge.waypoints, vec![[30, 0], [30, 20], [70, 20], [70, 0]]);
        // Drawing the straight line back over the span adds nothing: the span
        // is just the line again.
        let straight = [[30, 0], [70, 0]];
        let again = graph
            .detour(0, (0, 0.3), (0, 0.7), &straight, &anchors)
            .unwrap();
        assert_eq!(again.waypoints, Vec::<[i32; 2]>::new());
    }

    #[test]
    fn a_detour_may_be_drawn_from_either_end() {
        // The same bump, drawn from the far point back to the near one: the
        // span is taken the other way round, so the geometry is the same.
        let graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let backward = [[70, 0], [70, 20], [30, 20], [30, 0]];
        let edge = graph
            .detour(0, (0, 0.7), (0, 0.3), &backward, &anchors)
            .unwrap();
        assert_eq!(edge.waypoints, vec![[30, 0], [30, 20], [70, 20], [70, 0]]);
    }

    #[test]
    fn a_detour_between_two_junctions_is_refused() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        graph.junctions.insert("j1".into(), [30, 0]);
        graph.junctions.insert("j2".into(), [70, 0]);
        graph.edges[0].from = Endpoint::Junction("j1".into());
        graph.edges[0].to = Endpoint::Junction("j2".into());
        let error = graph
            .detour(
                0,
                (0, 0.2),
                (0, 0.8),
                &[[36, 0], [36, 10], [64, 10], [64, 0]],
                &anchors,
            )
            .unwrap_err();
        assert!(error.contains("two junctions"), "{error}");
    }

    #[test]
    fn a_slide_may_cross_a_neighbour_into_an_inverted_u() {
        // A U-turn between two ports at the same y: up to the top edge, across,
        // and back down.
        let graph = NetGraph::between(terminal("a"), terminal("b"), vec![[0, 30], [100, 30]], None);
        assert_eq!(
            graph.spine(0, &anchors).unwrap(),
            [[0, 0], [0, 30], [100, 30], [100, 0]]
        );
        // Dragging the top edge down under the ports reverses both legs into an
        // inverted U instead of stopping at the y of the ports.
        let moved = graph.slid_edge(0, 1, -60, &anchors).unwrap();
        assert_eq!(moved.waypoints, vec![[0, -30], [100, -30]]);
        let mut inverted = graph.clone();
        inverted.edges[0] = moved;
        assert_eq!(
            inverted.spine(0, &anchors).unwrap(),
            [[0, 0], [0, -30], [100, -30], [100, 0]]
        );
    }

    #[test]
    fn invalid_taps_leave_geometry_unchanged_and_endpoints_are_reused() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let before = graph.clone();
        for (edge, segment, t) in [(0, 1, 0.5), (1, 0, 0.5), (0, 0, f64::NAN), (0, 0, -0.1)] {
            assert!(graph.split(edge, segment, t, &anchors).is_err());
            assert_eq!(graph, before);
        }
        assert_eq!(
            graph.split(0, 0, 0.0, &anchors).unwrap(),
            Endpoint::Port(terminal("a"))
        );
        assert_eq!(
            graph.split(0, 0, 1.0, &anchors).unwrap(),
            Endpoint::Port(terminal("b"))
        );
        assert_eq!(graph, before);
    }

    #[test]
    fn broken_references_and_non_geometric_endpoints_are_rejected() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        assert!(graph.validate(&[terminal("a")], false).is_err());
        graph.edges[0].to = Endpoint::Junction("missing".into());
        assert!(graph.validate(&[terminal("a")], false).is_err());
        graph.edges[0].to = Endpoint::Port(Terminal::Ground);
        assert!(graph
            .validate(&[terminal("a"), Terminal::Ground], false)
            .is_err());
    }

    #[test]
    fn unwiring_partitions_unrouted_nets_and_preserves_the_remaining_wires() {
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let left = graph.split(0, 0, 0.3, &anchors).unwrap();
        let right = graph.split(1, 0, 4. / 7., &anchors).unwrap();
        for (port, junction) in [("c", left), ("d", right)] {
            graph.edges.push(GraphEdge {
                from: Endpoint::Port(terminal(port)),
                to: junction,
                waypoints: vec![],
                free: false,
                from_direction: None,
                to_direction: Some(Cardinal::North),
            });
        }
        graph.validate_geometry(&anchors).unwrap();
        let mut module = crate::Module::default();
        module.body.nets.push(crate::ModuleNet {
            name: "original".into(),
            terminals: ["a", "b", "c", "d"].map(terminal).to_vec(),
        });
        module.networks.insert("original".into(), graph.clone());
        connect_nets(&mut module, terminal("x"), terminal("y"), None).unwrap();
        module.networks.insert(
            "n1".into(),
            NetGraph::between(terminal("x"), terminal("y"), vec![], None),
        );
        let before = module.clone();
        assert!(unwire_edge(&mut module, "original", 99, &anchors).is_err());
        assert_eq!(module, before);
        assert_eq!(
            unwire_edge(&mut module, "original", 1, &anchors).unwrap(),
            ["original", "n2"]
        );
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("c")]
        );
        assert_eq!(
            module.body.nets[1].terminals,
            [terminal("b"), terminal("d")]
        );
        assert_eq!(module.networks["n1"], before.networks["n1"]);
        for name in ["original", "n2"] {
            let part = &module.networks[name];
            part.validate_geometry(&anchors).unwrap();
            assert_eq!(part.edges.len(), 1);
            assert!(part.junctions.is_empty(), "degree-two junctions disappear");
            let expected = if name == "original" {
                vec![[0, 0], [30, 0], [30, 50]]
            } else {
                vec![[100, 0], [70, 0], [70, 50]]
            };
            assert_eq!(
                part.spine(0, &anchors).unwrap(),
                expected,
                "the joined path is preserved"
            );
        }
        let mut branch = before.clone();
        unwire_edge(&mut branch, "original", 3, &anchors).unwrap();
        // Cutting c's only wire takes c off the net; the junction left with two
        // edges disappears, joining its siblings.
        assert_eq!(
            branch.body.nets[0].terminals,
            [terminal("a"), terminal("b"), terminal("d")]
        );
        assert_eq!(branch.networks["original"].edges.len(), 3);
        assert!(!branch.networks["original"].junctions.contains_key("j1"));
        assert!(branch.networks["original"].junctions.contains_key("j2"));
        let mut redundant = before.clone();
        let edge = graph.edges[0].clone();
        redundant
            .networks
            .get_mut("original")
            .unwrap()
            .edges
            .push(edge);
        unwire_edge(&mut redundant, "original", 5, &anchors).unwrap();
        assert_eq!(
            redundant, before,
            "removing a redundant edge keeps the topology"
        );
    }

    #[test]
    fn unwiring_a_two_junction_takes_its_edge_and_its_connectivity() {
        // a —— j —— b, a two-junction (representable, never created). Cutting
        // a—j leaves a one-junction, so j—b goes too; both ports leave the net.
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        graph.split(0, 0, 0.5, &anchors).unwrap();
        graph.validate_geometry(&anchors).unwrap();
        let mut module = crate::Module::default();
        module.body.nets.push(crate::ModuleNet {
            name: "n".into(),
            terminals: [terminal("a"), terminal("b")].to_vec(),
        });
        module.networks.insert("n".into(), graph);
        assert!(unwire_edge(&mut module, "n", 0, &anchors)
            .unwrap()
            .is_empty());
        assert!(module.body.nets.is_empty(), "both ports left the net");
        assert!(!module.networks.contains_key("n"), "no wires remain");
    }

    #[test]
    fn net_merge_and_rename_reconcile_both_facets_and_conflicts_are_atomic() {
        let mut module = crate::Module::default();
        for (name, from, to) in [("left", "a", "b"), ("right", "c", "d")] {
            let terminals = vec![terminal(from), terminal(to)];
            module.body.nets.push(crate::ModuleNet {
                name: name.into(),
                terminals: terminals.clone(),
            });
            let mut graph =
                NetGraph::between(terminals[0].clone(), terminals[1].clone(), vec![], None);
            graph.split(0, 0, 0.5, &anchors).unwrap();
            module.networks.insert(name.into(), graph.clone());
            graph.materializer = Some(Reference::new(name, Default::default()));
            module.layout.networks.insert(name.into(), graph);
        }
        let before = module.clone();
        assert!(connect_nets(&mut module, terminal("b"), terminal("c"), None).is_err());
        assert_eq!(module, before);
        let polygon = crate::builtin_materializer_reference();
        assert_eq!(
            connect_nets(
                &mut module,
                terminal("b"),
                terminal("c"),
                Some(polygon.clone())
            )
            .unwrap(),
            "left"
        );
        assert_eq!(module.body.nets.len(), 1);
        for graph in [&module.networks["left"], &module.layout.networks["left"]] {
            assert_eq!(graph.junctions.len(), 2);
            assert_eq!(graph.edges.len(), 4);
            assert!(graph.junctions.contains_key("j1") && graph.junctions.contains_key("j2"));
        }
        assert_eq!(module.layout.networks["left"].materializer, Some(polygon));
        rename_net(&mut module, "left", "joined").unwrap();
        assert_eq!(module.body.nets[0].name, "joined");
        assert!(
            module.networks.contains_key("joined") && module.layout.networks.contains_key("joined")
        );
        assert!(
            !module.networks.contains_key("left") && !module.layout.networks.contains_key("right")
        );
    }

    #[test]
    fn unwiring_a_routed_net_keeps_the_net_and_its_route() {
        let graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        graph.validate_geometry(&anchors).unwrap();
        let mut module = crate::Module::default();
        module.body.nets.push(crate::ModuleNet {
            name: "n".into(),
            terminals: [terminal("a"), terminal("b")].to_vec(),
        });
        module.networks.insert("n".into(), graph.clone());
        let mut layout = graph;
        layout.materializer = Some(crate::builtin_materializer_reference());
        module.layout.networks.insert("n".into(), layout);
        assert_eq!(unwire_edge(&mut module, "n", 0, &anchors).unwrap(), ["n"]);
        assert_eq!(module.body.nets.len(), 1, "the route keeps the net alive");
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("b")]
        );
        assert!(
            !module.networks.contains_key("n"),
            "the wire drawing is gone"
        );
        assert!(module.layout.networks.contains_key("n"), "the route stays");
        module.layout.networks["n"]
            .validate(&module.body.nets[0].terminals, true)
            .unwrap();
    }

    #[test]
    fn an_unwired_port_leaves_the_net_unless_the_route_still_draws_it() {
        // A net a-b-c wired as a-b with a c branch, and a route that draws only
        // a and b.
        let at = |port: &Terminal| match port {
            Terminal::Interface(name) if name == "a" => Some(([0, 0], 0.0)),
            Terminal::Interface(name) if name == "b" => Some(([100, 0], 180.0)),
            Terminal::Interface(name) if name == "c" => Some(([50, 100], 270.0)),
            _ => None,
        };
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        let junction = graph.split(0, 0, 0.5, &at).unwrap();
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: junction,
            waypoints: vec![],
            free: false,
            from_direction: None,
            to_direction: Some(Cardinal::North),
        });
        graph.validate_geometry(&at).unwrap();
        let mut module = crate::Module::default();
        module.body.nets.push(crate::ModuleNet {
            name: "n".into(),
            terminals: [terminal("a"), terminal("b"), terminal("c")].to_vec(),
        });
        module.networks.insert("n".into(), graph);
        let mut layout = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        layout.materializer = Some(crate::builtin_materializer_reference());
        module.layout.networks.insert("n".into(), layout);
        // Cutting c's branch leaves c drawn by nothing: it leaves the net.
        assert_eq!(unwire_edge(&mut module, "n", 2, &at).unwrap(), ["n"]);
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("b")]
        );
        assert!(module.layout.networks.contains_key("n"));
        module.layout.networks["n"]
            .validate(&module.body.nets[0].terminals, true)
            .unwrap();
    }

    #[test]
    fn removing_the_edges_at_two_ports_clears_the_route_between_them() {
        // A direct a—b edge with waypoints: every edge touches a port, so the
        // route goes and the graph is left empty for the caller to drop.
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![[20, 30]], None);
        remove_edges_at_ports(&mut graph, &[terminal("a"), terminal("b")], &anchors).unwrap();
        assert!(graph.edges.is_empty());
        assert!(graph.junctions.is_empty());

        // a — j — b, a two-junction: both edges touch a port, and the junction
        // left with nothing disappears.
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        graph.split(0, 0, 0.5, &anchors).unwrap();
        graph.validate_geometry(&anchors).unwrap();
        remove_edges_at_ports(&mut graph, &[terminal("a"), terminal("b")], &anchors).unwrap();
        assert!(graph.edges.is_empty());
        assert!(graph.junctions.is_empty());
    }

    #[test]
    fn planting_flags_connects_free_pins_by_name_without_touching_net_graph() {
        let mut module = crate::Module::default();
        let name = plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("a")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(name, "CLK");
        assert!(
            module.networks.is_empty(),
            "flags do not synthesize NetGraph edges"
        );
        assert_eq!(module.body.nets.len(), 1);
        assert_eq!(module.body.nets[0].terminals, [terminal("a")]);
        assert_eq!(module.flags["CLK"].len(), 1);

        let joined = plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("b")),
            None,
            Some("CLK"),
            Some(180.0),
            false,
        )
        .unwrap();
        assert_eq!(joined, "CLK");
        assert_eq!(module.body.nets.len(), 1);
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("b")]
        );
        assert_eq!(module.flags["CLK"].len(), 2);
        assert!(module.networks.is_empty());
    }

    #[test]
    fn unwiring_keeps_flagged_pieces_joined_and_drops_cut_wire_flags() {
        let mut module = crate::Module::default();
        module.body.nets.push(crate::ModuleNet {
            name: "X".into(),
            terminals: vec![terminal("a"), terminal("b"), terminal("c"), terminal("d")],
        });
        let mut graph = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        graph.edges.push(GraphEdge {
            from: Endpoint::Port(terminal("c")),
            to: Endpoint::Port(terminal("d")),
            waypoints: vec![[30, 40], [70, 40]],
            free: false,
            from_direction: None,
            to_direction: None,
        });
        module.networks.insert("X".into(), graph);
        module.flags.insert(
            "X".into(),
            vec![
                crate::NetFlag {
                    anchor: crate::FlagAnchor::Port(terminal("a")),
                    angle: None,
                },
                crate::NetFlag {
                    anchor: crate::FlagAnchor::Port(terminal("c")),
                    angle: None,
                },
                crate::NetFlag {
                    anchor: crate::FlagAnchor::Point([50, 40]),
                    angle: None,
                },
            ],
        );

        // Cutting c--d drops the wire-point flag on c--d and removes d,
        // but c remains on X because of its port flag!
        assert_eq!(unwire_edge(&mut module, "X", 1, &anchors).unwrap(), ["X"]);
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("b"), terminal("c")]
        );
        assert_eq!(module.flags["X"].len(), 2);
        assert_eq!(module.networks["X"].edges.len(), 1);
    }

    #[test]
    fn removing_a_flag_reconciles_unrouted_and_preserves_routed_nets() {
        let mut module = crate::Module::default();
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("a")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("b")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();

        // Removing b's flag drops b from unrouted net CLK; a stays.
        assert_eq!(
            remove_net_flag(&mut module, "CLK", 1, &anchors).unwrap(),
            ["CLK"]
        );
        assert_eq!(module.body.nets[0].terminals, [terminal("a")]);
        assert_eq!(module.flags["CLK"].len(), 1);

        // Removing the last flag on an unrouted singleton deletes the net.
        assert!(remove_net_flag(&mut module, "CLK", 0, &anchors)
            .unwrap()
            .is_empty());
        assert!(module.body.nets.is_empty());
        assert!(module.flags.is_empty());

        // With a layout route, removing a flag keeps the net and route intact.
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("a")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("b")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();
        let mut layout = NetGraph::between(terminal("a"), terminal("b"), vec![], None);
        layout.materializer = Some(crate::builtin_materializer_reference());
        module.layout.networks.insert("CLK".into(), layout);
        assert_eq!(
            remove_net_flag(&mut module, "CLK", 1, &anchors).unwrap(),
            ["CLK"]
        );
        assert_eq!(
            module.body.nets[0].terminals,
            [terminal("a"), terminal("b")]
        );
        assert!(module.layout.networks.contains_key("CLK"));
    }

    #[test]
    fn relabelling_one_flag_uses_kicad_virtuoso_detach_semantics() {
        let mut module = crate::Module::default();
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("a")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();
        plant_net_flag(
            &mut module,
            crate::FlagAnchor::Port(terminal("b")),
            None,
            Some("CLK"),
            None,
            false,
        )
        .unwrap();

        // Relabelling flag 0 (on a) to RST detaches only a; b stays on CLK!
        assert_eq!(
            relabel_net_flag(&mut module, "CLK", 0, "RST", &anchors).unwrap(),
            "RST"
        );
        let net_terms = |m: &crate::Module, name: &str| {
            m.body
                .nets
                .iter()
                .find(|net| net.name == name)
                .unwrap()
                .terminals
                .clone()
        };
        assert_eq!(net_terms(&module, "CLK"), [terminal("b")]);
        assert_eq!(net_terms(&module, "RST"), [terminal("a")]);
        assert_eq!(module.flags["CLK"].len(), 1);
        assert_eq!(module.flags["RST"].len(), 1);

        // Relabelling the sole flag on RST back to CLK merges it into CLK.
        assert_eq!(
            relabel_net_flag(&mut module, "RST", 0, "CLK", &anchors).unwrap(),
            "CLK"
        );
        assert_eq!(module.body.nets.len(), 1);
        assert_eq!(net_terms(&module, "CLK"), [terminal("b"), terminal("a")]);
        assert_eq!(module.flags["CLK"].len(), 2);
    }

    #[test]
    fn globals_canonicalize_ground_at_construction_and_refuse_conflicts() {
        let mut module = crate::Module::default();
        // Ground names canonicalize to Terminal::Ground at construction.
        for (port, name) in [("a", "0"), ("b", "GND"), ("c", "Ground")] {
            plant_net_flag(
                &mut module,
                crate::FlagAnchor::Port(terminal(port)),
                None,
                Some(name),
                None,
                true,
            )
            .unwrap();
            let net = module.body.nets.iter().find(|n| n.name == name).unwrap();
            assert!(crate::is_grounded(net), "{name} should be grounded");
            assert_eq!(
                crate::global_of(net),
                None,
                "{name} must not be Terminal::Global"
            );
        }

        // Non-ground globals carry Terminal::Global(name).
        let mut rails = crate::Module::default();
        plant_net_flag(
            &mut rails,
            crate::FlagAnchor::Port(terminal("a")),
            None,
            Some("VDD"),
            None,
            true,
        )
        .unwrap();
        plant_net_flag(
            &mut rails,
            crate::FlagAnchor::Port(terminal("b")),
            None,
            Some("VSS"),
            None,
            true,
        )
        .unwrap();
        assert_eq!(crate::global_of(&rails.body.nets[0]), Some("VDD"));
        assert_eq!(crate::global_of(&rails.body.nets[1]), Some("VSS"));

        // Merging two different globals is refused everywhere (connect, flag, relabel, global).
        assert!(connect_nets(&mut rails, terminal("a"), terminal("b"), None).is_err());
        assert!(plant_net_flag(
            &mut rails,
            crate::FlagAnchor::Port(terminal("b")),
            Some("VSS"),
            Some("VDD"),
            None,
            false,
        )
        .is_err());
        assert!(relabel_net_flag(&mut rails, "VSS", 0, "VDD", &anchors).is_err());
        assert!(make_net_global(&mut rails, "VSS", Some("VDD")).is_err());

        // Renaming a global updates its Terminal::Global; renaming to GND converts to Ground.
        rename_net(&mut rails, "VDD", "VCC").unwrap();
        assert_eq!(crate::global_of(&rails.body.nets[0]), Some("VCC"));
        rename_net(&mut rails, "VCC", "GND").unwrap();
        assert_eq!(crate::global_of(&rails.body.nets[0]), None);
        assert!(crate::is_grounded(&rails.body.nets[0]));
    }

    #[test]
    fn renaming_a_bus_updates_explicit_taps_rippers_and_layout_route_groups() {
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.into(),
            port: p.into(),
        };
        let tap_term = Terminal::Tap {
            bus: "d[3:0]".into(),
            slice: BusSlice::range(1, 0),
        };
        let mut module = crate::Module::default();
        module.body.nets = vec![
            crate::ModuleNet {
                name: "d[3:0]".into(),
                terminals: vec![port("u1", "q[3:0]"), port("u2", "r[3:0]")],
            },
            crate::ModuleNet {
                name: "low".into(),
                terminals: vec![port("u3", "a[1:0]"), tap_term.clone()],
            },
        ];
        let mut tap_graph = NetGraph::between(port("u3", "a[1:0]"), tap_term, vec![], None);
        tap_graph.set_ripper("d[3:0]", BusSlice::range(1, 0), [40, 20]);
        module.networks.insert("low".into(), tap_graph);
        module.layout.networks.insert(
            "d[0]".into(),
            NetGraph::between(
                port("u1", "q[0]"),
                port("u2", "r[0]"),
                vec![],
                Some(crate::builtin_materializer_reference()),
            ),
        );
        module.layout.route_groups.push(crate::RouteGroup {
            id: "g1".into(),
            name: "d[3:0]".into(),
            nets: vec!["d[3]".into(), "d[2]".into(), "d[1]".into(), "d[0]".into()],
            sketch: None,
        });

        // Renaming the bus rewrites explicit taps, ripper anchors, layout graphs and route groups.
        rename_net(&mut module, "d[3:0]", "data[3:0]").unwrap();
        assert_eq!(module.body.nets[0].name, "data[3:0]");
        assert_eq!(
            module.body.nets[1].terminals[1],
            Terminal::Tap {
                bus: "data[3:0]".into(),
                slice: BusSlice::range(1, 0),
            }
        );
        assert_eq!(module.networks["low"].rippers[0].bus, "data[3:0]");
        assert!(module.layout.networks.contains_key("data[0]"));
        assert!(!module.layout.networks.contains_key("d[0]"));
        assert_eq!(
            module.layout.route_groups[0].nets,
            ["data[3]", "data[2]", "data[1]", "data[0]"]
        );

        // Renaming the tap net NEVER touches the parent bus!
        rename_net(&mut module, "low", "addr_lo").unwrap();
        assert_eq!(module.body.nets[0].name, "data[3:0]");
        assert_eq!(module.body.nets[1].name, "addr_lo");

        // Renaming the bus to bounds that leave a tap out of range is refused atomically.
        let err = rename_net(&mut module, "data[3:0]", "data[7:4]").unwrap_err();
        assert!(err.contains("outside"), "{err}");
        assert_eq!(module.body.nets[0].name, "data[3:0]");
    }

    #[test]
    fn set_tap_slice_moves_tap_and_ripper_and_invalidates_old_wire_routes() {
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.into(),
            port: p.into(),
        };
        let old_slice = BusSlice::range(1, 0);
        let new_slice = BusSlice::range(3, 2);
        let old_tap = Terminal::Tap {
            bus: "d[3:0]".into(),
            slice: old_slice,
        };
        let mut module = crate::Module::default();
        module.body.nets = vec![
            crate::ModuleNet {
                name: "d[3:0]".into(),
                terminals: vec![port("u1", "q[3:0]")],
            },
            crate::ModuleNet {
                name: "sub".into(),
                terminals: vec![port("u2", "a[1:0]"), old_tap.clone()],
            },
        ];
        let mut graph = NetGraph::between(port("u2", "a[1:0]"), old_tap, vec![], None);
        graph.set_ripper("d[3:0]", old_slice, [60, 0]);
        graph
            .validate(&module.body.nets[1].terminals, false)
            .unwrap();
        module.networks.insert("sub".into(), graph);
        module.layout.networks.insert(
            "d[0]".into(),
            NetGraph::between(
                port("u1", "q[0]"),
                port("u2", "a[0]"),
                vec![],
                Some(crate::builtin_materializer_reference()),
            ),
        );

        // Wrong width or out-of-bounds slices are refused.
        assert!(
            set_tap_slice(&mut module, "sub", "d[3:0]", old_slice, BusSlice::single(0)).is_err()
        );
        assert!(set_tap_slice(
            &mut module,
            "sub",
            "d[3:0]",
            old_slice,
            BusSlice::range(5, 4)
        )
        .is_err());

        // Moving to 3:2 updates terminal, edge endpoint, ripper, and drops stale d[0] layout route.
        set_tap_slice(&mut module, "sub", "d[3:0]", old_slice, new_slice).unwrap();
        assert_eq!(
            module.body.nets[1].terminals[1],
            Terminal::Tap {
                bus: "d[3:0]".into(),
                slice: new_slice,
            }
        );
        assert_eq!(module.networks["sub"].rippers[0].slice, new_slice);
        module.networks["sub"]
            .validate(&module.body.nets[1].terminals, false)
            .unwrap();
        assert!(!module.layout.networks.contains_key("d[0]"));
    }

    #[test]
    fn net_graph_validates_schematic_rippers_and_rejects_layout_rippers() {
        let port = |instance: &str, p: &str| Terminal::Port {
            instance: instance.into(),
            port: p.into(),
        };
        let tap = Terminal::Tap {
            bus: "d[3:0]".into(),
            slice: BusSlice::single(1),
        };
        let terminals = vec![port("u", "a"), tap.clone()];
        let mut graph = NetGraph::between(port("u", "a"), tap, vec![], None);
        // Missing ripper anchor is refused.
        assert!(graph
            .validate(&terminals, false)
            .unwrap_err()
            .contains("ripper"));
        graph.set_ripper("d[3:0]", BusSlice::single(1), [50, 20]);
        graph.validate(&terminals, false).unwrap();
        // Ripper resolves directly via anchor.
        assert_eq!(
            graph
                .anchor(&graph.edges[0].to, &|_| None)
                .map(|a| a.position),
            Some([50, 20])
        );
        // Layout graph rejects rippers.
        graph.materializer = Some(crate::builtin_materializer_reference());
        assert!(graph.validate(&terminals, true).is_err());
    }
}
