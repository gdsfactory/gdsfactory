//! Polygon booleans over the `geo` crate.
//!
//! The **ring core**: pure geometry over [`Boundary`] / [`Element`] — `Layer`,
//! `Ring`, `Op`, `combine`, `union_rings`, `buffer` and `merge_elements` — with
//! no `Component`. Ring results use a single walk per polygon when possible:
//! the projection links holes with zero-width bridges, with triangulation
//! as a fallback.
//!
//! The component-level API (`difference`, `union`, `clip`, ...) lives in
//! `gdsf-sdk::boolean`, which re-exports this module.
//!

pub(crate) mod certificate;
mod projection;

#[cfg(feature = "projection-trace")]
thread_local! {
    static PROJECTIONS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};
}

/// Per-thread counter for integration tests, absent from production builds.
#[cfg(feature = "projection-trace")]
pub fn projection_count() -> usize {
    PROJECTIONS.with(std::cell::Cell::get)
}

/// Triangulate a mesh cap without ever connecting exterior and interior
/// contours. Return open triangles; reject incomplete tessellations.
pub fn cap_triangles(g: &Contours) -> Result<Vec<Ring>, &'static str> {
    if let Some(parts) = snapped_parts(g) {
        let mut out = Vec::new();
        for part in parts {
            out.extend(cap_triangles(&part)?)
        }
        return Ok(out);
    }
    let mut rings = g.contours().map(|r| {
        let mut points = r.points().to_vec();
        if points.first() == points.last() {
            points.pop();
        }
        points
    });
    let mut triangles = vec![];
    projection::triangulate(
        rings.next().expect("exterior"),
        &rings.collect::<Vec<_>>(),
        &round,
        &mut triangles,
    )?;
    if !certificate::preserves(g, &triangles) {
        return Err("incomplete polygon cap");
    }
    Ok(triangles)
}

use std::collections::{BTreeMap, BTreeSet};

use crate::{Boundary, Contours, Element};
use geo::algorithm::bool_ops::{FillRule, OpType};
use geo::algorithm::buffer::{Buffer, BufferStyle, LineJoin};
use geo::{BooleanOps, Coord, LineString, MultiPolygon, Polygon};
use i_overlay::float::overlay::{FloatOverlay, OverlayOptions};

/// A `(layer, datatype)` pair.
pub type Layer = (i16, i16);

/// A ring: its points in database units.
pub type Ring = Vec<[i32; 2]>;

/// A boolean operation over two polygon sets.
///
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Intersection.
    And,
    /// Union.
    Or,
    /// Symmetric difference.
    Xor,
    /// `a` minus `b`.
    Not,
}

/// Applies `op` to two polygon sets and projects the result to ring walks.
///
/// Each operand is a non-zero filled region. A single self-intersecting
/// walk can cover a point more than once, just like overlapping boundaries.
///
/// This is the general algebra behind a layer stack's `DerivedLayer`.
#[must_use]
pub fn combine(a: &[Ring], b: &[Ring], op: Op) -> Vec<Ring> {
    projection::grid(overlay(as_region(a), as_region(b), op))
}

/// Combine normalized operands without encoding their interiors as walks.
/// The operands are already non-zero regions, so geo's default even-odd
/// rule for the three non-union operations gives the same region.
fn overlay(a: MultiPolygon<f64>, b: MultiPolygon<f64>, op: Op) -> MultiPolygon<f64> {
    match op {
        Op::And => overlay_op(&a, &b, OpType::Intersection, FillRule::EvenOdd),
        // A union over many polygons must not be one overlay over the whole
        // `MultiPolygon`: a layer of many self-intersecting foundry boundaries
        // (GDS does not require simple rings) makes that blow up in memory.
        // A balanced pairwise fold keeps every overlay small.
        Op::Or => {
            let mut polygons = a.0;
            polygons.extend(b.0);
            union_all(&polygons)
        }
        Op::Xor => overlay_op(&a, &b, OpType::Xor, FillRule::EvenOdd),
        Op::Not => overlay_op(&a, &b, OpType::Difference, FillRule::EvenOdd),
    }
}

/// The union of `rings`, with holes bridged where possible.
#[must_use]
pub fn union_rings(rings: &[Ring]) -> Vec<Ring> {
    merge(rings)
}

/// gdsfactory's default sizing corner is a **miter** (KLayout's `corner_mode=2`,
/// which it passes to `Region.size`), not `geo`'s round default: a rectangle
/// offset by `d` stays a rectangle. `Miter(π/3)` is a miter limit of 2, so a
/// corner sharper than 60° is cut; gdsfactory10 honours only the default mode.
const SIZE_JOIN: LineJoin<f64> = LineJoin::Miter(std::f64::consts::FRAC_PI_3);

/// Expands (`distance` > 0) or shrinks (`distance` < 0) every ring by
/// `distance` database units, returning ring walks.
///
/// `geo`'s buffer with a miter join, matching KLayout's `Region.sized`.
#[must_use]
pub fn buffer(rings: &[Ring], distance: f64) -> Vec<Ring> {
    // Recover real exteriors and holes before offsetting: a serialization
    // bridge has zero width and must not become an eroded slit.
    let region = union(&to_multi(rings), &MultiPolygon::new(Vec::new()));
    projection::grid(offset(&region, distance))
}

fn offset(region: &MultiPolygon<f64>, distance: f64) -> MultiPolygon<f64> {
    use geo::{orient::Direction, Orient};
    use i_overlay::mesh::float::{outline::offset::OutlineOffset, style::OutlineStyle};
    use i_overlay::mesh::math::MathMode;

    if !wide_grid(region, &MultiPolygon::new(Vec::new())) {
        return region.buffer_with_style(BufferStyle::new(distance).line_join(SIZE_JOIN));
    }
    // The outline stage chooses its own working grid. Match geo's winding,
    // join and math mode, widening that grid as well as the initial merge.
    let oriented = region.orient(Direction::Default);
    let paths: Vec<_> = oriented.rings().map(path).collect();
    let style = OutlineStyle::new(distance)
        .line_join(SIZE_JOIN)
        .math(MathMode::Float);
    polygons_from(paths.outline_as::<i64>(&style))
}

/// Unions the `Boundary` elements of `elements` per layer, in place. Only a layer with two or more boundaries is touched, and its merged
/// boundaries take the first boundary's place, so a lone boundary — and every
/// other element — keeps its exact bytes and position. A merged boundary's own
/// properties are dropped.
///
pub fn merge_elements(elements: &mut Vec<Element>, layer: Option<Layer>) {
    merge_impl(elements, layer, false)
}

/// Like merge_elements, but weld in the unrounded frame before placement.
pub fn merge_elements_exact(elements: &mut Vec<Element>, layer: Option<Layer>) {
    merge_impl(elements, layer, true)
}

fn merge_impl(elements: &mut Vec<Element>, layer: Option<Layer>, keep_exact: bool) {
    let mut by_layer: BTreeMap<Layer, Vec<usize>> = BTreeMap::new();
    for (index, element) in elements.iter().enumerate() {
        if let Element::Boundary(boundary) = element {
            let key = (boundary.layer, boundary.datatype);
            if layer.is_some_and(|only| only != key) {
                continue;
            }
            by_layer.entry(key).or_default().push(index);
        }
    }
    let mut replacements: BTreeMap<usize, Vec<Boundary>> = BTreeMap::new();
    let mut removed: BTreeSet<usize> = BTreeSet::new();
    for (key, indices) in &by_layer {
        if indices.len() < 2 {
            continue;
        }
        let inputs = indices.iter().map(|&i| match &elements[i] {
            Element::Boundary(b) => &b.geometry,
            _ => unreachable!("indexed boundary"),
        });
        let merged = union_polygons(inputs, keep_exact);
        replacements.insert(
            indices[0],
            merged
                .into_iter()
                .map(|geometry| Boundary {
                    layer: key.0,
                    datatype: key.1,
                    geometry,
                    elflags: None,
                    plex: None,
                    props: Vec::new(),
                })
                .collect(),
        );
        removed.extend(&indices[1..]);
    }
    if replacements.is_empty() {
        return;
    }
    let mut result: Vec<Element> = Vec::with_capacity(elements.len());
    for (index, element) in std::mem::take(elements).into_iter().enumerate() {
        if removed.contains(&index) {
            continue;
        }
        match replacements.remove(&index) {
            Some(boundaries) => result.extend(boundaries.into_iter().map(Element::Boundary)),
            None => result.push(element),
        }
    }
    *elements = result;
}

/// Normalize even one walk before overlay: the default even-odd rule
/// would otherwise cancel its twice-wound interior.
fn as_region(rings: &[Ring]) -> MultiPolygon<f64> {
    union_all(&to_multi(rings).0)
}

/// The union of `rings`, projected to walks.
///
/// `geo`'s default fill rule is *even-odd*, under which overlapping polygons
/// would cancel; a geometric union is the *non-zero* filled region, so overlap
/// counts as inside.
///
fn merge(rings: &[Ring]) -> Vec<Ring> {
    projection::grid(as_region(rings))
}

/// Unions `polygons` as a balanced pairwise fold, all under the non-zero fill
/// rule (so overlaps count as inside).
///
/// One overlay over the whole set — a `MultiPolygon` union or geo's
/// `unary_union` — is quadratic-to-explosive on a layer of many overlapping,
/// self-intersecting boundaries, which a foundry GDS may hold (GDS does not
/// require simple rings). Pairing them splits the problem into many small
/// overlays, each of which normalizes its inputs, so the intermediate results
/// are simple and the whole fold stays in bounded memory. A lone polygon is
/// still run through an overlay, to drop its self-intersections.
fn union_all(polygons: &[Polygon<f64>]) -> MultiPolygon<f64> {
    match polygons {
        [] => MultiPolygon::new(Vec::new()),
        [only] => union(only, &MultiPolygon::new(Vec::new())),
        _ => union_fold(polygons),
    }
}

fn union(
    a: &impl BooleanOps<Scalar = f64>,
    b: &impl BooleanOps<Scalar = f64>,
) -> MultiPolygon<f64> {
    overlay_op(a, b, OpType::Union, FillRule::NonZero)
}

/// geo's floating overlay uses an i32 working grid with 29 bits of
/// magnitude about the joint bounding-box center. Reserve one fractional
/// bit as well: an odd span puts that center between two database units.
fn wide_grid(a: &impl BooleanOps<Scalar = f64>, b: &impl BooleanOps<Scalar = f64>) -> bool {
    let mut min = Coord {
        x: f64::INFINITY,
        y: f64::INFINITY,
    };
    let mut max = Coord {
        x: f64::NEG_INFINITY,
        y: f64::NEG_INFINITY,
    };
    for p in a.rings().chain(b.rings()).flat_map(|r| &r.0) {
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
    }
    (max.x - min.x).max(max.y - min.y) >= f64::from(1 << 29)
}

// i_overlay closes paths implicitly, geo explicitly.
fn path(ring: &LineString) -> Vec<[f64; 2]> {
    ring.0
        .iter()
        .take(ring.0.len().saturating_sub(1))
        .map(|p| [p.x, p.y])
        .collect()
}

fn overlay_op(
    a: &impl BooleanOps<Scalar = f64>,
    b: &impl BooleanOps<Scalar = f64>,
    op: OpType,
    fill: FillRule,
) -> MultiPolygon<f64> {
    if !wide_grid(a, b) {
        return a.boolean_op_with_fill_rule(b, op, fill);
    }
    // Same backend, fill, and OGC options as geo, with i64 working
    // coordinates.
    let mut overlay = FloatOverlay::<[f64; 2], i64>::from_subj_and_clip_custom(
        &a.rings().map(path).collect::<Vec<_>>(),
        &b.rings().map(path).collect::<Vec<_>>(),
        OverlayOptions::ogc(),
        Default::default(),
    );
    polygons_from(overlay.overlay(op.into(), fill))
}

fn polygons_from(shapes: Vec<Vec<Vec<[f64; 2]>>>) -> MultiPolygon {
    let polygons = shapes.into_iter().map(|shape| {
        let mut rings = shape.into_iter().map(LineString::from);
        Polygon::new(
            rings.next().expect("overlay polygon has an exterior"),
            rings.collect(),
        )
    });
    MultiPolygon::new(polygons.collect())
}

fn union_fold(polygons: &[Polygon<f64>]) -> MultiPolygon<f64> {
    match polygons {
        [] => MultiPolygon::new(Vec::new()),
        [only] => MultiPolygon::new(vec![only.clone()]),
        [a, b] => union(a, b),
        _ => {
            let (left, right) = polygons.split_at(polygons.len() / 2);
            union(&union_fold(left), &union_fold(right))
        }
    }
}

fn polygon(g: &Contours, exact: bool) -> Polygon<f64> {
    let mut rings = g.contours().enumerate().map(|(i, r)| {
        let mut coords: Vec<Coord<f64>> = if exact && r.exact.is_some() {
            r.coordinates().map(|[x, y]| Coord { x, y }).collect()
        } else {
            r.points()
                .iter()
                .map(|[x, y]| Coord {
                    x: f64::from(*x),
                    y: f64::from(*y),
                })
                .collect()
        };
        let negative = if exact && r.exact.is_some() {
            let first = coords.first().copied().unwrap_or(Coord { x: 0., y: 0. });
            coords
                .windows(2)
                .map(|p| {
                    (p[0].x - first.x) * (p[1].y - first.y)
                        - (p[1].x - first.x) * (p[0].y - first.y)
                })
                .sum::<f64>()
                < 0.
        } else {
            r.twice_area() < 0
        };
        if (i == 0) == negative {
            coords.reverse();
        }
        LineString::new(coords)
    });
    Polygon::new(rings.next().expect("exterior"), rings.collect())
}

/// Resolve topology only when a fractional polygon with interiors is consumed
/// on the DBU grid. Rounding can turn a hole into a notch, split its owner or
/// erase it. A negative winding outside the snapped shell is *not* material:
/// union the cutters before subtracting them from this shell alone.
fn snapped_region(g: &Contours) -> MultiPolygon<f64> {
    let (outer, holes) = polygon(g, false).into_inner();
    let shell = union_all(&[Polygon::new(outer, vec![])]);
    let cuts: Vec<_> = holes
        .into_iter()
        .map(|ring| Polygon::new(ring, vec![]))
        .collect();
    overlay_op(
        &shell,
        &union_all(&cuts),
        OpType::Difference,
        FillRule::EvenOdd,
    )
}

/// None means the caller can use the existing DBU runs directly. Keep this
/// separate from the exact geometry: an ancestor can still magnify a hole
/// which disappears in the child's rounded preview.
pub fn snapped_parts(g: &Contours) -> Option<Vec<Contours>> {
    (g.has_exact() && g.hole_count() != 0).then(|| material(snapped_region(g), false))
}

fn operand<'a>(polys: impl IntoIterator<Item = &'a Contours>, exact: bool) -> MultiPolygon<f64> {
    let mut shapes = Vec::new();
    for g in polys {
        if g.exterior().xy.len() < 6 {
            continue;
        }
        if !exact && g.has_exact() && g.hole_count() != 0 {
            shapes.extend(snapped_region(g).0);
        } else {
            shapes.push(polygon(g, exact));
        }
    }
    union_all(&shapes)
}

fn material(m: MultiPolygon<f64>, exact: bool) -> Vec<Contours> {
    m.into_iter()
        .map(|p| Contours::from_overlay(p, exact))
        .collect()
}

/// Preserve ownership: subtract each polygon's interiors before union, never
/// from the entire layer (a sibling may be an island inside the opening).
pub fn union_polygons<'a>(
    polys: impl IntoIterator<Item = &'a Contours>,
    exact: bool,
) -> Vec<Contours> {
    material(operand(polys, exact), exact)
}

pub fn combine_polygons(a: &[Contours], b: &[Contours], op: Op) -> Vec<Contours> {
    material(overlay(operand(a, false), operand(b, false), op), false)
}

pub fn buffer_polygons(polys: &[Contours], distance: f64) -> Vec<Contours> {
    material(offset(&operand(polys, false), distance), false)
}

/// Checking every pair of edges makes importing a large, simple boundary
/// quadratic. Query only edges whose boxes intersect, stopping at the first
/// contact. Retraced bridges and repeated vertices need resolution too.
fn simple_walk(g: &Contours) -> bool {
    use geo::Intersects;
    use rstar::{
        primitives::{GeomWithData, Rectangle},
        RTree, RTreeObject,
    };
    let contour = g.exterior();
    let points = contour.points();
    if points.len() < 4 || points.first() != points.last() || contour.twice_area() == 0 {
        return false;
    }
    let n = points.len() - 1;
    let mut edges = RTree::<GeomWithData<Rectangle<[f64; 2]>, usize>>::new();
    let point = |i: usize| points[i].map(f64::from);
    for i in 0..n {
        let a = point(i);
        let b = point(i + 1);
        if a == b {
            return false;
        }
        let bounds = Rectangle::from_corners(a, b);
        for edge in edges.locate_in_envelope_intersecting(bounds.envelope()) {
            let j = edge.data;
            if j + 1 == i || (i == n - 1 && j == 0) {
                let (x, y, z) = if j + 1 == i {
                    (point(j), a, b)
                } else {
                    (a, b, point(1))
                };
                if geo::Line::new(x, y).intersects(&geo::Point::from(z))
                    || geo::Line::new(y, z).intersects(&geo::Point::from(x))
                {
                    return false;
                }
            } else if geo::Line::new(a, b).intersects(&geo::Line::new(point(j), point(j + 1))) {
                return false;
            }
        }
        edges.insert(GeomWithData::new(bounds, i));
    }
    true
}

/// A retraced bridge is a pair of opposite edges, not an intersection
/// to compute. Peel off closed cycles as vertices repeat, including when
/// the file starts on a hole or deep in a bridge tree. On wide layouts even
/// a no-op floating overlay can move integer vertices by several DBUs.
///
/// Only accept one simple owner with strictly contained, disjoint cuts and
/// the same directed boundary as the file. In particular, same-winding
/// nested loops are not holes. Other walks still need nonzero fill.
fn unbridge(g: &Contours) -> Option<Contours> {
    use std::collections::HashMap;
    let exterior = g.exterior();
    let points = exterior.points();
    if points.first() != points.last() {
        return None;
    }
    let mut path = Ring::new();
    let mut positions = HashMap::new();
    let mut cycles = Vec::new();
    for &p in points {
        if let Some(&start) = positions.get(&p) {
            let mut ring = path.split_off(start + 1);
            for v in &ring {
                positions.remove(v);
            }
            // A duplicate point or a direct out-and-back.
            if ring.len() < 2 {
                continue;
            }
            ring.push(p);
            // Strip collinear bridge landings, but never a reversal.
            let mut clean = Ring::new();
            for (i, &b) in ring.iter().enumerate() {
                let a = ring[(i + ring.len() - 1) % ring.len()];
                let c = ring[(i + 1) % ring.len()];
                let delta = |p: [i32; 2], j: usize| i128::from(p[j]) - i128::from(b[j]);
                if ((a < b && b < c) || (c < b && b < a))
                    && delta(a, 0) * delta(c, 1) == delta(a, 1) * delta(c, 0)
                {
                    continue;
                }
                clean.push(b);
            }
            if clean.len() < 3 {
                return None;
            }
            clean.push(clean[0]);
            cycles.push(clean);
        } else {
            positions.insert(p, path.len());
            path.push(p);
        }
    }
    if path.len() != 1 || cycles.len() < 2 {
        return None;
    }
    let owner = cycles
        .iter()
        .enumerate()
        .max_by_key(|(_, r)| {
            crate::Contour {
                xy: r.as_flattened(),
                exact: None,
            }
            .twice_area()
            .abs()
        })?
        .0;
    cycles.swap(0, owner);
    let result = Contours::checked(
        cycles
            .into_iter()
            .map(|r| r.into_iter().map(|p| p.map(f64::from)).collect())
            .collect(),
    )
    .ok()?;
    certificate::preserves(&result, &[points.to_vec()]).then_some(result)
}

/// Resolve each non-simple file walk independently, never grouping unrelated
/// elements by layer or winding. Untouched low-level libraries keep their walks.
pub fn resolve_import(cell: &mut crate::Cell) -> Result<(), String> {
    let mut out = Vec::with_capacity(cell.elements.len());
    for (index, element) in cell.elements.iter().enumerate() {
        if let Element::Boundary(b) = element {
            if b.geometry.hole_count() == 0 && !simple_walk(&b.geometry) {
                let pieces = match unbridge(&b.geometry) {
                    Some(owner) => vec![owner],
                    None => material(union_all(&[polygon(&b.geometry, false)]), false),
                };
                if pieces.is_empty() {
                    // A thin XOR sliver can snap to an out-and-back walk.
                    // Ignore it only if every directed edge cancels exactly:
                    // zero signed area alone also describes a bow tie.
                    let walk = b.geometry.exterior();
                    let points = walk.points();
                    if points.len() >= 4
                        && points.first() == points.last()
                        && !b.geometry.has_exact()
                        && certificate::preserves(&b.geometry, &[])
                    {
                        continue;
                    }
                    return Err(format!(
                        "cell {:?}, element {index}: empty or invalid boundary",
                        cell.name
                    ));
                }
                out.extend(pieces.into_iter().map(|geometry| {
                    Element::Boundary(Boundary {
                        geometry,
                        ..b.clone()
                    })
                }));
                continue;
            }
        }
        out.push(element.clone());
    }
    cell.elements = out;
    Ok(())
}

/// Project before snapping only for a single-list consumer that needs
/// fractional database units. Geometry operations use the contours directly.
pub fn exact_walks(g: &Contours) -> Vec<Vec<[f64; 2]>> {
    if g.hole_count() == 0 {
        return vec![g.exterior().coordinates().collect()];
    }
    let mut walks = projection::exact(MultiPolygon::new(vec![polygon(g, true)]));
    for r in &mut walks {
        if let Some(&p) = r.first() {
            r.push(p)
        }
    }
    walks
}

/// Only a point-list consumer should call this. Preserve plain walk order.
pub fn walks(g: &Contours) -> Result<Vec<Ring>, &'static str> {
    if let Some(parts) = snapped_parts(g) {
        let mut out = Vec::new();
        for part in parts {
            out.extend(walks(&part)?)
        }
        return Ok(out);
    }
    if g.hole_count() == 0 {
        return Ok(vec![g.exterior().points().to_vec()]);
    }
    let mut walks = projection::checked_grid(MultiPolygon::new(vec![polygon(g, false)]))?;
    for r in &mut walks {
        if let Some(&p) = r.first() {
            r.push(p);
        }
    }
    if walks.is_empty() || !certificate::preserves(g, &walks) {
        return Err("polygon projection changed the filled set");
    }
    Ok(walks)
}

/// Project for a file writer, preserving the boundary's element properties.
pub(crate) fn project_boundary(b: &Boundary) -> Result<Vec<Element>, std::io::Error> {
    let rings = walks(&b.geometry)
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))?;
    Ok(rings
        .into_iter()
        .map(|walk| {
            Element::Boundary(Boundary {
                geometry: Contours::from(walk.into_iter().flatten().collect::<Vec<_>>()),
                ..b.clone()
            })
        })
        .collect())
}

#[cfg(test)]
fn boundary_ring(b: &Boundary) -> Ring {
    b.geometry.exterior().points().to_vec()
}

/// A ring without its closing point, for a ring that may carry one (an
/// imported boundary does), so `add_polygon` closes it exactly once.
pub fn open_ring(ring: &Ring) -> Ring {
    if ring.len() > 1 && ring.first() == ring.last() {
        ring[..ring.len() - 1].to_vec()
    } else {
        ring.clone()
    }
}

#[cfg(test)]
fn boundary_of((layer, datatype): Layer, ring: &Ring) -> Boundary {
    let mut xy: Vec<i32> = ring.iter().flatten().copied().collect();
    if ring.len() >= 3 {
        xy.extend_from_slice(&ring[0]);
    }
    Boundary {
        elflags: None,
        plex: None,
        layer,
        datatype,
        geometry: xy.into(),
        props: Vec::new(),
    }
}

/// `ring` wound counter-clockwise (positive area), so the `NonZero` fill rule
/// adds every polygon instead of cancelling an opposite winding.
fn positive(ring: &Ring) -> Ring {
    // An imported boundary may carry its closing point; drop it so the polygon
    // is one simple ring and geo does not see a degenerate sliver.
    let ring = open_ring(ring);
    let mut twice: i128 = 0;
    for index in 0..ring.len() {
        let next = (index + 1) % ring.len();
        twice += i128::from(ring[index][0]) * i128::from(ring[next][1])
            - i128::from(ring[next][0]) * i128::from(ring[index][1]);
    }
    if twice < 0 {
        ring.iter().rev().copied().collect()
    } else {
        ring
    }
}

fn to_multi(rings: &[Ring]) -> MultiPolygon<f64> {
    let polygons = rings
        .iter()
        .filter(|ring| ring.len() >= 3)
        .map(|ring| {
            let coords: Vec<Coord<f64>> = positive(ring)
                .iter()
                .map(|point| Coord {
                    x: f64::from(point[0]),
                    y: f64::from(point[1]),
                })
                .collect();
            Polygon::new(LineString::new(coords), Vec::new())
        })
        .collect();
    MultiPolygon::new(polygons)
}

fn round(value: f64) -> i32 {
    value.round() as i32
}

fn open_ring_exact(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if ring.len() > 1 && ring.first() == ring.last() {
        ring[..ring.len() - 1].to_vec()
    } else {
        ring.to_vec()
    }
}

fn positive_exact(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let ring = open_ring_exact(ring);
    let mut twice = 0.0f64;
    for index in 0..ring.len() {
        let next = (index + 1) % ring.len();
        twice += ring[index][0] * ring[next][1] - ring[next][0] * ring[index][1];
    }
    if twice < 0.0 {
        ring.into_iter().rev().collect()
    } else {
        ring
    }
}

#[cfg(test)]
fn boundary_of_exact((layer, datatype): Layer, ring: &[[f64; 2]]) -> Boundary {
    let mut closed = ring.to_vec();
    if closed.len() >= 3 {
        closed.push(closed[0]);
    }
    let xy: Vec<i32> = closed
        .iter()
        .flat_map(|[x, y]| [round(*x), round(*y)])
        .collect();
    let off_grid = !closed
        .iter()
        .flatten()
        .all(|&value| (value - value.round()).abs() < 1e-6);
    let mut geometry = Contours::from(xy);
    geometry.set_exact(off_grid.then_some(closed));
    Boundary {
        elflags: None,
        plex: None,
        layer,
        datatype,
        geometry,
        props: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The signed area of a set of simple rings (a ring per triangle sums to
    /// the region's area).
    fn rings_area(rings: &[Ring]) -> i64 {
        rings
            .iter()
            .map(|ring| {
                let mut sum = 0i64;
                for index in 0..ring.len() {
                    let [x1, y1] = ring[index];
                    let [x2, y2] = ring[(index + 1) % ring.len()];
                    sum += i64::from(x1) * i64::from(y2) - i64::from(x2) * i64::from(y1);
                }
                sum.abs() / 2
            })
            .sum()
    }

    /// A point-sampled circle, for a rounded annulus.
    fn circle(radius: f64, points: usize) -> Vec<[i32; 2]> {
        (0..points)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / points as f64;
                [
                    (radius * angle.cos()).round() as i32,
                    (radius * angle.sin()).round() as i32,
                ]
            })
            .collect()
    }

    #[test]
    fn distant_features_keep_a_single_database_unit() {
        let bar = |x| vec![[x, 0], [x + 1, 0], [x + 1, 17], [x, 17]];
        let a = vec![bar(-1_000_000_001)];
        let b = vec![bar(1_000_000_000)];
        let both = vec![a[0].clone(), b[0].clone()];
        assert_eq!(rings_area(&union_rings(&both)), 34);
        assert_eq!(rings_area(&combine(&a, &b, Op::Or)), 34);
        assert_eq!(rings_area(&combine(&both, &a, Op::And)), 17);
        assert_eq!(rings_area(&combine(&a, &b, Op::Not)), 17);
        assert_eq!(rings_area(&combine(&a, &b, Op::Xor)), 34);
    }

    #[test]
    fn buffering_distant_bars_keeps_a_one_unit_offset() {
        let bar = |x| vec![[x, 0], [x + 7, 0], [x + 7, 17], [x, 17]];
        let bars = [bar(-1_000_000_030), bar(1_000_000_000)];
        for d in [1, -1] {
            let actual = buffer(&bars, f64::from(d));
            assert_eq!(actual.len(), 2);
            for x in [-1_000_000_030, 1_000_000_000] {
                let expected = [
                    [x - d, -d],
                    [x + 7 + d, -d],
                    [x + 7 + d, 17 + d],
                    [x - d, 17 + d],
                ];
                assert!(
                    actual
                        .iter()
                        .any(|ring| ring.len() == 4 && expected.iter().all(|p| ring.contains(p))),
                    "{actual:?}"
                );
            }
        }
    }

    #[test]
    fn import_skips_only_proven_empty_retraces() {
        let boundary = |ring| Element::Boundary(boundary_of((1, 0), &ring));
        let mut cell = crate::Cell {
            id: crate::CellId::new(0),
            name: "xor".into(),
            timestamps: [0; 12],
            elements: vec![
                boundary(vec![[0, 0], [10, 0], [0, 0]]),
                boundary(vec![[0, 0], [10, 10], [0, 10], [10, 0]]),
            ],
            ports: vec![],
            info: Default::default(),
            bbox: crate::Bbox::EMPTY,
        };
        resolve_import(&mut cell).unwrap();
        assert_eq!(cell.elements.len(), 2);
        for element in cell.elements {
            let Element::Boundary(b) = element else {
                unreachable!()
            };
            assert_eq!(b.geometry.twice_area().abs(), 50);
        }
    }

    #[test]
    fn full_grid_winding_does_not_overflow() {
        let lo = i32::MIN;
        let hi = i32::MAX;
        let boundary = vec![[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
        assert_eq!(positive(&boundary), boundary);
    }

    #[test]
    fn unbridge_is_independent_of_start_vertex_and_winding() {
        let mut walk = vec![
            [0, 0],
            [0, 3],
            [3, 3],
            [7, 3],
            [7, 7],
            [3, 7],
            [3, 3],
            [0, 3],
            [0, 10],
            [10, 10],
            [10, 0],
        ];
        for _ in 0..2 {
            for _ in 0..walk.len() {
                let mut closed = walk.clone();
                closed.push(walk[0]);
                let g = Contours::from(closed.into_iter().flatten().collect::<Vec<_>>());
                let owner = unbridge(&g).unwrap();
                assert_eq!(owner.hole_count(), 1);
                assert_eq!(owner.twice_area(), 168);
                assert_eq!(owner.exterior().points().len(), 5);
                walk.rotate_left(1);
            }
            walk.reverse();
        }
        walk[2..7].reverse();
        walk.push(walk[0]);
        assert!(unbridge(&Contours::from(
            walk.into_iter().flatten().collect::<Vec<_>>()
        ))
        .is_none());
    }

    #[test]
    fn combine_produces_every_operation() {
        let a = vec![vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000]]];
        let b = vec![vec![[500, 500], [1500, 500], [1500, 1500], [500, 1500]]];
        assert_eq!(rings_area(&combine(&a, &b, Op::And)), 250_000);
        assert_eq!(rings_area(&combine(&a, &b, Op::Or)), 1_750_000);
        assert_eq!(rings_area(&combine(&a, &b, Op::Xor)), 1_500_000);
        assert_eq!(rings_area(&combine(&a, &b, Op::Not)), 750_000);
    }

    #[test]
    fn combine_normalizes_overlapping_operands() {
        // Two overlapping boundaries in one operand are its **union**, not an
        // even-odd cancellation: `and`/`xor`/`not` must agree with the merged
        // region.
        let a = vec![
            vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000]],
            vec![[500, 500], [1500, 500], [1500, 1500], [500, 1500]],
        ];
        let union = vec![vec![
            [0, 0],
            [1000, 0],
            [1000, 500],
            [1500, 500],
            [1500, 1500],
            [500, 1500],
            [500, 1000],
            [0, 1000],
        ]];
        assert_eq!(rings_area(&combine(&a, &union, Op::And)), 1_750_000);
        assert_eq!(rings_area(&combine(&a, &union, Op::Xor)), 0);
        assert_eq!(rings_area(&combine(&a, &union, Op::Not)), 0);
        assert_eq!(rings_area(&combine(&union, &a, Op::Not)), 0);
        assert_eq!(rings_area(&combine(&a, &union, Op::Or)), 1_750_000);
    }

    #[test]
    fn a_single_boundary_uses_nonzero_fill_too() {
        // This window is strictly inside the twice-wound center of a star.
        // Its intersection must be solid even without another boundary
        // on the same input layer to trigger the preliminary union.
        // Choose a scale divisible by 49, 5, 4 and 3 so all intersections
        // and the bridge to the window land exactly on the grid.
        const U: i32 = 2940;
        let scale = |ring: Ring| vec![ring.into_iter().map(|p| p.map(|x| x * U)).collect()];
        let window = scale(vec![[4, 4], [6, 4], [6, 5], [4, 5]]);
        let mut star = scale(vec![[0, 6], [10, 6], [2, 0], [5, 10], [8, 0]]);
        let area = 2 * i64::from(U).pow(2);
        for _ in 0..2 {
            assert_eq!(rings_area(&combine(&star, &window, Op::And)), area);
            assert!(combine(&window, &star, Op::Not).is_empty());
            let solid = rings_area(&combine(&star, &window, Op::Or));
            assert_eq!(rings_area(&combine(&star, &window, Op::Xor)), solid - area);
            assert_eq!(rings_area(&combine(&star, &window, Op::Not)), solid - area);
            star[0].reverse();
        }
    }

    #[test]
    fn difference_and_offset_keep_the_void_and_its_independent_island() {
        use geo::{Area, Contains, Point};

        let square = |r: i32| as_region(&[vec![[-r, -r], [r, -r], [r, r], [-r, r]]]);
        let frame = overlay(square(5), square(3), Op::Not);
        let plate = overlay(frame, square(1), Op::Or);
        assert_eq!(plate.unsigned_area(), 68.0);
        let expanded = offset(&plate, 0.5);
        // 11² exterior - 5² opening + 3² island. No grid projection in between.
        assert_eq!(expanded.unsigned_area(), 105.0);
        for region in [plate, expanded] {
            assert_eq!(region.0.len(), 2);
            assert_eq!(region.iter().map(|p| p.interiors().len()).sum::<usize>(), 1);
            assert!(region.contains(&Point::new(0., 0.)));
            assert!(!region.contains(&Point::new(2., 0.)));
            assert!(region.contains(&Point::new(4., 0.)));
        }
    }

    #[test]
    fn combine_bridges_a_square_hole() {
        let outer = vec![vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000]]];
        let inner = vec![vec![[250, 250], [750, 250], [750, 750], [250, 750]]];
        let rings = combine(&outer, &inner, Op::Not);
        assert_eq!(rings_area(&rings), 1_000_000 - 250_000);
        assert_eq!(rings.len(), 1, "the hole is bridged, not triangulated");
        assert!(rings.iter().all(|ring| ring.len() >= 3));
    }

    #[test]
    fn bridge_links_a_round_annulus() {
        // Like `ring_single_heater`'s waveguide: one bridged ring, not a fan of
        // triangles.
        let rings = combine(&[circle(5000.0, 128)], &[circle(3000.0, 128)], Op::Not);
        assert_eq!(rings.len(), 1, "one bridged ring, not 126 triangles");
        let expected = std::f64::consts::PI * (5000.0f64.powi(2) - 3000.0f64.powi(2));
        let area = rings_area(&rings) as f64;
        assert!(
            (area - expected).abs() / expected < 0.01,
            "the annulus area, within the 128-gon's rounding: {area} against {expected}"
        );
    }

    #[test]
    fn buffering_a_bridged_hole_does_not_open_a_slit() {
        let outer = vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000]];
        let inner = vec![[250, 250], [750, 250], [750, 750], [250, 750]];
        let bridged = combine(
            std::slice::from_ref(&outer),
            std::slice::from_ref(&inner),
            Op::Not,
        );
        let polygon = Polygon::new(
            LineString::from(
                outer
                    .iter()
                    .map(|p| (f64::from(p[0]), f64::from(p[1])))
                    .collect::<Vec<_>>(),
            ),
            vec![LineString::from(
                inner
                    .iter()
                    .map(|p| (f64::from(p[0]), f64::from(p[1])))
                    .collect::<Vec<_>>(),
            )],
        );
        for distance in [-100.0, 100.0] {
            let expected = projection::grid(
                polygon.buffer_with_style(BufferStyle::new(distance).line_join(SIZE_JOIN)),
            );
            let actual = buffer(&bridged, distance);
            assert_eq!(
                rings_area(&actual),
                rings_area(&expected),
                "a zero-width hole bridge is not a physical edge at buffer {distance}"
            );
        }
    }

    #[test]
    fn buffer_expands_and_shrinks() {
        let a = vec![vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000]]];
        assert!(rings_area(&buffer(&a, 100.0)) > 1_000_000);
        assert!(rings_area(&buffer(&a, -100.0)) < 1_000_000);
    }

    #[test]
    fn a_closed_ring_is_merged_open() {
        // An imported boundary carries its closing point; `union_rings` must
        // drop it rather than see a degenerate sliver.
        let square = |n: i32| vec![[0, 0], [n, 0], [n, n], [0, n], [0, 0]];
        assert_eq!(rings_area(&union_rings(&[square(1000)])), 1_000_000);
        assert_eq!(
            rings_area(&union_rings(&[square(1000), square(1000)])),
            1_000_000,
            "a coincident duplicate counts once"
        );
    }

    #[test]
    fn merge_elements_exact_welds_on_grid_t_junction() {
        let mut elements = vec![
            Element::Boundary(boundary_of(
                (1, 0),
                &vec![[0, -1250], [5500, -1250], [5500, 1250], [0, 1250]],
            )),
            Element::Boundary(boundary_of(
                (1, 0),
                &vec![[-10000, -500], [0, -500], [0, 500], [-10000, 500]],
            )),
        ];
        merge_elements_exact(&mut elements, None);
        assert_eq!(elements.len(), 1);
        let Element::Boundary(merged) = &elements[0] else {
            panic!("expected boundary");
        };
        assert!(!merged.geometry.has_exact());
        assert_eq!(
            rings_area(&[open_ring(&boundary_ring(merged))]),
            5500 * 2500 + 10000 * 1000
        );
    }

    #[test]
    fn merge_elements_exact_preserves_fractional_points() {
        let a = boundary_of_exact(
            (1, 0),
            &[[0.0, 0.0], [1000.4, 0.0], [1000.4, 500.0], [0.0, 500.0]],
        );
        let b = boundary_of_exact(
            (1, 0),
            &[
                [1000.4, 0.0],
                [2000.4, 0.0],
                [2000.4, 500.0],
                [1000.4, 500.0],
            ],
        );
        let mut elements = vec![Element::Boundary(a), Element::Boundary(b)];
        merge_elements_exact(&mut elements, None);
        assert_eq!(elements.len(), 1);
        let Element::Boundary(merged) = &elements[0] else {
            panic!("expected boundary");
        };
        let exact = merged
            .geometry
            .exterior()
            .exact
            .expect("fractional exact points kept after merge");
        let max_x = exact
            .iter()
            .map(|point| point[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((max_x - 2000.4).abs() < 1e-6, "max_x={max_x}");
    }
}
