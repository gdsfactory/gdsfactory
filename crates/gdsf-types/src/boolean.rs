//! Polygon booleans over the `geo` crate.
//!
//! The **ring core**: pure geometry over [`Boundary`] / [`Element`] — `Layer`,
//! `Ring`, `Op`, `combine`, `union_rings`, `buffer` and `merge_elements` — with
//! no `Component`. A polygon with a hole is **bridged** (a zero-width slit from
//! the exterior to the hole, as gdstk's `link_holes`) so one
//! polygon is one simple ring; a hole no bridge reaches falls back to a
//! triangulation (`earcutr`).
//!
//! The component-level API (`difference`, `union`, `clip`, ...) lives in
//! `gdsf-sdk::boolean`, which re-exports this module.
//!

use std::collections::{BTreeMap, BTreeSet};

use crate::{Boundary, Element};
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

/// Applies `op` to two polygon sets, as simple rings (holes triangulated away).
///
/// Each operand is a **region**: a multi-boundary operand is normalized to its
/// non-zero filled region before the overlay, so overlapping boundaries in one
/// input count as their union, as KLayout's regions do.
///
/// The general algebra behind a layer stack's `DerivedLayer`; every result
/// ring is simple, so it survives another operation and extrudes as a prism.
#[must_use]
pub fn combine(a: &[Ring], b: &[Ring], op: Op) -> Vec<Ring> {
    // `geo`'s `and`/`xor`/`not` default to the even-odd rule, under which two
    // overlapping boundaries in one operand cancel each other; KLayout treats a
    // layer as the union of its boundaries. The union path already folded under
    // the non-zero rule, which is why only it agreed.
    let a = as_region(a);
    let b = as_region(b);
    let result = match op {
        Op::And => overlay(&a, &b, OpType::Intersection, FillRule::EvenOdd),
        // A union over many polygons must not be one overlay over the whole
        // `MultiPolygon`: a layer of many self-intersecting foundry boundaries
        // (GDS does not require simple rings) makes that blow up in memory.
        // A balanced pairwise fold keeps every overlay small.
        Op::Or => {
            let mut polygons = a.0;
            polygons.extend(b.0);
            union_all(&polygons)
        }
        Op::Xor => overlay(&a, &b, OpType::Xor, FillRule::EvenOdd),
        Op::Not => overlay(&a, &b, OpType::Difference, FillRule::EvenOdd),
    };
    from_multi(result)
}

/// The union of `rings`, as simple rings (holes triangulated away).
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
/// `distance` database units, as simple rings.
///
/// `geo`'s buffer with a miter join, matching KLayout's `Region.sized`.
#[must_use]
pub fn buffer(rings: &[Ring], distance: f64) -> Vec<Ring> {
    // Recover real exteriors and holes before offsetting: a serialization
    // bridge has zero width and must not become an eroded slit.
    let empty = MultiPolygon::new(Vec::new());
    let region = union(&to_multi(rings), &empty);
    from_multi(buffer_region(&region, distance))
}

fn buffer_region(region: &MultiPolygon, distance: f64) -> MultiPolygon {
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
        let polygons: Vec<Ring> = indices
            .iter()
            .map(|&index| match &elements[index] {
                Element::Boundary(boundary) => boundary_ring(boundary),
                _ => unreachable!("the index is a boundary"),
            })
            .collect();
        replacements.insert(
            indices[0],
            merge(&polygons)
                .iter()
                .map(|ring| boundary_of(*key, ring))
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

/// Unions the `Boundary` elements of `elements` per layer, in place, preserving
/// exact `f64` points on any layer that carries them.
///
/// Layers whose boundaries are all on grid follow [`merge_elements`]. Layers
/// where any boundary carries valid `exact_points()` are unioned directly in
/// `f64` space so fractional vertices are not rounded before a subsequent
/// off-grid placement transforms them. Only layers with two or more boundaries
/// are touched; lone boundaries and non-boundary elements are left intact.
pub fn merge_elements_exact(elements: &mut Vec<Element>, layer: Option<Layer>) {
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
        let has_exact = indices.iter().any(|&index| match &elements[index] {
            Element::Boundary(boundary) => boundary.exact_points().is_some(),
            _ => false,
        });
        if !has_exact {
            let polygons: Vec<Ring> = indices
                .iter()
                .map(|&index| match &elements[index] {
                    Element::Boundary(boundary) => boundary_ring(boundary),
                    _ => unreachable!("the index is a boundary"),
                })
                .collect();
            replacements.insert(
                indices[0],
                merge(&polygons)
                    .iter()
                    .map(|ring| boundary_of(*key, ring))
                    .collect(),
            );
        } else {
            let polygons: Vec<Vec<[f64; 2]>> = indices
                .iter()
                .map(|&index| match &elements[index] {
                    Element::Boundary(boundary) => boundary_ring_exact(boundary),
                    _ => unreachable!("the index is a boundary"),
                })
                .collect();
            replacements.insert(
                indices[0],
                merge_exact(&polygons)
                    .iter()
                    .map(|ring| boundary_of_exact(*key, ring))
                    .collect(),
            );
        }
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

/// `rings` as a non-zero region: a **multi-boundary** operand is unioned, so
/// its overlapping boundaries count as their union, as KLayout's regions do. A single ring is already a region, and is left exactly as
/// `to_multi` built it so a bridged hole keeps its winding.
fn as_region(rings: &[Ring]) -> MultiPolygon<f64> {
    let multi = to_multi(rings);
    if multi.0.len() > 1 {
        union_all(&multi.0)
    } else {
        multi
    }
}

/// The union of `rings`, as simple rings (holes bridged away).
///
/// `geo`'s default fill rule is *even-odd*, under which overlapping polygons
/// would cancel; a geometric union is the *non-zero* filled region, so overlap
/// counts as inside.
///
fn merge(rings: &[Ring]) -> Vec<Ring> {
    from_multi(union_all(&to_multi(rings).0))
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
    overlay(a, b, OpType::Union, FillRule::NonZero)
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

fn overlay(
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

pub fn boundary_ring(boundary: &Boundary) -> Ring {
    boundary
        .xy
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| [pair[0], pair[1]])
        .collect()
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

fn boundary_of((layer, datatype): Layer, ring: &Ring) -> Boundary {
    let mut xy: Vec<i32> = ring.iter().flatten().copied().collect();
    if ring.len() >= 3 {
        xy.extend_from_slice(&ring[0]);
    }
    Boundary {
        exact: None,
        elflags: None,
        plex: None,
        layer,
        datatype,
        xy,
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

/// Every polygon as one or more simple rings: a polygon without holes is its
/// exterior ring; a polygon with holes is triangulated, so the pieces have no
/// holes and survive another difference. KLayout merges either back to the
/// same region.
fn from_multi(multi: MultiPolygon<f64>) -> Vec<Ring> {
    // A polygon without a hole is its exterior ring; one with holes is the
    // exterior with each hole bridged in, or its
    // triangulation when no bridge is found.
    let mut rings = Vec::new();
    for polygon in multi {
        let exterior = ring_of(&without_closing_point(polygon.exterior().0.clone()));
        if polygon.interiors().is_empty() {
            rings.push(exterior);
            continue;
        }
        let holes: Vec<Ring> = polygon
            .interiors()
            .iter()
            .map(|interior| ring_of(&without_closing_point(interior.0.clone())))
            .filter(|hole| hole.len() >= 3)
            .collect();
        match link_holes(&exterior, &holes) {
            Some(linked) => rings.push(linked),
            // No valid bridge (a degenerate hole): fall back to a
            // triangulation, which always succeeds.
            None => triangulate(&exterior, &holes, &mut rings),
        }
    }
    rings
}

/// Bridges every hole into its exterior with a zero-width slit, as gdstk's
/// `link_holes`: one simple ring per polygon instead of a
/// triangle per three vertices. `None` when no bridge is found, so the caller
/// triangulates.
fn link_holes(exterior: &Ring, holes: &[Ring]) -> Option<Ring> {
    let mut contour = positive(exterior);
    if contour.len() < 3 {
        return None;
    }
    let mut holes: Vec<Ring> = holes.iter().map(negative).collect();
    // gdstk links holes from their minimum point, first to last.
    holes.sort_by_key(|hole| hole.iter().min().copied());

    for hole in holes {
        let (min_index, hole_min) = hole.iter().enumerate().min_by_key(|&(_, point)| *point)?;
        let hole_min = *hole_min;
        // The bridge leaves the contour on the edge just left of the hole's
        // minimum point, at the closest x on that edge.
        let n = contour.len();
        let mut closest: Option<usize> = None;
        let mut xnew = 0i32;
        for index in 0..n {
            let prev = contour[(index + n - 1) % n];
            let next = contour[index];
            let (py, ny) = (prev[1], next[1]);
            let hy = hole_min[1];
            if (ny <= hy && hy < py) || (py < hy && hy <= ny) {
                let temp = f64::from(prev[0] - next[0]) * f64::from(hy - ny) / f64::from(py - ny);
                let x = next[0] + temp.round() as i32;
                if (x > xnew || closest.is_none()) && x <= hole_min[0] {
                    xnew = x;
                    closest = Some(index);
                }
            } else if py == hy
                && ny == hy
                && ((next[0] <= hole_min[0] && hole_min[0] <= prev[0])
                    || (prev[0] <= hole_min[0] && hole_min[0] <= next[0]))
            {
                // A horizontal edge at the hole's height spans it.
                xnew = hole_min[0];
                closest = Some(index);
                break;
            }
        }
        let index = closest?;
        let p_closest = contour[(index + n - 1) % n];
        let p_new = [xnew, hole_min[1]];
        let rotated: Vec<[i32; 2]> = hole[min_index..]
            .iter()
            .chain(hole[..min_index].iter())
            .copied()
            .collect();
        let mut insert: Vec<[i32; 2]> = Vec::with_capacity(rotated.len() + 3);
        if p_new != p_closest {
            insert.push(p_new);
        }
        insert.extend_from_slice(&rotated);
        insert.push(hole_min);
        insert.push(p_new);
        contour.splice(index..index, insert);
    }
    Some(contour)
}

/// A polygon with holes as triangles, one per three vertices: the fallback when
/// [`link_holes`] finds no bridge.
fn triangulate(exterior: &Ring, holes: &[Ring], rings: &mut Vec<Ring>) {
    let mut vertices: Vec<f64> = Vec::new();
    for point in exterior {
        vertices.push(f64::from(point[0]));
        vertices.push(f64::from(point[1]));
    }
    let mut starts = Vec::new();
    for hole in holes {
        starts.push(vertices.len() / 2);
        for point in hole {
            vertices.push(f64::from(point[0]));
            vertices.push(f64::from(point[1]));
        }
    }
    match earcutr::earcut(&vertices, &starts, 2) {
        Ok(indices) => {
            for triangle in indices.as_chunks::<3>().0 {
                rings.push(
                    triangle
                        .iter()
                        .map(|&index| [vertices[2 * index] as i32, vertices[2 * index + 1] as i32])
                        .collect(),
                );
            }
        }
        Err(_) => rings.push(exterior.clone()),
    }
}

/// `ring` wound clockwise (negative area): a hole, for the bridge traversal.
fn negative(ring: &Ring) -> Ring {
    let mut reversed = positive(ring);
    reversed.reverse();
    reversed
}

fn ring_of(points: &[Coord<f64>]) -> Ring {
    points
        .iter()
        .map(|point| [round(point.x), round(point.y)])
        .collect()
}

fn without_closing_point(mut ring: Vec<Coord<f64>>) -> Vec<Coord<f64>> {
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    ring
}

fn round(value: f64) -> i32 {
    value.round() as i32
}

fn boundary_ring_exact(boundary: &Boundary) -> Vec<[f64; 2]> {
    match boundary.exact_points() {
        Some(points) => points.to_vec(),
        None => boundary
            .xy
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| [f64::from(pair[0]), f64::from(pair[1])])
            .collect(),
    }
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

fn negative_exact(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut reversed = positive_exact(ring);
    reversed.reverse();
    reversed
}

fn merge_exact(rings: &[Vec<[f64; 2]>]) -> Vec<Vec<[f64; 2]>> {
    let polygons: Vec<Polygon<f64>> = rings
        .iter()
        .filter(|ring| ring.len() >= 3)
        .map(|ring| {
            let coords: Vec<Coord<f64>> = positive_exact(ring)
                .into_iter()
                .map(|point| Coord {
                    x: point[0],
                    y: point[1],
                })
                .collect();
            Polygon::new(LineString::new(coords), Vec::new())
        })
        .collect();
    from_multi_exact(union_all(&polygons))
}

fn from_multi_exact(multi: MultiPolygon<f64>) -> Vec<Vec<[f64; 2]>> {
    let mut rings = Vec::new();
    for polygon in multi {
        let exterior: Vec<[f64; 2]> = without_closing_point(polygon.exterior().0.clone())
            .into_iter()
            .map(|point| [point.x, point.y])
            .collect();
        if polygon.interiors().is_empty() {
            rings.push(exterior);
            continue;
        }
        let holes: Vec<Vec<[f64; 2]>> = polygon
            .interiors()
            .iter()
            .map(|interior| {
                without_closing_point(interior.0.clone())
                    .into_iter()
                    .map(|point| [point.x, point.y])
                    .collect::<Vec<_>>()
            })
            .filter(|hole| hole.len() >= 3)
            .collect();
        match link_holes_exact(&exterior, &holes) {
            Some(linked) => rings.push(linked),
            None => triangulate_exact(&exterior, &holes, &mut rings),
        }
    }
    rings
}

fn link_holes_exact(exterior: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> Option<Vec<[f64; 2]>> {
    let mut contour = positive_exact(exterior);
    if contour.len() < 3 {
        return None;
    }
    let cmp_pt = |a: &[f64; 2], b: &[f64; 2]| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]));
    let mut holes: Vec<Vec<[f64; 2]>> = holes.iter().map(|h| negative_exact(h)).collect();
    holes.sort_by(|a, b| {
        let ma = a.iter().min_by(|x, y| cmp_pt(x, y));
        let mb = b.iter().min_by(|x, y| cmp_pt(x, y));
        match (ma, mb) {
            (Some(pa), Some(pb)) => cmp_pt(pa, pb),
            _ => std::cmp::Ordering::Equal,
        }
    });

    for hole in holes {
        let (min_index, &hole_min) = hole
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| cmp_pt(a, b))?;
        let n = contour.len();
        let mut closest: Option<usize> = None;
        let mut xnew = 0.0f64;
        for index in 0..n {
            let prev = contour[(index + n - 1) % n];
            let next = contour[index];
            let (py, ny) = (prev[1], next[1]);
            let hy = hole_min[1];
            if (ny <= hy && hy < py) || (py < hy && hy <= ny) {
                let x = next[0] + (prev[0] - next[0]) * (hy - ny) / (py - ny);
                if (closest.is_none() || x > xnew) && x <= hole_min[0] {
                    xnew = x;
                    closest = Some(index);
                }
            } else if py == hy
                && ny == hy
                && ((next[0] <= hole_min[0] && hole_min[0] <= prev[0])
                    || (prev[0] <= hole_min[0] && hole_min[0] <= next[0]))
            {
                xnew = hole_min[0];
                closest = Some(index);
                break;
            }
        }
        let index = closest?;
        let p_closest = contour[(index + n - 1) % n];
        let p_new = [xnew, hole_min[1]];
        let rotated: Vec<[f64; 2]> = hole[min_index..]
            .iter()
            .chain(hole[..min_index].iter())
            .copied()
            .collect();
        let mut insert: Vec<[f64; 2]> = Vec::with_capacity(rotated.len() + 3);
        if p_new != p_closest {
            insert.push(p_new);
        }
        insert.extend_from_slice(&rotated);
        insert.push(hole_min);
        insert.push(p_new);
        contour.splice(index..index, insert);
    }
    Some(contour)
}

fn triangulate_exact(
    exterior: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    rings: &mut Vec<Vec<[f64; 2]>>,
) {
    let mut vertices: Vec<f64> = Vec::new();
    for point in exterior {
        vertices.push(point[0]);
        vertices.push(point[1]);
    }
    let mut starts = Vec::new();
    for hole in holes {
        starts.push(vertices.len() / 2);
        for point in hole {
            vertices.push(point[0]);
            vertices.push(point[1]);
        }
    }
    match earcutr::earcut(&vertices, &starts, 2) {
        Ok(indices) => {
            for triangle in indices.as_chunks::<3>().0 {
                rings.push(
                    triangle
                        .iter()
                        .map(|&index| [vertices[2 * index], vertices[2 * index + 1]])
                        .collect(),
                );
            }
        }
        Err(_) => rings.push(exterior.to_vec()),
    }
}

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
    Boundary {
        exact: off_grid.then_some(closed),
        elflags: None,
        plex: None,
        layer,
        datatype,
        xy,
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
    fn full_grid_winding_does_not_overflow() {
        let lo = i32::MIN;
        let hi = i32::MAX;
        let boundary = vec![[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
        assert_eq!(positive(&boundary), boundary);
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
    fn combine_reduces_a_hole_to_simple_rings() {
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
            let expected = from_multi(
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
        assert_eq!(merged.exact, None);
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
            .exact_points()
            .expect("fractional exact points kept after merge");
        let max_x = exact
            .iter()
            .map(|point| point[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((max_x - 2000.4).abs() < 1e-6, "max_x={max_x}");
    }
}
