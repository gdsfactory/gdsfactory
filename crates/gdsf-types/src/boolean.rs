//! Polygon booleans over native contours and i_overlay.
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

mod sizing;
pub use sizing::sized;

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
        round,
        &mut triangles,
    )?;
    if !certificate::preserves(g, &triangles) {
        return Err("incomplete polygon cap");
    }
    Ok(triangles)
}

use std::collections::BTreeMap;

mod spacing;
pub use spacing::fix_spacing;

use crate::{Boundary, Contours, Element};
mod fractional;
pub(crate) mod grid;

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
    let region = grid::overlay(grid::rings(a), grid::rings(b), op);
    projection::grid(&grid::material(
        region,
        a.iter().chain(b).map(Vec::as_slice),
    ))
}

/// The union of `rings`, with holes bridged where possible.
#[must_use]
pub fn union_rings(rings: &[Ring]) -> Vec<Ring> {
    projection::grid(&grid::material(
        grid::union(&grid::rings(rings)),
        rings.iter().map(Vec::as_slice),
    ))
}

/// Expand or shrink the filled region, not the slit used to serialize a hole.
#[must_use]
pub fn buffer(rings: &[Ring], distance: f64) -> Vec<Ring> {
    projection::grid(&buffer_region(
        grid::outline_input(grid::union(&grid::rings(rings))),
        distance,
    ))
}

fn buffer_region(paths: Vec<Vec<[f64; 2]>>, distance: f64) -> Vec<Contours> {
    grid::rounded(fractional::offset(&paths, distance), |p| p.map(round))
}

/// Open a merged region at an inclusive minimum width in grid units, keeping
/// each island's holes. For grid-aligned regions keep the erosion off grid:
/// rounding a half-unit twice translates the shape even if no material should
/// be removed.
#[must_use]
pub fn fix_width_polygons(polys: &[Contours], minimum: f64) -> Vec<Contours> {
    let region = grid::union(&grid::operand(polys));
    if minimum <= 0.0 {
        return grid::material(region, polys.iter().flat_map(grid::runs));
    }
    // A W-pixel square spans W-1 between its outer pixel centers.
    // Eroding by that radius leaves one row of centers in a W-wide
    // strip, but none at W-1. Keep half-DBU edges through both passes.
    let (orthogonal, slopes): (Vec<_>, Vec<_>) = region.into_iter().partition(|shape| {
        shape.iter().all(|ring| {
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .all(|(a, b)| a.x == b.x || a.y == b.y)
        })
    });
    let mut opened = grid::material(
        grid::open_square(orthogonal, minimum),
        polys.iter().flat_map(grid::runs),
    );
    if !slopes.is_empty() {
        // Retain the established two snapped passes for sloped outlines.
        let half = minimum / 2.0;
        let eroded = buffer_region(grid::outline_input(slopes), -half);
        opened.extend(buffer_polygons(&eroded, half));
    }
    opened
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
    let mut groups: Vec<(Layer, &[usize])> = by_layer
        .iter()
        .filter(|(_, indices)| indices.len() >= 2)
        .map(|(&key, indices)| (key, indices.as_slice()))
        .collect();
    if groups.is_empty() {
        return;
    }
    // Keep only one replacement per merged layer, ordered by insertion point.
    groups.sort_unstable_by_key(|(_, indices)| indices[0]);
    let total = groups
        .iter()
        .map(|(_, indices)| indices.len())
        .sum::<usize>();
    let merged: Vec<Vec<Boundary>> = if groups.len() >= 2 && total >= MERGE_PARALLEL_MIN_SHAPES {
        #[cfg(not(target_family = "wasm"))]
        {
            use rayon::prelude::*;
            groups
                .par_iter()
                .map(|&(key, indices)| merged_group(elements, key, indices, keep_exact))
                .collect()
        }
        #[cfg(target_family = "wasm")]
        {
            groups
                .iter()
                .map(|&(key, indices)| merged_group(elements, key, indices, keep_exact))
                .collect()
        }
    } else {
        groups
            .iter()
            .map(|&(key, indices)| merged_group(elements, key, indices, keep_exact))
            .collect()
    };
    let mut removed = vec![false; elements.len()];
    for (_, indices) in &groups {
        for &index in &indices[1..] {
            removed[index] = true;
        }
    }
    let mut replacements = groups.iter().zip(merged).peekable();
    let mut result: Vec<Element> = Vec::with_capacity(elements.len());
    for (index, element) in std::mem::take(elements).into_iter().enumerate() {
        if removed[index] {
            continue;
        }
        if let Some((_, boundaries)) = replacements.next_if(|((_, indices), _)| indices[0] == index)
        {
            result.extend(boundaries.into_iter().map(Element::Boundary));
        } else {
            result.push(element);
        }
    }
    *elements = result;
}

fn merged_group(
    elements: &[Element],
    key: Layer,
    indices: &[usize],
    keep_exact: bool,
) -> Vec<Boundary> {
    let inputs = indices.iter().map(|&i| match &elements[i] {
        Element::Boundary(b) => &b.geometry,
        _ => unreachable!("indexed boundary"),
    });
    union_polygons(inputs, keep_exact)
        .into_iter()
        .map(|geometry| Boundary {
            layer: key.0,
            datatype: key.1,
            geometry,
            elflags: None,
            plex: None,
            props: Vec::new(),
        })
        .collect()
}

// Above this size a fold branch is worth a rayon task; smaller merges stay serial.
const FOLD_PARALLEL_MIN_SHAPES: usize = 64;
// Parallelize layers only once the whole merge is worth the scheduling.
const MERGE_PARALLEL_MIN_SHAPES: usize = 128;

/// A single overlay of thousands of overlapping, self-intersecting GDS
/// walks can explode in memory. Normalize pairs in a balanced tree instead.
/// Even a lone input must go through non-zero fill to resolve crossings.
fn fold<T: Send + Sync>(shapes: &[T], union: fn(&[T], &[T]) -> Vec<T>) -> Vec<T> {
    match shapes.len() {
        0 => Vec::new(),
        // Keep the two winding counters separate. Independent opposite
        // lobes of self-crossing walks must not cancel one another.
        1 | 2 => union(&shapes[..1], &shapes[1..]),
        // At this threshold both halves hold at least two shapes, so neither
        // takes the single-slice path above.
        n if n >= FOLD_PARALLEL_MIN_SHAPES => {
            let (a, b) = shapes.split_at(n / 2);
            #[cfg(not(target_family = "wasm"))]
            let (left, right) = rayon::join(|| fold(a, union), || fold(b, union));
            #[cfg(target_family = "wasm")]
            let (left, right) = (fold(a, union), fold(b, union));
            union(&left, &right)
        }
        n => {
            let (a, b) = shapes.split_at(n / 2);
            let left;
            let a = if a.len() == 1 {
                a
            } else {
                left = fold(a, union);
                &left
            };
            union(a, &fold(b, union))
        }
    }
}

/// Keep exact geometry until a grid consumer needs it: an ancestor can
/// still magnify a hole which disappears in the child's rounded preview.
pub fn snapped_parts(g: &Contours) -> Option<Vec<Contours>> {
    (g.has_exact() && g.hole_count() != 0).then(|| grid::snapped_parts(g))
}

/// Subtract each polygon's interiors before union, never from the entire
/// layer (a sibling may be an island inside the opening).
pub fn union_polygons<'a>(
    polys: impl IntoIterator<Item = &'a Contours>,
    exact: bool,
) -> Vec<Contours> {
    if exact {
        fractional::exact_union(polys)
    } else {
        let input: Vec<_> = polys.into_iter().collect();
        grid::material(
            grid::union(&grid::operand(input.iter().copied())),
            input.into_iter().flat_map(grid::runs),
        )
    }
}

pub fn combine_polygons(a: &[Contours], b: &[Contours], op: Op) -> Vec<Contours> {
    grid::material(
        grid::overlay(grid::operand(a), grid::operand(b), op),
        a.iter().chain(b).flat_map(grid::runs),
    )
}

pub fn buffer_polygons(polys: &[Contours], distance: f64) -> Vec<Contours> {
    buffer_region(
        grid::outline_input(grid::union(&grid::operand(polys))),
        distance,
    )
}

/// Checking every pair of edges makes importing a large, simple boundary
/// quadratic. Query only edges whose boxes intersect, stopping at the first
/// contact. Retraced bridges and repeated vertices need resolution too.
fn simple_walk(g: &Contours) -> bool {
    let exterior = g.exterior();
    let points = exterior.points();
    if points.len() <= 17 {
        return crate::contours::validate::simple_grid(points);
    }
    let points: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    crate::contours::validate::simple(&points)
}

/// A retraced bridge is a pair of opposite edges, not an intersection
/// to compute. Peel off closed cycles as vertices repeat, including when
/// the file starts on a hole or deep in a bridge tree. This keeps original
/// vertices without having to run an overlay on the entire walk.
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

enum ImportResolution {
    Keep,
    Skip,
    Pieces(Vec<Contours>),
}

fn resolve_boundary(b: &Boundary) -> Result<ImportResolution, ()> {
    if b.geometry.hole_count() != 0 || simple_walk(&b.geometry) {
        return Ok(ImportResolution::Keep);
    }
    let pieces = match unbridge(&b.geometry) {
        Some(owner) => vec![owner],
        None => union_polygons([&b.geometry], false),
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
            return Ok(ImportResolution::Skip);
        }
        return Err(());
    }
    Ok(ImportResolution::Pieces(pieces))
}

fn resolve_element(element: &Element) -> Result<ImportResolution, ()> {
    match element {
        Element::Boundary(b) => resolve_boundary(b),
        _ => Ok(ImportResolution::Keep),
    }
}

// Small cells stay on the serial path so the fan-out does not cost more than
// checking their boundaries one by one.
const PARALLEL_IMPORT_THRESHOLD: usize = 2048;
const IMPORT_CHUNK: usize = 256;

/// Resolve each non-simple file walk independently, never grouping unrelated
/// elements by layer or winding. Untouched low-level libraries keep their walks.
fn resolve_chunk(
    elements: &[Element],
    base: usize,
) -> Result<Vec<(usize, ImportResolution)>, usize> {
    let mut changes = Vec::new();
    for (offset, element) in elements.iter().enumerate() {
        match resolve_element(element) {
            Ok(ImportResolution::Keep) => {}
            Ok(resolution) => changes.push((base + offset, resolution)),
            Err(()) => return Err(base + offset),
        }
    }
    Ok(changes)
}

pub fn resolve_import(cell: &mut crate::Cell) -> Result<(), String> {
    let changes: Vec<(usize, ImportResolution)> = if cell.elements.len() > PARALLEL_IMPORT_THRESHOLD
    {
        #[cfg(not(target_family = "wasm"))]
        {
            use rayon::prelude::*;
            let chunks: Vec<_> = cell
                .elements
                .par_chunks(IMPORT_CHUNK)
                .enumerate()
                .map(|(chunk_index, chunk)| resolve_chunk(chunk, chunk_index * IMPORT_CHUNK))
                .collect();
            if let Some(index) = chunks
                .iter()
                .find_map(|chunk| chunk.as_ref().err().copied())
            {
                return Err(format!(
                    "cell {:?}, element {index}: empty or invalid boundary",
                    cell.name
                ));
            }
            chunks
                .into_iter()
                .flat_map(|chunk| chunk.expect("errors handled above"))
                .collect()
        }
        #[cfg(target_family = "wasm")]
        {
            resolve_chunk(&cell.elements, 0).map_err(|index| {
                format!(
                    "cell {:?}, element {index}: empty or invalid boundary",
                    cell.name
                )
            })?
        }
    } else {
        resolve_chunk(&cell.elements, 0).map_err(|index| {
            format!(
                "cell {:?}, element {index}: empty or invalid boundary",
                cell.name
            )
        })?
    };
    if changes.is_empty() {
        return Ok(());
    }
    let mut changes = changes.into_iter().peekable();
    let elements = std::mem::take(&mut cell.elements);
    let mut out = Vec::with_capacity(elements.len());
    for (index, element) in elements.into_iter().enumerate() {
        let Some((_, resolution)) = changes.next_if(|(changed, _)| *changed == index) else {
            out.push(element);
            continue;
        };
        match resolution {
            ImportResolution::Keep => unreachable!("untouched elements are omitted"),
            ImportResolution::Skip => {}
            ImportResolution::Pieces(pieces) => {
                let Element::Boundary(b) = element else {
                    unreachable!("only boundaries produce pieces")
                };
                out.extend(pieces.into_iter().map(|geometry| {
                    Element::Boundary(Boundary {
                        geometry,
                        ..b.clone()
                    })
                }));
            }
        }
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
    let mut walks = projection::exact(std::slice::from_ref(g));
    for r in &mut walks {
        if let Some(&p) = r.first() {
            r.push(p)
        }
    }
    walks
}

// A single rectangular hole in a rectangular plate is the common frame case;
// its linked walk is exact and can be emitted without a general projection.
#[inline(always)]
pub(crate) fn rectangular_frame_points(g: &Contours) -> Option<[[i32; 2]; 12]> {
    if g.has_exact() || g.hole_count() != 1 {
        return None;
    }
    let exterior_contour = g.exterior();
    let hole_contour = g.holes().next()?;
    let exterior = exterior_contour.points();
    let hole = hole_contour.points();
    let [e0, e1, e2, e3, e4] = exterior else {
        return None;
    };
    if e0 != e4 {
        return None;
    }
    let [x0, y0] = *e0;
    let [x1, y1] = *e2;
    if x0 >= x1 || y0 >= y1 || *e1 != [x1, y0] || *e3 != [x0, y1] {
        return None;
    }
    let [h0, h1, h2, h3, h4] = hole else {
        return None;
    };
    if h0 != h4 {
        return None;
    }
    let [hx0, hy0] = *h0;
    let [hx1, hy1] = *h2;
    if hx0 >= hx1
        || hy0 >= hy1
        || *h1 != [hx0, hy1]
        || *h3 != [hx1, hy0]
        || !(x0 < hx0 && hx1 < x1 && y0 < hy0 && hy1 < y1)
    {
        return None;
    }
    let bridge = [x0, hy0];
    Some([
        bridge, *h0, *h1, *h2, *h3, *h0, bridge, *e0, *e1, *e2, *e3, bridge,
    ])
}

fn rectangular_frame_walk(g: &Contours) -> Option<Ring> {
    rectangular_frame_points(g).map(|points| points.to_vec())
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
    if let Some(walk) = rectangular_frame_walk(g) {
        return Ok(vec![walk]);
    }
    let mut walks = projection::checked_grid(std::slice::from_ref(g))?;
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
    // is one simple ring without a degenerate last edge.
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
    fn rectangle_batch_matches_pairwise_union_and_preserves_sparse_layers() {
        let rings = vec![
            vec![[0, 0], [4, 0], [4, 3], [0, 3]],
            vec![[6, 3], [6, 0], [2, 0], [2, 3]],
            vec![[6, 0], [8, 0], [8, 3], [6, 3]],
            vec![[8, 3], [9, 3], [9, 4], [8, 4]],
        ];
        let shapes = grid::rings(&rings);
        let expected = fold(&shapes, grid::union_pair);
        assert_eq!(grid::union(&shapes), expected);
        let untouched = Element::Boundary(boundary_of((1, 0), &rings[0]));
        let mut elements = vec![untouched.clone(); 4096];
        for (i, ring) in rings.iter().enumerate() {
            elements[i * 1000] = Element::Boundary(boundary_of((2, 0), ring));
        }
        merge_elements(&mut elements, Some((2, 0)));
        assert_eq!(elements.iter().filter(|e| **e == untouched).count(), 4092);
    }

    #[test]
    fn parallel_import_preserves_order_across_chunk_boundaries() {
        let plain = Element::Boundary(boundary_of((1, 0), &vec![[0, 0], [2, 1], [3, 3], [1, 2]]));
        let mut cell = crate::Cell {
            id: crate::CellId::new(0),
            name: "batch".into(),
            timestamps: [0; 12],
            elements: vec![plain.clone(); PARALLEL_IMPORT_THRESHOLD + 1],
            ports: vec![],
            info: Default::default(),
            bbox: crate::Bbox::EMPTY,
        };
        let storage = cell.elements.as_ptr();
        resolve_import(&mut cell).unwrap();
        assert_eq!(storage, cell.elements.as_ptr());
        cell.elements[IMPORT_CHUNK - 1] =
            Element::Boundary(boundary_of((2, 0), &vec![[0, 0], [10, 0], [0, 0]]));
        cell.elements[IMPORT_CHUNK] = Element::Boundary(boundary_of(
            (3, 0),
            &vec![[0, 0], [10, 10], [0, 10], [10, 0]],
        ));
        resolve_import(&mut cell).unwrap();
        assert_eq!(cell.elements.len(), PARALLEL_IMPORT_THRESHOLD + 1);
        for (i, element) in cell.elements.iter().enumerate() {
            if (IMPORT_CHUNK - 1..=IMPORT_CHUNK).contains(&i) {
                assert!(matches!(element, Element::Boundary(b) if b.layer == 3));
            } else {
                assert_eq!(element, &plain);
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
        let square = |r: i32| grid::rings(&[vec![[-r, -r], [r, -r], [r, r], [-r, r]]]);
        let frame = grid::overlay(square(5), square(3), Op::Not);
        let plate = grid::outline_input(grid::overlay(frame, square(1), Op::Or));
        // 11² exterior - 5² opening + 3² island. No grid projection in between.
        for (distance, expected) in [(0., 68.), (0.5, 105.)] {
            let region = fractional::offset(&plate, distance);
            assert_eq!(region.len(), 2);
            assert_eq!(region.iter().map(|p| p.len() - 1).sum::<usize>(), 1);
            let mut area = 0.;
            for ring in region.iter().flatten() {
                for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                    area += a[0] * b[1] - a[1] * b[0];
                }
            }
            assert_eq!(area / 2., expected);
            for (x, expected) in [(0., true), (2., false), (4., true)] {
                let count = region
                    .iter()
                    .flatten()
                    .flat_map(|r| r.iter().zip(r.iter().cycle().skip(1)))
                    .filter(|(a, b)| (a[1] > 0.) != (b[1] > 0.) && a[0] > x)
                    .count();
                assert_eq!(count % 2 == 1, expected);
            }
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
        for distance in [-100i32, 100] {
            let actual = buffer(&bridged, f64::from(distance));
            assert_eq!(
                rings_area(&actual),
                i64::from((1000 + 2 * distance).pow(2) - (500 - 2 * distance).pow(2)),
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

    #[test]
    fn fix_width_keeps_holes_and_the_inclusive_minimum() {
        let square =
            |x0: f64, y0: f64, x1: f64, y1: f64| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        // A 6x6 frame, 1 unit wide, around a 4x4 hole, plus a 0.999-unit sliver
        // (in thousandths so the minimum is 1000 grid units).
        let frame = Contours::checked(vec![
            square(0., 0., 6000., 6000.),
            square(1000., 1000., 5000., 5000.),
        ])
        .unwrap();
        let sliver = Contours::checked(vec![square(6000., 0., 8000., 999.)]).unwrap();
        let opened = fix_width_polygons(&[frame, sliver], 1000.0);
        assert_eq!(opened.len(), 1);
        assert_eq!(opened[0].hole_count(), 1);
        assert_eq!(opened[0].twice_area(), 2 * 20_000_000);
    }
}
