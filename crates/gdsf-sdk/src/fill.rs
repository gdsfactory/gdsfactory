//! Filling a region with a tiled reference.
//!
//! A fill is a **pattern generator**, not a region arithmetic op: it reads the
//! regions a component (and, through a flattened copy, its children) draws, and
//! places a shared fill **cell** as references where the cell fits. It only ever
//! adds references to the target; it never edits a child.
//!
//! The tiling is a **sweep over the region's boundary**, not a boolean per
//! candidate: for each row of the grid the region's cross-section gives the
//! inside x-intervals and the boundary edges crossing the row's y-band forbid the
//! x-intervals where the box would touch them, so a whole row's runs fall out of
//! interval arithmetic. A fill is then `O(rows × boundary edges)`, independent of
//! how many cells it places.
//!

use std::cmp::Ordering;

use gdsf_types::Bbox;

use crate::boolean::{self, Op, Ring};
use crate::Component;

/// A fill region source: a layer's own boundaries, buffered by `keepout`
/// database units (positive grows, negative shrinks).
#[derive(Clone, Copy, Debug)]
pub struct FillLayer {
    /// The `(layer, datatype)` pair to read.
    pub layer: (i16, i16),
    /// The keepout in database units, applied as a buffer to the layer's rings.
    pub keepout: i32,
}

/// The region `layers` define: each layer's boundaries buffered by its keepout,
/// all unioned into one ring set.
///
#[must_use]
pub fn region(component: &Component, layers: &[FillLayer]) -> Vec<Ring> {
    let mut rings: Vec<Ring> = Vec::new();
    for source in layers {
        let own = boolean::rings_on(component, source.layer);
        rings.extend(boolean::buffer(&own, f64::from(source.keepout)));
    }
    boolean::union_rings(&rings)
}

/// Tiles `fill_cell` over `region` (database-unit rings), anchored at `target`'s
/// lower-left bounding-box corner and stepping `column_pitch`/`row_pitch`
/// database units.
///
/// A cell is placed where its whole bounding box lies inside the region, and its
/// bbox's lower-left corner lands on the grid point. A maximal run of
/// consecutive positions in a row becomes one array reference; longer runs are chunked to
/// the array's column limit. Returns the number of cells placed.
///
pub fn fill(
    target: &mut Component,
    region: &[Ring],
    fill_cell: &Component,
    column_pitch: i32,
    row_pitch: i32,
) -> usize {
    if region.is_empty() || column_pitch <= 0 || row_pitch <= 0 {
        return 0;
    }
    let cell = fill_cell.bbox();
    if cell.is_empty() {
        return 0;
    }
    let frame = target.bbox();
    if frame.is_empty() {
        return 0;
    }
    let origin = frame.min;
    let size = [cell.max[0] - cell.min[0], cell.max[1] - cell.min[1]];
    let bounds = Bbox::from_points(region.iter().flatten().copied());
    let last_i = (bounds.max[0] - origin[0]) / column_pitch;
    let last_j = (bounds.max[1] - origin[1]) / row_pitch;
    if last_i < 0 || last_j < 0 {
        return 0;
    }
    // A zero-width or zero-height cell has no interior for the sweep to test;
    // fall back to the exact per-cell boolean.
    if size[0] <= 0 || size[1] <= 0 {
        return fill_naive(
            target,
            region,
            fill_cell,
            origin,
            size,
            column_pitch,
            row_pitch,
            last_i,
            last_j,
        );
    }

    let edges = boundary_edges(region);
    if edges.is_empty() {
        return 0;
    }
    let mut placed = 0;
    for j in 0..=last_j {
        let y = origin[1] + j * row_pitch;
        for (lo, hi) in row_ranges(&edges, y, size[0], size[1]) {
            let first = ceil_div(lo - i64::from(origin[0]), i64::from(column_pitch)).max(0);
            let last = floor_div(hi - i64::from(origin[0]), i64::from(column_pitch))
                .min(i64::from(last_i));
            if first <= last {
                let start = i32::try_from(first).unwrap_or(i32::MAX);
                let run = i32::try_from(last - first + 1).unwrap_or(i32::MAX);
                placed += emit_run(
                    target,
                    fill_cell,
                    cell.min,
                    origin,
                    start,
                    run,
                    y,
                    column_pitch,
                );
            }
        }
    }
    placed
}

/// Emits one row run as an array reference (chunked to the array column limit),
/// returning how many cells it placed.
#[allow(clippy::too_many_arguments)]
fn emit_run(
    target: &mut Component,
    fill_cell: &Component,
    cell_min: [i32; 2],
    origin: [i32; 2],
    start: i32,
    run: i32,
    y: i32,
    column_pitch: i32,
) -> usize {
    let mut placed = 0;
    let mut first = start;
    let mut left = run;
    while left > 0 {
        let columns = left.min(i32::from(i16::MAX));
        let at = [
            origin[0] + first * column_pitch - cell_min[0],
            y - cell_min[1],
        ];
        if columns == 1 {
            target.add_ref(fill_cell, at, 0.0, false, 1.0);
        } else {
            #[allow(clippy::cast_possible_truncation)]
            target.add_ref_array(
                fill_cell,
                at,
                0.0,
                false,
                1.0,
                columns as i16,
                1,
                f64::from(column_pitch),
                0.0,
            );
        }
        placed += columns as usize;
        first += columns;
        left -= columns;
    }
    placed
}

/// The **true boundary** of `region`: every directed edge of its rings, with
/// coincident opposite edges cancelled.
///
/// Ring projection bridges a hole into its shell with a zero-width slit, so a
/// bridged ring carries each slit edge twice in opposite directions. Those are
/// not the region's boundary (the region is on both sides) and would fool the
/// sweep, so the net traversal per undirected segment is taken and the segments
/// that cancel are dropped.
fn boundary_edges(region: &[Ring]) -> Vec<([i32; 2], [i32; 2])> {
    use std::collections::HashMap;

    let mut net: HashMap<([i32; 2], [i32; 2]), i64> = HashMap::new();
    for ring in region {
        let n = ring.len();
        if n < 3 {
            continue;
        }
        for k in 0..n {
            let a = ring[k];
            let b = ring[(k + 1) % n];
            if a == b {
                continue;
            }
            let (key, sign) = if a <= b { ((a, b), 1) } else { ((b, a), -1) };
            *net.entry(key).or_insert(0) += sign;
        }
    }
    net.into_iter()
        .filter(|(_, value)| *value != 0)
        .map(|(key, _)| key)
        .collect()
}

/// The integer `x` at which a box's lower-left corner may sit for the whole row
/// at `y0` — the valid x-ranges of a box `w` x `h` whose lower-left is at
/// `(x, y0)`.
///
/// A box fits iff its bounding box lies inside the region. The region is
/// constant across the box once no boundary edge enters it, so it is enough
/// that (1) no edge enters the open box and (2) the box's centre is inside. The
/// sweep turns both into intervals:
///
/// - an edge whose x-range over the open y-band is `[a, b]` forbids the
///   lower-left x's `(a - w, b)` (those whose box would touch it);
/// - the region's cross-section at the box's mid-height gives the x's at which
///   the centre is inside, each shifted left by `w / 2`.
///
fn row_ranges(edges: &[([i32; 2], [i32; 2])], y0: i32, w: i32, h: i32) -> Vec<(i64, i64)> {
    let y1 = y0.saturating_add(h);
    let ymid = f64::from(y0) + f64::from(h) / 2.0;
    let mut forbidden: Vec<(i32, i32)> = Vec::new();
    let mut crossings: Vec<f64> = Vec::new();
    for &(a, b) in edges {
        if let Some(range) = band_forbidden(a, b, y0, y1, w) {
            forbidden.push(range);
        }
        if let Some(x) = crossing_at(a, b, ymid) {
            crossings.push(x);
        }
    }
    let forbidden = merge_ranges(forbidden);
    crossings.sort_by(|p, q| p.partial_cmp(q).unwrap_or(Ordering::Equal));

    // Pair the crossings (even-odd) into the region's x-intervals at mid-height
    // and shift each left by half the box width, so a point of it is the box
    // centre; then subtract the forbidden ranges.
    let mut ranges = Vec::new();
    for pair in crossings.as_chunks::<2>().0 {
        let (c0, c1) = (pair[0], pair[1]);
        let lo = (c0 - f64::from(w) / 2.0).ceil();
        let hi = (c1 - f64::from(w) / 2.0).floor();
        if lo <= hi {
            #[allow(clippy::cast_possible_truncation)]
            let (lo, hi) = (lo as i64, hi as i64);
            ranges.extend(subtract_ranges(lo, hi, &forbidden));
        }
    }
    ranges
}

/// The integer x-range a boundary edge `a`..`b` forbids for a box of width `w`
/// in the open y-band `(y0, y1)`, or `None` when the edge does not enter it.
///
/// The edge's x-values over the band span `[xmin, xmax]`; a box at lower-left
/// `x` meets it iff `(x, x + w)` overlaps that span, i.e. `x` is in
/// `(xmin - w, xmax)`.
fn band_forbidden(a: [i32; 2], b: [i32; 2], y0: i32, y1: i32, w: i32) -> Option<(i32, i32)> {
    let (y0f, y1f) = (f64::from(y0), f64::from(y1));
    let (ay, by) = (f64::from(a[1]), f64::from(b[1]));
    let (xmin, xmax) = if a[1] == b[1] {
        // A horizontal edge only enters the open band strictly inside it.
        if ay <= y0f || ay >= y1f {
            return None;
        }
        (f64::from(a[0].min(b[0])), f64::from(a[0].max(b[0])))
    } else {
        let (elow, ehigh) = (ay.min(by), ay.max(by));
        if ehigh <= y0f || elow >= y1f {
            return None;
        }
        let ya = elow.max(y0f);
        let yb = ehigh.min(y1f);
        if ya >= yb {
            return None;
        }
        let slope = (f64::from(b[0]) - f64::from(a[0])) / (by - ay);
        let xa = f64::from(a[0]) + slope * (ya - ay);
        let xb = f64::from(a[0]) + slope * (yb - ay);
        (xa.min(xb), xa.max(xb))
    };
    let lo = (xmin - f64::from(w)).floor() as i64 + 1;
    let hi = xmax.ceil() as i64 - 1;
    if lo > hi {
        return None;
    }
    Some((clamp_i32(lo), clamp_i32(hi)))
}

/// The x at which a non-horizontal edge crosses height `ymid`, half-open in y
/// (`min(y) <= ymid < max(y)`) so a vertex is counted once.
fn crossing_at(a: [i32; 2], b: [i32; 2], ymid: f64) -> Option<f64> {
    if a[1] == b[1] {
        return None;
    }
    let (ay, by) = (f64::from(a[1]), f64::from(b[1]));
    let (elow, ehigh) = (ay.min(by), ay.max(by));
    if elow <= ymid && ymid < ehigh {
        let t = (ymid - ay) / (by - ay);
        Some(f64::from(a[0]) + t * (f64::from(b[0]) - f64::from(a[0])))
    } else {
        None
    }
}

/// Merges the overlapping and touching forbidden ranges, sorted.
fn merge_ranges(mut ranges: Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(i32, i32)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1.saturating_add(1) {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

/// The free integer sub-ranges of `[lo, hi]` after removing `forbidden`.
fn subtract_ranges(lo: i64, hi: i64, forbidden: &[(i32, i32)]) -> Vec<(i64, i64)> {
    let mut free = Vec::new();
    let mut cursor = lo;
    for &(flo, fhi) in forbidden {
        let (flo, fhi) = (i64::from(flo), i64::from(fhi));
        if fhi < cursor {
            continue;
        }
        if flo > hi {
            break;
        }
        if flo > cursor {
            free.push((cursor, (flo - 1).min(hi)));
        }
        cursor = cursor.max(fhi + 1);
        if cursor > hi {
            break;
        }
    }
    if cursor <= hi {
        free.push((cursor, hi));
    }
    free
}

fn ceil_div(a: i64, b: i64) -> i64 {
    -((-a).div_euclid(b))
}

fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

fn clamp_i32(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// The exact per-cell boolean, for a degenerate fill cell the sweep cannot test.
#[allow(clippy::too_many_arguments)]
fn fill_naive(
    target: &mut Component,
    region: &[Ring],
    fill_cell: &Component,
    origin: [i32; 2],
    size: [i32; 2],
    column_pitch: i32,
    row_pitch: i32,
    last_i: i32,
    last_j: i32,
) -> usize {
    let cell_min = fill_cell.bbox().min;
    let mut placed = 0;
    for j in 0..=last_j {
        let y = origin[1] + j * row_pitch;
        let mut i = 0;
        while i <= last_i {
            if !fits_boolean(region, [origin[0] + i * column_pitch, y], size) {
                i += 1;
                continue;
            }
            let start = i;
            while i <= last_i && fits_boolean(region, [origin[0] + i * column_pitch, y], size) {
                i += 1;
            }
            placed += emit_run(
                target,
                fill_cell,
                cell_min,
                origin,
                start,
                i - start,
                y,
                column_pitch,
            );
        }
    }
    placed
}

/// Whether a `size` box whose lower-left corner is at `at` lies wholly inside
/// `region`: the box minus the region is empty.
fn fits_boolean(region: &[Ring], at: [i32; 2], size: [i32; 2]) -> bool {
    let [x, y] = at;
    let [w, h] = size;
    let box_ring: Ring = vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
    boolean::combine(std::slice::from_ref(&box_ring), region, Op::Not).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A component with one filled rectangle, a milli-scale stand-in used by the
    /// fill tests.
    fn block(name: &str, layer: (i16, i16), from: [i32; 2], to: [i32; 2]) -> Component {
        let mut component = Component::new(name);
        component.add_rectangle(layer, from, to);
        component
    }

    fn cell_refs(component: &Component) -> usize {
        component.instances().len()
    }

    /// The region a filled box sweeps, as rings.
    fn square(from: [i32; 2], to: [i32; 2]) -> Ring {
        vec![
            [from[0], from[1]],
            [to[0], from[1]],
            [to[0], to[1]],
            [from[0], to[1]],
        ]
    }

    #[test]
    fn fill_places_a_grid_inside_a_region() {
        // A 10x10 µm region (0..10000), a 1x1 µm fill cell with no spacing,
        // a 2 µm grid anchored at the corner: grid points 0, 2000, 4000, 6000,
        // 8000 are all inside (the last ends at 9000), so 5 per row, 5 rows.
        let region = vec![vec![[0, 0], [10000, 0], [10000, 10000], [0, 10000]]];
        let mut target = Component::new("target");
        target.add_rectangle((1, 0), [0, 0], [10000, 10000]);
        let fill_cell = block("fill", (2, 0), [0, 0], [1000, 1000]);
        let placed = fill(&mut target, &region, &fill_cell, 2000, 2000);
        assert_eq!(placed, 25);
        // Five cells per row, five rows: the runs become one array each.
        assert_eq!(cell_refs(&target), 5);
    }

    #[test]
    fn fill_skips_a_cell_that_crosses_the_boundary() {
        // A 1.5 µm-wide region cannot hold a 2 µm cell, so nothing is placed.
        let region = vec![vec![[0, 0], [1500, 0], [1500, 1500], [0, 1500]]];
        let mut target = Component::new("target");
        target.add_rectangle((1, 0), [0, 0], [1500, 1500]);
        let fill_cell = block("fill", (2, 0), [0, 0], [2000, 2000]);
        assert_eq!(fill(&mut target, &region, &fill_cell, 2000, 2000), 0);
    }

    #[test]
    fn fill_tiles_a_cell_whose_geometry_is_off_its_origin() {
        // The cell's rectangle starts at (500, 500): the bbox's lower-left still
        // lands on the grid, and the cell is still placed.
        let region = vec![vec![[0, 0], [10000, 0], [10000, 10000], [0, 10000]]];
        let mut target = Component::new("target");
        target.add_rectangle((1, 0), [0, 0], [10000, 10000]);
        let fill_cell = block("fill", (2, 0), [500, 500], [1500, 1500]);
        let placed = fill(&mut target, &region, &fill_cell, 2000, 2000);
        assert_eq!(placed, 25);
    }

    #[test]
    fn region_buffers_and_unions_its_layers() {
        let source = block("source", (1, 0), [0, 0], [1000, 1000]);
        let rings = region(
            &source,
            &[FillLayer {
                layer: (1, 0),
                keepout: 500,
            }],
        );
        let bounds = Bbox::from_points(rings.iter().flatten().copied());
        assert_eq!(
            bounds.min,
            [-500, -500],
            "a +0.5 µm keepout grows the square"
        );
        assert_eq!(bounds.max, [1500, 1500]);
    }

    #[test]
    fn sweep_agrees_with_the_boolean_on_the_piece() {
        // The sweep is a re-model of the same predicate, so every candidate it
        // accepts or rejects must match the boolean, including on the exact
        // boundary, around a hole and in two pieces.
        let outer = square([0, 0], [9000, 7000]);
        let hole = square([3000, 2000], [6000, 5000]);
        let notch = square([0, 5000], [3000, 7000]);
        let regions: Vec<Vec<Ring>> = vec![
            vec![outer.clone()],
            boolean::combine(std::slice::from_ref(&outer), &[hole], Op::Not),
            boolean::combine(std::slice::from_ref(&outer), &[notch], Op::Not),
            vec![outer.clone(), square([20000, 0], [25000, 7000])],
            boolean::buffer(&[square([0, 0], [12000, 9000])], -2500.0),
        ];
        for region in regions {
            let edges = boundary_edges(&region);
            let x_max = Bbox::from_points(region.iter().flatten().copied()).max[0];
            for (w, h) in [(1000, 1000), (2500, 1500)] {
                for y0 in [0, 1000, 3000, 5000, 7000] {
                    let expected: Vec<(i32, i32)> = (-1000..=x_max)
                        .filter(|&x| fits_boolean(&region, [x, y0], [w, h]))
                        .map(|x| (x, x))
                        .collect();
                    let ranges = row_ranges(&edges, y0, w, h);
                    let got: Vec<(i32, i32)> = ranges
                        .iter()
                        .flat_map(|&(lo, hi)| (lo..=hi).map(|x| (x as i32, x as i32)))
                        .collect();
                    assert_eq!(got, expected, "w={w} h={h} y0={y0}");
                }
            }
        }
    }
}
