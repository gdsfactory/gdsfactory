//! UI-agnostic schematic layout: symbols derived from interfaces, and wire
//! routes. Keeps the editor thin and this logic testable without a UI.
//!
//! Coordinates here are in the y-up world frame (like layouts and GDS): the
//! synthetic layout below is authored y-down and flipped on construction.

use std::collections::{BTreeMap, BTreeSet};

use crate::definition::{Interface, PortPlacement, PortSpec, Side};
use crate::schematic::Placement;
use crate::symbols::{Symbol, SymbolPort};

/// Nominal symbol box width, in schematic units.
pub const SYMBOL_WIDTH: f64 = 120.0;
/// Minimum symbol box height, in schematic units.
pub const SYMBOL_HEIGHT: f64 = 80.0;
/// Spacing between ports along a side, in schematic units.
pub const PORT_PITCH: f64 = 20.0;

/// Horizontal pitch between schematic columns seeded from a layout, in
/// schematic units: a nominal symbol plus room for its wires.
pub const SEED_COLUMN_PITCH: i32 = 200;
/// Vertical pitch between schematic rows seeded from a layout, in schematic
/// units.
pub const SEED_ROW_PITCH: i32 = 160;
/// Layout coordinates (database units) closer than this share a seeded
/// schematic column or row: 1 µm on the default 1 nm grid.
const SEED_SNAP_DBU: i32 = 1000;

/// Seeds schematic placements from layout placements (database units).
///
/// The two facets measure different worlds: a layout origin is in nanometres
/// and a schematic symbol is about [`SYMBOL_WIDTH`] schematic units wide, so
/// copying one into the other puts symbols hundreds of widths apart. Instead
/// each distinct layout `x` (within [`SEED_SNAP_DBU`]) becomes a column and
/// each distinct `y` a row, [`SEED_COLUMN_PITCH`] and [`SEED_ROW_PITCH`]
/// apart. Left/right and above/below order is kept; distances are not.
///
/// The grid is then compacted, rows first and columns second: neighbouring
/// rows share one when no column holds an instance in both and they lie closer
/// together vertically than their instances lie horizontally (columns the
/// same, transposed). A staircase folds into one row, a stack of pads with a
/// little horizontal jitter into one column, and the canvas grows with the
/// circuit rather than with its layout's spread.
///
/// Instances on the same layout spot stack into extra rows. Rotation and
/// mirroring carry over unchanged.
#[must_use]
pub fn schematic_from_layout(layout: &BTreeMap<String, Placement>) -> BTreeMap<String, Placement> {
    if layout.is_empty() {
        return BTreeMap::new();
    }
    if layout.len() == 1 {
        let (name, placement) = layout.iter().next().expect("length checked above");
        return BTreeMap::from([(
            name.clone(),
            Placement {
                origin: [0, 0],
                strans: placement.strans,
            },
        )]);
    }
    let origins: Vec<[i32; 2]> = layout.values().map(|p| p.origin).collect();
    let x_cluster = clusters(&origins, 0);
    let y_cluster = clusters(&origins, 1);
    let row_of_cluster = compact(&origins, 1, &y_cluster, &x_cluster);
    let row: Vec<usize> = y_cluster.iter().map(|&c| row_of_cluster[c]).collect();
    let column_of_cluster = compact(&origins, 0, &x_cluster, &row);
    let column: Vec<usize> = x_cluster.iter().map(|&c| column_of_cluster[c]).collect();

    // A row is as tall as the most instances sharing one spot in it.
    let mut spot_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for spot in column.iter().copied().zip(row.iter().copied()) {
        *spot_counts.entry(spot).or_default() += 1;
    }
    let mut row_heights: BTreeMap<usize, usize> = BTreeMap::new();
    for (&(_, row), &count) in &spot_counts {
        let height = row_heights.entry(row).or_default();
        *height = (*height).max(count);
    }
    let mut row_starts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut next = 0;
    for (row, height) in row_heights {
        row_starts.insert(row, next);
        next += height;
    }
    let mut stacked: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    layout
        .iter()
        .enumerate()
        .map(|(index, (name, placement))| {
            let (column, row) = (column[index], row[index]);
            let depth = stacked.entry((column, row)).or_default();
            let slot = row_starts[&row] + *depth;
            *depth += 1;
            let origin = [
                i32::try_from(column)
                    .unwrap_or(i32::MAX)
                    .saturating_mul(SEED_COLUMN_PITCH),
                i32::try_from(slot)
                    .unwrap_or(i32::MAX)
                    .saturating_mul(SEED_ROW_PITCH),
            ];
            (
                name.clone(),
                Placement {
                    origin,
                    strans: placement.strans,
                },
            )
        })
        .collect()
}

/// The cluster of each origin along `axis`: sorted values closer than
/// [`SEED_SNAP_DBU`] to their predecessor share one, numbered from the lowest.
fn clusters(origins: &[[i32; 2]], axis: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..origins.len()).collect();
    order.sort_by_key(|&i| origins[i][axis]);
    let mut cluster = vec![0; origins.len()];
    let mut current = 0;
    let mut last: Option<i32> = None;
    for i in order {
        let value = origins[i][axis];
        if last.is_some_and(|last| value.saturating_sub(last) > SEED_SNAP_DBU) {
            current += 1;
        }
        cluster[i] = current;
        last = Some(value);
    }
    cluster
}

/// Merges neighbouring clusters along `axis` into shared grid lines. Cluster
/// `k` joins the line of cluster `k - 1` when no instance of that line sits in
/// the same cross line (`cross`) as one of `k`'s, so no two instances meet,
/// and the gap between the two clusters along `axis` is no larger than the
/// smallest gap between their instances across it, so only lines nearer to
/// each other than to anything beside them fold. Returns each cluster's line.
fn compact(origins: &[[i32; 2]], axis: usize, cluster: &[usize], cross: &[usize]) -> Vec<usize> {
    let count = cluster.iter().max().map_or(0, |&max| max + 1);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (i, &c) in cluster.iter().enumerate() {
        members[c].push(i);
    }
    let across = 1 - axis;
    let low = |c: usize| {
        members[c]
            .iter()
            .map(|&i| origins[i][axis])
            .min()
            .unwrap_or(0)
    };
    let high = |c: usize| {
        members[c]
            .iter()
            .map(|&i| origins[i][axis])
            .max()
            .unwrap_or(0)
    };
    let spread = |c: usize| -> Vec<i64> {
        let mut values: Vec<i64> = members[c]
            .iter()
            .map(|&i| i64::from(origins[i][across]))
            .collect();
        values.sort_unstable();
        values
    };

    let mut line = vec![0; count];
    let mut occupied: BTreeSet<usize> = BTreeSet::new();
    let mut current = 0;
    for c in 0..count {
        let crosses: Vec<usize> = members[c].iter().map(|&i| cross[i]).collect();
        let joins = c > 0 && crosses.iter().all(|x| !occupied.contains(x)) && {
            let gap = i64::from(low(c)) - i64::from(high(c - 1));
            gap <= nearest(&spread(c - 1), &spread(c))
        };
        if c > 0 && !joins {
            current += 1;
            occupied.clear();
        }
        line[c] = current;
        occupied.extend(crosses);
    }
    line
}

/// The smallest distance between a value of `a` and one of `b`, both sorted.
fn nearest(a: &[i64], b: &[i64]) -> i64 {
    let (mut i, mut j, mut best) = (0, 0, i64::MAX);
    while i < a.len() && j < b.len() {
        best = best.min((a[i] - b[j]).abs());
        if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    best
}

/// Builds a symbol box with port anchors for an interface. A port can override
/// the layout with an explicit [`PortPlacement`]; the rest are distributed along
/// the bottom edge (y = 0, facing down, in the y-up frame), since every port is
/// bidirectional and there is no signal direction to lay them out by. The drawing is empty — this is the fallback for components
/// with no SVG symbol.
#[must_use]
pub fn symbol_for(interface: &Interface) -> Symbol {
    let active: Vec<&PortSpec> = interface
        .ports
        .iter()
        .filter(|port| port.placement.is_none())
        .collect();

    let mut width = SYMBOL_WIDTH;
    let mut height = SYMBOL_HEIGHT;
    // Grow the box so every exact port position stays inside it.
    for spec in &interface.ports {
        if let Some([x, y]) = spec.placement.and_then(|placement| placement.position) {
            width = width.max(f64::from(x));
            height = height.max(f64::from(y));
        }
    }
    let size = [width, height];

    let defaults: Vec<(String, [f64; 2], f64)> = active
        .iter()
        .zip(distribute_x(active.len(), width))
        .map(|(spec, x)| (spec.name.clone(), [x, 0.0], 270.0))
        .collect();

    let mut ports = Vec::new();
    for spec in &interface.ports {
        let placement = spec
            .placement
            .and_then(|placement| resolve_placement(placement, size));
        let fallback = defaults
            .iter()
            .find(|(name, _, _)| name == &spec.name)
            .map(|(_, position, angle)| (*position, *angle));
        if let Some((position, angle)) = placement.or(fallback) {
            ports.push(SymbolPort {
                name: spec.name.clone(),
                position: position.map(|value| value.round() as i32),
                angle,
            });
        }
    }

    Symbol {
        name: String::new(),
        size,
        drawing: Vec::new(),
        ports,
    }
}

/// Resolves a port placement to an anchor and outward angle. An exact
/// `position` wins; otherwise a `side` pins to that edge (at `at`, centered by
/// default). The angle defaults from `side`, else 0.
fn resolve_placement(placement: PortPlacement, size: [f64; 2]) -> Option<([f64; 2], f64)> {
    let [w, h] = size;
    if let Some(position) = placement.position {
        let angle = placement
            .angle
            .or_else(|| placement.side.map(side_angle))
            .unwrap_or(0.0);
        return Some((position.map(f64::from), angle));
    }
    let side = placement.side?;
    let (position, default_angle) = match side {
        Side::Left => ([0.0, placement.at.unwrap_or(h / 2.0).clamp(0.0, h)], 180.0),
        Side::Right => ([w, placement.at.unwrap_or(h / 2.0).clamp(0.0, h)], 0.0),
        Side::Top => ([placement.at.unwrap_or(w / 2.0).clamp(0.0, w), h], 90.0),
        Side::Bottom => ([placement.at.unwrap_or(w / 2.0).clamp(0.0, w), 0.0], 270.0),
    };
    Some((position, placement.angle.unwrap_or(default_angle)))
}

fn side_angle(side: Side) -> f64 {
    match side {
        Side::Left => 180.0,
        Side::Right => 0.0,
        Side::Top => 90.0,
        Side::Bottom => 270.0,
    }
}

/// Overwrites each port's placement with a matching symbol anchor, leaving the
/// port's own cross-section untouched.
///
/// A port with no matching anchor keeps its own placement (or the default
/// layout); an anchor with no matching port is ignored. This is how a symbol is
/// used in the contract-from-the-pcell world: it supplies *where* a port is
/// drawn, not *which* ports exist.
pub fn anchor_interface(interface: &mut Interface, symbol: &Symbol) {
    for spec in &mut interface.ports {
        if let Some(anchor) = symbol.port(&spec.name) {
            spec.placement = Some(PortPlacement {
                position: Some(anchor.position),
                angle: Some(anchor.angle),
                ..Default::default()
            });
        }
    }
}

/// Orient a schematic symbol in its box, keeping its lower-left at the
/// placement origin. Shared by import/creation and the editor.
pub fn orient_symbol(mut symbol: Symbol, strans: Option<crate::Strans>) -> Symbol {
    let reflection = strans.is_some_and(|transform| transform.reflection);
    let steps = strans
        .map_or(0, |transform| {
            (transform.angle.rem_euclid(360.0) / 90.0).round() as i32
        })
        .rem_euclid(4);
    let [w, h] = symbol.size;
    let map = |[x, y]: [f64; 2]| {
        let y = if reflection { h - y } else { y };
        match steps {
            1 => [h - y, x],
            2 => [w - x, h - y],
            3 => [y, w - x],
            _ => [x, y],
        }
    };
    for port in &mut symbol.ports {
        port.position = map(port.position.map(f64::from)).map(|value| value.round() as i32);
        port.angle = ((if reflection { -port.angle } else { port.angle })
            + f64::from(steps) * 90.0)
            .rem_euclid(360.0);
    }
    for shape in &mut symbol.drawing {
        for point in &mut shape.points {
            *point = map(*point);
        }
    }
    if steps % 2 != 0 {
        symbol.size = [h, w];
    }
    symbol
}

/// An orthogonal (manhattan) route between two points: a straight segment if
/// they share a coordinate, otherwise a three-segment Z.
#[must_use]
pub fn orthogonal_route(a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
    if (a[0] - b[0]).abs() < f64::EPSILON || (a[1] - b[1]).abs() < f64::EPSILON {
        return vec![a, b];
    }
    let mid = (a[0] + b[0]) / 2.0;
    vec![a, [mid, a[1]], [mid, b[1]], b]
}

fn distribute_x(count: usize, width: f64) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    let span = (count - 1) as f64 * PORT_PITCH;
    let start = (width - span) / 2.0;
    (0..count)
        .map(|index| start + index as f64 * PORT_PITCH)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: i32, y: i32) -> Placement {
        Placement {
            origin: [x, y],
            strans: None,
        }
    }

    #[test]
    fn seeded_schematic_keeps_order_but_not_layout_distances() {
        let layout: BTreeMap<String, Placement> = [
            ("left".to_owned(), at(0, 0)),
            ("right".to_owned(), at(250_000, 0)),
            // Nearer the row of `left` and `right` than to either: joins it.
            ("top".to_owned(), at(100_000, 80_000)),
            // Within the snap of `left`: same column, so its own row.
            ("near".to_owned(), at(400, -120_000)),
        ]
        .into_iter()
        .collect();
        let schematic = schematic_from_layout(&layout);
        assert_eq!(schematic["near"].origin, [0, 0]);
        assert_eq!(schematic["left"].origin, [0, SEED_ROW_PITCH]);
        assert_eq!(schematic["top"].origin, [SEED_COLUMN_PITCH, SEED_ROW_PITCH]);
        assert_eq!(
            schematic["right"].origin,
            [2 * SEED_COLUMN_PITCH, SEED_ROW_PITCH]
        );
    }

    #[test]
    fn a_staircase_folds_into_one_row() {
        let layout: BTreeMap<String, Placement> = (0..5)
            .map(|i| (format!("s{i}"), at(i * 50_000, i * 50_000)))
            .collect();
        let schematic = schematic_from_layout(&layout);
        for i in 0..5 {
            assert_eq!(
                schematic[&format!("s{i}")].origin,
                [i * SEED_COLUMN_PITCH, 0]
            );
        }
    }

    #[test]
    fn a_jittered_stack_folds_into_one_column() {
        let layout: BTreeMap<String, Placement> = (0..3)
            .map(|i| (format!("pad{i}"), at(i * 5_000, i * 100_000)))
            .collect();
        let schematic = schematic_from_layout(&layout);
        for i in 0..3 {
            assert_eq!(
                schematic[&format!("pad{i}")].origin,
                [0, i * SEED_ROW_PITCH]
            );
        }
    }

    #[test]
    fn an_mzi_keeps_its_arms_apart() {
        let layout: BTreeMap<String, Placement> = [
            ("split".to_owned(), at(0, 0)),
            ("top_arm".to_owned(), at(50_000, 10_000)),
            ("bot_arm".to_owned(), at(50_000, -10_000)),
            ("combine".to_owned(), at(100_000, 0)),
        ]
        .into_iter()
        .collect();
        let schematic = schematic_from_layout(&layout);
        let column = |name: &str| schematic[name].origin[0];
        assert!(column("split") < column("top_arm"));
        assert_eq!(column("top_arm"), column("bot_arm"));
        assert!(column("bot_arm") < column("combine"));
        assert_ne!(schematic["top_arm"].origin, schematic["bot_arm"].origin);
        assert!(schematic["bot_arm"].origin[1] < schematic["top_arm"].origin[1]);
    }

    #[test]
    fn instances_on_one_layout_spot_do_not_overlap() {
        let layout: BTreeMap<String, Placement> =
            [("a".to_owned(), at(5, 5)), ("b".to_owned(), at(5, 5))]
                .into_iter()
                .collect();
        let schematic = schematic_from_layout(&layout);
        assert_ne!(schematic["a"].origin, schematic["b"].origin);
    }
}
