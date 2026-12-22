//! Grid Boolean algebra. Keep the same working scale through every level
//! of a union. Solving on whole DBUs would snap cuts onto nearby vertices
//! *during* the overlay, before their actual intersection was known.
use super::{certificate, fold, Op, Ring};
use crate::{contours::validate, Contour, Contours};
use i_overlay::{
    core::{
        fill_rule::FillRule,
        overlay::{IntOverlayOptions, Overlay},
        overlay_rule::OverlayRule,
    },
    i_float::int::point::IntPoint,
    i_shape::int::shape::{IntContour, IntShape, IntShapes},
};
use rstar::primitives::{GeomWithData, Rectangle};
use rstar::{RTree, AABB};
use std::collections::HashSet;

// i_overlay reserves a sign bit and a bit for coordinate differences.
// 32 signed input bits + 30 fractional bits fit with a further bit to spare.
pub(super) const UNIT: i64 = 1 << 30;

fn input(r: Contour<'_>, exterior: bool) -> IntContour<i64> {
    let mut points = r.points();
    if points.len() > 1 && points.first() == points.last() {
        points = &points[..points.len() - 1];
    }
    let mut path: Vec<_> = points
        .iter()
        .map(|&[x, y]| IntPoint::new(i64::from(x) * UNIT, i64::from(y) * UNIT))
        .collect();
    if (r.twice_area() < 0) == exterior {
        path.reverse();
    }
    path
}

/// Resolve the signed contours of one offset owner. Preserve the path
/// direction: an inverted inset must disappear, not become a new island.
pub(super) fn positive(paths: &[Ring]) -> IntShapes<i64> {
    let mut overlay = Overlay::new_custom(
        paths.iter().map(Vec::len).sum(),
        IntOverlayOptions::ogc(),
        Default::default(),
    );
    for path in paths {
        overlay.add_path_iter(
            path.iter()
                .map(|&[x, y]| IntPoint::new(i64::from(x) * UNIT, i64::from(y) * UNIT)),
            i_overlay::core::overlay::ShapeType::Subject,
        );
    }
    overlay.overlay(OverlayRule::Subject, FillRule::Positive)
}

fn apply(a: &[IntShape<i64>], b: &[IntShape<i64>], rule: OverlayRule) -> IntShapes<i64> {
    Overlay::from_subj_and_clip_custom(a, b, IntOverlayOptions::ogc(), Default::default())
        .overlay(rule, FillRule::NonZero)
}

fn rectangle(shape: &IntShape<i64>) -> bool {
    let [ring] = shape.as_slice() else {
        return false;
    };
    let Ok(points) = <&[_; 4]>::try_from(ring.as_slice()) else {
        return false;
    };
    crate::contours::validate::rectangle_grid(points.map(|p| [p.x, p.y]))
}

pub(crate) fn union(shapes: &[IntShape<i64>]) -> IntShapes<i64> {
    // Exterior windings are normalized on input, so overlapping boxes
    // reinforce rather than cancel under non-zero fill.
    if shapes.len() > 2 && shapes.iter().all(rectangle) {
        return apply(shapes, &[], OverlayRule::Union);
    }
    fold(shapes, union_pair)
}

pub(super) fn union_pair(a: &[IntShape<i64>], b: &[IntShape<i64>]) -> IntShapes<i64> {
    apply(a, b, OverlayRule::Union)
}

/// Sweep a square along each boundary, including the edges of holes.
/// Subtract the swept bands to erode, then add the new bands to dilate.
/// All boxes have the same winding, so one NonZero clip per pass suffices.
/// No floating conversion: opposite sides that meet must cancel exactly
/// even when a distant shape changes the bounds of the layout.
pub(super) fn open_square(shapes: IntShapes<i64>, minimum: f64) -> IntShapes<i64> {
    if minimum <= 1.0 || shapes.is_empty() {
        return shapes;
    }
    // Clip bands to the DBU domain. Erosion cannot add material, and
    // dilation of its result stays within the original region.
    let lo = i64::from(i32::MIN) * UNIT;
    let hi = i64::from(i32::MAX) * UNIT;
    let radius = ((minimum - 1.) * (UNIT / 2) as f64).round() as i64;
    if radius >= hi - lo {
        return Vec::new();
    }
    let sweep = |region: &IntShapes<i64>, rule| {
        let mut bands = Vec::new();
        for ring in region.iter().flatten() {
            for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                let left = (a.x.min(b.x) - radius).max(lo);
                let right = (a.x.max(b.x) + radius).min(hi);
                let bottom = (a.y.min(b.y) - radius).max(lo);
                let top = (a.y.max(b.y) + radius).min(hi);
                bands.push(vec![vec![
                    IntPoint::new(left, bottom),
                    IntPoint::new(right, bottom),
                    IntPoint::new(right, top),
                    IntPoint::new(left, top),
                ]]);
            }
        }
        apply(region, &bands, rule)
    };
    let core = sweep(&shapes, OverlayRule::Difference);
    sweep(&core, OverlayRule::Union)
}

pub(super) fn rings(rings: &[Ring]) -> IntShapes<i64> {
    rings
        .iter()
        .filter(|r| r.len() >= 3)
        .map(|r| {
            vec![input(
                Contour {
                    xy: r.as_flattened(),
                    exact: None,
                },
                true,
            )]
        })
        .collect()
}

/// Rounding an off-grid interior can open a notch, split its owner or
/// collapse the hole. A negative winding outside the rounded shell must
/// never become material, nor may the cutter erase a sibling island.
fn snapped(g: &Contours) -> IntShapes<i64> {
    let shell = union(&[vec![input(g.exterior(), true)]]);
    let cuts: Vec<_> = g.holes().map(|r| vec![input(r, true)]).collect();
    apply(&shell, &union(&cuts), OverlayRule::Difference)
}

pub(super) fn snapped_parts(g: &Contours) -> Vec<Contours> {
    material(snapped(g), runs(g))
}

pub(crate) fn operand<'a>(polys: impl IntoIterator<Item = &'a Contours>) -> IntShapes<i64> {
    let mut shapes = Vec::new();
    for g in polys {
        if g.exterior().xy.len() < 6 {
            continue;
        }
        if g.has_exact() && g.hole_count() != 0 {
            shapes.extend(snapped(g));
        } else {
            shapes.push(
                g.contours()
                    .enumerate()
                    .map(|(i, r)| input(r, i == 0))
                    .collect(),
            );
        }
    }
    shapes
}

pub(super) fn overlay(a: IntShapes<i64>, b: IntShapes<i64>, op: Op) -> IntShapes<i64> {
    let rule = match op {
        Op::And => OverlayRule::Intersect,
        Op::Not => OverlayRule::Difference,
        Op::Xor => OverlayRule::Xor,
        Op::Or => OverlayRule::Union,
    };
    // The final overlay has a separate non-zero winding counter for each
    // side. A lone walk is normalized there, even if it crosses itself.
    // Do not run another overlay over all the holes just to prepare it.
    let prepare = |shapes: IntShapes<i64>| {
        if shapes.len() <= 1 {
            shapes
        } else {
            union(&shapes)
        }
    };
    apply(&prepare(a), &prepare(b), rule)
}

/// Nearest DBU, ties to the lower coordinate even below zero. Do not use
/// this policy for authored dimensions, exact placement or buffer distances.
fn snap(v: i64) -> i32 {
    i32::try_from((v + UNIT / 2 - 1).div_euclid(UNIT)).expect("intersection outside input range")
}

pub(crate) fn runs(g: &Contours) -> impl Iterator<Item = &[[i32; 2]]> {
    g.contours().map(|r| r.xy.as_chunks::<2>().0)
}

/// The result of a Boolean operation, with outlines that can be written as
/// they are.
///
/// Rounding moves each vertex on its own, so a nearly collinear one can cross
/// a neighbouring edge. Overlay such an outline once more on whole DBUs, where
/// its own vertices are already exact.
pub(super) fn simple_material<'a>(
    region: IntShapes<i64>,
    sources: impl Iterator<Item = &'a [[i32; 2]]>,
) -> Vec<Contours> {
    let on_grid = |p: &IntPoint<i64>| p.x % UNIT == 0 && p.y % UNIT == 0;
    // A cut is rare next to the vertices it leaves alone. Compare only the
    // edges that rounding could have moved.
    let moved: HashSet<[i32; 2]> = region
        .iter()
        .flatten()
        .flatten()
        .filter(|p| !on_grid(p))
        .flat_map(|p| {
            // Ties can be refined to either side.
            let [x, y] = [p.x, p.y].map(|v| v.div_euclid(UNIT));
            [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]]
                .into_iter()
                .filter_map(|[x, y]| Some([i32::try_from(x).ok()?, i32::try_from(y).ok()?]))
        })
        .collect();
    let shapes = material(region, sources);
    if moved.is_empty() {
        return shapes;
    }
    let mut out = Vec::with_capacity(shapes.len());
    for shape in shapes {
        if contact(&shape, &moved) {
            settle(shape, &mut out);
        } else {
            out.push(shape);
        }
    }
    out
}

struct Edge {
    ends: [[i32; 2]; 2],
    /// The ring, the position along it and the length of the ring.
    at: (usize, usize, usize),
    low: [i32; 2],
    high: [i32; 2],
    moved: bool,
}

impl Edge {
    /// Consecutive edges share a vertex. They only conflict by doubling back.
    fn conflicts(&self, other: &Edge) -> bool {
        let ((ring, i, n), (other_ring, j, _)) = (self.at, other.at);
        let (first, second) = match (ring == other_ring, (i + 1) % n == j, (j + 1) % n == i) {
            (true, true, _) => (self, other),
            (true, _, true) => (other, self),
            _ => return validate::edges_meet(self.ends, other.ends),
        };
        let [[a, b], [_, c]] = [first.ends, second.ends];
        let delta = |p: [i32; 2], axis: usize| i128::from(p[axis]) - i128::from(b[axis]);
        delta(a, 0) * delta(c, 1) == delta(a, 1) * delta(c, 0)
            && delta(a, 0) * delta(c, 0) + delta(a, 1) * delta(c, 1) > 0
    }
}

/// Whether an edge that rounding moved touches another one, other than where
/// the outline continues.
fn contact(shape: &Contours, moved: &HashSet<[i32; 2]>) -> bool {
    type Entry = GeomWithData<Rectangle<[f64; 2]>, usize>;
    let bounds = |low: [i32; 2], high: [i32; 2]| {
        AABB::from_corners(
            [f64::from(low[0]), f64::from(low[1])],
            [f64::from(high[0]), f64::from(high[1])],
        )
    };
    let mut edges = Vec::new();
    for (index, ring) in runs(shape).enumerate() {
        for (i, pair) in ring.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            edges.push(Edge {
                ends: [a, b],
                at: (index, i, ring.len() - 1),
                low: [a[0].min(b[0]), a[1].min(b[1])],
                high: [a[0].max(b[0]), a[1].max(b[1])],
                moved: moved.contains(&a) || moved.contains(&b),
            });
        }
    }
    if edges.iter().all(|e| !e.moved) {
        return false;
    }
    let tree: RTree<Entry> = RTree::bulk_load(
        edges
            .iter()
            .enumerate()
            .map(|(index, edge)| {
                GeomWithData::new(Rectangle::from_aabb(bounds(edge.low, edge.high)), index)
            })
            .collect(),
    );
    edges
        .iter()
        .enumerate()
        .filter(|(_, edge)| edge.moved)
        .any(|(index, edge)| {
            tree.locate_in_envelope_intersecting(bounds(edge.low, edge.high))
                .any(|other| other.data != index && edge.conflicts(&edges[other.data]))
        })
}

fn settle(shape: Contours, out: &mut Vec<Contours>) {
    let mut overlay = Overlay::new_custom(
        runs(&shape).map(<[_]>::len).sum(),
        IntOverlayOptions::ogc(),
        Default::default(),
    );
    for ring in runs(&shape) {
        overlay.add_path_iter(
            ring[..ring.len() - 1]
                .iter()
                .map(|&[x, y]| IntPoint::new(i64::from(x), i64::from(y))),
            i_overlay::core::overlay::ShapeType::Subject,
        );
    }
    // The same fill as a file reader's: an inverted lobe stays material.
    let pieces: Vec<Contours> = overlay
        .overlay(OverlayRule::Subject, FillRule::NonZero)
        .into_iter()
        .map(|shape: IntShape<i64>| {
            Contours::from_grid(shape.into_iter().map(|ring| {
                ring.into_iter()
                    .map(|p| [p.x, p.y].map(|v| i32::try_from(v).expect("cut inside its input")))
            }))
        })
        .collect();
    // An outline that only touches itself is already what the file should hold.
    if pieces.is_empty() || certificate::same_region(&shape, &pieces) {
        out.push(shape);
    } else {
        out.extend(pieces);
    }
}

pub(crate) fn material<'a>(
    region: IntShapes<i64>,
    mut sources: impl Iterator<Item = &'a [[i32; 2]]>,
) -> Vec<Contours> {
    let mut index = None;
    let point = |v: IntPoint<i64>| {
        let p = [v.x, v.y];
        if p.iter().any(|x| x.rem_euclid(UNIT) == UNIT / 2) {
            let edges = index.get_or_insert_with(|| half::index(&mut sources));
            if let Some(rounded) = half::refine(edges, p) {
                return rounded;
            }
        }
        p.map(snap)
    };
    rounded(region, point)
}

/// Only grid consumers discard collapsed cuts. An exact contour with the
/// same DBU preview may still become visible after placement.
pub(super) fn rounded<P>(
    region: Vec<Vec<Vec<P>>>,
    mut point: impl FnMut(P) -> [i32; 2],
) -> Vec<Contours> {
    region
        .into_iter()
        .filter_map(|shape| {
            let mut rings = shape.into_iter().map(|ring| {
                let mut r: Ring = ring.into_iter().map(&mut point).collect();
                r.dedup();
                if r.first() == r.last() {
                    r.pop();
                }
                r
            });
            // Never promote an opening when its owner disappears.
            let shell = rings.next().filter(|r| r.len() >= 3)?;
            Some(Contours::from_grid(
                std::iter::once(shell).chain(rings.filter(|r| r.len() >= 3)),
            ))
        })
        .collect()
}

mod half;

/// An outline takes a signed, potentially fractional distance. Preserve the
/// unsnapped union up to that operation, not a DBU-rounded approximation.
pub(super) fn outline_input(region: IntShapes<i64>) -> Vec<Vec<[f64; 2]>> {
    region
        .into_iter()
        .flatten()
        .map(|ring| {
            ring.into_iter()
                .map(|v| [v.x as f64 / UNIT as f64, v.y as f64 / UNIT as f64])
                .collect()
        })
        .collect()
}
