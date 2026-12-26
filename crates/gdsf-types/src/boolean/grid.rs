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
    mut sources: impl Iterator<Item = &'a [[i32; 2]]>,
) -> Vec<Contours> {
    let on_grid = |p: &IntPoint<i64>| p.x % UNIT == 0 && p.y % UNIT == 0;
    let mut index = None;
    let mut point = |v: IntPoint<i64>| {
        let p = [v.x, v.y];
        if p.iter().any(|x| x.rem_euclid(UNIT) == UNIT / 2) {
            let edges = index.get_or_insert_with(|| half::index(&mut sources));
            if let Some(rounded) = half::refine(edges, p) {
                return rounded;
            }
        }
        p.map(snap)
    };
    let mut out = Vec::with_capacity(region.len());
    for raw in region {
        // A cut is rare next to the vertices it leaves alone. Track only the
        // vertices that rounding moved within this shape, so unrelated shapes
        // never enter the extra overlay.
        let mut moved = HashSet::new();
        let Some(shape) = round_shape(raw, &mut |v| {
            let q = point(v);
            if !on_grid(&v) {
                moved.insert(q);
            }
            q
        }) else {
            continue;
        };
        if !moved.is_empty() && contact(&shape, &moved) {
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

fn settle_ring(ring: &[[i32; 2]]) -> IntShapes<i64> {
    let mut overlay = Overlay::new_custom(
        ring.len().saturating_sub(1),
        IntOverlayOptions::ogc(),
        Default::default(),
    );
    overlay.add_path_iter(
        ring[..ring.len() - 1]
            .iter()
            .map(|&[x, y]| IntPoint::new(i64::from(x), i64::from(y))),
        i_overlay::core::overlay::ShapeType::Subject,
    );
    // The same fill as a file reader's: an inverted lobe stays material.
    overlay.overlay(OverlayRule::Subject, FillRule::NonZero)
}

fn settle(shape: Contours, out: &mut Vec<Contours>) {
    let settled = {
        let mut rings = runs(&shape);
        let Some(exterior) = rings.next() else {
            return;
        };
        let shell = settle_ring(exterior);
        if shape.hole_count() == 0 || shell.is_empty() {
            shell
        } else {
            // Settle each hole independently and subtract from the shell so a
            // hole that reversed winding on the grid stays a gap rather than
            // adding to the shell's winding, and a hole crossing out of the shell
            // opens a notch instead of creating a phantom island.
            let mut cuts = Vec::new();
            for hole in rings {
                cuts.extend(settle_ring(hole));
            }
            if cuts.is_empty() {
                shell
            } else {
                let cuts = if cuts.len() > 1 {
                    apply(&cuts, &[], OverlayRule::Union)
                } else {
                    cuts
                };
                apply(&shell, &cuts, OverlayRule::Difference)
            }
        }
    };
    let pieces: Vec<Contours> = settled
        .into_iter()
        .map(|shape: IntShape<i64>| {
            Contours::from_grid(shape.into_iter().map(|ring| {
                ring.into_iter()
                    .map(|p| [p.x, p.y].map(|v| i32::try_from(v).expect("cut inside its input")))
            }))
        })
        .collect();
    if pieces.is_empty() {
        // A complete retrace has zero winding everywhere off its boundary and
        // disappears immediately. Zero signed area alone (e.g. a bow tie) has
        // non-empty `pieces` above and keeps its material.
        if !certificate::preserves(&shape, &[]) {
            out.push(shape);
        }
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

fn orient(mut r: Ring, ccw: bool) -> Ring {
    let area = Contour {
        xy: r.as_flattened(),
        exact: None,
    }
    .twice_area();
    if area != 0 && (area < 0) == ccw {
        r.reverse();
    }
    r
}

fn round_shape<P>(shape: Vec<Vec<P>>, point: &mut impl FnMut(P) -> [i32; 2]) -> Option<Contours> {
    let mut rings = shape.into_iter().map(|ring| {
        let mut r: Ring = ring.into_iter().map(&mut *point).collect();
        r.dedup();
        if r.first() == r.last() {
            r.pop();
        }
        r
    });
    // Never promote an opening when its owner disappears. Restore exterior
    // CCW / hole CW orientation if grid rounding reversed a thin contour's
    // winding, so downstream edge consumers keep material on the left.
    let shell = orient(rings.next().filter(|r| r.len() >= 3)?, true);
    Some(Contours::from_grid(std::iter::once(shell).chain(
        rings.filter(|r| r.len() >= 3).map(|r| orient(r, false)),
    )))
}

/// Only grid consumers discard collapsed cuts. An exact contour with the
/// same DBU preview may still become visible after placement.
pub(super) fn rounded<P>(
    region: Vec<Vec<Vec<P>>>,
    mut point: impl FnMut(P) -> [i32; 2],
) -> Vec<Contours> {
    region
        .into_iter()
        .filter_map(|shape| round_shape(shape, &mut point))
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

fn to_grid(p: [i32; 2]) -> IntPoint<i64> {
    IntPoint::new(i64::from(p[0]) * UNIT, i64::from(p[1]) * UNIT)
}

fn cross_i32(o: [i32; 2], u: [i32; 2], v: [i32; 2]) -> i128 {
    let ux = i128::from(u[0]) - i128::from(o[0]);
    let uy = i128::from(u[1]) - i128::from(o[1]);
    let vx = i128::from(v[0]) - i128::from(o[0]);
    let vy = i128::from(v[1]) - i128::from(o[1]);
    ux * vy - uy * vx
}

/// Strict interior intersection of two integer segments, in `UNIT`-scaled grid
/// coordinates. Returns `None` unless the segments cross strictly inside both.
fn strict_intersection(
    p0: [i32; 2],
    p1: [i32; 2],
    q0: [i32; 2],
    q1: [i32; 2],
) -> Option<IntPoint<i64>> {
    let d1 = cross_i32(p0, p1, q0);
    let d2 = cross_i32(p0, p1, q1);
    if !((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) {
        return None;
    }
    let d3 = cross_i32(q0, q1, p0);
    let d4 = cross_i32(q0, q1, p1);
    if !((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)) {
        return None;
    }
    // t = |d3| / (|d3| + |d4|) in (0, 1).
    // |p1 - p0| * UNIT < 2^62 and |d3| < 2^65, so mag * num + den / 2 < 2^128.
    let num = d3.unsigned_abs();
    let den = num + d4.unsigned_abs();
    let interp = |a: i32, b: i32| -> i64 {
        let base = i64::from(a) * UNIT;
        let diff = (i64::from(b) - i64::from(a)) * UNIT;
        let step = ((u128::from(diff.unsigned_abs()) * num + den / 2) / den) as i64;
        if diff >= 0 {
            base + step
        } else {
            base - step
        }
    };
    Some(IntPoint::new(interp(p0[0], p1[0]), interp(p0[1], p1[1])))
}

fn push_triangle(shapes: &mut IntShapes<i64>, mut tri: [IntPoint<i64>; 3]) {
    let twice = (i128::from(tri[1].x) - i128::from(tri[0].x))
        * (i128::from(tri[2].y) - i128::from(tri[0].y))
        - (i128::from(tri[1].y) - i128::from(tri[0].y))
            * (i128::from(tri[2].x) - i128::from(tri[0].x));
    if twice == 0 {
        return;
    }
    if twice < 0 {
        tri.swap(1, 2);
    }
    shapes.push(vec![tri.to_vec()]);
}

fn is_valid_snapped(g: &Contours) -> bool {
    if g.hole_count() == 0 {
        let exterior = g.exterior();
        let pts = exterior.points();
        let simple = if pts.len() <= 17 {
            crate::contours::validate::simple_grid(pts)
        } else {
            let floats: Vec<[f64; 2]> = pts.iter().map(|p| p.map(f64::from)).collect();
            crate::contours::validate::simple(&floats)
        };
        simple && exterior.twice_area() > 0
    } else {
        let rings: Vec<Vec<[f64; 2]>> = g
            .contours()
            .map(|r| r.points().iter().map(|p| p.map(f64::from)).collect())
            .collect();
        Contours::checked(rings).is_ok()
    }
}

/// Whether a segment quad `[far0, far1, near1, near0]` folded over itself
/// (opposite edges cross strictly, or the quad inverted to negative area).
pub(crate) fn is_folded_quad([a, b, c, d]: [[i32; 2]; 4]) -> bool {
    if strict_intersection(a, b, c, d).is_some() || strict_intersection(b, c, d, a).is_some() {
        return true;
    }
    let ring = [a, b, c, d];
    let twice: i128 = (0..4)
        .map(|i| {
            let (u, v) = (ring[i], ring[(i + 1) % 4]);
            i128::from(u[0]) * i128::from(v[1]) - i128::from(v[0]) * i128::from(u[1])
        })
        .sum();
    twice < 0
}

/// Union swept segment quads into valid snapped contours. A crossed (bow-tie)
/// quad is split at its exact `UNIT`-scaled crossing point into two positively
/// wound triangles so opposite lobes reinforce rather than cancelling (even
/// when their signed areas are equal). After snapping back to database units,
/// any pinched or self-touching contour is re-normalized on the integer grid.
pub(crate) fn union_quads(quads: &[[[i32; 2]; 4]]) -> Vec<Contours> {
    let mut shapes: IntShapes<i64> = Vec::with_capacity(quads.len());
    let mut sources: Vec<[[i32; 2]; 5]> = Vec::with_capacity(quads.len());
    for &[a, b, c, d] in quads {
        if let Some(p) = strict_intersection(a, b, c, d) {
            push_triangle(&mut shapes, [to_grid(a), p, to_grid(d)]);
            push_triangle(&mut shapes, [p, to_grid(b), to_grid(c)]);
            sources.push([a, b, c, d, a]);
        } else if let Some(p) = strict_intersection(b, c, d, a) {
            push_triangle(&mut shapes, [to_grid(a), to_grid(b), p]);
            push_triangle(&mut shapes, [p, to_grid(c), to_grid(d)]);
            sources.push([a, b, c, d, a]);
        } else {
            let mut ring = [a, b, c, d];
            let twice: i128 = (0..4)
                .map(|i| {
                    let (u, v) = (ring[i], ring[(i + 1) % 4]);
                    i128::from(u[0]) * i128::from(v[1]) - i128::from(v[0]) * i128::from(u[1])
                })
                .sum();
            if twice == 0 {
                continue;
            }
            if twice < 0 {
                ring.reverse();
            }
            shapes.push(vec![ring.into_iter().map(to_grid).collect()]);
            sources.push([ring[0], ring[1], ring[2], ring[3], ring[0]]);
        }
    }
    if shapes.is_empty() {
        return Vec::new();
    }
    let region = union(&shapes);
    let mut pieces = material(region, sources.iter().map(|r| r.as_slice()));
    // Snapping fractional overlay vertices back to integer DBUs can pinch a
    // sub-DBU neck into a repeated vertex or turn a near-grazing edge into a
    // crossing. Re-normalizing invalid snapped pieces on the integer grid
    // splits those contacts into valid simple contours.
    for _ in 0..4 {
        if pieces.iter().all(is_valid_snapped) {
            break;
        }
        let mut next = Vec::with_capacity(pieces.len());
        let mut changed = false;
        for piece in pieces {
            if is_valid_snapped(&piece) {
                next.push(piece);
            } else {
                let resolved = crate::boolean::union_polygons([&piece], false);
                if resolved.len() != 1 || resolved[0] != piece {
                    changed = true;
                }
                next.extend(resolved);
            }
        }
        pieces = next;
        if !changed {
            break;
        }
    }
    pieces
}
