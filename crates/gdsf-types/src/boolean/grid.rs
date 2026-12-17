//! Grid Boolean algebra. Keep the same working scale through every level
//! of a union. Solving on whole DBUs would snap cuts onto nearby vertices
//! *during* the overlay, before their actual intersection was known.
use super::{fold, Op, Ring};
use crate::{Contour, Contours};
use i_overlay::{
    core::{
        fill_rule::FillRule,
        overlay::{IntOverlayOptions, Overlay},
        overlay_rule::OverlayRule,
    },
    i_float::int::point::IntPoint,
    i_shape::int::shape::{IntContour, IntShape, IntShapes},
};

// i_overlay reserves a sign bit and a bit for coordinate differences.
// 32 signed input bits + 30 fractional bits fit with a further bit to spare.
const UNIT: i64 = 1 << 30;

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

pub(super) fn union(shapes: &[IntShape<i64>]) -> IntShapes<i64> {
    fold(shapes, |a, b| apply(a, b, OverlayRule::Union))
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

pub(super) fn operand<'a>(polys: impl IntoIterator<Item = &'a Contours>) -> IntShapes<i64> {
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

pub(super) fn runs(g: &Contours) -> impl Iterator<Item = &[[i32; 2]]> {
    g.contours().map(|r| r.xy.as_chunks::<2>().0)
}

pub(super) fn material<'a>(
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
