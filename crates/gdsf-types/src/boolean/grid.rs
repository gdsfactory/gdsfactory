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
    if ring.len() != 4 {
        return false;
    }
    let mut min_x = ring[0].x;
    let mut max_x = ring[0].x;
    let mut min_y = ring[0].y;
    let mut max_y = ring[0].y;
    for p in ring {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let mut corners = 0_u8;
    for (i, p) in ring.iter().enumerate() {
        let x = if p.x == min_x {
            0
        } else if p.x == max_x {
            1
        } else {
            return false;
        };
        let y = if p.y == min_y {
            0
        } else if p.y == max_y {
            1
        } else {
            return false;
        };
        let next = &ring[(i + 1) % 4];
        if (p.x == next.x) == (p.y == next.y) {
            return false;
        }
        let bit = 1_u8 << (x * 2 + y);
        if corners & bit != 0 {
            return false;
        }
        corners |= bit;
    }
    corners == 0b1111
}

// Split a large rectangle batch only once it is big enough for two halves
// to beat one overlay's own setup cost.
const RECT_PARALLEL_MIN_SHAPES: usize = 512;

fn rectangle_union(shapes: &[IntShape<i64>]) -> IntShapes<i64> {
    if shapes.len() >= RECT_PARALLEL_MIN_SHAPES {
        let (a, b) = shapes.split_at(shapes.len() / 2);
        #[cfg(not(target_family = "wasm"))]
        let (left, right) = rayon::join(|| rectangle_union(a), || rectangle_union(b));
        #[cfg(target_family = "wasm")]
        let (left, right) = (rectangle_union(a), rectangle_union(b));
        apply(&left, &right, OverlayRule::Union)
    } else {
        apply(shapes, &[], OverlayRule::Union)
    }
}

pub(super) fn union(shapes: &[IntShape<i64>]) -> IntShapes<i64> {
    if shapes.len() > 2 && shapes.iter().all(rectangle) {
        return rectangle_union(shapes);
    }
    fold(shapes, |a, b| apply(a, b, OverlayRule::Union))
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
