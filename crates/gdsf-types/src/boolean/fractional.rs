//! Only unrounded unions and outlines need the floating interface.
use super::fold;
use crate::Contours;
use i_overlay::{
    core::{fill_rule::FillRule, overlay_rule::OverlayRule},
    float::overlay::{FloatOverlay, OverlayOptions},
    i_shape::base::data::{Shape, Shapes},
    mesh::{
        float::{
            outline::offset::OutlineOffset,
            style::{LineJoin, OutlineStyle},
        },
        math::MathMode,
    },
};

type Point = [f64; 2];

fn union(a: &[Shape<Point>], b: &[Shape<Point>]) -> Shapes<Point> {
    FloatOverlay::<Point, i64>::from_subj_and_clip_custom(
        a,
        b,
        OverlayOptions::ogc(),
        Default::default(),
    )
    .overlay(OverlayRule::Union, FillRule::NonZero)
}

pub(super) fn exact_union<'a>(polys: impl IntoIterator<Item = &'a Contours>) -> Vec<Contours> {
    let shapes: Vec<_> = polys
        .into_iter()
        .filter(|g| g.exterior().xy.len() >= 6)
        .map(|g| {
            g.contours()
                .enumerate()
                .map(|(i, r)| {
                    let mut points: Vec<_> = r.coordinates().collect();
                    if points.first() == points.last() {
                        points.pop();
                    }
                    let negative = if r.exact.is_some() {
                        let [x, y] = points[0];
                        points
                            .windows(2)
                            .map(|e| {
                                let [[a, b], [c, d]] = [e[0], e[1]];
                                (a - x) * (d - y) - (b - y) * (c - x)
                            })
                            .sum::<f64>()
                            < 0.
                    } else {
                        r.twice_area() < 0
                    };
                    if negative == (i == 0) {
                        points.reverse();
                    }
                    points
                })
                .collect()
        })
        .collect();
    fold(&shapes, union)
        .into_iter()
        .map(Contours::from_float)
        .collect()
}

pub(super) fn offset(paths: &[Vec<Point>], distance: f64) -> Shapes<Point> {
    // A miter limit of 2 cuts corners sharper than 60 degrees. Input is
    // already oriented by the nonzero overlay (CCW shells, CW openings).
    let style = OutlineStyle::new(distance)
        .line_join(LineJoin::Miter(std::f64::consts::FRAC_PI_3))
        .math(MathMode::Float);
    paths.outline_as::<i64>(&style)
}
