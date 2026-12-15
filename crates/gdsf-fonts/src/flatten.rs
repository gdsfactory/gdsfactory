//! Curve flattening, ported from the code gdsfactory flattens with.
//!
//! `text_freetype` builds a `matplotlib.path.Path` from the freetype outline
//! and calls `to_polygons()`, which drives agg's `conv_curve` with
//! `approximation_scale = 1.0`, `angle_tolerance = 0.0`. [`curve3`] is a
//! faithful port of agg's `curve3_div` (`extern/agg24-svn/src/agg_curves.cpp`),
//! so the flattened points — and therefore the polygons — are identical.
//!
//! Only quadratic (`curve3`) curves appear in the TrueType outlines this crate
//! uses; a cubic returns [`Error::UnsupportedCubic`].

use crate::Point;

/// agg's `curve_collinearity_epsilon`.
const COLLINEARITY_EPS: f64 = 1e-30;
/// agg's `curve_recursion_limit`.
const RECURSION_LIMIT: u32 = 32;

/// The path command a vertex carries, mirroring `matplotlib.path.Path`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Code {
    MoveTo,
    LineTo,
    /// One of the two vertices of a quadratic: control then endpoint.
    Curve3,
}

/// agg's `curve3_div::bezier` at `approximation_scale = 1.0`: append the points
/// after `start` that flatten the quadratic `start`→`control`→`end`.
pub(crate) fn curve3(start: Point, control: Point, end: Point, out: &mut Vec<Point>) {
    // `m_distance_tolerance_square = (0.5 / approximation_scale)^2`.
    let tolerance_sq = 0.25;
    recursive(
        start[0],
        start[1],
        control[0],
        control[1],
        end[0],
        end[1],
        0,
        tolerance_sq,
        out,
    );
    // `bezier` always ends with the endpoint.
    out.push(end);
}

#[allow(clippy::too_many_arguments)]
fn recursive(
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    x3: f64,
    y3: f64,
    level: u32,
    tolerance_sq: f64,
    out: &mut Vec<Point>,
) {
    if level > RECURSION_LIMIT {
        return;
    }
    let x12 = (x1 + x2) / 2.0;
    let y12 = (y1 + y2) / 2.0;
    let x23 = (x2 + x3) / 2.0;
    let y23 = (y2 + y3) / 2.0;
    let x123 = (x12 + x23) / 2.0;
    let y123 = (y12 + y23) / 2.0;

    let dx = x3 - x1;
    let dy = y3 - y1;
    let mut d = ((x2 - x3) * dy - (y2 - y3) * dx).abs();

    if d > COLLINEARITY_EPS {
        if d * d <= tolerance_sq * (dx * dx + dy * dy) {
            // `angle_tolerance` (0.0) is below the epsilon, so we finish here.
            out.push([x123, y123]);
            return;
        }
    } else {
        let da = dx * dx + dy * dy;
        if da == 0.0 {
            d = (x1 - x2).powi(2) + (y1 - y2).powi(2);
        } else {
            let t = ((x2 - x1) * dx + (y2 - y1) * dy) / da;
            if t > 0.0 && t < 1.0 {
                // Simple collinear case, leave just two endpoints.
                return;
            }
            if t <= 0.0 {
                d = (x2 - x1).powi(2) + (y2 - y1).powi(2);
            } else if t >= 1.0 {
                d = (x2 - x3).powi(2) + (y2 - y3).powi(2);
            } else {
                d = (x2 - (x1 + t * dx)).powi(2) + (y2 - (y1 + t * dy)).powi(2);
            }
        }
        if d < tolerance_sq {
            out.push([x2, y2]);
            return;
        }
    }

    recursive(x1, y1, x12, y12, x123, y123, level + 1, tolerance_sq, out);
    recursive(x123, y123, x23, y23, x3, y3, level + 1, tolerance_sq, out);
}

/// `matplotlib.path.Path.to_polygons(closed_only=True)` over a path whose
/// `Curve3` vertices come in control/endpoint pairs.
pub(crate) fn to_polygons(
    vertices: &[Point],
    codes: &[Code],
) -> Result<Vec<Vec<Point>>, crate::Error> {
    let mut polygons = Vec::new();
    let mut current: Vec<Point> = Vec::new();
    let mut i = 0;
    while i < vertices.len() {
        match codes[i] {
            Code::MoveTo => {
                finish(&mut current, &mut polygons);
                current.push(vertices[i]);
                i += 1;
            }
            Code::LineTo => {
                current.push(vertices[i]);
                i += 1;
            }
            Code::Curve3 => {
                let control = vertices[i];
                let end = *vertices.get(i + 1).ok_or(crate::Error::MalformedOutline)?;
                let start = *current.last().ok_or(crate::Error::MalformedOutline)?;
                curve3(start, control, end, &mut current);
                i += 2;
            }
        }
    }
    finish(&mut current, &mut polygons);
    Ok(polygons)
}

fn finish(current: &mut Vec<Point>, polygons: &mut Vec<Vec<Point>>) {
    if current.is_empty() {
        return;
    }
    // `closed_only=True`: the last vertex is the first.
    if current.len() > 1 && current.first() != current.last() {
        let first = current[0];
        current.push(first);
    }
    polygons.push(std::mem::take(current));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The points agg's `curve3_div` emits for a recorded quadratic (the first
    /// one of Monotype OCR-A's `a`, the font gdsfactory defaults to), from
    /// `matplotlib.path.Path.to_polygons` (the reference gdsfactory flattens
    /// with), in freetype's 26.6 units.
    #[test]
    fn curve3_matches_agg() {
        let mut out = vec![[457.0, 576.0]];
        curve3([457.0, 576.0], [813.0, 576.0], [864.0, 594.0], &mut out);
        let expected = vec![
            [457.0, 576.0],
            [500.30859375, 576.0703125],
            [579.77734375, 576.6328125],
            [649.71484375, 577.7578125],
            [710.12109375, 579.4453125],
            [760.99609375, 581.6953125],
            [802.33984375, 584.5078125],
            [834.15234375, 587.8828125],
            [851.7568359375, 590.783203125],
            [860.5146484375, 592.892578125],
            [864.0, 594.0],
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn to_polygons_closes() {
        let vertices = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        let codes = [Code::MoveTo, Code::LineTo, Code::LineTo];
        let polygons = to_polygons(&vertices, &codes).unwrap();
        assert_eq!(
            polygons,
            vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]]]
        );
    }
}
