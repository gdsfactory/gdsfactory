//! Stipple pattern geometry: the fill marks for a layer's pattern.
//!
//! A stipple **is** the fill: the pattern's strokes are drawn in the layer's
//! colour and the background shows between them.
//! Everything here is in screen pixels, so a pattern keeps a constant visual
//! density at any zoom.
//!

use crate::scene::Stipple;

/// Spacing between pattern cells, in screen pixels.
const SPACING: f32 = 6.0;
/// Length of a dot, in screen pixels.
const DOT: f32 = 2.4;
/// The most segments one shape may carry, bounding the work.
const CAP: usize = 6000;

/// Builds the stipple segments for `stipple` clipped to `polygon` (screen
/// pixels). Each segment is a pair of endpoints.
#[must_use]
pub fn segments(stipple: Stipple, polygon: &[[f32; 2]]) -> Vec<[[f32; 2]; 2]> {
    segments_with_spacing(stipple, polygon, &[], SPACING)
}

/// Like [`segments`], but **coarsening** the pattern for a polygon so large
/// that the base spacing would reach [`CAP`] part-way. The cap bounds the work,
/// and stopping early leaves the far side of the shape unpatterned (a strip
/// that fills the view loses its lower dots); a wider spacing patterns all of
/// it.
#[must_use]
pub fn segments_fitted(stipple: Stipple, polygon: &[[f32; 2]]) -> Vec<[[f32; 2]; 2]> {
    segments_with_holes(stipple, polygon, &[])
}

/// Clip stipple lines at both the exterior and the interior contours.
pub fn segments_with_holes(
    stipple: Stipple,
    polygon: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
) -> Vec<[[f32; 2]; 2]> {
    segments_with_spacing(stipple, polygon, holes, spacing_for(stipple, polygon))
}

/// The base spacing [`segments_fitted`] uses for `polygon`: [`SPACING`], or
/// coarser when the base marks would exceed [`CAP`]. A third of the cap is kept
/// as a margin, since the estimate is crude and the cap stops work mid-row.
#[must_use]
pub fn spacing_for(stipple: Stipple, polygon: &[[f32; 2]]) -> f32 {
    if polygon.len() < 3 {
        return SPACING;
    }
    let (min_x, max_x, min_y, max_y) = bbox(polygon);
    let w = (max_x - min_x).max(0.0);
    let h = (max_y - min_y).max(0.0);
    let target = CAP as f32 * 0.75;
    let mut scale = 1.0_f32;
    match stipple {
        Stipple::Grid | Stipple::Diagonals => {
            scale = scale.max(2.0 * (w * w + h * h).sqrt() / SPACING / target);
        }
        Stipple::Diagonal => {
            scale = scale.max((w * w + h * h).sqrt() / SPACING / target);
        }
        Stipple::CrossHatch => {
            scale = scale.max(4.0 * (w * w + h * h).sqrt() / SPACING / target);
        }
        Stipple::Dots => {
            scale = scale.max((w * h / (SPACING * SPACING) / target).sqrt());
        }
        Stipple::Spray => {
            scale = scale.max((w * h / (4.0 * SPACING * SPACING) / target).sqrt());
        }
        Stipple::Solid | Stipple::Clear => return SPACING,
    }
    SPACING * scale.max(1.0)
}

/// Builds the stipple segments with an explicit base `spacing` (a `Spray`
/// doubles it for its dots).
fn segments_with_spacing(
    stipple: Stipple,
    polygon: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    spacing: f32,
) -> Vec<[[f32; 2]; 2]> {
    let mut out = Vec::new();
    if polygon.len() < 3 {
        return out;
    }
    match stipple {
        Stipple::Solid | Stipple::Clear => {}
        Stipple::Grid => {
            line_family(polygon, holes, 0.0, spacing, &mut out);
            line_family(polygon, holes, 90.0, spacing, &mut out);
        }
        Stipple::Diagonal => line_family(polygon, holes, 45.0, spacing, &mut out),
        Stipple::Diagonals => {
            line_family(polygon, holes, 45.0, spacing, &mut out);
            line_family(polygon, holes, 135.0, spacing, &mut out);
        }
        Stipple::CrossHatch => {
            line_family(polygon, holes, 0.0, spacing, &mut out);
            line_family(polygon, holes, 90.0, spacing, &mut out);
            line_family(polygon, holes, 45.0, spacing, &mut out);
            line_family(polygon, holes, 135.0, spacing, &mut out);
        }
        Stipple::Dots => dots(polygon, holes, spacing, DOT, &mut out),
        Stipple::Spray => dots(polygon, holes, spacing * 2.0, DOT, &mut out),
    }
    out
}

/// Adds one family of parallel lines at `angle_deg`, clipped to `polygon`.
fn line_family(
    polygon: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    angle_deg: f32,
    spacing: f32,
    out: &mut Vec<[[f32; 2]; 2]>,
) {
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let along = [cos, sin];
    let normal = [-sin, cos];
    let (min_n, max_n) = project(polygon, normal);

    let mut offset = (min_n / spacing).ceil() * spacing;
    while offset <= max_n {
        if out.len() >= CAP {
            return;
        }
        // Where the line n.offset crosses each polygon edge, as a parameter
        // along the line's direction. Edges wrap, so the polygon is closed.
        let mut crossings: Vec<f32> = Vec::new();
        for polygon in std::iter::once(polygon).chain(holes.iter().map(Vec::as_slice)) {
            for i in 0..polygon.len() {
                let a = polygon[i];
                let b = polygon[(i + 1) % polygon.len()];
                let da = a[0] * normal[0] + a[1] * normal[1];
                let db = b[0] * normal[0] + b[1] * normal[1];
                let denom = db - da;
                if denom.abs() < 1e-6 {
                    continue;
                }
                let s = (offset - da) / denom;
                if (0.0..=1.0).contains(&s) {
                    let point = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])];
                    crossings.push(point[0] * along[0] + point[1] * along[1]);
                }
            }
        }
        crossings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut i = 0;
        while i + 1 < crossings.len() {
            if out.len() >= CAP {
                return;
            }
            out.push([
                [
                    normal[0] * offset + along[0] * crossings[i],
                    normal[1] * offset + along[1] * crossings[i],
                ],
                [
                    normal[0] * offset + along[0] * crossings[i + 1],
                    normal[1] * offset + along[1] * crossings[i + 1],
                ],
            ]);
            i += 2;
        }
        offset += spacing;
    }
}

/// Adds a brick grid of short dots whose centre lies inside `polygon`.
fn dots(
    polygon: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    spacing: f32,
    size: f32,
    out: &mut Vec<[[f32; 2]; 2]>,
) {
    let (min_x, max_x, min_y, max_y) = bbox(polygon);
    let mut row = 0i32;
    let mut y = (min_y / spacing).floor() * spacing;
    while y <= max_y {
        let phase = if row % 2 == 0 { 0.0 } else { spacing / 2.0 };
        let mut x = (min_x / spacing).floor() * spacing + phase;
        while x <= max_x {
            if out.len() >= CAP {
                return;
            }
            if point_in_polygon([x, y], polygon)
                && !holes.iter().any(|h| point_in_polygon([x, y], h))
            {
                out.push([[x - size / 2.0, y], [x + size / 2.0, y]]);
            }
            x += spacing;
        }
        y += spacing;
        row += 1;
    }
}

/// The extent of `polygon` along `axis`.
fn project(polygon: &[[f32; 2]], axis: [f32; 2]) -> (f32, f32) {
    let mut min = f32::MAX;
    let mut max = f32::MIN;
    for point in polygon {
        let value = point[0] * axis[0] + point[1] * axis[1];
        min = min.min(value);
        max = max.max(value);
    }
    (min, max)
}

/// The polygon's `(min_x, max_x, min_y, max_y)`.
fn bbox(polygon: &[[f32; 2]]) -> (f32, f32, f32, f32) {
    let mut bbox = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for point in polygon {
        bbox.0 = bbox.0.min(point[0]);
        bbox.1 = bbox.1.max(point[0]);
        bbox.2 = bbox.2.min(point[1]);
        bbox.3 = bbox.3.max(point[1]);
    }
    bbox
}

/// Ray-casting point-in-polygon.
fn point_in_polygon(point: [f32; 2], polygon: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let a = polygon[i];
        let b = polygon[j];
        if (a[1] > point[1]) != (b[1] > point[1]) {
            let x = a[0] + (point[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if point[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f32, h: f32) -> Vec<[f32; 2]> {
        vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
    }

    #[test]
    fn solid_has_no_segments() {
        assert!(segments(Stipple::Solid, &rect(100.0, 100.0)).is_empty());
    }

    #[test]
    fn grid_spans_the_shape() {
        let segments = segments(Stipple::Grid, &rect(100.0, 100.0));
        assert!(!segments.is_empty());
        // Horizontal and vertical families, both present.
        assert!(segments.iter().any(|s| (s[0][1] - s[1][1]).abs() < 1e-3));
        assert!(segments.iter().any(|s| (s[0][0] - s[1][0]).abs() < 1e-3));
    }

    #[test]
    fn segments_stay_inside_the_shape() {
        let polygon = rect(100.0, 60.0);
        for segment in segments(Stipple::CrossHatch, &polygon) {
            for point in segment {
                assert!(
                    (-1.0..=101.0).contains(&point[0]) && (-1.0..=61.0).contains(&point[1]),
                    "inside: {point:?}"
                );
            }
        }
    }

    #[test]
    fn dots_are_bounded_by_the_cap() {
        let segments = segments(Stipple::Dots, &rect(100_000.0, 100_000.0));
        assert!(segments.len() <= CAP);
    }

    #[test]
    fn a_large_dotted_shape_is_fitted_not_truncated() {
        let polygon = rect(2000.0, 2000.0);
        // The base spacing caps out part-way, so the near edge is dotted and
        // the far edge is bare.
        let bare = segments(Stipple::Dots, &polygon)
            .iter()
            .flat_map(|s| s.iter())
            .map(|p| p[1])
            .fold(0.0_f32, f32::max);
        assert!(bare < 1900.0, "base reached {bare}");
        // The fitted spacing covers the whole shape, still under the cap.
        let fitted = segments_fitted(Stipple::Dots, &polygon);
        let covered = fitted
            .iter()
            .flat_map(|s| s.iter())
            .map(|p| p[1])
            .fold(0.0_f32, f32::max);
        assert!(covered > 1990.0, "fitted reached {covered}");
        assert!(fitted.len() <= CAP);
    }
}
