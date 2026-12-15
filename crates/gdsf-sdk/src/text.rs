//! Text as geometry.
//!
//! [`text_freetype`] renders a string with `gdsf-fonts` and turns each glyph's
//! flattened polygons into cell boundaries, cutting the holes the way
//! gdsfactory's `_get_glyph` does: the polygons are split by winding, the
//! largest one decides fill orientation, and the other winding is subtracted
//! with the boolean difference. Justification is applied
//! here, on the quantized rings, because gdsfactory applies it to the
//! already-quantized glyph components (so the rounding matches).
//!

use std::collections::BTreeMap;

use gdsf_fonts::Font;
use gdsf_types::{Element, Units};

use crate::boolean;
use crate::{Component, SdkError};

pub use gdsf_fonts::Justify;

/// A `(layer, datatype)` pair.
type Layer = (i16, i16);
/// A closed ring in database units.
type Ring = Vec<[i32; 2]>;

/// gdsfactory's `text_freetype` on its default font: render `text` at `size`
/// microns, aligned per `justify`, as boundaries on `layer`.
///
/// `font_bytes` is a TrueType font; `units` converts microns to database units.
pub fn text_freetype(
    font_bytes: &[u8],
    text: &str,
    size: f64,
    justify: Justify,
    layer: Layer,
    units: Units,
) -> Result<Component, SdkError> {
    let font = Font::new(font_bytes.to_vec())?;
    let glyphs = font.text(text, size)?;
    let mut placed: Vec<(usize, Vec<Ring>)> = Vec::with_capacity(glyphs.len());
    for glyph in &glyphs {
        placed.push((glyph.line, cut_holes(&glyph.polygons, layer, units)?));
    }
    align(&mut placed, justify);

    let mut result = Component::new("text_freetype");
    for (_, rings) in &placed {
        for ring in rings {
            result.add_polygon(layer, ring);
        }
    }
    Ok(result)
}

/// gdsfactory's per-line `justify`, on the database-unit rings: `"left"` sets a
/// line's maximum x to 0, `"right"` its minimum x to 0, `"center"` centers it.
fn align(placed: &mut [(usize, Vec<Ring>)], justify: Justify) {
    let mut bounds: BTreeMap<usize, (i32, i32)> = BTreeMap::new();
    for (line, rings) in placed.iter() {
        for ring in rings {
            for [x, _] in ring {
                let entry = bounds.entry(*line).or_insert((*x, *x));
                entry.0 = entry.0.min(*x);
                entry.1 = entry.1.max(*x);
            }
        }
    }
    for (line, rings) in placed.iter_mut() {
        let Some((min, max)) = bounds.get(line).copied() else {
            continue;
        };
        let shift = match justify {
            Justify::Left => -max,
            Justify::Right => -min,
            Justify::Center => -(min + max) / 2,
        };
        if shift == 0 {
            continue;
        }
        for ring in rings {
            for point in ring.iter_mut() {
                point[0] += shift;
            }
        }
    }
}

/// A glyph's polygons with holes cut, as database-unit rings.
fn cut_holes(
    polygons: &[Vec<[f64; 2]>],
    layer: Layer,
    units: Units,
) -> Result<Vec<Ring>, SdkError> {
    // gdsfactory fills the winding of the largest contour; the other winding is
    // a hole (TrueType's outer contour is one orientation, PostScript the other).
    let outer = polygons
        .iter()
        .max_by(|a, b| area(a).total_cmp(&area(b)))
        .map(|polygon| orientation(polygon));
    let mut group0 = Component::new("text_outer");
    let mut group1 = Component::new("text_holes");
    for polygon in polygons {
        if polygon.len() < 3 {
            continue;
        }
        let ring = to_ring(polygon, units)?;
        match orientation(polygon) {
            0 => group0.add_polygon(layer, &ring),
            _ => group1.add_polygon(layer, &ring),
        }
    }
    let cut = match outer {
        Some(0) => boolean::difference(&group0, &group1, Some(layer), Some(layer), Some(layer)),
        _ => boolean::difference(&group1, &group0, Some(layer), Some(layer), Some(layer)),
    };
    Ok(rings(&cut))
}

/// The difference result's boundaries as open rings.
fn rings(component: &Component) -> Vec<Ring> {
    let mut out = Vec::new();
    for element in component.elements() {
        if let Element::Boundary(boundary) = element {
            let mut ring: Ring = boundary
                .xy
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| [pair[0], pair[1]])
                .collect();
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            out.push(ring);
        }
    }
    out
}

/// A closed polygon as an open database-unit ring (dropping a repeated close).
fn to_ring(polygon: &[[f64; 2]], units: Units) -> Result<Ring, SdkError> {
    let points = if polygon.len() > 1 && polygon.first() == polygon.last() {
        &polygon[..polygon.len() - 1]
    } else {
        polygon
    };
    points
        .iter()
        .map(|point| Ok([units.um_to_dbu(point[0])?, units.um_to_dbu(point[1])?]))
        .collect()
}

/// gdsfactory's `_polygon_orientation`: 0 when the signed edge sum is positive,
/// 1 otherwise.
fn orientation(points: &[[f64; 2]]) -> u8 {
    let mut sum = 0.0;
    for (i, [x1, y1]) in points.iter().enumerate() {
        let [x2, y2] = points[(i + 1) % points.len()];
        sum += (x2 - x1) * (y2 + y1);
    }
    if sum > 0.0 {
        0
    } else {
        1
    }
}

/// The shoelace area of a polygon.
fn area(points: &[[f64; 2]]) -> f64 {
    let mut sum = 0.0;
    for (i, [x1, y1]) in points.iter().enumerate() {
        let [x2, y2] = points[(i + 1) % points.len()];
        sum += x1 * y2 - x2 * y1;
    }
    sum.abs() / 2.0
}
