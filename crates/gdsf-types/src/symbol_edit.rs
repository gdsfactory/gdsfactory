//! Normalized SVG import, portable SVG output and the symbol snap grid.
use crate::Symbol;
use std::fmt::Write as _;

/// The symbol editor's snap grid step, in symbol units. Anchors land on
/// multiples of it, so every symbol's ports share one grid.
pub const GRID_STEP: f64 = 5.0;

/// The nearest grid point on each axis.
#[must_use]
pub fn snap_to_grid(position: [f64; 2]) -> [f64; 2] {
    position.map(|value| (value / GRID_STEP).round() * GRID_STEP)
}

/// Project cell-local layout anchors into a symbol canvas with one uniform
/// scale and centered padding. Both frames are y-up; angles remain exact.
/// Bounds include the physical drawing and exposed ports, including negatives.
#[must_use]
pub fn layout_ports(layout: &Symbol, size: [f64; 2]) -> Vec<crate::SymbolPort> {
    let Some(first) = layout.ports.first() else {
        return Vec::new();
    };
    let (mut min, mut max) = layout
        .drawing_bounds()
        .unwrap_or((first.position.map(f64::from), first.position.map(f64::from)));
    for port in &layout.ports {
        for axis in 0..2 {
            min[axis] = min[axis].min(f64::from(port.position[axis]));
            max[axis] = max[axis].max(f64::from(port.position[axis]));
        }
    }
    let extent = [max[0] - min[0], max[1] - min[1]];
    let scale = (0..2)
        .filter(|axis| extent[*axis] > 0.)
        .map(|axis| size[axis] / extent[axis])
        .fold(f64::INFINITY, f64::min);
    let scale = if scale.is_finite() { scale } else { 1. };
    layout
        .ports
        .iter()
        .map(|port| {
            let mut port = port.clone();
            for axis in 0..2 {
                port.position[axis] = ((f64::from(port.position[axis]) - min[axis]) * scale
                    + (size[axis] - extent[axis] * scale) / 2.)
                    .round() as i32;
            }
            port.angle = port.angle.rem_euclid(360.);
            port
        })
        .collect()
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
/// Drawing and anchors share one SVG, authored y-down, read into y-up.
pub fn to_svg(s: &Symbol) -> String {
    let h = s.size[1];
    let mut out = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" fill=\"none\" stroke=\"black\">\n",s.size[0],h);
    let mut index = 0;
    while index < s.drawing.len() {
        let filled = s.drawing[index].filled;
        out.push_str(if filled {
            "<path fill=\"black\" stroke=\"none\" data-gdsf-fill=\"true\" d=\""
        } else {
            "<path fill=\"none\" stroke=\"black\" stroke-width=\"1\" d=\""
        });
        loop {
            let shape = &s.drawing[index];
            for (i, p) in shape.points.iter().enumerate() {
                let _ = write!(
                    out,
                    "{}{} {} ",
                    if i == 0 { "M" } else { "L" },
                    p[0],
                    h - p[1]
                );
            }
            if shape.closed {
                out.push('Z');
            }
            index += 1;
            if !filled || index == s.drawing.len() || !s.drawing[index].filled {
                break;
            }
        }
        out.push_str("\"/>\n");
    }
    for p in &s.ports {
        let a = p.angle.to_radians();
        let _ = writeln!(
            out,
            "<line fill=\"none\" stroke=\"black\" stroke-width=\"1\" class=\"port\" data-name=\"{}\" data-angle=\"{}\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
            escape(&p.name),
            (-p.angle).rem_euclid(360.),
            p.position[0],
            h - f64::from(p.position[1]),
            f64::from(p.position[0]) + 4. * a.cos(),
            h - f64::from(p.position[1]) - 4. * a.sin()
        );
    }
    out.push_str("</svg>\n");
    out
}

/// Resolve viewBox, nested transforms, use references, curves and text before
/// flattening to our schematic line art. Unsupported raster/effect content is
/// rejected, rather than silently losing artwork.
pub fn import_svg(svg: &str) -> Result<Symbol, String> {
    import_svg_with_font(svg, None)
}

/// [`import_svg`] with an explicit font for `<text>`, which is otherwise
/// resolved from the system fonts.
#[cfg(target_family = "wasm")]
pub fn import_svg_with_font(_svg: &str, _font: Option<&[u8]>) -> Result<Symbol, String> {
    Err("SVG import is not available in WebAssembly".into())
}

/// [`import_svg`] with an explicit font for `<text>`, which is otherwise
/// resolved from the system fonts.
#[cfg(not(target_family = "wasm"))]
pub fn import_svg_with_font(svg: &str, font: Option<&[u8]>) -> Result<Symbol, String> {
    if svg.len() > 8 * 1024 * 1024 {
        return Err("SVG is too large (8 MB maximum)".into());
    }
    let xml = roxmltree::Document::parse(svg).map_err(|e| e.to_string())?;
    if xml
        .descendants()
        .any(|n| n.has_tag_name("image") || n.has_tag_name("foreignObject"))
    {
        return Err(
            "SVG contains embedded images or HTML; convert the artwork to vector paths first"
                .into(),
        );
    }
    let mut opts = usvg::Options::default();
    if xml.descendants().any(|n| n.has_tag_name("text")) {
        opts.fontdb_mut().load_system_fonts();
        if let Some(font) = font {
            opts.fontdb_mut().load_font_data(font.to_vec());
        }
    }
    let tree = usvg::Tree::from_str(svg, &opts).map_err(|e| e.to_string())?;
    let mut out = format!(
        "<svg viewBox=\"0 0 {} {}\">",
        tree.size().width(),
        tree.size().height()
    );
    let preserve_fills = xml
        .descendants()
        .any(|node| node.attribute("data-gdsf-fill") == Some("true"));
    fn group(g: &usvg::Group, out: &mut String, preserve_fills: bool) -> Result<(), String> {
        use usvg::tiny_skia_path::PathSegment::*;
        if g.opacity().get() == 0. {
            return Ok(());
        }
        if g.clip_path().is_some() || g.mask().is_some() || !g.filters().is_empty() {
            return Err("SVG clipping, masks and filters are not supported; convert them to paths before importing".into());
        }
        for node in g.children() {
            match node {
                usvg::Node::Group(g) => group(g, out, preserve_fills)?,
                usvg::Node::Text(t) => group(t.flattened(), out, preserve_fills)?,
                usvg::Node::Image(_) => {
                    return Err("SVG contains a raster image; import vector paths instead".into())
                }
                usvg::Node::Path(p) => {
                    if !p.is_visible() {
                        continue;
                    }
                    let fill_visible = p.fill().is_some_and(|f| f.opacity().get() > 0.);
                    let stroke_visible = p.stroke().is_some_and(|s| s.opacity().get() > 0.);
                    if !fill_visible && !stroke_visible {
                        continue;
                    }
                    let mut data = p.data().clone();
                    if let Some(stroke) = p.stroke().filter(|_| stroke_visible) {
                        if let Some(array) = stroke.dasharray() {
                            if fill_visible {
                                return Err("SVG combines dashed strokes with filled paths; separate the fill and stroke before importing".into());
                            }
                            let dash = usvg::tiny_skia_path::StrokeDash::new(
                                array.to_vec(),
                                stroke.dashoffset(),
                            )
                            .ok_or("invalid SVG dash pattern")?;
                            data = data.dash(&dash, 1.).ok_or("invalid SVG dashed path")?;
                        }
                    }
                    let path = data
                        .transform(p.abs_transform())
                        .ok_or("invalid SVG transform")?;
                    out.push_str(if preserve_fills && fill_visible && !stroke_visible {
                        "<path data-gdsf-fill=\"true\" d=\""
                    } else {
                        "<path d=\""
                    });
                    for segment in path.segments() {
                        match segment {
                            MoveTo(p) => {
                                let _ = write!(out, "M{} {}", p.x, p.y);
                            }
                            LineTo(p) => {
                                let _ = write!(out, "L{} {}", p.x, p.y);
                            }
                            QuadTo(a, b) => {
                                let _ = write!(out, "Q{} {} {} {}", a.x, a.y, b.x, b.y);
                            }
                            CubicTo(a, b, c) => {
                                let _ =
                                    write!(out, "C{} {} {} {} {} {}", a.x, a.y, b.x, b.y, c.x, c.y);
                            }
                            Close => out.push('Z'),
                        }
                    }
                    out.push_str("\"/>");
                }
            }
        }
        Ok(())
    }
    group(tree.root(), &mut out, preserve_fills)?;
    out.push_str("</svg>");
    let s = crate::parse_svg("imported", &out).map_err(|e| e.to_string())?;
    if s.drawing.is_empty() {
        return Err("SVG has no visible vector artwork".into());
    }
    Ok(s)
}
