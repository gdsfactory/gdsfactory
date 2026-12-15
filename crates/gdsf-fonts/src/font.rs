//! Reading a font and turning a string into flattened polygons.
//!
//! The pipeline mirrors gdsfactory's `text_freetype` on a TrueType font:
//! hint the glyph at 32 ppem (FreeType's `set_char_size(32 * 64)`), take the
//! outline in 26.6 units, decompose it the way gdsfactory does, flatten it the
//! way matplotlib does ([`crate::flatten`]), and scale by `size / ascender`
//! where `ascender` is FreeType's `size.ascender` — the `hhea` ascent rounded
//! up to a whole pixel.

use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, HintingInstance, HintingMode, OutlineGlyph, OutlinePen};
use skrifa::raw::tables::glyf::Glyph as RawGlyph;
use skrifa::raw::TableProvider;
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::flatten::{self, Code};
use crate::{Error, Point};

/// gdsfactory sets the freetype char size to `32 * 64` (32 points at 72 dpi).
const PPEM: f32 = 32.0;

/// Horizontal alignment of a line, matching gdsfactory's `justify`. It is
/// applied by the caller in database units, after the polygons are quantized,
/// because that is where gdsfactory applies it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Justify {
    Left,
    Center,
    Right,
}

/// One glyph of a laid-out string.
#[derive(Debug, Clone)]
pub struct Glyph {
    /// Closed, flattened polygons, already scaled to the requested `size` and
    /// positioned within the string, in microns. Not justified; the caller
    /// applies [`Justify`] after quantizing.
    pub polygons: Vec<Vec<Point>>,
    /// The glyph's advance in microns, for callers doing their own layout.
    pub advance: f64,
    /// Which line of the string the glyph is on, for per-line justification.
    pub line: usize,
}

/// A font read from bytes. Nothing is copied except the bytes.
pub struct Font {
    data: Vec<u8>,
}

impl Font {
    /// Read a font from its bytes.
    pub fn new(data: Vec<u8>) -> Result<Self, Error> {
        if FontRef::new(&data).is_err() {
            return Err(Error::Parse);
        }
        Ok(Self { data })
    }

    /// Lay `text` out at `size` microns, one [`Glyph`] per character, the
    /// polygons positioned per line and advance. No `justify` is applied; the
    /// caller aligns each line after quantizing (see [`Justify`]).
    pub fn text(&self, text: &str, size: f64) -> Result<Vec<Glyph>, Error> {
        let font = FontRef::new(&self.data).map_err(|_| Error::Parse)?;
        let outlines = font.outline_glyphs();
        let hints = HintingInstance::new(
            &outlines,
            Size::new(PPEM),
            LocationRef::default(),
            HintingMode::default(),
        )
        .map_err(|_| Error::Parse)?;
        let ascender = self.ascender_26_6(&font);
        let scale = size / ascender;

        let mut glyphs = Vec::new();
        let mut y = 0.0;
        for (line, text_line) in text.split('\n').enumerate() {
            let mut x = 0.0;
            for character in text_line.chars() {
                let glyph_id = font.charmap().map(character);
                let glyph = glyph_id.and_then(|id| outlines.get(id));
                let (mut polygons, advance) = match glyph {
                    Some(glyph) => {
                        let metrics = self.draw(&font, &hints, &glyph)?;
                        (metrics.polygons, metrics.advance)
                    }
                    None => (Vec::new(), 0.0),
                };
                let advance = advance * scale;
                if character != ' ' {
                    for polygon in &mut polygons {
                        for point in polygon.iter_mut() {
                            point[0] = point[0] * scale + x;
                            point[1] = point[1] * scale + y;
                        }
                    }
                    glyphs.push(Glyph {
                        polygons,
                        advance,
                        line,
                    });
                }
                x += advance;
            }
            y -= size;
        }
        Ok(glyphs)
    }

    /// FreeType's `FT_Size_Metrics.ascender` in 26.6 units: the `hhea` ascent
    /// scaled to `PPEM` and rounded up to a whole pixel. gdsfactory divides by
    /// this, so it must match, not the `head`/`OS/2` ascent.
    fn ascender_26_6(&self, font: &FontRef) -> f64 {
        let upem = font.head().map(|head| head.units_per_em()).unwrap_or(1000) as f64;
        let ascent = font
            .hhea()
            .map(|hhea| hhea.ascender().to_i16() as f64)
            .unwrap_or(0.0);
        (ascent * PPEM as f64 / upem).ceil() * 64.0
    }

    /// Hint one glyph and return its flattened polygons in 26.6 units and its
    /// hinted advance in 26.6 units.
    fn draw(
        &self,
        font: &FontRef,
        hints: &HintingInstance,
        glyph: &OutlineGlyph,
    ) -> Result<Drawn, Error> {
        let raw = raw_tags(font, glyph.glyph_id())?;
        let mut pen = CommandPen::default();
        let metrics = glyph
            .draw(DrawSettings::hinted(hints, false), &mut pen)
            .map_err(|_| Error::MalformedOutline)?;
        if pen.cubic {
            return Err(Error::UnsupportedCubic);
        }

        let mut vertices = Vec::new();
        let mut codes = Vec::new();
        for (contour, tags) in raw.iter().zip(pen.contours.iter()) {
            let points = reconstruct(contour, tags)?;
            decompose(&points, &mut vertices, &mut codes)?;
        }
        let polygons = flatten::to_polygons(&vertices, &codes)?;
        Ok(Drawn {
            polygons,
            advance: metrics.advance_width.unwrap_or(0.0) as f64 * 64.0,
        })
    }
}

/// What one hinted glyph draws: polygons and the hinted advance, both in 26.6.
struct Drawn {
    polygons: Vec<Vec<Point>>,
    advance: f64,
}

/// A hinted outline command, coordinates in 26.6 units.
enum Command {
    Move(Point),
    Line(Point),
    /// Quadratic: control then endpoint.
    Quad(Point, Point),
}

#[derive(Default)]
struct CommandPen {
    contours: Vec<Vec<Command>>,
    current: Vec<Command>,
    cubic: bool,
}

impl CommandPen {
    fn coordinate(x: f32, y: f32) -> Point {
        [x as f64 * 64.0, y as f64 * 64.0]
    }
}

impl OutlinePen for CommandPen {
    fn move_to(&mut self, x: f32, y: f32) {
        if !self.current.is_empty() {
            self.contours.push(std::mem::take(&mut self.current));
        }
        let point = Self::coordinate(x, y);
        self.current.push(Command::Move(point));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.current.push(Command::Line(Self::coordinate(x, y)));
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.current.push(Command::Quad(
            Self::coordinate(cx, cy),
            Self::coordinate(x, y),
        ));
    }
    fn curve_to(&mut self, _cx0: f32, _cy0: f32, _cx1: f32, _cy1: f32, x: f32, y: f32) {
        self.cubic = true;
        self.current.push(Command::Line(Self::coordinate(x, y)));
    }
    fn close(&mut self) {
        if !self.current.is_empty() {
            self.contours.push(std::mem::take(&mut self.current));
        }
    }
}

/// The on-curve flags of a glyph's points, one `Vec` per contour.
fn raw_tags(font: &FontRef, glyph_id: GlyphId) -> Result<Vec<Vec<bool>>, Error> {
    let loca = font.loca(None).map_err(|_| Error::Parse)?;
    let glyf = font.glyf().map_err(|_| Error::Parse)?;
    let glyph = loca.get_glyf(glyph_id, &glyf).map_err(|_| Error::Parse)?;
    let Some(glyph) = glyph else {
        return Ok(Vec::new());
    };
    let simple = match glyph {
        RawGlyph::Simple(simple) => simple,
        RawGlyph::Composite(_) => return Err(Error::UnsupportedComposite),
    };
    let points: Vec<bool> = simple.points().map(|point| point.on_curve).collect();
    let ends: Vec<usize> = simple
        .end_pts_of_contours()
        .iter()
        .map(|end| end.get() as usize)
        .collect();
    let mut contours = Vec::with_capacity(ends.len());
    let mut start = 0;
    for end in ends {
        contours.push(points[start..=end].to_vec());
        start = end + 1;
    }
    Ok(contours)
}

/// Recover FreeType's raw hinted points from skrifa's decomposed commands and
/// the glyph's on/off flags. The controls are the off-curve points; an on-curve
/// point is the endpoint of the run's last quad, or a line. Skrifa's implied
/// on-curve midpoints are dropped and recomputed by [`decompose`].
fn reconstruct(flags: &[bool], commands: &[Command]) -> Result<Vec<(Point, bool)>, Error> {
    if flags.is_empty() {
        return Ok(Vec::new());
    }
    if !flags[0] {
        // A contour that starts off-curve; skrifa emits an implied start point.
        return Err(Error::MalformedOutline);
    }
    let mut out = Vec::with_capacity(flags.len());
    let mut index = 0;
    let mut run_end: Option<Point> = None;
    for (i, on) in flags.iter().enumerate() {
        if *on {
            if i == 0 {
                match commands.get(index) {
                    Some(Command::Move(point)) => out.push((*point, true)),
                    _ => return Err(Error::MalformedOutline),
                }
                index += 1;
            } else if !flags[i - 1] {
                out.push((run_end.ok_or(Error::MalformedOutline)?, true));
            } else {
                match commands.get(index) {
                    Some(Command::Line(point)) => out.push((*point, true)),
                    _ => return Err(Error::MalformedOutline),
                }
                index += 1;
            }
        } else {
            match commands.get(index) {
                Some(Command::Quad(control, end)) => {
                    out.push((*control, false));
                    run_end = Some(*end);
                }
                _ => return Err(Error::MalformedOutline),
            }
            index += 1;
        }
    }
    Ok(out)
}

/// gdsfactory's `_get_glyph` decomposition: split a contour at its on-curve
/// points, inserting the implied on-curve midpoints of runs of off-curve
/// points, into a `MoveTo`/`LineTo`/`Curve3` path.
fn decompose(
    points: &[(Point, bool)],
    vertices: &mut Vec<Point>,
    codes: &mut Vec<Code>,
) -> Result<(), Error> {
    if points.is_empty() {
        return Ok(());
    }
    let mut closed: Vec<(Point, bool)> = points.to_vec();
    closed.push(points[0]);

    let mut segments: Vec<Vec<Point>> = vec![vec![closed[0].0]];
    for j in 1..closed.len() {
        segments.last_mut().unwrap().push(closed[j].0);
        if closed[j].1 && j < closed.len() - 1 {
            segments.push(vec![closed[j].0]);
        }
    }

    vertices.push(closed[0].0);
    codes.push(Code::MoveTo);
    for segment in &segments {
        match segment.len() {
            1 => {}
            2 => {
                vertices.push(segment[1]);
                codes.push(Code::LineTo);
            }
            3 => {
                vertices.push(segment[1]);
                vertices.push(segment[2]);
                codes.push(Code::Curve3);
                codes.push(Code::Curve3);
            }
            _ => {
                vertices.push(segment[1]);
                codes.push(Code::Curve3);
                for k in 1..segment.len() - 2 {
                    let a = segment[k];
                    let b = segment[k + 1];
                    let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                    vertices.push(mid);
                    vertices.push(b);
                    codes.push(Code::Curve3);
                    codes.push(Code::Curve3);
                }
                vertices.push(segment[segment.len() - 1]);
                codes.push(Code::Curve3);
            }
        }
    }
    Ok(())
}
