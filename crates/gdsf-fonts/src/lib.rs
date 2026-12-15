//! Text as geometry, in pure Rust.
//!
//! gdsfactory renders `text_freetype` with `freetype-py` (hinting and outline
//! extraction) and `matplotlib` (curve flattening). Neither can live in the
//! demo, which may use only `gdsfactory` and `numpy`, nor under Pyodide. This crate
//! reproduces that pipeline in pure Rust so the geometry is identical:
//! [`skrifa`] provides the same *embedded* TrueType hinting FreeType uses, and
//! [`flatten`] ports the curve flattening matplotlib performs.
//!
//! It is UI-free and depends on no other gdsfactory10 crate. Given font bytes it
//! returns flattened polygons in gdsfactory's units, and glyph advances and the
//! ascender gdsfactory divides by. It holds no geometry, no layers and no store
//! — the caller (the SDK) turns polygons into cells and cuts holes.

mod flatten;
mod font;

pub use font::{Font, Glyph, Justify};

/// The default `text_freetype` font: John Sauter's public-domain OCR-A,
/// `assets/OCRA.ttf`, embedded so the demo and the web build need no font on
/// disk.
///
/// gdsfactory's default is Monotype's proprietary `OCR-A.ttf`, which cannot
/// be redistributed; this is a free font of the same ANSI X3.17 design. Its
/// licence, provenance and the one change made to it (the `hhea` metrics) are
/// in `assets/OCRA-LICENSE.txt`.
pub const OCR_A: &[u8] = include_bytes!("../assets/OCRA.ttf");

/// A single point, in the units of the call (`Font::text` returns microns).
pub type Point = [f64; 2];

/// Why a font could not be read or a glyph could not be outlined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The bytes are not a font skrifa can read.
    Parse,
    /// A composite (accented, referenced) glyph; only simple glyphs are read.
    UnsupportedComposite,
    /// A cubic (`curve4`) outline; only TrueType quadratics are supported.
    UnsupportedCubic,
    /// The hinted command stream did not line up with the glyph's points.
    MalformedOutline,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse => write!(f, "not a readable font"),
            Self::UnsupportedComposite => write!(f, "composite glyphs are not supported"),
            Self::UnsupportedCubic => write!(f, "cubic outlines are not supported"),
            Self::MalformedOutline => write!(f, "hinted outline did not match the glyph"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bundled font lays out every printable ASCII character: each one
    /// but the space draws geometry, inside one line of `size`, and advances.
    #[test]
    fn bundled_font_renders_printable_ascii() {
        let font = Font::new(OCR_A.to_vec()).unwrap();
        let text: String = (b'!'..=b'~').map(char::from).collect();
        let glyphs = font.text(&text, 10.0).unwrap();
        assert_eq!(glyphs.len(), text.len());
        for (glyph, character) in glyphs.iter().zip(text.chars()) {
            assert!(!glyph.polygons.is_empty(), "{character:?} draws nothing");
            assert!(glyph.advance > 0.0, "{character:?} does not advance");
            for point in glyph.polygons.iter().flatten() {
                assert!(
                    point[1].is_finite() && point[1].abs() < 10.0,
                    "{character:?}"
                );
            }
        }
    }
}
