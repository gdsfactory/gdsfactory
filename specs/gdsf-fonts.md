# `gdsf-fonts` crate

Path: `crates/gdsf-fonts`. A UI-free library (`gdsf_fonts`).

Text as geometry, in pure Rust.
It reproduces gdsfactory's `text_freetype` pipeline on a TrueType font: it hints the glyph the way FreeType does, decomposes
the outline the way gdsfactory does, and flattens the curves the way matplotlib
does, so the polygons are identical. It renders nothing itself and holds no
geometry, layers or store — the caller (`gdsf-sdk`) turns polygons into cells
and cuts holes. This exists because a demo cell may use only `gdsfactory` and `numpy`,
and the web build runs under Pyodide, which ships neither `freetype-py` nor
matplotlib.

## Dependencies

- `skrifa` (over `read-fonts`, re-exported as `skrifa::raw`) — font parsing and
  FreeType-compatible **embedded** hinting. Nothing else; no gdsfactory10 crate, no
  `freetype-py`, no matplotlib.

## Font

- `Font::new(data)` reads a font from its bytes and rejects anything skrifa
  cannot parse.
- `Font::text(text, size) -> Vec<Glyph>` lays a string out:
  - glyphs are hinted at **32 ppem**, FreeType's `set_char_size(32 * 64)`;
  - outlines are taken in 26.6 units and scaled by `size / ascender`, where
    `ascender` is FreeType's `FT_Size_Metrics.ascender` — the `hhea` ascent
    scaled to 32 ppem and rounded **up** to a whole pixel, not the `head`/`OS/2`
    ascent (gdsfactory divides by it, so it must match);
  - lines split on `\n`, each line `size` below the last, characters advanced
    by the hinted advance.
- `Glyph { polygons, advance, line }` — one character's closed, flattened
  polygons (scaled and positioned within the string, in microns), its advance,
  and the line it is on. Spaces advance but carry no geometry.
- `Justify` (`Left`/`Center`/`Right`), `Point`, `Error` (`Parse`,
  `UnsupportedComposite`, `UnsupportedCubic`, `MalformedOutline`).

## Bundled font

`OCR_A` is the default `text_freetype` font, `assets/OCRA.ttf`, embedded with
`include_bytes!` so the demo and the web build need no font on disk. It is John
Sauter's public-domain OCR-A (2004, a trace of the ANSI X3.17-1977 design), not
gdsfactory's default `OCR-A.ttf`, which is Monotype's and may not be
redistributed. `assets/OCRA-LICENSE.txt` records its licence, provenance and
the one change made to it: the upstream file's `hhea` ascender and descender
are 0, so they are set to the font's OS/2 Windows metrics (1048 and -202 on a
1000-unit em). The font carries no hinting instructions, so its glyphs are the
scaled outlines.

Because the font differs, the default `text_freetype` geometry differs from
gdsfactory's (`divergences.toml`, reason "licensing"). Passing gdsfactory's
own font file as `font` renders gdsfactory's geometry up to sliver
differences. At the same `size`, the bundled font's capitals are about 5%
shorter than Monotype's (cap height 0.68 versus 0.72 of `size`) and its advance
about 3% wider (0.68 versus 0.66 of `size`).

## Outline and flattening

The hosted (hinted) outline is reconstructed as FreeType's raw on/off-curve
points: `read-fonts` gives the glyph's on-curve flags, and skrifa's decomposed
path gives the hinted coordinates (skrifa's implied on-curve midpoints are
dropped and recomputed). The points are then decomposed as gdsfactory's
`_get_glyph` does (splitting at on-curve points and inserting `(A + B) / 2`
midpoints) and flattened by a port of agg's `curve3_div` at
`approximation_scale = 1.0`, `angle_tolerance = 0.0` — the settings
`matplotlib.path.Path.to_polygons` uses — so the flattened vertices match
matplotlib's exactly.

## Not implemented

- Cubic (`curve4`) outlines: only TrueType quadratics are flattened, and a cubic
  outline is an `UnsupportedCubic` error. `OCRA.ttf` is `glyf`/quadratic.
- Composite glyphs (accented or referenced): `UnsupportedComposite`. `OCRA.ttf`
  has no composite glyphs.
- A character the font lacks yields no geometry rather than a `.notdef` box.
- `justify` is not applied here: the caller aligns each line after quantizing
  to database units (the SDK's `text_freetype` does), because that is the order
  gdsfactory applies it in.

## Example

```sh
cargo run -p gdsf-fonts --example render -- crates/gdsf-fonts/assets/OCRA.ttf a 10
```

prints the flattened polygons of `text` for comparison with gdsfactory.

## Tests

Unit tests cover the flattening: the first quadratic of Monotype OCR-A's `a`
against the `matplotlib` reference, and polygon closing. A test renders every
printable ASCII character with the bundled font and checks each one draws
geometry and advances. The render example was checked against gdsfactory's
`_get_glyph` for `a A g 8 W % 0 ? -`, bit-for-bit, on Monotype's font.
