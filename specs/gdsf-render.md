# `gdsf-render` crate

Path: `crates/gdsf-render`. Library (`gdsf_render`).

Headless rasterization of a `gdsf_scene::Scene` to PNG — the engine behind
`gf.plot`.
Pure Rust with no GPUI dependency, so it builds for `wasm32-unknown-emscripten`
and is linked into the Python extension. It draws the flat layout only; the
extruded 3D view is not part of this crate. A compound path paints an
exterior and its openings together. Strokes follow each contour separately;
no artificial bridge is outlined or included in the stipple.

## API

- `Options` (serde `Deserialize`, `Default`) — `width`/`height` (800×600),
  `pixel_size` (screen pixels per micrometre; `None` fits), `margin` (24),
  `theme` (`dark`/`light`), `background`, `depth`, `layer_views` (a JSON
  document), `layer_stack` (a JSON document for deterministic `mesh_order` draw
  priority). `Options::apply(&mut Scene)` parses and applies both documents
  before drawing.
- `render(scene, options) -> Result<Vec<u8>, String>` — the pixels.
- `Theme` — the canvas palette, matching the viewer's (`#101014` dark,
  `#f4f4f6` light).
- `raster` — the drawing primitives the painter uses, public so another painter
  shares its pixels: `canvas(width, height, background)`, `polygon_path`,
  `fill_path` (non-zero winding, anti-aliased), `stroke_path` (round caps and
  joins), `color` and `encode_png`.

## Painting

Shapes are sorted deterministically before painting so GDS file record order
never changes overlapping pixels: first by `LayerStack` `mesh_order`
descending (higher `mesh_order` paints underneath, lower on top; layers absent
from the stack paint last), then by GDS layer number ascending, then by
datatype (purpose) number ascending.

Follows a layout viewer's painting semantics: the
layout is fitted (or drawn at `pixel_size`), GDSII's y-up is flipped to screen
y-down, and each visible layer draws through its `LayerView` look — a solid
layer is a flat fill, a patterned layer's stipple **is** its fill (the marks
drawn in the fill colour, background between them), a `transparent` layer is
outline only, and every shape is outlined in the frame colour. `Path` shapes
are stroked polylines. `Text` and `Node` are not drawn. The interactive
overlays — grid, ports, ruler, selection — are the viewer's, not this crate's.

## PNG

`render` encodes RGBA8 with the `png` crate. The canvas is filled opaque first,
so the pixmap is opaque and the premultiplied-alpha detail of `tiny-skia` does
not reach the file.

## Dependencies

- `gdsf-scene` — the `Scene` and the stipple.
- `gdsf-types` — `LayerViews`.
- `tiny-skia` — the rasterizer; `png` — the encoder; `serde`/`serde_json` —
  `Options`.

## Example

```sh
cargo run -p gdsf-render --example render -- layout.gds out.png
```
