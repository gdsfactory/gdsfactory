//! Headless rasterization of a [`Scene`] to PNG.
//!
//! Pure Rust with no GPUI dependency: this is what `gdsfactory.plot` uses native and
//! under Pyodide. The painter follows the viewer's semantics (the
//! `LayerViews` look, the theme background, solid/patterned/transparent fills,
//! 1px outlines, `Path` strokes); the interactive overlays (grid, ports, text,
//! ruler) are the viewer's, not this crate's. It draws the flat layout only:
//! the extruded 3D view is not part of this crate. [`raster`]
//! exposes the drawing primitives so another painter can share them.

use std::cmp::Reverse;

use gdsf_scene::scene::{Scene, Shape, ShapeKind, Stipple};
use gdsf_scene::stipple;
use gdsf_types::tech::{LayerStack, LayerViews};
use gdsf_types::LayerKey;
use raster::{fill_path, polygon_path, stroke_path};
use serde::Deserialize;
use tiny_skia::{PathBuilder, Pixmap};

/// The raster size gdsfactory's `Component.plot` defaults to.
pub const DEFAULT_WIDTH: u32 = 800;
/// The raster size gdsfactory's `Component.plot` defaults to.
pub const DEFAULT_HEIGHT: u32 = 600;
/// Padding around a fitted 2D layout, in screen pixels.
pub const DEFAULT_MARGIN: f64 = 24.0;

/// A light or dark canvas, matching the viewer's palette.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    /// Dark canvas, light marks.
    #[default]
    Dark,
    /// Light canvas, dark marks.
    Light,
}

impl Theme {
    /// The canvas colour.
    #[must_use]
    pub const fn background(self) -> [u8; 4] {
        match self {
            Theme::Dark => [0x10, 0x10, 0x14, 255],
            Theme::Light => [0xf4, 0xf4, 0xf6, 255],
        }
    }
}

/// What to render and how.
///
/// Deserialized from the JSON `gdsfactory.plot` passes; `layer_views` is the
/// JSON document itself, applied to the scene before it is drawn.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Options {
    /// Raster width in pixels.
    pub width: u32,
    /// Raster height in pixels.
    pub height: u32,
    /// Screen pixels per micrometre; `None` fits the layout.
    pub pixel_size: Option<f64>,
    /// Padding around a fitted layout, in screen pixels.
    pub margin: f64,
    /// The canvas palette.
    pub theme: Theme,
    /// An explicit canvas colour, overriding `theme`.
    pub background: Option<[u8; 4]>,
    /// Hierarchy depth to draw; `None` draws every level.
    pub depth: Option<usize>,
    /// A gdsfactory `LayerViews` JSON document, applied before drawing.
    pub layer_views: Option<String>,
    /// A gdsfactory `LayerStack` JSON document, applied before drawing for
    /// deterministic `mesh_order` layer draw priority.
    pub layer_stack: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            pixel_size: None,
            margin: DEFAULT_MARGIN,
            theme: Theme::Dark,
            background: None,
            depth: None,
            layer_views: None,
            layer_stack: None,
        }
    }
}

impl Options {
    /// Applies the `layer_views` and `layer_stack` documents, if any.
    ///
    /// # Errors
    ///
    /// Returns a message if either document cannot be parsed.
    pub fn apply(&self, scene: &mut Scene) -> Result<(), String> {
        if let Some(text) = &self.layer_stack {
            let stack =
                LayerStack::from_json(text).map_err(|error| format!("layer stack: {error}"))?;
            scene.set_layer_stack(stack);
        }
        if let Some(text) = &self.layer_views {
            let views =
                LayerViews::from_json(text).map_err(|error| format!("layer views: {error}"))?;
            scene.apply_layer_views(&views);
        }
        Ok(())
    }
}

/// Renders `scene` to PNG bytes.
///
/// # Errors
///
/// Returns a message if the raster cannot be allocated or encoded.
pub fn render(scene: &Scene, options: &Options) -> Result<Vec<u8>, String> {
    let width = options.width.max(1);
    let height = options.height.max(1);
    let background = options
        .background
        .unwrap_or_else(|| options.theme.background());
    let mut pixmap = raster::canvas(width, height, background)?;
    let shapes = scene.shapes(options.depth);
    paint_2d(&mut pixmap, scene, &shapes, options);
    raster::encode_png(&pixmap)
}

/// Screen pixels per world unit, and the world point at the raster centre.
fn fit(scene: &Scene, options: &Options) -> ([f64; 2], f64) {
    let [xmin, ymin, xmax, ymax] = scene.bounds();
    let center = [(xmin + xmax) / 2.0, (ymin + ymax) / 2.0];
    let scale = if let Some(pixel_size) = options.pixel_size {
        // The scene is in database units; `pixel_size` is per micrometre.
        pixel_size * scene.db_in_user()
    } else {
        let width = f64::from(options.width) - 2.0 * options.margin;
        let height = f64::from(options.height) - 2.0 * options.margin;
        let dx = (xmax - xmin).max(f64::MIN_POSITIVE);
        let dy = (ymax - ymin).max(f64::MIN_POSITIVE);
        (width / dx).min(height / dy).max(f64::MIN_POSITIVE)
    };
    (center, scale)
}

/// Minimum `mesh_order` declared for `key` in `stack`, if any.
///
/// Lower `mesh_order` has higher draw priority (paints on top).
fn mesh_order_of(stack: &LayerStack, key: LayerKey) -> Option<i32> {
    stack
        .levels()
        .filter(|(_, level)| level.output_key() == Some(key))
        .map(|(_, level)| level.mesh_order)
        .min()
}

/// Deterministic painter's-algorithm sort key for a layer:
/// 1. `mesh_order` descending (higher `mesh_order` paints underneath, lower on top;
///    layers absent from `stack` paint after stacked layers),
/// 2. GDS layer number ascending,
/// 3. GDS datatype/purpose number ascending.
fn layer_draw_key(stack: &LayerStack, key: LayerKey) -> (bool, Reverse<i32>, i16, i16) {
    match mesh_order_of(stack, key) {
        Some(order) => (false, Reverse(order), key.layer, key.datatype),
        None => (true, Reverse(0), key.layer, key.datatype),
    }
}

fn paint_2d(pixmap: &mut Pixmap, scene: &Scene, shapes: &[Shape], options: &Options) {
    let (center, scale) = fit(scene, options);
    let (width, height) = (f64::from(options.width), f64::from(options.height));
    let to_screen = |point: [f64; 2]| {
        [
            (width / 2.0 + (point[0] - center[0]) * scale) as f32,
            (height / 2.0 - (point[1] - center[1]) * scale) as f32,
        ]
    };
    let layers = scene.layers();
    let stack = scene.layer_stack();
    let mut order: Vec<usize> = (0..shapes.len()).collect();
    order.sort_by_key(|&index| layer_draw_key(stack, shapes[index].layer));
    for index in order {
        let shape = &shapes[index];
        let Some(layer) = layers.iter().find(|layer| layer.key == shape.layer) else {
            continue;
        };
        if !layer.visible() {
            continue;
        }
        let fill = layer.fill();
        let frame = layer.frame();
        match &shape.kind {
            ShapeKind::Boundary | ShapeKind::Box => {
                let screen: Vec<[f32; 2]> = shape.points.iter().map(|p| to_screen(*p)).collect();
                let holes: Vec<Vec<_>> = shape
                    .holes
                    .iter()
                    .map(|h| h.iter().map(|p| to_screen(*p)).collect())
                    .collect();
                let Some(path) = raster::compound_path(&screen, &holes) else {
                    continue;
                };
                if !layer.transparent() {
                    if layer.stipple() == Stipple::Solid {
                        fill_path(pixmap, &path, [fill.0, fill.1, fill.2, 255]);
                    } else {
                        paint_stipple(pixmap, &screen, &holes, layer.stipple(), fill);
                    }
                }
                stroke_path(pixmap, &path, [frame.0, frame.1, frame.2, 255], 1.0);
            }
            ShapeKind::Coverage => {
                let screen: Vec<_> = shape.points.iter().map(|p| to_screen(*p)).collect();
                if let Some(path) = polygon_path(&screen) {
                    fill_path(pixmap, &path, [frame.0, frame.1, frame.2, 255]);
                }
            }
            ShapeKind::Path { width } => {
                let screen: Vec<[f32; 2]> = shape.points.iter().map(|p| to_screen(*p)).collect();
                if screen.len() < 2 {
                    continue;
                }
                let width = (width * scale).max(1.0) as f32;
                let mut builder = PathBuilder::new();
                builder.move_to(screen[0][0], screen[0][1]);
                for point in &screen[1..] {
                    builder.line_to(point[0], point[1]);
                }
                if let Some(path) = builder.finish() {
                    stroke_path(pixmap, &path, [frame.0, frame.1, frame.2, 255], width);
                }
            }
            // Text and nodes are retained in the model but not drawn here.
            ShapeKind::Text { .. } | ShapeKind::Node => {}
        }
    }
}

fn paint_stipple(
    pixmap: &mut Pixmap,
    screen: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    pattern: Stipple,
    fill: gdsf_scene::Rgb,
) {
    let segments = stipple::segments_with_holes(pattern, screen, holes);
    if segments.is_empty() {
        return;
    }
    let mut builder = PathBuilder::new();
    for segment in segments {
        builder.move_to(segment[0][0], segment[0][1]);
        builder.line_to(segment[1][0], segment[1][1]);
    }
    let Some(path) = builder.finish() else {
        return;
    };
    stroke_path(pixmap, &path, [fill.0, fill.1, fill.2, 255], 1.4);
}

/// The drawing primitives the painter uses, public so another painter (a 3D
/// view) draws with exactly the same pixels.
pub mod raster {
    use tiny_skia::{
        Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Shader, Stroke, Transform,
    };

    /// A `width`×`height` raster filled with `background` (RGBA).
    ///
    /// # Errors
    ///
    /// Returns a message if the raster cannot be allocated.
    pub fn canvas(width: u32, height: u32, background: [u8; 4]) -> Result<Pixmap, String> {
        let mut pixmap = Pixmap::new(width, height)
            .ok_or_else(|| format!("cannot allocate a {width}×{height} raster"))?;
        pixmap.fill(color(
            background[0],
            background[1],
            background[2],
            background[3],
        ));
        Ok(pixmap)
    }

    /// A closed polygon path through `points`, or `None` for fewer than three.
    pub fn polygon_path(points: &[[f32; 2]]) -> Option<tiny_skia::Path> {
        compound_path(points, &[])
    }
    pub fn compound_path(points: &[[f32; 2]], holes: &[Vec<[f32; 2]>]) -> Option<tiny_skia::Path> {
        let mut builder = PathBuilder::new();
        for points in std::iter::once(points).chain(holes.iter().map(Vec::as_slice)) {
            if points.len() < 3 {
                return None;
            }
            builder.move_to(points[0][0], points[0][1]);
            for point in &points[1..] {
                builder.line_to(point[0], point[1]);
            }
            builder.close();
        }
        builder.finish()
    }

    /// A `tiny_skia` colour from RGBA bytes.
    pub fn color(r: u8, g: u8, b: u8, a: u8) -> Color {
        Color::from_rgba8(r, g, b, a)
    }

    fn paint(solid: [u8; 4]) -> Paint<'static> {
        Paint {
            shader: Shader::SolidColor(color(solid[0], solid[1], solid[2], solid[3])),
            anti_alias: true,
            ..Default::default()
        }
    }

    /// Fills `path` with a solid, anti-aliased colour (non-zero winding).
    pub fn fill_path(pixmap: &mut Pixmap, path: &tiny_skia::Path, solid: [u8; 4]) {
        pixmap.fill_path(
            path,
            &paint(solid),
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    /// Strokes `path` with a round-capped, round-joined solid line.
    pub fn stroke_path(pixmap: &mut Pixmap, path: &tiny_skia::Path, solid: [u8; 4], width: f32) {
        let stroke = Stroke {
            width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        pixmap.stroke_path(path, &paint(solid), &stroke, Transform::identity(), None);
    }

    /// Encodes `pixmap` as an RGBA PNG.
    ///
    /// # Errors
    ///
    /// Returns the encoder's message if encoding fails.
    pub fn encode_png(pixmap: &Pixmap) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, pixmap.width(), pixmap.height());
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
            writer
                .write_image_data(pixmap.data())
                .map_err(|error| error.to_string())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Scene {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../vendor/gdsfactory-test-data/gds/resistance_meander.gds"
        );
        gdsf_scene::load(path).expect("load the sample layout")
    }

    fn png_size(png: &[u8]) -> (u32, u32) {
        let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
        (width, height)
    }

    #[test]
    fn renders_a_flat_png() {
        let scene = sample();
        let png = render(&scene, &Options::default()).expect("render");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(png_size(&png), (800, 600));
    }

    #[test]
    fn draws_something_other_than_the_background() {
        let scene = sample();
        let png = render(&scene, &Options::default()).expect("render");
        // The dark theme background is #101014; a drawn layout leaves other bytes.
        assert!(
            !png.windows(4)
                .all(|window| window == [0x10, 0x10, 0x14, 0xff]),
            "the picture is all background"
        );
    }

    #[test]
    fn draw_order_sorts_by_mesh_order_then_layer_and_datatype() {
        let stack = LayerStack::from_json(
            r#"{
                "layers": {
                    "viac":   {"layer": [40, 0], "zmin": 0.2, "thickness": 0.5, "mesh_order": 1},
                    "metal1": {"layer": [41, 0], "zmin": 0.7, "thickness": 0.5, "mesh_order": 2},
                    "core":   {"layer": [1, 0],  "zmin": 0.0, "thickness": 0.2, "mesh_order": 2},
                    "doping": {"layer": [20, 0], "zmin": 0.0, "thickness": 0.2, "mesh_order": 3}
                }
            }"#,
        )
        .expect("parse stack");

        let mut keys = vec![
            LayerKey::new(40, 0),
            LayerKey::new(99, 2),
            LayerKey::new(41, 0),
            LayerKey::new(1, 0),
            LayerKey::new(99, 1),
            LayerKey::new(20, 0),
        ];
        keys.sort_by_key(|&k| layer_draw_key(&stack, k));
        assert_eq!(
            keys,
            vec![
                LayerKey::new(20, 0), // mesh_order 3 (bottom)
                LayerKey::new(1, 0),  // mesh_order 2, layer 1
                LayerKey::new(41, 0), // mesh_order 2, layer 41
                LayerKey::new(40, 0), // mesh_order 1 (on top of metal1)
                LayerKey::new(99, 1), // unstacked, datatype 1
                LayerKey::new(99, 2), // unstacked, datatype 2
            ]
        );
    }

    #[test]
    fn overlapping_layers_paint_deterministically_by_mesh_order() {
        use gdsf_types::{Bbox, Boundary, Cell, CellId, Element, Library, Units};

        let make_boundary = |layer: i16| {
            Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer,
                datatype: 0,
                geometry: vec![0, 0, 1000, 0, 1000, 1000, 0, 1000, 0, 0].into(),
                props: Vec::new(),
            })
        };
        let make_lib = |layers: [i16; 2]| {
            let cell = Cell {
                id: CellId::new(0),
                name: "top".to_owned(),
                timestamps: [0; 12],
                elements: layers.into_iter().map(make_boundary).collect(),
                ports: Vec::new(),
                bbox: Bbox::EMPTY,
                info: Default::default(),
            };
            Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), vec![cell])
                .expect("library")
        };

        let lib_ab = make_lib([40, 41]);
        let lib_ba = make_lib([41, 40]);

        let opts = Options {
            width: 64,
            height: 64,
            layer_views: Some(
                r##"{
                    "layer_views": {
                        "viac":   {"layer": [40, 0], "fill_color": "#0000ff", "frame_color": "#0000ff"},
                        "metal1": {"layer": [41, 0], "fill_color": "#ff0000", "frame_color": "#ff0000"}
                    }
                }"##
                .to_owned(),
            ),
            layer_stack: Some(
                r#"{
                    "layers": {
                        "viac":   {"layer": [40, 0], "zmin": 0.2, "thickness": 0.5, "mesh_order": 1},
                        "metal1": {"layer": [41, 0], "zmin": 0.7, "thickness": 0.5, "mesh_order": 2}
                    }
                }"#
                .to_owned(),
            ),
            ..Options::default()
        };

        let mut scene_ab = gdsf_scene::flatten(&lib_ab, "ab".to_owned());
        opts.apply(&mut scene_ab).expect("apply ab");
        let png_ab = render(&scene_ab, &opts).expect("render ab");

        let mut scene_ba = gdsf_scene::flatten(&lib_ba, "ba".to_owned());
        opts.apply(&mut scene_ba).expect("apply ba");
        let png_ba = render(&scene_ba, &opts).expect("render ba");

        // Record order in the GDS must not affect the rendered pixels.
        assert_eq!(png_ab, png_ba);

        // Center pixel must be blue (`40/0`, mesh_order=1) painted on top of red (`41/0`, mesh_order=2).
        let decoder = png::Decoder::new(std::io::Cursor::new(png_ab.as_slice()));
        let mut reader = decoder.read_info().expect("decode png");
        let mut buf = vec![0; reader.output_buffer_size().expect("buffer size")];
        reader.next_frame(&mut buf).expect("frame");
        let mid = (32 * 64 + 32) * 4;
        assert_eq!(&buf[mid..mid + 4], &[0, 0, 255, 255]);
    }
}
