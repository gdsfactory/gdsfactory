//! Loading a GDSII file and retaining its hierarchy as drawable shapes.
//!
//! The viewer walks the reference hierarchy (single and array references),
//! composing [`Transform`]s so every shape is expressed in one world
//! coordinate system in database units. Unlike a plain flattening, the result
//! keeps each shape's layer, element kind and hierarchy depth, and the library
//! and root cells are retained, so layers, depth and provenance stay available
//! to the view.
//!

use gdsf_types::tech::LayerStack;
use gdsf_types::tech::{Hatch, LayerView, LayerViews};
pub use gdsf_types::LayerKey;
use gdsf_types::{self, CellId, Element, Library, Transform};

/// The default layer thickness, in µm, when no layer stack is supplied.
pub const DEFAULT_THICKNESS_UM: f64 = 0.2;

/// Database units per micron in a typical GDS file (`db_in_user == 1e-3`).
pub const DEFAULT_DB_IN_USER: f64 = 1e-3;

/// A fill pattern for a layer, drawn as holes in the flat fill so the
/// background shows through. The vocabulary is ours; it is not KLayout's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stipple {
    /// A flat fill, no pattern.
    Solid,
    /// No fill (outline only).
    Clear,
    /// A sparse grid of dots.
    Dots,
    /// A fine grid of lines.
    Grid,
    /// A single family of diagonals.
    Diagonal,
    /// Diagonals in both directions.
    Diagonals,
    /// A grid crossed by diagonals.
    CrossHatch,
    /// A very sparse spray of dots.
    Spray,
}

impl Stipple {
    /// Every pattern, in a stable order (the layer panel's picker).
    pub const ALL: [Stipple; 8] = [
        Stipple::Solid,
        Stipple::Clear,
        Stipple::Dots,
        Stipple::Grid,
        Stipple::Diagonal,
        Stipple::Diagonals,
        Stipple::CrossHatch,
        Stipple::Spray,
    ];

    /// A short human name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Stipple::Solid => "solid",
            Stipple::Clear => "clear",
            Stipple::Dots => "dots",
            Stipple::Grid => "grid",
            Stipple::Diagonal => "diagonal",
            Stipple::Diagonals => "diagonals",
            Stipple::CrossHatch => "cross-hatch",
            Stipple::Spray => "spray",
        }
    }

    /// The pattern with the given name, if any (for a layer-properties file).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Stipple::ALL
            .into_iter()
            .find(|stipple| stipple.name() == name)
    }

    /// The closest pattern for a gdsfactory/KLayout hatch name.
    #[must_use]
    pub fn from_hatch(hatch: Hatch) -> Self {
        match hatch {
            Hatch::Solid => Stipple::Solid,
            Hatch::Clear | Hatch::Hollow => Stipple::Clear,
            Hatch::Dotted | Hatch::LightlyDotted | Hatch::StronglyDotted => Stipple::Dots,
            Hatch::CoarselyDotted => Stipple::Spray,
            Hatch::LeftHatched
            | Hatch::LightlyLeftHatched
            | Hatch::StronglyLeftHatched
            | Hatch::LeftHatchedDense
            | Hatch::StronglyLeftHatchedDense => Stipple::Diagonal,
            Hatch::RightHatched
            | Hatch::LightlyRightHatched
            | Hatch::StronglyRightHatched
            | Hatch::RightHatchedDense
            | Hatch::StronglyRightHatchedDense => Stipple::Diagonal,
            Hatch::CrossHatched | Hatch::LightlyCrossHatched | Hatch::StronglyCrossHatched => {
                Stipple::CrossHatch
            }
        }
    }

    /// The default pattern for a layer, stable in its key: chosen from the same
    /// 8-slot palette as the colour, so differently-coloured layers get
    /// different patterns and about half stay solid.
    #[must_use]
    pub fn for_key(key: LayerKey) -> Self {
        const PATTERNS: [Stipple; 6] = [
            Stipple::Dots,
            Stipple::Grid,
            Stipple::Diagonal,
            Stipple::Diagonals,
            Stipple::CrossHatch,
            Stipple::Spray,
        ];
        let index = palette_index(key);
        if index.is_multiple_of(3) {
            Stipple::Solid
        } else {
            PATTERNS[(index - 1) % PATTERNS.len()]
        }
    }
}

/// A small RGB colour, stored in the scene so it is renderer-agnostic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rgb(pub u8, pub u8, pub u8);

/// A layer: one `(layer, datatype)` and its gdsfactory `LayerView`, if the
/// project's layer properties name it.
#[derive(Clone, PartialEq, Debug)]
pub struct Layer {
    /// The `(layer, datatype)` key.
    pub key: LayerKey,
    /// A display name, if the source names the layer.
    pub name: Option<String>,
    /// The gdsfactory `LayerView`.
    pub view: LayerView,
}

impl Layer {
    /// The layer's name, or a synthetic `L<layer>/<datatype>`.
    #[must_use]
    pub fn display_name(&self) -> String {
        let name = self.name.clone().or_else(|| self.name());
        if self.view.layer_in_name {
            if let Some(name) = name.as_deref() {
                return format!("{name} {}/{}", self.key.layer, self.key.datatype);
            }
        }
        name.unwrap_or_else(|| format!("L{}/{}", self.key.layer, self.key.datatype))
    }

    /// The view's own name, when it has one.
    #[must_use]
    pub fn name(&self) -> Option<String> {
        self.view
            .extra
            .get("name")
            .and_then(|value| value.as_str())
            .map(str::to_owned)
    }

    /// The fill colour: the view's, else the layer's hashed default.
    #[must_use]
    pub fn fill(&self) -> Rgb {
        self.view
            .fill_rgb()
            .map_or_else(|| color_for_key(self.key), into_rgb)
    }

    /// The frame colour: the view's, else the fill.
    #[must_use]
    pub fn frame(&self) -> Rgb {
        self.view.frame_rgb().map_or_else(|| self.fill(), into_rgb)
    }

    /// The fill pattern: the view's hatch, else the layer's hashed default.
    #[must_use]
    pub fn stipple(&self) -> Stipple {
        self.view
            .hatch()
            .map_or_else(|| Stipple::for_key(self.key), Stipple::from_hatch)
    }

    /// Whether the layer is drawn.
    #[must_use]
    pub fn visible(&self) -> bool {
        self.view.visible
    }

    /// Whether the fill is transparent (outline only).
    #[must_use]
    pub fn transparent(&self) -> bool {
        self.view.transparent
    }
}

/// A colour as the scene's [`Rgb`].
fn into_rgb(color: [u8; 3]) -> Rgb {
    Rgb(color[0], color[1], color[2])
}

/// What a [`Shape`] is.
#[derive(Clone, PartialEq, Debug)]
pub enum ShapeKind {
    /// A filled polygon.
    Boundary,
    /// A wire-like polyline with a width in database units.
    Path {
        /// Width in database units.
        width: f64,
    },
    /// A filled rectangle (five corners).
    Box,
    /// Display-only coverage of a dense repeated cell; never exact geometry.
    Coverage,
    /// A text annotation; its single point is the anchor.
    Text {
        /// The string.
        text: String,
    },
    /// An electrical node; carries points but no drawn geometry.
    Node,
}

/// One drawable shape in world (database-unit) coordinates, with its origin.
#[derive(Clone, Debug)]
pub struct Shape {
    /// The layer it belongs to.
    pub layer: LayerKey,
    /// What it is.
    pub kind: ShapeKind,
    /// World vertices (a polygon, a polyline, a box's corners, or one anchor).
    pub points: Vec<[f64; 2]>,
    /// Interior contours of a filled shape in the same frame as its exterior.
    pub holes: Vec<Vec<[f64; 2]>>,
    /// World bounds `[min_x, min_y, max_x, max_y]`, for viewport culling.
    pub bounds: [f64; 4],
    /// Hierarchy depth: `0` for the root cell's own geometry.
    pub depth: usize,
}

/// How a port sits and whether it is connected.
#[derive(Clone, Debug)]
pub struct ScenePort {
    /// The port's name.
    pub name: String,
    /// Position in database units.
    pub position: [f64; 2],
    /// Outward direction in degrees counter-clockwise.
    pub angle: f64,
    /// Physical width in world database units, when the profile is known.
    pub width: Option<f64>,
    /// The port core layer, when its profile is known.
    pub layer: Option<LayerKey>,
    /// On a root cell (top-level) or on a placed instance.
    pub top_level: bool,
    /// Whether it is connected to another port (geometrically).
    ///
    pub dangling: bool,
    /// The placement it sits on; two ports of one placement never connect.
    pub instance: u32,
    /// Hierarchy depth of the placement it sits on.
    pub depth: usize,
}

/// A loaded layout: the retained library and roots, the layers present, the
/// world bounds, and a display name.
pub struct Scene {
    library: Library,
    roots: Vec<CellId>,
    name: String,
    /// World bounds `[min_x, min_y, max_x, max_y]` in database units.
    bounds: [f64; 4],
    /// Layers present, sorted by key.
    layers: Vec<Layer>,
    /// Cell ports materialised over the hierarchy.
    ports: Vec<ScenePort>,
    /// The layer stack that gives the 3D view its `zmin`/`thickness`.
    ///
    stack: LayerStack,
    /// The deepest hierarchy level present.
    max_depth: usize,
    /// The file this scene was loaded from, when it came from a file.
    source: Option<String>,
    /// The cell drawn in place of the original roots, when the user has
    /// opened one.
    ///
    shown: Option<CellId>,
}

/// Depth cap guarding against reference cycles in malformed files.
const MAX_DEPTH: usize = 64;

/// Reads and ingests a `.gds` or `.oas` file, then flattens it.
///
/// # Errors
///
/// Returns a human-readable message if the file cannot be read or parsed.
pub fn load(path: &str) -> Result<Scene, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("reading {path}: {error} (is the test data checked out?)"))?;
    let mut library = if bytes.starts_with(gdsf_types::oasis::MAGIC) {
        gdsf_types::from_oasis(&bytes).map_err(|error| format!("ingesting {path}: {error}"))?
    } else {
        gdsf_types::ingest(&bytes).map_err(|error| format!("ingesting {path}: {error}"))?
    };
    // A file walk can contain a retraced bridge. Resolve it before any
    // outline, hit test or stipple sees the artificial edge.
    for cell in library.cells_mut() {
        gdsf_types::boolean::resolve_import(cell)?;
    }
    let mut scene = flatten(&library, path.to_owned());
    scene.source = Some(path.to_owned());
    Ok(scene)
}

/// Flattens every top cell into a [`Scene`].
#[must_use]
pub fn flatten(library: &Library, name: String) -> Scene {
    let tops: Vec<CellId> = if library.tops().is_empty() {
        library.cells().iter().map(|cell| cell.id).collect()
    } else {
        library.tops().to_vec()
    };
    flatten_roots(library, &tops, name)
}

/// Flattens the given root cells — and everything they reference — into a
/// [`Scene`]. Used to draw one realization from the store.
#[must_use]
pub fn flatten_roots(library: &Library, roots: &[CellId], name: String) -> Scene {
    let library = library.clone();
    let mut ports = Vec::new();
    let shapes = walk(&library, roots, None, &mut ports);
    mark_dangling(&mut ports, port_tolerance(&library));
    let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for shape in &shapes {
        for point in &shape.points {
            include(&mut bounds, *point);
        }
    }
    if shapes.is_empty() {
        bounds = [0.0, 0.0, 1.0, 1.0];
    }
    let layers = layers_present(&shapes);
    let max_depth = shapes.iter().map(|shape| shape.depth).max().unwrap_or(0);
    let stack = LayerStack::default_for(
        layers
            .iter()
            .map(|layer| (layer.key.layer, layer.key.datatype)),
        DEFAULT_THICKNESS_UM,
    );
    Scene {
        library,
        roots: roots.to_vec(),
        name,
        bounds,
        layers,
        ports,
        stack,
        max_depth,
        source: None,
        shown: None,
    }
}

impl Scene {
    /// The display name (usually the file path, or a cell name).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// World bounds `[min_x, min_y, max_x, max_y]` in database units.
    #[must_use]
    pub fn bounds(&self) -> [f64; 4] {
        self.bounds
    }

    /// The retained library.
    #[must_use]
    pub fn library(&self) -> &Library {
        &self.library
    }

    /// The root cells that were flattened.
    #[must_use]
    pub fn roots(&self) -> &[CellId] {
        &self.roots
    }

    /// The file this scene was loaded from, when it came from a file.
    #[must_use]
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    /// The cell/instance tree: each root, then the cells it places, and the
    /// cells those place. Shared by the Cells panel and the `viewer_cells`
    /// query. A row's `name` is the cell a click shows.
    #[must_use]
    pub fn cell_tree(&self) -> Vec<CellRow> {
        let mut out = Vec::new();
        let mut path = Vec::new();
        for &root in &self.roots {
            collect_tree(&self.library, root, 0, None, &mut path, &mut out);
        }
        out
    }

    /// Draws `name` in place of the original roots. The cell's own geometry
    /// is shown, in the cell's coordinates.
    pub fn show_cell(&mut self, name: &str) -> bool {
        let Some(cell) = self.library.cell_by_name(name) else {
            return false;
        };
        self.shown = Some(cell.id);
        true
    }

    /// Draws the original root cells again.
    pub fn show_top(&mut self) {
        self.shown = None;
    }

    /// The cell drawn in place of the roots, when one is open.
    #[must_use]
    pub fn shown_cell(&self) -> Option<&str> {
        self.shown.map(|id| self.library.cell(id).name.as_str())
    }

    /// Bounds of what is drawn: the open cell, or the whole layout.
    #[must_use]
    pub fn view_bounds(&self) -> [f64; 4] {
        let Some(id) = self.shown else {
            return self.bounds;
        };
        let bbox = self.library.cell(id).bbox;
        if !bbox.is_empty() {
            return [
                f64::from(bbox.min[0]),
                f64::from(bbox.min[1]),
                f64::from(bbox.max[0]),
                f64::from(bbox.max[1]),
            ];
        }
        let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for shape in self.shapes(None) {
            for point in &shape.points {
                include(&mut bounds, *point);
            }
        }
        if bounds[0] > bounds[2] {
            self.bounds
        } else {
            bounds
        }
    }

    /// The roots currently drawn.
    fn for_displayed_roots<T>(&self, f: impl FnOnce(&[CellId]) -> T) -> T {
        match self.shown {
            Some(id) => f(std::slice::from_ref(&id)),
            None => f(&self.roots),
        }
    }

    /// The layers present, sorted by `(layer, datatype)`.
    #[must_use]
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The cell ports materialised over the hierarchy.
    #[must_use]
    pub fn ports(&self) -> &[ScenePort] {
        &self.ports
    }

    /// The layer stack (each layer's `zmin` and `thickness`, in µm).
    #[must_use]
    pub fn layer_stack(&self) -> &LayerStack {
        &self.stack
    }

    /// Replaces the layer stack (from a JSON file, say).
    ///
    /// Every level's output key is registered as a `Layer` if the layout did
    /// not already have shapes on it, so a **background** level (the
    /// substrate, say) has a look and can be drawn.
    pub fn set_layer_stack(&mut self, stack: LayerStack) {
        let mut added = false;
        for (_, level) in stack.levels() {
            if let Some(key) = level.output_key() {
                if !self.layers.iter().any(|layer| layer.key == key) {
                    self.layers.push(Layer {
                        key,
                        name: None,
                        view: LayerView {
                            layer: Some([i32::from(key.layer), i32::from(key.datatype)]),
                            ..LayerView::default()
                        },
                    });
                    added = true;
                }
            }
        }
        if added {
            self.layers
                .sort_by_key(|layer| (layer.key.layer, layer.key.datatype));
        }
        self.stack = stack;
    }

    /// The scene's layers as a gdsfactory `LayerViews` document — the current
    /// look, for `viewer_save_layers`.
    #[must_use]
    pub fn layer_views(&self) -> LayerViews {
        let mut views = LayerViews::default();
        for layer in &self.layers {
            let mut view = layer.view.clone();
            view.layer = Some([i32::from(layer.key.layer), i32::from(layer.key.datatype)]);
            let fill = layer.fill();
            view.fill_color = Some(serde_json::Value::String(format!(
                "#{:02x}{:02x}{:02x}",
                fill.0, fill.1, fill.2
            )));
            let frame = layer.frame();
            view.frame_color = Some(serde_json::Value::String(format!(
                "#{:02x}{:02x}{:02x}",
                frame.0, frame.1, frame.2
            )));
            views.set(layer.display_name(), view);
        }
        views
    }

    /// Applies a project's layer views to the scene's layers, by
    /// `(layer, datatype)`. A view's nested `group_members` count too. A layer
    /// inherits its groups' visibility, transparency and missing hatch. A
    /// layer with no matching view keeps its defaults.
    pub fn apply_layer_views(&mut self, views: &LayerViews) {
        let all = effective_views(views);
        for layer in &mut self.layers {
            if let Some((name, view)) = all
                .iter()
                .find(|(_, view)| view.layer_key() == Some(layer.key))
            {
                layer.view = view.clone();
                // The map key is the display name even when the view does not
                // repeat it in an explicit `name` field. Keep source names too.
                layer
                    .view
                    .extra
                    .entry("name".to_owned())
                    .or_insert_with(|| serde_json::json!(name));
                if layer.name.is_none() {
                    layer.name = layer.name();
                }
            }
        }
    }

    /// The layer for a key, if present.
    #[must_use]
    pub fn layer(&self, key: LayerKey) -> Option<&Layer> {
        self.layers.iter().find(|layer| layer.key == key)
    }

    /// Mutable access to the layer for a key.
    pub fn layer_mut(&mut self, key: LayerKey) -> Option<&mut Layer> {
        self.layers.iter_mut().find(|layer| layer.key == key)
    }

    /// The depth of the deepest shape (0 when the scene is empty).
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Database units per micron (from the library's `UNITS`), for the scale
    /// bar and coordinate readout.
    #[must_use]
    pub fn db_in_user(&self) -> f64 {
        let value = self.library.units.db_in_user;
        if value.is_finite() && value > 0.0 {
            value
        } else {
            DEFAULT_DB_IN_USER
        }
    }

    /// Drawable geometry for a viewport, using coarse repeated-cell coverage
    /// when array pitches are too small to distinguish on screen.
    #[must_use]
    pub fn display_shapes(
        &self,
        max_depth: Option<usize>,
        visible: [f64; 4],
        scale: f64,
    ) -> Vec<Shape> {
        let mut out = Vec::new();
        let view = DisplayView { visible, scale };
        self.for_displayed_roots(|roots| {
            for &root in roots {
                collect_display(
                    &self.library,
                    root,
                    Transform::IDENTITY,
                    0,
                    max_depth,
                    &view,
                    &mut Vec::new(),
                    &mut out,
                );
            }
        });
        out
    }

    /// Walks the retained hierarchy, returning every shape in world
    /// coordinates. With `max_depth`, geometry is only emitted down to that
    /// hierarchy depth (`Some(0)` is the root cells' own geometry).
    #[must_use]
    pub fn shapes(&self, max_depth: Option<usize>) -> Vec<Shape> {
        self.for_displayed_roots(|roots| {
            let mut ports = Vec::new();
            walk(&self.library, roots, max_depth, &mut ports)
        })
    }

    /// Ports of what is drawn. The full hierarchy's ports stay cached; an open
    /// cell is walked on its own so its markers are not the parent's.
    #[must_use]
    pub fn displayed_ports(&self) -> Vec<ScenePort> {
        if self.shown.is_none() {
            return self.ports.clone();
        }
        self.for_displayed_roots(|roots| {
            let mut ports = Vec::new();
            let _shapes = walk(&self.library, roots, None, &mut ports);
            ports
        })
    }
}

/// One row of the cell tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellRow {
    /// Indent, in levels from a root.
    pub depth: usize,
    /// The cell a click shows.
    pub name: String,
    /// The row label, with an instance count when the cell is placed more
    /// than once.
    pub text: String,
}

/// Collects the cell tree under `id`. `label` replaces the cell's own name
/// on a row that counts placements. `path` stops a reference cycle.
fn collect_tree(
    library: &Library,
    id: CellId,
    depth: usize,
    label: Option<String>,
    path: &mut Vec<CellId>,
    out: &mut Vec<CellRow>,
) {
    if depth > 16 || path.contains(&id) {
        return;
    }
    let name = library.cell(id).name.clone();
    out.push(CellRow {
        depth,
        name: name.clone(),
        text: label.unwrap_or(name),
    });
    path.push(id);
    let mut seen: Vec<(String, usize)> = Vec::new();
    for element in &library.cell(id).elements {
        let referenced = match element {
            Element::Sref(sref) => sref.sname.clone(),
            Element::Aref(aref) => aref.sname.clone(),
            _ => continue,
        };
        match seen
            .iter_mut()
            .find(|(existing, _)| *existing == referenced)
        {
            Some((_, count)) => *count += 1,
            None => seen.push((referenced, 1)),
        }
    }
    for (name, count) in seen {
        let text = if count > 1 {
            format!("{name}  x{count}")
        } else {
            name.clone()
        };
        if let Some(child) = library.cell_by_name(&name) {
            let child = child.id;
            if path.contains(&child) || depth >= 16 {
                out.push(CellRow {
                    depth: depth + 1,
                    name,
                    text,
                });
            } else {
                collect_tree(library, child, depth + 1, Some(text), path, out);
            }
        } else {
            out.push(CellRow {
                depth: depth + 1,
                name,
                text,
            });
        }
    }
    path.pop();
}

/// How one layer is drawn: the same fill, frame, pattern and visibility the
/// viewer uses ([`Layer::fill`], [`Layer::frame`], [`Layer::stipple`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerStyle {
    /// Fill colour.
    pub fill: Rgb,
    /// Frame colour.
    pub frame: Rgb,
    /// Fill pattern.
    pub stipple: Stipple,
    /// Whether the layer is drawn.
    pub visible: bool,
    /// Whether the fill is omitted (outline only).
    pub transparent: bool,
}

impl LayerStyle {
    fn from_layer(layer: &Layer) -> Self {
        Self {
            fill: layer.fill(),
            frame: layer.frame(),
            stipple: layer.stipple(),
            visible: layer.visible(),
            transparent: layer.transparent(),
        }
    }

    /// The default look of a layer no view names.
    fn fallback(key: LayerKey) -> Self {
        Self::from_layer(&Layer {
            key,
            name: None,
            view: LayerView::default(),
        })
    }
}

/// The layer styles a project's views resolve to, so a canvas other than the
/// viewer can paint the same colours. A key the views do not name keeps the
/// default palette, and the first view for a key wins, as
/// [`Scene::apply_layer_views`] does.
#[derive(Clone, Debug)]
pub struct LayerLookup {
    styles: std::collections::BTreeMap<LayerKey, LayerStyle>,
}

impl LayerLookup {
    /// Resolves every keyed view in `views`, including group members.
    #[must_use]
    pub fn new(views: &LayerViews) -> Self {
        let mut styles = std::collections::BTreeMap::new();
        for (_, view) in effective_views(views) {
            let Some(key) = view.layer_key() else {
                continue;
            };
            styles.entry(key).or_insert_with(|| {
                LayerStyle::from_layer(&Layer {
                    key,
                    name: None,
                    view,
                })
            });
        }
        Self { styles }
    }

    /// The style for `key`: the resolved view, or the default palette.
    #[must_use]
    pub fn style(&self, key: LayerKey) -> LayerStyle {
        self.styles
            .get(&key)
            .copied()
            .unwrap_or_else(|| LayerStyle::fallback(key))
    }
}

/// Every view, with group visibility, transparency and a missing hatch
/// inherited from the parent. The same walk [`Scene::apply_layer_views`] and
/// [`LayerLookup`] share.
fn effective_views(views: &LayerViews) -> Vec<(String, LayerView)> {
    fn collect(
        name: &str,
        view: &LayerView,
        parent: Option<&LayerView>,
        out: &mut Vec<(String, LayerView)>,
    ) {
        let mut effective = view.clone();
        if let Some(parent) = parent {
            effective.visible &= parent.visible;
            effective.transparent |= parent.transparent;
            if effective.hatch_pattern.is_none() {
                effective.hatch_pattern = parent.hatch_pattern.clone();
            }
        }
        out.push((name.to_owned(), effective.clone()));
        for (name, member) in &view.group_members {
            collect(name, member, Some(&effective), out);
        }
    }
    let mut all = Vec::new();
    for (name, view) in views.views() {
        collect(name, view, None, &mut all);
    }
    all
}

/// The set of layers used by `shapes`, as [`Layer`]s with defaults.
fn layers_present(shapes: &[Shape]) -> Vec<Layer> {
    let mut keys: Vec<LayerKey> = shapes.iter().map(|shape| shape.layer).collect();
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .map(|key| Layer {
            key,
            name: None,
            view: LayerView {
                layer: Some([i32::from(key.layer), i32::from(key.datatype)]),
                ..LayerView::default()
            },
        })
        .collect()
}

/// Walks `roots` (and everything they reference) under `depth <= max_depth`,
/// returning the shapes in world coordinates and filling `ports`.
fn walk(
    library: &Library,
    roots: &[CellId],
    max_depth: Option<usize>,
    ports: &mut Vec<ScenePort>,
) -> Vec<Shape> {
    let mut out = Vec::new();
    let mut next_instance = 0u32;
    for &id in roots {
        let instance = next_instance;
        next_instance += 1;
        collect(
            library,
            id,
            Transform::IDENTITY,
            &mut Vec::new(),
            0,
            max_depth,
            instance,
            &mut next_instance,
            ports,
            &mut out,
        );
    }
    out
}

/// Recursively gathers drawable shapes under `id`, transformed by `transform`.
#[allow(clippy::too_many_arguments)]
fn collect(
    library: &Library,
    id: CellId,
    transform: Transform,
    stack: &mut Vec<CellId>,
    depth: usize,
    max_depth: Option<usize>,
    instance: u32,
    next_instance: &mut u32,
    ports: &mut Vec<ScenePort>,
    out: &mut Vec<Shape>,
) {
    if depth > MAX_DEPTH || stack.contains(&id) {
        return;
    }
    stack.push(id);
    let cell = library.cell(id);
    // Tiny port lists cost more to batch than to run inline.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if should_accelerate_ports(&cell.ports, &transform) {
        collect_ports_accelerated(&cell.ports, &transform, depth, instance, ports);
    } else {
        collect_ports_scalar(&cell.ports, &transform, depth, instance, ports);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    collect_ports_scalar(&cell.ports, &transform, depth, instance, ports);
    for element in &cell.elements {
        match element {
            Element::Sref(sref) => {
                if descends(depth, max_depth) {
                    if let Some(target) = sref.target {
                        let local = Transform::from_strans_exact(
                            &sref.strans.unwrap_or_default(),
                            sref.placement_origin(),
                        );
                        let child = *next_instance;
                        *next_instance += 1;
                        collect(
                            library,
                            target,
                            transform.compose(&local),
                            stack,
                            depth + 1,
                            max_depth,
                            child,
                            next_instance,
                            ports,
                            out,
                        );
                    }
                }
            }
            Element::Aref(aref) => {
                if descends(depth, max_depth) {
                    if let Some(target) = aref.target {
                        let base =
                            Transform::from_strans(&aref.strans.unwrap_or_default(), aref.origin());
                        let (col_step, row_step) = aref.step_vectors();
                        for column in 0..aref.colrow.0.max(1) {
                            for row in 0..aref.colrow.1.max(1) {
                                let [c, r] = [f64::from(column), f64::from(row)];
                                let offset = [
                                    col_step[0] * c + row_step[0] * r,
                                    col_step[1] * c + row_step[1] * r,
                                ];
                                let child = *next_instance;
                                *next_instance += 1;
                                collect(
                                    library,
                                    target,
                                    transform.compose(&base.translated(offset)),
                                    stack,
                                    depth + 1,
                                    max_depth,
                                    child,
                                    next_instance,
                                    ports,
                                    out,
                                );
                            }
                        }
                    }
                }
            }
            _ => collect_element(element, &transform, depth, out),
        }
    }
    stack.pop();
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ACCEL_CHUNK: usize = 512;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ACCEL_MAX_ANGLE_DEGREES: f64 = 1.0e6;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ACCEL_MIN_SCALE: f64 = 1.0e-100;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ACCEL_MAX_SCALE: f64 = 1.0e100;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ACCEL_MIN_DET_RATIO: f64 = 1.0e-6;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn should_accelerate_ports(cell_ports: &[gdsf_types::Port], transform: &Transform) -> bool {
    if cell_ports.len() < ACCEL_CHUNK {
        return false;
    }
    if cell_ports[..8].iter().all(|port| is_cardinal(port.angle)) {
        return false;
    }
    transform_safe_for_vdist(transform)
        && cell_ports
            .iter()
            .all(|port| angle_safe_for_accel(port.angle))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn is_cardinal(angle: f64) -> bool {
    angle.is_finite() && angle.rem_euclid(90.0) == 0.0
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn angle_safe_for_accel(angle: f64) -> bool {
    angle.is_finite() && angle.abs() <= ACCEL_MAX_ANGLE_DEGREES
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn transform_safe_for_vdist(transform: &Transform) -> bool {
    let [a, b, c, d] = [
        transform.m[0][0],
        transform.m[0][1],
        transform.m[1][0],
        transform.m[1][1],
    ];
    if ![a, b, c, d].iter().all(|value| value.is_finite()) {
        return false;
    }
    let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if !(ACCEL_MIN_SCALE..=ACCEL_MAX_SCALE).contains(&scale) {
        return false;
    }
    let det = a * d - b * c;
    det.is_finite() && det.abs() >= scale * scale * ACCEL_MIN_DET_RATIO
}

fn collect_ports_scalar(
    cell_ports: &[gdsf_types::Port],
    transform: &Transform,
    depth: usize,
    instance: u32,
    ports: &mut Vec<ScenePort>,
) {
    for port in cell_ports {
        let (sin, cos) = port.angle.to_radians().sin_cos();
        let transverse = [
            -transform.m[0][0] * sin + transform.m[0][1] * cos,
            -transform.m[1][0] * sin + transform.m[1][1] * cos,
        ];
        push_scene_port(
            port,
            transform,
            depth,
            instance,
            sin,
            cos,
            transverse[0].hypot(transverse[1]),
            ports,
        );
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn collect_ports_accelerated(
    cell_ports: &[gdsf_types::Port],
    transform: &Transform,
    depth: usize,
    instance: u32,
    ports: &mut Vec<ScenePort>,
) {
    let mut angles = [0.0; ACCEL_CHUNK];
    let mut sin = [0.0; ACCEL_CHUNK];
    let mut cos = [0.0; ACCEL_CHUNK];
    let mut transverse_x = [0.0; ACCEL_CHUNK];
    let mut transverse_y = [0.0; ACCEL_CHUNK];
    let mut diagonal = [0.0; ACCEL_CHUNK];
    for chunk in cell_ports.chunks(ACCEL_CHUNK) {
        let n = chunk.len();
        for (angle, port) in angles[..n].iter_mut().zip(chunk) {
            *angle = port.angle.to_radians();
        }
        accelerate::sincos(&angles[..n], &mut sin[..n], &mut cos[..n]);
        for i in 0..n {
            transverse_x[i] = -transform.m[0][0] * sin[i] + transform.m[0][1] * cos[i];
            transverse_y[i] = -transform.m[1][0] * sin[i] + transform.m[1][1] * cos[i];
        }
        accelerate::vdist(&transverse_x[..n], &transverse_y[..n], &mut diagonal[..n]);
        for (i, port) in chunk.iter().enumerate() {
            push_scene_port(
                port,
                transform,
                depth,
                instance,
                sin[i],
                cos[i],
                diagonal[i],
                ports,
            );
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod accelerate {
    use std::ffi::c_int;

    // Verified against MacOSX.sdk vForce.h and vDSP.h. On LP64 macOS,
    // vDSP_Stride is long (isize) and vDSP_Length is unsigned long (usize).
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        // z = sin(x), y = cos(x)
        fn vvsincos(z: *mut f64, y: *mut f64, x: *const f64, n: *const c_int);

        #[link_name = "vDSP_vdistD"]
        fn vdsp_vdist_d(
            a: *const f64,
            ia: isize,
            b: *const f64,
            ib: isize,
            c: *mut f64,
            ic: isize,
            n: usize,
        );
    }

    pub(super) fn sincos(angles: &[f64], sin: &mut [f64], cos: &mut [f64]) {
        let n = angles.len();
        assert_eq!(sin.len(), n);
        assert_eq!(cos.len(), n);
        if n == 0 {
            return;
        }
        let count = c_int::try_from(n).expect("chunk fits in c_int");
        // SAFETY: each slice has n valid elements; the input is disjoint from
        // both outputs, and count stays alive for the call.
        unsafe {
            vvsincos(sin.as_mut_ptr(), cos.as_mut_ptr(), angles.as_ptr(), &count);
        }
    }

    pub(super) fn vdist(dx: &[f64], dy: &[f64], dist: &mut [f64]) {
        let n = dx.len();
        assert_eq!(dy.len(), n);
        assert_eq!(dist.len(), n);
        if n == 0 {
            return;
        }
        // SAFETY: all three slices are valid for n elements at stride 1; dist
        // is disjoint from both inputs, and n matches vDSP_Length (usize).
        unsafe {
            vdsp_vdist_d(dx.as_ptr(), 1, dy.as_ptr(), 1, dist.as_mut_ptr(), 1, n);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_scene_port(
    port: &gdsf_types::Port,
    transform: &Transform,
    depth: usize,
    instance: u32,
    sin: f64,
    cos: f64,
    transverse_diagonal: f64,
    ports: &mut Vec<ScenePort>,
) {
    let direction = [
        transform.m[0][0] * cos + transform.m[0][1] * sin,
        transform.m[1][0] * cos + transform.m[1][1] * sin,
    ];
    let core = port.cross_section.primary();
    let width = Some(f64::from(core.width()) * transverse_diagonal);
    ports.push(ScenePort {
        name: port.name.clone(),
        position: transform.apply(port.position),
        angle: direction[1]
            .atan2(direction[0])
            .to_degrees()
            .rem_euclid(360.0),
        width,
        layer: Some(LayerKey::new(core.layer, core.datatype)),
        top_level: depth == 0,
        dangling: false,
        instance,
        depth,
    });
}

/// The exact drawing of one non-reference element, shared by both traversals.
fn collect_element(element: &Element, transform: &Transform, depth: usize, out: &mut Vec<Shape>) {
    match element {
        Element::Boundary(boundary) => {
            let points = transform_xy(transform, boundary.geometry.exterior().xy);
            let index = out.len();
            push(
                out,
                boundary.layer_key(),
                ShapeKind::Boundary,
                points,
                depth,
            );
            if let Some(shape) = out.get_mut(index) {
                shape.holes = boundary
                    .geometry
                    .contours()
                    .skip(1)
                    .map(|r| transform_xy(transform, r.xy))
                    .collect();
            }
        }
        Element::Path(path) => {
            let points = transform_xy(transform, &path.xy);
            let width = f64::from(path.width.unwrap_or(0));
            push(
                out,
                LayerKey::new(path.layer, path.datatype),
                ShapeKind::Path { width },
                points,
                depth,
            );
        }
        Element::Box(box_) => {
            let points = transform_xy(transform, &box_.xy);
            push(
                out,
                LayerKey::new(box_.layer, box_.boxtype),
                ShapeKind::Box,
                points,
                depth,
            );
        }
        Element::Text(text) => {
            let anchor = transform.apply(text.origin);
            push(
                out,
                LayerKey::new(text.layer, text.texttype),
                ShapeKind::Text {
                    text: text.string.clone(),
                },
                vec![anchor],
                depth,
            );
        }
        Element::Node(node) => {
            let points = transform_xy(transform, &node.xy);
            push(
                out,
                LayerKey::new(node.layer, node.nodetype),
                ShapeKind::Node,
                points,
                depth,
            );
        }
        Element::Sref(_) | Element::Aref(_) => {}
    }
}

struct DisplayView {
    visible: [f64; 4],
    scale: f64,
}

impl DisplayView {
    fn overlaps(&self, bounds: [f64; 4]) -> bool {
        bounds[2] >= self.visible[0]
            && bounds[0] <= self.visible[2]
            && bounds[3] >= self.visible[1]
            && bounds[1] <= self.visible[3]
    }
}

fn transformed_bounds(library: &Library, id: CellId, transform: &Transform) -> [f64; 4] {
    let bounds = transform.apply_bbox(library.cell(id).bbox);
    [
        f64::from(bounds.min[0]),
        f64::from(bounds.min[1]),
        f64::from(bounds.max[0]),
        f64::from(bounds.max[1]),
    ]
}

/// Whether a box has real coordinates: [`Bbox::EMPTY`] carries `min > max`.
fn has_bounds(bounds: [f64; 4]) -> bool {
    bounds[2] >= bounds[0] && bounds[3] >= bounds[1]
}

/// Walk only visible placements. A dense array of a small leaf cell becomes
/// one coverage block per layer before any placement geometry is expanded.
#[allow(clippy::too_many_arguments)]
fn collect_display(
    library: &Library,
    id: CellId,
    transform: Transform,
    depth: usize,
    max_depth: Option<usize>,
    view: &DisplayView,
    stack: &mut Vec<CellId>,
    out: &mut Vec<Shape>,
) {
    if depth > MAX_DEPTH || stack.contains(&id) {
        return;
    }
    let bounds = transformed_bounds(library, id, &transform);
    // A stored cell with no real box — an older realization, before the
    // composed cell computed one — must not be culled whole:
    // its children's own boxes still cull what is off-screen.
    //
    if has_bounds(bounds) && !view.overlaps(bounds) {
        return;
    }
    stack.push(id);
    for element in &library.cell(id).elements {
        match element {
            Element::Sref(reference) => {
                if descends(depth, max_depth) {
                    if let Some(target) = reference.target {
                        let local = Transform::from_strans_exact(
                            &reference.strans.unwrap_or_default(),
                            reference.placement_origin(),
                        );
                        collect_display(
                            library,
                            target,
                            transform.compose(&local),
                            depth + 1,
                            max_depth,
                            view,
                            stack,
                            out,
                        );
                    }
                }
            }
            Element::Aref(array) => {
                if !descends(depth, max_depth) {
                    continue;
                }
                let Some(target) = array.target else {
                    continue;
                };
                let base =
                    Transform::from_strans(&array.strans.unwrap_or_default(), array.origin());
                let placed = transform.compose(&base);
                let (col_step, row_step) = array.step_vectors();
                // Array step vectors are already in the parent's coordinates.
                let vector = |step: [f64; 2]| {
                    [
                        transform.m[0][0] * step[0] + transform.m[0][1] * step[1],
                        transform.m[1][0] * step[0] + transform.m[1][1] * step[1],
                    ]
                };
                let col = vector(col_step);
                let row = vector(row_step);
                let columns = i32::from(array.colrow.0.max(1));
                let rows = i32::from(array.colrow.1.max(1));
                let bounds = transformed_bounds(library, target, &placed);
                let cols = visible_array_range(bounds, col, row, rows, columns, view.visible);
                let rows_visible =
                    visible_array_range(bounds, row, col, columns, rows, view.visible);
                if cols.is_empty() || rows_visible.is_empty() {
                    continue;
                }
                if coarse_array(
                    library,
                    target,
                    &placed,
                    depth + 1,
                    view,
                    bounds,
                    col,
                    row,
                    &cols,
                    &rows_visible,
                    out,
                ) {
                    continue;
                }
                for column in cols {
                    for r in rows_visible.clone() {
                        let offset = [
                            col_step[0] * f64::from(column) + row_step[0] * f64::from(r),
                            col_step[1] * f64::from(column) + row_step[1] * f64::from(r),
                        ];
                        collect_display(
                            library,
                            target,
                            transform.compose(&base.translated(offset)),
                            depth + 1,
                            max_depth,
                            view,
                            stack,
                            out,
                        );
                    }
                }
            }
            _ => {
                let first = out.len();
                collect_element(element, &transform, depth, out);
                if out
                    .get(first)
                    .is_some_and(|shape| !view.overlaps(shape.bounds))
                {
                    out.pop();
                }
            }
        }
    }
    stack.pop();
}

/// Conservative index interval: account for the other array axis before
/// intersecting with the viewport. Works for negative and skewed step vectors.
fn visible_array_range(
    bounds: [f64; 4],
    step: [f64; 2],
    other: [f64; 2],
    other_count: i32,
    count: i32,
    visible: [f64; 4],
) -> std::ops::Range<i32> {
    let mut first = 0;
    let mut end = count;
    for axis in 0..2 {
        let reach = other[axis] * f64::from(other_count - 1);
        let lo = bounds[axis] + reach.min(0.0);
        let hi = bounds[axis + 2] + reach.max(0.0);
        if step[axis].abs() < 1e-12 {
            if hi < visible[axis] || lo > visible[axis + 2] {
                return 0..0;
            }
            continue;
        }
        let a = (visible[axis] - hi) / step[axis];
        let b = (visible[axis + 2] - lo) / step[axis];
        first = first.max((a.min(b).ceil() as i32).clamp(0, count));
        end = end.min((a.max(b).floor() as i32).saturating_add(1).clamp(0, count));
    }
    first..end.max(first)
}

#[allow(clippy::too_many_arguments)]
fn coarse_array(
    library: &Library,
    id: CellId,
    transform: &Transform,
    depth: usize,
    view: &DisplayView,
    bounds: [f64; 4],
    col: [f64; 2],
    row: [f64; 2],
    columns: &std::ops::Range<i32>,
    rows: &std::ops::Range<i32>,
    out: &mut Vec<Shape>,
) -> bool {
    const DETAIL_PX: f64 = 8.0;
    let cell = library.cell(id);
    // Only small polygon-only leaves: never replace a circuit's sparse
    // hierarchy, text or paths with a filled rectangle.
    if cell.elements.is_empty()
        || cell.elements.len() > 16
        || cell
            .elements
            .iter()
            .any(|element| !matches!(element, Element::Boundary(_) | Element::Box(_)))
        || (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]) * view.scale > DETAIL_PX
        || [col, row]
            .iter()
            .any(|v| v[0].abs() > 1e-8 && v[1].abs() > 1e-8)
        || (columns.len() > 1 && col[0].hypot(col[1]) * view.scale > DETAIL_PX)
        || (rows.len() > 1 && row[0].hypot(row[1]) * view.scale > DETAIL_PX)
        || columns.len() * rows.len() < 64
    {
        return false;
    }
    let mut templates = Vec::new();
    for element in &cell.elements {
        collect_element(element, transform, depth, &mut templates);
    }
    let mut blocks = std::collections::BTreeMap::<LayerKey, [f64; 4]>::new();
    for shape in templates {
        let block = blocks.entry(shape.layer).or_insert([
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]);
        for c in [columns.start, columns.end - 1] {
            for r in [rows.start, rows.end - 1] {
                let offset = [
                    col[0] * f64::from(c) + row[0] * f64::from(r),
                    col[1] * f64::from(c) + row[1] * f64::from(r),
                ];
                include(
                    block,
                    [shape.bounds[0] + offset[0], shape.bounds[1] + offset[1]],
                );
                include(
                    block,
                    [shape.bounds[2] + offset[0], shape.bounds[3] + offset[1]],
                );
            }
        }
    }
    for (layer, b) in blocks {
        // Clip the coarse coverage to the viewport before tessellation.
        let b = [
            b[0].max(view.visible[0]),
            b[1].max(view.visible[1]),
            b[2].min(view.visible[2]),
            b[3].min(view.visible[3]),
        ];
        if view.overlaps(b) && b[0] <= b[2] && b[1] <= b[3] {
            push(
                out,
                layer,
                ShapeKind::Coverage,
                vec![[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
                depth,
            );
        }
    }
    true
}

/// Whether a reference at `depth` may descend to `depth + 1`.
fn descends(depth: usize, max_depth: Option<usize>) -> bool {
    max_depth.is_none_or(|max| depth < max)
}

/// Transforms a flat `[x0, y0, x1, y1, ...]` run into world points.
fn transform_xy(transform: &Transform, xy: &[i32]) -> Vec<[f64; 2]> {
    xy.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| transform.apply([chunk[0], chunk[1]]))
        .collect()
}

/// Emits a shape and its bounds, when it has enough points to draw.
fn push(
    out: &mut Vec<Shape>,
    layer: LayerKey,
    kind: ShapeKind,
    points: Vec<[f64; 2]>,
    depth: usize,
) {
    let drawable = match kind {
        ShapeKind::Boundary | ShapeKind::Box | ShapeKind::Coverage => points.len() >= 3,
        ShapeKind::Path { .. } => points.len() >= 2,
        ShapeKind::Text { .. } | ShapeKind::Node => !points.is_empty(),
    };
    if !drawable {
        return;
    }
    let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for point in &points {
        include(&mut bounds, *point);
    }
    out.push(Shape {
        holes: Vec::new(),
        layer,
        kind,
        points,
        bounds,
        depth,
    });
}

/// The connection tolerance, 1 nm, in database units.
fn port_tolerance(library: &Library) -> f64 {
    let db_in_user = library.units.db_in_user;
    if db_in_user.is_finite() && db_in_user > 0.0 {
        0.001 / db_in_user
    } else {
        1.0
    }
}

/// Marks every port with no partner as `dangling`: two ports are connected when
/// their positions coincide within `tol`, their angles are opposite within 1°,
/// and they sit on different placements. A **top-level port is
/// never dangling** — it is the design's external interface, unconnected inside
/// by design — so only instance ports can be.
fn mark_dangling(ports: &mut [ScenePort], tol: f64) {
    // Past this many ports the sweep is skipped, leaving none dangling rather
    // than reporting false ones.
    const CAP: usize = 5000;
    const SWEEP_MIN: usize = 128;
    let count = ports.len();
    if count > CAP {
        return;
    }
    if ports.iter().all(|port| port.top_level) {
        ports.iter_mut().for_each(|port| port.dangling = false);
        return;
    }
    let mut connected = vec![false; count];
    let finite = tol.is_finite()
        && tol >= 0.0
        && ports
            .iter()
            .all(|port| port.position[0].is_finite() && port.position[1].is_finite());
    let mut axis = 0;
    let mut sweep = false;
    if count >= SWEEP_MIN && finite {
        let mut bounds = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        ports
            .iter()
            .for_each(|port| include(&mut bounds, port.position));
        axis = usize::from(bounds[3] - bounds[1] > bounds[2] - bounds[0]);
        sweep = bounds[axis + 2] - bounds[axis] > tol;
    }
    let mut mark = |i: usize, j: usize| {
        if pair_connected(&ports[i], &ports[j], tol) {
            connected[i] = true;
            connected[j] = true;
        }
    };
    if sweep {
        let mut order: Vec<usize> = (0..count).collect();
        let coord = |i: usize| ports[i].position[axis];
        order.sort_unstable_by(|&a, &b| coord(a).total_cmp(&coord(b)));
        for p in 0..count {
            let base = coord(order[p]);
            for &other in &order[p + 1..] {
                if coord(other) - base > tol {
                    break;
                }
                // Keep index order: opposite()'s subtraction can round at the 1-degree edge.
                mark(order[p].min(other), order[p].max(other));
            }
        }
    } else {
        for i in 0..count {
            for j in (i + 1)..count {
                mark(i, j);
            }
        }
    }
    for (port, connected) in ports.iter_mut().zip(connected) {
        port.dangling = !connected && !port.top_level;
    }
}

fn pair_connected(a: &ScenePort, b: &ScenePort, tol: f64) -> bool {
    a.instance != b.instance && within(a.position, b.position, tol) && opposite(a.angle, b.angle)
}

/// Whether two points are within `tol` on both axes.
fn within(a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    (a[0] - b[0]).abs() <= tol && (a[1] - b[1]).abs() <= tol
}

/// Whether two angles face opposite ways (within 1°).
fn opposite(a: f64, b: f64) -> bool {
    ((a - b).rem_euclid(360.0) - 180.0).abs() <= 1.0
}

/// Grows `bounds` to include `point`.
fn include(bounds: &mut [f64; 4], point: [f64; 2]) {
    bounds[0] = bounds[0].min(point[0]);
    bounds[1] = bounds[1].min(point[1]);
    bounds[2] = bounds[2].max(point[0]);
    bounds[3] = bounds[3].max(point[1]);
}

/// The palette slot (0..8) a layer maps to, shared by its colour and stipple.
fn palette_index(key: LayerKey) -> usize {
    (i32::from(key.layer) * 31 + i32::from(key.datatype)).rem_euclid(8) as usize
}

/// A stable colour per `(layer, datatype)`.
fn color_for_key(key: LayerKey) -> Rgb {
    match palette_index(key) {
        0 => Rgb(0x4a, 0x90, 0xd9),
        1 => Rgb(0x50, 0xb8, 0x6c),
        2 => Rgb(0xd9, 0xa4, 0x41),
        3 => Rgb(0xd9, 0x56, 0x4a),
        4 => Rgb(0x9a, 0x6f, 0xd9),
        5 => Rgb(0x41, 0xc7, 0xc7),
        6 => Rgb(0xd9, 0x6f, 0xb0),
        _ => Rgb(0x8a, 0x8f, 0x98),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdsf_types::{Bbox, Boundary, Cell, Element, Units};

    fn cell(id: u32, name: &str, elements: Vec<Element>) -> Cell {
        Cell {
            id: CellId::new(id),
            name: name.to_owned(),
            timestamps: [0; 12],
            elements,
            ports: Vec::new(),
            bbox: Bbox::EMPTY,
            info: Default::default(),
        }
    }

    fn boundary(layer: i16, xy: Vec<i32>) -> Element {
        Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer,
            datatype: 0,
            geometry: xy.into(),
            props: Vec::new(),
        })
    }

    fn sref(name: &str, target: u32) -> Element {
        Element::Sref(gdsf_types::Sref {
            elflags: None,
            plex: None,
            sname: name.to_owned(),
            target: Some(CellId::new(target)),
            strans: None,
            origin: [0, 0],
            props: Vec::new(),
            exact: None,
        })
    }

    fn library(cells: Vec<Cell>) -> Library {
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), cells)
            .expect("a well-formed library")
    }

    fn dense_array_scene() -> Scene {
        let mut tile = cell(0, "fill", vec![boundary(49, vec![0, 0, 4, 0, 4, 2, 0, 2])]);
        tile.bbox = Bbox {
            min: [0, 0],
            max: [4, 2],
        };
        let array = Element::Aref(gdsf_types::Aref {
            elflags: None,
            plex: None,
            sname: "fill".to_owned(),
            target: Some(CellId::new(0)),
            strans: None,
            colrow: (1000, 100),
            xy: vec![0, 0, 5000, 0, 0, 300],
            props: Vec::new(),
        });
        let mut top = cell(1, "top", vec![array]);
        top.bbox = Bbox {
            min: [0, 0],
            max: [4999, 299],
        };
        flatten(&library(vec![tile, top]), "dense".to_owned())
    }

    #[test]
    fn an_empty_box_does_not_hide_a_placement() {
        // A realization stored before the composed cell computed its box is `Bbox::EMPTY`; its subtree still holds geometry
        // and must not be culled whole.
        //
        let mut leaf = cell(
            0,
            "leaf",
            vec![boundary(1, vec![0, 0, 10, 0, 10, 10, 0, 10])],
        );
        leaf.bbox = Bbox {
            min: [0, 0],
            max: [10, 10],
        };
        let top = cell(1, "top", vec![sref("leaf", 0)]);
        let scene = flatten(&library(vec![leaf, top]), "top".to_owned());
        let shapes = scene.display_shapes(None, [-1.0, -1.0, 20.0, 20.0], 1.0);
        assert_eq!(
            shapes.len(),
            1,
            "an empty placement box must not cull its geometry"
        );
    }

    #[test]
    fn dense_array_overview_does_not_expand_placements() {
        let scene = dense_array_scene();
        let shapes = scene.display_shapes(None, [-1.0, -1.0, 5000.0, 300.0], 0.1);
        assert_eq!(
            shapes.len(),
            1,
            "overview should draw the array's coverage, not 100,000 rectangles"
        );
        assert_eq!(shapes[0].bounds, [0.0, 0.0, 4999.0, 299.0]);
        assert_eq!(shapes[0].layer, LayerKey::new(49, 0));
        assert!(scene
            .display_shapes(Some(0), [-1.0, -1.0, 5000.0, 300.0], 0.1)
            .is_empty());
    }

    #[test]
    fn zoomed_array_visits_only_visible_placements() {
        let scene = dense_array_scene();
        let shapes = scene.display_shapes(None, [100.5, 30.5, 104.5, 32.5], 10.0);
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0].bounds, [100.0, 30.0, 104.0, 32.0]);
        assert!(scene
            .display_shapes(None, [6000.0, 400.0, 6010.0, 410.0], 0.1)
            .is_empty());
    }

    #[test]
    fn visible_array_matches_exact_geometry_under_nested_reflection_and_skew() {
        let mut source = dense_array_scene().library().clone();
        let Element::Aref(array) = &mut source.cells_mut()[1].elements[0] else {
            unreachable!()
        };
        array.xy = vec![0, 0, -5000, 2000, 100, 300];
        source.cells_mut()[1].bbox = Bbox {
            min: [-4995, 0],
            max: [103, 2297],
        };
        let mut reference = sref("top", 1);
        let Element::Sref(placement) = &mut reference else {
            unreachable!()
        };
        placement.origin = [200, -100];
        placement.strans = Some(gdsf_types::Strans {
            reflection: true,
            angle: 90.0,
            mag: 1.5,
            ..Default::default()
        });
        let transform = Transform::from_strans(&placement.strans.unwrap(), placement.origin);
        let mut root = cell(2, "placed", vec![reference]);
        root.bbox = transform.apply_bbox(source.cells()[1].bbox);
        let mut cells = source.cells().to_vec();
        cells.push(root);
        let scene = flatten(&library(cells), "nested".to_owned());
        let visible = [-100.0, -100.0, 2000.0, 2000.0];
        let expected: Vec<_> = scene
            .shapes(None)
            .into_iter()
            .filter(|shape| {
                shape.bounds[2] >= visible[0]
                    && shape.bounds[0] <= visible[2]
                    && shape.bounds[3] >= visible[1]
                    && shape.bounds[1] <= visible[3]
            })
            .collect();
        let actual = scene.display_shapes(None, visible, 10.0);
        assert!(!expected.is_empty());
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.layer, b.layer);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.depth, b.depth);
            assert_eq!(a.points, b.points);
        }
    }

    #[test]
    fn keeps_hierarchy_and_depth() {
        // child holds one boundary; parent places it and adds its own.
        let child = cell(
            0,
            "child",
            vec![boundary(3, vec![0, 0, 100, 0, 100, 100, 0, 100])],
        );
        let parent = cell(
            1,
            "parent",
            vec![
                sref("child", 0),
                boundary(1, vec![10, 10, 20, 10, 20, 20, 10, 20]),
            ],
        );
        let scene = flatten(&library(vec![child, parent]), "p".to_owned());

        let all = scene.shapes(None);
        assert_eq!(all.len(), 2);
        assert!(all
            .iter()
            .any(|s| s.depth == 0 && s.layer == LayerKey::new(1, 0)));
        assert!(all
            .iter()
            .any(|s| s.depth == 1 && s.layer == LayerKey::new(3, 0)));

        // Depth 0 emits only the parent's own boundary.
        let top = scene.shapes(Some(0));
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].layer, LayerKey::new(1, 0));
    }

    #[test]
    fn collects_the_layers_present() {
        let child = cell(0, "child", vec![boundary(3, vec![0, 0, 100, 0, 100, 100])]);
        let parent = cell(
            1,
            "parent",
            vec![sref("child", 0), boundary(1, vec![10, 10, 20, 10, 20, 20])],
        );
        let scene = flatten(&library(vec![child, parent]), "p".to_owned());
        let keys: Vec<_> = scene.layers().iter().map(|layer| layer.key).collect();
        assert_eq!(keys, vec![LayerKey::new(1, 0), LayerKey::new(3, 0)]);
        assert_eq!(scene.bounds(), [0.0, 0.0, 100.0, 100.0]);
    }

    #[test]
    fn hidden_groups_hide_nested_layers() {
        let mut scene = flatten(
            &library(vec![cell(
                0,
                "top",
                vec![boundary(41, vec![0, 0, 10, 0, 10, 10])],
            )]),
            "p".into(),
        );
        let views = LayerViews::from_json(
            r#"{"layer_views":{"Annotations":{"visible":false,"group_members":{
                "Nested":{"group_members":{"marker":{"layer":[41,0],"visible":true}}}
            }}}}"#,
        )
        .unwrap();
        let lookup = LayerLookup::new(&views);
        scene.apply_layer_views(&views);
        let visible = scene.layer(LayerKey::new(41, 0)).unwrap().visible();
        assert_eq!(lookup.style(LayerKey::new(41, 0)).visible, visible);
        assert!(!visible);
        scene.layer_mut(LayerKey::new(41, 0)).unwrap().view.visible = true;
        assert!(scene.layer(LayerKey::new(41, 0)).unwrap().visible());
    }

    #[test]
    fn group_styles_reach_members_without_overriding_their_hatch() {
        let mut scene = flatten(
            &library(vec![cell(
                0,
                "top",
                vec![
                    boundary(41, vec![0, 0, 10, 0, 10, 10]),
                    boundary(42, vec![0, 0, 20, 0, 20, 20]),
                ],
            )]),
            "p".into(),
        );
        let views = LayerViews::from_json(
            r#"{"layer_views":{"Markers":{"hatch_pattern":"hollow","transparent":true,
                "group_members":{"inherited":{"layer":[41,0]},
                "explicit":{"layer":[42,0],"hatch_pattern":"dotted"}}
            }}}"#,
        )
        .unwrap();
        let lookup = LayerLookup::new(&views);
        scene.apply_layer_views(&views);
        let inherited = scene.layer(LayerKey::new(41, 0)).unwrap();
        assert_eq!(inherited.stipple(), Stipple::Clear);
        assert!(inherited.transparent());
        assert_eq!(lookup.style(LayerKey::new(41, 0)).stipple, Stipple::Clear);
        assert!(lookup.style(LayerKey::new(41, 0)).transparent);
        let explicit = scene.layer(LayerKey::new(42, 0)).unwrap();
        assert_eq!(explicit.stipple(), Stipple::Dots);
        assert_eq!(lookup.style(LayerKey::new(42, 0)).stipple, Stipple::Dots);
    }

    #[test]
    fn showing_a_cell_draws_that_cell_and_keeps_the_tree() {
        let child = cell(
            0,
            "via_cell",
            vec![boundary(40, vec![0, 0, 10, 0, 10, 10, 0, 10])],
        );
        let parent = cell(
            1,
            "chip",
            vec![
                boundary(41, vec![1000, 1000, 1100, 1000, 1100, 1100, 1000, 1100]),
                sref("via_cell", 0),
                sref("via_cell", 0),
            ],
        );
        let mut scene = flatten_roots(
            &library(vec![child, parent]),
            &[CellId::new(1)],
            "chip".into(),
        );
        assert!(scene
            .shapes(None)
            .iter()
            .any(|shape| shape.layer.layer == 41));
        let tree = scene.cell_tree();
        assert_eq!(tree[0].name, "chip");
        assert_eq!(tree[1].name, "via_cell");
        assert_eq!(tree[1].text, "via_cell  x2");
        assert!(scene.show_cell("via_cell"));
        assert_eq!(scene.shown_cell(), Some("via_cell"));
        assert!(scene
            .shapes(None)
            .iter()
            .all(|shape| shape.layer.layer == 40));
        let bounds = scene.view_bounds();
        assert!(
            bounds[2] < 100.0,
            "the open cell is not the parent: {bounds:?}"
        );
        scene.show_top();
        assert_eq!(scene.shown_cell(), None);
        assert!(scene
            .shapes(None)
            .iter()
            .any(|shape| shape.layer.layer == 41));
        assert!(!scene.show_cell("missing"));
    }

    #[test]
    fn layer_properties_preserve_map_names_for_panels_and_connectivity() {
        let mut scene = flatten(
            &library(vec![cell(
                0,
                "top",
                vec![boundary(41, vec![0, 0, 10, 0, 10, 10])],
            )]),
            "p".into(),
        );
        let views = LayerViews::from_json(
            r#"{"layer_views":{"metal1":{"layer":[41,0],"layer_in_name":true}}}"#,
        )
        .unwrap();
        scene.apply_layer_views(&views);
        let layer = scene.layer(LayerKey::new(41, 0)).unwrap();
        assert_eq!(layer.display_name(), "metal1 41/0");
        assert_eq!(layer.name().as_deref(), Some("metal1"));
    }

    #[test]
    fn stipples_are_stable_and_mostly_solid() {
        let mut patterned = 0;
        for layer in 0..30 {
            let stipple = Stipple::for_key(LayerKey::new(layer, 0));
            assert_eq!(stipple, Stipple::for_key(LayerKey::new(layer, 0)));
            if stipple != Stipple::Solid {
                patterned += 1;
            }
        }
        assert!(patterned > 0, "some layers are patterned");
        assert!(patterned < 30, "some layers are solid");
    }

    fn scene_port(position: [f64; 2], angle: f64, instance: u32) -> ScenePort {
        ScenePort {
            name: "o".to_owned(),
            position,
            angle,
            width: Some(500.0),
            layer: None,
            top_level: false,
            dangling: false,
            instance,
            depth: 1,
        }
    }

    #[test]
    fn placed_port_direction_follows_rotation_and_reflection() {
        use gdsf_types::{Port, Strans};
        let mut child = cell(0, "child", vec![]);
        child.ports.push(Port {
            name: "o1".into(),
            position: [10, 20],
            exact: None,
            angle: 90.0,
            cross_section: gdsf_types::Profile::rectangle(1, 0, 501),
            domain: Default::default(),
            info: Default::default(),
            mirror: false,
        });
        let mut reference = sref("child", 0);
        if let Element::Sref(reference) = &mut reference {
            reference.strans = Some(Strans {
                reflection: true,
                angle: 30.0,
                mag: 2.0,
                ..Default::default()
            });
            reference.origin = [100, 200];
        }
        let scene = flatten_roots(
            &library(vec![child, cell(1, "parent", vec![reference])]),
            &[CellId::new(1)],
            "ports".into(),
        );
        let port = &scene.ports()[0];
        assert!((port.angle - 300.0).abs() < 1e-9, "angle: {}", port.angle);
        assert_eq!(port.width, Some(1002.0));
        assert_eq!(port.layer, Some(LayerKey::new(1, 0)));
    }

    #[test]
    fn marks_connected_and_dangling_ports() {
        let mut ports = vec![
            scene_port([0.0, 0.0], 0.0, 0),
            scene_port([0.0, 0.0], 180.0, 1),
            scene_port([100.0, 0.0], 0.0, 2),
        ];
        mark_dangling(&mut ports, 1.0);
        assert!(!ports[0].dangling, "facing pair connected");
        assert!(!ports[1].dangling);
        assert!(ports[2].dangling, "lone port dangling");
    }

    #[test]
    fn a_placement_never_connects_to_itself() {
        let mut ports = vec![
            scene_port([0.0, 0.0], 0.0, 0),
            scene_port([0.0, 0.0], 180.0, 0),
        ];
        mark_dangling(&mut ports, 1.0);
        assert!(ports[0].dangling && ports[1].dangling);
    }

    #[test]
    fn coincident_ports_must_be_opposite() {
        let mut ports = vec![
            scene_port([0.0, 0.0], 0.0, 0),
            scene_port([0.0, 0.0], 0.0, 1),
        ];
        mark_dangling(&mut ports, 1.0);
        assert!(ports[0].dangling);
    }
    #[test]
    fn a_top_level_port_is_never_dangling() {
        let mut top = scene_port([0.0, 0.0], 0.0, 0);
        top.top_level = true;
        let mut ports = vec![top, scene_port([0.0, 0.0], 90.0, 1)];
        mark_dangling(&mut ports, 1.0);
        assert!(!ports[0].dangling, "top-level is never dangling");
        assert!(ports[1].dangling, "its lone instance partner is dangling");
    }

    #[test]
    fn swept_dangling_matches_pairwise_on_256_ports() {
        let deltas = [
            180.0,
            179.0,
            181.0,
            181.0 + 1e-12,
            179.0 - 1e-12,
            181.0 - 1e-12,
        ];
        let mut ports = Vec::new();
        for k in 0..128 {
            let (position, angle) = match k % 4 {
                0 => ([3.0, k as f64 * 0.5], 0.0),
                1 => ([7.0, 7.0], 90.0),
                2 => ([k as f64 * 0.01, 4.0], k as f64 * 3.0),
                _ => ([9.0, k as f64 * 0.25], 37.0),
            };
            let mut a = scene_port(position, angle, k as u32);
            let b = scene_port(position, angle + deltas[k % deltas.len()], k as u32 + 1000);
            a.top_level = k % 17 == 0;
            ports.extend(if k % 2 == 0 { [a, b] } else { [b, a] });
        }
        let expected: Vec<bool> = (0..256)
            .map(|i| {
                !ports[i].top_level
                    && !(0..256).any(|j| {
                        let (a, b) = (i.min(j), i.max(j));
                        ports[a].instance != ports[b].instance
                            && within(ports[a].position, ports[b].position, 0.5)
                            && opposite(ports[a].angle, ports[b].angle)
                    })
            })
            .collect();
        mark_dangling(&mut ports, 0.5);
        assert_eq!(
            ports.iter().map(|p| p.dangling).collect::<Vec<_>>(),
            expected
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn oblique_ports(count: usize) -> Vec<gdsf_types::Port> {
        use gdsf_types::{Port, Profile};
        (0..count)
            .map(|index| {
                let i = index as i32;
                Port {
                    name: format!("p{index}"),
                    position: [i * 3 - 400, i * -2 + 250],
                    exact: None,
                    angle: -123.5 + index as f64 * 1.618_033_988_75,
                    cross_section: Profile::rectangle(1, (index % 4) as i16, 500 + i * 2),
                    domain: Default::default(),
                    info: Default::default(),
                    mirror: false,
                }
            })
            .collect()
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn oblique_transform() -> Transform {
        Transform::from_strans(
            &gdsf_types::Strans {
                reflection: true,
                angle: 27.5,
                mag: 1.75,
                ..Default::default()
            },
            [130, -70],
        )
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn circular_angle_delta(a: f64, b: f64) -> f64 {
        let delta = (a - b).rem_euclid(360.0);
        delta.min(360.0 - delta)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn accelerated_ports_match_scalar_with_513_tail() {
        let ports = oblique_ports(513);
        let transform = oblique_transform();
        assert!(should_accelerate_ports(&ports, &transform));

        let mut scalar = Vec::new();
        collect_ports_scalar(&ports, &transform, 2, 7, &mut scalar);
        let mut accelerated = Vec::new();
        collect_ports_accelerated(&ports, &transform, 2, 7, &mut accelerated);

        assert_eq!(scalar.len(), 513);
        assert_eq!(accelerated.len(), scalar.len());
        for (index, (expected, actual)) in scalar.iter().zip(&accelerated).enumerate() {
            assert_eq!(actual.name, expected.name, "name at port {index}");
            assert_eq!(
                actual.position, expected.position,
                "position at port {index}"
            );
            assert_eq!(actual.layer, expected.layer, "layer at port {index}");
            assert_eq!(
                actual.top_level, expected.top_level,
                "top_level at port {index}"
            );
            assert_eq!(
                actual.instance, expected.instance,
                "instance at port {index}"
            );
            assert_eq!(actual.depth, expected.depth, "depth at port {index}");

            let angle_delta = circular_angle_delta(expected.angle, actual.angle);
            assert!(
                angle_delta <= 1e-10,
                "angle at port {index}: scalar {} accelerated {} delta {angle_delta}",
                expected.angle,
                actual.angle
            );

            let expected_width = expected.width.expect("scalar width");
            let actual_width = actual.width.expect("accelerated width");
            let scale = expected_width.abs().max(actual_width.abs());
            let relative = (expected_width - actual_width).abs() / scale;
            assert!(
                relative <= 1e-12,
                "width at port {index}: scalar {expected_width} accelerated {actual_width} relative {relative}"
            );
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn accelerated_flags_match_scalar_away_from_boundary() {
        let ports = oblique_ports(513);
        let transform = oblique_transform();
        let opposite: Vec<_> = ports
            .iter()
            .enumerate()
            .map(|(index, port)| {
                let mut copy = port.clone();
                copy.angle += if index % 7 == 0 { 90.0 } else { 180.0 };
                copy
            })
            .collect();

        let mut scalar = Vec::new();
        collect_ports_scalar(&ports, &transform, 1, 0, &mut scalar);
        collect_ports_scalar(&opposite, &transform, 1, 1, &mut scalar);
        let mut accelerated = Vec::new();
        collect_ports_accelerated(&ports, &transform, 1, 0, &mut accelerated);
        collect_ports_accelerated(&opposite, &transform, 1, 1, &mut accelerated);

        mark_dangling(&mut scalar, 1.0);
        mark_dangling(&mut accelerated, 1.0);
        for (index, (expected, actual)) in scalar.iter().zip(&accelerated).enumerate() {
            assert_eq!(
                actual.dangling, expected.dangling,
                "dangling flag at port {index}"
            );
        }
        assert!(scalar.iter().any(|port| port.dangling));
        assert!(scalar.iter().any(|port| !port.dangling));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn accelerated_dispatch_skips_unsafe_inputs() {
        let ports = oblique_ports(512);
        let transform = oblique_transform();
        assert!(should_accelerate_ports(&ports, &transform));
        assert!(!should_accelerate_ports(&ports[..511], &transform));

        let mut cardinal = ports.clone();
        for (index, port) in cardinal.iter_mut().take(8).enumerate() {
            port.angle = index as f64 * 90.0;
        }
        assert!(!should_accelerate_ports(&cardinal, &transform));

        let mut nonfinite = ports.clone();
        nonfinite[400].angle = f64::NAN;
        assert!(!should_accelerate_ports(&nonfinite, &transform));

        let mut extreme = ports.clone();
        extreme[400].angle = 1.0e9;
        assert!(!should_accelerate_ports(&extreme, &transform));

        let extreme_scale = Transform {
            m: [[1.0e200, 0.0], [0.0, 1.0e200]],
            t: [0.0, 0.0],
        };
        assert!(!should_accelerate_ports(&ports, &extreme_scale));

        let ill_conditioned = Transform {
            m: [[1.0, 1.0], [1.0, 1.0 + 1.0e-12]],
            t: [0.0, 0.0],
        };
        assert!(!should_accelerate_ports(&ports, &ill_conditioned));
    }
}
