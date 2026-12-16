//! Symbols: a drawing plus its ports, parsed from one SVG file.
//!
//! A *symbol* is the static appearance and interface geometry of a component:
//! a set of drawing shapes and a set of ports, each with a position, an
//! outward orientation, a signal direction, a domain and a width. The drawing
//! and the ports live in one SVG so they share a coordinate system and cannot
//! drift apart.
//!
//! Coordinates are *world* units, in the same y-up frame as layouts and GDS:
//! a symbol's SVG `viewBox` (authored y-down) is flipped at parse time, so a
//! port's anchor is in y-up coordinates and its angle is a y-up angle. The SVG
//! `<line>` endpoints carry the anchor and the outward orientation; the

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use include_dir::{include_dir, Dir};

/// The bundled symbol library, embedded at build time from `symbols/`.
static SYMBOL_DIR: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/symbols");

/// A drawing primitive, flattened to a polyline in the symbol's local units.
#[derive(Clone, PartialEq, Debug)]
pub struct Shape {
    /// Filled contour. Adjacent filled contours form a compound path (glyph holes).
    pub filled: bool,
    /// The points, in order.
    pub points: Vec<[f64; 2]>,
    /// Whether the last point joins the first.
    pub closed: bool,
    /// The GDS `(layer, datatype)` a realized polygon came from. A schematic
    /// symbol leaves it unset. The plain layout view paints a layered polygon
    /// the way the layout viewer does.
    ///
    pub layer: Option<crate::LayerKey>,
}

impl Shape {
    /// Bounds `[min, max]`, if it has points.
    #[must_use]
    pub fn bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        let mut seen = false;
        for point in &self.points {
            seen = true;
            for axis in 0..2 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        seen.then_some((min, max))
    }
}

/// A port anchor on a symbol: where a port is drawn, not what it is. The port's
/// own information (its cross-section) lives on the [`PortSpec`]/[`Port`], and
/// they are joined by name.
///
/// [`PortSpec`]: crate::definition::PortSpec
/// [`Port`]: crate::model::Port
#[derive(Clone, PartialEq, Debug)]
pub struct SymbolPort {
    /// Port name.
    pub name: String,
    /// Anchor position, local to the symbol's top-left.
    pub position: [i32; 2],
    /// Outward orientation in degrees (0 = right, 90 = down, 180 = left).
    pub angle: f64,
}

impl SymbolPort {
    /// The anchor offset relative to a symbol placed at `origin`.
    #[must_use]
    pub fn at(&self, origin: [f64; 2]) -> [f64; 2] {
        [
            origin[0] + f64::from(self.position[0]),
            origin[1] + f64::from(self.position[1]),
        ]
    }
}

/// A symbol: a drawing plus its ports, in local schematic units.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Symbol {
    /// Symbol name (the component definition name).
    pub name: String,
    /// The `viewBox` size `[width, height]`.
    pub size: [f64; 2],
    /// Drawing shapes.
    pub drawing: Vec<Shape>,
    /// Port anchors.
    pub ports: Vec<SymbolPort>,
}

impl Symbol {
    /// Looks an anchor up by port name.
    #[must_use]
    pub fn port(&self, name: &str) -> Option<&SymbolPort> {
        self.ports.iter().find(|port| port.name == name)
    }

    /// Bounds of the drawing, if it has any.
    #[must_use]
    pub fn drawing_bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        let mut seen = false;
        for shape in &self.drawing {
            if let Some((lo, hi)) = shape.bounds() {
                seen = true;
                for axis in 0..2 {
                    min[axis] = min[axis].min(lo[axis]);
                    max[axis] = max[axis].max(hi[axis]);
                }
            }
        }
        seen.then_some((min, max))
    }
}

/// Errors from parsing a symbol SVG.
#[derive(Debug, thiserror::Error)]
pub enum SymbolError {
    /// The XML could not be parsed.
    #[error("parsing SVG: {0}")]
    Xml(#[from] roxmltree::Error),
    /// The SVG has no `viewBox` and no `width`/`height`.
    #[error("SVG {0:?} has no viewBox or width/height")]
    MissingSize(String),
    /// An attribute or path was invalid.
    #[error("SVG {0:?}: {1}")]
    Invalid(String, String),
}

/// Parses a symbol from SVG text, in the world's **y-up** convention: the
/// `viewBox` is authored y-down and [`flip_y`] mirrors it at parse time, which
/// is what layout and schematic symbols want.
///
/// # Errors
///
/// Returns [`SymbolError`] if the XML is malformed or the SVG has no usable
/// size.
pub fn parse_svg(name: &str, text: &str) -> Result<Symbol, SymbolError> {
    let (mut symbol, _, _) = parse_with_meta(name, text)?;
    flip_y(&mut symbol);
    Ok(symbol)
}

/// Parses an SVG into a symbol in the screen's **y-down** convention, with no
/// flip — for UI icons painted onto a y-down canvas. Same parse and errors as
/// [`parse_svg`], only the orientation differs.
///
/// # Errors
///
/// Returns [`SymbolError`] if the XML is malformed or the SVG has no usable
/// size.
pub fn parse_svg_screen(name: &str, text: &str) -> Result<Symbol, SymbolError> {
    parse_with_meta(name, text).map(|(symbol, _, _)| symbol)
}

/// Parses a symbol from SVG text without orienting it — the shared body of
/// [`parse_svg`] and [`parse_svg_screen`] — together with the gallery label and
/// category it declares on its root. A symbol is a gallery preset only when it
/// names a category; without one it is just a symbol.
fn parse_with_meta(
    name: &str,
    text: &str,
) -> Result<(Symbol, Option<String>, Option<String>), SymbolError> {
    let document = roxmltree::Document::parse(text)?;
    let root = document.root_element();
    let size = viewbox_size(root).ok_or_else(|| SymbolError::MissingSize(name.to_owned()))?;

    let mut drawing = Vec::new();
    let mut ports = Vec::new();
    for node in root.descendants().filter(roxmltree::Node::is_element) {
        if is_port(node) {
            ports.push(parse_port(name, node)?);
        } else {
            collect_shapes(name, node, &mut drawing)?;
        }
    }
    // A port needs a name to be addressable, and two ports sharing one would
    // make `Symbol::port` silently return only the first.
    let mut seen = BTreeSet::new();
    for port in &ports {
        if port.name.is_empty() {
            return Err(SymbolError::Invalid(
                name.to_owned(),
                "a port has no data-name".to_owned(),
            ));
        }
        if !seen.insert(port.name.clone()) {
            return Err(SymbolError::Invalid(
                name.to_owned(),
                format!("duplicate port name {:?}", port.name),
            ));
        }
    }
    Ok((
        Symbol {
            name: name.to_owned(),
            size,
            drawing,
            ports,
        },
        root.attribute("data-label").map(str::to_owned),
        root.attribute("data-category").map(str::to_owned),
    ))
}

/// Flips a y-down symbol into **y-up** coordinates — the world convention used
/// by layouts and GDS. The SVG `viewBox` (and the synthetic fallback) is
/// authored y-down with its origin at the top-left, so construction mirrors each
/// point and port anchor about the symbol's height and negates each port angle.
/// Applied at construction, so the rest of the code sees y-up symbols only.
pub(crate) fn flip_y(symbol: &mut Symbol) {
    let height = symbol.size[1];
    for shape in &mut symbol.drawing {
        for point in &mut shape.points {
            point[1] = height - point[1];
        }
    }
    for port in &mut symbol.ports {
        port.position[1] = (height - f64::from(port.position[1])).round() as i32;
        port.angle = (-port.angle).rem_euclid(360.0);
    }
}

/// The gallery's fixed engineering domains, in display order.
pub const PRESET_CATEGORIES: [&str; 5] = ["Photonics", "Quantum", "RF", "MEMS", "Analog"];

/// One curated, uniquely named gallery entry, read from the symbol's root.
#[derive(Clone, Debug)]
pub struct SymbolPreset {
    pub name: String,
    pub label: String,
    pub category: String,
}

/// The bundled symbol library, parsed once on first use. A malformed bundled
/// symbol panics: it is a build error, not a runtime condition.
#[derive(Debug, Default)]
pub struct SymbolLibrary {
    symbols: BTreeMap<String, Symbol>,
    sources: BTreeMap<String, String>,
    presets: Vec<SymbolPreset>,
}

impl SymbolLibrary {
    /// The library embedded into the binary from `symbols/`.
    #[must_use]
    pub fn embedded() -> &'static SymbolLibrary {
        static LIBRARY: OnceLock<SymbolLibrary> = OnceLock::new();
        LIBRARY.get_or_init(|| {
            let mut library = SymbolLibrary::default();
            for file in SYMBOL_DIR.files() {
                if file.path().extension().and_then(|ext| ext.to_str()) != Some("svg") {
                    continue;
                }
                let name = file
                    .path()
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .expect("symbol file has a name")
                    .to_owned();
                let text = file.contents_utf8().expect("symbol is UTF-8");
                let (mut symbol, label, category) = parse_with_meta(&name, text)
                    .unwrap_or_else(|error| panic!("bundled symbol {name}: {error}"));
                flip_y(&mut symbol);
                library.insert(symbol, text.to_owned());
                // Gallery membership is in the symbol: a root `data-category`
                // makes it a preset, and a matching `data-label` names it.
                if let Some(category) = category {
                    assert!(
                        PRESET_CATEGORIES.contains(&category.as_str()),
                        "symbol {name} has unknown category {category:?}"
                    );
                    let label = label.unwrap_or_else(|| name.clone());
                    assert!(!label.is_empty(), "symbol {name} has an empty label");
                    library.presets.push(SymbolPreset {
                        name,
                        label,
                        category,
                    });
                }
            }
            // The gallery is label-sorted; the editor groups it by category.
            library.presets.sort_by_key(|a| a.label.to_lowercase());
            library
        })
    }

    /// Looks a symbol up by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Symbol> {
        self.symbols.get(name)
    }

    /// The raw SVG source of a symbol, used for content hashing.
    #[must_use]
    pub fn source(&self, name: &str) -> Option<&str> {
        self.sources.get(name).map(String::as_str)
    }

    /// Curated gallery entries; aliases are never shown as duplicate presets.
    pub fn presets(&self) -> &[SymbolPreset] {
        &self.presets
    }

    /// The symbol names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.symbols.keys().map(String::as_str)
    }

    /// Whether the library is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    /// Inserts a parsed symbol and its source.
    pub fn insert(&mut self, symbol: Symbol, source: String) {
        self.sources.insert(symbol.name.clone(), source);
        self.symbols.insert(symbol.name.clone(), symbol);
    }
}

/// One port as the order check sees it: its name, its world **y-up** position
/// and its y-up outward angle. Positions are only ever compared among
/// themselves, so a layout's database units and a symbol's local units are both
/// fine.
#[derive(Clone, Debug, PartialEq)]
pub struct PortAnchor {
    /// Port name (the join between a layout port and a symbol anchor).
    pub name: String,
    /// Position, y-up. Only the ordering within one anchor set is read.
    pub position: [f64; 2],
    /// Outward direction in degrees counter-clockwise.
    pub angle: f64,
}

impl PortAnchor {
    /// A symbol anchor as an order-check port.
    #[must_use]
    pub fn from_symbol(port: &SymbolPort) -> Self {
        Self {
            name: port.name.clone(),
            position: port.position.map(f64::from),
            angle: port.angle,
        }
    }
}

/// The four edges a rectangular component draws its ports on, in the clockwise
/// walk order a component is numbered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The right edge (`0`).
    East,
    /// The top edge (`90`).
    North,
    /// The left edge (`180`).
    West,
    /// The bottom edge (`270`).
    South,
}

impl Side {
    /// The edge an outward angle points along, snapping to the nearest quarter
    /// turn.
    #[must_use]
    pub fn of(angle: f64) -> Self {
        match ((angle / 90.0).round() as i64).rem_euclid(4) {
            0 => Self::East,
            1 => Self::North,
            2 => Self::West,
            _ => Self::South,
        }
    }

    /// The edge's name, for a mismatch message.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::East => "east",
            Self::North => "north",
            Self::West => "west",
            Self::South => "south",
        }
    }

    /// Where the edge falls in a clockwise walk that starts on the west edge
    /// and runs `west -> north -> east -> south`.
    fn clockwise_rank(self) -> u8 {
        match self {
            Self::West => 0,
            Self::North => 1,
            Self::East => 2,
            Self::South => 3,
        }
    }

    /// The coordinate a clockwise walk advances along on this edge: upward on
    /// the left edge, rightward on the top, downward on the right and leftward
    /// on the bottom.
    fn clockwise_position(self, position: [f64; 2]) -> f64 {
        match self {
            Self::West => position[1],
            Self::North => position[0],
            Self::East => -position[1],
            Self::South => -position[0],
        }
    }
}

/// The port names in the order a **clockwise** walk meets them, starting at the
/// bottom of the west edge. Ports sharing an edge are ordered along it by their
/// position, so the result is the canonical clockwise numbering a layout and a
/// symbol must agree on.
#[must_use]
pub fn clockwise_port_order(ports: &[PortAnchor]) -> Vec<String> {
    let mut ordered: Vec<(&PortAnchor, u8, f64)> = ports
        .iter()
        .map(|port| {
            let side = Side::of(port.angle);
            (
                port,
                side.clockwise_rank(),
                side.clockwise_position(port.position),
            )
        })
        .collect();
    // Ascending scans and a stable sort keep equal positions in input order,
    // so a degenerate anchor set does not shuffle between the two sides.
    ordered.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    ordered
        .into_iter()
        .map(|(port, _, _)| port.name.clone())
        .collect()
}

/// Compares a layout's ports with the anchors of the symbol it declares, matched
/// by name, and returns one message per disagreement (empty when they agree).
///
/// The port-name sets must match exactly. Missing or extra symbol anchors are
/// disagreements, including when the two interfaces share no names.
#[must_use]
pub fn layout_symbol_mismatches(layout: &[PortAnchor], symbol: &Symbol) -> Vec<String> {
    let anchors: BTreeMap<&str, &SymbolPort> = symbol
        .ports
        .iter()
        .map(|port| (port.name.as_str(), port))
        .collect();
    let shared: Vec<&PortAnchor> = layout
        .iter()
        .filter(|port| anchors.contains_key(port.name.as_str()))
        .collect();
    let layout_names: BTreeSet<&str> = layout.iter().map(|port| port.name.as_str()).collect();
    let symbol_names: BTreeSet<&str> = anchors.keys().copied().collect();
    let mut mismatches = Vec::new();
    for name in layout_names.difference(&symbol_names) {
        mismatches.push(format!("{name}: missing from symbol"));
    }
    for name in symbol_names.difference(&layout_names) {
        mismatches.push(format!("{name}: extra symbol anchor (absent from layout)"));
    }
    let symbol_anchors: Vec<PortAnchor> = shared
        .iter()
        .map(|port| PortAnchor::from_symbol(anchors[port.name.as_str()]))
        .collect();
    let layout_shared: Vec<PortAnchor> = shared.iter().map(|port| (*port).clone()).collect();

    for (layout, symbol) in layout_shared.iter().zip(&symbol_anchors) {
        let (layout_side, symbol_side) = (Side::of(layout.angle), Side::of(symbol.angle));
        if layout_side != symbol_side {
            mismatches.push(format!(
                "{}: layout faces {}, symbol faces {}",
                layout.name,
                layout_side.name(),
                symbol_side.name()
            ));
        }
    }
    let layout_order = clockwise_port_order(&layout_shared);
    let symbol_order = clockwise_port_order(&symbol_anchors);
    if layout_order != symbol_order {
        mismatches.push(format!(
            "clockwise order: layout {:?}, symbol {:?}",
            layout_order, symbol_order
        ));
    }
    mismatches
}

fn is_port(node: roxmltree::Node) -> bool {
    node.attribute("class")
        .is_some_and(|class| class.split_whitespace().any(|token| token == "port"))
}

fn viewbox_size(node: roxmltree::Node) -> Option<[f64; 2]> {
    if let Some(viewbox) = node.attribute("viewBox") {
        let parts: Vec<f64> = viewbox
            .split_whitespace()
            .filter_map(|part| part.parse::<f64>().ok())
            .collect();
        if parts.len() == 4 {
            return Some([parts[2], parts[3]]);
        }
    }
    let width = node.attribute("width")?.parse::<f64>().ok()?;
    let height = node.attribute("height")?.parse::<f64>().ok()?;
    Some([width, height])
}

fn attr(name: &str, node: roxmltree::Node, key: &str) -> Result<f64, SymbolError> {
    node.attribute(key)
        .ok_or_else(|| SymbolError::Invalid(name.to_owned(), format!("missing {key}")))?
        .parse::<f64>()
        .map_err(|_| SymbolError::Invalid(name.to_owned(), format!("bad {key}")))
}

fn attr_or(_name: &str, node: roxmltree::Node, key: &str, default: f64) -> f64 {
    node.attribute(key)
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(default)
}

fn parse_port(name: &str, node: roxmltree::Node) -> Result<SymbolPort, SymbolError> {
    if !node.has_tag_name("line") {
        return Err(SymbolError::Invalid(
            name.to_owned(),
            "a port must be a <line>".to_owned(),
        ));
    }
    let anchor = [attr(name, node, "x1")?, attr(name, node, "y1")?];
    let tip = [
        attr_or(name, node, "x2", anchor[0]),
        attr_or(name, node, "y2", anchor[1]),
    ];
    let port_name = node.attribute("data-name").unwrap_or("").to_owned();
    Ok(SymbolPort {
        name: port_name,
        position: anchor.map(|value| value.round() as i32),
        angle: match node.attribute("data-angle") {
            Some(value) => {
                let angle = value.parse::<f64>().map_err(|_| {
                    SymbolError::Invalid(name.to_owned(), "invalid port angle".into())
                })?;
                if !angle.is_finite() {
                    return Err(SymbolError::Invalid(
                        name.to_owned(),
                        "port angle must be finite".into(),
                    ));
                }
                angle.rem_euclid(360.)
            }
            None => snap_angle(tip[0] - anchor[0], tip[1] - anchor[1]),
        },
    })
}

/// Snaps an outward vector to the nearest multiple of 90 degrees.
fn snap_angle(dx: f64, dy: f64) -> f64 {
    if dx == 0.0 && dy == 0.0 {
        return 0.0;
    }
    let degrees = dy.atan2(dx).to_degrees().rem_euclid(360.0);
    (degrees / 90.0).round().rem_euclid(4.0) * 90.0
}

fn collect_shapes(
    name: &str,
    node: roxmltree::Node,
    out: &mut Vec<Shape>,
) -> Result<(), SymbolError> {
    if node.has_tag_name("path") {
        if let Some(data) = node.attribute("d") {
            let mut shapes = parse_path(name, data)?;
            if node.attribute("data-gdsf-fill") == Some("true") {
                for shape in &mut shapes {
                    shape.filled = true;
                }
            }
            out.extend(shapes);
        }
    } else if node.has_tag_name("line") {
        out.push(Shape {
            layer: None,
            filled: false,
            points: vec![
                [attr(name, node, "x1")?, attr(name, node, "y1")?],
                [attr(name, node, "x2")?, attr(name, node, "y2")?],
            ],
            closed: false,
        });
    } else if node.has_tag_name("rect") {
        let x = attr_or(name, node, "x", 0.0);
        let y = attr_or(name, node, "y", 0.0);
        let w = attr(name, node, "width")?;
        let h = attr(name, node, "height")?;
        out.push(Shape {
            layer: None,
            filled: false,
            points: vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            closed: true,
        });
    } else if node.has_tag_name("circle") {
        let centre = [
            attr_or(name, node, "cx", 0.0),
            attr_or(name, node, "cy", 0.0),
        ];
        let radius = attr(name, node, "r")?;
        out.push(sample_circle(centre, radius));
    } else if node.has_tag_name("polygon") || node.has_tag_name("polyline") {
        let closed = node.has_tag_name("polygon");
        if let Some(points) = node.attribute("points") {
            let numbers = parse_numbers(name, points)?;
            let points: Vec<[f64; 2]> = numbers
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| [pair[0], pair[1]])
                .collect();
            if points.len() >= 2 {
                out.push(Shape {
                    layer: None,
                    filled: false,
                    points,
                    closed,
                });
            }
        }
    }
    Ok(())
}

fn sample_circle(centre: [f64; 2], radius: f64) -> Shape {
    let segments = 32;
    let points = (0..segments)
        .map(|index| {
            let angle = index as f64 / segments as f64 * std::f64::consts::TAU;
            [
                centre[0] + radius * angle.cos(),
                centre[1] + radius * angle.sin(),
            ]
        })
        .collect();
    Shape {
        filled: false,
        points,
        closed: true,
        layer: None,
    }
}

#[derive(Clone, Copy)]
enum Token {
    Command(char),
    Number(f64),
}

fn tokenize(name: &str, data: &str) -> Result<Vec<Token>, SymbolError> {
    let bytes = data.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_whitespace() || byte == b',' {
            index += 1;
            continue;
        }
        if byte.is_ascii_alphabetic() {
            tokens.push(Token::Command(byte as char));
            index += 1;
            continue;
        }
        let start = index;
        if byte == b'+' || byte == b'-' {
            index += 1;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index < bytes.len() && bytes[index] == b'.' {
            index += 1;
            while index < bytes.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
        }
        if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
            index += 1;
            if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
                index += 1;
            }
            while index < bytes.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
        }
        let text = &data[start..index];
        let value = text
            .parse::<f64>()
            .map_err(|_| SymbolError::Invalid(name.to_owned(), format!("bad number {text:?}")))?;
        tokens.push(Token::Number(value));
    }
    Ok(tokens)
}

fn parse_numbers(name: &str, data: &str) -> Result<Vec<f64>, SymbolError> {
    tokenize(name, data).map(|tokens| {
        tokens
            .into_iter()
            .filter_map(|token| match token {
                Token::Number(value) => Some(value),
                Token::Command(_) => None,
            })
            .collect()
    })
}

fn flush(current: &mut Vec<[f64; 2]>, closed: bool, out: &mut Vec<Shape>) {
    if current.len() >= 2 {
        out.push(Shape {
            layer: None,
            filled: false,
            points: std::mem::take(current),
            closed,
        });
    } else {
        current.clear();
    }
}

#[allow(clippy::too_many_lines)]
fn parse_path(name: &str, data: &str) -> Result<Vec<Shape>, SymbolError> {
    let tokens = tokenize(name, data)?;
    let mut out: Vec<Shape> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut position = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    let mut control: Option<[f64; 2]> = None;
    let mut command = ' ';
    let mut index = 0;

    let number = |index: &mut usize| -> Result<f64, SymbolError> {
        match tokens.get(*index) {
            Some(Token::Number(value)) => {
                *index += 1;
                Ok(*value)
            }
            _ => Err(SymbolError::Invalid(
                name.to_owned(),
                "expected a number in path".to_owned(),
            )),
        }
    };
    let point =
        |index: &mut usize, relative: bool, position: [f64; 2]| -> Result<[f64; 2], SymbolError> {
            let x = number(index)?;
            let y = number(index)?;
            Ok(if relative {
                [position[0] + x, position[1] + y]
            } else {
                [x, y]
            })
        };

    while index < tokens.len() {
        if let Token::Command(next) = tokens[index] {
            command = next;
            index += 1;
            if command == 'Z' || command == 'z' {
                let close = std::mem::take(&mut current);
                if close.len() >= 2 {
                    out.push(Shape {
                        layer: None,
                        filled: false,
                        points: close,
                        closed: true,
                    });
                }
                position = start;
                command = ' ';
                continue;
            }
            continue;
        }
        let relative = command.is_ascii_lowercase();
        match command.to_ascii_uppercase() {
            'M' => {
                position = point(&mut index, relative, position)?;
                start = position;
                flush(&mut current, false, &mut out);
                current.push(position);
                control = None;
                command = if relative { 'l' } else { 'L' };
            }
            'L' => {
                position = point(&mut index, relative, position)?;
                current.push(position);
                control = None;
            }
            'H' => {
                let x = number(&mut index)?;
                position = [if relative { position[0] + x } else { x }, position[1]];
                current.push(position);
                control = None;
            }
            'V' => {
                let y = number(&mut index)?;
                position = [position[0], if relative { position[1] + y } else { y }];
                current.push(position);
                control = None;
            }
            'C' => {
                let c1 = point(&mut index, relative, position)?;
                let c2 = point(&mut index, relative, position)?;
                let end = point(&mut index, relative, position)?;
                current.extend(sample_cubic(position, c1, c2, end, 16));
                position = end;
                control = Some(c2);
            }
            'S' => {
                let c1 = control.map_or(position, |last| {
                    [2.0 * position[0] - last[0], 2.0 * position[1] - last[1]]
                });
                let c2 = point(&mut index, relative, position)?;
                let end = point(&mut index, relative, position)?;
                current.extend(sample_cubic(position, c1, c2, end, 16));
                position = end;
                control = Some(c2);
            }
            'Q' => {
                let c1 = point(&mut index, relative, position)?;
                let end = point(&mut index, relative, position)?;
                current.extend(sample_quad(position, c1, end, 16));
                position = end;
                control = Some(c1);
            }
            'T' => {
                let c1 = control.map_or(position, |last| {
                    [2.0 * position[0] - last[0], 2.0 * position[1] - last[1]]
                });
                let end = point(&mut index, relative, position)?;
                current.extend(sample_quad(position, c1, end, 16));
                position = end;
                control = Some(c1);
            }
            'A' => {
                let rx = number(&mut index)?;
                let ry = number(&mut index)?;
                let phi = number(&mut index)?;
                let large = number(&mut index)? != 0.0;
                let sweep = number(&mut index)? != 0.0;
                let end = point(&mut index, relative, position)?;
                current.extend(sample_arc(position, end, rx, ry, phi, large, sweep, 24));
                position = end;
                control = None;
            }
            _ => {
                return Err(SymbolError::Invalid(
                    name.to_owned(),
                    format!("unsupported path command {command:?}"),
                ));
            }
        }
    }
    flush(&mut current, false, &mut out);
    Ok(out)
}

fn sample_quad(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], segments: usize) -> Vec<[f64; 2]> {
    (1..=segments)
        .map(|index| {
            let t = index as f64 / segments as f64;
            let u = 1.0 - t;
            [
                u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
            ]
        })
        .collect()
}

fn sample_cubic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    segments: usize,
) -> Vec<[f64; 2]> {
    (1..=segments)
        .map(|index| {
            let t = index as f64 / segments as f64;
            let u = 1.0 - t;
            [
                u * u * u * p0[0]
                    + 3.0 * u * u * t * p1[0]
                    + 3.0 * u * t * t * p2[0]
                    + t * t * t * p3[0],
                u * u * u * p0[1]
                    + 3.0 * u * u * t * p1[1]
                    + 3.0 * u * t * t * p2[1]
                    + t * t * t * p3[1],
            ]
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn sample_arc(
    p0: [f64; 2],
    p1: [f64; 2],
    rx: f64,
    ry: f64,
    phi_degrees: f64,
    large: bool,
    sweep: bool,
    segments: usize,
) -> Vec<[f64; 2]> {
    if p0 == p1 {
        // SVG omits an arc whose endpoints coincide.
        return Vec::new();
    }
    if rx == 0.0 || ry == 0.0 {
        // A zero radius degrades to a straight line to the endpoint.
        return vec![p1];
    }
    let phi = phi_degrees.to_radians();
    let (cos_phi, sin_phi) = (phi.cos(), phi.sin());
    let dx = (p0[0] - p1[0]) / 2.0;
    let dy = (p0[1] - p1[1]) / 2.0;
    let x1 = cos_phi * dx + sin_phi * dy;
    let y1 = -sin_phi * dx + cos_phi * dy;

    let mut rx = rx.abs();
    let mut ry = ry.abs();
    let lambda = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry);
    if lambda > 1.0 {
        let scale = lambda.sqrt();
        rx *= scale;
        ry *= scale;
    }

    let sign = if large != sweep { 1.0 } else { -1.0 };
    let numerator = (rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1).max(0.0);
    let denominator = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    let coefficient = sign * (numerator / denominator).sqrt();
    let cx1 = coefficient * rx * y1 / ry;
    let cy1 = coefficient * -ry * x1 / rx;
    let cx = cos_phi * cx1 - sin_phi * cy1 + (p0[0] + p1[0]) / 2.0;
    let cy = sin_phi * cx1 + cos_phi * cy1 + (p0[1] + p1[1]) / 2.0;

    let angle = |ux: f64, uy: f64, vx: f64, vy: f64| {
        let dot = ux * vx + uy * vy;
        let lengths = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
        let mut value = (dot / lengths).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            value = -value;
        }
        value
    };
    let theta1 = angle(1.0, 0.0, (x1 - cx1) / rx, (y1 - cy1) / ry);
    let mut delta = angle(
        (x1 - cx1) / rx,
        (y1 - cy1) / ry,
        (-x1 - cx1) / rx,
        (-y1 - cy1) / ry,
    );
    if !sweep && delta > 0.0 {
        delta -= std::f64::consts::TAU;
    }
    if sweep && delta < 0.0 {
        delta += std::f64::consts::TAU;
    }

    (1..=segments)
        .map(|index| {
            let t = theta1 + delta * (index as f64 / segments as f64);
            [
                cos_phi * rx * t.cos() - sin_phi * ry * t.sin() + cx,
                sin_phi * rx * t.cos() + cos_phi * ry * t.sin() + cy,
            ]
        })
        .collect()
}
