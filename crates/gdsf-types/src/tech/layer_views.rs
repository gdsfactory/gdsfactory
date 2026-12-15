//! gdsfactory's `LayerViews` / `LayerView` schema.
//!
//! Field for field gdsfactory's pydantic classes: a `layer_views` object keyed
//! by name, each view's `layer`, `fill_color` / `frame_color`, brightnesses,
//! `hatch_pattern`, `line_style`, `width`, `visible`, `transparent`,
//! `layer_in_name` and nested `group_members`. A `LayerViews.model_dump_json()`
//! validates here and our JSON validates in gdsfactory
//! (`LayerViews.model_validate_json`). Unknown fields are preserved in
//! [`LayerView::extra`].
//!

use std::collections::BTreeMap;

use crate::model::LayerKey;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A gdsfactory/KLayout hatch pattern name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hatch {
    /// A flat fill.
    Solid,
    /// No fill.
    Clear,
    /// Outline only.
    Hollow,
    /// A sparse dot grid.
    Dotted,
    /// A coarse dot grid.
    CoarselyDotted,
    /// A light dot grid.
    LightlyDotted,
    /// A dense dot grid.
    StronglyDotted,
    /// Single left-leaning diagonals.
    LeftHatched,
    /// Light left-leaning diagonals.
    LightlyLeftHatched,
    /// Strong left-leaning diagonals.
    StronglyLeftHatched,
    /// Dense left-leaning diagonals.
    LeftHatchedDense,
    /// Strong, dense left-leaning diagonals.
    StronglyLeftHatchedDense,
    /// Single right-leaning diagonals.
    RightHatched,
    /// Light right-leaning diagonals.
    LightlyRightHatched,
    /// Strong right-leaning diagonals.
    StronglyRightHatched,
    /// Dense right-leaning diagonals.
    RightHatchedDense,
    /// Strong, dense right-leaning diagonals.
    StronglyRightHatchedDense,
    /// Diagonals in both directions.
    CrossHatched,
    /// Light crossed diagonals.
    LightlyCrossHatched,
    /// Strong crossed diagonals.
    StronglyCrossHatched,
}

impl Hatch {
    /// Every pattern, in a stable order.
    pub const ALL: [Hatch; 20] = [
        Hatch::Solid,
        Hatch::Clear,
        Hatch::Hollow,
        Hatch::Dotted,
        Hatch::CoarselyDotted,
        Hatch::LightlyDotted,
        Hatch::StronglyDotted,
        Hatch::LeftHatched,
        Hatch::LightlyLeftHatched,
        Hatch::StronglyLeftHatched,
        Hatch::LeftHatchedDense,
        Hatch::StronglyLeftHatchedDense,
        Hatch::RightHatched,
        Hatch::LightlyRightHatched,
        Hatch::StronglyRightHatched,
        Hatch::RightHatchedDense,
        Hatch::StronglyRightHatchedDense,
        Hatch::CrossHatched,
        Hatch::LightlyCrossHatched,
        Hatch::StronglyCrossHatched,
    ];

    /// The KLayout/gdsfactory name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Hatch::Solid => "solid",
            Hatch::Clear => "clear",
            Hatch::Hollow => "hollow",
            Hatch::Dotted => "dotted",
            Hatch::CoarselyDotted => "coarsely dotted",
            Hatch::LightlyDotted => "lightly dotted",
            Hatch::StronglyDotted => "strongly dotted",
            Hatch::LeftHatched => "left-hatched",
            Hatch::LightlyLeftHatched => "lightly left-hatched",
            Hatch::StronglyLeftHatched => "strongly left-hatched",
            Hatch::LeftHatchedDense => "left-hatched dense",
            Hatch::StronglyLeftHatchedDense => "strongly left-hatched dense",
            Hatch::RightHatched => "right-hatched",
            Hatch::LightlyRightHatched => "lightly right-hatched",
            Hatch::StronglyRightHatched => "strongly right-hatched",
            Hatch::RightHatchedDense => "right-hatched dense",
            Hatch::StronglyRightHatchedDense => "strongly right-hatched dense",
            Hatch::CrossHatched => "cross-hatched",
            Hatch::LightlyCrossHatched => "lightly cross-hatched",
            Hatch::StronglyCrossHatched => "strongly cross-hatched",
        }
    }

    /// The pattern with the given name, if any.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        Hatch::ALL.into_iter().find(|hatch| hatch.name() == name)
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_true(value: &bool) -> bool {
    *value
}

fn is_zero(value: &i32) -> bool {
    *value == 0
}

fn default_true() -> bool {
    true
}

/// One layer's look, as gdsfactory's `LayerView`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerView {
    /// Free-form info (gdsfactory's `info`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub info: Option<String>,
    /// The `(layer, datatype)` pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<[i32; 2]>,
    /// Display the name as `name layer/datatype`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub layer_in_name: bool,
    /// The frame colour (a hex string or a CSS name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_color: Option<Value>,
    /// The fill colour (a hex string or a CSS name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill_color: Option<Value>,
    /// Frame brightness.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub frame_brightness: i32,
    /// Fill brightness.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub fill_brightness: i32,
    /// The hatch pattern, by name or as a custom-pattern object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hatch_pattern: Option<Value>,
    /// The line style, by name or as a custom-style object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_style: Option<Value>,
    /// Whether the layer is valid (KLayout editor only).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub valid: bool,
    /// Whether the layer is drawn.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub visible: bool,
    /// Whether the fill is transparent.
    #[serde(default, skip_serializing_if = "is_false")]
    pub transparent: bool,
    /// The frame line width in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<i32>,
    /// Whether the entry is marked (KLayout editor only).
    #[serde(default, skip_serializing_if = "is_false")]
    pub marked: bool,
    /// Whether boxes are drawn with a diagonal cross (KLayout editor only).
    #[serde(default, skip_serializing_if = "is_false")]
    pub xfill: bool,
    /// The animation mode (KLayout editor only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub animation: i32,
    /// Nested member views.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub group_members: BTreeMap<String, LayerView>,
    /// Everything else (`name`, custom fields, …), preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for LayerView {
    fn default() -> Self {
        Self {
            info: None,
            layer: None,
            layer_in_name: false,
            frame_color: None,
            fill_color: None,
            frame_brightness: 0,
            fill_brightness: 0,
            hatch_pattern: None,
            line_style: None,
            valid: true,
            visible: true,
            transparent: false,
            width: None,
            marked: false,
            xfill: false,
            animation: 0,
            group_members: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

impl LayerView {
    /// The concrete `(layer, datatype)` key, if the view names one.
    #[must_use]
    pub fn layer_key(&self) -> Option<LayerKey> {
        self.layer
            .map(|[layer, datatype]| LayerKey::new(layer as i16, datatype as i16))
    }

    /// The fill colour as RGB, if the view has a parseable one. A gdsfactory
    /// `color` alias (which sets both) is honoured when fill/frame are absent.
    #[must_use]
    pub fn fill_rgb(&self) -> Option<[u8; 3]> {
        self.fill_color
            .as_ref()
            .and_then(color_rgb)
            .or_else(|| self.extra.get("color").and_then(color_rgb))
    }

    /// The frame colour as RGB, if the view has a parseable one. A gdsfactory
    /// `color` alias (which sets both) is honoured when fill/frame are absent.
    #[must_use]
    pub fn frame_rgb(&self) -> Option<[u8; 3]> {
        self.frame_color
            .as_ref()
            .and_then(color_rgb)
            .or_else(|| self.extra.get("color").and_then(color_rgb))
    }

    /// The hatch pattern, when the view names a known one.
    #[must_use]
    pub fn hatch(&self) -> Option<Hatch> {
        self.hatch_pattern
            .as_ref()
            .and_then(Value::as_str)
            .and_then(Hatch::from_name)
    }

    /// The hatch pattern's name, when the view names one.
    #[must_use]
    pub fn hatch_name(&self) -> Option<&str> {
        self.hatch_pattern.as_ref().and_then(Value::as_str)
    }
}

/// The project's layer views, as gdsfactory's `LayerViews`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerViews {
    /// The views, keyed by name.
    #[serde(default)]
    pub layer_views: BTreeMap<String, LayerView>,
    /// Custom dither patterns, preserved.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_dither_patterns: BTreeMap<String, Value>,
    /// Custom line styles, preserved.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_line_styles: BTreeMap<String, Value>,
    /// Everything else (`layers`, …), preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl LayerViews {
    /// The views, in name order.
    pub fn views(&self) -> impl Iterator<Item = (&String, &LayerView)> {
        self.layer_views.iter()
    }

    /// The number of views.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layer_views.len()
    }

    /// Whether there are no views.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layer_views.is_empty()
    }

    /// The view named `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&LayerView> {
        self.layer_views.get(name)
    }

    /// The first view for a `(layer, datatype)` key.
    #[must_use]
    pub fn get_by_key(&self, key: LayerKey) -> Option<&LayerView> {
        self.layer_views
            .values()
            .find(|view| view.layer_key() == Some(key))
    }

    /// Inserts or replaces a view.
    pub fn set(&mut self, name: String, view: LayerView) {
        self.layer_views.insert(name, view);
    }

    /// Removes a view.
    pub fn remove(&mut self, name: &str) {
        self.layer_views.remove(name);
    }

    /// Parses a gdsfactory-style layer-views JSON document.
    ///
    /// # Errors
    ///
    /// Returns why the JSON is not layer views.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|error| error.to_string())
    }

    /// Serialises the views as gdsfactory-style JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Parses a gdsfactory colour: `#rrggbb`, `#rgb`, `r,g,b`, or a CSS name.
#[must_use]
pub fn color_rgb(value: &Value) -> Option<[u8; 3]> {
    let text = value.as_str()?.trim();
    if let Some(hex) = text.strip_prefix('#') {
        return match hex.len() {
            6 => Some([
                u8::from_str_radix(&hex[0..2], 16).ok()?,
                u8::from_str_radix(&hex[2..4], 16).ok()?,
                u8::from_str_radix(&hex[4..6], 16).ok()?,
            ]),
            3 => {
                let channel = |c: &str| u8::from_str_radix(c, 16).ok().map(|v| v * 17);
                Some([
                    channel(&hex[0..1])?,
                    channel(&hex[1..2])?,
                    channel(&hex[2..3])?,
                ])
            }
            _ => None,
        };
    }
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    if parts.len() == 3 {
        let channel = |index: usize| parts[index].parse::<u8>().ok();
        return Some([channel(0)?, channel(1)?, channel(2)?]);
    }
    named_color(&text.to_ascii_lowercase())
}

/// A small CSS colour table, enough for gdsfactory's own layer views.
fn named_color(name: &str) -> Option<[u8; 3]> {
    Some(match name {
        "black" => [0, 0, 0],
        "white" => [255, 255, 255],
        "red" => [255, 0, 0],
        "green" => [0, 128, 0],
        "blue" => [0, 0, 255],
        "cyan" | "aqua" => [0, 255, 255],
        "magenta" | "fuchsia" => [255, 0, 255],
        "yellow" => [255, 255, 0],
        "gray" | "grey" => [128, 128, 128],
        "silver" => [192, 192, 192],
        "maroon" => [128, 0, 0],
        "olive" => [128, 128, 0],
        "lime" => [0, 255, 0],
        "teal" => [0, 128, 128],
        "navy" => [0, 0, 128],
        "purple" => [128, 0, 128],
        "pink" => [255, 192, 203],
        "orange" => [255, 165, 0],
        "brown" => [165, 42, 42],
        "gold" => [255, 215, 0],
        "khaki" => [240, 230, 140],
        "violet" => [238, 130, 238],
        "indigo" => [75, 0, 130],
        "lightgray" | "lightgrey" => [211, 211, 211],
        "darkgray" | "darkgrey" => [169, 169, 169],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_gpdk_shape() {
        let text = r##"{
            "layer_views": {
                "Waveguide": {"layer": [1, 0], "hatch_pattern": "dotted",
                              "width": 1, "color": "#ff9d9d"},
                "WGCLAD": {"layer": [111, 0], "layer_in_name": true,
                           "visible": false, "color": "silver"},
                "Doping": {"group_members": {"N": {"layer": [20, 0], "color": "red"}}}
            }
        }"##;
        let views = LayerViews::from_json(text).expect("views");
        assert_eq!(views.len(), 3);
        let wg = views.get("Waveguide").expect("Waveguide");
        // `color` is a gdsfactory `LayerView.__init__` alias, not a field; it is
        // preserved but the frame/fill colours are the modelled ones.
        assert_eq!(wg.hatch(), Some(Hatch::Dotted));
        assert_eq!(wg.layer_key(), Some(LayerKey::new(1, 0)));
        assert!(!views.get("WGCLAD").unwrap().visible);
        assert!(views.get("WGCLAD").unwrap().layer_in_name);
        assert_eq!(
            views.get("Doping").unwrap().group_members["N"].layer_key(),
            Some(LayerKey::new(20, 0))
        );
    }

    #[test]
    fn round_trips_and_keeps_unknown_fields() {
        let text = r##"{"layer_views": {"A": {"layer": [3, 1], "fill_color": "#ff8800",
                                              "marked": true, "info": "x"}}}"##;
        let views = LayerViews::from_json(text).expect("views");
        let back = LayerViews::from_json(&views.to_json()).expect("round trip");
        let a = back.get("A").expect("A");
        assert_eq!(a.fill_rgb(), Some([255, 136, 0]));
        assert!(a.marked);
        assert_eq!(a.info.as_deref(), Some("x"));
    }

    #[test]
    fn colour_forms() {
        assert_eq!(
            color_rgb(&serde_json::json!("#ff8800")),
            Some([255, 136, 0])
        );
        assert_eq!(color_rgb(&serde_json::json!("#f80")), Some([255, 136, 0]));
        assert_eq!(
            color_rgb(&serde_json::json!("255,136,0")),
            Some([255, 136, 0])
        );
        assert_eq!(
            color_rgb(&serde_json::json!("silver")),
            Some([192, 192, 192])
        );
        assert_eq!(color_rgb(&serde_json::json!("nope")), None);
    }

    /// A real gdsfactory dump of the generic tech parses.
    ///
    /// Kept as this crate's own fixture: the demo project declares its tech in
    /// Python now,
    /// so there is no checked-in project file to point at.
    #[test]
    fn parses_a_gdsfactory_views_dump() {
        let text = include_str!("../../tests/data/gdsfactory_layer_properties.json");
        let views = LayerViews::from_json(text).expect("the demo views");
        assert!(views.len() >= 40);
        assert!(views.get_by_key(LayerKey::new(1, 0)).is_some());
    }
}
