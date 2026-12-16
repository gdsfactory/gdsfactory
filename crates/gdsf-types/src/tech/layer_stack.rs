//! gdsfactory's `LayerStack` / `LayerLevel` schema.
//!
//! The model is field for field gdsfactory's pydantic classes, so a
//! `LayerStack.model_dump_json()` validates here and our JSON validates in
//! gdsfactory (`LayerStack.model_validate_json`). Fields we do not model are
//! kept in [`LayerLevel::extra`], so an editor never drops a value a newer
//! gdsfactory wrote.
//!
//! A `layer` is gdsfactory's `BroadLayer`: a `LogicalLayer` (a `LayerSpec`),
//! a `DerivedLayer` (a boolean expression over other layers), or the bare
//! `LayerSpec` (`[l, d]`, an integer, or a name). We write the compact forms
//! (`[l, d]` and `{ "layer1": …, "layer2": …, "operation": … }`), which
//! gdsfactory validates, and accept its full nested `sizings_*` form.
//!

use std::collections::BTreeMap;

use crate::model::LayerKey;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A layer reference: an integer, a `(layer, datatype)` pair, or a name.
///
/// A name resolves through a layer map, which gdsfactory10 does not carry; a level
/// with a name is kept (and round-trips) but does not resolve to a key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayerSpec {
    /// A `(layer, datatype)` pair.
    Pair([i32; 2]),
    /// A layer number, datatype 0.
    Int(i32),
    /// A layer name, resolved through a layer map.
    Name(String),
}

impl LayerSpec {
    /// The concrete `(layer, datatype)` key, if the spec is numeric.
    #[must_use]
    pub fn as_key(&self) -> Option<LayerKey> {
        match self {
            LayerSpec::Pair([layer, datatype]) => {
                Some(LayerKey::new(*layer as i16, *datatype as i16))
            }
            LayerSpec::Int(layer) => Some(LayerKey::new(*layer as i16, 0)),
            LayerSpec::Name(_) => None,
        }
    }
}

fn default_sizings_x() -> Vec<i32> {
    vec![0]
}

fn default_sizings_y() -> Vec<i32> {
    vec![0]
}

fn default_sizings_mode() -> Vec<i32> {
    vec![2]
}

fn is_default_sizings_x(value: &[i32]) -> bool {
    value == [0]
}

fn is_default_sizings_y(value: &[i32]) -> bool {
    value == [0]
}

fn is_default_sizings_mode(value: &[i32]) -> bool {
    value == [2]
}

/// A concrete GDS layer, as gdsfactory's `LogicalLayer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalLayer {
    /// The layer.
    pub layer: LayerSpec,
    /// Sizing x offsets (gdsfactory `sizings_xoffsets`), carried.
    #[serde(
        default = "default_sizings_x",
        skip_serializing_if = "is_default_sizings_x"
    )]
    pub sizings_xoffsets: Vec<i32>,
    /// Sizing y offsets (gdsfactory `sizings_yoffsets`), carried.
    #[serde(
        default = "default_sizings_y",
        skip_serializing_if = "is_default_sizings_y"
    )]
    pub sizings_yoffsets: Vec<i32>,
    /// Sizing modes (gdsfactory `sizings_modes`), carried.
    #[serde(
        default = "default_sizings_mode",
        skip_serializing_if = "is_default_sizings_mode"
    )]
    pub sizings_modes: Vec<i32>,
}

impl LogicalLayer {
    /// A logical layer with no sizing.
    #[must_use]
    pub fn new(layer: LayerSpec) -> Self {
        Self {
            layer,
            sizings_xoffsets: default_sizings_x(),
            sizings_yoffsets: default_sizings_y(),
            sizings_modes: default_sizings_mode(),
        }
    }
}

impl From<LayerSpec> for LogicalLayer {
    fn from(layer: LayerSpec) -> Self {
        Self::new(layer)
    }
}

/// A boolean operation, as gdsfactory's `DerivedLayer.operation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    /// Intersection.
    And,
    /// Union.
    Or,
    /// Symmetric difference.
    Xor,
    /// Difference (`layer1` minus `layer2`).
    Not,
}

/// A boolean expression over two layers, as gdsfactory's `DerivedLayer`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedLayer {
    /// The left operand.
    pub layer1: Box<BroadLayer>,
    /// The right operand.
    pub layer2: Box<BroadLayer>,
    /// The operation.
    pub operation: Operation,
    /// Sizing x offsets, carried.
    #[serde(
        default = "default_sizings_x",
        skip_serializing_if = "is_default_sizings_x"
    )]
    pub sizings_xoffsets: Vec<i32>,
    /// Sizing y offsets, carried.
    #[serde(
        default = "default_sizings_y",
        skip_serializing_if = "is_default_sizings_y"
    )]
    pub sizings_yoffsets: Vec<i32>,
    /// Sizing modes, carried.
    #[serde(
        default = "default_sizings_mode",
        skip_serializing_if = "is_default_sizings_mode"
    )]
    pub sizings_modes: Vec<i32>,
}

/// gdsfactory's `BroadLayer`: a logical layer, a derived layer, or a bare spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BroadLayer {
    /// A logical layer (a bare `LayerSpec` is also accepted).
    Logical(LogicalLayer),
    /// A boolean expression.
    Derived(Box<DerivedLayer>),
    /// A bare `LayerSpec`.
    Spec(LayerSpec),
}

impl BroadLayer {
    /// Every concrete `(layer, datatype)` the expression draws on, recursively.
    /// A name contributes nothing (it has no meaning without a layer map).
    #[must_use]
    pub fn base_keys(&self) -> Vec<LayerKey> {
        let mut keys = Vec::new();
        self.collect_base_keys(&mut keys);
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    fn collect_base_keys(&self, out: &mut Vec<LayerKey>) {
        match self {
            BroadLayer::Logical(logical) => {
                if let Some(key) = logical.layer.as_key() {
                    out.push(key);
                }
            }
            BroadLayer::Derived(derived) => {
                derived.layer1.collect_base_keys(out);
                derived.layer2.collect_base_keys(out);
            }
            BroadLayer::Spec(spec) => {
                if let Some(key) = spec.as_key() {
                    out.push(key);
                }
            }
        }
    }

    /// The concrete key this layer writes to, when it is a logical layer.
    #[must_use]
    pub fn as_key(&self) -> Option<LayerKey> {
        match self {
            BroadLayer::Logical(logical) => logical.layer.as_key(),
            BroadLayer::Spec(spec) => spec.as_key(),
            BroadLayer::Derived(_) => None,
        }
    }
}

/// A `(layer, datatype)` bias, as gdsfactory's `bias` (`float | [float, float]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Bias {
    /// A per-axis pair.
    Pair([f64; 2]),
    /// A single bias.
    Scalar(f64),
}

impl Bias {
    /// The bias at fractional height `t` in `[0, 1]` (gdsfactory's `bias`
    /// applies an isotropic bias to zmin and zmax; a scalar is constant).
    #[must_use]
    pub fn at(&self, t: f64) -> f64 {
        match self {
            Bias::Scalar(value) => *value,
            Bias::Pair([bottom, top]) => bottom + (top - bottom) * t,
        }
    }
}

fn default_mesh_order() -> i32 {
    3
}

/// One level, as gdsfactory's `LayerLevel`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerLevel {
    /// The layer (a logical layer or a boolean expression).
    pub layer: BroadLayer,
    /// For a derived layer, the logical layer the boolean result is assigned
    /// to (gdsfactory's `derived_layer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_layer: Option<LogicalLayer>,
    /// The material thickness, in µm.
    pub thickness: f64,
    /// Where the material starts, in µm.
    #[serde(default)]
    pub zmin: f64,
    /// A material name, for reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<String>,
    /// Draw priority for overlapping materials (lower first).
    #[serde(default = "default_mesh_order")]
    pub mesh_order: i32,
    /// Sidewall angle in degrees from normal.
    #[serde(default)]
    pub sidewall_angle: f64,
    /// The z-fraction the sidewall angle references (0 `zmin`, 1 `zmax`).
    #[serde(default)]
    pub width_to_z: f64,
    /// gdsfactory's `z_to_bias`: `[zs, biases]`, a bias per z fraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_to_bias: Option<Vec<Vec<f64>>>,
    /// gdsfactory's `bias`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias: Option<Bias>,
    /// Extrude this material across the component bounding box.
    #[serde(default)]
    pub background: bool,
    /// Source layers to subtract from a background material.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub background_exclude_layers: Vec<LayerSpec>,
    /// Everything else (`name`, variations, tolerances, `info`, …), preserved.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl LayerLevel {
    /// The level's name, if it carries one (the stack key is the usual name).
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.extra.get("name").and_then(Value::as_str)
    }

    /// The level's display opacity, from `info["opacity"]`: a number in
    /// `[0, 1]`. Anything else (absent, not a number, out of range, not
    /// finite) is `None`.
    #[must_use]
    pub fn opacity(&self) -> Option<f64> {
        self.extra
            .get("info")?
            .get("opacity")?
            .as_f64()
            .filter(|opacity| (0.0..=1.0).contains(opacity))
    }

    /// Whether the level's `layer` is a boolean expression.
    #[must_use]
    pub fn is_derived(&self) -> bool {
        matches!(self.layer, BroadLayer::Derived(_))
    }

    /// The layer the extruded result is drawn on: the `derived_layer` for a
    /// derived level, else the level's own logical layer.
    #[must_use]
    pub fn output_key(&self) -> Option<LayerKey> {
        self.derived_layer
            .as_ref()
            .and_then(|logical| logical.layer.as_key())
            .or_else(|| self.layer.as_key())
    }

    /// Every base layer the level's geometry is read from.
    #[must_use]
    pub fn base_keys(&self) -> Vec<LayerKey> {
        self.layer.base_keys()
    }
}

/// A stack of levels, as gdsfactory's `LayerStack`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerStack {
    /// The levels, keyed by name.
    pub layers: BTreeMap<String, LayerLevel>,
}

impl LayerStack {
    /// Builds a stack from explicit `(name, level)` pairs.
    #[must_use]
    pub fn from_levels(levels: Vec<(String, LayerLevel)>) -> Self {
        Self {
            layers: levels.into_iter().collect(),
        }
    }

    /// The levels, in name order.
    pub fn levels(&self) -> impl Iterator<Item = (&String, &LayerLevel)> {
        self.layers.iter()
    }

    /// The number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the stack is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The level drawn on `(layer, datatype)`, if any.
    #[must_use]
    pub fn get(&self, layer: i16, datatype: i16) -> Option<&LayerLevel> {
        let key = LayerKey::new(layer, datatype);
        self.layers
            .values()
            .find(|level| level.output_key() == Some(key))
    }

    /// A default stack for the given layers: each a `thickness`-tall slab,
    /// stacked in `(layer, datatype)` order so a layout extrudes with no input.
    #[must_use]
    pub fn default_for(keys: impl IntoIterator<Item = (i16, i16)>, thickness: f64) -> Self {
        let mut keys: Vec<(i16, i16)> = keys.into_iter().collect();
        keys.sort_unstable();
        keys.dedup();
        let levels = keys
            .into_iter()
            .enumerate()
            .map(|(index, (layer, datatype))| {
                (
                    format!("L{layer}/{datatype}"),
                    LayerLevel {
                        layer: BroadLayer::Spec(LayerSpec::Pair([
                            i32::from(layer),
                            i32::from(datatype),
                        ])),
                        derived_layer: None,
                        thickness,
                        zmin: index as f64 * thickness,
                        material: None,
                        mesh_order: 3,
                        sidewall_angle: 0.0,
                        width_to_z: 0.0,
                        z_to_bias: None,
                        bias: None,
                        background: false,
                        background_exclude_layers: Vec::new(),
                        extra: BTreeMap::new(),
                    },
                )
            })
            .collect();
        Self::from_levels(levels)
    }

    /// Parses a gdsfactory-style layer-stack JSON document.
    ///
    /// # Errors
    ///
    /// Returns why the JSON is not a layer stack.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|error| error.to_string())
    }

    /// Serialises the stack as gdsfactory-style JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_compact_stack() {
        let text = r#"{
            "layers": {
                "WG": {"layer": [1, 0], "zmin": 0.0, "thickness": 0.22, "material": "si"},
                "M1": {"layer": 2, "zmin": 1.0, "thickness": 0.5}
            }
        }"#;
        let stack = LayerStack::from_json(text).expect("a stack");
        assert_eq!(stack.len(), 2);
        let wg = stack.get(1, 0).expect("WG");
        assert_eq!(wg.thickness, 0.22);
        assert_eq!(wg.material.as_deref(), Some("si"));
        assert_eq!(stack.get(2, 0).expect("M1").zmin, 1.0);
    }

    #[test]
    fn parses_a_derived_layer_and_round_trips_it() {
        let text = r#"{
            "layers": {
                "core": {
                    "layer": {"layer1": {"layer": [1, 0]}, "layer2": {"layer": [3, 6]},
                              "operation": "not"},
                    "derived_layer": {"layer": [1, 0]},
                    "zmin": 0.0, "thickness": 0.22, "sidewall_angle": 10.0
                }
            }
        }"#;
        let stack = LayerStack::from_json(text).expect("a stack");
        let core = core_of(&stack);
        assert!(core.is_derived());
        assert_eq!(
            core.base_keys(),
            vec![LayerKey::new(1, 0), LayerKey::new(3, 6)]
        );
        assert_eq!(core.output_key(), Some(LayerKey::new(1, 0)));
        let back = LayerStack::from_json(&stack.to_json()).expect("round trip");
        assert!(core_of(&back).is_derived());
    }

    #[test]
    fn the_default_stack_stacks_the_layers() {
        let stack = LayerStack::default_for([(3, 0), (1, 0), (1, 0)], 0.2);
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.get(1, 0).unwrap().zmin, 0.0);
        assert_eq!(stack.get(3, 0).unwrap().zmin, 0.2);
        assert_eq!(stack.get(3, 0).unwrap().thickness, 0.2);
    }

    #[test]
    fn keeps_unknown_fields() {
        let text = r#"{"layers": {"A": {"layer": [3, 1], "zmin": 0.0, "thickness": 1.0,
                                       "info": {"x": 1}, "background_exclude_layers": [[1, 0]]}}}"#;
        let stack = LayerStack::from_json(text).expect("a stack");
        assert_eq!(
            stack.layers["A"].extra.get("info"),
            Some(&serde_json::json!({"x": 1}))
        );
        assert_eq!(
            stack.layers["A"].background_exclude_layers,
            vec![LayerSpec::Pair([1, 0])]
        );
    }

    #[test]
    fn reads_the_opacity_from_info() {
        let opacity_of = |info: &str| {
            let text = format!(
                r#"{{"layers": {{"A": {{"layer": [3, 1], "zmin": 0.0, "thickness": 1.0{info}}}}}}}"#
            );
            LayerStack::from_json(&text).expect("a stack").layers["A"].opacity()
        };
        assert_eq!(opacity_of(r#", "info": {"opacity": 0.2}"#), Some(0.2));
        assert_eq!(opacity_of(r#", "info": {"opacity": 0}"#), Some(0.0));
        assert_eq!(opacity_of(r#", "info": {"opacity": 1}"#), Some(1.0));
        assert_eq!(opacity_of(""), None);
        assert_eq!(opacity_of(r#", "info": {"x": 1}"#), None);
        assert_eq!(opacity_of(r#", "info": {"opacity": "0.2"}"#), None);
        assert_eq!(opacity_of(r#", "info": {"opacity": null}"#), None);
        assert_eq!(opacity_of(r#", "info": {"opacity": 1.5}"#), None);
        assert_eq!(opacity_of(r#", "info": {"opacity": -0.1}"#), None);
        assert_eq!(opacity_of(r#", "info": 3"#), None);
    }

    fn core_of(stack: &LayerStack) -> &LayerLevel {
        stack.layers.get("core").expect("core")
    }

    /// A real gdsfactory dump of the generic tech parses.
    ///
    /// Kept as this crate's own fixture: the demo project declares its tech in
    /// Python now,
    /// so there is no checked-in project file to point at.
    #[test]
    fn parses_a_gdsfactory_stack_dump() {
        let text = include_str!("../../tests/data/gdsfactory_layer_stack.json");
        let stack = LayerStack::from_json(text).expect("the demo stack");
        assert!(stack.len() >= 10);
        assert!(stack.layers.values().any(LayerLevel::is_derived));
        assert!(stack.get(1, 0).is_some());
    }

    /// gdsfactory's own `model_dump_json` form (nested `sizings_*`, explicit
    /// `null`s) parses: the field is a `LogicalLayer` object, not a bare pair.
    #[test]
    fn parses_a_gdsfactory_nested_dump() {
        let text = r#"{"layers":{"substrate":{"name":null,"layer":{"sizings_xoffsets":[0],
            "sizings_yoffsets":[0],"sizings_modes":[2],"layer":0},"derived_layer":null,
            "thickness":10.0,"thickness_variation":null,"zmin":-13.0,"sidewall_angle":0.0,
            "width_to_z":0.0,"z_to_bias":null,"bias":null,"mesh_order":101,"material":"si",
            "background":false,"background_exclude_layers":[],"info":{}}}}"#;
        let stack = LayerStack::from_json(text).expect("a gdsfactory dump");
        assert_eq!(stack.get(0, 0).unwrap().material.as_deref(), Some("si"));
    }
}
