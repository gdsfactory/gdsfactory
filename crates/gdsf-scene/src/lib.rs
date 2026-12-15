//! Portable layout geometry for gdsf: the retained [`Scene`] and the stipple
//! fill marks. (Extruding a scene into 3D prisms is not part of this
//! crate.)
//!
//! There is **no GPUI dependency** here, so the Python extension can link this
//! crate native and under Pyodide, and a GUI viewer can paint
//! from the same scene.

pub mod scene;
pub mod stipple;

pub use gdsf_types::tech::{color_rgb as layer_color_rgb, Hatch, LayerView, LayerViews};
pub use gdsf_types::LayerKey;
pub use scene::{
    flatten, flatten_roots, load, Layer, LayerLookup, LayerStyle, Rgb, Scene, ScenePort, Shape,
    ShapeKind, Stipple, DEFAULT_DB_IN_USER,
};
