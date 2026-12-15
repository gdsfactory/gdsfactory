//! A project's tech: the layer map, the layer stack, the layer views and the
//! materials a process names.
//!
//! These were `gdsf-layerstack`/`gdsf-layerprops`, two crates *above*
//! `gdsf-types`; they are the canonical model now, so the store can hold them
//! typed and Python exposes them through PyO3.
//!

pub mod layer_map;
pub mod layer_stack;
pub mod layer_views;
pub mod material;

pub use layer_map::LayerMap;
pub use layer_stack::{
    Bias, BroadLayer, DerivedLayer, LayerLevel, LayerSpec, LayerStack, LogicalLayer, Operation,
};
pub use layer_views::{color_rgb, Hatch, LayerView, LayerViews};
pub use material::Material;
