//! The structure of simulation materials, ported from gsim's stack materials.
//!
//! A `MaterialProperties` record (conductivity, permittivity, loss tangent,
//! permeability, optional dispersion models) is evaluated at a wavelength or a
//! frequency into a `ResolvedMaterial`. A project or a PDK declares its own
//! materials in the format of `ProjectMaterials` / `DeclaredMaterial`. Python's
//! gsim is the oracle: the model tests compare every number by its bits against
//! a frozen fixture.
//!
//! This crate holds the structure only. The builtin material database, name
//! lookup and the resolution of a name at a wavelength or a frequency (Palace
//! materials included) live in gsim, which keeps a fallback database; each PDK
//! ships its own material file in the format declared here.
//!
//! The crate is pure data and arithmetic: no filesystem, no Python, no
//! `gdsf-types` dependency, so it builds on every target including wasm.
//!
//! Units are SI (Hz, S/m, relative permittivity and permeability) with lengths
//! in µm; parameter names carry the unit.

mod model;
mod project;

pub use model::{
    Axis, AxisNote, AxisNoteKind, Behavior, DispersionModel, EvalError, Evaluation, LorentzianTerm,
    MaterialProperties, MaterialWarning, ModelKind, ModelType, NoteKind, ResolvedMaterial,
    SellmeierTerm, ValidationError, ValidityRange, Value3,
};
pub use project::{DeclaredMaterial, ProjectMaterials};

/// Anything that can go wrong reading or evaluating a material.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MaterialError {
    /// A value is not a valid record.
    #[error(transparent)]
    Validation(#[from] ValidationError),
    /// Evaluation failed where gsim would have raised.
    #[error(transparent)]
    Eval(#[from] EvalError),
}

/// The speed of light in vacuum, in m/s (CODATA, as `scipy.constants.c`).
pub const C0: f64 = 299_792_458.0;
