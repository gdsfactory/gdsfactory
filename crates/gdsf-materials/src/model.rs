//! The serde types of gsim's stack material model.
//!
//! Field for field `gsim.common.stack.materials`: the field names, their order
//! and the `null`s match what pydantic's `model_dump()` (and `to_dict()` for
//! [`MaterialProperties`]) writes, so a value round-trips against the oracle.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// A property that is a scalar (isotropic) or a list (a tensor's diagonal).
///
/// gsim documents "a list of 3", but pydantic accepts a list of any length and
/// only `_as_list` assumes three, so the list keeps whatever length it had.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Value3 {
    /// An isotropic value.
    Scalar(f64),
    /// One value per axis (any length).
    List(Vec<f64>),
}

impl Value3 {
    /// The scalar, or the first element of a list (`None` for an empty list).
    #[must_use]
    pub fn first(&self) -> Option<f64> {
        match self {
            Value3::Scalar(v) => Some(*v),
            Value3::List(l) => l.first().copied(),
        }
    }

    /// Whether this is a list (gsim's `_is_tensor`).
    #[must_use]
    pub fn is_tensor(&self) -> bool {
        matches!(self, Value3::List(_))
    }

    /// The value as JSON: a float, or a list of floats (a non-finite number
    /// becomes `null`, as JSON has no spelling for it).
    #[must_use]
    pub fn to_json(&self) -> Value {
        match self {
            Value3::Scalar(v) => Value::from(*v),
            Value3::List(l) => Value::Array(l.iter().map(|v| Value::from(*v)).collect()),
        }
    }
}

/// The dielectric-tensor component a dispersion model applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Axis {
    /// The x component.
    #[serde(rename = "xx")]
    Xx,
    /// The y component.
    #[serde(rename = "yy")]
    Yy,
    /// The z component.
    #[serde(rename = "zz")]
    Zz,
}

impl Axis {
    /// The three axes in tensor order.
    pub const ALL: [Axis; 3] = [Axis::Xx, Axis::Yy, Axis::Zz];

    /// gsim's spelling: `"xx"`, `"yy"` or `"zz"`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Axis::Xx => "xx",
            Axis::Yy => "yy",
            Axis::Zz => "zz",
        }
    }
}

/// The kind of a dispersion model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelType {
    /// A constant permittivity.
    Constant,
    /// The Sellmeier equation.
    Sellmeier,
    /// A permittivity series in inverse even powers of the wavelength.
    Cauchy,
    /// Lorentzian susceptibility poles.
    Lorentzian,
}

impl ModelType {
    /// gsim's spelling (the `type` field).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ModelType::Constant => "constant",
            ModelType::Sellmeier => "sellmeier",
            ModelType::Cauchy => "cauchy",
            ModelType::Lorentzian => "lorentzian",
        }
    }

    /// Whether the model is defined in the wavelength (optical) domain: selecting
    /// one drops the base conductivity (`_OPTICAL_MODEL_TYPES`).
    #[must_use]
    pub fn is_optical(self) -> bool {
        !matches!(self, ModelType::Constant)
    }
}

/// The frequency or wavelength range over which a model is valid.
///
/// Neither given means the validity is unspecified.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ValidityRange {
    /// `(f_min, f_max)` in Hz.
    pub valid_frequency: Option<(f64, f64)>,
    /// `(wl_min, wl_max)` in µm.
    pub valid_wavelength: Option<(f64, f64)>,
}

/// One Sellmeier term, `n² - 1 = B λ² / (λ² - C)`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SellmeierTerm {
    /// The oscillator strength `B`.
    #[serde(rename = "B")]
    pub b: f64,
    /// The resonance `C` in µm², already squared.
    #[serde(rename = "C")]
    pub c_um2: f64,
    /// An anisotropic strength `[sx, sy, sz]` (Meep); `None` is isotropic.
    pub sigma_diagonal: Option<Vec<f64>>,
}

/// One Lorentzian pole, `ε(ω) = ε∞ + σ / (ω0² - ω² - iγω)`, in Meep units.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LorentzianTerm {
    /// The resonance frequency `ω0` in 1/µm (must be positive).
    #[serde(rename = "frequency")]
    pub frequency_per_um: f64,
    /// The damping rate `γ` in 1/µm (not negative).
    #[serde(rename = "gamma")]
    pub gamma_per_um: f64,
    /// The oscillator strength `σ` (must be positive).
    pub sigma: f64,
    /// An anisotropic strength `[sx, sy, sz]`; `None` is isotropic.
    pub sigma_diagonal: Option<Vec<f64>>,
}

/// One dispersion model with its validity range and citation.
///
/// Kept flat, as gsim has it, so it round-trips against `model_dump()` with its
/// `null`s; [`DispersionModel::kind`] gives a typed view.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DispersionModel {
    /// The model type (`type`).
    #[serde(rename = "type")]
    pub model_type: ModelType,
    /// The tensor component the model applies to; `None` is all axes.
    pub axis: Option<Axis>,
    /// Sellmeier terms (for `sellmeier`).
    pub sellmeier_terms: Option<Vec<SellmeierTerm>>,
    /// `[A_1, A_2, ...]` of `ε = ε∞ + Σ A_k / λ^(2k)`, `A_k` in µm^(2k) (for `cauchy`).
    pub cauchy_terms: Option<Vec<f64>>,
    /// Lorentzian poles (for `lorentzian`).
    pub lorentzian_terms: Option<Vec<LorentzianTerm>>,
    /// The constant relative permittivity (for `constant`; at least 1).
    pub permittivity: Option<f64>,
    /// The high-frequency permittivity `ε∞` (at least 1, default 1).
    pub epsilon_inf: f64,
    /// Where the model is valid.
    pub validity: ValidityRange,
    /// The citation.
    pub source: String,
}

/// A typed view of a [`DispersionModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModelKind<'a> {
    /// A constant permittivity (`None` when the record has none).
    Constant(Option<f64>),
    /// Sellmeier terms (`None` when the record has none).
    Sellmeier(Option<&'a [SellmeierTerm]>),
    /// Cauchy coefficients (empty when the record has none).
    Cauchy(&'a [f64]),
    /// Lorentzian poles (`None` when the record has none).
    Lorentzian(Option<&'a [LorentzianTerm]>),
}

impl DispersionModel {
    /// A model of the given type with gsim's defaults.
    #[must_use]
    pub fn new(model_type: ModelType) -> Self {
        DispersionModel {
            model_type,
            axis: None,
            sellmeier_terms: None,
            cauchy_terms: None,
            lorentzian_terms: None,
            permittivity: None,
            epsilon_inf: 1.0,
            validity: ValidityRange::default(),
            source: String::new(),
        }
    }

    /// The typed view of this model.
    #[must_use]
    pub fn kind(&self) -> ModelKind<'_> {
        match self.model_type {
            ModelType::Constant => ModelKind::Constant(self.permittivity),
            ModelType::Sellmeier => ModelKind::Sellmeier(self.sellmeier_terms.as_deref()),
            ModelType::Cauchy => ModelKind::Cauchy(self.cauchy_terms.as_deref().unwrap_or(&[])),
            ModelType::Lorentzian => ModelKind::Lorentzian(self.lorentzian_terms.as_deref()),
        }
    }
}

/// EM properties of a material: gsim's `MaterialProperties`.
///
/// Serializes as `MaterialProperties.to_dict()`: `None` fields and an empty
/// model list are left out.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct MaterialProperties {
    /// Conductivity in S/m.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conductivity: Option<Value3>,
    /// Relative permittivity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permittivity: Option<Value3>,
    /// Loss tangent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_tangent: Option<Value3>,
    /// Relative permeability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permeability: Option<Value3>,
    /// The material axes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub material_axes: Option<Vec<Vec<f64>>>,
    /// Frequency-dependent dispersion models; the first covering one wins.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dispersion_models: Vec<DispersionModel>,
}

impl MaterialProperties {
    /// The record as gsim's `to_dict()` would write it, in key order.
    #[must_use]
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("material properties serialize")
    }
}

// ---------------------------------------------------------------------------
// Validation: pydantic's lax mode, as the oracle shows it
// ---------------------------------------------------------------------------

/// Why a value is not a valid record (the counterpart of pydantic's
/// `ValidationError`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid material data at `{path}`: {reason}")]
pub struct ValidationError {
    /// Where, for example `dispersion_models[0].permittivity` (empty for the
    /// record itself).
    pub path: String,
    /// What is wrong there.
    pub reason: String,
}

fn fail<T>(path: &str, reason: &str) -> Result<T, ValidationError> {
    Err(ValidationError {
        path: path.to_owned(),
        reason: reason.to_owned(),
    })
}

fn child(parent: &str, key: &str) -> String {
    if parent.is_empty() {
        key.to_owned()
    } else {
        format!("{parent}.{key}")
    }
}

fn as_object<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, ValidationError> {
    match value {
        Value::Object(map) => Ok(map),
        _ => fail(path, "expected an object"),
    }
}

/// A float given as a string, as pydantic reads it: surrounding whitespace is
/// dropped (Unicode `White_Space`, like Rust's `trim`), underscores are removed
/// unless they lead, trail or double, and the rest is a decimal float
/// (`inf`, `infinity` and `nan` in any case included).
fn str_as_float(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.contains('_') {
        if t.starts_with('_') || t.ends_with('_') || t.contains("__") {
            return None;
        }
        return t.replace('_', "").parse().ok();
    }
    t.parse().ok()
}

/// A `float` field in pydantic's lax mode: a number, a bool (as 0 or 1) or a
/// numeric string.
fn lax_float(value: &Value, path: &str) -> Result<f64, ValidationError> {
    match value {
        Value::Number(n) => match n.as_f64() {
            Some(f) => Ok(f),
            None => fail(path, "number out of range"),
        },
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        Value::String(s) => match str_as_float(s) {
            Some(f) => Ok(f),
            None => fail(path, "string is not a number"),
        },
        _ => fail(path, "expected a number"),
    }
}

/// A `list[float]` field.
fn lax_float_list(value: &Value, path: &str) -> Result<Vec<f64>, ValidationError> {
    let Value::Array(items) = value else {
        return fail(path, "expected a list");
    };
    items
        .iter()
        .enumerate()
        .map(|(i, v)| lax_float(v, &format!("{path}[{i}]")))
        .collect()
}

/// A `list[list[float]]` field.
fn lax_float_matrix(value: &Value, path: &str) -> Result<Vec<Vec<f64>>, ValidationError> {
    let Value::Array(rows) = value else {
        return fail(path, "expected a list");
    };
    rows.iter()
        .enumerate()
        .map(|(i, row)| lax_float_list(row, &format!("{path}[{i}]")))
        .collect()
}

/// A `float | list[float]` field.
fn lax_value3(value: &Value, path: &str) -> Result<Value3, ValidationError> {
    match value {
        Value::Array(_) => lax_float_list(value, path).map(Value3::List),
        _ => lax_float(value, path).map(Value3::Scalar),
    }
}

/// A `tuple[float, float]` field.
fn lax_pair(value: &Value, path: &str) -> Result<(f64, f64), ValidationError> {
    let Value::Array(items) = value else {
        return fail(path, "expected a pair");
    };
    let [a, b] = items.as_slice() else {
        return fail(path, "expected exactly two values");
    };
    Ok((
        lax_float(a, &format!("{path}[0]"))?,
        lax_float(b, &format!("{path}[1]"))?,
    ))
}

/// A `str` field: only a string (pydantic does not turn numbers into text).
fn lax_str(value: &Value, path: &str) -> Result<String, ValidationError> {
    match value {
        Value::String(s) => Ok(s.clone()),
        _ => fail(path, "expected a string"),
    }
}

/// A field typed `T | None` with default `None`: missing and `null` are `None`.
fn optional<T>(
    obj: &Map<String, Value>,
    key: &str,
    parent: &str,
    read: impl FnOnce(&Value, &str) -> Result<T, ValidationError>,
) -> Result<Option<T>, ValidationError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => read(v, &child(parent, key)).map(Some),
    }
}

/// A field with a default that is **not** optional: missing takes the default,
/// `null` is an error.
fn defaulted<T>(
    obj: &Map<String, Value>,
    key: &str,
    parent: &str,
    default: T,
    read: impl FnOnce(&Value, &str) -> Result<T, ValidationError>,
) -> Result<T, ValidationError> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => read(v, &child(parent, key)),
    }
}

/// A required field.
fn required<T>(
    obj: &Map<String, Value>,
    key: &str,
    parent: &str,
    read: impl FnOnce(&Value, &str) -> Result<T, ValidationError>,
) -> Result<T, ValidationError> {
    match obj.get(key) {
        None => fail(&child(parent, key), "field required"),
        Some(v) => read(v, &child(parent, key)),
    }
}

fn at_least_one(value: f64, path: &str) -> Result<f64, ValidationError> {
    if value.is_nan() || value < 1.0 {
        fail(path, "must be at least 1")
    } else {
        Ok(value)
    }
}

fn positive(value: f64, path: &str) -> Result<f64, ValidationError> {
    if value.is_nan() || value <= 0.0 {
        fail(path, "must be positive")
    } else {
        Ok(value)
    }
}

fn not_negative(value: f64, path: &str) -> Result<f64, ValidationError> {
    if value.is_nan() || value < 0.0 {
        fail(path, "must not be negative")
    } else {
        Ok(value)
    }
}

fn list_of<T>(
    value: &Value,
    path: &str,
    read: impl Fn(&Value, &str) -> Result<T, ValidationError>,
) -> Result<Vec<T>, ValidationError> {
    let Value::Array(items) = value else {
        return fail(path, "expected a list");
    };
    items
        .iter()
        .enumerate()
        .map(|(i, v)| read(v, &format!("{path}[{i}]")))
        .collect()
}

impl ValidityRange {
    fn validate_at(value: &Value, path: &str) -> Result<Self, ValidationError> {
        let obj = as_object(value, path)?;
        Ok(ValidityRange {
            valid_frequency: optional(obj, "valid_frequency", path, lax_pair)?,
            valid_wavelength: optional(obj, "valid_wavelength", path, lax_pair)?,
        })
    }
}

impl SellmeierTerm {
    fn validate_at(value: &Value, path: &str) -> Result<Self, ValidationError> {
        let obj = as_object(value, path)?;
        Ok(SellmeierTerm {
            b: required(obj, "B", path, lax_float)?,
            c_um2: required(obj, "C", path, lax_float)?,
            sigma_diagonal: optional(obj, "sigma_diagonal", path, lax_float_list)?,
        })
    }
}

impl LorentzianTerm {
    fn validate_at(value: &Value, path: &str) -> Result<Self, ValidationError> {
        let obj = as_object(value, path)?;
        Ok(LorentzianTerm {
            frequency_per_um: required(obj, "frequency", path, |v, p| {
                positive(lax_float(v, p)?, p)
            })?,
            gamma_per_um: required(obj, "gamma", path, |v, p| not_negative(lax_float(v, p)?, p))?,
            sigma: required(obj, "sigma", path, |v, p| positive(lax_float(v, p)?, p))?,
            sigma_diagonal: optional(obj, "sigma_diagonal", path, lax_float_list)?,
        })
    }
}

fn read_model_type(value: &Value, path: &str) -> Result<ModelType, ValidationError> {
    match value.as_str() {
        Some("constant") => Ok(ModelType::Constant),
        Some("sellmeier") => Ok(ModelType::Sellmeier),
        Some("cauchy") => Ok(ModelType::Cauchy),
        Some("lorentzian") => Ok(ModelType::Lorentzian),
        _ => fail(
            path,
            "expected one of 'sellmeier', 'cauchy', 'lorentzian', 'constant'",
        ),
    }
}

fn read_axis(value: &Value, path: &str) -> Result<Axis, ValidationError> {
    match value.as_str() {
        Some("xx") => Ok(Axis::Xx),
        Some("yy") => Ok(Axis::Yy),
        Some("zz") => Ok(Axis::Zz),
        _ => fail(path, "expected one of 'xx', 'yy', 'zz'"),
    }
}

impl DispersionModel {
    /// Validate a JSON value as a model, as pydantic's `model_validate` does in
    /// lax mode: unknown keys are ignored, numbers may be written as strings or
    /// bools, `permittivity` and `epsilon_inf` are at least 1, and a `cauchy`
    /// model has at least one term.
    ///
    /// # Errors
    ///
    /// Returns where and why the value is not a model.
    pub fn validate(value: &Value) -> Result<Self, ValidationError> {
        Self::validate_at(value, "")
    }

    fn validate_at(value: &Value, path: &str) -> Result<Self, ValidationError> {
        let obj = as_object(value, path)?;
        let model = DispersionModel {
            model_type: required(obj, "type", path, read_model_type)?,
            axis: optional(obj, "axis", path, read_axis)?,
            sellmeier_terms: optional(obj, "sellmeier_terms", path, |v, p| {
                list_of(v, p, SellmeierTerm::validate_at)
            })?,
            cauchy_terms: optional(obj, "cauchy_terms", path, lax_float_list)?,
            lorentzian_terms: optional(obj, "lorentzian_terms", path, |v, p| {
                list_of(v, p, LorentzianTerm::validate_at)
            })?,
            permittivity: optional(obj, "permittivity", path, |v, p| {
                at_least_one(lax_float(v, p)?, p)
            })?,
            epsilon_inf: defaulted(obj, "epsilon_inf", path, 1.0, |v, p| {
                at_least_one(lax_float(v, p)?, p)
            })?,
            validity: defaulted(
                obj,
                "validity",
                path,
                ValidityRange::default(),
                ValidityRange::validate_at,
            )?,
            source: defaulted(obj, "source", path, String::new(), lax_str)?,
        };
        if model.model_type == ModelType::Cauchy
            && model.cauchy_terms.as_ref().is_none_or(Vec::is_empty)
        {
            return fail(path, "Cauchy model requires non-empty cauchy_terms");
        }
        Ok(model)
    }
}

impl MaterialProperties {
    /// Validate a JSON value as a record, as pydantic's
    /// `MaterialProperties.model_validate` does in lax mode.
    ///
    /// Unknown keys (a stack entry's `"type"`, for one) are ignored and are not
    /// part of the result, as in gsim. A property is a number, a bool, a numeric
    /// string or a list of those, of any length; `null` is "not given".
    ///
    /// # Errors
    ///
    /// Returns where and why the value is not a record.
    pub fn validate(value: &Value) -> Result<Self, ValidationError> {
        let obj = as_object(value, "")?;
        Ok(MaterialProperties {
            conductivity: optional(obj, "conductivity", "", lax_value3)?,
            permittivity: optional(obj, "permittivity", "", lax_value3)?,
            loss_tangent: optional(obj, "loss_tangent", "", lax_value3)?,
            permeability: optional(obj, "permeability", "", lax_value3)?,
            material_axes: optional(obj, "material_axes", "", lax_float_matrix)?,
            dispersion_models: defaulted(obj, "dispersion_models", "", Vec::new(), |v, p| {
                list_of(v, p, DispersionModel::validate_at)
            })?,
        })
    }
}

impl<'de> Deserialize<'de> for MaterialProperties {
    /// Reads the lax form: there is one way in, [`MaterialProperties::validate`].
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        MaterialProperties::validate(&value).map_err(serde::de::Error::custom)
    }
}

impl<'de> Deserialize<'de> for DispersionModel {
    /// Reads the lax form: there is one way in, [`DispersionModel::validate`].
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        DispersionModel::validate(&value).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// Evaluation: gsim's arithmetic, in gsim's operation order
// ---------------------------------------------------------------------------

/// Relative slack on validity-range edges when a frequency is converted to a
/// wavelength or back (`_EDGE_RTOL`).
const EDGE_RTOL: f64 = 1e-9;

/// The no-coverage warning is limited to wavelengths up to this (µm), the
/// optical and infrared domain (`_COVERAGE_WARNING_MAX_WAVELENGTH_UM`).
const COVERAGE_WARNING_MAX_WAVELENGTH_UM: f64 = 100.0;

/// A conductivity at or above this (S/m) makes a material conductive
/// (`ResolvedMaterial.CONDUCTIVITY_THRESHOLD`).
const CONDUCTIVITY_THRESHOLD: f64 = 1e4;

/// What Python would have raised while evaluating.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EvalError {
    /// A `ValueError`: no terms, `n² < 0`, no permittivity, a math domain error.
    #[error("{0}")]
    Domain(String),
    /// A `ZeroDivisionError` (float division or `0 ** -k`).
    #[error("float division by zero")]
    DivisionByZero,
    /// An `OverflowError` (a power that overflows).
    #[error("numerical result out of range")]
    Overflow,
    /// An `IndexError`: the first element of an empty list.
    #[error("list index out of range")]
    EmptyList,
}

impl EvalError {
    /// The Python exception class gsim would have raised.
    #[must_use]
    pub fn python_class(&self) -> &'static str {
        match self {
            EvalError::Domain(_) => "ValueError",
            EvalError::DivisionByZero => "ZeroDivisionError",
            EvalError::Overflow => "OverflowError",
            EvalError::EmptyList => "IndexError",
        }
    }
}

fn domain<T>(message: impl Into<String>) -> Result<T, EvalError> {
    Err(EvalError::Domain(message.into()))
}

/// Python's `a / b` on floats: dividing by zero raises instead of giving inf.
pub(crate) fn py_div(a: f64, b: f64) -> Result<f64, EvalError> {
    if b == 0.0 {
        Err(EvalError::DivisionByZero)
    } else {
        Ok(a / b)
    }
}

/// Python's `x ** y` on floats (real results only): `0 ** -k` and an overflow
/// raise instead of giving inf. The exponent always goes through `powf`, as
/// Python's goes through the C library's `pow`.
fn py_pow(x: f64, y: f64) -> Result<f64, EvalError> {
    if x == 0.0 && y < 0.0 {
        return Err(EvalError::DivisionByZero);
    }
    let r = x.powf(std::hint::black_box(y));
    if r.is_infinite() && x.is_finite() && y.is_finite() {
        return Err(EvalError::Overflow);
    }
    Ok(r)
}

/// `math.sqrt`: a negative argument is a domain error.
fn py_sqrt(x: f64) -> Result<f64, EvalError> {
    if x < 0.0 {
        domain("math domain error")
    } else {
        Ok(x.sqrt())
    }
}

impl ValidityRange {
    /// Whether neither a frequency nor a wavelength range is given.
    #[must_use]
    pub fn is_unspecified(&self) -> bool {
        self.valid_frequency.is_none() && self.valid_wavelength.is_none()
    }

    /// Whether a frequency (Hz) is in the range; a wavelength range is
    /// compared with a little slack at its edges.
    ///
    /// # Errors
    ///
    /// A zero frequency against a wavelength range divides by zero, as in gsim.
    pub fn covers_frequency(&self, frequency_hz: f64) -> Result<bool, EvalError> {
        if let Some((lo, hi)) = self.valid_frequency {
            return Ok((lo..=hi).contains(&frequency_hz));
        }
        if let Some((lo, hi)) = self.valid_wavelength {
            let wavelength_um = py_div(crate::C0, frequency_hz)? * 1e6;
            return Ok((lo * (1.0 - EDGE_RTOL)..=hi * (1.0 + EDGE_RTOL)).contains(&wavelength_um));
        }
        Ok(false)
    }

    /// Whether a wavelength (µm) is in the range; a frequency range is compared
    /// with a little slack at its edges.
    ///
    /// # Errors
    ///
    /// A zero wavelength against a frequency range divides by zero, as in gsim.
    pub fn covers_wavelength(&self, wavelength_um: f64) -> Result<bool, EvalError> {
        if let Some((lo, hi)) = self.valid_wavelength {
            return Ok((lo..=hi).contains(&wavelength_um));
        }
        if let Some((lo, hi)) = self.valid_frequency {
            let frequency_hz = py_div(crate::C0, wavelength_um * 1e-6)?;
            return Ok((lo * (1.0 - EDGE_RTOL)..=hi * (1.0 + EDGE_RTOL)).contains(&frequency_hz));
        }
        Ok(false)
    }
}

impl SellmeierTerm {
    /// The term's contribution to `n²` at a wavelength (µm): `B λ² / (λ² - C)`.
    ///
    /// # Errors
    ///
    /// On a pole (`λ² == C`) or an overflow, as gsim raises.
    pub fn n_squared_contribution(&self, wavelength_um: f64) -> Result<f64, EvalError> {
        let lam_sq = py_pow(wavelength_um, 2.0)?;
        py_div(self.b * lam_sq, lam_sq - self.c_um2)
    }
}

impl DispersionModel {
    /// `eps = epsilon_inf + sum_k A_k / lambda^(2k)`, terms added in order.
    fn cauchy_permittivity(&self, wavelength_um: f64) -> Result<f64, EvalError> {
        let terms = self.cauchy_terms.as_deref().unwrap_or(&[]);
        if terms.is_empty() {
            return domain("Cauchy model has no terms");
        }
        let mut eps = self.epsilon_inf;
        for (k, coefficient) in (1u32..).zip(terms) {
            eps += py_div(*coefficient, py_pow(wavelength_um, f64::from(2 * k))?)?;
        }
        Ok(eps)
    }

    /// The refractive index at a wavelength (µm).
    ///
    /// # Errors
    ///
    /// The `ValueError`, `ZeroDivisionError` or `OverflowError` gsim raises: a
    /// model without terms, `n² < 0`, a pole, an overflow.
    pub fn evaluate_n(&self, wavelength_um: f64) -> Result<f64, EvalError> {
        match self.model_type {
            ModelType::Cauchy => {
                let eps = self.cauchy_permittivity(wavelength_um)?;
                if eps < 0.0 {
                    return domain(format!(
                        "Cauchy model gives n^2<0 at wavelength={wavelength_um} um \
                         (likely outside validity range)"
                    ));
                }
                py_sqrt(eps)
            }
            ModelType::Sellmeier => {
                let terms = self.sellmeier_terms.as_deref().unwrap_or(&[]);
                if terms.is_empty() {
                    return domain("Sellmeier model has no terms");
                }
                let mut n_sq = self.epsilon_inf;
                for term in terms {
                    n_sq += term.n_squared_contribution(wavelength_um)?;
                }
                if n_sq < 0.0 {
                    return domain(format!(
                        "Sellmeier model gives n^2<0 at wavelength={wavelength_um} um \
                         (likely outside validity range)"
                    ));
                }
                py_sqrt(n_sq)
            }
            ModelType::Constant => match self.permittivity {
                Some(permittivity) => py_sqrt(permittivity),
                None => domain("Constant model has no permittivity"),
            },
            ModelType::Lorentzian => {
                let Some(poles) = self.lorentzian_terms.as_deref() else {
                    return domain("Lorentzian model has no terms");
                };
                let freq = py_div(1.0, wavelength_um)?;
                let mut eps_real = self.epsilon_inf;
                for pole in poles {
                    let w0_sq = py_pow(pole.frequency_per_um, 2.0)?;
                    let w_sq = py_pow(freq, 2.0)?;
                    let denom_real = w0_sq - w_sq;
                    let denom_mag_sq =
                        py_pow(denom_real, 2.0)? + py_pow(pole.gamma_per_um * freq, 2.0)?;
                    if denom_mag_sq == 0.0 {
                        continue;
                    }
                    eps_real += py_div(pole.sigma * denom_real, denom_mag_sq)?;
                }
                if eps_real < 1.0 {
                    return domain(format!(
                        "Lorentzian model gives eps<1 at lambda={wavelength_um} um"
                    ));
                }
                py_sqrt(eps_real)
            }
        }
    }

    /// The relative permittivity at a wavelength (µm): a constant model's value
    /// as it is, a Cauchy model's series, otherwise `n(λ)²`.
    ///
    /// # Errors
    ///
    /// As [`DispersionModel::evaluate_n`].
    pub fn evaluate_permittivity(&self, wavelength_um: f64) -> Result<f64, EvalError> {
        if self.model_type == ModelType::Constant
            && let Some(permittivity) = self.permittivity
        {
            return Ok(permittivity);
        }
        if self.model_type == ModelType::Cauchy {
            let eps = self.cauchy_permittivity(wavelength_um)?;
            if eps < 0.0 {
                return domain(format!(
                    "Cauchy model gives n^2<0 at wavelength={wavelength_um} um \
                     (likely outside validity range)"
                ));
            }
            return Ok(eps);
        }
        let n = self.evaluate_n(wavelength_um)?;
        // `n²` as a multiplication, not `py_pow(n, 2.0)`: the frozen fixtures
        // come from Windows, whose `pow(n, 2.0)` here rounds one ulp away from
        // `n * n`, and a multiplication is the same on every platform.
        Ok(n * n)
    }
}

/// Why an axis has a note in a per-axis evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisNoteKind {
    /// No model covers the axis: `eps = 1.0` was used.
    NoModel,
    /// The axis' model has no validity range.
    UnspecifiedValidity,
}

/// A note on one axis of a per-axis evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisNote {
    /// The axis.
    pub axis: Axis,
    /// What is noted.
    pub kind: AxisNoteKind,
}

/// What gsim's free-text `validity_note` says, as data. The text is not ported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoteKind {
    /// No note.
    None,
    /// The selected model has no validity range.
    UnspecifiedValidity,
    /// Dispersion models exist but none covers the wavelength.
    NoCoverage,
    /// No models: the permittivity is constant.
    ConstantPermittivity,
    /// A conductor needs no permittivity.
    ConductiveMaterial,
    /// No models and no permittivity.
    NoPermittivityData,
    /// Notes from a per-axis evaluation, in axis order.
    PerAxis(Vec<AxisNote>),
}

impl NoteKind {
    /// A stable spelling, for comparing notes without comparing prose.
    #[must_use]
    pub fn token(&self) -> String {
        match self {
            NoteKind::None => "none".to_owned(),
            NoteKind::UnspecifiedValidity => "unspecified_validity".to_owned(),
            NoteKind::NoCoverage => "no_coverage".to_owned(),
            NoteKind::ConstantPermittivity => "constant_permittivity".to_owned(),
            NoteKind::ConductiveMaterial => "conductive_material".to_owned(),
            NoteKind::NoPermittivityData => "no_permittivity_data".to_owned(),
            NoteKind::PerAxis(notes) => {
                let parts: Vec<String> = notes
                    .iter()
                    .map(|n| {
                        let kind = match n.kind {
                            AxisNoteKind::NoModel => "no_model",
                            AxisNoteKind::UnspecifiedValidity => "unspecified",
                        };
                        format!("{}={kind}", n.axis.as_str())
                    })
                    .collect();
                format!("per_axis:{}", parts.join(","))
            }
        }
    }
}

/// A warning gsim emits while evaluating or resolving, as data (nothing prints).
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialWarning {
    /// The selected model has an unspecified validity range (a `UserWarning`).
    UnspecifiedValidity {
        /// The wavelength evaluated at, in µm.
        wavelength_um: f64,
    },
    /// No model covers the wavelength, and it is at most 100 µm
    /// (`DispersionCoverageWarning`).
    DispersionCoverage {
        /// The wavelength evaluated at, in µm.
        wavelength_um: f64,
    },
    /// A resolved material is outside validity with a note (a `UserWarning`).
    ValidityNote {
        /// The name asked for.
        material: String,
        /// The wavelength evaluated at, in µm.
        wavelength_um: f64,
        /// The note.
        note: NoteKind,
    },
    /// The name is in no database (a `UserWarning`).
    NotFound {
        /// The name asked for.
        material: String,
    },
}

impl MaterialWarning {
    /// The Python warning category: `"UserWarning"` or
    /// `"DispersionCoverageWarning"`.
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            MaterialWarning::DispersionCoverage { .. } => "DispersionCoverageWarning",
            _ => "UserWarning",
        }
    }

    /// A stable name for the kind of warning.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            MaterialWarning::UnspecifiedValidity { .. } => "unspecified_validity",
            MaterialWarning::DispersionCoverage { .. } => "dispersion_coverage",
            MaterialWarning::ValidityNote { .. } => "validity_note",
            MaterialWarning::NotFound { .. } => "not_found",
        }
    }
}

/// Whether a resolved material is a conductor or a dielectric at the
/// evaluation point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behavior {
    /// Conductivity at least 1e4 S/m and no wavelength-domain model active.
    Conductive,
    /// Anything else.
    Dielectric,
}

/// A material's properties evaluated at one wavelength or frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedMaterial {
    /// Relative permittivity.
    pub permittivity: Option<Value3>,
    /// Conductivity in S/m.
    pub conductivity: Option<Value3>,
    /// Loss tangent.
    pub loss_tangent: Option<Value3>,
    /// Relative permeability.
    pub permeability: Option<Value3>,
    /// The material axes.
    pub material_axes: Option<Vec<Vec<f64>>>,
    /// The type of the model used (several joined by `/`, sorted, when
    /// per-axis models differ); empty when none was used.
    pub model_type: String,
    /// The citation of the model used.
    pub model_source: String,
    /// Whether the evaluation point is within the model's validity.
    pub within_validity: bool,
    /// The note gsim keeps as `validity_note`.
    pub note: NoteKind,
}

fn scalar_of(value: Option<&Value3>) -> Result<Option<f64>, EvalError> {
    match value {
        None => Ok(None),
        Some(v) => v.first().map(Some).ok_or(EvalError::EmptyList),
    }
}

impl ResolvedMaterial {
    /// The scalar permittivity, or the first element of a tensor.
    ///
    /// # Errors
    ///
    /// `IndexError` in gsim: an empty list has no first element.
    pub fn permittivity_scalar(&self) -> Result<Option<f64>, EvalError> {
        scalar_of(self.permittivity.as_ref())
    }

    /// The scalar conductivity, or the first element of a tensor.
    ///
    /// # Errors
    ///
    /// `IndexError` in gsim: an empty list has no first element.
    pub fn conductivity_scalar(&self) -> Result<Option<f64>, EvalError> {
        scalar_of(self.conductivity.as_ref())
    }

    /// The scalar loss tangent, or the first element of a tensor.
    ///
    /// # Errors
    ///
    /// `IndexError` in gsim: an empty list has no first element.
    pub fn loss_tangent_scalar(&self) -> Result<Option<f64>, EvalError> {
        scalar_of(self.loss_tangent.as_ref())
    }

    /// Frequency-aware classification: conductive when the conductivity is at
    /// least 1e4 S/m and the model type is not exactly `sellmeier`, `cauchy` or
    /// `lorentzian` (a joined per-axis type is not exactly one of them).
    ///
    /// # Errors
    ///
    /// `IndexError` in gsim: an empty conductivity list has no first element.
    pub fn behavior(&self) -> Result<Behavior, EvalError> {
        let optical = matches!(
            self.model_type.as_str(),
            "sellmeier" | "cauchy" | "lorentzian"
        );
        Ok(match self.conductivity_scalar()? {
            Some(c) if c >= CONDUCTIVITY_THRESHOLD && !optical => Behavior::Conductive,
            _ => Behavior::Dielectric,
        })
    }
}

/// A resolved material with the warnings gsim would have emitted.
///
/// When evaluation fails, the warnings emitted before the failure are not
/// returned (gsim has already printed them).
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// The evaluated properties.
    pub material: ResolvedMaterial,
    /// Warnings, in emission order.
    pub warnings: Vec<MaterialWarning>,
}

/// gsim's `_find_best_covering_model`: the first model that covers the
/// wavelength, else the first with unspecified validity, else none. Every
/// model's coverage is evaluated, as gsim does (an error in a later one counts).
fn find_best_covering_model<'a>(
    models: &[&'a DispersionModel],
    wavelength_um: f64,
) -> Result<Option<&'a DispersionModel>, EvalError> {
    let mut covered = None;
    let mut unspecified = None;
    for model in models {
        if model.validity.is_unspecified() {
            unspecified.get_or_insert(*model);
        } else if model.validity.covers_wavelength(wavelength_um)? {
            covered.get_or_insert(*model);
        }
    }
    Ok(covered.or(unspecified))
}

impl MaterialProperties {
    /// Evaluate at a wavelength (µm), in gsim's order: per-axis models if any
    /// exist, else the best isotropic model, else the base values.
    ///
    /// A tensor base permittivity wins over the selected model's value; a
    /// wavelength-domain model drops the base conductivity.
    ///
    /// # Errors
    ///
    /// Whatever gsim raises: a model without terms, `n² < 0`, a pole, a zero
    /// wavelength against a frequency range, an overflow.
    pub fn evaluate_at_wavelength(&self, wavelength_um: f64) -> Result<Evaluation, EvalError> {
        let mut base = ResolvedMaterial {
            permittivity: self.permittivity.clone(),
            conductivity: self.conductivity.clone(),
            loss_tangent: self.loss_tangent.clone(),
            permeability: self.permeability.clone(),
            material_axes: self.material_axes.clone(),
            model_type: String::new(),
            model_source: String::new(),
            within_validity: true,
            note: NoteKind::None,
        };
        let mut warnings = Vec::new();

        let mut isotropic: Vec<&DispersionModel> = Vec::new();
        let mut per_axis: [Vec<&DispersionModel>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for model in &self.dispersion_models {
            match model.axis {
                None => isotropic.push(model),
                Some(Axis::Xx) => per_axis[0].push(model),
                Some(Axis::Yy) => per_axis[1].push(model),
                Some(Axis::Zz) => per_axis[2].push(model),
            }
        }

        if per_axis.iter().any(|models| !models.is_empty()) {
            let mut eps_components = Vec::with_capacity(3);
            let mut model_types = std::collections::BTreeSet::new();
            let mut model_sources: Vec<String> = Vec::new();
            let mut all_within_validity = true;
            let mut notes = Vec::new();

            for (axis, models) in Axis::ALL.into_iter().zip(&per_axis) {
                let mut model = find_best_covering_model(models, wavelength_um)?;
                if model.is_none() {
                    model = find_best_covering_model(&isotropic, wavelength_um)?;
                }
                let Some(model) = model else {
                    eps_components.push(1.0);
                    notes.push(AxisNote {
                        axis,
                        kind: AxisNoteKind::NoModel,
                    });
                    all_within_validity = false;
                    continue;
                };
                eps_components.push(model.evaluate_permittivity(wavelength_um)?);
                model_types.insert(model.model_type.as_str());
                if !model.source.is_empty() {
                    model_sources.push(format!("{}({})", axis.as_str(), model.source));
                }
                if model.validity.is_unspecified() {
                    notes.push(AxisNote {
                        axis,
                        kind: AxisNoteKind::UnspecifiedValidity,
                    });
                }
            }

            base.permittivity = Some(Value3::List(eps_components));
            if model_types.iter().any(|t| is_optical_name(t)) {
                base.conductivity = None;
            }
            base.model_type = model_types.into_iter().collect::<Vec<_>>().join("/");
            base.model_source = model_sources.join("; ");
            base.within_validity = all_within_validity;
            base.note = if notes.is_empty() {
                NoteKind::None
            } else {
                NoteKind::PerAxis(notes)
            };
            return Ok(Evaluation {
                material: base,
                warnings,
            });
        }

        let selected = if isotropic.is_empty() {
            None
        } else {
            find_best_covering_model(&isotropic, wavelength_um)?
        };

        if let Some(selected) = selected {
            if selected.validity.is_unspecified() {
                base.note = NoteKind::UnspecifiedValidity;
                warnings.push(MaterialWarning::UnspecifiedValidity { wavelength_um });
            }
            let eps = selected.evaluate_permittivity(wavelength_um)?;
            base.permittivity = Some(match &self.permittivity {
                Some(tensor @ Value3::List(_)) => tensor.clone(),
                _ => Value3::Scalar(eps),
            });
            if selected.model_type.is_optical() {
                base.conductivity = None;
            }
            base.model_type = selected.model_type.as_str().to_owned();
            base.model_source = selected.source.clone();
            base.within_validity = true;
            return Ok(Evaluation {
                material: base,
                warnings,
            });
        }

        let conductivity = scalar_of(self.conductivity.as_ref())?;
        let is_conductor = conductivity.is_some_and(|c| c >= CONDUCTIVITY_THRESHOLD);

        // Models exist but none covers this wavelength: the base values are not
        // validated here. Conductors are exempt.
        if !self.dispersion_models.is_empty() && !is_conductor {
            if wavelength_um > 0.0 {
                // gsim formats the frequency into its message; the division
                // can fail for a subnormal wavelength.
                py_div(crate::C0, wavelength_um * 1e-6)?;
            }
            if wavelength_um > 0.0 && wavelength_um <= COVERAGE_WARNING_MAX_WAVELENGTH_UM {
                warnings.push(MaterialWarning::DispersionCoverage { wavelength_um });
            }
            base.within_validity = false;
            base.note = NoteKind::NoCoverage;
            return Ok(Evaluation {
                material: base,
                warnings,
            });
        }

        if self.permittivity.is_some() {
            base.within_validity = true;
            base.note = NoteKind::ConstantPermittivity;
            return Ok(Evaluation {
                material: base,
                warnings,
            });
        }

        base.within_validity = false;
        base.note = if is_conductor {
            NoteKind::ConductiveMaterial
        } else {
            NoteKind::NoPermittivityData
        };
        Ok(Evaluation {
            material: base,
            warnings,
        })
    }

    /// Evaluate at a frequency (Hz): the wavelength is `C0 / f * 1e6` µm.
    ///
    /// # Errors
    ///
    /// As [`MaterialProperties::evaluate_at_wavelength`]; a zero frequency
    /// divides by zero, as in gsim.
    pub fn evaluate_at_frequency(&self, frequency_hz: f64) -> Result<Evaluation, EvalError> {
        let wavelength_um = py_div(crate::C0, frequency_hz)? * 1e6;
        self.evaluate_at_wavelength(wavelength_um)
    }
}

fn is_optical_name(name: &str) -> bool {
    matches!(name, "sellmeier" | "cauchy" | "lorentzian")
}
