//! The layer-stack family through PyO3: `LogicalLayer`,
//! `DerivedLayer`, `LayerLevel`, `LayerStack`.
//!
//! Each wraps the canonical `gdsf_types::tech` value; `LayerStack.layers` is a
//! live mapping, and `LayerLevel.layer`/`derived_layer` round-trip the Python
//! forms (a name, a pair, an int, a `LogicalLayer` or a `DerivedLayer`).
//!

use std::collections::BTreeMap;

use gdsf_sdk::gdsf_types::tech::{
    BroadLayer, DerivedLayer as CoreDerived, LayerLevel as CoreLevel, LayerSpec,
    LayerStack as CoreStack, LogicalLayer as CoreLogical, Operation,
};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};
use pyo3::IntoPyObjectExt;
use serde_json::Value;

fn spec_from_py(value: &Bound<'_, PyAny>) -> PyResult<LayerSpec> {
    if value.is_none() {
        return Ok(LayerSpec::Int(0));
    }
    // A `LayerValue` (from `LayerMap`) first: a named one keeps its name.
    if value.hasattr("name")? && value.hasattr("layer")? {
        let name: String = value.getattr("name")?.extract()?;
        if !name.is_empty() {
            return Ok(LayerSpec::Name(name));
        }
        let layer: i32 = value.getattr("layer")?.extract()?;
        let datatype: i32 = value.getattr("datatype")?.extract()?;
        return Ok(LayerSpec::Pair([layer, datatype]));
    }
    if let Ok(name) = value.extract::<String>() {
        return Ok(LayerSpec::Name(name));
    }
    if let Ok(layer) = value.extract::<i32>() {
        return Ok(LayerSpec::Int(layer));
    }
    let pair: (i32, i32) = value.extract()?;
    Ok(LayerSpec::Pair([pair.0, pair.1]))
}

fn spec_to_py(py: Python<'_>, spec: &LayerSpec) -> PyResult<Py<PyAny>> {
    match spec {
        LayerSpec::Name(name) => name.clone().into_py_any(py),
        LayerSpec::Int(layer) => layer.into_py_any(py),
        LayerSpec::Pair([layer, datatype]) => (*layer, *datatype).into_py_any(py),
    }
}

fn broad_from_py(value: &Bound<'_, PyAny>) -> PyResult<BroadLayer> {
    if let Ok(logical) = value.cast::<LogicalLayer>() {
        return Ok(BroadLayer::Logical(logical.borrow().inner.clone()));
    }
    if let Ok(derived) = value.cast::<DerivedLayer>() {
        return Ok(BroadLayer::Derived(Box::new(
            derived.borrow().inner.clone(),
        )));
    }
    Ok(BroadLayer::Spec(spec_from_py(value)?))
}

fn broad_to_py(py: Python<'_>, broad: &BroadLayer) -> PyResult<Py<PyAny>> {
    match broad {
        BroadLayer::Logical(logical) => Ok(Py::new(
            py,
            LogicalLayer {
                inner: logical.clone(),
            },
        )?
        .into_any()),
        BroadLayer::Derived(derived) => Ok(Py::new(
            py,
            DerivedLayer {
                inner: (**derived).clone(),
            },
        )?
        .into_any()),
        BroadLayer::Spec(spec) => spec_to_py(py, spec),
    }
}

/// A physical layer, by name, pair or number.
///
#[pyclass(name = "LogicalLayer", from_py_object)]
#[derive(Clone)]
pub struct LogicalLayer {
    inner: CoreLogical,
}

#[pymethods]
impl LogicalLayer {
    #[new]
    #[pyo3(signature = (layer = None, sizings_xoffsets = None, sizings_yoffsets = None, sizings_modes = None))]
    fn new(
        layer: Option<Bound<'_, PyAny>>,
        sizings_xoffsets: Option<Vec<i32>>,
        sizings_yoffsets: Option<Vec<i32>>,
        sizings_modes: Option<Vec<i32>>,
    ) -> PyResult<Self> {
        let mut inner = match layer.as_ref() {
            Some(layer) => CoreLogical::new(spec_from_py(layer)?),
            None => CoreLogical::new(LayerSpec::Int(0)),
        };
        if let Some(x) = sizings_xoffsets {
            inner.sizings_xoffsets = x;
        }
        if let Some(y) = sizings_yoffsets {
            inner.sizings_yoffsets = y;
        }
        if let Some(m) = sizings_modes {
            inner.sizings_modes = m;
        }
        Ok(LogicalLayer { inner })
    }

    #[getter]
    fn layer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        spec_to_py(py, &self.inner.layer)
    }

    #[getter]
    fn sizings_xoffsets(&self) -> Vec<i32> {
        self.inner.sizings_xoffsets.clone()
    }

    #[getter]
    fn sizings_yoffsets(&self) -> Vec<i32> {
        self.inner.sizings_yoffsets.clone()
    }

    #[getter]
    fn sizings_modes(&self) -> Vec<i32> {
        self.inner.sizings_modes.clone()
    }

    fn __repr__(&self) -> String {
        format!("LogicalLayer(layer={:?})", self.inner.layer)
    }

    fn __and__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        derived(self, &other, Operation::And)
    }

    fn __or__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        derived(self, &other, Operation::Or)
    }

    fn __add__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        derived(self, &other, Operation::Or)
    }

    fn __xor__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        derived(self, &other, Operation::Xor)
    }

    fn __sub__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        derived(self, &other, Operation::Not)
    }

    /// Two logical layers are equal when their layer and sizings are, as
    /// gdsfactory's dataclass equality.
    ///
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<LogicalLayer>() {
            Ok(other) => self.inner == other.borrow().inner,
            Err(_) => false,
        }
    }

    fn __hash__(&self) -> u64 {
        // Consistent with `__eq__`, which compares the inner model.
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{:?}", self.inner).hash(&mut hasher);
        hasher.finish()
    }
}

fn derived(
    this: &LogicalLayer,
    other: &Bound<'_, PyAny>,
    operation: Operation,
) -> PyResult<DerivedLayer> {
    Ok(DerivedLayer {
        inner: CoreDerived {
            layer1: Box::new(BroadLayer::Logical(this.inner.clone())),
            layer2: Box::new(broad_from_py(other)?),
            operation,
            sizings_xoffsets: vec![0],
            sizings_yoffsets: vec![0],
            sizings_modes: vec![2],
        },
    })
}

/// A boolean operation between two layers.
///
#[pyclass(name = "DerivedLayer", from_py_object)]
#[derive(Clone)]
pub struct DerivedLayer {
    inner: CoreDerived,
}

fn operation_from(value: &Bound<'_, PyAny>) -> PyResult<Operation> {
    let name: String = value.extract()?;
    Ok(match name.as_str() {
        "and" | "&" => Operation::And,
        "or" | "|" => Operation::Or,
        "xor" | "^" => Operation::Xor,
        "not" | "-" => Operation::Not,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown operation {other:?}"
            )))
        }
    })
}

impl DerivedLayer {
    fn symbol(&self) -> &'static str {
        match self.inner.operation {
            Operation::And => "&",
            Operation::Or => "|",
            Operation::Xor => "^",
            Operation::Not => "-",
        }
    }
}

#[pymethods]
impl DerivedLayer {
    #[new]
    #[pyo3(signature = (layer1, layer2, operation = None, sizings_xoffsets = None, sizings_yoffsets = None, sizings_modes = None))]
    fn new(
        layer1: Bound<'_, PyAny>,
        layer2: Bound<'_, PyAny>,
        operation: Option<Bound<'_, PyAny>>,
        sizings_xoffsets: Option<Vec<i32>>,
        sizings_yoffsets: Option<Vec<i32>>,
        sizings_modes: Option<Vec<i32>>,
    ) -> PyResult<Self> {
        Ok(DerivedLayer {
            inner: CoreDerived {
                layer1: Box::new(broad_from_py(&layer1)?),
                layer2: Box::new(broad_from_py(&layer2)?),
                operation: match operation {
                    Some(operation) => operation_from(&operation)?,
                    None => Operation::And,
                },
                sizings_xoffsets: sizings_xoffsets.unwrap_or_else(|| vec![0]),
                sizings_yoffsets: sizings_yoffsets.unwrap_or_else(|| vec![0]),
                sizings_modes: sizings_modes.unwrap_or_else(|| vec![2]),
            },
        })
    }

    #[getter]
    fn sizings_xoffsets(&self) -> Vec<i32> {
        self.inner.sizings_xoffsets.clone()
    }

    #[getter]
    fn sizings_yoffsets(&self) -> Vec<i32> {
        self.inner.sizings_yoffsets.clone()
    }

    #[getter]
    fn sizings_modes(&self) -> Vec<i32> {
        self.inner.sizings_modes.clone()
    }

    /// Two derived layers are equal when their operands, operation and sizings
    /// are, as gdsfactory's.
    ///
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<DerivedLayer>() {
            Ok(other) => self.inner == other.borrow().inner,
            Err(_) => false,
        }
    }

    fn __hash__(&self) -> u64 {
        // Consistent with `__eq__`, which compares the inner model.
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{:?}", self.inner).hash(&mut hasher);
        hasher.finish()
    }

    #[getter]
    fn layer1(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        broad_to_py(py, &self.inner.layer1)
    }

    #[getter]
    fn layer2(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        broad_to_py(py, &self.inner.layer2)
    }

    #[getter]
    fn operation(&self) -> String {
        match self.inner.operation {
            Operation::And => "and".to_owned(),
            Operation::Or => "or".to_owned(),
            Operation::Xor => "xor".to_owned(),
            Operation::Not => "not".to_owned(),
        }
    }

    #[getter]
    fn keyword_to_symbol(&self) -> BTreeMap<String, String> {
        [("and", "&"), ("or", "|"), ("xor", "^"), ("not", "-")]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    #[getter]
    fn symbol_to_keyword(&self) -> BTreeMap<String, String> {
        [("&", "and"), ("|", "or"), ("^", "xor"), ("-", "not")]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    fn get_symbol(&self) -> String {
        self.symbol().to_owned()
    }

    fn __repr__(&self) -> String {
        format!(
            "DerivedLayer({:?} {} {:?})",
            self.inner.layer1,
            self.symbol(),
            self.inner.layer2
        )
    }

    fn __and__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        combine(self, &other, Operation::And)
    }

    fn __or__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        combine(self, &other, Operation::Or)
    }

    fn __add__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        combine(self, &other, Operation::Or)
    }

    fn __xor__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        combine(self, &other, Operation::Xor)
    }

    fn __sub__(&self, other: Bound<'_, PyAny>) -> PyResult<DerivedLayer> {
        combine(self, &other, Operation::Not)
    }
}

fn combine(
    this: &DerivedLayer,
    other: &Bound<'_, PyAny>,
    operation: Operation,
) -> PyResult<DerivedLayer> {
    Ok(DerivedLayer {
        inner: CoreDerived {
            layer1: Box::new(BroadLayer::Derived(Box::new(this.inner.clone()))),
            layer2: Box::new(broad_from_py(other)?),
            operation,
            sizings_xoffsets: vec![0],
            sizings_yoffsets: vec![0],
            sizings_modes: vec![2],
        },
    })
}

/// One fabricated layer.
///
#[pyclass(name = "LayerLevel", from_py_object)]
#[derive(Clone)]
pub struct LayerLevel {
    inner: CoreLevel,
}

#[pymethods]
impl LayerLevel {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut level = CoreLevel {
            layer: BroadLayer::Spec(LayerSpec::Int(0)),
            derived_layer: None,
            thickness: 0.0,
            zmin: 0.0,
            material: None,
            mesh_order: 3,
            sidewall_angle: 0.0,
            width_to_z: 0.0,
            z_to_bias: None,
            bias: None,
            background: false,
            background_exclude_layers: Vec::new(),
            extra: BTreeMap::new(),
        };
        if let Some(kwargs) = kwargs {
            for (key, value) in kwargs.iter() {
                let key: String = key.extract()?;
                match key.as_str() {
                    "name" => {
                        level
                            .extra
                            .insert("name".to_owned(), Value::String(value.extract()?));
                    }
                    "layer" => level.layer = broad_from_py(&value)?,
                    "derived_layer" => {
                        if !value.is_none() {
                            let logical: Bound<'_, LogicalLayer> = value.extract()?;
                            level.derived_layer = Some(logical.borrow().inner.clone());
                        }
                    }
                    "thickness" => level.thickness = value.extract()?,
                    "zmin" => level.zmin = value.extract()?,
                    "mesh_order" => level.mesh_order = value.extract()?,
                    "sidewall_angle" => level.sidewall_angle = value.extract()?,
                    "width_to_z" => level.width_to_z = value.extract()?,
                    // Match the numeric types read by CoreStack::from_json. If
                    // left in extra, integer inputs change the process hash on reload.
                    "z_to_bias" => level.z_to_bias = value.extract()?,
                    "bias" => {
                        level.bias = serde_json::from_value(json_value(&value)?)
                            .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    }
                    "material" => level.material = Some(value.extract()?),
                    "background" => level.background = value.extract()?,
                    "background_exclude_layers" => {
                        let mut specs = Vec::new();
                        for item in value.try_iter()? {
                            specs.push(spec_from_py(&item?)?);
                        }
                        level.background_exclude_layers = specs;
                    }
                    "info" => {
                        level.extra.insert("info".to_owned(), json_value(&value)?);
                    }
                    _ => {
                        level.extra.insert(key, json_value(&value)?);
                    }
                }
            }
        }
        Ok(LayerLevel { inner: level })
    }

    #[getter]
    fn name(&self) -> Option<String> {
        self.inner.name().map(str::to_owned)
    }

    #[getter]
    fn layer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        broad_to_py(py, &self.inner.layer)
    }

    #[getter]
    fn derived_layer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.derived_layer {
            Some(logical) => Ok(Py::new(
                py,
                LogicalLayer {
                    inner: logical.clone(),
                },
            )?
            .into_any()),
            None => Ok(py.None()),
        }
    }

    #[getter]
    fn thickness(&self) -> f64 {
        self.inner.thickness
    }

    #[getter]
    fn zmin(&self) -> f64 {
        self.inner.zmin
    }

    #[getter]
    fn mesh_order(&self) -> i32 {
        self.inner
            .extra
            .get("info")
            .and_then(|info| info.get("mesh_order"))
            .and_then(Value::as_i64)
            .map(|order| order as i32)
            .unwrap_or(self.inner.mesh_order)
    }

    #[getter]
    fn sidewall_angle(&self) -> f64 {
        self.inner.sidewall_angle
    }

    #[getter]
    fn material(&self) -> Option<String> {
        self.inner.material.clone()
    }

    /// Whether this level fills the component's bounding box (`to_3d`), the
    /// gdsfactory `LayerLevel.background` flag the constructor already takes.
    #[getter]
    fn background(&self) -> bool {
        self.inner.background
    }

    /// The layers a background level is etched through, the gdsfactory
    /// `LayerLevel.background_exclude_layers` list the constructor already takes.
    #[getter]
    fn background_exclude_layers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .background_exclude_layers
            .iter()
            .map(|spec| spec_to_py(py, spec))
            .collect()
    }

    #[getter]
    fn info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let info = self.inner.extra.get("info").cloned().unwrap_or(Value::Null);
        Ok(py
            .import("json")?
            .call_method1("loads", (info.to_string(),))?
            .unbind())
    }

    #[getter]
    fn bounds(&self) -> (f64, f64) {
        (self.inner.zmin, self.inner.zmin + self.inner.thickness)
    }
}

/// A stack of levels, with a **live** `layers` mapping.
///
#[pyclass(name = "LayerStack", subclass, dict, from_py_object)]
#[derive(Clone, Default)]
pub struct LayerStack {
    inner: CoreStack,
}

fn json_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    let text: String = value
        .py()
        .import("json")?
        .call_method1("dumps", (value,))?
        .extract()?;
    serde_json::from_str(&text).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// A layer spec as Python source: a name quoted, a pair a tuple, an int bare.
fn render_spec(spec: &LayerSpec) -> String {
    match spec {
        LayerSpec::Name(name) => crate::py_repr(name),
        LayerSpec::Int(layer) => layer.to_string(),
        LayerSpec::Pair([layer, datatype]) => format!("({layer}, {datatype})"),
    }
}

fn render_logical(logical: &CoreLogical) -> String {
    format!(
        "LogicalLayer(layer={}{})",
        render_spec(&logical.layer),
        render_sizings(
            &logical.sizings_xoffsets,
            &logical.sizings_yoffsets,
            &logical.sizings_modes
        )
    )
}

/// The sizing arguments of a layer, the ones at their default left out.
fn render_sizings(xoffsets: &[i32], yoffsets: &[i32], modes: &[i32]) -> String {
    let mut args = String::new();
    for (name, value, default) in [
        ("sizings_xoffsets", xoffsets, 0),
        ("sizings_yoffsets", yoffsets, 0),
        ("sizings_modes", modes, 2),
    ] {
        if value != [default] {
            args.push_str(&format!(", {name}={value:?}"));
        }
    }
    args
}

/// A layer expression as Python source.
///
fn render_broad(broad: &BroadLayer) -> String {
    match broad {
        BroadLayer::Spec(spec) => render_spec(spec),
        BroadLayer::Logical(logical) => render_logical(logical),
        BroadLayer::Derived(derived) => format!(
            "DerivedLayer(layer1={}, layer2={}, operation={}{})",
            render_broad(&derived.layer1),
            render_broad(&derived.layer2),
            crate::py_repr(&format!("{:?}", derived.operation).to_lowercase()),
            render_sizings(
                &derived.sizings_xoffsets,
                &derived.sizings_yoffsets,
                &derived.sizings_modes
            )
        ),
    }
}

/// A level as the `LayerLevel(...)` call that declares it, defaults left out.
///
/// Every field the model holds is written, so a `LayerLevel(...)` read back
/// gives the same `to_dict`: the typed fields, `z_to_bias` and `bias`, and the
/// `extra` map (`name`, `info`, …). The level's key in the stack is its dict key,
/// so `name` is written only when the level itself carries it.
fn render_level(_name: &str, level: &CoreLevel) -> String {
    let mut args = vec![format!("layer={}", render_broad(&level.layer))];
    if let Some(derived) = &level.derived_layer {
        args.push(format!("derived_layer={}", render_logical(derived)));
    }
    if level.thickness != 0.0 {
        args.push(format!("thickness={}", level.thickness));
    }
    if level.zmin != 0.0 {
        args.push(format!("zmin={}", level.zmin));
    }
    if let Some(material) = &level.material {
        args.push(format!("material={}", crate::py_repr(material)));
    }
    if level.mesh_order != 3 {
        args.push(format!("mesh_order={}", level.mesh_order));
    }
    if level.sidewall_angle != 0.0 {
        args.push(format!("sidewall_angle={}", level.sidewall_angle));
    }
    if level.width_to_z != 0.0 {
        args.push(format!("width_to_z={}", level.width_to_z));
    }
    if let Some(z_to_bias) = &level.z_to_bias {
        let value = serde_json::to_value(z_to_bias).unwrap_or(Value::Null);
        args.push(format!("z_to_bias={}", crate::tech::render_json(&value)));
    }
    if let Some(bias) = &level.bias {
        let value = serde_json::to_value(bias).unwrap_or(Value::Null);
        args.push(format!("bias={}", crate::tech::render_json(&value)));
    }
    if level.background {
        args.push("background=True".to_owned());
    }
    if !level.background_exclude_layers.is_empty() {
        let layers: Vec<String> = level
            .background_exclude_layers
            .iter()
            .map(render_spec)
            .collect();
        args.push(format!(
            "background_exclude_layers=({},)",
            layers.join(", ")
        ));
    }
    // The remaining fields (`name`, `info`, a `bias` a caller set, …) flatten
    // into `to_dict`, so they must be written too.
    for (key, value) in &level.extra {
        args.push(format!("{key}={}", crate::tech::render_json(value)));
    }
    format!("LayerLevel({})", args.join(", "))
}

#[pymethods]
impl LayerStack {
    /// Independent snapshot of the native data, without Python live views.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    #[new]
    #[pyo3(signature = (layers = None))]
    fn new(layers: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut inner = CoreStack::default();
        if let Some(layers) = layers {
            if let Ok(layers) = layers.cast::<PyDict>() {
                for (name, level) in layers.iter() {
                    let name: String = name.extract()?;
                    let level: Bound<'_, LayerLevel> = level.extract()?;
                    inner.layers.insert(name, level.borrow().inner.clone());
                }
            } else if let Ok(stack) = layers.cast::<LayerStack>() {
                inner = stack.borrow().inner.clone();
            }
        }
        Ok(LayerStack { inner })
    }

    #[getter]
    fn layers(slf: Bound<'_, Self>) -> LayerStackMap {
        LayerStackMap {
            owner: slf.unbind(),
        }
    }

    fn __getitem__(&self, name: &str) -> PyResult<LayerLevel> {
        match self.inner.layers.get(name) {
            Some(level) => Ok(LayerLevel {
                inner: level.clone(),
            }),
            None => Err(PyKeyError::new_err(format!("{name:?} not in the stack"))),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names: Vec<String> = self.inner.levels().map(|(name, _)| name.clone()).collect();
        Ok(PyList::new(py, names)?.into_any().unbind())
    }

    /// A copy with only the named layers.
    fn filter(&self, names: Vec<String>) -> LayerStack {
        let mut inner = CoreStack::default();
        for (name, level) in self.inner.levels() {
            if names.iter().any(|wanted| wanted == name) {
                inner.layers.insert(name.clone(), level.clone());
            }
        }
        LayerStack { inner }
    }

    /// Alias of `filter`, as gdsfactory's `LayerStack.filtered`.
    fn filtered(&self, names: Vec<String>) -> LayerStack {
        self.filter(names)
    }

    /// A deep copy, as pydantic's `model_copy`.
    fn model_copy(&self) -> LayerStack {
        self.clone()
    }

    /// The levels as gdsfactory's data, in declaration order.
    ///
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = serde_json::to_value(&self.inner).unwrap_or(Value::Null);
        let layers = value.get("layers").cloned().unwrap_or(Value::Null);
        Ok(py
            .import("json")?
            .call_method1("loads", (layers.to_string(),))?
            .unbind())
    }

    /// Parse gdsfactory's `layer_stack.json`.
    ///
    #[classmethod]
    fn from_json(_cls: &Bound<'_, pyo3::types::PyType>, text: &Bound<'_, PyAny>) -> PyResult<Self> {
        let text = if let Ok(text) = text.extract::<String>() {
            if text.trim_start().starts_with('{') {
                text
            } else {
                std::fs::read_to_string(&text)
                    .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?
            }
        } else {
            let path: String = text.str()?.to_string();
            std::fs::read_to_string(&path)
                .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?
        };
        let inner = CoreStack::from_json(&text).map_err(PyValueError::new_err)?;
        Ok(LayerStack { inner })
    }

    /// Write the stack as gdsfactory's `layer_stack.json`.
    ///
    fn to_json(&self, py: Python<'_>, text: &Bound<'_, PyAny>) -> PyResult<()> {
        let text: String = text.str()?.to_string();
        let path = py
            .import("pathlib")?
            .call_method1("Path", (text.clone(),))?;
        let mkdir = PyDict::new(py);
        mkdir.set_item("parents", true)?;
        mkdir.set_item("exist_ok", true)?;
        path.getattr("parent")?
            .call_method("mkdir", (), Some(&mkdir))?;
        std::fs::write(
            &text,
            format!(
                "{}
",
                self.inner.to_json()
            ),
        )
        .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
        Ok(())
    }

    /// Print the stack as a plain text table.
    fn pprint(&self) {
        println!("name  layer  thickness  material  sidewall_angle");
        for (name, level) in self.inner.levels() {
            println!(
                "{}  {:?}  {}  {}  {}",
                name,
                level.layer,
                level.thickness,
                level.material.clone().unwrap_or_default(),
                level.sidewall_angle
            );
        }
    }

    /// This stack as the `LayerStack(...)` call that declares it.
    ///
    fn to_source(&self) -> String {
        let mut body = String::new();
        for (name, level) in self.inner.levels() {
            body.push_str(&format!(
                "        {}: {},\n",
                crate::py_repr(name),
                render_level(name, level)
            ));
        }
        if body.is_empty() {
            return "LayerStack()".to_owned();
        }
        format!("LayerStack(layers={{\n{body}    }})")
    }

    fn get_layer_to_thickness(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        layer_map(py, &self.inner, |level| level.thickness.into_py_any(py))
    }

    fn get_layer_to_zmin(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        layer_map(py, &self.inner, |level| level.zmin.into_py_any(py))
    }

    fn get_layer_to_material(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        layer_map(py, &self.inner, |level| {
            level.material.clone().into_py_any(py)
        })
    }

    fn get_layer_to_sidewall_angle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        layer_map(py, &self.inner, |level| {
            level.sidewall_angle.into_py_any(py)
        })
    }

    fn get_layer_to_info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        layer_map(py, &self.inner, |level| {
            let info = level.extra.get("info").cloned().unwrap_or(Value::Null);
            Ok(py
                .import("json")?
                .call_method1("loads", (info.to_string(),))?
                .unbind())
        })
    }

    fn get_layer_to_mesh_order(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for level in self.inner.layers.values() {
            let value = level
                .extra
                .get("info")
                .and_then(|info| info.get("mesh_order"))
                .and_then(Value::as_i64)
                .map(|order| order as i32)
                .unwrap_or(level.mesh_order);
            dict.set_item(broad_to_py(py, &level.layer)?, value)?;
        }
        Ok(dict.into_any().unbind())
    }

    fn get_layer_to_layername(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for (name, level) in self.inner.levels() {
            if let Some(key) = level.output_key() {
                let entry = dict.get_item((key.layer, key.datatype))?;
                match entry {
                    Some(list) => {
                        list.call_method1("append", (name.clone(),))?;
                    }
                    None => {
                        dict.set_item((key.layer, key.datatype), PyList::new(py, [name.clone()])?)?;
                    }
                }
            }
        }
        Ok(dict.into_any().unbind())
    }
}

fn layer_map<F>(py: Python<'_>, stack: &CoreStack, value: F) -> PyResult<Py<PyAny>>
where
    F: Fn(&CoreLevel) -> PyResult<Py<PyAny>>,
{
    let dict = PyDict::new(py);
    for level in stack.layers.values() {
        // gdsfactory keys these maps by the level's layer (a name, pair or
        // boolean expression), not by its resolved output key.
        //
        dict.set_item(broad_to_py(py, &level.layer)?, value(level)?)?;
    }
    Ok(dict.into_any().unbind())
}

/// A **live** mapping of a [`LayerStack`]'s levels.
///
#[pyclass(name = "LayerStackMap")]
struct LayerStackMap {
    owner: Py<LayerStack>,
}

#[pymethods]
impl LayerStackMap {
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<LayerLevel> {
        match self.owner.bind(py).borrow().inner.layers.get(key) {
            Some(level) => Ok(LayerLevel {
                inner: level.clone(),
            }),
            None => Err(PyKeyError::new_err(key.to_owned())),
        }
    }

    fn __setitem__(&self, py: Python<'_>, key: String, level: LayerLevel) -> PyResult<()> {
        self.owner
            .bind(py)
            .borrow_mut()
            .inner
            .layers
            .insert(key, level.inner);
        Ok(())
    }

    fn __delitem__(&self, py: Python<'_>, key: &str) -> PyResult<()> {
        self.owner.bind(py).borrow_mut().inner.layers.remove(key);
        Ok(())
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> bool {
        self.owner.bind(py).borrow().inner.layers.contains_key(key)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.bind(py).borrow().inner.len()
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names: Vec<String> = self
            .owner
            .bind(py)
            .borrow()
            .inner
            .levels()
            .map(|(name, _)| name.clone())
            .collect();
        Ok(PyList::new(py, names)?.into_any().unbind())
    }

    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values: Vec<Py<LayerLevel>> = self
            .owner
            .bind(py)
            .borrow()
            .inner
            .levels()
            .map(|(_, level)| {
                Py::new(
                    py,
                    LayerLevel {
                        inner: level.clone(),
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, values)?.into_any().unbind())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<(String, Py<LayerLevel>)> = self
            .owner
            .bind(py)
            .borrow()
            .inner
            .levels()
            .map(|(name, level)| {
                Py::new(
                    py,
                    LayerLevel {
                        inner: level.clone(),
                    },
                )
                .map(|level| (name.clone(), level))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }
}
