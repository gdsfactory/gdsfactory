//! The bigger tech types through PyO3: `LayerView`/`LayerViews`.
//!
//! `LayerMap` is in `lib.rs`; this holds the views, wrapping the canonical
//! `gdsf_types::tech` value. `LayerViews.layer_views` is a **live mapping**
//! ([`LayerViewsMap`]): writing through it writes the Rust map, so the existing
//! `views.layer_views[name] = LayerView(...)` idiom keeps working.
//!

use std::collections::BTreeMap;

use gdsf_sdk::gdsf_types::tech::{LayerView as CoreView, LayerViews as CoreViews};
use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};
use pyo3::IntoPyObjectExt;
use serde_json::Value;

/// A Python value (a `Color`, a hex string) as the JSON the core stores.
fn core_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(text) = value.extract::<String>() {
        return Ok(Value::String(text));
    }
    if value.hasattr("as_hex")? {
        let hex: String = value.call_method0("as_hex")?.extract()?;
        return Ok(Value::String(hex));
    }
    Err(PyValueError::new_err(format!(
        "cannot store {value:?} as a tech value"
    )))
}

fn py_value(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::String(text) => text.clone().into_py_any(py),
        Value::Bool(flag) => flag.into_py_any(py),
        Value::Number(number) => number
            .as_i64()
            .map(|n| n.into_py_any(py))
            .unwrap_or_else(|| number.as_f64().unwrap_or(0.0).into_py_any(py)),
        other => Ok(py
            .import("json")?
            .call_method1("loads", (other.to_string(),))?
            .unbind()),
    }
}

fn pair_core(value: &Bound<'_, PyAny>) -> PyResult<Option<[i32; 2]>> {
    if value.is_none() {
        return Ok(None);
    }
    if let Ok(pair) = value.extract::<(i32, i32)>() {
        return Ok(Some([pair.0, pair.1]));
    }
    if let Ok(items) = value.extract::<Vec<i32>>() {
        if let [layer, datatype] = items.as_slice() {
            return Ok(Some([*layer, *datatype]));
        }
    }
    Err(PyValueError::new_err(
        "a layer must be a (layer, datatype) pair",
    ))
}

/// A KLayout hatch pattern, as gdsfactory's `HatchPattern`.
///
#[pyclass(name = "HatchPattern", from_py_object)]
#[derive(Clone, Default)]
pub struct HatchPattern {
    #[pyo3(get, set)]
    pub name: Option<String>,
    #[pyo3(get, set)]
    pub order: Option<i32>,
    #[pyo3(get, set)]
    pub custom_pattern: Option<String>,
}

#[pymethods]
impl HatchPattern {
    #[new]
    #[pyo3(signature = (name = None, order = None, custom_pattern = None))]
    fn new(name: Option<String>, order: Option<i32>, custom_pattern: Option<String>) -> Self {
        HatchPattern {
            name,
            order,
            custom_pattern,
        }
    }
}

/// A KLayout line style, as gdsfactory's `LineStyle`.
///
#[pyclass(name = "LineStyle", from_py_object)]
#[derive(Clone, Default)]
pub struct LineStyle {
    #[pyo3(get, set)]
    pub name: Option<String>,
    #[pyo3(get, set)]
    pub order: Option<i32>,
    #[pyo3(get, set)]
    pub custom_style: Option<String>,
}

#[pymethods]
impl LineStyle {
    #[new]
    #[pyo3(signature = (name = None, order = None, custom_style = None))]
    fn new(name: Option<String>, order: Option<i32>, custom_style: Option<String>) -> Self {
        LineStyle {
            name,
            order,
            custom_style,
        }
    }
}

/// A material's refractive-index data, as gdsfactory's `materials_index` value: **data**, not a Python function, so a process entry names
/// it by construction.
///
#[pyclass(name = "Material", from_py_object)]
#[derive(Clone, Default)]
pub struct Material {
    inner: gdsf_sdk::gdsf_types::tech::Material,
}

#[pymethods]
impl Material {
    /// Independent snapshot of the native data, without Python live views.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    #[new]
    #[pyo3(signature = (name, wavelengths, refractive_indices))]
    fn new(name: String, wavelengths: Vec<f64>, refractive_indices: Vec<f64>) -> Self {
        Material {
            inner: gdsf_sdk::gdsf_types::tech::Material::new(name, wavelengths, refractive_indices),
        }
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn wavelengths(&self) -> Vec<f64> {
        self.inner.wavelengths.clone()
    }

    #[getter]
    fn refractive_indices(&self) -> Vec<f64> {
        self.inner.refractive_indices.clone()
    }

    /// The refractive index at `wav` (um), interpolated linearly, exactly as
    /// `np.interp` (so a scalar is a scalar and an array an array).
    fn __call__(&self, py: Python<'_>, wav: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let np = py.import("numpy")?;
        let wav = np.call_method1("asarray", (wav,))?;
        let wavelengths = PyList::new(py, &self.inner.wavelengths)?;
        let indices = PyList::new(py, &self.inner.refractive_indices)?;
        Ok(np
            .call_method1("interp", (wav, wavelengths, indices))?
            .unbind())
    }

    /// The material as plain data.
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("name", &self.inner.name)?;
        dict.set_item("wavelengths", self.inner.wavelengths.clone())?;
        dict.set_item("refractive_indices", self.inner.refractive_indices.clone())?;
        Ok(dict.into_any().unbind())
    }
}

/// One layer's look, as gdsfactory's `LayerView`.
///
#[pyclass(name = "LayerView", from_py_object)]
#[derive(Clone, Default)]
pub struct LayerView {
    inner: CoreView,
}

impl LayerView {
    fn current_name(&self) -> Option<String> {
        self.inner
            .extra
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned)
    }

    fn assign_name(&mut self, name: Option<String>) {
        match name {
            Some(name) => {
                self.inner
                    .extra
                    .insert("name".to_owned(), Value::String(name));
            }
            None => {
                self.inner.extra.remove("name");
            }
        }
    }

    /// The core view as gdsfactory's JSON, `name`/`color` alias keys dropped.
    fn core_dict(&self) -> Value {
        let mut body = serde_json::to_value(&self.inner).unwrap_or(Value::Null);
        if let Value::Object(fields) = &mut body {
            fields.remove("name");
            fields.remove("color");
        }
        body
    }
}

#[pymethods]
impl LayerView {
    #[new]
    #[pyo3(signature = (
        name = None, info = None, layer = None, layer_in_name = false,
        color = None, frame_color = None, fill_color = None,
        frame_brightness = 0, fill_brightness = 0, hatch_pattern = None,
        line_style = None, valid = true, visible = true, transparent = false,
        width = None, marked = false, xfill = false, animation = 0,
        group_members = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: Option<String>,
        info: Option<String>,
        layer: Option<Bound<'_, PyAny>>,
        layer_in_name: bool,
        color: Option<Bound<'_, PyAny>>,
        frame_color: Option<Bound<'_, PyAny>>,
        fill_color: Option<Bound<'_, PyAny>>,
        frame_brightness: i32,
        fill_brightness: i32,
        hatch_pattern: Option<Bound<'_, PyAny>>,
        line_style: Option<Bound<'_, PyAny>>,
        valid: bool,
        visible: bool,
        transparent: bool,
        width: Option<i32>,
        marked: bool,
        xfill: bool,
        animation: i32,
        group_members: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut view = CoreView {
            info,
            layer_in_name,
            frame_brightness,
            fill_brightness,
            valid,
            visible,
            transparent,
            width,
            marked,
            xfill,
            animation,
            ..CoreView::default()
        };
        if let Some(layer) = layer.as_ref() {
            view.layer = pair_core(layer)?;
        }
        if let Some(value) = frame_color.as_ref() {
            view.frame_color = Some(core_value(value)?);
        }
        if let Some(value) = fill_color.as_ref() {
            view.fill_color = Some(core_value(value)?);
        }
        if let Some(value) = color.as_ref() {
            let stored = core_value(value)?;
            if view.frame_color.is_none() {
                view.frame_color = Some(stored.clone());
            }
            if view.fill_color.is_none() {
                view.fill_color = Some(stored);
            }
        }
        if let Some(value) = hatch_pattern.as_ref() {
            view.hatch_pattern = Some(core_value(value)?);
        }
        if let Some(value) = line_style.as_ref() {
            view.line_style = Some(core_value(value)?);
        }
        if let Some(members) = group_members {
            let mut out = std::collections::BTreeMap::new();
            for (key, member) in members.iter() {
                let key: String = key.extract()?;
                if let Ok(member) = member.cast::<LayerView>() {
                    out.insert(key, member.borrow().inner.clone());
                }
            }
            view.group_members = out;
        }
        let mut out = LayerView { inner: view };
        out.assign_name(name);
        Ok(out)
    }

    #[getter]
    fn name(&self) -> Option<String> {
        self.current_name()
    }

    #[setter]
    fn set_name(&mut self, name: Option<String>) {
        self.assign_name(name);
    }

    #[getter]
    fn info(&self) -> Option<String> {
        self.inner.info.clone()
    }

    #[setter]
    fn set_info(&mut self, info: Option<String>) {
        self.inner.info = info;
    }

    #[getter]
    fn layer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.layer {
            Some([layer, datatype]) => (layer, datatype).into_py_any(py),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_layer(&mut self, layer: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.layer = match layer.as_ref() {
            Some(layer) => pair_core(layer)?,
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn layer_in_name(&self) -> bool {
        self.inner.layer_in_name
    }

    #[setter]
    fn set_layer_in_name(&mut self, value: bool) {
        self.inner.layer_in_name = value;
    }

    #[getter]
    fn frame_color(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self
            .inner
            .frame_color
            .as_ref()
            .or_else(|| self.inner.extra.get("color"))
        {
            Some(value) => py_value(py, value),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_frame_color(&mut self, value: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.frame_color = match value.as_ref() {
            Some(value) => Some(core_value(value)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn fill_color(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self
            .inner
            .fill_color
            .as_ref()
            .or_else(|| self.inner.extra.get("color"))
        {
            Some(value) => py_value(py, value),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_fill_color(&mut self, value: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.fill_color = match value.as_ref() {
            Some(value) => Some(core_value(value)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn frame_brightness(&self) -> i32 {
        self.inner.frame_brightness
    }

    #[setter]
    fn set_frame_brightness(&mut self, value: i32) {
        self.inner.frame_brightness = value;
    }

    #[getter]
    fn fill_brightness(&self) -> i32 {
        self.inner.fill_brightness
    }

    #[setter]
    fn set_fill_brightness(&mut self, value: i32) {
        self.inner.fill_brightness = value;
    }

    #[getter]
    fn hatch_pattern(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.hatch_pattern {
            Some(value) => py_value(py, value),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_hatch_pattern(&mut self, value: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.hatch_pattern = match value.as_ref() {
            Some(value) => Some(core_value(value)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn line_style(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.line_style {
            Some(value) => py_value(py, value),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_line_style(&mut self, value: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        self.inner.line_style = match value.as_ref() {
            Some(value) => Some(core_value(value)?),
            None => None,
        };
        Ok(())
    }

    #[getter]
    fn valid(&self) -> bool {
        self.inner.valid
    }

    #[setter]
    fn set_valid(&mut self, value: bool) {
        self.inner.valid = value;
    }

    #[getter]
    fn visible(&self) -> bool {
        self.inner.visible
    }

    #[setter]
    fn set_visible(&mut self, value: bool) {
        self.inner.visible = value;
    }

    #[getter]
    fn transparent(&self) -> bool {
        self.inner.transparent
    }

    #[setter]
    fn set_transparent(&mut self, value: bool) {
        self.inner.transparent = value;
    }

    #[getter]
    fn width(&self) -> Option<i32> {
        self.inner.width
    }

    #[setter]
    fn set_width(&mut self, value: Option<i32>) {
        self.inner.width = value;
    }

    #[getter]
    fn marked(&self) -> bool {
        self.inner.marked
    }

    #[setter]
    fn set_marked(&mut self, value: bool) {
        self.inner.marked = value;
    }

    #[getter]
    fn xfill(&self) -> bool {
        self.inner.xfill
    }

    #[setter]
    fn set_xfill(&mut self, value: bool) {
        self.inner.xfill = value;
    }

    #[getter]
    fn animation(&self) -> i32 {
        self.inner.animation
    }

    #[setter]
    fn set_animation(&mut self, value: i32) {
        self.inner.animation = value;
    }

    #[getter]
    fn group_members(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for (name, member) in &self.inner.group_members {
            dict.set_item(
                name,
                Py::new(
                    py,
                    LayerView {
                        inner: member.clone(),
                    },
                )?,
            )?;
        }
        Ok(dict.into_any().unbind())
    }

    #[setter]
    fn set_group_members(&mut self, members: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut out = std::collections::BTreeMap::new();
        for (key, member) in members.iter() {
            let key: String = key.extract()?;
            if let Ok(member) = member.cast::<LayerView>() {
                out.insert(key, member.borrow().inner.clone());
            }
        }
        self.inner.group_members = out;
        Ok(())
    }

    /// The view as gdsfactory's JSON data.
    ///
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("json")?
            .call_method1("loads", (self.core_dict().to_string(),))?
            .unbind())
    }
}

/// A **live** mapping of a [`LayerViews`]'s views: reading and writing
/// go through to the Rust map, so `views.layer_views[name] = view` keeps
/// working.
///
#[pyclass(name = "LayerViewsMap")]
struct LayerViewsMap {
    owner: Py<LayerViews>,
}

#[pymethods]
impl LayerViewsMap {
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<LayerView> {
        match self.owner.bind(py).borrow().inner.get(key) {
            Some(view) => Ok(LayerView {
                inner: view.clone(),
            }),
            None => Err(PyKeyError::new_err(key.to_owned())),
        }
    }

    fn __setitem__(&self, py: Python<'_>, key: String, view: LayerView) -> PyResult<()> {
        self.owner
            .bind(py)
            .borrow_mut()
            .inner
            .layer_views
            .insert(key, view.inner);
        Ok(())
    }

    fn __delitem__(&self, py: Python<'_>, key: &str) -> PyResult<()> {
        self.owner
            .bind(py)
            .borrow_mut()
            .inner
            .layer_views
            .remove(key);
        Ok(())
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> bool {
        self.owner
            .bind(py)
            .borrow()
            .inner
            .layer_views
            .contains_key(key)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.bind(py).borrow().inner.len()
    }

    #[pyo3(signature = (key, default = None))]
    fn get(&self, py: Python<'_>, key: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        match self.owner.bind(py).borrow().inner.get(key) {
            Some(view) => Ok(Py::new(
                py,
                LayerView {
                    inner: view.clone(),
                },
            )?
            .into_any()),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names: Vec<String> = self
            .owner
            .bind(py)
            .borrow()
            .inner
            .views()
            .map(|(n, _)| n.clone())
            .collect();
        Ok(PyList::new(py, names)?.into_any().unbind())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<(String, Py<LayerView>)> = self
            .owner
            .bind(py)
            .borrow()
            .inner
            .views()
            .map(|(name, view)| {
                Py::new(
                    py,
                    LayerView {
                        inner: view.clone(),
                    },
                )
                .map(|view| (name.clone(), view))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, items)?.into_any().unbind())
    }
}

/// The first `layer/datatype` in a KLayout `.lyp` text (`1/0@1`, `M1 41/0`): its
/// byte range, and the pair unless either side is a `*`.
fn find_lyp_layer(text: &str) -> Option<(std::ops::Range<usize>, Option<[i32; 2]>)> {
    text.match_indices('/').find_map(|(slash, _)| {
        let digits = |text: &str| text.bytes().take_while(u8::is_ascii_digit).count();
        let (left, right) = (&text[..slash], &text[slash + 1..]);
        let before = left.bytes().rev().take_while(u8::is_ascii_digit).count();
        let start = slash - before.max(usize::from(left.ends_with('*')));
        let end = slash + 1 + digits(right).max(usize::from(right.starts_with('*')));
        if start == slash || end == slash + 1 {
            return None;
        }
        let pair = text[start..slash]
            .parse()
            .ok()
            .zip(text[slash + 1..end].parse().ok())
            .map(|(layer, datatype)| [layer, datatype]);
        Some((start..end, pair))
    })
}

/// A JSON value as Python source: the literal that rebuilds it.
pub(crate) fn render_json(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => crate::py_repr(text),
        Value::Array(items) => {
            let inner = items.iter().map(render_json).collect::<Vec<_>>().join(", ");
            format!("[{inner}]")
        }
        Value::Object(fields) => {
            let inner = fields
                .iter()
                .map(|(key, value)| format!("{}: {}", crate::py_repr(key), render_json(value)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

/// A view as the `LayerView(...)` call that declares it, defaults left out.
fn render_view(view: &CoreView) -> String {
    let mut args = Vec::new();
    if let Some([layer, datatype]) = view.layer {
        args.push(format!("layer=({layer}, {datatype})"));
    }
    if view.layer_in_name {
        args.push("layer_in_name=True".to_owned());
    }
    for (key, value) in [
        ("frame_color", &view.frame_color),
        ("fill_color", &view.fill_color),
    ] {
        if let Some(Value::String(text)) = value {
            args.push(format!("{key}={}", crate::py_repr(text)));
        }
    }
    if view.frame_brightness != 0 {
        args.push(format!("frame_brightness={}", view.frame_brightness));
    }
    if view.fill_brightness != 0 {
        args.push(format!("fill_brightness={}", view.fill_brightness));
    }
    for (key, value) in [
        ("hatch_pattern", &view.hatch_pattern),
        ("line_style", &view.line_style),
    ] {
        if let Some(Value::String(text)) = value {
            args.push(format!("{key}={}", crate::py_repr(text)));
        }
    }
    if !view.valid {
        args.push("valid=False".to_owned());
    }
    if !view.visible {
        args.push("visible=False".to_owned());
    }
    if view.transparent {
        args.push("transparent=True".to_owned());
    }
    if let Some(width) = view.width {
        args.push(format!("width={width}"));
    }
    if view.marked {
        args.push("marked=True".to_owned());
    }
    if view.xfill {
        args.push("xfill=True".to_owned());
    }
    if view.animation != 0 {
        args.push(format!("animation={}", view.animation));
    }
    if let Some(info) = view.extra.get("info") {
        args.push(format!("info={}", render_json(info)));
    }
    if !view.group_members.is_empty() {
        let inner = view
            .group_members
            .iter()
            .map(|(name, member)| format!("{}: {}", crate::py_repr(name), render_view(member)))
            .collect::<Vec<_>>()
            .join(", ");
        args.push(format!("group_members={{{inner}}}"));
    }
    format!("LayerView({})", args.join(", "))
}

/// A set of layer views, as gdsfactory's `LayerViews`.
///
#[pyclass(name = "LayerViews", subclass, dict, from_py_object)]
#[derive(Clone, Default)]
pub struct LayerViews {
    inner: CoreViews,
}

#[pymethods]
impl LayerViews {
    /// Independent snapshot of the native data, without Python live views.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    #[new]
    #[pyo3(signature = (layer_views = None, custom_dither_patterns = None, custom_line_styles = None, layers = None))]
    fn new(
        layer_views: Option<&Bound<'_, PyAny>>,
        custom_dither_patterns: Option<&Bound<'_, PyAny>>,
        custom_line_styles: Option<&Bound<'_, PyAny>>,
        layers: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = CoreViews::default();
        if let Some(layer_views) = layer_views {
            if let Ok(views) = layer_views.cast::<PyDict>() {
                for (name, view) in views.iter() {
                    let name: String = name.extract()?;
                    if let Ok(view) = view.cast::<LayerView>() {
                        inner.layer_views.insert(name, view.borrow().inner.clone());
                    }
                }
            } else if let Ok(views) = layer_views.cast::<LayerViews>() {
                inner.layer_views = views.borrow().inner.layer_views.clone();
            } else if let Some(path) = path_of(layer_views)? {
                // gdsfactory 9's `LayerViews(path)`: read the file, detecting
                // YAML, JSON or KLayout `.lyp` from it, so the source needs no
                // `from_yaml`/`from_lyp` rewrite.
                //
                inner = views_from_path(&path).map_err(PyValueError::new_err)?;
            }
        }
        if let Some(patterns) = custom_dither_patterns.and_then(|p| p.cast::<PyDict>().ok()) {
            for (name, value) in patterns.iter() {
                inner
                    .custom_dither_patterns
                    .insert(name.extract()?, Value::String(value.str()?.to_string()));
            }
        }
        if let Some(styles) = custom_line_styles.and_then(|p| p.cast::<PyDict>().ok()) {
            for (name, value) in styles.iter() {
                inner
                    .custom_line_styles
                    .insert(name.extract()?, Value::String(value.str()?.to_string()));
            }
        }
        let _ = layers;
        Ok(LayerViews { inner })
    }

    /// The views as a **live** mapping (writing through it writes the map).
    #[getter]
    fn layer_views(slf: Bound<'_, Self>) -> LayerViewsMap {
        LayerViewsMap {
            owner: slf.unbind(),
        }
    }

    #[getter]
    fn custom_dither_patterns(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for (name, value) in &self.inner.custom_dither_patterns {
            dict.set_item(name, py_value(py, value)?)?;
        }
        Ok(dict.into_any().unbind())
    }

    #[getter]
    fn custom_line_styles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for (name, value) in &self.inner.custom_line_styles {
            dict.set_item(name, py_value(py, value)?)?;
        }
        Ok(dict.into_any().unbind())
    }

    /// Add a named layer view.
    #[pyo3(signature = (name, layer, **kwargs))]
    fn add_layer_view(
        &mut self,
        name: String,
        layer: Bound<'_, PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut view = CoreView {
            layer: pair_core(&layer)?,
            ..CoreView::default()
        };
        view.extra
            .insert("name".to_owned(), Value::String(name.clone()));
        if let Some(kwargs) = kwargs {
            for (key, value) in kwargs.iter() {
                let key: String = key.extract()?;
                match key.as_str() {
                    "color" => {
                        let stored = core_value(&value)?;
                        if view.frame_color.is_none() {
                            view.frame_color = Some(stored.clone());
                        }
                        if view.fill_color.is_none() {
                            view.fill_color = Some(stored);
                        }
                    }
                    "frame_color" => view.frame_color = Some(core_value(&value)?),
                    "fill_color" => view.fill_color = Some(core_value(&value)?),
                    "hatch_pattern" => view.hatch_pattern = Some(core_value(&value)?),
                    "line_style" => view.line_style = Some(core_value(&value)?),
                    "info" => view.info = Some(value.extract()?),
                    "layer_in_name" => view.layer_in_name = value.extract()?,
                    "frame_brightness" => view.frame_brightness = value.extract()?,
                    "fill_brightness" => view.fill_brightness = value.extract()?,
                    "valid" => view.valid = value.extract()?,
                    "visible" => view.visible = value.extract()?,
                    "transparent" => view.transparent = value.extract()?,
                    "width" => view.width = value.extract()?,
                    "marked" => view.marked = value.extract()?,
                    "xfill" => view.xfill = value.extract()?,
                    "animation" => view.animation = value.extract()?,
                    _ => {}
                }
            }
        }
        self.inner.layer_views.insert(name, view);
        Ok(())
    }

    /// The layer view for a name.
    fn get_layer_view(&self, name: &str) -> PyResult<LayerView> {
        match self.inner.get(name) {
            Some(view) => Ok(LayerView {
                inner: view.clone(),
            }),
            None => Err(PyKeyError::new_err(name.to_owned())),
        }
    }

    /// The layer view on `layer`, or a visible default when none is set.
    fn get_from_tuple(&self, layer: Bound<'_, PyAny>) -> PyResult<LayerView> {
        let pair = pair_core(&layer)?;
        if let Some([l, d]) = pair {
            if let Some(view) = self
                .inner
                .views()
                .find(|(_, view)| view.layer == Some([l, d]))
                .map(|(_, view)| view.clone())
            {
                return Ok(LayerView { inner: view });
            }
        }
        Ok(LayerView {
            inner: CoreView {
                layer: pair,
                ..CoreView::default()
            },
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Two sets of views are equal when their views and custom patterns are,
    /// as gdsfactory's pydantic equality.
    ///
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<LayerViews>() {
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

    /// The views as gdsfactory's JSON data.
    ///
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut views = serde_json::Map::new();
        for (name, view) in &self.inner.layer_views {
            views.insert(
                name.clone(),
                serde_json::to_value(
                    LayerView {
                        inner: view.clone(),
                    }
                    .core_dict(),
                )
                .unwrap_or(Value::Null),
            );
        }
        let mut out = serde_json::Map::new();
        out.insert("layer_views".to_owned(), Value::Object(views));
        out.insert(
            "custom_dither_patterns".to_owned(),
            Value::Object(
                self.inner
                    .custom_dither_patterns
                    .clone()
                    .into_iter()
                    .collect(),
            ),
        );
        out.insert(
            "custom_line_styles".to_owned(),
            Value::Object(self.inner.custom_line_styles.clone().into_iter().collect()),
        );
        Ok(py
            .import("json")?
            .call_method1("loads", (Value::Object(out).to_string(),))?
            .unbind())
    }

    /// These views as the `LayerViews(...)` call that declares them.
    ///
    fn to_source(&self) -> String {
        let mut parts = Vec::new();
        if !self.inner.layer_views.is_empty() {
            let body = self
                .inner
                .layer_views
                .iter()
                .map(|(name, view)| {
                    format!("        {}: {},\n", crate::py_repr(name), render_view(view))
                })
                .collect::<String>();
            parts.push(format!("layer_views={{\n{body}    }}"));
        }
        for (key, patterns) in [
            ("custom_dither_patterns", &self.inner.custom_dither_patterns),
            ("custom_line_styles", &self.inner.custom_line_styles),
        ] {
            if !patterns.is_empty() {
                let inner = patterns
                    .iter()
                    .map(|(name, value)| {
                        format!("{}: {}", crate::py_repr(name), render_json(value))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                parts.push(format!("{key}={{{inner}}}"));
            }
        }
        if parts.is_empty() {
            return "LayerViews()".to_owned();
        }
        let body: String = parts.iter().map(|part| format!("    {part},\n")).collect();
        format!("LayerViews(\n{body})")
    }

    /// Parse gdsfactory's layer-views JSON, from text or a path.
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
        let inner = CoreViews::from_json(&text).map_err(PyValueError::new_err)?;
        Ok(LayerViews { inner })
    }

    /// Import layer views from a YAML file, as gdsfactory's (KLayout's keys).
    #[classmethod]
    fn from_yaml(
        _cls: &Bound<'_, pyo3::types::PyType>,
        layer_file: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let layer_file: String = layer_file.str()?.to_string();
        let text = std::fs::read_to_string(&layer_file)
            .map_err(|error| PyOSError::new_err(error.to_string()))?;
        Ok(LayerViews {
            inner: views_from_yaml(&text).map_err(PyValueError::new_err)?,
        })
    }

    /// Export the layer views to a YAML file, as gdsfactory's (KLayout's keys).
    fn to_yaml(&self, layer_file: &Bound<'_, PyAny>) -> PyResult<()> {
        let layer_file: String = layer_file.str()?.to_string();
        let value = serde_json::to_value(&self.inner)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let empty = || Value::Object(serde_json::Map::new());
        let mut out = serde_json::Map::new();
        out.insert(
            "LayerViews".to_owned(),
            value.get("layer_views").cloned().unwrap_or_else(empty),
        );
        out.insert(
            "CustomDitherPatterns".to_owned(),
            value
                .get("custom_dither_patterns")
                .cloned()
                .unwrap_or_else(empty),
        );
        out.insert(
            "CustomLineStyles".to_owned(),
            value
                .get("custom_line_styles")
                .cloned()
                .unwrap_or_else(empty),
        );
        let text = serde_yaml::to_string(&out)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        std::fs::write(&layer_file, text).map_err(|error| PyOSError::new_err(error.to_string()))?;
        Ok(())
    }

    /// Read KLayout layer properties from a `.lyp` file, as gdsfactory's.
    #[classmethod]
    #[pyo3(signature = (filepath, layer_pattern = None))]
    fn from_lyp(
        _cls: &Bound<'_, pyo3::types::PyType>,
        filepath: &Bound<'_, PyAny>,
        layer_pattern: Option<&str>,
    ) -> PyResult<Self> {
        let _ = layer_pattern;
        let filepath: String = filepath.str()?.to_string();
        if !std::path::Path::new(&filepath).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "File {filepath:?} does not exist, cannot read."
            )));
        }
        let text = std::fs::read_to_string(&filepath)
            .map_err(|error| PyOSError::new_err(error.to_string()))?;
        Ok(LayerViews {
            inner: views_from_lyp(&text).map_err(PyOSError::new_err)?,
        })
    }

    /// Write the views as `layer_properties.json`, as gdsfactory's.
    fn to_json(&self, py: Python<'_>, layer_file: &Bound<'_, PyAny>) -> PyResult<()> {
        let layer_file: String = layer_file.str()?.to_string();
        let body = self.to_dict(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("indent", 2)?;
        let text: String = py
            .import("json")?
            .call_method("dumps", (body,), Some(&kwargs))?
            .extract()?;
        let path = py
            .import("pathlib")?
            .call_method1("Path", (layer_file.clone(),))?;
        let mkdir = PyDict::new(py);
        mkdir.set_item("parents", true)?;
        mkdir.set_item("exist_ok", true)?;
        path.getattr("parent")?
            .call_method("mkdir", (), Some(&mkdir))?;
        std::fs::write(&layer_file, format!("{text}\n"))
            .map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reading a layer-views file, whatever its format.

/// The path a constructor argument names, when it is a `str` or an
/// `os.PathLike`; `None` for a mapping or a `LayerViews`.
///
fn path_of(value: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if let Ok(text) = value.extract::<String>() {
        return Ok(Some(text));
    }
    if value.hasattr("__fspath__")? {
        let path = value.py().import("os")?.call_method1("fspath", (value,))?;
        return Ok(Some(path.extract()?));
    }
    Ok(None)
}

/// The views a file declares, dispatching on its extension and, that failing,
/// its content: `.lyp`/`.xml` is KLayout XML, `.json` is gdsfactory's JSON,
/// `.yaml`/`.yml` (and anything else that reads as neither) is YAML.
///
fn views_from_path(path: &str) -> Result<CoreViews, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let extension = std::path::Path::new(path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "lyp" | "xml" => views_from_lyp(&text),
        "json" => CoreViews::from_json(&text),
        "yaml" | "yml" => views_from_yaml(&text),
        _ => {
            let head = text.trim_start();
            if head.starts_with('{') || head.starts_with('[') {
                CoreViews::from_json(&text)
            } else if head.starts_with('<') {
                views_from_lyp(&text)
            } else {
                views_from_yaml(&text)
            }
        }
    }
}

/// gdsfactory's layer-views YAML, with its KLayout keys.
///
fn views_from_yaml(text: &str) -> Result<CoreViews, String> {
    let yaml: serde_yaml::Value = serde_yaml::from_str(text).map_err(|error| error.to_string())?;
    let value: Value = serde_json::to_value(&yaml).map_err(|error| error.to_string())?;
    let mut inner = CoreViews::default();
    if let Some(views) = value.get("LayerViews").and_then(Value::as_object) {
        for (name, view) in views {
            let view: CoreView =
                serde_json::from_value(view.clone()).map_err(|error| error.to_string())?;
            inner.layer_views.insert(name.clone(), view);
        }
    }
    for (key, dither) in [("CustomDitherPatterns", true), ("CustomLineStyles", false)] {
        if let Some(map) = value.get(key).and_then(Value::as_object) {
            let target = if dither {
                &mut inner.custom_dither_patterns
            } else {
                &mut inner.custom_line_styles
            };
            for (name, value) in map {
                target.insert(name.clone(), value.clone());
            }
        }
    }
    Ok(inner)
}

/// The names of the dither patterns a `.lyp` numbers `I0`, `I1`, ..., as
/// gdsfactory's.
const LYP_DITHER_PATTERNS: [&str; 47] = [
    "solid",
    "hollow",
    "dotted",
    "coarsely dotted",
    "left-hatched",
    "lightly left-hatched",
    "strongly left-hatched dense",
    "strongly left-hatched sparse",
    "right-hatched",
    "lightly right-hatched",
    "strongly right-hatched dense",
    "strongly right-hatched sparse",
    "cross-hatched",
    "lightly cross-hatched",
    "checkerboard 2px",
    "strongly cross-hatched sparse",
    "heavy checkerboard",
    "hollow bubbles",
    "solid bubbles",
    "pyramids",
    "turned pyramids",
    "plus",
    "minus",
    "22.5 degree down",
    "22.5 degree up",
    "67.5 degree down",
    "67.5 degree up",
    "22.5 degree cross hatched",
    "zig zag",
    "sine",
    "heavy unordered",
    "light unordered",
    "vertical dense",
    "vertical",
    "vertical thick",
    "vertical sparse",
    "vertical sparse, thick",
    "horizontal dense",
    "horizontal",
    "horizontal thick",
    "horizontal sparse",
    "horizontal sparse, thick",
    "grid dense",
    "grid",
    "grid thick",
    "grid sparse",
    "grid sparse, thick",
];

/// The names of the line styles a `.lyp` numbers `I0`, `I1`, ....
const LYP_LINE_STYLES: [&str; 8] = [
    "solid",
    "dotted",
    "dashed",
    "dash-dotted",
    "short dashed",
    "short dash-dotted",
    "long dashed",
    "dash-double-dotted",
];

/// The text of a `.lyp` element's child, none when it is empty.
fn lyp_text<'a>(node: roxmltree::Node<'a, '_>, tag: &str) -> Option<&'a str> {
    node.children()
        .find(|child| child.has_tag_name(tag))
        .and_then(|child| child.text())
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// A layer name as an identifier, as gdsfactory's `clean_name(name, remove_dots=True)`.
fn clean_lyp_name(name: &str) -> String {
    name.chars()
        .filter_map(|letter| match letter {
            '_' | 'a'..='z' | 'A'..='Z' | '0'..='9' => Some(letter),
            ' ' | '#' | '%' | '*' | ',' | '/' | ':' | '@' => Some('_'),
            '-' => Some('m'),
            _ => None,
        })
        .collect()
}

/// The custom patterns under `tag`: their names in file order, which `C0`,
/// `C1`, ... count, and their values by name.
fn lyp_customs(
    root: roxmltree::Node<'_, '_>,
    tag: &str,
    value: &str,
    fallback: &str,
) -> (Vec<String>, BTreeMap<String, Value>) {
    let mut names = Vec::new();
    let mut customs = BTreeMap::new();
    for node in root.descendants().filter(|node| node.has_tag_name(tag)) {
        let name = lyp_text(node, "name")
            .map_or_else(|| format!("{fallback}_{}", names.len()), str::to_owned);
        let order = lyp_text(node, "order").and_then(|text| text.parse::<i32>().ok());
        let pattern = node.children().find(|child| child.has_tag_name("pattern"));
        let lines: Vec<&str> = pattern
            .iter()
            .flat_map(|pattern| pattern.children())
            .filter(|child| child.has_tag_name("line"))
            .map(|child| child.text().unwrap_or("").trim())
            .collect();
        let text = if lines.is_empty() {
            pattern
                .and_then(|pattern| pattern.text())
                .unwrap_or("")
                .trim()
                .to_owned()
        } else {
            lines.join("\n")
        };
        let mut custom = serde_json::Map::new();
        custom.insert("name".to_owned(), Value::from(name.clone()));
        custom.insert("order".to_owned(), Value::from(order));
        custom.insert(value.to_owned(), Value::from(text));
        customs.entry(name.clone()).or_insert(Value::Object(custom));
        names.push(name);
    }
    (names, customs)
}

/// One `<properties>` or `<group-members>` element, with the views below it.
/// None without a name.
fn view_from_lyp(
    node: roxmltree::Node<'_, '_>,
    dithers: &[String],
    styles: &[String],
) -> Option<(String, CoreView)> {
    let source = lyp_text(node, "source").unwrap_or("");
    let (mut name, layer_in_name) = match lyp_text(node, "name") {
        Some(name) => match find_lyp_layer(name) {
            Some((range, _)) => (
                format!("{}{}", &name[..range.start], &name[range.end..]),
                true,
            ),
            None => (name.to_owned(), false),
        },
        // An unnamed entry is named by its source, as `WG 1/0@1`.
        None => (source[..find_lyp_layer(source)?.0.start].to_owned(), false),
    };
    name = clean_lyp_name(name.trim());
    if name.is_empty() {
        return None;
    }
    let numbered = |tag: &str, builtin: &[&str], custom: &[String]| {
        lyp_text(node, tag).map(|text| {
            let known = text.get(1..).and_then(|index| index.parse::<usize>().ok());
            let found = match (text.as_bytes()[0], known) {
                (b'I', Some(index)) => builtin.get(index).copied(),
                (b'C', Some(index)) => custom.get(index).map(String::as_str),
                _ => None,
            };
            Value::from(found.unwrap_or(text))
        })
    };
    let flag = |tag: &str, default: bool| {
        lyp_text(node, tag).map_or(default, |text| matches!(text, "true" | "1"))
    };
    let number = |tag: &str| lyp_text(node, tag).and_then(|text| text.parse().ok());
    let mut view = CoreView {
        layer: find_lyp_layer(source).and_then(|(_, pair)| pair),
        layer_in_name,
        frame_color: lyp_text(node, "frame-color").map(Value::from),
        fill_color: lyp_text(node, "fill-color").map(Value::from),
        frame_brightness: number("frame-brightness").unwrap_or(0),
        fill_brightness: number("fill-brightness").unwrap_or(0),
        hatch_pattern: numbered("dither-pattern", &LYP_DITHER_PATTERNS, dithers),
        line_style: numbered("line-style", &LYP_LINE_STYLES, styles),
        valid: flag("valid", true),
        visible: flag("visible", true),
        transparent: flag("transparent", false),
        width: number("width"),
        marked: flag("marked", false),
        xfill: flag("xfill", false),
        animation: number("animation").unwrap_or(0),
        group_members: node
            .children()
            .filter(|child| child.has_tag_name("group-members"))
            .filter_map(|child| view_from_lyp(child, dithers, styles))
            .collect(),
        ..CoreView::default()
    };
    view.extra
        .insert("name".to_owned(), Value::String(name.clone()));
    Some((name, view))
}

/// KLayout layer properties, as gdsfactory's.
///
fn views_from_lyp(text: &str) -> Result<CoreViews, String> {
    let document = roxmltree::Document::parse(text).map_err(|error| error.to_string())?;
    let root = document.root_element();
    if root.tag_name().name() != "layer-properties" {
        return Err("Layer properties file incorrectly formatted, cannot read.".to_owned());
    }
    let (dithers, custom_dither_patterns) = lyp_customs(
        root,
        "custom-dither-pattern",
        "custom_pattern",
        "custom_pattern",
    );
    let (styles, custom_line_styles) =
        lyp_customs(root, "custom-line-style", "custom_style", "custom_style");
    Ok(CoreViews {
        layer_views: root
            .descendants()
            .filter(|node| node.has_tag_name("properties"))
            .filter_map(|node| view_from_lyp(node, &dithers, &styles))
            .collect(),
        custom_dither_patterns,
        custom_line_styles,
        ..CoreViews::default()
    })
}
