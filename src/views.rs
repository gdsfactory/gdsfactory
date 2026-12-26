//! The gdsfactory-shaped values the extension hands back: `kcl`, a component's bounds and size summary, a placement's
//! transform, a port's layer, a profile's sections and a component's layers.
//!
//! The layer pair, a section and the layer list are **real** `tuple`/`list`
//! subclasses, as gdsfactory's are, so `isinstance`, JSON and NumPy keep
//! treating them as sequences; they are built here, once, with their accessors
//! implemented in Rust.
//!

use std::ffi::CString;

use pyo3::exceptions::{PyAttributeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyCFunction, PyDict, PyList, PyTuple, PyType};

use super::current;
use super::GdsfDivergenceWarning;
use super::{grid, Component, MigrationError};

/// Issues `message` as a `GdsfDivergenceWarning`.
pub(crate) fn divergence(py: Python<'_>, message: &str, stacklevel: i32) -> PyResult<()> {
    let message = CString::new(message.replace('\0', " "))?;
    PyErr::warn(
        py,
        &py.get_type::<GdsfDivergenceWarning>().into_any(),
        &message,
        stacklevel,
    )
}

/// gdsfactory's `kcl`: the project's grid, read-only, and
/// kfactory's `metadata_for`. One object, so `gf.kcl is c.kcl`.
#[pyclass(module = "gdsfactory", name = "KCLayout", frozen)]
pub(crate) struct Kcl(Option<super::Units>);

pub(crate) fn bound_kcl(py: Python<'_>, units: super::Units) -> PyResult<Py<Kcl>> {
    Py::new(py, Kcl(Some(units)))
}

static KCL: PyOnceLock<Py<Kcl>> = PyOnceLock::new();

/// The one `kcl` object.
#[pyfunction]
pub(crate) fn kcl(py: Python<'_>) -> PyResult<Py<Kcl>> {
    KCL.get_or_try_init(py, || Py::new(py, Kcl(None)))
        .map(|kcl| kcl.clone_ref(py))
}

#[pymethods]
impl Kcl {
    /// Micrometres per database unit of this component, or the build for gf.kcl.
    #[getter]
    fn dbu(&self) -> f64 {
        self.0.unwrap_or_else(grid).db_in_user
    }

    fn to_dbu(&self, value: f64) -> f64 {
        value * self.0.unwrap_or_else(grid).dbu_per_um()
    }

    fn to_um(&self, value: f64) -> f64 {
        value / self.0.unwrap_or_else(grid).dbu_per_um()
    }

    /// kfactory's `kcl.metadata_for(name)`: the decorator
    /// form, or the direct call with a provider. gdsfactory10 takes the `tags` the
    /// provider carries onto the definition and warns, with the gdsfactory10 spelling,
    /// for every other field.
    #[pyo3(signature = (name, provider = None))]
    fn metadata_for(
        &self,
        py: Python<'_>,
        name: String,
        provider: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match provider {
            Some(provider) => link_kfactory_metadata(py, &name, provider),
            None => Ok(Py::new(py, MetadataFor { name })?.into_any()),
        }
    }

    fn __setattr__(&self, name: &str, _value: &Bound<'_, PyAny>) -> PyResult<()> {
        if name == "dbu" {
            return Err(MigrationError::new_err(
                "gdsfactory.kcl.dbu is read-only in gdsfactory10; declare the grid as \
                 dbu on gf.Technology",
            ));
        }
        Err(PyAttributeError::new_err(format!(
            "gdsfactory.kcl has no attribute {name:?} to set"
        )))
    }
}

/// The decorator `kcl.metadata_for(name)` returns.
#[pyclass(module = "gdsfactory", frozen)]
pub(crate) struct MetadataFor {
    name: String,
}

#[pymethods]
impl MetadataFor {
    fn __call__(&self, py: Python<'_>, provider: Py<PyAny>) -> PyResult<Py<PyAny>> {
        link_kfactory_metadata(py, &self.name, provider)
    }
}

/// What gdsfactory10 models of each kfactory cell-metadata field, and how a porter
/// declares it the gdsfactory10 way.
const METADATA_SPELLING: [(&str, &str); 5] = [
    ("tags", "`tags` as `@gf.cell(tags=[...])`"),
    (
        "models",
        "`models` as a `@gf.model(cells=[...])` declaration",
    ),
    ("device_type", "the symbol as a native anchored symbol"),
    ("display", "the symbol as a native anchored symbol"),
    ("ports", "ports from the layout instead of declaring them"),
];

/// Extracts a kfactory `metadata_for` provider's tags onto the cell's
/// definition and warns, naming the gdsfactory10 spelling, for every field it carries. The provider registers after the cell is declared, so this
/// re-declares the definition with the merged tags.
fn link_kfactory_metadata(py: Python<'_>, name: &str, provider: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let Some(wrapper) = current::factory(py, name, Some("cell")) else {
        divergence(
            py,
            &format!(
                "gdsfactory.kcl.metadata_for({name:?}): no cell of that name is declared, \
                 so its metadata is dropped; decorate the cell first"
            ),
            2,
        )?;
        return Ok(provider);
    };
    let metadata = match provider.call0(py) {
        Ok(metadata) => metadata,
        Err(error) => {
            let kind = error
                .get_type(py)
                .name()
                .map_or_else(|_| "Exception".to_owned(), |name| name.to_string());
            divergence(
                py,
                &format!(
                    "gdsfactory.kcl.metadata_for({name:?}): its provider raised {kind}: {}; \
                     the metadata is dropped",
                    error.value(py)
                ),
                2,
            )?;
            return Ok(provider);
        }
    };
    let Ok(metadata) = metadata.bind(py).cast::<PyDict>() else {
        return Ok(provider);
    };
    let wrapper = wrapper.bind(py);
    if let Some(tags) = metadata.get_item("tags")? {
        if tags.is_truthy()? {
            let mut merged: Vec<String> = wrapper
                .getattr("tags")?
                .try_iter()?
                .chain(tags.try_iter()?)
                .map(|tag| tag.and_then(|tag| Ok(tag.str()?.to_string())))
                .collect::<PyResult<_>>()?;
            merged.sort();
            merged.dedup();
            wrapper.setattr("tags", PyTuple::new(py, &merged)?)?;
            if let Some(session) = current::current_session(py) {
                session.bind(py).call_method1(
                    "declare",
                    (
                        name,
                        "cell",
                        wrapper.getattr("code_hash")?,
                        wrapper.getattr("_gdsf_param_specs")?,
                        wrapper.getattr("_gdsf_source")?,
                        wrapper.getattr("symbol")?,
                        merged,
                    ),
                )?;
            }
        }
    }
    let mut spellings: Vec<&str> = Vec::new();
    for (field, spelling) in METADATA_SPELLING {
        if metadata
            .get_item(field)?
            .is_some_and(|value| !value.is_none())
        {
            spellings.push(spelling);
        }
    }
    if !spellings.is_empty() {
        divergence(
            py,
            &format!(
                "gdsfactory.kcl.metadata_for({name:?}) is a compatibility shim gdsfactory10 only \
                 partially understands and runs with; declare {}",
                spellings.join(", ")
            ),
            2,
        )?;
    }
    Ok(provider)
}

type BoxUm = ((f64, f64), (f64, f64));

/// The bounds of a component or a reference, gdsfactory-shaped: tuple-like,
/// and callable with a layer, so both `c.bbox` and `c.bbox(layer)` read as
/// gdsfactory's.
#[pyclass(module = "gdsfactory", name = "Bounds", frozen)]
pub(crate) struct Bounds {
    owner: Option<Py<PyAny>>,
    bounds: BoxUm,
}

impl Bounds {
    /// `owner` answers `dbbox(layer)`; bounds computed from others have none.
    pub(crate) fn new(owner: Option<Py<PyAny>>, bounds: BoxUm) -> Self {
        Bounds { owner, bounds }
    }

    fn as_tuple<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let ((left, bottom), (right, top)) = self.bounds;
        PyTuple::new(
            py,
            [
                PyTuple::new(py, [left, bottom])?,
                PyTuple::new(py, [right, top])?,
            ],
        )
    }
}

#[pymethods]
impl Bounds {
    #[pyo3(signature = (layer = None))]
    fn __call__(slf: Bound<'_, Self>, layer: Option<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let Some(layer) = layer.filter(|layer| !layer.is_none()) else {
            return Ok(slf.into_any().unbind());
        };
        let Some(owner) = slf.get().owner.as_ref() else {
            return Err(PyTypeError::new_err(
                "these bounds belong to no component or reference",
            ));
        };
        Ok(owner
            .bind(slf.py())
            .call_method1("dbbox", (layer,))?
            .unbind())
    }

    fn _bf(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        Ok(self.as_tuple(py)?.unbind())
    }

    #[getter]
    fn left(&self) -> f64 {
        self.bounds.0 .0
    }

    #[getter]
    fn bottom(&self) -> f64 {
        self.bounds.0 .1
    }

    #[getter]
    fn right(&self) -> f64 {
        self.bounds.1 .0
    }

    #[getter]
    fn top(&self) -> f64 {
        self.bounds.1 .1
    }

    fn width(&self) -> f64 {
        self.bounds.1 .0 - self.bounds.0 .0
    }

    fn height(&self) -> f64 {
        self.bounds.1 .1 - self.bounds.0 .1
    }

    fn empty(&self) -> bool {
        self.bounds.0 .0 >= self.bounds.1 .0 || self.bounds.0 .1 >= self.bounds.1 .1
    }

    /// Returns bounds grown by `dx` horizontally and `dy` vertically.
    #[pyo3(signature = (dx, dy = None))]
    fn enlarged(&self, dx: f64, dy: Option<f64>) -> Self {
        if self.empty() {
            return Self::new(None, self.bounds);
        }
        let dy = dy.unwrap_or(dx);
        let ((left, bottom), (right, top)) = self.bounds;
        Self::new(None, ((left - dx, bottom - dy), (right + dx, top + dy)))
    }

    /// Returns the center as `(x, y)`, or `(0, 0)` when empty.
    fn center(&self) -> (f64, f64) {
        if self.empty() {
            return (0.0, 0.0);
        }
        (
            0.5 * (self.bounds.0 .0 + self.bounds.1 .0),
            0.5 * (self.bounds.0 .1 + self.bounds.1 .1),
        )
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        item: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.as_tuple(py)?.as_any().get_item(item)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.as_tuple(py)?.as_any().try_iter()?.into_any())
    }

    fn __len__(&self) -> usize {
        2
    }

    /// By edges too, so a `kdb.DBox` (or any box-like) matches.
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if slf.is(other) {
            return Ok(true);
        }
        let bounds = slf.get().bounds;
        if other.hasattr("left")? && other.hasattr("top")? {
            let edges: (f64, f64, f64, f64) = (
                other.getattr("left")?.extract()?,
                other.getattr("bottom")?.extract()?,
                other.getattr("right")?.extract()?,
                other.getattr("top")?.extract()?,
            );
            return Ok(edges == (bounds.0 .0, bounds.0 .1, bounds.1 .0, bounds.1 .1));
        }
        Ok(other.extract::<BoxUm>().is_ok_and(|other| other == bounds))
    }

    fn __ne__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(!Self::__eq__(slf, other)?)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.as_tuple(py)?.hash()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.as_tuple(py)?.repr()?.to_string())
    }
}

/// gdsfactory's `SizeInfo`: bounds with named sizes and `_bf()`.
#[pyclass(module = "gdsfactory", name = "SizeInfo", frozen)]
pub(crate) struct SizeInfo {
    xmin: f64,
    ymin: f64,
    xmax: f64,
    ymax: f64,
}

impl SizeInfo {
    pub(crate) fn new(xmin: f64, ymin: f64, xmax: f64, ymax: f64) -> Self {
        SizeInfo {
            xmin,
            ymin,
            xmax,
            ymax,
        }
    }
}

#[pymethods]
impl SizeInfo {
    fn _bf(&self) -> (f64, f64, f64, f64) {
        (self.xmin, self.ymin, self.xmax, self.ymax)
    }

    #[getter]
    fn xmin(&self) -> f64 {
        self.xmin
    }

    #[getter]
    fn ymin(&self) -> f64 {
        self.ymin
    }

    #[getter]
    fn xmax(&self) -> f64 {
        self.xmax
    }

    #[getter]
    fn ymax(&self) -> f64 {
        self.ymax
    }

    #[getter]
    fn width(&self) -> f64 {
        self.xmax - self.xmin
    }

    #[getter]
    fn height(&self) -> f64 {
        self.ymax - self.ymin
    }

    #[getter]
    fn center(&self) -> (f64, f64) {
        ((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)
    }
}

/// A displacement in microns, as klayout's `kdb.Vector`.
#[pyclass(module = "gdsfactory", name = "Vector")]
pub(crate) struct Vector {
    #[pyo3(get, set)]
    x: f64,
    #[pyo3(get, set)]
    y: f64,
}

#[pymethods]
impl Vector {
    #[new]
    fn new(x: f64, y: f64) -> Self {
        Vector { x, y }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(py, [self.x, self.y])?
            .as_any()
            .try_iter()?
            .into_any())
    }

    fn __repr__(&self) -> String {
        format!("Vector({}, {})", py_float(self.x), py_float(self.y))
    }
}

/// A placement, as gdsfactory's `Instance.dtrans` (klayout's `kdb.Trans`): a
/// small carrier of `disp` (a `Vector` in microns), the rotation in degrees and
/// the reflection about x.
#[pyclass(module = "gdsfactory", name = "Trans")]
pub(crate) struct Trans {
    #[pyo3(get, set)]
    disp: Py<Vector>,
    #[pyo3(get, set)]
    angle: f64,
    #[pyo3(get, set)]
    mirror: bool,
}

#[pymethods]
impl Trans {
    #[new]
    #[pyo3(signature = (x, y, angle = 0.0, mirror = false))]
    pub(crate) fn new(py: Python<'_>, x: f64, y: f64, angle: f64, mirror: bool) -> PyResult<Self> {
        Ok(Trans {
            disp: Py::new(py, Vector { x, y })?,
            angle,
            mirror,
        })
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let disp = self.disp.borrow(py);
        format!(
            "Trans(disp=({}, {}), angle={}, mirror={})",
            py_float(disp.x),
            py_float(disp.y),
            py_float(self.angle),
            if self.mirror { "True" } else { "False" }
        )
    }
}

/// A float as Python's `repr` writes it.
fn py_float(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

/// The `tuple`/`list` subclasses, built once per interpreter.
struct Sequences {
    layer_tuple: Py<PyType>,
    section: Py<PyType>,
    layer_list: Py<PyType>,
}

static SEQUENCES: PyOnceLock<Sequences> = PyOnceLock::new();

/// A read-only property whose getter is `getter(self)`.
fn property<'py, F>(py: Python<'py>, getter: F) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(&Bound<'_, PyAny>) -> PyResult<Py<PyAny>> + Send + 'static,
{
    let function = PyCFunction::new_closure(py, None, None, move |args, _kwargs| {
        let item = args.get_item(0)?;
        getter(&item)
    })?;
    py.import("builtins")?
        .getattr("property")?
        .call1((function,))
}

/// A subclass of `base` named `name`, with `members`.
fn subclass<'py>(
    py: Python<'py>,
    name: &str,
    base: &Bound<'py, PyAny>,
    doc: &str,
    members: Vec<(&str, Bound<'py, PyAny>)>,
) -> PyResult<Py<PyType>> {
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "gdsfactory")?;
    namespace.set_item("__doc__", doc)?;
    namespace.set_item("__slots__", PyTuple::empty(py))?;
    for (member, value) in members {
        namespace.set_item(member, value)?;
    }
    let class = py.import("builtins")?.getattr("type")?.call1((
        name,
        PyTuple::new(py, [base])?,
        namespace,
    ))?;
    Ok(class.cast_into::<PyType>()?.unbind())
}

fn sequences(py: Python<'_>) -> PyResult<&Sequences> {
    SEQUENCES.get_or_try_init(py, || {
        let builtins = py.import("builtins")?;
        let tuple = builtins.getattr("tuple")?;
        let list = builtins.getattr("list")?;
        let item = |index: usize| {
            move |value: &Bound<'_, PyAny>| -> PyResult<Py<PyAny>> {
                Ok(value.get_item(index)?.unbind())
            }
        };
        let layer_tuple = subclass(
            py,
            "LayerTuple",
            &tuple,
            "A `(layer, datatype)` pair that also exposes `.layer`/`.datatype`, as \
             gdsfactory's `port.layer`.",
            vec![
                ("layer", property(py, item(0))?),
                ("datatype", property(py, item(1))?),
            ],
        )?;
        let bounds = |value: &Bound<'_, PyAny>| -> PyResult<(f64, f64)> {
            Ok((value.get_item(1)?.extract()?, value.get_item(2)?.extract()?))
        };
        let section = subclass(
            py,
            "Section",
            &tuple,
            "A `(layer, low, high)` band that also exposes `.layer`/`.width`/`.offset`, \
             as gdsfactory's `Section`.",
            vec![
                ("layer", property(py, item(0))?),
                ("section_min", property(py, item(1))?),
                ("section_max", property(py, item(2))?),
                (
                    "width",
                    property(py, move |value| {
                        let (low, high) = bounds(value)?;
                        Ok((high - low).into_pyobject(value.py())?.into_any().unbind())
                    })?,
                ),
                (
                    "offset",
                    property(py, move |value| {
                        let (low, high) = bounds(value)?;
                        Ok(((low + high) / 2.0)
                            .into_pyobject(value.py())?
                            .into_any()
                            .unbind())
                    })?,
                ),
            ],
        )?;
        // A builtin function does not bind as a method, so `__call__` is a
        // `partialmethod` over it, which does.
        let call =
            PyCFunction::new_closure(py, None, None, |args, _kwargs| -> PyResult<Py<PyAny>> {
                Ok(args.get_item(0)?.unbind())
            })?;
        let call = py
            .import("functools")?
            .getattr("partialmethod")?
            .call1((call,))?;
        let layer_list = subclass(
            py,
            "LayerList",
            &list,
            "A component's layers: a list that is also callable, so `c.layers` and \
             `c.layers()` agree.",
            vec![("__call__", call)],
        )?;
        Ok(Sequences {
            layer_tuple,
            section,
            layer_list,
        })
    })
}

/// A layer pair with `.layer`/`.datatype`, as gdsfactory's `port.layer`.
pub(crate) fn layer_tuple(py: Python<'_>, pair: (i16, i16)) -> PyResult<Py<PyAny>> {
    let class = sequences(py)?.layer_tuple.bind(py);
    Ok(class
        .call1((PyTuple::new(py, [pair.0, pair.1])?,))?
        .unbind())
}

/// A profile's bands as `Section`s.
pub(crate) fn sections(py: Python<'_>, bands: Vec<((i16, i16), f64, f64)>) -> PyResult<Py<PyAny>> {
    let class = sequences(py)?.section.bind(py);
    let items = bands
        .into_iter()
        .map(|band| class.call1((band,)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// A component's layers as a callable list.
pub(crate) fn layer_list(py: Python<'_>, pairs: Vec<(i16, i16)>) -> PyResult<Py<PyAny>> {
    let class = sequences(py)?.layer_list.bind(py);
    Ok(class.call1((PyList::new(py, pairs)?,))?.unbind())
}

/// Adds the sequence classes to the module, so they can be named and tested.
pub(crate) fn add_sequences(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let sequences = sequences(py)?;
    module.add("LayerTuple", sequences.layer_tuple.bind(py))?;
    module.add("Section", sequences.section.bind(py))?;
    module.add("LayerList", sequences.layer_list.bind(py))?;
    Ok(())
}
