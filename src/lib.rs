//! The `gdsfactory10` Python extension: a thin PyO3 binding over the Rust model.
//!
//! The authoring ergonomics (the `@cell` decorator, GDS I/O helpers) live in
//! the `gdsfactory` Python package; this crate exposes the `Component` builder, store
//! sessions and the content-key helper it needs.
//!
//! Every length crossing this boundary is in **microns**; the Rust model is in
//! `i32` database units. Each crossing converts once, through `Units`.

use numpy::{ndarray::Array2, AllowTypeChange, IntoPyArray, PyArray2, PyArrayLike2};
use pyo3::exceptions::{
    PyAttributeError, PyIOError, PyIndexError, PyKeyError, PyRuntimeError, PyTypeError,
    PyValueError,
};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;

use gdsf_sdk::gdsf_types::definition::content_key as model_content_key;
use gdsf_sdk::gdsf_types::geometry::polygon_outline_error;
use gdsf_sdk::gdsf_types::ports::normalize_port_angle;
use gdsf_sdk::gdsf_types::FileInput;
use gdsf_sdk::gdsf_types::{
    definition_id, parse_cell_name as parse_store_cell_name, Band, Cell, CellKey, CircuitFile,
    CodeHash, ContextId, CrossSection as ModelCrossSection, DefinitionKind, DefinitionMeta,
    Element, Info, InfoValue, Library, Materializer, ParamSpec, ParamValue, Params, PortDomain,
    Profile, ProfileOrigin, Reference, SourceLocation, Units,
};
use gdsf_sdk::gdsf_types::{layout_symbol_mismatches, parse_svg, PortAnchor, SymbolLibrary};
use gdsf_sdk::gdsf_types::{
    to_gds_with_options, to_oasis_with_options, Artifact, ArtifactDeps, DefinitionId,
    GdsWriteOptions, Payload, Revisions,
};
use gdsf_sdk::{
    gdsf_picyml, gdsf_project, gdsf_render, gdsf_scan, gdsf_scene, gdsf_schematic_adapters,
};
use gdsf_sdk::{Build, Current, FactoryScope, HeadHit, HitCircuit, Output, Project, StageInputs};

/// The spec `declare` receives per parameter: name, type, whether it has a
/// default at all, the default value, and numeric bounds. The `has_default`
/// flag is separate from the value so a `None` default (an optional parameter)
/// is not confused with a parameter that has no default (a required one);
/// Python sends Python `None` in the value slot for both, and only the flag
/// tells them apart.
///
type ParamInputSpec = (String, String, bool, ParamInput);
/// A stored definition summary: `(code hash, [(param, type)], source)`.
type DefinitionSummary = (u64, Vec<(String, String)>, Option<(String, u32)>);
/// An artifact summary: `(factory, revision, consumed, [(factory, fingerprint)])`.
type ArtifactSummary = (String, u64, Vec<u64>, Vec<(String, u64)>);
/// A stored cross-section summary: `(name, bands, radius_min, domain)`, in microns.
type CrossSectionSummary = (String, Vec<((i16, i16), f64, f64)>, f64, Vec<usize>);
type LegacyCrossSection = (
    String,
    Vec<((i16, i16), f64, f64)>,
    Vec<usize>,
    f64,
    Option<Vec<String>>,
);
type BandOffsets = std::collections::BTreeMap<usize, (Vec<f64>, Vec<f64>)>;
type ContextSummary = (u64, String, Vec<(String, u64)>);
type LayerPair = ((i16, i16), (i16, i16));

pyo3::create_exception!(
    gdsfactory,
    GdsfDivergenceWarning,
    pyo3::exceptions::PyUserWarning,
    "A gdsfactory9 argument gdsfactory10 does not honor was passed and ignored."
);

pyo3::create_exception!(
    gdsfactory,
    MigrationError,
    pyo3::exceptions::PyImportError,
    "A removed name was reached; `args[0]` says where to migrate to."
);

/// The database-unit grid the boundary converts with: the open store's units,
/// or the default 1 nm before a store is open.
static GRID: std::sync::RwLock<Units> = std::sync::RwLock::new(Units {
    db_in_user: 1e-3,
    db_in_meters: 1e-9,
});

/// Database unit in micrometres of the current build (default 1 nm).
#[pyfunction]
fn dbu() -> f64 {
    grid().db_in_user
}

/// Install a build grid. Receiver operations use their own saved units.
#[pyfunction]
fn set_grid(dbu: f64) -> PyResult<()> {
    if !(dbu.is_finite() && dbu > 0.0) {
        return Err(PyValueError::new_err(
            "technology dbu must be a positive number",
        ));
    }
    current::BUILD_GRID.set(Some(Units {
        db_in_user: dbu,
        db_in_meters: dbu * 1e-6,
    }));
    Ok(())
}

fn grid() -> Units {
    current::BUILD_GRID.get().unwrap_or_else(|| {
        *GRID
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    })
}

fn same_grid(a: Units, b: Units) -> PyResult<()> {
    if a.db_in_user != b.db_in_user {
        return Err(PyValueError::new_err(format!(
            "incompatible database grids: {} and {} µm/dbu; rebuild under one technology",
            a.db_in_user, b.db_in_user
        )));
    }
    Ok(())
}

/// A micron length from Python as database units; `what` names the argument
/// in the error.
fn dbu_of(units: Units, what: &str, um: f64) -> PyResult<i32> {
    units
        .um_to_dbu(um)
        .map_err(|error| PyValueError::new_err(format!("{what}: {error}")))
}

/// Extract an SDK coordinate pair before PyO3 erases a DBU Point's type.
/// Plain tuples (including integer ones) already mean microns. Only tuple
/// subclasses can opt into conversion, without importing the Python SDK.
#[derive(Clone, Copy)]
struct UmPoint(f64, f64);

impl UmPoint {
    fn dbu(self, units: Units) -> [f64; 2] {
        dbu_f(units, (self.0, self.1))
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for UmPoint {
    type Error = PyErr;

    #[cfg(feature = "stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = <(f64, f64) as FromPyObject>::INPUT_TYPE;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        use pyo3::types::PyTuple;

        let (x, y) = if !value.is_exact_instance_of::<PyTuple>()
            && value.is_instance_of::<PyTuple>()
            && value.get_type().hasattr("_gdsf_point_um")?
        {
            value.call_method0("_gdsf_point_um")?.extract()?
        } else {
            value.extract()?
        };
        Ok(Self(x, y))
    }
}

/// A micron point from Python as database units.
fn dbu_point(units: Units, what: &str, (x, y): (f64, f64)) -> PyResult<[i32; 2]> {
    Ok([dbu_of(units, what, x)?, dbu_of(units, what, y)?])
}

/// A database-unit length as microns for Python.
fn um(units: Units, dbu: impl Into<i64>) -> f64 {
    units.dbu_to_um(dbu.into())
}

/// A database-unit length (unrounded) as microns for Python.
fn um_f(units: Units, dbu: f64) -> f64 {
    dbu * units.db_in_user
}

/// A flat database-unit coordinate run as `(x, y)` micron points.
fn um_points(units: Units, xy: &[i32]) -> Vec<(f64, f64)> {
    xy.as_chunks::<2>()
        .0
        .iter()
        .map(|point| {
            (
                units.dbu_to_um(point[0].into()),
                units.dbu_to_um(point[1].into()),
            )
        })
        .collect()
}

/// A drawn component under construction: a thin binding over
/// A project circuit file read into the SDK, so its flat exports project the
/// **file** (its authored routes and all) rather than a component's recorded
/// circuit.
///
#[pyclass]
struct Circuit {
    name: String,
    file: CircuitFile,
}

impl Circuit {
    /// A JSON string as a Python object (dict/list).
    fn loads(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
        let json = py.import("json")?;
        Ok(json.call_method1("loads", (text,))?.unbind())
    }
}

/// gdsfactory's netlist `nets` is a **tuple** of `{p1, p2}` dicts (its netlist
/// nests them), while gdsfactory10's comes from JSON, where every sequence is a list.
/// Report the tuple gdsfactory reports, in place.
fn report_gdsfactory_nets(py: Python<'_>, netlist: &Bound<'_, PyAny>) -> PyResult<()> {
    let Ok(dict) = netlist.cast::<pyo3::types::PyDict>() else {
        return Ok(());
    };
    let Some(nets) = dict.get_item("nets")? else {
        return Ok(());
    };
    let items: Vec<Py<pyo3::PyAny>> = nets
        .try_iter()?
        .map(|item| item.map(pyo3::Bound::unbind))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("nets", pyo3::types::PyTuple::new(py, items)?)?;
    Ok(())
}

#[pymethods]
impl Circuit {
    /// The circuit's qualified name.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The circuit file as a dict (the `CircuitFile` JSON).
    fn get_circuit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let text = self
            .file
            .to_json()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Self::loads(py, &text)
    }

    /// The flat gdsfactory `.pic.yml` netlist as a dict.
    fn get_netlist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (netlist, _report) =
            gdsf_schematic_adapters::circuit_to_netlist(&self.file, store_units());
        let text = serde_json::to_string(&netlist)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let netlist = Self::loads(py, &text)?;
        report_gdsfactory_nets(py, netlist.bind(py))?;
        Ok(netlist)
    }

    /// The kfnetlist structural netlist as a dict.
    fn get_kfnetlist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (text, _report) = gdsf_schematic_adapters::kfnetlist::to_json(&self.file)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Self::loads(py, &text)
    }

    /// The kfactory `Schematic` as a dict.
    fn get_dschematic(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (schematic, _report) =
            gdsf_schematic_adapters::dschematic::from_circuit(&self.file, store_units());
        let text = serde_json::to_string(&schematic)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Self::loads(py, &text)
    }

    /// Writes the circuit file's JSON to a file object.
    fn write_circuit(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        let text = self
            .file
            .to_json()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        file.call_method1("write", (text,))?;
        Ok(())
    }

    /// Writes the `.pic.yml` netlist text to a file object.
    fn write_netlist(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        let (text, _report) = gdsf_schematic_adapters::to_pic_yml(&self.file, store_units())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        file.call_method1("write", (text,))?;
        Ok(())
    }

    /// Writes the kfactory `Schematic` YAML to a file object.
    fn write_dschematic(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        let (text, _report) =
            gdsf_schematic_adapters::dschematic::to_yaml(&self.file, store_units())
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        file.call_method1("write", (text,))?;
        Ok(())
    }
}

/// [`gdsf_sdk::Component`], which holds the geometry, ports and references.
/// This converts microns to database units and back, and nothing more.
#[pyclass(from_py_object, weakref)]
#[derive(Clone, Default)]
struct Component {
    inner: gdsf_sdk::Component,
    technology: Option<std::sync::Arc<Py<PyAny>>>,
    /// The canonical parameters that created it: frozen once
    /// the component exists. Empty for a hand-built or imported cell.
    ///
    settings: Params,
    /// A circuit this cell realizes, when its `@cell` declared `schematic`: overrides the definition-derived marker in
    /// `get_circuit`.
    ///
    derived_from: Option<Reference>,
    /// The named routes a `.pic.yml` import ran, keyed as gdsfactory names them
    /// (`<route>-<from>-<to>`), each a `Route` with its `length`. Empty until a netlist's routes are run.
    ///
    routes: Option<std::sync::Arc<pyo3::Py<pyo3::PyAny>>>,
    /// The library store this component was realized or loaded from, so `flatten`/`boolean`/`show` resolve its children against the
    /// right store even after the process builds in another library.
    store_path: Option<String>,
}

impl Component {
    fn layer_name(&self, py: Python<'_>, pair: (i16, i16)) -> PyResult<String> {
        if let Some(tech) = &self.technology {
            tech.call_method1(py, "get_layer_name", (pair,))?
                .extract(py)
        } else {
            current::component_technology(py, None)?
                .call_method1(py, "get_layer_name", (pair,))?
                .extract(py)
        }
    }

    fn on_process(&self, mut inner: gdsf_sdk::Component) -> Self {
        inner.set_units(self.inner.units());
        Self {
            inner,
            technology: self.technology.clone(),
            store_path: self.store_path.clone(),
            ..Self::default()
        }
    }

    // Check the owner at the time of the write: an instance or an info
    // view may have escaped while the component was still being built.
    fn require_editable(&self) -> PyResult<()> {
        if self.inner.key() != 0 {
            return Err(PyValueError::new_err(
                "a realized component is read-only; call copy() or dup() before editing",
            ));
        }
        Ok(())
    }

    fn to_cell(&self) -> Cell {
        self.inner.to_cell()
    }

    fn from_cell(cell: Cell) -> Self {
        Self::from_inner(gdsf_sdk::Component::from_cell(cell))
    }

    fn from_inner(mut inner: gdsf_sdk::Component) -> Self {
        inner.set_units(store_units());
        Component {
            inner,
            technology: None,
            settings: Params::new(),
            derived_from: None,
            routes: None,
            store_path: current::current_store_path(),
        }
    }

    fn origin_session(&self, py: Python<'_>) -> PyResult<Option<Py<Session>>> {
        current::session_for_path(py, self.store_path.as_deref(), self.inner.units())
    }

    /// The recorded circuit's JSON, with the `derived_from` override applied.
    fn circuit_json(&self) -> PyResult<String> {
        let (mut circuit, _report) = self.inner.circuit(self.inner.name());
        if self.derived_from.is_some() {
            circuit.set_derived_from(self.derived_from.clone());
        }
        circuit
            .to_json()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The gdsfactory `.pic.yml` netlist for this component's circuit, as JSON.
    fn netlist_json(&self) -> PyResult<String> {
        let (circuit, _report) = self.inner.circuit(self.inner.name());
        let (netlist, _report) =
            gdsf_schematic_adapters::circuit_to_netlist(&circuit, self.inner.units());
        serde_json::to_string(&netlist).map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The `.pic.yml` netlist text.
    fn netlist_yaml(&self) -> PyResult<String> {
        let (circuit, _report) = self.inner.circuit(self.inner.name());
        let (text, _report) = gdsf_schematic_adapters::to_pic_yml(&circuit, self.inner.units())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(text)
    }
}

impl Component {
    /// Applies `apply` to this component and to every placed child, each child
    /// through a **modified copy**. A child resolves from the
    /// component's remembered cells, the running build, then the store, like
    /// `flatten`.
    ///
    fn apply_recursive(
        &mut self,
        py: Python<'_>,
        apply: &mut dyn FnMut(&mut gdsf_sdk::Component),
    ) -> PyResult<()> {
        let session = self.origin_session(py)?;
        let Some(session) = session else {
            // No store open: recurse from the component's remembered cells, so a
            // component read from a GDS does it on its own.
            let memory = self.inner.in_memory().clone();
            self.inner
                .layer_op_recursive(
                    &mut |name: &str| {
                        memory
                            .get(name)
                            .cloned()
                            .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
                    },
                    apply,
                )
                .map_err(to_py)?;
            return Ok(());
        };
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        store
            .layer_op_recursive(&building.build, &mut self.inner, apply)
            .map_err(to_py)?;
        Ok(())
    }
}

#[pymethods]
impl Component {
    #[new]
    #[pyo3(signature = (name = "cell".to_owned(), base = None, *, tech = None))]
    fn new(
        py: Python<'_>,
        name: String,
        base: Option<Component>,
        tech: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if let Some(other) = base {
            if tech.is_some() {
                return Err(PyValueError::new_err("base already has a technology"));
            }
            return Ok(other);
        }
        let technology = current::component_technology(py, tech)?;
        let mut inner = gdsf_sdk::Component::new(name);
        let dbu = technology.getattr(py, "dbu")?.extract::<f64>(py)?;
        inner.set_units(Units {
            db_in_user: dbu,
            db_in_meters: dbu * 1e-6,
        });
        Ok(Self {
            inner,
            technology: Some(std::sync::Arc::new(technology)),
            // A standalone component may deliberately use a different
            // grid from the open project. It has no store in that case.
            store_path: current::current_session(py).and_then(|s| {
                let session = s.borrow(py);
                (session.units.db_in_user == dbu).then(|| session.path.clone())
            }),
            ..Self::default()
        })
    }

    #[getter]
    fn tech(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.technology.as_ref().map(|tech| tech.clone_ref(py))
    }

    /// The store directory this component belongs to, if any.
    #[getter]
    fn store_path(&self) -> Option<&str> {
        self.store_path.as_deref()
    }

    #[setter]
    fn set_store_path(&mut self, path: Option<String>) -> PyResult<()> {
        self.require_editable()?;
        self.store_path = path;
        Ok(())
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[setter]
    fn set_name(&mut self, name: String) -> PyResult<()> {
        if self.inner.key() != 0 {
            return Err(PyValueError::new_err(
                "a stored realization's name is read-only; name an anonymous copy instead (copy_anonymous())",
            ));
        }
        self.inner.set_name(name);
        self.inner.set_display_name(None);
        Ok(())
    }

    /// The named routes a `.pic.yml` import ran, keyed as gdsfactory names
    /// them (`<route>-<from>-<to>`): empty until the
    /// netlist's routes are run, and each value a `Route` carrying its
    /// `length`.
    ///
    #[getter]
    fn routes(&self, py: Python<'_>) -> PyResult<Py<pyo3::PyAny>> {
        match &self.routes {
            Some(routes) => Ok(routes.clone_ref(py)),
            None => Ok(pyo3::types::PyDict::new(py).into_any().unbind()),
        }
    }

    #[setter]
    fn set_routes(&mut self, routes: Py<pyo3::PyAny>) -> PyResult<()> {
        self.require_editable()?;
        self.routes = Some(std::sync::Arc::new(routes));
        Ok(())
    }

    /// The qualified factory this component was realized from, or the raw name
    /// of a hand-built cell (gdsfactory's `function` qualified).
    ///
    #[getter]
    fn factory_name(&self) -> &str {
        self.inner.factory_name()
    }

    /// Sets the qualified factory (the backend's setter: `@cell` names the
    /// result). Not a user rename.
    ///
    #[setter]
    fn set_factory_name(&mut self, name: String) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_name(name);
        Ok(())
    }

    /// Sets the gdsfactory name.
    ///
    #[setter]
    fn set_display_name(&mut self, display: Option<String>) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_display_name(display);
        Ok(())
    }

    #[getter]
    fn key(&self) -> u64 {
        self.inner.key()
    }

    /// Whether this component places a bare (undeclared) child, so the `@cell`
    /// wrapper flattens it before staging.
    ///
    #[getter]
    fn has_bare_children(&self) -> bool {
        !self.inner.in_memory().is_empty()
    }

    #[setter]
    fn set_key(&mut self, key: u64) -> PyResult<()> {
        self.require_editable()?;
        // The Python-only route reports can hold mutable arrays and
        // handles into the builder. They are not part of the artifact
        // and are absent on a cache hit; don't retain them on a miss.
        if key != 0 {
            self.routes = None;
        }
        self.inner.set_key(key);
        Ok(())
    }

    /// The content-addressed cell name, `name$<key>`.
    fn cell_name(&self) -> String {
        self.inner.cell_name()
    }

    /// The definition reference this component was realized from, if any.
    #[getter]
    fn reference(&self) -> Option<ReferenceOutput> {
        self.inner
            .reference()
            .map(|reference| ReferenceOutput::new(reference, ParameterReferenceKind::Cell))
    }

    /// gdsfactory's `Component.function_name`: the factory's leaf name, or
    /// `None` for a hand-built (anonymous) component.
    ///
    #[getter]
    fn function_name(&self) -> Option<String> {
        self.inner.function_name().map(str::to_owned)
    }

    #[setter]
    fn set_reference(&mut self, value: Option<ReferenceInput>) -> PyResult<()> {
        self.require_editable()?;
        self.inner
            .set_reference(value.map(ReferenceInput::into_reference));
        Ok(())
    }

    /// Declares the circuit this cell realizes, for `@cell(schematic=…)`.
    fn set_circuit_derived_from(&mut self, circuit: String) -> PyResult<()> {
        self.require_editable()?;
        self.derived_from = Some(Reference::new(circuit, Params::new()));
        Ok(())
    }

    /// The recorded circuit as a dict: the `CircuitFile` JSON form, derived
    /// from this cell's factory and concrete parameters.
    fn get_circuit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let text = self.circuit_json()?;
        let json = py.import("json")?;
        Ok(json.call_method1("loads", (text,))?.unbind())
    }

    /// Writes the recorded circuit's JSON to a file object.
    fn write_circuit(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        file.call_method1("write", (self.circuit_json()?,))?;
        Ok(())
    }

    /// The gdsfactory `.pic.yml` netlist for this component's circuit, as a
    /// dict: instances (`component` + `settings`), nets as
    /// `connections` + `ports`, and the schematic placements.
    ///
    /// `recursive`/`netlist_namer` are accepted for gdsfactory's signature;
    /// `component_names="leaf"` is gdsfactory10's lossy legacy export.
    #[pyo3(signature = (recursive = false, component_names = "fqn", **kwargs))]
    fn get_netlist(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        recursive: bool,
        component_names: &str,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let text = slf.borrow().netlist_json()?;
        let json = py.import("json")?;
        let netlist = json.call_method1("loads", (text,))?;
        // An instance's `component` is the factory's fully qualified name by
        // default. `component_names="leaf"` writes its leaf instead, which is a
        // **lossy** export: a leaf is resolved against the open project, so reading the netlist back can land on a
        // different cell.
        match component_names {
            "fqn" => {}
            "leaf" => {
                views::divergence(
                    py,
                    "get_netlist(component_names=\"leaf\") writes each instance's `component` \
                     as a leaf, which is lossy: a leaf resolves against the open project, so \
                     reading the netlist back can land on a different cell",
                    1,
                )?;
                if let Ok(dict) = netlist.cast::<pyo3::types::PyDict>() {
                    if let Some(instances) = dict.get_item("instances")? {
                        if let Ok(instances) = instances.cast::<pyo3::types::PyDict>() {
                            for (_name, instance) in instances.iter() {
                                if let Ok(instance) = instance.cast::<pyo3::types::PyDict>() {
                                    if let Some(component) = instance.get_item("component")? {
                                        if let Ok(name) = component.extract::<String>() {
                                            if let Some(leaf) = name.rsplit('.').next() {
                                                instance.set_item("component", leaf)?;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "component_names expects 'fqn' or 'leaf', got {other:?}"
                )));
            }
        }
        report_gdsfactory_nets(py, &netlist)?;
        if !recursive {
            return Ok(netlist.unbind());
        }
        // A recursive netlist is keyed by the cell's name (gdsfactory's).
        let namer = kwargs.and_then(|kwargs| kwargs.get_item("netlist_namer").ok().flatten());
        let name: String = match namer {
            Some(namer) => namer.call1((slf,))?.extract()?,
            None => slf.borrow().name().to_owned(),
        };
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item(name, netlist)?;
        Ok(dict.into_any().unbind())
    }

    /// Writes the `.pic.yml` netlist text to a file object.
    fn write_netlist(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        file.call_method1("write", (self.netlist_yaml()?,))?;
        Ok(())
    }

    /// The kfnetlist structural netlist for this component's circuit, as a
    /// dict: a `{kcl, component, settings, array}` instance
    /// map, `nets` as member lists, and `ports`.
    fn get_kfnetlist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (circuit, _report) = self.inner.circuit(self.inner.name());
        let (text, _report) = gdsf_schematic_adapters::kfnetlist::to_json(&circuit)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let json = py.import("json")?;
        Ok(json.call_method1("loads", (text,))?.unbind())
    }

    /// The kfactory `Schematic`/`DSchematic` for this component's circuit, as a
    /// dict: instances, the schematic placements in microns,
    /// `Connection` nets and `Ref` ports.
    fn get_dschematic(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (circuit, _report) = self.inner.circuit(self.inner.name());
        let (schematic, _report) =
            gdsf_schematic_adapters::dschematic::from_circuit(&circuit, self.inner.units());
        let text = serde_json::to_string(&schematic)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let json = py.import("json")?;
        Ok(json.call_method1("loads", (text,))?.unbind())
    }

    /// Writes the kfactory `Schematic` YAML to a file object.
    fn write_dschematic(&self, file: &Bound<'_, PyAny>) -> PyResult<()> {
        let (circuit, _report) = self.inner.circuit(self.inner.name());
        let (text, _report) =
            gdsf_schematic_adapters::dschematic::to_yaml(&circuit, self.inner.units())
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        file.call_method1("write", (text,))?;
        Ok(())
    }

    /// What the component → circuit projection could not carry:
    /// own shapes, array references, scaled instances, unresolved definitions,
    /// stale nets and unknown connect targets.
    fn circuit_report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (_circuit, report) = self.inner.circuit(self.inner.name());
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("own_shapes", report.own_shapes)?;
        dict.set_item("arrays", report.arrays)?;
        dict.set_item("scaled", report.scaled)?;
        dict.set_item("unresolved", report.unresolved)?;
        dict.set_item("stale_nets", report.stale_nets)?;
        dict.set_item("unknown_targets", report.unknown_targets)?;
        Ok(dict.into_any().unbind())
    }

    /// The recorded nets whose ends a later move separated:
    /// a construction-time warning, never an error.
    fn stale_circuit_nets(&self) -> Vec<String> {
        self.inner.stale_circuit_nets()
    }

    /// The fingerprint of the factory revision that made it, 0 when none did:
    /// an object made by a revision the process no longer declares is refused
    /// as a parameter.
    #[getter]
    fn revision(&self) -> u64 {
        self.inner.revision()
    }

    #[setter]
    fn set_revision(&mut self, revision: u64) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_revision(revision);
        Ok(())
    }

    fn element_count(&self) -> usize {
        self.inner.element_count()
    }

    /// The total boundary and stroked-path area on `layer` (or every layer),
    /// in µm², of the **flattened** component (references merged in), as
    /// gdsfactory's. A `PATH` counts as its stroked width, not its centreline.
    #[pyo3(signature = (layer = None))]
    fn area(&self, py: Python<'_>, layer: Option<ComponentLayer>) -> PyResult<f64> {
        let layer = layer.map(|l| l.resolve(self)).transpose()?;
        use gdsf_sdk::boolean::{union_polygons, Contours};

        let flat = flatten_copy_in(py, &self.inner, true, self.store_path.as_deref())?;
        // gdsfactory measures a **merged** region (`kdb.Region.merge`): a shape
        // drawn twice over itself counts once. Collect the rings per layer and
        // union each layer, then sum.
        let mut by_layer: std::collections::BTreeMap<(i16, i16), Vec<Contours>> =
            std::collections::BTreeMap::new();
        for element in flat.elements() {
            match element {
                gdsf_sdk::gdsf_types::Element::Boundary(boundary) => {
                    if layer
                        .as_ref()
                        .is_some_and(|Layer(l, d)| (boundary.layer, boundary.datatype) != (*l, *d))
                    {
                        continue;
                    }
                    by_layer
                        .entry((boundary.layer, boundary.datatype))
                        .or_default()
                        .push(boundary.geometry.clone());
                }
                gdsf_sdk::gdsf_types::Element::Path(path) => {
                    if layer
                        .as_ref()
                        .is_some_and(|Layer(l, d)| (path.layer, path.datatype) != (*l, *d))
                    {
                        continue;
                    }
                    let rings = by_layer.entry((path.layer, path.datatype)).or_default();
                    for boundary in path.stroked_boundaries() {
                        rings.push(boundary.geometry);
                    }
                }
                _ => {}
            }
        }
        let mut total: i128 = 0;
        for rings in by_layer.values() {
            for polygon in union_polygons(rings, false) {
                total += polygon.twice_area();
            }
        }
        Ok(total as f64 * 0.5 / self.inner.units().dbu_per_um().powi(2))
    }

    /// This component's own paths on `layer`, each `(width, [(x, y), …])` with
    /// width and points in microns. `flatten` first to include references.
    fn paths(&self, layer: (i16, i16)) -> Vec<(f64, Vec<(f64, f64)>)> {
        let mut paths = Vec::new();
        for element in self.inner.elements() {
            let gdsf_sdk::gdsf_types::Element::Path(path) = element else {
                continue;
            };
            if (path.layer, path.datatype) != layer {
                continue;
            }
            let width = f64::from(path.width.unwrap_or(0)) / self.inner.units().dbu_per_um();
            let points = path
                .xy
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| {
                    (
                        f64::from(p[0]) / self.inner.units().dbu_per_um(),
                        f64::from(p[1]) / self.inner.units().dbu_per_um(),
                    )
                })
                .collect();
            paths.push((width, points));
        }
        paths
    }

    /// This component's own text labels, each `(text, x, y, layer, datatype)`
    /// with `(x, y)` in microns.
    fn labels(&self) -> Vec<(String, f64, f64, i16, i16)> {
        let mut labels = Vec::new();
        for element in self.inner.elements() {
            let gdsf_sdk::gdsf_types::Element::Text(text) = element else {
                continue;
            };
            labels.push((
                text.string.clone(),
                f64::from(text.origin[0]) / self.inner.units().dbu_per_um(),
                f64::from(text.origin[1]) / self.inner.units().dbu_per_um(),
                text.layer,
                text.texttype,
            ));
        }
        labels
    }

    /// gdsfactory's `Component.get_labels`: the text elements, on `layer` when
    /// given. `recursive` is accepted but not honored.
    #[pyo3(signature = (layer = None, recursive = false))]
    fn get_labels(&self, layer: Option<ComponentLayer>, recursive: bool) -> PyResult<Vec<Label>> {
        let layer = layer.map(|l| l.resolve(self)).transpose()?;
        let mut labels = self.labels();
        if recursive {
            for (_, id) in self.inner.instances() {
                if let Ok(child_labels) = self.inner.instance_labels(id) {
                    for (string, origin, l, d) in child_labels {
                        labels.push((
                            string,
                            f64::from(origin[0]) / self.inner.units().dbu_per_um(),
                            f64::from(origin[1]) / self.inner.units().dbu_per_um(),
                            l,
                            d,
                        ));
                    }
                }
            }
        }
        Ok(labels
            .into_iter()
            .filter(|(_, _, _, l, d)| {
                layer
                    .as_ref()
                    .is_none_or(|Layer(want_l, want_d)| (l, d) == (want_l, want_d))
            })
            .map(|(string, x, y, l, d)| Label {
                string,
                x,
                y,
                layer: (l, d),
            })
            .collect())
    }

    /// gdsfactory's `Component.get_polygons_points(merge=False, scale=None,
    /// by="index", layers=None)`: each polygon's vertices, keyed by `by`. gdsfactory10's
    /// `layer=` convenience returns a flat list of that layer's polygons.
    #[pyo3(signature = (merge = false, scale = None, by = "index", layers = None, layer = None))]
    fn get_polygons_points<'py>(
        &self,
        py: Python<'py>,
        merge: bool,
        scale: Option<f64>,
        by: &str,
        layers: Option<Bound<'py, PyAny>>,
        layer: Option<ComponentLayer>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let layer = layer.map(|l| l.resolve(self)).transpose()?;
        let scale = scale.unwrap_or(1.0);
        let single = layer.is_some();
        // Include referenced cells, as gdsfactory's flattened polygon read.
        let flat = flatten_copy_in(py, &self.inner, merge, self.store_path.as_deref())?;
        let flat = self.on_process(flat);
        let pairs: Vec<(i16, i16)> = if let Some(Layer(l, d)) = layer {
            vec![(l, d)]
        } else if let Some(layers) = layers {
            resolve_layers(self, &layers)?
        } else {
            flat.layer_pairs()
        };
        let scaled = |polygon: Vec<(f64, f64)>| -> Vec<(f64, f64)> {
            let mut polygon = polygon;
            if polygon.len() >= 2 && polygon.first() == polygon.last() {
                polygon.pop();
            }
            polygon
                .into_iter()
                .map(|(x, y)| (x * scale, y * scale))
                .collect()
        };
        if single {
            let mut out = Vec::new();
            for pair in pairs {
                out.extend(flat.polygons(pair)?.into_iter().map(scaled));
            }
            return Ok(pyo3::types::PyList::new(py, out)?.into_any());
        }
        let dict = pyo3::types::PyDict::new(py);
        for (index, pair) in pairs.iter().enumerate() {
            let polygons: Vec<Vec<(f64, f64)>> =
                flat.polygons(*pair)?.into_iter().map(scaled).collect();
            match by {
                "tuple" => dict.set_item(*pair, polygons)?,
                "name" => {
                    let name = self.layer_name(py, *pair)?;
                    dict.set_item(name, polygons)?;
                }
                _ => dict.set_item(index, polygons)?,
            }
        }
        Ok(dict.into_any())
    }

    /// The `(layer, datatype)` pairs this component's own boundaries sit on
    /// (gdsfactory's `Component.layers` property). The returned list is also
    /// callable, so `component.layers()` keeps working.
    #[getter]
    fn layers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        views::layer_list(py, self.layer_pairs())
    }

    fn layer_pairs(&self) -> Vec<(i16, i16)> {
        let mut layers: Vec<(i16, i16)> = Vec::new();
        for element in self.inner.elements() {
            let pair = match element {
                gdsf_sdk::gdsf_types::Element::Boundary(boundary) => {
                    (boundary.layer, boundary.datatype)
                }
                gdsf_sdk::gdsf_types::Element::Path(path) => (path.layer, path.datatype),
                _ => continue,
            };
            if !layers.contains(&pair) {
                layers.push(pair);
            }
        }
        layers
    }

    /// gdsfactory's `Component.copy`: an independent copy of the component.
    fn copy(&self) -> Component {
        Component {
            technology: self.technology.clone(),
            inner: self.inner.detached_copy(),
            settings: Params::new(),
            derived_from: self.derived_from.clone(),
            routes: None,
            store_path: self.store_path.clone(),
        }
    }

    /// gdsfactory's `Component.dup`: an independent copy (an alias of `copy`).
    fn dup(&self) -> Component {
        self.copy()
    }

    /// gdsfactory's `Component.delete`: drop the cell from the active layout.
    ///
    /// Re-modeled: gdsfactory10's store is content-addressed and shared, so a
    /// realization is not deleted from it; the call is a no-op.
    fn delete(&self) {}

    /// A detached, anonymous copy: the same geometry with no
    /// store identity, so its `.name` may be set. The route for naming a
    /// realized component's copy; equivalent to `copy` and `dup`.
    ///
    fn copy_anonymous(&self) -> Component {
        self.copy()
    }

    /// gdsfactory's `Component.called_cells`: the distinct child cells this
    /// component places, by name.
    fn called_cells(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .inner
            .instances()
            .into_iter()
            .filter_map(|(_, id)| self.inner.instance_cell_name(id).ok())
            .map(|name| self.inner.called_name(name))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// gdsfactory's `Component.child_cells`: how many distinct child cells it
    /// places.
    fn child_cells(&self) -> usize {
        self.called_cells().len()
    }

    /// A copy with only `layers` (gdsfactory's `Component.extract`).
    fn extract(&self, py: Python<'_>, layers: &Bound<'_, PyAny>) -> PyResult<Component> {
        let wanted = resolve_layers(self, layers)?;
        // Include referenced geometry, as gdsfactory's `extract` does (the read
        // flattens).
        let flat = flatten_copy_in(py, &self.inner, true, self.store_path.as_deref())?;
        Ok(Component {
            technology: self.technology.clone(),
            inner: flat.extract(&wanted),
            settings: Params::new(),
            derived_from: self.derived_from.clone(),
            routes: None,
            store_path: self.store_path.clone(),
        })
    }

    /// Drop every element on `layers` (gdsfactory's `Component.remove_layers`).
    ///
    /// `recursive` reaches into the placed children, each through a **copy**.
    ///
    #[pyo3(signature = (layers, recursive = false))]
    fn remove_layers(
        &mut self,
        py: Python<'_>,
        layers: &Bound<'_, PyAny>,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let wanted = resolve_layers(self, layers)?;
        self.inner.remove_layers(&wanted);
        if recursive {
            // The children too, each through a copy.
            self.apply_recursive(py, &mut |component| component.remove_layers(&wanted))?;
        }
        Ok(())
    }

    /// Move elements from one layer to another (gdsfactory's
    /// `Component.remap_layers`). `recursive` reaches into the placed children,
    /// each through a **copy** — gdsfactory's edit is global,
    /// gdsfactory10's is this component's.
    ///
    #[pyo3(signature = (layers_mapping, recursive = false))]
    fn remap_layers(
        &mut self,
        py: Python<'_>,
        layers_mapping: &Bound<'_, PyAny>,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let mapping = resolve_layer_mapping(self, layers_mapping)?;
        self.inner.remap_layers(&mapping);
        if recursive {
            // The children too, each through a copy.
            self.apply_recursive(py, &mut |component| component.remap_layers(&mapping))?;
        }
        Ok(())
    }

    /// Copy elements from one layer to another (gdsfactory's
    /// `Component.copy_layers`). `recursive` reaches into the placed children,
    /// each through a **copy**.
    ///
    #[pyo3(signature = (layers_mapping, recursive = false))]
    fn copy_layers(
        &mut self,
        py: Python<'_>,
        layers_mapping: &Bound<'_, PyAny>,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let mapping = resolve_layer_mapping(self, layers_mapping)?;
        self.inner.copy_layers(&mapping);
        if recursive {
            // The children too, each through a copy.
            self.apply_recursive(py, &mut |component| component.copy_layers(&mapping))?;
        }
        Ok(())
    }

    /// gdsfactory's `Component.offset`: grow (`distance` > 0, microns) or
    /// shrink (`distance` < 0) the regions on `layer`, rebaking the layer to
    /// one region set. Modes 0 to 5 limit the extension of each corner,
    /// from bevel (0) to long miter (5). Mode 2 keeps right angles square.
    ///
    #[pyo3(signature = (layer, distance, flatten = false, corner_mode = 2, recursive = false))]
    fn offset(
        &mut self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        distance: f64,
        flatten: bool,
        corner_mode: u8,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let key = receiver_layer(self, layer)?;
        let dbu = (distance * self.inner.units().dbu_per_um()).round();
        let flat = flatten
            .then(|| flatten_copy_in(py, &self.inner, true, self.store_path.as_deref()))
            .transpose()?;
        let rings = match &flat {
            Some(c) => gdsf_sdk::boolean::polygons_on(c, key),
            None => region_rings(py, self, key, recursive)?,
        };
        let sized = gdsf_sdk::gdsf_types::boolean::sized(&rings, dbu, corner_mode)
            .map_err(PyValueError::new_err)?;
        if let Some(component) = flat {
            self.inner = component;
        }
        write_region(self, key, sized, true);
        Ok(())
    }

    /// gdsfactory's `Component.over_under`: the morphological **closing** of
    /// the regions on `layer` — grow by `distance` (microns), then shrink by it,
    /// with the same corner mode on both passes. This can weld a gap
    /// up to twice the distance.
    ///
    #[pyo3(signature = (layer, distance = 0.001, remove_old_layer = true, corner_mode = 2, recursive = false))]
    fn over_under(
        &mut self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        distance: f64,
        remove_old_layer: bool,
        corner_mode: u8,
        recursive: bool,
    ) -> PyResult<()> {
        use gdsf_sdk::gdsf_types::boolean::sized;
        self.require_editable()?;
        let key = receiver_layer(self, layer)?;
        let dbu = (distance * self.inner.units().dbu_per_um()).round();
        let rings = region_rings(py, self, key, recursive)?;
        let closed = sized(&rings, dbu, corner_mode)
            .and_then(|grown| sized(&grown, -dbu, corner_mode))
            .map_err(PyValueError::new_err)?;
        write_region(self, key, closed, remove_old_layer);
        Ok(())
    }

    /// gdsfactory's `Component.fix_width`: drop features narrower than
    /// `min_width` (microns) by a morphological **opening**. Orthogonal
    /// regions use an inclusive grid width. Erosion and dilation share
    /// their intermediate geometry without rounding it to the grid.
    ///
    #[pyo3(signature = (layer, min_width, recursive = false))]
    fn fix_width(
        &mut self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        min_width: f64,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let key = receiver_layer(self, layer)?;
        if !min_width.is_finite() || min_width < 0.0 {
            return Err(PyValueError::new_err(
                "min_width must be finite and non-negative",
            ));
        }
        let minimum = (min_width * self.inner.units().dbu_per_um()).round();
        if minimum == 0.0 {
            return Ok(());
        }
        let rings = region_rings(py, self, key, recursive)?;
        let repaired = gdsf_sdk::boolean::fix_width_polygons(&rings, minimum);
        self.inner.replace_region(key, repaired);
        Ok(())
    }

    /// Fill gaps between facing edges strictly closer than `min_space`
    /// (microns). Check the snapped result before replacing any geometry.
    ///
    /// `size_bias` and `smooth_factor` are gdsfactory9's knobs and are accepted
    /// and validated, with no effect: they shaped a repair built from
    /// violation edges. This one fills the span between the facing pair
    /// exactly, so the fill already meets the material squarely (a bias of the
    /// fix region would only re-size geometry the repair did not create) and
    /// every pass is snapped to the database grid, which is as far as
    /// gdsfactory9's one-database-unit smoothing ever reached. Passing them
    /// keeps a gdsfactory9 call working instead of raising.
    ///
    /// `recursive` reads through the placements, as gdsfactory9 did by default.
    /// The repair is then **added** to this component's own layer: a placed
    /// child, and every later user of it, is left untouched, and no child
    /// geometry is copied into this cell. A repair that changes nothing writes
    /// nothing. Without it, only the component's own shapes are read, so a gap
    /// that exists only inside a placed child stays open.
    ///
    /// What was added is read back through the placements before the write is
    /// kept, so a call that returns closed the gap it found; see
    /// `spacing_write_back`.
    #[pyo3(signature = (layer, min_space, size_bias = 0.0, smooth_factor = 0.05, recursive = true))]
    fn fix_spacing(
        &mut self,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        min_space: f64,
        size_bias: f64,
        smooth_factor: f64,
        recursive: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let key = receiver_layer(self, layer)?;
        if !min_space.is_finite() || min_space < 0.0 {
            return Err(PyValueError::new_err(
                "min_space must be finite and non-negative",
            ));
        }
        if !size_bias.is_finite() {
            return Err(PyValueError::new_err("size_bias must be finite"));
        }
        if !smooth_factor.is_finite() || smooth_factor < 0.0 {
            return Err(PyValueError::new_err(
                "smooth_factor must be finite and non-negative",
            ));
        }
        let rings = region_rings(py, self, key, recursive)?;
        let minimum = (min_space * self.inner.units().dbu_per_um()).round();
        let repaired = gdsf_sdk::gdsf_types::boolean::fix_spacing(&rings, minimum)
            .map_err(PyValueError::new_err)?;
        if repaired == rings {
            return Ok(());
        }
        let written = if recursive {
            // Add only what the repair adds: the region read through the
            // placements is not this cell's geometry, so writing it back would
            // flatten a child's shapes into this cell.
            spacing_write_back(py, &self.inner, key, &rings, &repaired, minimum)?
        } else {
            repaired
        };
        self.inner.replace_region(key, written);
        Ok(())
    }

    /// gdsfactory's `Component.trim`: clip the component to the box
    /// `left`/`bottom`/`right`/`top` (microns), every layer, optionally
    /// flattening first.
    ///
    #[pyo3(signature = (left, bottom, right, top, flatten = false))]
    fn trim(
        &mut self,
        py: Python<'_>,
        left: f64,
        bottom: f64,
        right: f64,
        top: f64,
        flatten: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let min = [
            (left * self.inner.units().dbu_per_um()).round() as i32,
            (bottom * self.inner.units().dbu_per_um()).round() as i32,
        ];
        let max = [
            (right * self.inner.units().dbu_per_um()).round() as i32,
            (top * self.inner.units().dbu_per_um()).round() as i32,
        ];
        // clip reads local shapes only. Bake placements before clipping
        // so geometry outside the box cannot reappear from a child.
        if flatten {
            self.inner = flatten_copy_in(py, &self.inner, true, self.store_path.as_deref())?;
        }
        gdsf_sdk::boolean::clip(&mut self.inner, min, max);
        Ok(())
    }

    /// gdsfactory's `Component.fill`: tile `fill_cell` over the region the
    /// `(layer, keepout)` pairs in `fill_layers` define, minus the region
    /// `exclude_layers` defines, as **references** to the shared fill cell. The region is read through a flattened **copy**, so
    /// the placed children count and no referenced cell is touched; the op only
    /// adds references to this component.
    ///
    /// `fill_regions`/`exclude_regions` are not carried — gdsfactory10 has no KLayout
    /// `Region` — and are refused when non-empty; `n_threads`, `tile_size`,
    /// `tile_border` and `multi` are accepted and not honored. `row_step` and
    /// `col_step` are `(x, y)` microns and override the default step (the fill
    /// cell's bbox size plus `x_space`/`y_space`).
    ///
    #[pyo3(signature = (
        fill_cell,
        fill_layers = None,
        fill_regions = None,
        exclude_layers = None,
        exclude_regions = None,
        n_threads = None,
        tile_size = None,
        row_step = None,
        col_step = None,
        x_space = 0.0,
        y_space = 0.0,
        tile_border = None,
        multi = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &mut self,
        py: Python<'_>,
        fill_cell: &Bound<'_, PyAny>,
        fill_layers: Option<&Bound<'_, PyAny>>,
        fill_regions: Option<&Bound<'_, PyAny>>,
        exclude_layers: Option<&Bound<'_, PyAny>>,
        exclude_regions: Option<&Bound<'_, PyAny>>,
        n_threads: Option<usize>,
        tile_size: Option<(f64, f64)>,
        row_step: Option<(f64, f64)>,
        col_step: Option<(f64, f64)>,
        x_space: f64,
        y_space: f64,
        tile_border: Option<(f64, f64)>,
        multi: bool,
    ) -> PyResult<()> {
        self.require_editable()?;
        let _ = (n_threads, tile_size, tile_border, multi);
        refuse_regions(fill_regions, "fill_regions")?;
        refuse_regions(exclude_regions, "exclude_regions")?;
        let fill_sources = resolve_keepouts(py, fill_layers, "fill_layers")?;
        let exclude_sources = resolve_keepouts(py, exclude_layers, "exclude_layers")?;

        // The region source is a flattened copy: the placed children's layers
        // count, and no referenced cell is touched.
        let flat = flatten_copy_in(py, &self.inner, true, self.store_path.as_deref())?;
        let region = fill_region(&flat, &fill_sources, &exclude_sources);

        // A component, or a factory called with no arguments; a name or a dict
        // spec is resolved by `gdsfactory.get_component` before it gets here.
        //
        let resolved = if fill_cell.is_callable() && fill_cell.cast::<Component>().is_err() {
            fill_cell.call0()?
        } else {
            fill_cell.clone()
        };
        let cell = resolved
            .cast::<Component>()
            .map_err(|_| {
                PyTypeError::new_err(
                    "fill_cell must be a Component or a factory; resolve a name or a spec \
                     with gdsfactory.get_component",
                )
            })?
            .borrow();
        let cell_bbox = cell.inner.bbox();
        if cell_bbox.is_empty() {
            return Ok(());
        }
        let column_pitch = match row_step {
            Some((x, _)) => dbu_of(self.inner.units(), "row_step", x)?,
            None => {
                cell_bbox.max[0] - cell_bbox.min[0]
                    + dbu_of(self.inner.units(), "x_space", x_space)?
            }
        };
        let row_pitch = match col_step {
            Some((_, y)) => dbu_of(self.inner.units(), "col_step", y)?,
            None => {
                cell_bbox.max[1] - cell_bbox.min[1]
                    + dbu_of(self.inner.units(), "y_space", y_space)?
            }
        };
        if column_pitch <= 0 || row_pitch <= 0 {
            return Err(PyValueError::new_err(
                "fill needs a positive x and y step: the fill cell's size plus \
                 x_space/y_space (or the row_step/col_step overrides)",
            ));
        }
        gdsf_sdk::fill::fill(
            &mut self.inner,
            &region,
            &cell.inner,
            column_pitch,
            row_pitch,
        );
        Ok(())
    }

    /// gdsfactory's `Component.get_polygons`: every layer's own boundaries, as
    /// a dict keyed by `(layer, datatype)`. `flatten` first for the whole
    /// hierarchy; `merge`, `by`, `layers` and `smooth` are not honored.
    #[pyo3(signature = (merge = false, by = "index", layers = None, layer = None, smooth = None))]
    fn get_polygons(
        &self,
        py: Python<'_>,
        merge: bool,
        by: &str,
        layers: Option<Py<PyAny>>,
        layer: Option<ComponentLayer>,
        smooth: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let layer = layer.map(|l| l.resolve(self)).transpose()?;
        let _ = smooth;
        let single = layer.is_some();
        let requested = match (layer, layers.as_ref()) {
            (Some(Layer(l, d)), _) => Some(vec![(l, d)]),
            (None, Some(value)) => {
                let bound = value.bind(py);
                if bound.is_none() {
                    None
                } else {
                    Some(resolve_layers(self, bound)?)
                }
            }
            _ => None,
        };
        let flat = flatten_copy_in(py, &self.inner, merge, self.store_path.as_deref())?;
        let flat = self.on_process(flat);
        if single {
            let mut out = Vec::new();
            for pair in requested.into_iter().flatten() {
                out.extend(flat.polygons(pair)?);
            }
            return Ok(pyo3::types::PyList::new(py, out)?.into_any().unbind());
        }
        let dict = pyo3::types::PyDict::new(py);
        for layer in flat.layer_pairs() {
            if let Some(requested) = &requested {
                if !requested.contains(&layer) {
                    continue;
                }
            }
            let polygons = flat.polygons(layer)?;
            if polygons.is_empty() {
                continue;
            }
            if by == "name" {
                dict.set_item(self.layer_name(py, layer)?, polygons)?;
            } else {
                dict.set_item(layer, polygons)?;
            }
        }
        Ok(dict.into_any().unbind())
    }

    /// This component's own boundaries **and stroked paths** on `layer`, each a
    /// list of `(x, y)` points in microns. A `PATH` counts as its stroked width,
    /// not its centreline; `paths()` still exposes the bare
    /// centreline. `flatten` first to include referenced cells.
    fn polygons(&self, layer: (i16, i16)) -> PyResult<Vec<Vec<(f64, f64)>>> {
        let mut out = Vec::new();
        for g in gdsf_sdk::boolean::polygons_on(&self.inner, layer) {
            let walks = gdsf_sdk::gdsf_types::boolean::walks(&g).map_err(PyValueError::new_err)?;
            out.extend(
                walks
                    .iter()
                    .map(|r| um_points(self.inner.units(), r.as_flattened())),
            );
        }
        Ok(out)
    }

    /// Copy already admitted material without projecting or revalidating a
    /// snapped overlay as a new, strictly authored polygon.
    fn _copy_polygons_from(
        &mut self,
        source: PyRef<Component>,
        layer: ComponentLayer,
        target: ComponentLayer,
    ) -> PyResult<()> {
        let target = target.resolve(self)?;
        let layer = layer.resolve(&source)?;
        self.require_editable()?;
        same_grid(self.inner.units(), source.inner.units())?;
        for g in gdsf_sdk::boolean::polygons_on(&source.inner, (layer.0, layer.1)) {
            self.inner.add_contours((target.0, target.1), g);
        }
        Ok(())
    }

    fn _cap_triangles(&self, layer: ComponentLayer) -> PyResult<Vec<Vec<(f64, f64)>>> {
        let layer = layer.resolve(self)?;
        let mut out = Vec::new();
        for g in gdsf_sdk::boolean::polygons_on(&self.inner, (layer.0, layer.1)) {
            let triangles =
                gdsf_sdk::gdsf_types::boolean::cap_triangles(&g).map_err(PyValueError::new_err)?;
            out.extend(
                triangles
                    .iter()
                    .map(|r| um_points(self.inner.units(), r.as_flattened())),
            );
        }
        Ok(out)
    }

    #[pyo3(signature = (layer, *, exact=false))]
    fn _polygon_contours(
        &self,
        layer: ComponentLayer,
        exact: bool,
    ) -> PyResult<Vec<Vec<Vec<(f64, f64)>>>> {
        let layer = layer.resolve(self)?;
        Ok(
            gdsf_sdk::boolean::polygons_on(&self.inner, (layer.0, layer.1))
                .into_iter()
                .flat_map(|g| {
                    if !exact {
                        if let Some(parts) = gdsf_sdk::gdsf_types::boolean::snapped_parts(&g) {
                            return parts;
                        }
                    }
                    vec![g]
                })
                .map(|g| {
                    g.contours()
                        .map(|r| {
                            if exact {
                                r.coordinates()
                                    .map(|[x, y]| {
                                        (um_f(self.inner.units(), x), um_f(self.inner.units(), y))
                                    })
                                    .collect()
                            } else {
                                um_points(self.inner.units(), r.xy)
                            }
                        })
                        .collect()
                })
                .collect(),
        )
    }

    fn _add_contours(
        &mut self,
        layer: ComponentLayer,
        rings: Vec<Vec<(f64, f64)>>,
    ) -> PyResult<()> {
        let layer = layer.resolve(self)?;
        self.require_editable()?;
        let dbu = rings
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .map(|p| {
                        dbu_point(self.inner.units(), "polygon contour", p)?;
                        Ok(dbu_f(self.inner.units(), p))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .collect::<PyResult<Vec<_>>>()?;
        let polygon = gdsf_sdk::boolean::Contours::checked(dbu).map_err(PyValueError::new_err)?;
        self.inner.add_contours((layer.0, layer.1), polygon);
        Ok(())
    }

    /// gdsfactory's `Component.shapes(layer)`: the boundaries on `layer`,
    /// each a `(layer, datatype)`-tagged polygon. gdsfactory10 re-models a shape as a
    /// polygon.
    fn shapes(&self, layer: ComponentLayer) -> PyResult<Vec<Vec<(f64, f64)>>> {
        let layer = layer.resolve(self)?;
        let Layer(l, d) = layer;
        self.polygons((l, d))
    }

    /// The keys of the components this one references.
    fn dependency_keys(&self) -> Vec<u64> {
        self.inner.dependency_keys().to_vec()
    }

    /// gdsfactory's `component.flatten()`: bake every referenced child's
    /// geometry into this component and drop the references, keeping the
    /// children as dependencies. Resolves each child from the
    /// running build first, then the store, so it needs an open store.
    ///
    /// `merge` (default false) unions the baked boundaries per layer, so the flattened cell is the region a GDS reader sees; the
    /// default keeps the separate pieces.
    ///
    #[pyo3(signature = (merge = false))]
    fn flatten(slf: Bound<'_, Self>, py: Python<'_>, merge: bool) -> PyResult<()> {
        slf.borrow().require_editable()?;
        let session = slf.borrow().origin_session(py)?;
        let Some(session) = session else {
            // No store open: flatten from the component's remembered cells, so a
            // component read from a GDS flattens on its own.
            let mut inner = slf.borrow().inner.clone();
            let memory = inner.in_memory().clone();
            inner
                .flatten_with(
                    &mut |name: &str| {
                        memory
                            .get(name)
                            .cloned()
                            .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
                    },
                    merge,
                )
                .map_err(to_py)?;
            slf.borrow_mut().inner = inner;
            return Ok(());
        };
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        let flat = store
            .flatten(&building.build, &slf.borrow().inner, merge)
            .map_err(to_py)?;
        drop(building);
        slf.borrow_mut().inner = flat;
        Ok(())
    }

    /// gdsfactory's `Component.absorb(reference, levels=0)`: bake the one
    /// reference into this component and drop it, leaving sibling references
    /// live. `levels=0` bakes its whole subtree; `levels=k>0` promotes its
    /// sub-instances up `k` levels.
    ///
    #[pyo3(signature = (reference, levels = 0))]
    fn absorb(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        reference: Py<Instance>,
        levels: i64,
    ) -> PyResult<()> {
        slf.borrow().require_editable()?;
        if levels < 0 {
            return Err(PyValueError::new_err("absorb: levels must not be negative"));
        }
        let id = {
            let instance = reference.borrow(py);
            if instance.parent.as_ptr() != slf.as_ptr() {
                return Err(component_error(gdsf_sdk::ComponentError::NoInstance(
                    instance.id,
                )));
            }
            instance.instance_id()
        };
        let session = slf.borrow().origin_session(py)?;
        let Some(session) = session else {
            // No store open: absorb from the component's remembered cells.
            let mut inner = slf.borrow().inner.clone();
            let memory = inner.in_memory().clone();
            inner
                .flatten_reference_with(id, levels as usize, &mut |name: &str| {
                    memory
                        .get(name)
                        .cloned()
                        .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
                })
                .map_err(to_py)?;
            slf.borrow_mut().inner = inner;
            return Ok(());
        };
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        let flat = store
            .flatten_reference(&building.build, &slf.borrow().inner, id, levels as usize)
            .map_err(to_py)?;
        drop(building);
        slf.borrow_mut().inner = flat;
        Ok(())
    }

    /// Flattens an off-grid component **to the grid**:
    /// flattens it (without merging) and snaps its ports, so
    /// it becomes an ordinary integer component. With `keep_exact`, a
    /// reference placed exactly on purpose (`add_ref_off_grid`, or a
    /// `connect` to an exact port) stays live, as a cell's return bakes.
    /// Needs an open store, like `flatten`.
    ///
    #[pyo3(signature = (keep_exact = false))]
    fn flatten_to_grid(slf: Bound<'_, Self>, py: Python<'_>, keep_exact: bool) -> PyResult<()> {
        slf.borrow().require_editable()?;
        let session = slf.borrow().origin_session(py)?;
        let Some(session) = session else {
            return Err(PyRuntimeError::new_err(
                "open a store before flattening a component to the grid",
            ));
        };
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        let flat = store
            .flatten_to_grid(&building.build, &slf.borrow().inner, keep_exact)
            .map_err(to_py)?;
        drop(building);
        slf.borrow_mut().inner = flat;
        Ok(())
    }

    /// The component's derived metadata, as a live dict-like view: reads and writes go to the component.
    ///
    #[getter]
    fn info(slf: PyRef<'_, Self>) -> InfoView {
        InfoView {
            parent: slf.into(),
            path: Vec::new(),
        }
    }

    /// The canonical parameters that created the component, as a frozen,
    /// read-only mapping: writing raises. Empty for a
    /// hand-built or imported cell.
    #[getter]
    fn settings(slf: PyRef<'_, Self>) -> SettingsView {
        SettingsView { parent: slf.into() }
    }

    /// Sets the frozen `settings` view (called by the `@cell` wrapper once it
    /// knows the canonical call).
    fn _set_settings(&mut self, params: Vec<(String, ParamInput)>) -> PyResult<()> {
        self.require_editable()?;
        self.settings = params_from(params);
        Ok(())
    }

    /// gdsfactory's `Component.to_dict(with_ports=False, *, exclude_none=True)`:
    /// the component's `name`, `info` and `settings` as a plain dict, and its
    /// ports when asked.
    #[pyo3(signature = (with_ports = false, *, exclude_none = true))]
    fn to_dict(&self, py: Python<'_>, with_ports: bool, exclude_none: bool) -> PyResult<Py<PyAny>> {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("name", self.inner.name())?;
        let info = pyo3::types::PyDict::new(py);
        for (key, value) in self.inner.info() {
            if exclude_none && matches!(value, InfoValue::Null) {
                continue;
            }
            info.set_item(key, info_to_py(py, value)?)?;
        }
        // `info` as recorded: the Python `to_dict` cleans it for JSON, as
        // gdsfactory's does.
        //
        dict.set_item("info", info)?;
        let settings = pyo3::types::PyDict::new(py);
        for (key, value) in self.settings.iter() {
            if exclude_none && matches!(value, ParamValue::None) {
                continue;
            }
            settings.set_item(key, ParamOutput::from(value).into_py_any(py)?)?;
        }
        dict.set_item("settings", settings)?;
        if with_ports {
            let ports = pyo3::types::PyDict::new(py);
            for port in self.inner.ports() {
                let entry = pyo3::types::PyDict::new(py);
                entry.set_item("name", port.name.clone())?;
                let [x, y] = port.exact_position();
                entry.set_item(
                    "center",
                    (um_f(self.inner.units(), x), um_f(self.inner.units(), y)),
                )?;
                entry.set_item(
                    "width",
                    profile_width(&port.cross_section)
                        .map_or(0.0, |w| um_f(self.inner.units(), f64::from(w))),
                )?;
                entry.set_item("orientation", port.angle)?;
                if let Some((layer, datatype)) = core_layer(&port.cross_section) {
                    entry.set_item("layer", (layer, datatype))?;
                }
                ports.set_item(&port.name, entry)?;
            }
            dict.set_item("ports", ports)?;
        }
        Ok(dict.into_any().unbind())
    }

    /// gdsfactory's `copy_child_info`: copies `child`'s `info` into this
    /// component.
    fn copy_child_info(&mut self, child: PyRef<Component>) -> PyResult<()> {
        self.require_editable()?;
        self.inner.copy_child_info(&child.inner);
        Ok(())
    }

    /// A port by name: `component["o1"]` (gdsfactory's `Component.__getitem__`).
    fn __getitem__(slf: Bound<'_, Self>, key: &str) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let port = Component::ports(slf).__getitem__(py, PortKey::Name(key.to_owned()))?;
        Ok(Py::new(py, port)?.into_any())
    }

    /// The ports, by name.
    #[getter]
    fn ports(slf: Bound<'_, Self>) -> Ports {
        let ports = slf.borrow().inner.ports().to_vec();
        Ports {
            ports,
            owner: Some(PortsOwner::Interface(slf.unbind())),
        }
    }

    /// The component's pins (gdsfactory's `Component.pins`).
    #[getter]
    fn pins(slf: Bound<'_, Self>) -> Vec<Pin> {
        let py = slf.py();
        let owner = slf.clone().unbind();
        let this = slf.borrow();
        this.inner
            .pins()
            .iter()
            .map(|pin| Pin {
                name: pin.name.clone(),
                ports: pin
                    .ports
                    .iter()
                    .filter_map(|name| this.inner.port(name).cloned())
                    .collect(),
                pin_type: None,
                owner: Some(PortsOwner::Interface(owner.clone_ref(py))),
            })
            .collect()
    }

    fn bounds(&self) -> ((f64, f64), (f64, f64)) {
        bbox_um(self.inner.units(), self.inner.bbox())
    }

    /// gdsfactory's `Component.kcl`: the store's grid as a small stand-in with
    /// `dbu`/`to_dbu`/`to_um` (gdsfactory10 has no kfactory layout).
    #[getter]
    fn kcl(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(views::bound_kcl(py, self.inner.units())?.into_any())
    }

    /// The bounds, `((xmin, ymin), (xmax, ymax))` in microns: its shapes and
    /// its placed references; zeros when it has no geometry. Callable with a
    /// layer, as gdsfactory's `bbox(layer)`.
    #[getter]
    fn bbox(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bounds = bbox_um(slf.borrow().inner.units(), slf.borrow().inner.bbox());
        Ok(Py::new(py, views::Bounds::new(Some(slf.unbind()), bounds))?.into_any())
    }

    /// gdsfactory's `Component.dbbox(layer=None)`: the bounds of the shapes on
    /// `layer` (every layer when None), in microns.
    #[pyo3(signature = (layer = None))]
    fn dbbox(
        slf: Bound<'_, Self>,
        py: Python<'_>,
        layer: Option<ComponentLayer>,
    ) -> PyResult<Py<PyAny>> {
        let layer = layer.map(|l| l.resolve(&slf.borrow())).transpose()?;
        // A referenced child's geometry counts, as gdsfactory's `dbbox`.
        let owner = slf.borrow();
        let flat = owner.on_process(flatten_copy_in(
            py,
            &owner.inner,
            true,
            owner.store_path.as_deref(),
        )?);
        drop(owner);
        let bounds = flat.dbbox_bounds(layer);
        Ok(Py::new(py, views::Bounds::new(Some(slf.unbind()), bounds))?.into_any())
    }

    fn dbbox_bounds(&self, layer: Option<Layer>) -> ((f64, f64), (f64, f64)) {
        let wanted: Vec<(i16, i16)> = match layer {
            Some(Layer(l, d)) => vec![(l, d)],
            None => self.layer_pairs(),
        };
        let mut min = (f64::INFINITY, f64::INFINITY);
        let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for pair in wanted {
            for polygon in gdsf_sdk::boolean::polygons_on(&self.inner, pair) {
                for (x, y) in um_points(self.inner.units(), polygon.exterior().xy) {
                    min = (min.0.min(x), min.1.min(y));
                    max = (max.0.max(x), max.1.max(y));
                }
            }
        }
        if !min.0.is_finite() {
            return ((0.0, 0.0), (0.0, 0.0));
        }
        (min, max)
    }

    #[getter]
    fn xmin(&self) -> f64 {
        self.bounds().0 .0
    }

    #[getter]
    fn ymin(&self) -> f64 {
        self.bounds().0 .1
    }

    #[getter]
    fn xmax(&self) -> f64 {
        self.bounds().1 .0
    }

    #[getter]
    fn ymax(&self) -> f64 {
        self.bounds().1 .1
    }

    #[getter]
    fn xsize(&self) -> f64 {
        let ((xmin, _), (xmax, _)) = self.bounds();
        xmax - xmin
    }

    /// gdsfactory's `dxmin`: the bounds' west edge, in microns.
    #[getter]
    fn dxmin(&self) -> f64 {
        self.bounds().0 .0
    }

    /// gdsfactory's `dxmax`: the bounds' east edge, in microns.
    #[getter]
    fn dxmax(&self) -> f64 {
        self.bounds().1 .0
    }

    /// gdsfactory's `dymin`: the bounds' south edge, in microns.
    #[getter]
    fn dymin(&self) -> f64 {
        self.bounds().0 .1
    }

    /// gdsfactory's `dymax`: the bounds' north edge, in microns.
    #[getter]
    fn dymax(&self) -> f64 {
        self.bounds().1 .1
    }

    /// gdsfactory's `dxsize`: the bounds' width, in microns.
    #[getter]
    fn dxsize(&self) -> f64 {
        self.xsize()
    }

    /// gdsfactory's `dysize`: the bounds' height, in microns.
    #[getter]
    fn dysize(&self) -> f64 {
        self.ysize()
    }

    #[getter]
    fn ysize(&self) -> f64 {
        let ((_, ymin), (_, ymax)) = self.bounds();
        ymax - ymin
    }

    /// The centre of its bounds, `(x, y)` in microns.
    #[getter]
    fn center(&self) -> (f64, f64) {
        let ((xmin, ymin), (xmax, ymax)) = self.bounds();
        ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)
    }

    /// gdsfactory's `Component.dx`/`dy`/`dcenter`: the bounds' centre.
    #[getter]
    fn dx(&self) -> f64 {
        self.center().0
    }

    #[getter]
    fn dy(&self) -> f64 {
        self.center().1
    }

    #[getter]
    fn dcenter(&self) -> (f64, f64) {
        self.center()
    }

    /// gdsfactory's `Component.bbox_np`: `[[xmin, ymin], [xmax, ymax]]` as a
    /// numpy array.
    fn bbox_np<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let ((xmin, ymin), (xmax, ymax)) = self.bounds();
        Array2::from_shape_vec((2, 2), vec![xmin, ymin, xmax, ymax])
            .expect("2x2")
            .into_pyarray(py)
    }

    #[getter]
    fn x(&self) -> f64 {
        self.center().0
    }

    #[getter]
    fn y(&self) -> f64 {
        self.center().1
    }

    /// Each port's cross-section reference, as its kind-tagged dict. Set by `extrude`/`add_port`.
    fn port_cross_sections(&self) -> Vec<ReferenceOutput> {
        self.inner
            .ports()
            .iter()
            .map(|port| {
                ReferenceOutput::new(
                    &port.cross_section.descriptor(),
                    ParameterReferenceKind::CrossSection,
                )
            })
            .collect()
    }

    /// A rectangle between two corners, in microns.
    fn add_rectangle(
        &mut self,
        layer: ComponentLayer,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    ) -> PyResult<()> {
        let layer = layer.resolve(self)?;
        self.require_editable()?;
        let Layer(layer, datatype) = layer;
        let from = dbu_point(self.inner.units(), "rectangle corner", (x0, y0))?;
        let to = dbu_point(self.inner.units(), "rectangle corner", (x1, y1))?;
        self.inner.add_rectangle((layer, datatype), from, to);
        Ok(())
    }

    /// A closed polygon through `points`, in microns (in
    /// gdsfactory's `(points, layer)` order).
    ///
    fn add_polygon(
        &mut self,
        points: PyArrayLike2<'_, f64, AllowTypeChange>,
        layer: ComponentLayer,
    ) -> PyResult<()> {
        let layer = layer.resolve(self)?;
        self.require_editable()?;
        let Layer(layer, datatype) = layer;
        let check_outline = |points: &[[i32; 2]]| -> PyResult<()> {
            if let Some(problem) = polygon_outline_error(points) {
                return Err(PyValueError::new_err(format!(
                    "add_polygon on layer ({layer}, {datatype}): {problem}"
                )));
            }
            Ok(())
        };
        // Off-grid points are kept exact too, so a parent that places this
        // component off grid rounds them once, in its frame (issue #29).
        if points.as_array().ncols() == 2 {
            let array = points.as_array();
            let mut exact = Vec::with_capacity(array.nrows());
            let mut rounded = Vec::with_capacity(array.nrows());
            for point in array.outer_iter() {
                let (x, y) = (point[0], point[1]);
                rounded.push(dbu_point(self.inner.units(), "polygon point", (x, y))?);
                exact.push(dbu_f(self.inner.units(), (x, y)));
            }
            check_outline(&rounded)?;
            self.inner.add_polygon_exact((layer, datatype), &exact);
            return Ok(());
        }
        let points = dbu_points(self.inner.units(), "polygon point", points)?;
        check_outline(&points)?;
        self.inner.add_polygon((layer, datatype), &points);
        Ok(())
    }

    /// A `width`-wide path through `points`, in microns.
    fn add_path(
        &mut self,
        layer: ComponentLayer,
        width: f64,
        points: PyArrayLike2<'_, f64, AllowTypeChange>,
    ) -> PyResult<()> {
        let layer = layer.resolve(self)?;
        self.require_editable()?;
        let Layer(layer, datatype) = layer;
        let width = dbu_of(self.inner.units(), "path width", width)?;
        let points = dbu_points(self.inner.units(), "path point", points)?;
        self.inner.add_path((layer, datatype), width, &points);
        Ok(())
    }

    /// A text label at `(x, y)` microns on `layer`, a `(layer, datatype)` pair.
    /// A GDS text element at `(x, y)`, or at gdsfactory's keyword
    /// `position=(x, y)`, on `layer`.
    #[pyo3(signature = (layer, x = None, y = None, text = None, *, position = None))]
    fn add_label(
        &mut self,
        layer: ComponentLayer,
        x: Option<f64>,
        y: Option<f64>,
        text: Option<String>,
        position: Option<UmPoint>,
    ) -> PyResult<()> {
        let layer = layer.resolve(self)?;
        self.require_editable()?;
        let Layer(layer, datatype) = layer;
        let UmPoint(x, y) = position.unwrap_or(UmPoint(x.unwrap_or(0.0), y.unwrap_or(0.0)));
        let origin = dbu_point(self.inner.units(), "label position", (x, y))?;
        self.inner
            .add_label((layer, datatype), origin, &text.unwrap_or_default());
        Ok(())
    }

    /// Declare a pin: a named group of this component's own ports that are one
    /// connection point.
    ///
    fn add_pin(&mut self, name: String, ports: Vec<String>) -> PyResult<()> {
        self.require_editable()?;
        self.inner.add_pin(name, &ports).map_err(component_error)
    }

    /// gdsfactory's `Component.create_pin`: register `name` as the group of
    /// `ports` and return the `Pin`.
    #[pyo3(signature = (name, ports, pin_type = None))]
    fn create_pin(
        slf: Bound<'_, Self>,
        name: String,
        ports: &Bound<'_, PyAny>,
        pin_type: Option<String>,
    ) -> PyResult<Pin> {
        slf.borrow().require_editable()?;
        let mut names = Vec::new();
        let mut values = Vec::new();
        {
            let mut this = slf.borrow_mut();
            for port in ports.try_iter()? {
                let port = port?;
                let port_name: String = port.getattr("name")?.extract()?;
                if let Some(value) = this.inner.port(&port_name) {
                    values.push(value.clone());
                }
                names.push(port_name);
            }
            this.inner
                .add_pin(name.clone(), &names)
                .map_err(component_error)?;
        }
        Ok(Pin {
            name,
            ports: values,
            pin_type,
            owner: Some(PortsOwner::Interface(slf.unbind())),
        })
    }

    /// A port, as gdsfactory's `Component.add_port`: at `center`, facing
    /// `orientation`, on `cross_section` (or a built-in `layer` + `width`
    /// profile); or a copy of `port`, where a given `center`, `orientation`,
    /// `cross_section`, `layer` or `width` overrides the copied value. Returns
    /// the added `Port`.
    ///
    /// The port's `domain` (`"optical"`, `"electrical"` or `"unspecified"`)
    /// defaults to its cross-section's, or the copied port's when the
    /// cross-section is the copied one; `port_type` (gdsfactory's) and then
    /// `domain` override it, and `info` is free-form metadata outside the
    /// content address.
    ///
    /// gdsfactory9's `keep_mirror` is carried, and `mirror` is gdsfactory10's own
    /// extension for the case gdsfactory writes as an assignment to
    /// `port.mirror`: a gdsfactory10 port is a read-only view, so its
    /// owner sets the bit.
    ///
    #[pyo3(signature = (name = None, x = None, y = None, angle = None, cross_section = None, *, port = None, center = None, width = None, orientation = None, layer = None, port_type = None, keep_mirror = None, mirror = None, domain = None, info = None))]
    #[allow(clippy::too_many_arguments)]
    fn add_port(
        slf: Bound<'_, Self>,
        name: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
        angle: Option<f64>,
        cross_section: Option<Bound<'_, PyAny>>,
        port: Option<PyRef<PortView>>,
        center: Option<Bound<'_, pyo3::PyAny>>,
        width: Option<f64>,
        orientation: Option<f64>,
        layer: Option<ComponentLayer>,
        port_type: Option<String>,
        keep_mirror: Option<bool>,
        mirror: Option<bool>,
        domain: Option<String>,
        info: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PortView>> {
        slf.borrow().require_editable()?;
        let units = slf.borrow().inner.units();
        let layer = layer.map(|l| l.resolve(&slf.borrow())).transpose()?;
        if let Some(ref view) = port {
            same_grid(units, view.units)?;
        }
        if let Some(xs) = cross_section
            .as_ref()
            .and_then(|v| v.extract::<PyRef<CrossSection>>().ok())
        {
            same_grid(units, xs.units)?;
        }
        let domain = domain.as_deref().map(domain_from_py).transpose()?;
        let info = info.as_ref().map(port_info_from_py).transpose()?;
        let copied = port.as_ref().map(|port| &port.inner);
        let had_center = center.is_some();
        let (x, y) = match center {
            Some(center) => {
                // A `(x, y)` pair or any object with `.x`/`.y` (a `DPoint`).
                let (cx, cy): (f64, f64) = match center.extract::<UmPoint>() {
                    Ok(UmPoint(x, y)) => (x, y),
                    Err(_) => (
                        center.getattr("x")?.extract()?,
                        center.getattr("y")?.extract()?,
                    ),
                };
                (Some(cx), Some(cy))
            }
            None => (x, y),
        };
        let angle = orientation.or(angle);
        let name = name
            .or_else(|| copied.map(|port| port.name.clone()))
            .ok_or_else(|| PyTypeError::new_err("add_port: give name, or port="))?;
        let added_name = name.clone();
        // When the port came from a reference of *this* component, the new
        // interface port and that child's port are one net.
        let origin = port
            .as_ref()
            .and_then(|view| view.origin.as_ref())
            .and_then(|origin| match origin {
                PortOrigin::Instance {
                    component,
                    reference,
                    port,
                } => Some((*component, *reference, port.clone())),
                PortOrigin::Interface { .. } => None,
            });
        // A port copied from another component's reference names nothing here.
        let same = origin
            .as_ref()
            .is_some_and(|(component, _, _)| *component == slf.as_ptr() as usize);
        let missing = |what: &str| match what {
            // gdsfactory10's older positional contract keeps its `TypeError`.
            "orientation" => {
                PyTypeError::new_err(format!("add_port({name:?}): give orientation, or port="))
            }
            "center" => PyValueError::new_err("Must specify center"),
            "layer with width" => PyValueError::new_err("Must specify layer or cross_section"),
            "cross_section (or layer and width)" => {
                PyValueError::new_err("Must specify width or cross_section")
            }
            other => PyValueError::new_err(format!("Must specify {other}")),
        };
        let exact = match (x, y, copied) {
            (Some(x), Some(y), _) => dbu_f(units, (x, y)),
            (_, _, Some(port)) => port.exact_position(),
            _ => return Err(missing("center")),
        };
        let angle = match (angle, copied) {
            (Some(angle), _) => angle,
            (None, Some(port)) => port.angle,
            // A `center=` placement defaults its orientation; the `x, y`
            // positional form still needs one (gdsfactory10's older contract).
            (None, None) if had_center => 0.0,
            (None, None) => return Err(missing("orientation")),
        };
        let reference = match (cross_section.as_ref(), width, layer, copied) {
            (Some(value), _, _, _) => physical_cross_section(slf.py(), value, units)?,
            (None, width, layer, Some(port)) => {
                edit_aperture(units, &port.cross_section, width, layer)?
            }
            (None, Some(width), Some(Layer(l, d)), None) => {
                physical_rectangle(l, d, width_dbu(units, width)?)?
            }
            (None, Some(_), None, None) => return Err(missing("layer with width")),
            (None, None, _, None) => return Err(missing("cross_section (or layer and width)")),
        };
        // The domain follows the cross-section, or the copied port when it
        // keeps the copied cross-section; `port_type`, then `domain`, override
        // it.
        // A `CrossSection` object carries its domain even when it has no
        // reference to look it up by.
        let declared = cross_section
            .as_ref()
            .and_then(|value| value.extract::<PyRef<CrossSection>>().ok())
            .map(|cross_section| cross_section.inner.domain);
        let (inherited, inherited_info) = match copied {
            Some(port) if port.cross_section == reference => (port.domain, port.info.clone()),
            Some(port) => {
                // Re-adding a copied port on a different cross-section takes
                // the new cross-section's domain; drop any legacy `port_type`
                // from the old port so it does not shadow the new domain.
                let mut info = port.info.clone();
                info.remove(gdsf_sdk::gdsf_types::model::PORT_TYPE_INFO_KEY);
                (
                    declared.unwrap_or_else(|| cross_section_domain(&reference)),
                    info,
                )
            }
            None => (
                declared.unwrap_or_else(|| cross_section_domain(&reference)),
                Info::new(),
            ),
        };
        let (domain, info) = port_attributes(
            inherited,
            info.unwrap_or(inherited_info),
            port_type.clone(),
            domain,
        )?;
        let mut this = slf.borrow_mut();
        // An off-grid position stays exact, and makes the component off grid
        // (issue #29); an on-grid one snaps, as before.
        dbu_point(
            units,
            "port position",
            (um_f(units, exact[0]), um_f(units, exact[1])),
        )?;
        this.inner
            .add_port_exact(added_name.clone(), exact, angle, reference.clone());
        // gdsfactory warns on a port type outside the known set.
        if let Some(value) = port_type.as_deref() {
            let known = ["optical", "electrical", "placement"];
            if !known.contains(&value) {
                // Two frames up: past the Python `add_port` that normalizes the
                // cross-section spec in front of this.
                //
                let warnings = slf.py().import("warnings")?;
                let kwargs = pyo3::types::PyDict::new(slf.py());
                kwargs.set_item("stacklevel", 2)?;
                warnings.call_method(
                    "warn",
                    (format!("Port type {value} not in {known:?}"),),
                    Some(&kwargs),
                )?;
            }
        }
        this.inner.set_port_domain(&added_name, domain);
        this.inner.set_port_info(&added_name, info);
        // gdsfactory's `keep_mirror` keeps the copied port's bit; `mirror` is
        // gdsfactory10's explicit form.
        let wanted_mirror = match mirror {
            Some(value) => value,
            None if keep_mirror == Some(true) => copied.map(|port| port.mirror).unwrap_or(false),
            None => false,
        };
        this.inner.set_port_mirror(&added_name, wanted_mirror);
        if let (true, Some((_, reference, port_name))) = (same, origin) {
            let id = gdsf_sdk::InstanceId::from_index(reference);
            // The promoted port is one net with a port of the reference it was
            // copied from, recorded under that port's name. On an **array**
            // reference the name is the element (`o1_1_1`) — the index *is*
            // the port — so the netlist keeps one entry per element instead of
            // collapsing the elements onto one instance port. An element view
            // (`ports[name, ia, ib]`) or an `add_ports=True` port carries its
            // element in its origin; gdsfactory's `array()` instead names the
            // promoted port after the element it translated a child port to,
            // so the promoted name is the element there. A plain reference
            // keeps the child's name, which is what `get_netlist` reports for
            // a promoted port.
            //
            let array = this.inner.instance_array(id).ok().map(
                |(columns, rows, column_pitch, row_pitch)| gdsf_sdk::gdsf_types::Array {
                    columns,
                    rows,
                    column_pitch,
                    row_pitch,
                },
            );
            let recorded = match array {
                Some(array) if !array.is_single() && array.element_port(&port_name).is_none() => {
                    match array.element_port(&added_name) {
                        Some(_) => added_name.clone(),
                        None => port_name,
                    }
                }
                _ => port_name,
            };
            this.inner.record_interface_link(&added_name, id, &recorded);
        }
        let stored = this
            .inner
            .ports()
            .iter()
            .find(|port| port.name == added_name)
            .cloned();
        drop(this);
        let inner = stored.unwrap_or(gdsf_sdk::Port {
            name: added_name.clone(),
            position: [0, 0],
            exact: Some(exact),
            angle,
            cross_section: reference,
            domain: Default::default(),
            info: Default::default(),
            mirror: false,
        });
        let component_ptr = slf.as_ptr() as usize;
        Py::new(
            slf.py(),
            PortView {
                units,
                inner,
                origin: Some(PortOrigin::Interface {
                    component: component_ptr,
                    port: added_name,
                }),
            },
        )
    }

    /// Set a port's `port_type` (`"optical"`, `"electrical"`, …), as gdsfactory's
    /// `Component.set_port_type`: through its domain and `info`.
    fn set_port_type(&mut self, name: &str, port_type: &str) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_port_type(name, port_type);
        Ok(())
    }

    /// Set a port's physical domain (`"optical"`, `"electrical"` or
    /// `"unspecified"`).
    fn set_port_domain(&mut self, name: &str, domain: &str) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_port_domain(name, domain_from_py(domain)?);
        Ok(())
    }

    /// Replace a port's `info` metadata.
    fn set_port_info(&mut self, name: &str, info: &Bound<'_, PyAny>) -> PyResult<()> {
        self.require_editable()?;
        self.inner.set_port_info(name, port_info_from_py(info)?);
        Ok(())
    }

    /// Whether this component is off grid (issue #29), derived:
    /// it places a reference off grid, or one of its ports is off grid.
    ///
    #[getter]
    fn off_grid(&self) -> bool {
        self.inner.is_off_grid()
    }

    /// Whether this component places a reference off grid (issue #29): the references `flatten_to_grid` bakes when it is staged.
    /// An off-grid port alone does not count.
    ///
    #[getter]
    fn has_off_grid_placements(&self) -> bool {
        self.inner.has_off_grid_placements()
    }

    /// Whether this component places a reference off grid **without** meaning
    /// to (issue #29): a plain `add_ref` off the quarter
    /// turns, which the cell bakes when it returns. A reference placed by
    /// `add_ref_off_grid` or a `connect` to an exact port does not count.
    ///
    #[getter]
    fn has_settled_off_grid_placements(&self) -> bool {
        self.inner.has_settled_off_grid_placements()
    }

    /// gdsfactory's `add_ports(ports, prefix="", suffix="")`: a copy of each
    /// port (from a `Ports` or any iterable of `Port`s), renamed
    /// `prefix + name + suffix`.
    #[pyo3(signature = (ports, prefix = "", suffix = ""))]
    fn add_ports(
        slf: Bound<'_, Self>,
        ports: &Bound<'_, PyAny>,
        prefix: &str,
        suffix: &str,
    ) -> PyResult<()> {
        slf.borrow().require_editable()?;
        let mut copies = Vec::new();
        let mut origins = Vec::new();
        for port in ports.try_iter()? {
            let item = port?;
            let bound = item.cast::<PortView>()?;
            let view = bound.get();
            copies.push(view.inner.clone());
            origins.push(view.origin.as_ref().and_then(|origin| match origin {
                PortOrigin::Instance {
                    component,
                    reference,
                    port,
                } => Some((*component, *reference, port.clone())),
                PortOrigin::Interface { .. } => None,
            }));
        }
        let mut this = slf.borrow_mut();
        this.inner.add_ports(&copies, prefix, suffix);
        for (copy, origin) in copies.iter().zip(&origins) {
            if let Some((component, reference, port_name)) = origin {
                if *component != slf.as_ptr() as usize {
                    continue;
                }
                let name = format!("{prefix}{}{suffix}", copy.name);
                this.inner.record_interface_link(
                    &name,
                    gdsf_sdk::InstanceId::from_index(*reference),
                    port_name,
                );
            }
        }
        Ok(())
    }

    /// gdsfactory10's bus ports: a copy of each port (from a `Ports`
    /// or any iterable of `Port`s), named `name[0]` … `name[N-1]` in the order
    /// given, and the bus pin `name[N-1:0]` over them, so a schematic wires them
    /// as one bus. Returns the new port names.
    fn add_bus_ports(
        slf: Bound<'_, Self>,
        name: &str,
        ports: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        slf.borrow().require_editable()?;
        let mut copies = Vec::new();
        let mut origins = Vec::new();
        for port in ports.try_iter()? {
            let item = port?;
            let bound = item.cast::<PortView>()?;
            let view = bound.get();
            copies.push(view.inner.clone());
            origins.push(view.origin.as_ref().and_then(|origin| match origin {
                PortOrigin::Instance {
                    component,
                    reference,
                    port,
                } => Some((*component, *reference, port.clone())),
                PortOrigin::Interface { .. } => None,
            }));
        }
        let mut this = slf.borrow_mut();
        let names = this
            .inner
            .add_bus_ports(name, &copies)
            .map_err(component_error)?;
        // A copy of a reference's port stays linked to it, as `add_ports` does.
        for (wire, origin) in names.iter().zip(&origins) {
            if let Some((component, reference, port_name)) = origin {
                if *component != slf.as_ptr() as usize {
                    continue;
                }
                this.inner.record_interface_link(
                    wire,
                    gdsf_sdk::InstanceId::from_index(*reference),
                    port_name,
                );
            }
        }
        Ok(names)
    }

    /// Records that two ports of this component were joined by a route
    /// (without moving either instance). Each end may be a placed reference's
    /// port or an interface port of this component; bare coordinate tuples or
    /// ports belonging to other components are ignored and return `False`.
    fn record_route_connect(
        slf: Bound<'_, Self>,
        port1: &Bound<'_, PyAny>,
        port2: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        slf.borrow().require_editable()?;
        let component_ptr = slf.as_ptr() as usize;
        let resolve = |value: &Bound<'_, PyAny>| -> Option<gdsf_sdk::Remote> {
            let view = value.cast::<PortView>().ok()?;
            match view.get().origin.as_ref()? {
                PortOrigin::Instance {
                    component,
                    reference,
                    port,
                } if *component == component_ptr => Some(gdsf_sdk::Remote::Instance(
                    gdsf_sdk::InstanceId::from_index(*reference),
                    port.clone(),
                )),
                PortOrigin::Interface { component, port } if *component == component_ptr => {
                    Some(gdsf_sdk::Remote::Interface(port.clone()))
                }
                _ => None,
            }
        };
        let (Some(first), Some(second)) = (resolve(port1), resolve(port2)) else {
            return Ok(false);
        };
        if first == second {
            return Ok(false);
        }
        slf.borrow_mut().inner.record_route_connect(first, second);
        Ok(true)
    }

    /// gdsfactory's `component.ports.clear()`: removes every port.
    fn clear_ports(&mut self) -> PyResult<()> {
        self.require_editable()?;
        self.inner.clear_ports();
        Ok(())
    }

    /// Places `child` with its origin at `(x, y)` microns (the origin by
    /// default) and returns the placed reference, to read and move. With
    /// `columns`/`rows` beyond one it is an array reference repeated at
    /// `column_pitch`/`row_pitch` microns. Pass `name` to
    /// name the instance, as gdsfactory's `add_ref` does.
    ///
    #[pyo3(signature = (child, x = None, y = None, angle = 0.0, reflection = false, mag = 1.0, columns = 1, rows = 1, column_pitch = 0.0, row_pitch = 0.0, name = None))]
    #[allow(clippy::too_many_arguments)]
    fn add_ref(
        slf: &Bound<'_, Self>,
        child: PyRef<Component>,
        x: Option<Bound<'_, PyAny>>,
        y: Option<f64>,
        angle: f64,
        reflection: bool,
        mag: f64,
        columns: i64,
        rows: i64,
        column_pitch: f64,
        row_pitch: f64,
        name: Option<String>,
    ) -> PyResult<Instance> {
        slf.borrow().require_editable()?;
        let units = slf.borrow().inner.units();
        same_grid(units, child.inner.units())?;
        // gdsfactory9's `add_ref(component, name)` puts the name second; gdsfactory10's
        // own positional form is `add_ref(component, x, y)`. A leading string
        // is the name.
        let (x, name) = match x {
            Some(value) if value.is_instance_of::<pyo3::types::PyString>() => {
                (0.0, Some(value.extract::<String>()?))
            }
            Some(value) => (value.extract::<f64>()?, name),
            None => (0.0, name),
        };
        let y = y.unwrap_or(0.0);
        let columns = i16::try_from(columns)
            .map_err(|_| PyValueError::new_err("columns must fit a GDS array (at most 32767)"))?;
        let rows = i16::try_from(rows)
            .map_err(|_| PyValueError::new_err("rows must fit a GDS array (at most 32767)"))?;
        let column_pitch = f64::from(dbu_of(units, "column_pitch", column_pitch)?);
        let row_pitch = f64::from(dbu_of(units, "row_pitch", row_pitch)?);
        if rows > 1 && row_pitch == 0.0 {
            return Err(PyValueError::new_err(format!(
                "rows = {rows} > 1 require row_pitch > 0"
            )));
        }
        if columns > 1 && column_pitch == 0.0 {
            return Err(PyValueError::new_err(format!(
                "columns = {columns} > 1 require column_pitch > 0"
            )));
        }
        // A reference to an anonymous child (a hand-built component, or one an
        // implementation built by calling a sibling's plain function) has no
        // factory, so the netlist can only remember it by content address and a
        // consumer cannot rebuild it. Warn at
        // every placement, however deep in the hierarchy.
        //
        if child.inner.key() == 0 && child.inner.import_identity().is_none() {
            views::divergence(
                slf.py(),
                &format!(
                    "placing an anonymous component {:?}: it has no factory reference, so a \
                     netlist can only record its content address and consumers cannot rebuild \
                     it; build it through a @cell factory (e.g. gf.get_cell(name)(...)) or \
                     place a factory-built child",
                    child.inner.factory_name()
                ),
                1,
            )?;
        }
        let mut parent = slf.borrow_mut();
        // A single reference is settled by the kind of transform (issue #29): a Manhattan one is snapped to the grid, as
        // gdsfactory snaps an instance, and an all-angle one places exactly,
        // so no caller has to choose. An array is a GDS AREF, whose origin is
        // on the grid.
        let id = if columns <= 1 && rows <= 1 {
            let placement = gdsf_sdk::Placement {
                angle,
                mirror: reflection,
                mag,
                origin: dbu_f(units, (x, y)),
            }
            .settled();
            parent.inner.add_ref_placed(&child.inner, placement)
        } else {
            let origin = dbu_point(units, "reference origin", (x, y))?;
            parent.inner.add_ref_array(
                &child.inner,
                origin,
                angle,
                reflection,
                mag,
                columns,
                rows,
                column_pitch,
                row_pitch,
            )
        };
        if let Some(name) = name.as_deref() {
            parent
                .inner
                .set_instance_name(id, Some(name))
                .map_err(component_error)?;
        }
        Ok(Instance {
            parent: slf.clone().unbind(),
            id: id.index(),
        })
    }

    /// Places `child` at an **exact** transform (issue #29),
    /// never snapped, even when it is Manhattan. `add_ref` already keeps an
    /// all-angle transform exact and `connect` keeps a reference joined to an
    /// exact port exact; this is for a Manhattan reference placed by
    /// coordinates at an off-grid point, such as a straight that continues
    /// an all-angle route.
    ///
    #[pyo3(signature = (child, x = 0.0, y = 0.0, angle = 0.0, reflection = false, mag = 1.0))]
    fn add_ref_off_grid(
        slf: &Bound<'_, Self>,
        child: PyRef<Component>,
        x: f64,
        y: f64,
        angle: f64,
        reflection: bool,
        mag: f64,
    ) -> PyResult<Instance> {
        slf.borrow().require_editable()?;
        let units = slf.borrow().inner.units();
        same_grid(units, child.inner.units())?;
        let placement = gdsf_sdk::Placement {
            angle,
            mirror: reflection,
            mag,
            origin: dbu_f(units, (x, y)),
        }
        .cleaned();
        let mut parent = slf.borrow_mut();
        let id = parent.inner.add_ref_exact(&child.inner, placement);
        Ok(Instance {
            parent: slf.clone().unbind(),
            id: id.index(),
        })
    }

    /// `component << child`: gdsfactory's shorthand for `add_ref(child)`.
    fn __lshift__(slf: &Bound<'_, Self>, child: PyRef<Component>) -> PyResult<Instance> {
        Component::add_ref(
            slf, child, None, None, 0.0, false, 1.0, 1, 1, 0.0, 0.0, None,
        )
    }

    /// The placed references, keyed by name — gdsfactory's `component.insts`. An unnamed reference is keyed by its derived name.
    ///
    #[getter]
    fn insts(slf: &Bound<'_, Self>) -> PyResult<Instances> {
        let keyed: Vec<(String, usize)> = slf
            .borrow()
            .inner
            .instances()
            .into_iter()
            .map(|(name, id)| (name, id.index()))
            .collect();
        Ok(Instances {
            parent: slf.clone().unbind(),
            keyed,
        })
    }

    /// The reference named `name`, or `None`.
    ///
    fn instance(slf: &Bound<'_, Self>, name: &str) -> PyResult<Option<Instance>> {
        let id = slf.borrow().inner.instance(name).map(|id| id.index());
        Ok(id.map(|id| Instance {
            parent: slf.clone().unbind(),
            id,
        }))
    }
}

/// One step into an `info` value: a map key or a list index.
#[derive(Clone)]
enum PathSeg {
    Key(String),
    Index(usize),
}

fn path_seg(key: &Bound<'_, PyAny>) -> PyResult<PathSeg> {
    if let Ok(string) = key.cast::<pyo3::types::PyString>() {
        return Ok(PathSeg::Key(string.to_string_lossy().into_owned()));
    }
    if let Ok(index) = key.extract::<usize>() {
        return Ok(PathSeg::Index(index));
    }
    Err(PyTypeError::new_err(
        "info: a key must be a string or an integer index",
    ))
}

fn index_value<'a>(value: &'a InfoValue, seg: &PathSeg) -> PyResult<&'a InfoValue> {
    match (value, seg) {
        (InfoValue::Map(map), PathSeg::Key(key)) => {
            map.get(key).ok_or_else(|| PyKeyError::new_err(key.clone()))
        }
        (InfoValue::List(list), PathSeg::Index(index)) => list
            .get(*index)
            .ok_or_else(|| PyIndexError::new_err(*index)),
        (InfoValue::List(_), PathSeg::Key(_)) => Err(PyTypeError::new_err(
            "info: a list is indexed by an integer",
        )),
        (InfoValue::Map(_), PathSeg::Index(_)) => {
            Err(PyTypeError::new_err("info: a map is indexed by a string"))
        }
        _ => Err(PyTypeError::new_err("info: value is not a mapping or list")),
    }
}

fn index_value_mut<'a>(value: &'a mut InfoValue, seg: &PathSeg) -> PyResult<&'a mut InfoValue> {
    match (value, seg) {
        (InfoValue::Map(map), PathSeg::Key(key)) => map
            .get_mut(key)
            .ok_or_else(|| PyKeyError::new_err(key.clone())),
        (InfoValue::List(list), PathSeg::Index(index)) => list
            .get_mut(*index)
            .ok_or_else(|| PyIndexError::new_err(*index)),
        (InfoValue::List(_), PathSeg::Key(_)) => Err(PyTypeError::new_err(
            "info: a list is indexed by an integer",
        )),
        (InfoValue::Map(_), PathSeg::Index(_)) => {
            Err(PyTypeError::new_err("info: a map is indexed by a string"))
        }
        _ => Err(PyTypeError::new_err("info: value is not a mapping or list")),
    }
}

/// Follows `path` from an `info` value (a map at the root).
fn info_navigate<'a>(root: &'a InfoValue, path: &[PathSeg]) -> PyResult<&'a InfoValue> {
    let mut current = root;
    for seg in path {
        current = index_value(current, seg)?;
    }
    Ok(current)
}

/// Follows `path` mutably: the first segment names a root key.
fn info_navigate_mut<'a>(info: &'a mut Info, path: &[PathSeg]) -> PyResult<&'a mut InfoValue> {
    let Some((PathSeg::Key(first), rest)) = path.split_first() else {
        return Err(PyRuntimeError::new_err("info: an empty path"));
    };
    let mut current = info
        .get_mut(first)
        .ok_or_else(|| PyKeyError::new_err(first.clone()))?;
    for seg in rest {
        current = index_value_mut(current, seg)?;
    }
    Ok(current)
}

/// Resolve constructor arguments together. A later domain change invalidates
/// an inherited type, but not a label supplied alongside the new domain.
fn port_attributes(
    inherited: PortDomain,
    mut info: Info,
    port_type: Option<String>,
    domain: Option<PortDomain>,
) -> PyResult<(PortDomain, Info)> {
    use gdsf_sdk::gdsf_types::model::PORT_TYPE_INFO_KEY;

    if let (Some(explicit), Some(canonical)) =
        (domain, port_type.as_deref().and_then(PortDomain::parse))
    {
        if explicit != canonical {
            return Err(PyValueError::new_err(
                "port_type contradicts explicit domain",
            ));
        }
    }
    let domain = domain
        .or_else(|| port_type.as_deref().and_then(PortDomain::from_port_type))
        .unwrap_or(inherited);
    match port_type {
        Some(label) if PortDomain::parse(&label).is_none() => {
            info.insert(PORT_TYPE_INFO_KEY.to_owned(), InfoValue::String(label));
        }
        None if domain == inherited => {}
        // A domain name is shorthand for the domain, not a legacy label.
        _ => {
            info.remove(PORT_TYPE_INFO_KEY);
        }
    }
    Ok((domain, info))
}

/// A domain name as a `PortDomain`.
fn domain_from_py(value: &str) -> PyResult<gdsf_sdk::gdsf_types::PortDomain> {
    gdsf_sdk::gdsf_types::PortDomain::parse(value).ok_or_else(|| {
        PyValueError::new_err(format!(
            "domain must be 'optical', 'electrical' or 'unspecified', not {value:?}"
        ))
    })
}

/// Derives a cross-section's `PortDomain` from one or more gdsfactory
/// `port_type` strings. When every entry maps to the same
/// domain, returns it; otherwise warns and falls back to `Unspecified`.
fn domain_from_port_types(
    py: Python<'_>,
    values: &[String],
    stacklevel: i32,
) -> PyResult<gdsf_sdk::gdsf_types::PortDomain> {
    use gdsf_sdk::gdsf_types::PortDomain;
    let mut resolved: Option<PortDomain> = None;
    let mut mixed = values.is_empty();
    for value in values {
        match PortDomain::from_port_type(value) {
            Some(domain) => match resolved {
                None => resolved = Some(domain),
                Some(prev) if prev == domain => {}
                Some(_) => {
                    mixed = true;
                    break;
                }
            },
            None => {
                mixed = true;
                break;
            }
        }
    }
    if !mixed {
        if let Some(domain) = resolved {
            return Ok(domain);
        }
    }
    let message = std::ffi::CString::new(format!(
        "CrossSection port_types={values:?} do not map to a single domain; defaulting to domain='unspecified'"
    ))?;
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyUserWarning>().into_any(),
        &message,
        stacklevel,
    )?;
    Ok(PortDomain::Unspecified)
}

/// A port's `info=`: a string-keyed mapping.
fn port_info_from_py(value: &Bound<'_, PyAny>) -> PyResult<Info> {
    match info_from_py(value)? {
        InfoValue::Map(map) => Ok(map),
        InfoValue::Null => Ok(Info::new()),
        _ => Err(PyTypeError::new_err("port info must be a dict")),
    }
}

/// The domain a cross-section reference declares: unspecified for a built-in
/// or one this process cannot resolve.
fn cross_section_domain(profile: &Profile) -> gdsf_sdk::gdsf_types::PortDomain {
    profile.value().domain
}

/// An `InfoValue` as Python: null, bool, number, string, list or dict.
fn info_to_py(py: Python<'_>, value: &InfoValue) -> PyResult<Py<PyAny>> {
    match value {
        InfoValue::Null => Ok(py.None()),
        InfoValue::Bool(value) => (*value).into_py_any(py),
        InfoValue::Int(value) => (*value).into_py_any(py),
        InfoValue::Float(value) => (*value).into_py_any(py),
        InfoValue::String(value) => value.as_str().into_py_any(py),
        InfoValue::List(items) => {
            let list = pyo3::types::PyList::empty(py);
            for item in items {
                list.append(info_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        InfoValue::Map(map) => {
            let dict = pyo3::types::PyDict::new(py);
            for (key, item) in map {
                dict.set_item(key, info_to_py(py, item)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Python as an `InfoValue`; anything outside the model is refused, not
/// coerced.
fn info_from_py(value: &Bound<'_, PyAny>) -> PyResult<InfoValue> {
    if value.is_none() {
        return Ok(InfoValue::Null);
    }
    if let Ok(boolean) = value.cast::<pyo3::types::PyBool>() {
        return Ok(InfoValue::Bool(boolean.is_true()));
    }
    if let Ok(integer) = value.extract::<i64>() {
        return Ok(InfoValue::Int(integer));
    }
    if let Ok(float) = value.extract::<f64>() {
        return InfoValue::canonical_float(float)
            .ok_or_else(|| PyValueError::new_err("info: a float must be finite"));
    }
    if let Ok(string) = value.cast::<pyo3::types::PyString>() {
        return Ok(InfoValue::String(string.to_string_lossy().into_owned()));
    }
    if let Ok(list) = value.cast::<pyo3::types::PyList>() {
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(info_from_py(&item)?);
        }
        return Ok(InfoValue::List(items));
    }
    if let Ok(tuple) = value.cast::<pyo3::types::PyTuple>() {
        let mut items = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            items.push(info_from_py(&item)?);
        }
        return Ok(InfoValue::List(items));
    }
    if let Ok(dict) = value.cast::<pyo3::types::PyDict>() {
        let mut map = std::collections::BTreeMap::new();
        for (key, item) in dict.iter() {
            let key = key
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err("info: keys must be strings"))?;
            map.insert(key, info_from_py(&item)?);
        }
        return Ok(InfoValue::Map(map));
    }
    if let Ok(view) = value.cast::<InfoView>() {
        let view = view.borrow();
        let py = value.py();
        let component = view.parent.bind(py).try_borrow()?;
        let root = InfoValue::Map(component.inner.info().clone());
        return Ok(info_navigate(&root, &view.path)?.clone());
    }
    Err(PyTypeError::new_err(format!(
        "info: a value must be null, a bool, a number, a string, a list or a dict, not {}",
        value.get_type().name()?
    )))
}

/// A live, dict-like view of a component's `info`. It holds
/// the component, so reads and writes go to it; nested maps and lists are
/// themselves live views.
///
#[pyclass(name = "Info")]
struct InfoView {
    parent: Py<Component>,
    path: Vec<PathSeg>,
}

impl InfoView {
    /// The value this view names, cloned.
    fn own_value(&self, py: Python<'_>) -> PyResult<InfoValue> {
        let component = self.parent.bind(py).try_borrow()?;
        let root = InfoValue::Map(component.inner.info().clone());
        Ok(info_navigate(&root, &self.path)?.clone())
    }

    fn entries(&self, py: Python<'_>) -> PyResult<Vec<(String, InfoValue)>> {
        Ok(match self.own_value(py)? {
            InfoValue::Map(map) => map.into_iter().collect(),
            InfoValue::List(list) => list
                .into_iter()
                .enumerate()
                .map(|(index, value)| (index.to_string(), value))
                .collect(),
            _ => return Err(PyTypeError::new_err("info: value is not a mapping or list")),
        })
    }
}

#[pymethods]
impl InfoView {
    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(match self.own_value(py)? {
            InfoValue::Map(map) => map.len(),
            InfoValue::List(list) => list.len(),
            _ => return Err(PyTypeError::new_err("info: value is not a mapping or list")),
        })
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let value = self.own_value(py)?;
        let seg = path_seg(key)?;
        Ok(index_value(&value, &seg).is_ok())
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let value = self.own_value(py)?;
        let seg = path_seg(key)?;
        match index_value(&value, &seg)? {
            // A **list** reads as a plain list, as gdsfactory's `info` is: a
            // proxy would not compare equal to one and `np.asarray` would make
            // it a 0-d object. A **map** stays a view, so a nested write
            // (`c.info["a"]["b"] = 1`) still reaches the model.
            InfoValue::List(_) => info_to_py(py, index_value(&value, &seg)?),
            InfoValue::Map(_) => {
                let mut path = self.path.clone();
                path.push(seg);
                Ok(Py::new(
                    py,
                    InfoView {
                        parent: self.parent.clone_ref(py),
                        path,
                    },
                )?
                .into_any())
            }
            other => info_to_py(py, other),
        }
    }

    fn __setitem__(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let value = info_from_py(value)?;
        let seg = path_seg(key)?;
        let mut component = self.parent.bind(py).try_borrow_mut()?;
        component.require_editable()?;
        if self.path.is_empty() {
            let PathSeg::Key(key) = seg else {
                return Err(PyTypeError::new_err("info: a map is indexed by a string"));
            };
            component.inner.info_mut().insert(key, value);
            return Ok(());
        }
        match info_navigate_mut(component.inner.info_mut(), &self.path)? {
            InfoValue::Map(map) => {
                let PathSeg::Key(key) = seg else {
                    return Err(PyTypeError::new_err("info: a map is indexed by a string"));
                };
                map.insert(key, value);
                Ok(())
            }
            InfoValue::List(list) => {
                let PathSeg::Index(index) = seg else {
                    return Err(PyTypeError::new_err(
                        "info: a list is indexed by an integer",
                    ));
                };
                let slot = list
                    .get_mut(index)
                    .ok_or_else(|| PyIndexError::new_err(index))?;
                *slot = value;
                Ok(())
            }
            _ => Err(PyTypeError::new_err("info: value is not a mapping or list")),
        }
    }

    fn __delitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let seg = path_seg(key)?;
        let mut component = self.parent.bind(py).try_borrow_mut()?;
        component.require_editable()?;
        if self.path.is_empty() {
            let PathSeg::Key(key) = seg else {
                return Err(PyTypeError::new_err("info: a map is indexed by a string"));
            };
            if component.inner.info_mut().remove(&key).is_none() {
                return Err(PyKeyError::new_err(key));
            }
            return Ok(());
        }
        match info_navigate_mut(component.inner.info_mut(), &self.path)? {
            InfoValue::Map(map) => {
                let PathSeg::Key(key) = seg else {
                    return Err(PyTypeError::new_err("info: a map is indexed by a string"));
                };
                if map.remove(&key).is_none() {
                    return Err(PyKeyError::new_err(key));
                }
                Ok(())
            }
            InfoValue::List(list) => {
                let PathSeg::Index(index) = seg else {
                    return Err(PyTypeError::new_err(
                        "info: a list is indexed by an integer",
                    ));
                };
                if index >= list.len() {
                    return Err(PyIndexError::new_err(index));
                }
                list.remove(index);
                Ok(())
            }
            _ => Err(PyTypeError::new_err("info: value is not a mapping or list")),
        }
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        Ok(self.entries(py)?.into_iter().map(|(key, _)| key).collect())
    }

    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        for (_, value) in self.entries(py)? {
            list.append(info_to_py(py, &value)?)?;
        }
        Ok(list.into_any().unbind())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        for (key, value) in self.entries(py)? {
            list.append((key, info_to_py(py, &value)?))?;
        }
        Ok(list.into_any().unbind())
    }

    fn get(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let value = self.own_value(py)?;
        let seg = path_seg(key)?;
        match index_value(&value, &seg) {
            Ok(found) => info_to_py(py, found),
            Err(_) => Ok(default.map_or_else(|| py.None(), |value| value.clone().unbind())),
        }
    }

    fn update(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut pairs = Vec::new();
        {
            let builtins = py.import("builtins")?;
            let dict = builtins.getattr("dict")?.call1((other,))?;
            let Ok(dict) = dict.cast::<pyo3::types::PyDict>() else {
                return Err(PyTypeError::new_err("info: update needs a mapping"));
            };
            for (key, value) in dict.iter() {
                pairs.push((key.extract::<String>()?, info_from_py(&value)?));
            }
        }
        let mut component = self.parent.bind(py).try_borrow_mut()?;
        component.require_editable()?;
        if self.path.is_empty() {
            let map = component.inner.info_mut();
            for (key, value) in pairs {
                map.insert(key, value);
            }
            return Ok(());
        }
        match info_navigate_mut(component.inner.info_mut(), &self.path)? {
            InfoValue::Map(map) => {
                for (key, value) in pairs {
                    map.insert(key, value);
                }
                Ok(())
            }
            _ => Err(PyTypeError::new_err("info: value is not a mapping")),
        }
    }

    fn copy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        info_to_py(py, &self.own_value(py)?)
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        let mut component = self.parent.bind(py).try_borrow_mut()?;
        component.require_editable()?;
        if self.path.is_empty() {
            component.inner.info_mut().clear();
            return Ok(());
        }
        match info_navigate_mut(component.inner.info_mut(), &self.path)? {
            InfoValue::Map(map) => map.clear(),
            InfoValue::List(list) => list.clear(),
            _ => return Err(PyTypeError::new_err("info: value is not a mapping or list")),
        }
        Ok(())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pyo3::types::PyList::new(py, self.keys(py)?)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.own_value(py)? == info_from_py(other)?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(info_to_py(py, &self.own_value(py)?)?
            .bind(py)
            .repr()?
            .to_string())
    }
}

/// A frozen, read-only mapping of a component's `settings`.
/// It holds the component; there is no `__setitem__`, so writing raises.
///
#[pyclass(name = "Settings")]
struct SettingsView {
    parent: Py<Component>,
}

#[pymethods]
impl SettingsView {
    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.parent.bind(py).try_borrow()?.settings.len())
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        Ok(self
            .parent
            .bind(py)
            .try_borrow()?
            .settings
            .get(key)
            .is_some())
    }

    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let value = component
            .settings
            .get(key)
            .ok_or_else(|| PyKeyError::new_err(key.to_owned()))?;
        ParamOutput::from(value).into_py_any(py)
    }

    /// gdsfactory's pydantic `Settings` supports attribute access
    /// (`settings.length`); a missing setting is an `AttributeError`, the way
    /// the model raises one.
    fn __getattr__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let value = component
            .settings
            .get(key)
            .ok_or_else(|| PyAttributeError::new_err(format!("no setting {key:?}")))?;
        ParamOutput::from(value).into_py_any(py)
    }

    /// gdsfactory's pydantic `Settings.model_dump`: every setting as a dict.
    fn model_dump(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let dict = pyo3::types::PyDict::new(py);
        for (key, value) in component.settings.iter() {
            dict.set_item(key, ParamOutput::from(value).into_py_any(py)?)?;
        }
        Ok(dict.into_any().unbind())
    }

    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        match component.settings.get(key) {
            Some(value) => ParamOutput::from(value).into_py_any(py),
            None => Ok(default.map_or_else(|| py.None(), |value| value.clone().unbind())),
        }
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        Ok(self
            .parent
            .bind(py)
            .try_borrow()?
            .settings
            .iter()
            .map(|(key, _)| key.to_owned())
            .collect())
    }

    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let list = pyo3::types::PyList::empty(py);
        for (_, value) in component.settings.iter() {
            list.append(ParamOutput::from(value).into_py_any(py)?)?;
        }
        Ok(list.into_any().unbind())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let list = pyo3::types::PyList::empty(py);
        for (key, value) in component.settings.iter() {
            list.append((key, ParamOutput::from(value).into_py_any(py)?))?;
        }
        Ok(list.into_any().unbind())
    }

    fn copy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let component = self.parent.bind(py).try_borrow()?;
        let dict = pyo3::types::PyDict::new(py);
        for (key, value) in component.settings.iter() {
            dict.set_item(key, ParamOutput::from(value).into_py_any(py)?)?;
        }
        Ok(dict.into_any().unbind())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pyo3::types::PyList::new(py, self.keys(py)?)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let component = self.parent.bind(py).try_borrow()?;
        let dict = pyo3::types::PyDict::new(py);
        for (key, value) in component.settings.iter() {
            dict.set_item(key, ParamOutput::from(value).into_py_any(py)?)?;
        }
        drop(component);
        dict.as_any().eq(other)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.copy(py)?.bind(py).repr()?.to_string())
    }
}

/// A port, read-only: a component's or a placed reference's, in microns.
#[pyclass(name = "Port", frozen, from_py_object)]
#[derive(Clone)]
struct PortView {
    inner: gdsf_sdk::Port,
    units: Units,
    /// The reference this port belongs to, when it was handed out by a
    /// reference: `add_port(port=ref["o2"])` records that
    /// the new interface port and the child port are one net.
    ///
    origin: Option<PortOrigin>,
}

/// Where a port came from: either a placed reference's port or an enclosing
/// component's interface port, so `add_port`, `connect` and routing can record
/// connectivity. `component` is the owning component's
/// identity (its Python object's address); the `Py` that keeps it alive lives
/// in the `Ports`/`Instance` it was handed out from.
///
#[derive(Clone)]
enum PortOrigin {
    Instance {
        component: usize,
        reference: usize,
        port: String,
    },
    Interface {
        component: usize,
        port: String,
    },
}

/// Keep the unsnapped point on a live view, just as on a builder port.
fn off_grid_center(units: Units, center: (f64, f64), position: [i32; 2]) -> Option<[f64; 2]> {
    let exact = dbu_f(units, center);
    ((exact[0] - f64::from(position[0])).abs() > 1e-9
        || (exact[1] - f64::from(position[1])).abs() > 1e-9)
        .then_some(exact)
}

#[pymethods]
impl PortView {
    /// A detached `Port`, as gdsfactory9's `kfactory.DPort`: gdsfactory10's ports are
    /// read-only values, so a constructed port carries no
    /// component and no net, and there are no in-place setters.
    ///
    #[new]
    /// Its `domain` follows `cross_section` (or the copied `port`), unless
    /// `port_type` or `domain` set it; `info` is free-form metadata.
    ///
    /// An omitted center or orientation inherits the source port's value,
    /// defaulting to the origin and zero degrees without a source.
    #[pyo3(signature = (name = None, *, center = None, width = None, orientation = None, layer = None, port_type = None, cross_section = None, port = None, domain = None, info = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: Option<String>,
        center: Option<UmPoint>,
        width: Option<f64>,
        orientation: Option<f64>,
        layer: Option<Layer>,
        port_type: Option<String>,
        cross_section: Option<Bound<'_, PyAny>>,
        port: Option<PyRef<PortView>>,
        domain: Option<String>,
        info: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let domain = domain.as_deref().map(domain_from_py).transpose()?;
        let info = info.as_ref().map(port_info_from_py).transpose()?;
        let units = port.as_ref().map_or_else(grid, |p| p.units);
        let cross_section = cross_section
            .as_ref()
            .map(|v| physical_cross_section(v.py(), v, units))
            .transpose()?;
        let declared = cross_section.as_ref().map(|xs| xs.value().domain);
        let copied = port.as_ref().map(|port| &port.inner);
        let name = name
            .or_else(|| copied.map(|port| port.name.clone()))
            .unwrap_or_default();
        let reference = if let Some(cross_section) = cross_section {
            cross_section
        } else if let Some(port) = copied {
            edit_aperture(units, &port.cross_section, width, layer)?
        } else if let (Some(width), Some(Layer(l, d))) = (width, layer) {
            physical_rectangle(l, d, width_dbu(units, width)?)?
        } else {
            return Err(PyTypeError::new_err(
                "Port: give cross_section, or layer and width",
            ));
        };
        let (inherited, inherited_info) = match (declared, copied) {
            (Some(declared), copied) => {
                let mut info = copied.map(|port| port.info.clone()).unwrap_or_default();
                info.remove(gdsf_sdk::gdsf_types::model::PORT_TYPE_INFO_KEY);
                (declared, info)
            }
            (None, Some(port)) if port.cross_section == reference => {
                (port.domain, port.info.clone())
            }
            (None, copied) => {
                let mut info = copied.map(|port| port.info.clone()).unwrap_or_default();
                info.remove(gdsf_sdk::gdsf_types::model::PORT_TYPE_INFO_KEY);
                (cross_section_domain(&reference), info)
            }
        };
        let (position, exact) = if let Some(UmPoint(x, y)) = center {
            let center = (x, y);
            let position = dbu_point(units, "port center", center)?;
            (position, off_grid_center(units, center, position))
        } else {
            copied.map_or(([0, 0], None), |p| (p.position, p.exact))
        };
        let (domain, info) =
            port_attributes(inherited, info.unwrap_or(inherited_info), port_type, domain)?;
        let inner = gdsf_sdk::Port {
            name,
            position,
            exact,
            angle: normalize_port_angle(
                orientation.unwrap_or_else(|| copied.map_or(0.0, |p| p.angle)),
            ),
            cross_section: reference,
            domain,
            info,
            mirror: copied.is_some_and(|p| p.mirror),
        };
        Ok(PortView {
            units: units,
            inner,
            origin: None,
        })
    }

    /// The `(layer, datatype)` the port's core band sits on, or `None` when its
    /// profile cannot be resolved. The pair also exposes
    /// `.layer`/`.datatype`, as gdsfactory's `port.layer` does.
    ///
    #[getter]
    fn layer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match core_layer(&self.inner.cross_section) {
            Some(pair) => views::layer_tuple(py, pair),
            None => Ok(py.None()),
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn x(&self) -> f64 {
        um_f(self.units, self.inner.exact_position()[0])
    }

    #[getter]
    fn y(&self) -> f64 {
        um_f(self.units, self.inner.exact_position()[1])
    }

    /// `(x, y)` in microns.
    #[getter]
    fn center(&self) -> (f64, f64) {
        (self.x(), self.y())
    }

    /// gdsfactory's `Port.dcenter`: its centre.
    #[getter]
    fn dcenter(&self) -> (f64, f64) {
        self.center()
    }

    /// gdsfactory's `Port.dx`: its centre's x.
    #[getter]
    fn dx(&self) -> f64 {
        self.x()
    }

    /// gdsfactory's `Port.dy`: its centre's y.
    #[getter]
    fn dy(&self) -> f64 {
        self.y()
    }

    /// The direction it faces, degrees counter-clockwise.
    #[getter]
    fn angle(&self) -> f64 {
        self.inner.angle
    }

    /// gdsfactory's name for `angle`.
    #[getter]
    fn orientation(&self) -> f64 {
        self.inner.angle
    }

    /// Width of the first designated core, in microns.
    #[getter]
    fn width(&self) -> f64 {
        um(self.units, self.inner.cross_section.primary().width())
    }

    /// A detached physical value: reading a port cannot execute its producer.
    #[getter]
    fn cross_section(&self) -> CrossSection {
        CrossSection::frozen(self.units, self.inner.cross_section.clone())
    }

    /// Historical producer token. Inspect explicitly against a store; never execute it.
    #[getter]
    fn cross_section_origin(&self) -> Option<&str> {
        self.inner.cross_section.origin().map(ProfileOrigin::token)
    }

    /// The profile's qualified `name(params)` summary, as `gdsf-types` writes
    /// it.
    #[getter]
    fn cross_section_name(&self) -> String {
        self.inner.cross_section.summary()
    }

    /// gdsfactory9's `Port.info`: its metadata, a copy. gdsfactory10
    /// adds the cross-section name, as gdsfactory's `add_port` does, unless
    /// the port's own `info` sets one.
    #[getter]
    fn info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut info = self.inner.info.clone();
        info.entry("cross_section".to_owned())
            .or_insert_with(|| InfoValue::String(self.inner.cross_section.summary()));
        info_to_py(py, &InfoValue::Map(info))
    }

    /// The physical domain it carries: `"optical"`, `"electrical"` or
    /// `"unspecified"`.
    #[getter]
    fn domain(&self) -> &'static str {
        self.inner.domain.name()
    }

    /// gdsfactory's `Port.port_type`, read through the domain: `info["port_type"]` when one is set (`"vertical_te"`,
    /// `"placement"`, …), else the domain's name, `"unspecified"` included.
    #[getter]
    fn port_type(&self) -> String {
        self.inner.port_type()
    }

    /// gdsfactory's `Port.mirror`: the start port of an
    /// extrusion whose profile is not symmetric about its core carries `True`,
    /// every other port `False`. A connection XORs it in, so it decides which
    /// way an asymmetric profile faces after `connect`.
    ///
    /// Whether this port is detached (no owning component or instance): a free
    /// `gf.Port` used as a junction or a spine cut.
    #[getter]
    fn is_free(&self) -> bool {
        self.origin.is_none()
    }

    #[getter]
    fn mirror(&self) -> bool {
        self.inner.mirror
    }
    fn flipped(&self) -> PortView {
        let mut port = self.clone();
        port.origin = None;
        port.inner.angle = (port.inner.angle + 180.0).rem_euclid(360.0);
        port
    }

    /// The same port at a centre shifted by `(dx, dy)` microns, as
    /// `gf.port.move_copy`.
    fn moved(&self, dx: f64, dy: f64) -> PyResult<PortView> {
        let mut port = self.clone();
        // The provenance travels with the move, as kfactory's `Port.copy` keeps
        // its `base`: `array()` promotes a reference's ports once per element,
        // and `add_port(name, port=...)` records the link only because the copy
        // still knows the reference it came from.
        let center = (self.x() + dx, self.y() + dy);
        port.inner.position = [
            dbu_of(self.units, "dx", center.0)?,
            dbu_of(self.units, "dy", center.1)?,
        ];
        port.inner.exact = off_grid_center(self.units, center, port.inner.position);
        Ok(port)
    }

    fn __repr__(&self) -> String {
        format!(
            "Port({:?}, center=({}, {}), angle={}, cross_section={})",
            self.inner.name,
            self.x(),
            self.y(),
            self.inner.angle,
            self.inner.cross_section.summary()
        )
    }
}

/// A port name, an index, or kfactory's `(name, ia, ib)` array element, for
/// `Ports[...]`.
#[derive(FromPyObject)]
enum PortKey {
    Name(String),
    Index(isize),
    Element(String, i64, i64),
}

/// gdsfactory's `component.insts`: a name-keyed mapping of the placed
/// references that iterates its `Instance`s — `c.insts["u1"]`,
/// `for instance in c.insts`, `len(c.insts)`.
///
#[pyclass(frozen)]
struct Instances {
    parent: Py<Component>,
    keyed: Vec<(String, usize)>,
}

impl Instances {
    fn instance(&self, py: Python<'_>, index: usize) -> Instance {
        Instance {
            parent: self.parent.clone_ref(py),
            id: index,
        }
    }
}

#[pymethods]
impl Instances {
    fn __len__(&self) -> usize {
        self.keyed.len()
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(instance) = key.extract::<PyRef<'_, Instance>>() {
            return Ok(instance.parent.as_ptr() == self.parent.as_ptr()
                && self.keyed.iter().any(|(_, index)| *index == instance.id));
        }
        let Ok(name) = key.extract::<String>() else {
            return Ok(false);
        };
        Ok(self.keyed.iter().any(|(key, _)| key == &name))
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Instance> {
        // A name, or an integer position (gdsfactory's `insts[i]`).
        if let Ok(position) = key.extract::<isize>() {
            let len = self.keyed.len() as isize;
            let resolved = if position < 0 {
                len + position
            } else {
                position
            };
            if resolved < 0 || resolved >= len {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "instance index out of range",
                ));
            }
            let (_, index) = self.keyed[resolved as usize];
            return Ok(self.instance(py, index));
        }
        let name: String = key.extract()?;
        self.keyed
            .iter()
            .find(|(candidate, _)| candidate == &name)
            .map(|(_, index)| self.instance(py, *index))
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name))
    }

    /// `del component.insts[i]` / `del component.insts["name"]`: drop the
    /// reference (gdsfactory's item deletion). The later placements keep their
    /// own elements, so their indices shift down by one.
    fn __delitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let index = if let Ok(position) = key.extract::<isize>() {
            let len = self.keyed.len() as isize;
            let resolved = if position < 0 {
                len + position
            } else {
                position
            };
            if resolved < 0 || resolved >= len {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "instance index out of range",
                ));
            }
            self.keyed[resolved as usize].1
        } else {
            let name: String = key.extract()?;
            self.keyed
                .iter()
                .find(|(candidate, _)| candidate == &name)
                .map(|(_, index)| *index)
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name))?
        };
        let mut parent = self.parent.borrow_mut(py);
        parent.require_editable()?;
        parent
            .inner
            .remove_instance(gdsf_sdk::InstanceId::from_index(index))
            .map_err(to_py)?;
        Ok(())
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values: Vec<Instance> = self
            .keyed
            .iter()
            .map(|(_, index)| self.instance(py, *index))
            .collect();
        Ok(pyo3::types::PyList::new(py, values)?
            .call_method0("__iter__")?
            .unbind())
    }

    fn keys(&self) -> Vec<String> {
        self.keyed.iter().map(|(key, _)| key.clone()).collect()
    }

    fn values(&self, py: Python<'_>) -> Vec<Instance> {
        self.keyed
            .iter()
            .map(|(_, index)| self.instance(py, *index))
            .collect()
    }

    fn items(&self, py: Python<'_>) -> Vec<(String, Instance)> {
        self.keyed
            .iter()
            .map(|(key, index)| (key.clone(), self.instance(py, *index)))
            .collect()
    }
}

/// gdsfactory's `Label`: a GDS text element with its string, position and
/// layer, returned by `Component.get_labels`.
#[pyclass(frozen)]
struct Label {
    #[pyo3(get)]
    string: String,
    #[pyo3(get)]
    x: f64,
    #[pyo3(get)]
    y: f64,
    #[pyo3(get)]
    layer: (i16, i16),
}

/// Which component (and optional placed reference) owns a `Ports` or `Pin`
/// view so its yielded `Port`s carry their `PortOrigin`.
enum PortsOwner {
    Instance(Py<Component>, usize),
    Interface(Py<Component>),
}

impl PortsOwner {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        match self {
            Self::Instance(component, reference) => {
                Self::Instance(component.clone_ref(py), *reference)
            }
            Self::Interface(component) => Self::Interface(component.clone_ref(py)),
        }
    }

    fn origin_for(&self, port: &str) -> PortOrigin {
        match self {
            Self::Instance(component, reference) => PortOrigin::Instance {
                component: component.as_ptr() as usize,
                reference: *reference,
                port: port.to_owned(),
            },
            Self::Interface(component) => PortOrigin::Interface {
                component: component.as_ptr() as usize,
                port: port.to_owned(),
            },
        }
    }
}

/// gdsfactory's `Pin`: a named group of ports, returned by
/// `Component.create_pin` and resolved by `gdsfactory.routing.resolve_pins`.
#[pyclass(frozen)]
struct Pin {
    name: String,
    ports: Vec<gdsf_sdk::Port>,
    pin_type: Option<String>,
    owner: Option<PortsOwner>,
}

#[pymethods]
impl Pin {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn ports(&self, py: Python<'_>) -> Ports {
        Ports {
            ports: self.ports.clone(),
            owner: self.owner.as_ref().map(|owner| owner.clone_ref(py)),
        }
    }

    #[getter]
    fn pin_type(&self) -> Option<&str> {
        self.pin_type.as_deref()
    }
}

/// Ports by name, in order: `ports["o1"]`, `ports[0]`, `for port in ports`,
/// `"o1" in ports`, `len(ports)`.
#[pyclass]
struct Ports {
    ports: Vec<gdsf_sdk::Port>,
    /// The component (and optional reference) these ports belong to.
    owner: Option<PortsOwner>,
}

impl Ports {
    fn units(&self) -> Units {
        match self.owner.as_ref() {
            Some(PortsOwner::Interface(c) | PortsOwner::Instance(c, _)) => {
                Python::attach(|py| c.borrow(py).inner.units())
            }
            None => grid(),
        }
    }
    /// kfactory's `ports[name, ia, ib]` on an array reference: the port
    /// `name` of the element in column `ia` and row `ib` (0-based), placed.
    /// The view keeps the child's port name, as kfactory's does; its origin
    /// names the element port `<name>_<ib + 1>_<ia + 1>`, so a `connect` from or to it records that element and the
    /// netlist spells it `inst<ia.ib>,name`. `IndexError` for an index past
    /// the array, `KeyError` for a reference that is not an array.
    fn element(&self, py: Python<'_>, name: &str, ia: i64, ib: i64) -> PyResult<PortView> {
        let Some(PortsOwner::Instance(component, reference)) = &self.owner else {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "({name:?}, {ia}, {ib}): only an array reference's ports take element indices"
            )));
        };
        let parent = component.borrow(py);
        let id = gdsf_sdk::InstanceId::from_index(*reference);
        let (columns, rows, _, _) = parent.inner.instance_array(id).map_err(component_error)?;
        let (columns, rows) = (i64::from(columns.max(1)), i64::from(rows.max(1)));
        if columns * rows <= 1 {
            return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                "({name:?}, {ia}, {ib}): the reference is not an array"
            )));
        }
        if !(0..columns).contains(&ia) || !(0..rows).contains(&ib) {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "element ({ia}, {ib}) is outside the {columns} x {rows} array"
            )));
        }
        let element = format!("{name}_{}_{}", ib + 1, ia + 1);
        let mut port = parent
            .inner
            .instance_port(id, &element)
            .map_err(component_error)?;
        port.name = name.to_owned();
        Ok(PortView {
            units: component.borrow(py).inner.units(),
            inner: port,
            origin: Some(
                PortsOwner::Instance(component.clone_ref(py), *reference).origin_for(&element),
            ),
        })
    }

    /// A view of `port`, tagged with this collection's origin.
    fn view(&self, port: &gdsf_sdk::Port) -> PortView {
        PortView {
            units: self.units(),
            inner: port.clone(),
            origin: self
                .owner
                .as_ref()
                .map(|owner| owner.origin_for(&port.name)),
        }
    }
}

#[pymethods]
impl Ports {
    fn __getitem__(&self, py: Python<'_>, key: PortKey) -> PyResult<PortView> {
        let port = match key {
            PortKey::Element(name, ia, ib) => return self.element(py, &name, ia, ib),
            PortKey::Name(name) => self
                .ports
                .iter()
                .find(|port| port.name == name)
                .ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!(
                        "no port {name:?}; there are {}",
                        self.names().join(", ")
                    ))
                })?,
            PortKey::Index(index) => {
                let length = isize::try_from(self.ports.len()).unwrap_or(isize::MAX);
                let at = if index < 0 { index + length } else { index };
                usize::try_from(at)
                    .ok()
                    .and_then(|at| self.ports.get(at))
                    .ok_or_else(|| {
                        pyo3::exceptions::PyIndexError::new_err("port index out of range")
                    })?
            }
        };
        Ok(self.view(port))
    }

    fn __len__(&self) -> usize {
        self.ports.len()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.ports.iter().any(|port| port.name == name)
    }

    /// gdsfactory's `Ports.filter`: the ports matching the given attributes.
    /// `port_type` matches the port's `port_type` exactly; `domain` matches
    /// its physical domain.
    #[pyo3(signature = (orientation = None, port_type = None, name = None, width = None, domain = None))]
    fn filter(
        &self,
        py: Python<'_>,
        orientation: Option<f64>,
        port_type: Option<String>,
        name: Option<String>,
        width: Option<f64>,
        domain: Option<String>,
    ) -> Ports {
        let ports = self
            .ports
            .iter()
            .filter(|port| {
                orientation.is_none_or(|wanted| (port.angle - wanted).rem_euclid(360.0) < 1e-9)
                    && port_type
                        .as_ref()
                        .is_none_or(|wanted| &port.port_type() == wanted)
                    && domain
                        .as_ref()
                        .is_none_or(|wanted| port.domain.name() == wanted)
                    && name.as_ref().is_none_or(|wanted| &port.name == wanted)
                    && width.is_none_or(|wanted| {
                        port.cross_section.value().core().is_some_and(|band| {
                            (um_f(self.units(), f64::from(band.max - band.min)) - wanted).abs()
                                < 1e-9
                        })
                    })
            })
            .cloned()
            .collect();
        Ports {
            ports,
            owner: self.owner.as_ref().map(|owner| owner.clone_ref(py)),
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ports: Vec<PortView> = self.ports.iter().map(|port| self.view(port)).collect();
        Ok(pyo3::types::PyList::new(py, ports)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    /// The port names, in order.
    fn names(&self) -> Vec<String> {
        self.ports.iter().map(|port| port.name.clone()).collect()
    }

    /// `reversed(ports)`: the views in reverse order (a port collection is a
    /// sequence, as gdsfactory's `Ports` list).
    fn __reversed__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ports: Vec<PortView> = self
            .ports
            .iter()
            .rev()
            .map(|port| self.view(port))
            .collect();
        Ok(pyo3::types::PyList::new(py, ports)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    /// `ports.reverse()`: the collection reversed in place, as a list's.
    fn reverse(&mut self) {
        self.ports.reverse();
    }

    fn __repr__(&self) -> String {
        format!("Ports([{}])", self.names().join(", "))
    }
}

/// A reference placed in a component, returned by `add_ref` and `<<`: read
/// its ports and bounds, and move it the way gdsfactory moves an instance.
/// Every move returns the reference, so they chain. Lengths are microns.
///
/// The Python name is `Instance` (gdsfactory's and kfactory's);
/// `Instance` stays as gdsfactory 10's alias.
#[pyclass(name = "Instance")]
struct Instance {
    parent: Py<Component>,
    id: usize,
}

impl Instance {
    fn units(&self, py: Python<'_>) -> Units {
        self.parent.borrow(py).inner.units()
    }

    fn instance_id(&self) -> gdsf_sdk::InstanceId {
        gdsf_sdk::InstanceId::from_index(self.id)
    }

    /// Runs `operation` on the parent's builder.
    fn with_parent<T>(
        &self,
        py: Python<'_>,
        operation: impl FnOnce(
            &mut gdsf_sdk::Component,
            gdsf_sdk::InstanceId,
        ) -> Result<T, gdsf_sdk::ComponentError>,
    ) -> PyResult<T> {
        let mut parent = self.parent.borrow_mut(py);
        parent.require_editable()?;
        operation(&mut parent.inner, self.instance_id()).map_err(component_error)
    }

    fn set_bound(&self, py: Python<'_>, bound: gdsf_sdk::Bound, value: f64) -> PyResult<()> {
        self.with_parent(py, |parent, id| parent.set_instance_bound(id, bound, value))
    }

    /// The placed bounds in microns: the one source of the `bbox` getter and
    /// the `dxmin`/`dymin`/... accessors.
    fn placed_bbox(&self, py: Python<'_>) -> PyResult<((f64, f64), (f64, f64))> {
        Ok(bbox_um(
            self.parent.borrow(py).inner.units(),
            self.read(py, |parent, id| parent.instance_bbox(id))?,
        ))
    }

    fn read<T>(
        &self,
        py: Python<'_>,
        read: impl FnOnce(
            &gdsf_sdk::Component,
            gdsf_sdk::InstanceId,
        ) -> Result<T, gdsf_sdk::ComponentError>,
    ) -> PyResult<T> {
        let parent = self.parent.borrow(py);
        read(&parent.inner, self.instance_id()).map_err(component_error)
    }
}

#[pymethods]
impl Instance {
    /// The referenced cell (gdsfactory's `Instance.cell`), resolved from the
    /// store by the child's cell name.
    ///
    #[getter]
    fn cell(&self, py: Python<'_>) -> PyResult<Py<Component>> {
        let name = self.read(py, |parent, id| parent.instance_cell_name(id))?;
        if let Some(imported) = self.read(py, |parent, _| Ok(parent.imported_child(&name)))? {
            let mut component = self.parent.borrow(py).on_process(imported);
            if let Some(reference) = component.inner.reference() {
                component.settings = reference.params.clone();
            }
            return Py::new(py, component);
        }
        let parent = self.parent.borrow(py);
        if let Some(session) = parent.origin_session(py)? {
            if let Some(mut loaded) = session.borrow(py).load_with_settings(&name)? {
                loaded.technology = parent.technology.clone();
                return Py::new(py, loaded);
            }
        }
        if let Some(child) = parent.inner.remembered_child(&name) {
            return Py::new(py, parent.on_process(child));
        }
        let factory = name.split(['$', '@']).next().unwrap_or(&name);
        let component = current::build_named_cell(py, factory)?;
        Ok(component.cast_into::<Component>()?.unbind())
    }

    /// The instance's name: the explicit name, or its derived name when none
    /// was set. Assigning sets the explicit name.
    ///
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<String> {
        self.read(py, |parent, id| parent.instance_name(id))
    }

    #[setter]
    fn set_name(&self, py: Python<'_>, value: String) -> PyResult<()> {
        self.with_parent(py, |parent, id| parent.set_instance_name(id, Some(&value)))
    }

    /// The explicit name set on the reference, or `None` when it is unnamed
    /// and `name` is derived. Only an explicitly named
    /// reference carries an instance label.
    ///
    #[getter]
    fn explicit_name(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.read(py, |parent, id| parent.instance_explicit_name(id))
    }

    /// The child's ports, placed.
    #[getter]
    fn ports(&self, py: Python<'_>) -> PyResult<Ports> {
        Ok(Ports {
            ports: self.read(py, |parent, id| parent.instance_ports(id))?,
            owner: Some(PortsOwner::Instance(self.parent.clone_ref(py), self.id)),
        })
    }

    /// gdsfactory's `Instance.to_component(levels=0)`: this reference as a
    /// **new** flat component, the parent untouched.
    /// `levels=0` bakes its whole subtree; `levels=k>0` promotes its
    /// sub-instances up `k` levels.
    ///
    #[pyo3(signature = (levels = 0))]
    fn to_component(slf: PyRef<'_, Self>, py: Python<'_>, levels: i64) -> PyResult<Py<Component>> {
        if levels < 0 {
            return Err(PyValueError::new_err(
                "to_component: levels must not be negative",
            ));
        }
        let id = slf.instance_id();
        let (holder, parent_store) = {
            let parent = slf.parent.borrow(py);
            (
                parent
                    .inner
                    .reference_component(id)
                    .map_err(component_error)?,
                parent.store_path.clone(),
            )
        };
        let session = current::session_for_path(py, parent_store.as_deref(), holder.units())?;
        let flat = match session {
            None => {
                let memory = holder.in_memory().clone();
                let mut flat = holder;
                flat.flatten_reference_with(
                    gdsf_sdk::InstanceId::from_index(0),
                    levels as usize,
                    &mut |name: &str| {
                        memory
                            .get(name)
                            .cloned()
                            .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
                    },
                )
                .map_err(to_py)?;
                flat
            }
            Some(session) => {
                let session = session.bind(py).borrow();
                let building = session.building();
                let store = session.project.session().map_err(to_py)?;
                let flat = store
                    .flatten_reference(
                        &building.build,
                        &holder,
                        gdsf_sdk::InstanceId::from_index(0),
                        levels as usize,
                    )
                    .map_err(to_py)?;
                drop(building);
                flat
            }
        };
        Py::new(
            py,
            Component {
                technology: slf.parent.borrow(py).technology.clone(),
                inner: flat,
                settings: Params::new(),
                derived_from: None,
                routes: None,
                store_path: parent_store,
            },
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Instance>>()
            .map(|other| self.parent.as_ptr() == other.parent.as_ptr() && self.id == other.id)
            .unwrap_or(false)
    }

    fn __hash__(&self) -> u64 {
        (self.parent.as_ptr() as usize as u64).rotate_left(1) ^ self.id as u64
    }

    /// The child's bounds, placed: `((xmin, ymin), (xmax, ymax))` in microns,
    /// callable as gdsfactory's `reference.bbox()`.
    #[getter]
    fn bbox(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bounds = self.placed_bbox(py)?;
        Ok(Py::new(py, views::Bounds::new(None, bounds))?.into_any())
    }

    /// `ref["o1"]` or `ref[0]`: one of its ports, as `ref.ports[...]`.
    fn __getitem__(&self, py: Python<'_>, key: PortKey) -> PyResult<PortView> {
        self.ports(py)?.__getitem__(py, key)
    }

    #[getter]
    fn xmin(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.placed_bbox(py)?.0 .0)
    }

    /// gdsfactory's `ref.xmin = x`: moves the reference so its left edge is
    /// at `x`; likewise `xmax`, `ymin` and `ymax`.
    #[setter]
    fn set_xmin(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::Xmin,
            dbu_f(self.units(py), (value, 0.0))[0],
        )
    }

    #[getter]
    fn ymin(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.placed_bbox(py)?.0 .1)
    }

    #[setter]
    fn set_ymin(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::Ymin,
            dbu_f(self.units(py), (0.0, value))[1],
        )
    }

    #[getter]
    fn xmax(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.placed_bbox(py)?.1 .0)
    }

    #[setter]
    fn set_xmax(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::Xmax,
            dbu_f(self.units(py), (value, 0.0))[0],
        )
    }

    #[getter]
    fn ymax(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.placed_bbox(py)?.1 .1)
    }

    #[setter]
    fn set_ymax(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::Ymax,
            dbu_f(self.units(py), (0.0, value))[1],
        )
    }

    /// The centre of its bounds, x (gdsfactory's `x`); setting it moves the
    /// reference.
    #[getter]
    fn x(&self, py: Python<'_>) -> PyResult<f64> {
        let ((xmin, _), (xmax, _)) = self.placed_bbox(py)?;
        Ok((xmin + xmax) / 2.0)
    }

    #[setter]
    fn set_x(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::X,
            dbu_f(self.units(py), (value, 0.0))[0],
        )
    }

    /// The centre of its bounds, y.
    #[getter]
    fn y(&self, py: Python<'_>) -> PyResult<f64> {
        let ((_, ymin), (_, ymax)) = self.placed_bbox(py)?;
        Ok((ymin + ymax) / 2.0)
    }

    #[setter]
    fn set_y(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_bound(
            py,
            gdsf_sdk::Bound::Y,
            dbu_f(self.units(py), (0.0, value))[1],
        )
    }

    /// The centre of its bounds, `(x, y)`; setting it moves the reference.
    #[getter]
    fn center(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        Ok((self.x(py)?, self.y(py)?))
    }

    #[setter]
    fn set_center(&self, py: Python<'_>, value: UmPoint) -> PyResult<()> {
        self.set_x(py, value.0)?;
        self.set_y(py, value.1)
    }

    /// gdsfactory's `Instance.dx`/`dy`/`dcenter`: the bounds' centre.
    #[getter]
    fn dx(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.center(py)?.0)
    }

    #[setter]
    fn set_dx(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_x(py, value)
    }

    #[getter]
    fn dy(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self.center(py)?.1)
    }

    #[setter]
    fn set_dy(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_y(py, value)
    }

    #[getter]
    fn dcenter(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        self.center(py)
    }

    /// gdsfactory's `Instance.dxmin`/`dymin`/`dxmax`/`dymax`: the bounds' sides.
    #[getter]
    fn dxmin(&self, py: Python<'_>) -> PyResult<f64> {
        self.xmin(py)
    }

    #[setter]
    fn set_dxmin(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_xmin(py, value)
    }

    #[getter]
    fn dymin(&self, py: Python<'_>) -> PyResult<f64> {
        self.ymin(py)
    }

    #[setter]
    fn set_dymin(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_ymin(py, value)
    }

    #[getter]
    fn dxmax(&self, py: Python<'_>) -> PyResult<f64> {
        self.xmax(py)
    }

    #[setter]
    fn set_dxmax(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_xmax(py, value)
    }

    #[getter]
    fn dymax(&self, py: Python<'_>) -> PyResult<f64> {
        self.ymax(py)
    }

    #[setter]
    fn set_dymax(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.set_ymax(py, value)
    }

    /// gdsfactory's `movex(origin, destination=None)`: along x, by `origin`
    /// or from `origin` to `destination`.
    #[pyo3(signature = (origin, destination = None))]
    fn movex<'py>(
        slf: Bound<'py, Self>,
        origin: f64,
        destination: Option<f64>,
    ) -> PyResult<Bound<'py, Self>> {
        let offset = destination.map_or(origin, |destination| destination - origin);
        Instance::r#move(slf, UmPoint(offset, 0.0), None)
    }

    /// gdsfactory's `movey(origin, destination=None)`: along y.
    #[pyo3(signature = (origin, destination = None))]
    fn movey<'py>(
        slf: Bound<'py, Self>,
        origin: f64,
        destination: Option<f64>,
    ) -> PyResult<Bound<'py, Self>> {
        let offset = destination.map_or(origin, |destination| destination - origin);
        Instance::r#move(slf, UmPoint(0.0, offset), None)
    }

    /// gdsfactory's `dmove(origin, destination=None)`: move by the vector.
    #[pyo3(signature = (origin, destination = None))]
    fn dmove<'py>(
        slf: Bound<'py, Self>,
        origin: UmPoint,
        destination: Option<UmPoint>,
    ) -> PyResult<Bound<'py, Self>> {
        let offset = destination.map_or(origin, |destination| {
            UmPoint(destination.0 - origin.0, destination.1 - origin.1)
        });
        Instance::r#move(slf, offset, None)
    }

    /// gdsfactory's `dmovex(origin, destination=None)`: `movex`.
    #[pyo3(signature = (origin, destination = None))]
    fn dmovex<'py>(
        slf: Bound<'py, Self>,
        origin: f64,
        destination: Option<f64>,
    ) -> PyResult<Bound<'py, Self>> {
        Instance::movex(slf, origin, destination)
    }

    /// gdsfactory's `dmovey(origin, destination=None)`: `movey`.
    #[pyo3(signature = (origin, destination = None))]
    fn dmovey<'py>(
        slf: Bound<'py, Self>,
        origin: f64,
        destination: Option<f64>,
    ) -> PyResult<Bound<'py, Self>> {
        Instance::movey(slf, origin, destination)
    }

    #[getter]
    fn xsize(&self, py: Python<'_>) -> PyResult<f64> {
        let ((xmin, _), (xmax, _)) = self.placed_bbox(py)?;
        Ok(xmax - xmin)
    }

    #[getter]
    fn ysize(&self, py: Python<'_>) -> PyResult<f64> {
        let ((_, ymin), (_, ymax)) = self.placed_bbox(py)?;
        Ok(ymax - ymin)
    }

    /// gdsfactory's `dxsize`: the instance's size along x, in microns.
    #[getter]
    fn dxsize(&self, py: Python<'_>) -> PyResult<f64> {
        self.xsize(py)
    }

    /// gdsfactory's `dysize`: the instance's size along y, in microns.
    #[getter]
    fn dysize(&self, py: Python<'_>) -> PyResult<f64> {
        self.ysize(py)
    }

    /// gdsfactory's `size_info`: the instance's bounds with named sizes.
    #[getter]
    fn size_info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ((xmin, ymin), (xmax, ymax)) = self.placed_bbox(py)?;
        Ok(Py::new(py, views::SizeInfo::new(xmin, ymin, xmax, ymax))?.into_any())
    }

    /// gdsfactory's `dsize_info`: the same, in microns.
    #[getter]
    fn dsize_info(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.size_info(py)
    }

    /// The cell this instance places, as a `Component`.
    #[getter]
    fn parent_cell(&self, py: Python<'_>) -> Py<Component> {
        self.parent.clone_ref(py)
    }

    /// gdsfactory's `Instance.instance`: an index that identifies this placed
    /// reference within its parent.
    #[getter]
    fn instance(&self) -> usize {
        self.id
    }

    /// gdsfactory's `Instance.flatten`: bake the placed cell into the parent.
    /// gdsfactory10 flattens the parent, which bakes every reference.
    ///
    #[pyo3(signature = (merge = false))]
    fn flatten(&self, py: Python<'_>, merge: bool) -> PyResult<()> {
        Component::flatten(self.parent.clone_ref(py).into_bound(py), py, merge)
    }

    /// Where the child's origin is, in microns.
    #[getter]
    fn origin(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        let [x, y] = self
            .read(py, |parent, id| parent.instance_placement(id))?
            .grid_origin();
        Ok((
            um(self.parent.borrow(py).inner.units(), x),
            um(self.parent.borrow(py).inner.units(), y),
        ))
    }

    /// The rotation, degrees counter-clockwise.
    #[getter]
    fn angle(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(self
            .read(py, |parent, id| parent.instance_placement(id))?
            .angle)
    }

    /// Whether the child is reflected (about the x axis, before the rotation).
    #[getter]
    fn mirrored(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self
            .read(py, |parent, id| parent.instance_placement(id))?
            .mirror)
    }

    /// gdsfactory's `Instance.dtrans`: this placement as a transform, whose
    /// `.disp.x`/`.disp.y` are the origin in microns (gdsfactory10 re-models klayout's
    /// `kdb.Trans` as a small carrier of `disp`, `angle` and `mirror`).
    #[getter]
    fn dtrans(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let placement = self.read(py, |parent, id| parent.instance_placement(id))?;
        let [x, y] = placement.grid_origin();
        let trans = views::Trans::new(
            py,
            um(self.parent.borrow(py).inner.units(), x),
            um(self.parent.borrow(py).inner.units(), y),
            placement.angle,
            placement.mirror,
        )?;
        Ok(Py::new(py, trans)?.into_any())
    }

    /// The instance's **array reference** `(columns, rows, column_pitch,
    /// row_pitch)`, the pitches in microns — `1x1` when it is a plain
    /// reference. An `Aref`, not an array pcell.
    ///
    #[getter]
    fn array(&self, py: Python<'_>) -> PyResult<(i16, i16, f64, f64)> {
        let (columns, rows, column_pitch, row_pitch) =
            self.read(py, |parent, id| parent.instance_array(id))?;
        Ok((
            columns,
            rows,
            column_pitch / self.parent.borrow(py).inner.units().dbu_per_um(),
            row_pitch / self.parent.borrow(py).inner.units().dbu_per_um(),
        ))
    }

    /// gdsfactory's `move(origin, destination=None)`: by `origin`, or so
    /// that the point `origin` lands on `destination`.
    #[pyo3(signature = (origin, destination = None))]
    fn r#move<'py>(
        slf: Bound<'py, Self>,
        origin: UmPoint,
        destination: Option<UmPoint>,
    ) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.move_instance(
                id,
                origin.dbu(parent.units()),
                destination.map(|p| p.dbu(parent.units())),
            )
        })?;
        Ok(slf)
    }

    /// gdsfactory's `rotate(angle, center=None)`: about the parent's origin,
    /// or about `center`.
    #[pyo3(signature = (angle, center = None))]
    fn rotate<'py>(
        slf: Bound<'py, Self>,
        angle: f64,
        center: Option<UmPoint>,
    ) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.rotate_instance(id, angle, center.map(|p| p.dbu(parent.units())))
        })?;
        Ok(slf)
    }

    /// gdsfactory's `mirror(p1=(0, 1), p2=(0, 0))`: across the line through
    /// `p1` and `p2`, with kfactory's displacement from the reference's
    /// bounds when it is away from the line.
    #[pyo3(signature = (p1 = UmPoint(0.0, 1.0), p2 = UmPoint(0.0, 0.0)))]
    fn mirror<'py>(slf: Bound<'py, Self>, p1: UmPoint, p2: UmPoint) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.mirror_instance(id, p1.dbu(parent.units()), p2.dbu(parent.units()))
        })?;
        Ok(slf)
    }

    /// gdsfactory's `dmirror(p1=(0, 1), p2=(0, 0))`: the same line mirror as
    /// [`Instance::mirror`] — kfactory spells the line mirror both ways, and
    /// `dmirror()` is the one a netlist round-trip test calls.
    #[pyo3(signature = (p1 = UmPoint(0.0, 1.0), p2 = UmPoint(0.0, 0.0)))]
    fn dmirror<'py>(slf: Bound<'py, Self>, p1: UmPoint, p2: UmPoint) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.mirror_instance(id, p1.dbu(parent.units()), p2.dbu(parent.units()))
        })?;
        Ok(slf)
    }

    /// gdsfactory's `mirror_x(x=0)`: across the vertical line at `x`.
    #[pyo3(signature = (x = 0.0))]
    fn mirror_x<'py>(slf: Bound<'py, Self>, x: f64) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.mirror_x_instance(id, dbu_f(parent.units(), (x, 0.0))[0])
        })?;
        Ok(slf)
    }

    /// gdsfactory's `mirror_y(y=0)`: across the horizontal line at `y`.
    #[pyo3(signature = (y = 0.0))]
    fn mirror_y<'py>(slf: Bound<'py, Self>, y: f64) -> PyResult<Bound<'py, Self>> {
        slf.borrow().with_parent(slf.py(), |parent, id| {
            parent.mirror_y_instance(id, dbu_f(parent.units(), (0.0, y))[1])
        })?;
        Ok(slf)
    }

    /// gdsfactory's `connect(port, other, other_port_name=None, *,
    /// mirror=False, allow_width_mismatch=False, allow_layer_mismatch=False,
    /// allow_type_mismatch=False)`: puts this reference's port `port` (a name,
    /// or one of its ports) on `other` (a port, or a reference with
    /// `other_port_name`), facing it. It replaces the reference's transform
    /// and keeps its reflection (XORed with `mirror`); ports whose core width,
    /// core layer or type differ are refused unless allowed.
    #[pyo3(signature = (port, other, other_port_name = None, *, mirror = false, allow_width_mismatch = None, allow_layer_mismatch = None, allow_type_mismatch = None))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn connect<'py>(
        slf: Bound<'py, Self>,
        port: &Bound<'py, PyAny>,
        other: &Bound<'py, PyAny>,
        other_port_name: Option<String>,
        mirror: bool,
        allow_width_mismatch: Option<bool>,
        allow_layer_mismatch: Option<bool>,
        allow_type_mismatch: Option<bool>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let port = match port.cast::<PortView>() {
            // One of this reference's own ports: its origin names it, which
            // for an array element (`ref.ports["o2", ia, ib]`) is the element
            // port `o2_<ib + 1>_<ia + 1>`.
            Ok(view) => {
                let view = view.get();
                let this = slf.borrow();
                match view.origin.as_ref() {
                    Some(PortOrigin::Instance {
                        component,
                        reference,
                        port,
                    }) if *component == this.parent.as_ptr() as usize && *reference == this.id => {
                        port.clone()
                    }
                    _ => view.inner.name.clone(),
                }
            }
            Err(_) => port
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err("connect: `port` is a port name or a Port"))?,
        };
        let (target, remote) = if let Ok(view) = other.cast::<PortView>() {
            // The remote end is a port: a reference's port (tagged with its
            // origin) or the enclosing component's own interface port.
            let view = view.get();
            let target = view.inner.clone();
            let parent_ptr = slf.borrow().parent.as_ptr() as usize;
            let remote = match view.origin.as_ref() {
                Some(PortOrigin::Instance {
                    component,
                    reference,
                    port,
                }) if *component == parent_ptr => Some(gdsf_sdk::Remote::Instance(
                    gdsf_sdk::InstanceId::from_index(*reference),
                    port.clone(),
                )),
                Some(PortOrigin::Interface { component, port }) if *component == parent_ptr => {
                    let parent = slf.borrow().parent.clone_ref(py);
                    let is_interface = parent
                        .borrow(py)
                        .inner
                        .ports()
                        .iter()
                        .any(|p| p.name == *port);
                    Some(if is_interface {
                        gdsf_sdk::Remote::Interface(port.clone())
                    } else {
                        gdsf_sdk::Remote::Unknown(port.clone())
                    })
                }
                Some(_) => Some(gdsf_sdk::Remote::Unknown(target.name.clone())),
                None => {
                    let parent = slf.borrow().parent.clone_ref(py);
                    let is_interface = parent
                        .borrow(py)
                        .inner
                        .ports()
                        .iter()
                        .any(|port| port.name == target.name);
                    Some(if is_interface {
                        gdsf_sdk::Remote::Interface(target.name.clone())
                    } else {
                        gdsf_sdk::Remote::Unknown(target.name.clone())
                    })
                }
            };
            (target, remote)
        } else if let Ok(reference) = other.cast::<Instance>() {
            let name = other_port_name.ok_or_else(|| {
                PyTypeError::new_err("connect: give `other_port_name` with a reference")
            })?;
            let reference = reference.borrow();
            let remote = gdsf_sdk::Remote::Instance(reference.instance_id(), name.clone());
            let target = reference.read(py, |parent, id| parent.instance_port(id, &name))?;
            (target, Some(remote))
        } else {
            return Err(PyTypeError::new_err(
                "connect: `other` is a Port, or a reference with `other_port_name`",
            ));
        };
        let options = gdsf_sdk::ConnectOptions {
            mirror,
            allow_width_mismatch: allow_width_mismatch.unwrap_or(false),
            allow_layer_mismatch: allow_layer_mismatch.unwrap_or(false),
            allow_type_mismatch: allow_type_mismatch.unwrap_or(false),
        };
        slf.borrow().with_parent(py, |parent, id| {
            parent.connect_instance(id, &port, &target, options)?;
            if let Some(remote) = remote {
                parent.record_connect(id, &port, remote);
            }
            Ok(())
        })?;
        Ok(slf)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let placement = self.read(py, |parent, id| parent.instance_placement(id))?;
        let [x, y] = placement.grid_origin();
        Ok(format!(
            "Instance(origin=({}, {}), angle={}, mirrored={})",
            um(self.parent.borrow(py).inner.units(), x),
            um(self.parent.borrow(py).inner.units(), y),
            placement.angle,
            placement.mirror
        ))
    }
}

/// A builder error for Python: a missing port is a `KeyError`, anything else
/// a `ValueError`.
fn component_error(error: gdsf_sdk::ComponentError) -> PyErr {
    match error {
        gdsf_sdk::ComponentError::NoPort { .. } => {
            pyo3::exceptions::PyKeyError::new_err(error.to_string())
        }
        _ => PyValueError::new_err(error.to_string()),
    }
}

/// Bounds in microns: `((xmin, ymin), (xmax, ymax))`, zeros when empty.
fn bbox_um(units: Units, bbox: gdsf_sdk::gdsf_types::Bbox) -> ((f64, f64), (f64, f64)) {
    if bbox.is_empty() {
        return ((0.0, 0.0), (0.0, 0.0));
    }
    (
        (um(units, bbox.min[0]), um(units, bbox.min[1])),
        (um(units, bbox.max[0]), um(units, bbox.max[1])),
    )
}

/// A micron point as unrounded database units, for the builder's moves,
/// which round once, as gdsfactory does.
fn dbu_f(units: Units, (x, y): (f64, f64)) -> [f64; 2] {
    let size = units.db_in_user;
    [x / size, y / size]
}

/// Snap a requested width to the nearest even span. An odd grid line
/// separates two possible widths: compare the ORIGINAL input with that
/// line in microns, not the rounded DBU count. This handles both 500.6 nm
/// (down) and binary half-step ties such as 1.001 um (up).
fn width_dbu(units: Units, width: f64) -> PyResult<i32> {
    let nearest = dbu_of(units, "width", width)?;
    if width < 0.0 {
        return Err(PyValueError::new_err("negative width"));
    }
    if nearest % 2 == 0 {
        return Ok(nearest);
    }
    if width < um(units, nearest) {
        return Ok(nearest - 1);
    }
    nearest
        .checked_add(1)
        .ok_or_else(|| PyValueError::new_err("width exceeds the grid"))
}

#[pyfunction]
fn _snap_width(width: f64) -> PyResult<f64> {
    Ok(um(grid(), width_dbu(grid(), width)?))
}

/// A scalar override on a copied port edits its one designated core,
/// not the auxiliary bands.
fn edit_aperture(
    units: Units,
    source: &Profile,
    width: Option<f64>,
    layer: Option<Layer>,
) -> PyResult<Profile> {
    if width.is_none() && layer.is_none() {
        return Ok(source.clone());
    }
    let mut xs = source.value().clone();
    let [index] = xs.core_bands.as_slice() else {
        return Err(PyValueError::new_err(
            "multiple core bands: give an explicit cross_section",
        ));
    };
    let core = &mut xs.bands[*index];
    if let Some(width) = width {
        let width = width_dbu(units, width)?;
        let center = core.min + core.width() / 2;
        let overflow = || PyValueError::new_err("port aperture exceeds the grid");
        core.min = center.checked_sub(width / 2).ok_or_else(overflow)?;
        core.max = core.min.checked_add(width).ok_or_else(overflow)?;
    }
    if let Some(Layer(l, d)) = layer {
        core.layer = l;
        core.datatype = d;
    }
    if &xs == source.value() {
        return Ok(source.clone());
    }
    Profile::new(xs, source.label().to_owned(), None).map_err(PyValueError::new_err)
}

fn physical_rectangle(layer: i16, datatype: i16, width: i32) -> PyResult<Profile> {
    if width < 0 {
        return Err(PyValueError::new_err("negative port width"));
    }
    Ok(Profile::rectangle(layer, datatype, width))
}
fn core_layer(xs: &Profile) -> Option<(i16, i16)> {
    let b = xs.primary();
    Some((b.layer, b.datatype))
}
fn profile_width(xs: &Profile) -> Option<i32> {
    Some(xs.primary().width())
}

/// The open store's units, or the project's declared grid (default 1 nm) when
/// no store records any. The one place a projection
/// defaults its grid.
///
fn store_units() -> Units {
    Python::attach(|py| {
        current::current_session(py)
            .as_ref()
            .and_then(|session| {
                let session = session.borrow(py);
                let store = session.project.session().ok()?;
                store.units().ok()
            })
            .unwrap_or_else(grid)
    })
}
/// A cross-section: an ordered list of `((layer, datatype), min, max)` bands
/// (the first is the core), the minimum bend radius it supports, and the core
/// port domain. Extents and radius are microns at
/// this boundary; the model holds them in database units.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct CrossSection {
    inner: ModelCrossSection,
    units: Units,
    // Distinguish realizations of one revision after a child changes.
    artifact_key: u64,
    frozen: Option<Profile>,
    reference: Option<Reference>,
    /// The fingerprint of the factory revision that made it; 0 when none did.
    revision: u64,
}

impl CrossSection {
    fn frozen(units: Units, profile: Profile) -> Self {
        let mut inner = profile.value().clone();
        inner.name = profile.label().into();
        Self {
            units,
            inner,
            frozen: Some(profile),
            artifact_key: 0,
            revision: 0,
            reference: None,
        }
    }

    fn physical(&self) -> PyResult<Profile> {
        if let Some(value) = &self.frozen {
            return Ok(value.clone());
        }
        let label = self
            .reference
            .as_ref()
            .filter(|r| !r.is_builtin())
            .map_or_else(|| self.inner.name.clone(), |r| r.definition.clone());
        let origin = self
            .reference
            .as_ref()
            .and_then(|r| ProfileOrigin::new(&r.definition, CellKey(self.artifact_key)));
        if self.artifact_key != 0 {
            // A retained live result may be used only to construct a port, with
            // no argument or instance for the stage walker to discover.
            Python::attach(|py| current::consume_profile(py, self.artifact_key))?;
        }
        Profile::new(self.inner.clone(), label, origin).map_err(PyValueError::new_err)
    }

    /// The reference a port on this profile names: the factory reference it
    /// carries, or a self-contained built-in reference (`gdsf.builtin.rect`
    /// for a plain rect, else `gdsf.builtin.cross_section` with the profile's
    /// full bands, core indices, bend radius, domain and name inlined).
    fn port_reference_model(&self) -> Reference {
        if let Some(profile) = &self.frozen {
            return profile.descriptor();
        }
        self.reference
            .clone()
            .unwrap_or_else(|| Reference::from_profile(&self.inner))
    }
}

#[pymethods]
impl CrossSection {
    /// Two profiles are equal when their bands, core group, domain,
    /// radius_min and simplification tolerances are, as gdsfactory's (the
    /// name and reference are labels, not geometry, so they are not part of
    /// it).
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<CrossSection>>() else {
            return Ok(false);
        };
        Ok(self.inner.bands == other.inner.bands
            && self.inner.core_bands == other.inner.core_bands
            && self.inner.radius_min == other.inner.radius_min
            && self.inner.domain == other.inner.domain
            && self.inner.simplify == other.inner.simplify)
    }

    fn __hash__(&self) -> u64 {
        // Consistent with `__eq__`, which compares bands, core_bands,
        // radius_min, domain and simplify.
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for band in &self.inner.bands {
            (band.layer, band.datatype, band.min, band.max).hash(&mut hasher);
        }
        self.inner.core_bands.hash(&mut hasher);
        self.inner.radius_min.hash(&mut hasher);
        self.inner.domain.tag().hash(&mut hasher);
        self.inner.simplify.hash(&mut hasher);
        hasher.finish()
    }

    /// A profile, or gdsfactory 9's `CrossSection(...)`.
    ///
    /// The canonical form is `CrossSection(name, bands, core_bands=,
    /// radius_min=, domain=)`; gdsfactory 9's arguments (`sections`, `radius`,
    /// `components_along_path`, `bbox_layers`, `bbox_offsets`) are accepted on
    /// the class and reduced by `cross_section.utils._legacy_bands`, so the
    /// 9 constructor works without a Python model over the Rust value.
    ///
    /// `domain` (`"optical"`, `"electrical"` or `"unspecified"`) is the
    /// physical domain its ports inherit. If omitted, it is
    /// derived from `port_type`, `port_types`, or a legacy `Section.port_types`
    /// when provided; otherwise it defaults to `"unspecified"` with a warning.
    ///
    /// `simplify` maps a band index to the tolerance (microns) every extrusion
    /// of the profile simplifies that band's outline at, unless the extrusion
    /// names its own (gdsfactory's `cladding_simplify`).
    ///
    #[new]
    #[pyo3(signature = (name=None, bands=None, core_bands = vec![0], radius_min = 0.0, sections=None, components_along_path=None, radius=None, bbox_layers=None, bbox_offsets=None, *, domain=None, port_type=None, port_types=None, simplify=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        name: Option<String>,
        bands: Option<Vec<(Layer, f64, f64)>>,
        core_bands: Vec<usize>,
        radius_min: f64,
        sections: Option<Bound<'_, PyAny>>,
        components_along_path: Option<Bound<'_, PyAny>>,
        radius: Option<f64>,
        bbox_layers: Option<Bound<'_, PyAny>>,
        bbox_offsets: Option<Bound<'_, PyAny>>,
        domain: Option<String>,
        port_type: Option<String>,
        port_types: Option<Vec<String>>,
        simplify: Option<Vec<(usize, f64)>>,
    ) -> PyResult<Self> {
        let legacy = sections.is_some()
            || components_along_path.is_some()
            || radius.is_some()
            || bbox_layers.is_some()
            || bbox_offsets.is_some();
        let (name, bands, core_bands, radius_min, section_port_types): LegacyCrossSection =
            if legacy {
                // The reduction is Python's, handed to the extension by
                // `cross_section.utils` when it is imported: the extension imports nothing from the package.
                //
                let helper = current::legacy_cross_section(py).ok_or_else(|| {
                    PyTypeError::new_err(
                        "gdsfactory 9's CrossSection arguments need gdsfactory.cross_section imported",
                    )
                })?;
                helper
                    .bind(py)
                    .call1((
                        name,
                        sections,
                        components_along_path,
                        radius,
                        radius_min,
                        bbox_layers,
                        bbox_offsets,
                    ))?
                    .extract()?
            } else {
                (
                    name.unwrap_or_default(),
                    bands
                        .ok_or_else(|| {
                            PyTypeError::new_err(
                                "CrossSection requires `bands` (or gdsfactory 9's `sections=`)",
                            )
                        })?
                        .into_iter()
                        .map(|(Layer(layer, datatype), min, max)| ((layer, datatype), min, max))
                        .collect(),
                    core_bands,
                    radius_min,
                    None,
                )
            };
        let domain = if let Some(value) = domain.as_deref() {
            domain_from_py(value)?
        } else if let Some(value) = port_type {
            domain_from_port_types(py, &[value], 1)?
        } else if let Some(values) = port_types.as_deref() {
            domain_from_port_types(py, values, 1)?
        } else if let Some(values) = section_port_types.as_deref() {
            domain_from_port_types(py, values, 1)?
        } else {
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyUserWarning>().into_any(),
                c"CrossSection created without `domain=` (defaulting to 'unspecified'); pass `domain='optical'`, `domain='electrical'`, or `domain='unspecified'` explicitly",
                1,
            )?;
            gdsf_sdk::gdsf_types::PortDomain::Unspecified
        };
        let bands = bands
            .into_iter()
            .map(|((layer, datatype), min, max)| {
                Ok(Band::new(
                    layer,
                    datatype,
                    dbu_of(grid(), "band extent", min)?,
                    dbu_of(grid(), "band extent", max)?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut core_bands = core_bands;
        core_bands.sort_unstable();
        core_bands.dedup();
        if core_bands.is_empty() || core_bands.iter().any(|&index| index >= bands.len()) {
            return Err(PyValueError::new_err(
                "core_bands must be non-empty and index existing bands",
            ));
        }
        let mut simplify = simplify
            .unwrap_or_default()
            .into_iter()
            .map(|(band, tolerance)| {
                if band >= bands.len() {
                    return Err(PyValueError::new_err(format!(
                        "simplify names band {band}, but the profile has {} bands",
                        bands.len()
                    )));
                }
                Ok((band, i64::from(dbu_of(grid(), "simplify", tolerance)?)))
            })
            .collect::<PyResult<Vec<_>>>()?;
        // Canonical: one entry per band, in band order, none at zero.
        simplify.retain(|&(_, tolerance)| tolerance > 0);
        simplify.sort_unstable();
        simplify.dedup_by_key(|&mut (band, _)| band);
        Ok(CrossSection {
            units: grid(),
            inner: ModelCrossSection {
                name,
                bands,
                core_bands,
                radius_min: i64::from(dbu_of(grid(), "radius_min", radius_min)?),
                domain,
                simplify,
            },
            revision: 0,
            artifact_key: 0,
            frozen: None,
            reference: None,
        })
    }

    /// The physical domain its ports inherit: `"optical"`, `"electrical"` or
    /// `"unspecified"`.
    #[getter]
    fn domain(&self) -> &'static str {
        self.inner.domain.name()
    }

    /// The per-band simplification tolerances `(band, microns)` every
    /// extrusion of the profile applies by default.
    #[getter]
    fn simplify(&self) -> Vec<(usize, f64)> {
        self.inner
            .simplify
            .iter()
            .map(|&(band, tolerance)| (band, um(self.units, tolerance)))
            .collect()
    }

    /// Detach from the recipe, keeping physical values and optional history.
    fn freeze(&self) -> PyResult<Self> {
        Ok(Self::frozen(self.units, self.physical()?))
    }

    /// The internal typed representation of a value in a parameter tree.
    fn _literal_reference(&self) -> PyResult<ReferenceOutput> {
        let spec = gdsf_sdk::gdsf_types::CrossSectionSpec::Literal {
            dbu_m: self.units.db_in_meters,
            profile: self.physical()?,
        };
        Ok(ReferenceOutput::new(
            &spec.reference(),
            ParameterReferenceKind::CrossSection,
        ))
    }

    /// A JSON-compatible literal on the current database grid.
    fn to_literal(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let spec = gdsf_sdk::gdsf_types::CrossSectionSpec::Literal {
            dbu_m: self.units.db_in_meters,
            profile: self.physical()?,
        };
        let param = gdsf_sdk::gdsf_types::CircuitParam(ParamValue::CrossSection(spec.reference()));
        let json =
            serde_json::to_string(&param).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(py
            .import("json")?
            .call_method1("loads", (json,))?
            .cast_into::<pyo3::types::PyDict>()?
            .unbind())
    }

    /// The definition reference this profile was realized from, if any.
    #[getter]
    fn reference(&self) -> Option<ReferenceOutput> {
        self.reference
            .as_ref()
            .map(|reference| ReferenceOutput::new(reference, ParameterReferenceKind::CrossSection))
    }

    /// Publish a distinct value: a wrapper may return its argument or
    /// another factory's result, neither of which belongs to this call.
    #[pyo3(signature=(name,value,revision,key=0))]
    fn _published(&self, name: String, value: ReferenceInput, revision: u64, key: u64) -> Self {
        let mut profile = self.clone();
        profile.inner.name = name;
        let reference = value.into_reference();
        profile.frozen = None;
        profile.artifact_key = key;
        profile.reference = Some(reference);
        profile.revision = revision;
        profile
    }

    /// The fingerprint of the factory revision that made it, 0 when none did:
    /// an object made by a revision the process no longer declares is refused
    /// as a parameter.
    #[getter]
    fn revision(&self) -> u64 {
        self.revision
    }

    #[getter]
    fn _artifact_key(&self) -> u64 {
        self.artifact_key
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// The minimum bend radius the profile supports, in microns.
    #[getter]
    fn radius_min(&self) -> f64 {
        um(self.units, self.inner.radius_min)
    }

    /// Indices of `cores` in `bands()`, in band order.
    #[getter]
    fn core_bands(&self) -> Vec<usize> {
        self.inner.core_bands.clone()
    }

    /// The first designated core as `((layer, datatype), min, max)` in microns.
    #[getter]
    fn core(&self) -> PyResult<BandUm> {
        self.inner
            .core()
            .as_ref()
            .map(|b| band_um(self.units, b))
            .ok_or_else(|| PyValueError::new_err("cross-section has no core band"))
    }

    /// All designated core bands in profile order, in the format of `bands()`.
    #[getter]
    fn cores(&self) -> Vec<BandUm> {
        self.inner
            .core_bands
            .iter()
            .map(|&i| band_um(self.units, &self.inner.bands[i]))
            .collect()
    }

    /// All non-core bands in profile order, including cladding bands when present.
    #[getter]
    fn auxiliary_bands(&self) -> Vec<BandUm> {
        self.inner
            .bands
            .iter()
            .enumerate()
            .filter(|(i, _)| self.inner.core_bands.binary_search(i).is_err())
            .map(|(_, band)| band_um(self.units, band))
            .collect()
    }

    /// gdsfactory's `CrossSection.layer`: the core band's `(layer, datatype)`.
    #[getter]
    fn layer(&self) -> Option<(i16, i16)> {
        self.inner.core().map(|band| (band.layer, band.datatype))
    }

    /// The reference a port on this profile names, as its kind-tagged dict:
    /// the factory reference, or the built-in from the core band.
    fn port_reference(&self) -> ReferenceOutput {
        ReferenceOutput::new(
            &self.port_reference_model(),
            ParameterReferenceKind::CrossSection,
        )
    }

    /// The bands as `((layer, datatype), min, max)` tuples, in microns.
    fn bands(&self) -> Vec<BandUm> {
        self.inner
            .bands
            .iter()
            .map(|b| band_um(self.units, b))
            .collect()
    }

    /// Whether the profile is asymmetric, by gdsfactory's predicate: the core's edges mirror each other and every band
    /// has its mirror present. The start port of an extrusion of an asymmetric
    /// profile carries `mirror=True`.
    ///
    fn is_asymmetric(&self) -> bool {
        self.inner.is_asymmetric()
    }

    /// gdsfactory's `CrossSection.get_sections`: its bands, in order.
    fn get_sections(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sections: Vec<((i16, i16), f64, f64)> = self
            .inner
            .bands
            .iter()
            .map(|b| band_um(self.units, b))
            .collect();
        views::sections(py, sections)
    }

    /// gdsfactory's `CrossSection.width`: the core band's width, in microns
    /// (0 when the profile has no core).
    #[getter]
    fn width(&self) -> f64 {
        self.inner
            .core()
            .map_or(0.0, |band| um(self.units, band.max - band.min))
    }
}

/// A band as Python sees it: its layer pair and extents in microns.
type BandUm = ((i16, i16), f64, f64);

fn band_um(units: Units, band: &Band) -> BandUm {
    (
        (band.layer, band.datatype),
        um(units, band.min),
        um(units, band.max),
    )
}

/// Micron points from Python as database-unit points.
fn dbu_points(
    units: Units,
    what: &str,
    points: PyArrayLike2<'_, f64, AllowTypeChange>,
) -> PyResult<Vec<[i32; 2]>> {
    let points = points.as_array();
    if points.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "{what}s must have shape (N, 2), got {:?}",
            points.shape()
        )));
    }
    points
        .outer_iter()
        .map(|point| dbu_point(units, what, (point[0], point[1])))
        .collect()
}

/// Sweeps a cross-section along a polyline, adding its geometry and ports to
/// `component`. `points` are `(x, y)` vertices in microns;
/// `ports` names the core group's port at each end, `extra_ports` adds a port
/// on a chosen band (`(band index, start name, end name)`), and `simplify`
/// gives a band index a tolerance (microns) its offset polylines are simplified
/// at.
///
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (component, cross_section, points, ports = Some(("o1".to_owned(), "o2".to_owned())), extra_ports = None, simplify = None, insets = None, angles = None, exact = None, band_offsets = None, profiles = None, port_types = None))]
fn extrude<'py>(
    py: Python<'py>,
    component: &mut Component,
    cross_section: &CrossSection,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    ports: Option<(String, String)>,
    extra_ports: Option<std::collections::BTreeMap<usize, (String, String)>>,
    simplify: Option<std::collections::BTreeMap<usize, f64>>,
    insets: Option<std::collections::BTreeMap<usize, (f64, f64)>>,
    angles: Option<(f64, f64)>,
    exact: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    band_offsets: Option<BandOffsets>,
    profiles: Option<(Py<PyAny>, Py<PyAny>)>,
    port_types: Option<std::collections::BTreeMap<String, String>>,
) -> PyResult<()> {
    component.require_editable()?;
    same_grid(component.inner.units(), cross_section.units)?;
    let path = dbu_points(component.inner.units(), "extrusion point", points)?;
    let ports = ports
        .as_ref()
        .map(|(start, end)| (start.as_str(), end.as_str()));
    let extra: Vec<(usize, &str, &str)> = extra_ports
        .as_ref()
        .map(|map| {
            map.iter()
                .map(|(band, (start, end))| (*band, start.as_str(), end.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let simplify: Vec<(usize, f64)> = simplify
        .as_ref()
        .map(|map| {
            map.iter()
                .map(|(band, tolerance)| {
                    Ok((
                        *band,
                        f64::from(dbu_of(
                            component.inner.units(),
                            "simplify tolerance",
                            *tolerance,
                        )?),
                    ))
                })
                .collect::<PyResult<Vec<(usize, f64)>>>()
        })
        .transpose()?
        .unwrap_or_default();
    // An inset is a distance along the path, in microns, for a band's start and
    // end ports (gdsfactory's `extrude(insets=...)`).
    let insets: Vec<(usize, f64, f64)> = insets
        .as_ref()
        .map(|map| {
            map.iter()
                .map(|(band, (start, end))| {
                    Ok((
                        *band,
                        f64::from(dbu_of(component.inner.units(), "inset", *start)?),
                        f64::from(dbu_of(component.inner.units(), "inset", *end)?),
                    ))
                })
                .collect::<PyResult<Vec<(usize, f64, f64)>>>()
        })
        .transpose()?
        .unwrap_or_default();
    // The inset walk compares against distances in database units, so the exact
    // polyline is converted to them — as floats, keeping the sub-grid detail the
    // walk needs.
    let exact = exact
        .map(|points| {
            let dbu = 1.0 / component.inner.units().dbu_to_um(1);
            points
                .as_array()
                .rows()
                .into_iter()
                .map(|row| [row[0] * dbu, row[1] * dbu])
                .collect::<Vec<[f64; 2]>>()
        })
        .unwrap_or_default();
    // A width/offset function gives every point its own band edges, in microns.
    let band_offsets: Vec<(usize, Vec<f64>, Vec<f64>)> = band_offsets
        .as_ref()
        .map(|map| {
            map.iter()
                .map(|(band, (near, far))| {
                    if *band >= cross_section.inner.bands.len()
                        || near.len() != path.len() || far.len() != path.len() {
                        return Err(PyValueError::new_err(format!(
                            "band {band}: expected a valid band and one sample per edge per path point"
                        )));
                    }
                    let near: Vec<f64> = near
                        .iter()
                        .map(|value| dbu_of(component.inner.units(),"band offset", *value).map(f64::from))
                        .collect::<PyResult<Vec<f64>>>()?;
                    let far: Vec<f64> = far
                        .iter()
                        .map(|value| dbu_of(component.inner.units(),"band offset", *value).map(f64::from))
                        .collect::<PyResult<Vec<f64>>>()?;
                    Ok((*band, near, far))
                })
                .collect::<PyResult<Vec<(usize, Vec<f64>, Vec<f64>)>>>()
        })
        .transpose()?
        .unwrap_or_default();
    let main = cross_section.physical()?;
    let endpoints = match &profiles {
        Some((start, end)) => Some((
            physical_cross_section(py, start.bind(py), component.inner.units())?,
            physical_cross_section(py, end.bind(py), component.inner.units())?,
        )),
        None => None,
    };
    component
        .inner
        .extrude(
            &path,
            &cross_section.inner,
            ports,
            &extra,
            &simplify,
            &insets,
            angles,
            (!exact.is_empty()).then_some(exact.as_slice()),
            &band_offsets,
            Some(
                endpoints
                    .as_ref()
                    .map_or((&main, &main), |(start, end)| (start, end)),
            ),
        )
        .map_err(component_error)?;
    if let Some(port_types) = port_types {
        for (name, port_type) in port_types {
            component.inner.set_port_type(&name, &port_type);
        }
    }
    Ok(())
}

/// The Ramer–Douglas–Peucker simplification of a polyline.
///
/// `points` are `(x, y)` vertices in microns and `tolerance` is in microns;
/// the endpoints are always kept. An open polyline cannot self-intersect, so
/// there is no further topology to preserve; simplifying a closed boundary is
/// not offered.
///
#[pyfunction]
fn simplify<'py>(
    py: Python<'py>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = points.as_array();
    if points.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "points must have shape (N, 2), got {:?}",
            points.shape()
        )));
    }
    let points: Vec<[f64; 2]> = points
        .outer_iter()
        .map(|point| [point[0], point[1]])
        .collect();
    let simplified = gdsf_sdk::gdsf_types::simplify(&points, tolerance);
    let len = simplified.len();
    let flat = simplified.into_iter().flatten().collect();
    Ok(Array2::from_shape_vec((len, 2), flat)
        .expect("two coordinates per simplified point")
        .into_pyarray(py))
}

/// The built-in one-band cross-section: a `width`-wide waveguide on the layer
/// pair `(layer, datatype)`, snapped to an even span in database units.
///
/// It names the reserved `gdsf.builtin.rect` profile. The
/// band is `((layer, datatype), -width/2, width/2)`. `width` is in microns; the
/// reference names it in database units, since a reference is an identity, not
/// a coordinate.
#[pyfunction]
#[pyo3(signature = (layer, width))]
fn rect(layer: Layer, width: f64) -> PyResult<CrossSection> {
    let Layer(layer, datatype) = layer;
    let width = width_dbu(grid(), width)?;
    let half = width / 2;
    Ok(CrossSection {
        units: grid(),
        inner: ModelCrossSection {
            name: "rect".to_owned(),
            bands: vec![Band::new(layer, datatype, -half, width - half)],
            core_bands: vec![0],
            radius_min: 0,
            domain: gdsf_sdk::gdsf_types::PortDomain::Unspecified,
            simplify: Vec::new(),
        },
        revision: 0,
        artifact_key: 0,
        frozen: None,
        reference: Some(Reference::builtin(layer, datatype, width)),
    })
}

/// gdsfactory's `boolean(a, b, operation="not", layer=…, layer1=…,
/// layer2=…)`: the boundaries of `a` on `layer1` (all layers when absent)
/// combined with those of `b` on `layer2` (the same layer when absent), written
/// on `layer` (the result's own layer when absent). Operations: not, and, or, xor.
///
#[pyfunction]
#[pyo3(signature = (a, b, operation = "not", layer = None, layer1 = None, layer2 = None))]
fn boolean(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    operation: &str,
    layer: Option<ComponentLayer>,
    layer1: Option<ComponentLayer>,
    layer2: Option<ComponentLayer>,
) -> PyResult<Component> {
    use gdsf_sdk::boolean::Op;
    let op = match operation {
        "not" => Op::Not,
        "and" => Op::And,
        "or" => Op::Or,
        "xor" => Op::Xor,
        other => {
            return Err(PyValueError::new_err(format!(
                "gdsfactory.boolean: operation {other:?} is not supported"
            )));
        }
    };
    let a = geometry_operand(a, "boolean")?;
    let b = geometry_operand(b, "boolean")?;
    same_grid(a.inner.units(), b.inner.units())?;
    let result = gdsf_sdk::boolean::combine_components(
        &a.inner,
        &b.inner,
        op,
        layer1
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
        layer2
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
        layer
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
    );
    Ok(a.on_process(result))
}

/// Return whole merged islands of a matching a spatial relation to b.
/// "overlapping" requires shared area, "interacting" includes edge or point
/// contact, and "inside" requires full coverage, including equal boundaries.
/// Point-connected shapes form one island. invert keeps nonmatching islands.
/// layer1 and layer2 select source and mask layers; layer remaps the output.
#[pyfunction]
#[pyo3(signature = (a, b, relation = "overlapping", layer = None, layer1 = None, layer2 = None, invert = false))]
fn select(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    relation: &str,
    layer: Option<ComponentLayer>,
    layer1: Option<ComponentLayer>,
    layer2: Option<ComponentLayer>,
    invert: bool,
) -> PyResult<Component> {
    use gdsf_sdk::boolean::Relation;
    let relation = match relation {
        "interacting" => Relation::Interacting,
        "overlapping" => Relation::Overlapping,
        "inside" => Relation::Inside,
        other => return Err(PyValueError::new_err(format!(
            "gdsfactory.select: unknown relation {other:?}; expected 'overlapping', 'interacting' or 'inside'"
        ))),
    };
    let a = geometry_operand(a, "select")?;
    let b = geometry_operand(b, "select")?;
    same_grid(a.inner.units(), b.inner.units())?;
    Ok(a.on_process(gdsf_sdk::boolean::select_components(
        &a.inner,
        &b.inner,
        relation,
        layer1
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
        layer2
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
        layer
            .map(|l| l.resolve(&a))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
        invert,
    )))
}

/// Resolve both selection and Boolean operands in placed coordinates.
fn geometry_operand(operand: &Bound<'_, PyAny>, function: &str) -> PyResult<Component> {
    if let Ok(component) = operand.extract::<PyRef<'_, Component>>() {
        let inner = component.inner.clone();
        if inner.instances().is_empty() {
            return Ok(component.on_process(inner));
        }
        // Both operations read local boundaries, so a component that
        // places children is flattened first, as gdsfactory9 recurses
        // (`begin_shapes_rec`). A reference that cannot be resolved is
        // a **hard error**: a placement is either a declared/stored cell or an
        // in-memory child, so a dangling SRef/ARef must not pass silently.
        let flat = boolean_flatten(operand.py(), &inner, component.store_path.as_deref())?;
        return Ok(component.on_process(flat));
    }
    if let Ok(instance) = operand.extract::<PyRef<'_, Instance>>() {
        let py = operand.py();
        let component = Instance::to_component(instance, py, 0)?;
        let borrowed = component.bind(py).borrow();
        return Ok(borrowed.on_process(borrowed.inner.clone()));
    }
    Err(PyTypeError::new_err(format!(
        "gdsfactory.{function}: an operand must be a Component or an Instance"
    )))
}

/// `component` flattened for a `boolean` operand: from the running build and the
/// store when one is open, else from the component's remembered cells.
///
/// A reference that cannot be resolved is **an error**, not a silent drop: a
/// placement is either a declared/stored cell or an in-memory child, so a
/// dangling SRef/ARef cannot be created and is raised when it is met.
fn boolean_flatten(
    py: Python<'_>,
    component: &gdsf_sdk::Component,
    store_path: Option<&str>,
) -> PyResult<gdsf_sdk::Component> {
    let session = current::session_for_path(py, store_path, component.units())?;
    if let Some(session) = session {
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        let flat = store
            .flatten(&building.build, component, false)
            .map_err(to_py)?;
        drop(building);
        return Ok(flat);
    }
    let memory = component.in_memory().clone();
    let mut flat = component.clone();
    flat.flatten_with(
        &mut |name: &str| {
            memory
                .get(name)
                .cloned()
                .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
        },
        false,
    )
    .map_err(to_py)?;
    Ok(flat)
}

/// The union of a component's boundaries: every boundary on
/// each layer (or on `layer` when given) is merged, so abutting pieces weld
/// and overlaps are removed. A polygon with a hole is triangulated as
/// [`boolean`] triangulates one.
///
#[pyfunction]
#[pyo3(signature = (component, layer = None))]
fn merge(component: PyRef<Component>, layer: Option<ComponentLayer>) -> PyResult<Component> {
    let result = gdsf_sdk::boolean::union(
        &component.inner,
        layer
            .map(|l| l.resolve(&component))
            .transpose()?
            .map(|Layer(layer, datatype)| (layer, datatype)),
    );
    Ok(component.on_process(result))
}

#[pyfunction]
fn qr_matrix<'py>(py: Python<'py>, data: &str) -> Bound<'py, PyArray2<bool>> {
    let matrix = gdsf_sdk::gdsf_qr::matrix(data);
    let rows = matrix.len();
    let columns = matrix.first().map_or(0, Vec::len);
    let values = matrix.into_iter().flatten().collect();
    Array2::from_shape_vec((rows, columns), values)
        .expect("QR matrix rows have one width")
        .into_pyarray(py)
}

/// gdsfactory's `text_freetype`: `text` at `size` microns, aligned per
/// `justify`, on `layer` (default `(1, 0)`), rendered with the bundled OCR-A
/// (John Sauter's public-domain font, not gdsfactory's proprietary Monotype one)
/// and its glyph holes cut.
///
#[pyfunction]
#[pyo3(signature = (text = "a", size = 10.0, justify = "left", layer = None, font = None))]
fn text_freetype(
    text: &str,
    size: f64,
    justify: &str,
    layer: Option<Layer>,
    font: Option<Vec<u8>>,
) -> PyResult<Component> {
    let justify = match justify {
        "left" => gdsf_sdk::gdsf_fonts::Justify::Left,
        "center" => gdsf_sdk::gdsf_fonts::Justify::Center,
        "right" => gdsf_sdk::gdsf_fonts::Justify::Right,
        other => {
            return Err(PyValueError::new_err(format!(
                "justify = {other:?} not in ('left', 'center', 'right')"
            )))
        }
    };
    let Layer(layer, datatype) = layer.unwrap_or(Layer(1, 0));
    // `font` is the raw bytes of a TrueType font; `None` is the bundled
    // public-domain OCR-A, standing in for gdsfactory's default font (its
    // `PATH.font_ocr` is not a gdsfactory10 name).
    let font_bytes: &[u8] = font.as_deref().unwrap_or(gdsf_sdk::gdsf_fonts::OCR_A);
    let inner =
        gdsf_sdk::text::text_freetype(font_bytes, text, size, justify, (layer, datatype), grid())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(Component {
        technology: None,
        inner,
        settings: Params::new(),
        derived_from: None,
        routes: None,
        store_path: current::current_store_path(),
    })
}

/// The built-in profile a `gdsf.builtin.rect` reference names, rebuilt by
/// `gdsf-types`' `builtin_profile` from the reference's database-unit numbers.
#[pyfunction]
fn builtin_cross_section(reference: ReferenceInput) -> PyResult<CrossSection> {
    let reference = reference.into_reference();
    if let Some(ParamValue::Float(dbu)) = reference.params.get("dbu_m") {
        if *dbu != grid().db_in_meters {
            return Err(PyValueError::new_err("incompatible profile grid"));
        }
    }
    let inner = gdsf_sdk::gdsf_types::builtin_profile(&reference).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{} is not a built-in cross-section reference",
            reference.summary()
        ))
    })?;
    let origin = match reference.params.get("origin") {
        Some(ParamValue::Str(s)) => ProfileOrigin::try_from(s.clone()).ok(),
        _ => None,
    };
    let label = inner.name.clone();
    Ok(CrossSection::frozen(
        grid(),
        Profile::new(inner, label, origin).map_err(PyValueError::new_err)?,
    ))
}

/// Rounds a micron length to the database-unit grid, exactly as every other
/// micron argument is rounded on its way into the model. Python code
/// that computes lengths (the routing materializer) snaps with this rather
/// than re-implementing the rule.
#[pyfunction]
fn snap(value: f64) -> PyResult<f64> {
    Ok(um(grid(), dbu_of(grid(), "value", value)?))
}

/// The factories this process declared, by id: the revisions every lookup
/// resolves against. Process-wide, because a declaration
/// happens at import and outlives a switch of store.
///
static DECLARED: std::sync::Mutex<std::collections::BTreeMap<DefinitionId, DefinitionMeta>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn declared(
) -> std::sync::MutexGuard<'static, std::collections::BTreeMap<DefinitionId, DefinitionMeta>> {
    DECLARED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The settings-bearing display name of a realization from its declared schema,
/// avoiding a store read when this process declared the factory.
fn declared_display_name(factory: DefinitionId, params: &Params) -> Option<String> {
    if factory == definition_id(gdsf_sdk::gdsf_types::definition::BUILTIN_IMPORT_CELL) {
        if let Some(ParamValue::Str(name)) = params.get("name") {
            return Some(name.clone());
        }
    }
    let declared = declared();
    let meta = declared.get(&factory)?;
    let order: Vec<String> = meta.params.iter().map(|param| param.name.clone()).collect();
    Some(gdsf_sdk::gdsf_types::export::parameterized_name(
        &meta.name, params, &order, None, None,
    ))
}

/// Every revision this process declared, by factory and fingerprint: a
/// wrapper stages under the revision it was declared with, even after a newer
/// declaration of the same factory.
static REVISIONS: std::sync::Mutex<
    std::collections::BTreeMap<(DefinitionId, CodeHash), std::sync::Arc<DefinitionMeta>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Revisions this process did not declare but **observed**: it fingerprinted
/// the source file a stored revision names and found that fingerprint.
static OBSERVED: std::sync::Mutex<std::collections::BTreeMap<DefinitionId, CodeHash>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// What a Python process resolves against: what it declared, over what it
/// observed, and nothing else.
fn declared_current() -> Current {
    let mut revisions: Revisions = OBSERVED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let declared = declared();
    revisions.extend(declared.values().map(|meta| (meta.id, meta.code_hash)));
    let mut current = Current::declared(revisions);
    // Declarations not yet written still canonicalize their calls.
    current.schemas = std::sync::Arc::new(declared.clone());
    current
}

/// The build in progress: how deep the factory calls are nested, and what the
/// outermost one has staged so far.
///
#[derive(Default)]
struct Building {
    // One frame per nested factory, per thread. Reads are registered
    // before parsing, so even a caught import failure is an input.
    files: Vec<Vec<FileInput>>,
    bindings: Vec<Vec<gdsf_sdk::gdsf_types::NameBinding>>,
    build: Build,
    /// The store's shared build lock, held by the outermost call until it
    /// has published, so a cleanup cannot remove what the build consumed.
    lock: Option<gdsf_sdk::BuildLock>,
}

/// One thread's [`Building`], borrowed from the session's map.
struct ThreadBuilding<'a> {
    guard: std::sync::MutexGuard<'a, std::collections::HashMap<std::thread::ThreadId, Building>>,
    id: std::thread::ThreadId,
}

impl std::ops::Deref for ThreadBuilding<'_> {
    type Target = Building;

    fn deref(&self) -> &Building {
        &self.guard[&self.id]
    }
}

impl std::ops::DerefMut for ThreadBuilding<'_> {
    fn deref_mut(&mut self) -> &mut Building {
        self.guard
            .get_mut(&self.id)
            .expect("inserted when borrowed")
    }
}

/// A concluded cell lookup: the artifact's identity, its dependency inputs,
/// the store revision and factory scope it was validated against, and the
/// complete read-only component returned for it.
struct CachedHit {
    id: u64,
    cell_name: std::sync::Arc<str>,
    deps: std::sync::Arc<ArtifactDeps>,
    revision: u64,
    scope: Option<FactoryScope>,
    component: Py<Component>,
}

fn same_scope(a: Option<&FactoryScope>, b: Option<&FactoryScope>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => {
            std::sync::Arc::ptr_eq(&a.live, &b.live) && a.origin == b.origin && a.root == b.root
        }
        (None, None) => true,
        _ => false,
    }
}

/// A handle on a `.gdsf` store, kept open for the process lifetime.
#[pyclass]
struct Session {
    project: Project,
    /// The project root the store sits in: `write_gds` reads `[project].name`
    /// from its `pyproject.toml`.
    ///
    root: std::path::PathBuf,
    /// Each thread's build.
    building: std::sync::Mutex<std::collections::HashMap<std::thread::ThreadId, Building>>,
    /// Declarations the store does not hold yet: written with the next
    /// publish.
    pending: std::sync::Mutex<Vec<DefinitionMeta>>,
    /// Bare (undeclared) cells a placed in-memory child needs, keyed by their
    /// content-addressed name: written with the next publish, in the **same**
    /// transaction as the build.
    pending_cells: std::sync::Mutex<Vec<(String, Cell)>>,
    /// Process bindings declared but not yet held by the store: written with
    /// the next publish, in the **same** transaction as the build that uses
    /// them, rather than in a commit of their own.
    pending_contexts: std::sync::Mutex<Vec<PendingContext>>,
    technologies: std::sync::Mutex<std::collections::HashMap<u64, std::sync::Arc<Py<PyAny>>>>,
    /// The gdsfactory name of a stored realization, by content key: derived once, from data the store cannot change.
    ///
    display_names: std::sync::Mutex<std::collections::HashMap<u64, String>>,
    /// The store's grid: the units it recorded, or the declared grid it was
    /// seeded with. It becomes the process grid when the session is made
    /// current.
    ///
    units: Units,
    /// The store's directory, as opened.
    path: String,
    /// Computed hulls of immutable stored cells, shared by lookup hits.
    hull_cache: gdsf_sdk::HullCache,
    /// Completed lookup hits, keyed by factory, revision and call key.
    lookup_cache: std::sync::Mutex<std::collections::HashMap<(DefinitionId, u64, u64), CachedHit>>,
    /// Resolved summaries of immutable stored cells, shared by lookup hits
    /// and placed references.
    instance_summaries: gdsf_sdk::InstanceSummaryCache,
}

/// A declared process binding the store does not hold yet: the binding and
/// the structures it names, as `(kind, fingerprint, postcard bytes)`.
#[derive(Clone)]
struct PendingContext {
    id: u64,
    record: gdsf_sdk::gdsf_types::ContextRecord,
    process: Vec<(gdsf_sdk::gdsf_types::ProcessKind, u64, Vec<u8>)>,
}

impl Session {
    // A historical read must not regenerate a cache, register the current
    // interpreter's definitions or replace its active project.
    fn reader(path: &str) -> PyResult<Self> {
        let project = Project::open(path).map_err(to_py)?;
        let units = project.session().map_err(to_py)?.units().map_err(to_py)?;
        Ok(Self::from_project(path, project, units))
    }

    fn from_project(path: &str, project: Project, units: Units) -> Self {
        Self {
            project,
            root: std::path::Path::new(path)
                .parent()
                .map_or_else(std::path::PathBuf::new, std::path::Path::to_path_buf),
            building: std::sync::Mutex::new(std::collections::HashMap::new()),
            pending: std::sync::Mutex::new(Vec::new()),
            pending_cells: std::sync::Mutex::new(Vec::new()),
            pending_contexts: std::sync::Mutex::new(Vec::new()),
            technologies: Default::default(),
            display_names: std::sync::Mutex::new(std::collections::HashMap::new()),
            units,
            path: path.to_owned(),
            hull_cache: Default::default(),
            lookup_cache: Default::default(),
            instance_summaries: Default::default(),
        }
    }

    /// A stored cell by name, with the settings its artifact recorded: the
    /// parameters the factory was called with. A cell
    /// with no artifact has no settings.
    ///
    fn load_with_settings(&self, name: &str) -> PyResult<Option<Component>> {
        let Some(mut component) = self.load_component(name)? else {
            return Ok(None);
        };
        let key = component.inner.key();
        if key != 0 {
            let staged = self
                .building()
                .build
                .get(CellKey(key))
                .map(|s| s.artifact.clone());
            let artifact = match staged {
                Some(artifact) => Some(artifact),
                None => self
                    .project
                    .session()
                    .map_err(to_py)?
                    .artifact(CellKey(key))
                    .map_err(to_py)?,
            };
            if let Some(artifact) = artifact {
                if component.inner.factory_name()
                    == gdsf_sdk::gdsf_types::definition::BUILTIN_IMPORT_CELL
                {
                    component.inner.set_reference(Some(Reference::new(
                        gdsf_sdk::gdsf_types::definition::BUILTIN_IMPORT_CELL,
                        artifact.params.clone(),
                    )));
                }
                component.settings = artifact.params;
            }
        }
        Ok(Some(component))
    }

    /// Queues a bare (undeclared) cell to be written with the next publish,
    /// under its content-addressed name, so it lands in the build's one write. Deduped by name, and skipped when the store already
    /// holds it.
    ///
    fn queue_cell(&self, name: &str, cell: &Cell) {
        {
            let cells = self
                .pending_cells
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cells.iter().any(|(queued, _)| queued == name) {
                return;
            }
        }
        if self.load_cell(name).is_some() {
            return;
        }
        let mut cell = cell.clone();
        cell.name = name.to_owned();
        self.pending_cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((name.to_owned(), cell));
    }

    /// A cell by name: the build's staged cells first, then the store — a
    /// process reads its own unpublished writes.
    fn load_cell(&self, name: &str) -> Option<Cell> {
        self.load_cell_in(None, name)
    }

    fn load_cell_in(&self, session: Option<&gdsf_sdk::Session<'_>>, name: &str) -> Option<Cell> {
        if let Some((_, key)) = gdsf_sdk::gdsf_types::parse_cell_name(name) {
            let building = self.building();
            if let Some(cell) = building
                .build
                .get(key)
                .and_then(|staged| staged.cell.as_ref())
                .filter(|cell| cell.name == name)
            {
                return Some(cell.clone());
            }
        }
        // A bare child queued for the next publish is readable now, so a
        // circuit projection or flatten sees it.
        if let Some(cell) = self
            .pending_cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|(queued, _)| queued == name)
            .map(|(_, cell)| cell.clone())
        {
            return Some(cell);
        }
        match session {
            Some(session) => session.cell(name).ok().flatten(),
            None => self.project.session().ok()?.cell(name).ok()?,
        }
    }

    fn clear_lookup_cache(&self) {
        let old = {
            let mut cache = self
                .lookup_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *cache)
        };
        drop(old);
    }

    fn cached_hit(
        &self,
        py: Python<'_>,
        session: &gdsf_sdk::Session<'_>,
        key: &(DefinitionId, u64, u64),
        revision: u64,
    ) -> PyResult<Option<Py<Component>>> {
        let entry = {
            let cache = self
                .lookup_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.get(key).map(|cached| {
                (
                    cached.id,
                    cached.cell_name.clone(),
                    cached.deps.clone(),
                    cached.revision,
                    cached.scope.clone(),
                    cached.component.clone_ref(py),
                )
            })
        };
        let Some((id, cell_name, deps, cached_revision, cached_scope, component)) = entry else {
            return Ok(None);
        };
        let staged = self.building().build.get(CellKey(id)).is_some();
        let scope = session.current().factory_scope.clone();
        // A validated hit stays valid while the store snapshot, the factory
        // scope and the process's declared revisions are unchanged: the cache
        // is cleared whenever a declaration changes. Files are external to the
        // store and checked on every hit.
        if !staged
            && deps.files.is_empty()
            && cached_revision == revision
            && same_scope(cached_scope.as_ref(), scope.as_ref())
        {
            return Ok(Some(component));
        }
        let live = if staged {
            true
        } else {
            session.artifact_exists(CellKey(id)).map_err(to_py)?
                && session.cell_exists(&cell_name).map_err(to_py)?
        };
        let current = live && session.dependencies_are_current(&deps).map_err(to_py)?;
        if !current {
            let removed = self
                .lookup_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(key);
            drop(removed);
            return Ok(None);
        }
        if !staged {
            let mut cache = self
                .lookup_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cached) = cache.get_mut(key) {
                if cached.id == id {
                    cached.revision = revision;
                    cached.scope = scope;
                }
            }
        }
        Ok(Some(component))
    }

    fn store_cached_hit(&self, key: (DefinitionId, u64, u64), entry: CachedHit) {
        let mut cache = self
            .lookup_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = if cache.len() >= 2048 {
            Some(std::mem::take(&mut *cache))
        } else {
            None
        };
        cache.insert(key, entry);
        drop(cache);
        drop(old);
    }

    /// The circuit a stored or staged realization carries, if any.
    fn load_circuit_for(&self, name: &str) -> Option<gdsf_sdk::gdsf_types::RecordedCircuit> {
        let (_, key) = gdsf_sdk::gdsf_types::parse_cell_name(name)?;
        let staged = self
            .building()
            .build
            .get(key)
            .and_then(|staged| staged.artifact.circuit.clone());
        if staged.is_some() {
            return staged;
        }
        self.project
            .session()
            .ok()?
            .artifact(key)
            .ok()
            .flatten()?
            .circuit
    }

    /// The calling thread's build.
    fn building(&self) -> ThreadBuilding<'_> {
        let mut guard = self
            .building
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = std::thread::current().id();
        guard.entry(id).or_default();
        ThreadBuilding { guard, id }
    }

    /// Publishes `build` with the pending registrations, in one transaction;
    /// nothing at all when both are empty.
    fn publish(&self, build: &Build) -> PyResult<()> {
        self.try_publish(build).map_err(to_py)
    }

    /// [`Session::publish`], keeping the pending registrations when the
    /// transaction fails, so a refused build never loses them.
    fn try_publish(&self, build: &Build) -> Result<(), gdsf_sdk::SdkError> {
        let pending = std::mem::take(
            &mut *self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        // The bare children of what this build placed, already content-addressed
        // and deduped; the ones the store already holds are dropped. Written in
        // the same transaction as the build
        let pending_cells: Vec<(String, Cell)> = std::mem::take(
            &mut *self
                .pending_cells
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        // The store's copy wins: a child already written is dropped. The lock
        // is released above, before `load_cell` takes it again.
        let pending_cells: Vec<(String, Cell)> = pending_cells
            .into_iter()
            .filter(|(name, _)| self.load_cell(name).is_none())
            .collect();
        let pending_contexts: Vec<PendingContext> = std::mem::take(
            &mut *self
                .pending_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        if build.is_empty()
            && pending.is_empty()
            && pending_cells.is_empty()
            && pending_contexts.is_empty()
        {
            return Ok(());
        }
        let result = (|| {
            let mut txn = self.project.transaction()?;
            for meta in &pending {
                txn.register(meta)?;
            }
            for context in &pending_contexts {
                for (kind, fingerprint, bytes) in &context.process {
                    txn.put_process(*kind, *fingerprint, bytes)?;
                }
                txn.put_context(gdsf_sdk::gdsf_types::ContextId(context.id), &context.record)?;
            }
            for (_, cell) in &pending_cells {
                txn.save_cell(cell)?;
            }
            txn.publish(build)?;
            txn.commit()
        })();
        if result.is_err() {
            let mut kept = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let later = std::mem::take(&mut *kept);
            *kept = pending;
            kept.extend(later);
            let mut kept_cells = self
                .pending_cells
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let later_cells = std::mem::take(&mut *kept_cells);
            *kept_cells = pending_cells;
            kept_cells.extend(later_cells);
            let mut kept_contexts = self
                .pending_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let later_contexts = std::mem::take(&mut *kept_contexts);
            *kept_contexts = pending_contexts;
            kept_contexts.extend(later_contexts);
        }
        result
    }

    /// Publishes what declarations left for later (`build`): on its own, so it
    /// cannot fail an unrelated build. If a cleanup has since removed what it
    /// depends on it is dropped — a later declaration builds it again — and
    /// the pending registrations are still written.
    fn publish_leftovers(&self, build: &Build) -> PyResult<()> {
        // If the check itself fails, publish them all: the publish re-checks.
        let stale = self
            .project
            .session()
            .and_then(|session| session.stale_staged(build))
            .unwrap_or_default();
        let build = build.without(&stale);
        match self.try_publish(&build) {
            // A cleanup between the check and the publish (no lock is held
            // here): drop them all.
            Err(gdsf_sdk::SdkError::ForeignReference(_)) => self.publish(&Build::new()),
            other => other.map_err(to_py),
        }
    }

    fn declared_meta(name: &str, code_hash: u64) -> PyResult<std::sync::Arc<DefinitionMeta>> {
        REVISIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(definition_id(name), CodeHash(code_hash)))
            .cloned()
            .ok_or_else(|| PyValueError::new_err(format!("factory {name:?} was not declared")))
    }

    /// A session resolving with `name` at `code_hash`: the calling wrapper's
    /// own revision, which an old function object keeps after a reload.
    fn session_for(
        &self,
        name: &str,
        code_hash: u64,
        context: u64,
    ) -> PyResult<gdsf_sdk::Session<'_>> {
        let current = self.project.current();
        let id = definition_id(name);
        let mut own = Current {
            factory_scope: Some(current::factory_scope()?),
            revisions: current.revisions.clone(),
            fallback_to_latest: current.fallback_to_latest,
            schemas: current.schemas.clone(),
            context: ContextId(context),
        };
        if current.revisions.get(&id) != Some(&CodeHash(code_hash)) {
            std::sync::Arc::make_mut(&mut own.revisions).insert(id, CodeHash(code_hash));
            if let Ok(meta) = Self::declared_meta(name, code_hash) {
                std::sync::Arc::make_mut(&mut own.schemas).insert(id, (*meta).clone());
            }
        }
        // The context is the implicit argument of every call this session
        // resolves: a flavor's cells never see another's.
        self.project
            .session_with(std::sync::Arc::new(own))
            .map_err(to_py)
    }

    fn record_binding(&self, binding: gdsf_sdk::gdsf_types::NameBinding) {
        if let Some(frame) = self.building().bindings.last_mut() {
            frame.push(binding);
        }
    }

    /// The gdsfactory name for a realization whose artifact is already in hand.
    fn display_name_for(
        &self,
        session: &gdsf_sdk::Session<'_>,
        key: u64,
        factory: DefinitionId,
        params: &Params,
    ) -> PyResult<Option<String>> {
        if let Some(name) = self
            .display_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Some(name.clone()));
        }
        let name = match declared_display_name(factory, params) {
            Some(name) => Some(name),
            None => {
                let name = session.display_name(CellKey(key)).map_err(to_py)?;
                match name {
                    Some(name) => Some(name),
                    None => self.staged_display_name(key)?,
                }
            }
        };
        if let Some(name) = &name {
            self.display_names
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key, name.clone());
        }
        Ok(name)
    }

    fn lookup_hit(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<Option<HeadHit>> {
        let session = self.session_for(name, code_hash, context)?;
        let building = self.building();
        session
            .lookup_head(&building.build, definition_id(name), &params_from(params))
            .map_err(to_py)
    }

    /// Stages `output` in the current build — or, outside one, in a build of
    /// its own that is published at once.
    #[allow(clippy::too_many_arguments)]
    fn stage_output(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        output: Output,
        consumed: Vec<Consumed>,
        in_memory: &std::collections::HashMap<String, Cell>,
        settings: Option<&mut Params>,
        context: u64,
    ) -> PyResult<u64> {
        let meta = Self::declared_meta(name, code_hash)?;
        let mut keys = Vec::with_capacity(consumed.len());
        let mut revisions = Vec::new();
        for input in consumed {
            match input {
                Consumed::Artifact(key) => keys.push(CellKey(key)),
                Consumed::Revision((factory, hash)) => {
                    revisions.push((definition_id(&factory), CodeHash(hash)))
                }
            }
        }
        let params = params_from(params);
        let (stage_params, stored_settings) = if settings.is_some() {
            (params.clone(), Some(params))
        } else {
            (params, None)
        };
        let session = self.session_for(name, code_hash, context)?;
        let mut building = self.building();
        let state = &mut *building;
        let files = state.files.last().map_or(&[][..], Vec::as_slice);
        let bindings = state.bindings.last().map_or(&[][..], Vec::as_slice);
        let id = session
            .stage_with_inputs_owned(
                &mut state.build,
                &meta,
                stage_params,
                output,
                StageInputs {
                    consumed: &keys,
                    revisions: &revisions,
                    files,
                    bindings,
                },
                in_memory,
            )
            .map_err(to_py)?;
        if let (Some(settings), Some(value)) = (settings, stored_settings) {
            *settings = value;
        }
        // Name a staged artifact now: a caller asking for its display name
        // would otherwise look in the store first and only then in the build.
        let display = state.build.get(id).and_then(|staged| {
            declared_display_name(staged.artifact.factory, &staged.artifact.params)
        });
        if let Some(name) = display {
            self.display_names
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id.0, name);
        }
        drop(session);
        // A successful artifact carries its own bindings. Only propagate
        // uncommitted choices to a caller that catches a failure.
        if let Some(bindings) = building.bindings.last_mut() {
            bindings.clear();
        }
        if building.files.is_empty() {
            let build = std::mem::take(&mut building.build);
            drop(building);
            self.publish(&build)?;
        }
        Ok(id.0)
    }

    fn display_name_in(
        &self,
        session: Option<&gdsf_sdk::Session<'_>>,
        key: u64,
    ) -> PyResult<Option<String>> {
        // Cached: the name is a pure function of the stored artifact and its
        // definition schema.
        if let Some(name) = self
            .display_names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Some(name.clone()));
        }
        let stored = match session {
            Some(session) => session
                .display_name(gdsf_sdk::gdsf_types::CellKey(key))
                .map_err(to_py)?,
            None => {
                let session = self.project.session().map_err(to_py)?;
                session
                    .display_name(gdsf_sdk::gdsf_types::CellKey(key))
                    .map_err(to_py)?
            }
        };
        // A **staged** (unpublished) artifact is not in the store yet, so the
        // store cannot name it — but a child built inside another build needs its
        // settings-bearing name there and then: without it two children of one
        // factory at the same place derive one instance name and the netlist
        // keeps one of them (the internal deferred-decisions log entry 19).
        //
        let name = match stored {
            Some(name) => Some(name),
            None => self.staged_display_name(key)?,
        };
        if let Some(name) = &name {
            self.display_names
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(key, name.clone());
        }
        Ok(name)
    }
}

fn params_from(params: Vec<(String, ParamInput)>) -> Params {
    let mut canonical = Params::new();
    for (key, value) in params {
        canonical.set(key, ParamValue::from(value));
    }
    canonical
}

fn param_specs_from(params: Vec<ParamInputSpec>) -> PyResult<Vec<ParamSpec>> {
    params
        .into_iter()
        .map(|(name, ty, has_default, default)| {
            Ok(ParamSpec {
                name,
                ty: parse_param_type(&ty)?,
                // `None` means *required*; `Some(ParamValue::None)` is an
                // optional parameter that defaults to unset.
                default: if has_default {
                    Some(ParamValue::from(default))
                } else {
                    None
                },
            })
        })
        .collect()
}

fn parse_kind(kind: &str) -> PyResult<DefinitionKind> {
    match kind {
        "cell" => Ok(DefinitionKind::Primitive),
        "xsection" => Ok(DefinitionKind::CrossSection),
        "materializer" => Ok(DefinitionKind::Materializer),
        other => Err(PyValueError::new_err(format!(
            "unknown factory kind {other:?}"
        ))),
    }
}

#[pymethods]
impl Session {
    /// gdsfactory's `kcl.to_um`: a database-unit length in microns.
    #[staticmethod]
    fn to_um(value: f64) -> f64 {
        // Divided by the integer count per micron, as `Units::dbu_to_um` does,
        // so the default grid gives `value / 1000` exactly.
        value / grid().dbu_per_um()
    }

    /// gdsfactory's `kcl.to_dbu`: a micron length in database units.
    #[staticmethod]
    fn to_dbu(value: f64) -> f64 {
        (value * grid().dbu_per_um()).round()
    }

    /// Opens (or creates) a store; its units become the grid every micron
    /// length converts with. Every
    /// factory the process has declared is registered in it, writing only
    /// what is new.
    #[new]
    #[pyo3(signature = (path, *, dbu=None))]
    fn new(path: &str, dbu: Option<f64>) -> PyResult<Self> {
        let metas: Vec<DefinitionMeta> = declared().values().cloned().collect();
        let fresh_units = match dbu {
            Some(value) if value.is_finite() && value > 0.0 => Some(Units {
                db_in_user: value,
                db_in_meters: value * 1e-6,
            }),
            None => Some(grid()),
            Some(_) => None,
        };
        let init = gdsf_sdk::gdsf_db::StoreInit {
            units: fresh_units,
            definitions: if fresh_units.is_some() { &metas } else { &[] },
        };
        let (project, _) = Project::open_or_regenerate_with(path, &init).map_err(to_py)?;
        // A reader follows the recorded grid. Only a selected process can
        // invalidate this derived cache, before registering its definitions.
        let recorded = project.session().map_err(to_py)?.units().ok();
        let units = match dbu {
            Some(value) if value.is_finite() && value > 0.0 => Units {
                db_in_user: value,
                db_in_meters: value * 1e-6,
            },
            Some(_) => return Err(PyValueError::new_err("invalid technology dbu")),
            None => recorded.unwrap_or_else(grid),
        };
        if recorded.is_some_and(|u| u.db_in_user != units.db_in_user) {
            project.reset().map_err(to_py)?;
        }
        if recorded.is_none_or(|u| u.db_in_user != units.db_in_user) {
            project.set_units(units).map_err(to_py)?;
        }
        project.register(&metas).map_err(to_py)?;
        project.set_current(declared_current());
        Ok(Self::from_project(path, project, units))
    }

    #[getter]
    fn dbu(&self) -> f64 {
        self.units.db_in_user
    }

    /// The store's directory, as opened.
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    /// Declares a factory: its revision becomes what this
    /// process resolves against. If the store does not already hold it as the
    /// latest, it is registered with the next publish. The
    /// body is not run.
    ///
    ///
    #[staticmethod]
    #[pyo3(signature = (name, kind, code_hash, params, source = None, symbol = None, tags = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn _register_declaration(
        name: &str,
        kind: &str,
        code_hash: u64,
        params: Vec<ParamInputSpec>,
        source: Option<(String, u32)>,
        symbol: Option<String>,
        tags: Vec<String>,
    ) -> PyResult<()> {
        let mut meta = DefinitionMeta::new(
            name,
            parse_kind(kind)?,
            param_specs_from(params)?,
            CodeHash(code_hash),
        );
        meta.source = source.map(|(file, line)| SourceLocation { file, line });
        meta.symbol = symbol;
        // Sorted and deduplicated, so a set of tags has one stored spelling
        // and `factories_by_tag` is an exact match.
        let mut tags = tags;
        tags.sort();
        tags.dedup();
        meta.tags = tags;
        let meta = std::sync::Arc::new(meta);
        declared().insert(meta.id, (*meta).clone());
        REVISIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((meta.id, meta.code_hash), meta);
        Ok(())
    }

    #[pyo3(signature = (name, kind, code_hash, params, source = None, symbol = None, tags = Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn declare(
        &self,
        name: &str,
        kind: &str,
        code_hash: u64,
        params: Vec<ParamInputSpec>,
        source: Option<(String, u32)>,
        symbol: Option<String>,
        tags: Vec<String>,
    ) -> PyResult<()> {
        Self::_register_declaration(name, kind, code_hash, params, source, symbol, tags)?;
        let meta = Self::declared_meta(name, code_hash)?;
        // What `declared_current` would rebuild, updated in place: rebuilding
        // it on every declaration is quadratic in the declarations.
        self.project.update_current(|current| {
            std::sync::Arc::make_mut(&mut current.revisions).insert(meta.id, meta.code_hash);
            std::sync::Arc::make_mut(&mut current.schemas).insert(meta.id, (*meta).clone());
        });
        self.clear_lookup_cache();
        let session = self.project.session().map_err(to_py)?;
        let held = session
            .factory(meta.id)
            .map_err(to_py)?
            .is_some_and(|record| {
                record.latest == meta.code_hash
                    && record.name == meta.name
                    && record.kind == meta.kind
            });
        if held
            && session
                .revision(meta.id, meta.code_hash)
                .map_err(to_py)?
                .is_some()
        {
            return Ok(());
        }
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.retain(|other| other.id != meta.id);
        pending.push((*meta).clone());
        Ok(())
    }

    /// Declares a process and returns its context id: each `(kind, json)` structure as a content-addressed entry, and
    /// a `ContextRecord` binding the id — a content hash of the binding — to
    /// the fingerprints it resolves from.
    ///
    /// A binding the store does not hold is written with the next publish, in
    /// the build's own transaction: a separate commit would
    /// cost every first build in a store a second durable write. Its layer map
    /// is remembered at once, so names resolve in it before then. Idempotent:
    /// a binding already held or pending is not queued again.
    ///
    fn declare_context(&self, name: &str, entries: Vec<(String, String)>) -> PyResult<u64> {
        use gdsf_sdk::gdsf_types::{ContextId, ContextRecord, ProcessEntry, ProcessKind};

        let mut record_entries = std::collections::BTreeMap::new();
        let mut process = Vec::new();

        for (kind, json) in entries {
            let Some(kind) = ProcessKind::parse(&kind) else {
                return Err(PyValueError::new_err(format!(
                    "unknown process kind: {kind}"
                )));
            };
            // The typed structure is the entry: its `canonical JSON`
            // bytes are hashed, so the fingerprint is one canonical encoding
            // and never a Python value's `repr`.
            let Some(entry) = ProcessEntry::from_interchange(kind, &json) else {
                return Err(PyValueError::new_err(format!("invalid technology {kind}")));
            };
            let bytes = entry.encode();
            let fingerprint = gdsf_sdk::gdsf_types::definition::fnv1a(&bytes);

            process.push((kind, fingerprint, bytes));
            record_entries.insert(kind, fingerprint);
        }
        // The id is the content hash of the binding: the name and each
        // structure's kind and fingerprint, in kind order.
        let mut binding = name.as_bytes().to_vec();
        for (kind, fingerprint) in &record_entries {
            binding.push(kind.code());
            binding.extend_from_slice(&fingerprint.to_be_bytes());
        }
        let id = gdsf_sdk::gdsf_types::definition::fnv1a(&binding);

        let mut pending = self
            .pending_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // An old process can be selected again (A → B → A). Keep all
        // immutable records but publish which one native readers should use.
        if pending.last().is_some_and(|context| context.id == id) {
            return Ok(id);
        }
        if !pending.is_empty()
            || self.project.session().map_err(to_py)?.current().context != ContextId(id)
        {
            pending.push(PendingContext {
                id,
                record: ContextRecord::new(name, record_entries),
                process,
            });
        }
        Ok(id)
    }

    /// Every stored process binding, as `(context id, name, [(kind,
    /// fingerprint)])`, ordered by id.
    ///
    fn contexts(&self) -> PyResult<Vec<ContextSummary>> {
        let session = self.project.session().map_err(to_py)?;
        // A binding this process declared reads as held: it is written with
        // the next publish.
        let mut all: std::collections::BTreeMap<u64, gdsf_sdk::gdsf_types::ContextRecord> = session
            .contexts()
            .map_err(to_py)?
            .into_iter()
            .map(|(id, record)| (id.0, record))
            .collect();
        for context in self
            .pending_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
        {
            all.entry(context.id)
                .or_insert_with(|| context.record.clone());
        }
        Ok(all
            .into_iter()
            .map(|(id, record)| {
                let entries = record
                    .entries
                    .into_iter()
                    .map(|(kind, fingerprint)| (kind.as_str().to_owned(), fingerprint))
                    .collect();
                (id, record.name, entries)
            })
            .collect())
    }

    /// One stored process structure as its canonical JSON, by kind and
    /// fingerprint.
    ///
    fn process(&self, kind: &str, fingerprint: u64) -> PyResult<Option<String>> {
        use gdsf_sdk::gdsf_types::{ProcessEntry, ProcessKind};
        let Some(kind) = ProcessKind::parse(kind) else {
            return Ok(None);
        };
        let pending = self
            .pending_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .flat_map(|context| context.process.iter())
            .find(|(pending_kind, pending_fingerprint, _)| {
                *pending_kind == kind && *pending_fingerprint == fingerprint
            })
            .map(|(_, _, bytes)| bytes.clone());
        let bytes = match pending {
            Some(bytes) => Some(bytes),
            None => {
                let session = self.project.session().map_err(to_py)?;
                session.process(kind, fingerprint).map_err(to_py)?
            }
        };
        // The store holds the typed `postcard` entry; hand Python the
        // interchange JSON back, so a reader sees the shared gdsfactory9 and gdsfactory10 shape.
        Ok(bytes.map(|bytes| match ProcessEntry::decode(&bytes) {
            Some(ProcessEntry::LayerMap(map)) => map.to_interchange().to_string(),
            Some(ProcessEntry::LayerStack(stack)) => stack.to_json(),
            Some(ProcessEntry::LayerViews(views)) => views.to_json(),
            Some(ProcessEntry::Materials(materials)) => {
                serde_json::to_string(&materials).unwrap_or_default()
            }
            Some(ProcessEntry::Json(value)) => value.to_string(),
            None => String::from_utf8_lossy(&bytes).into_owned(),
        }))
    }

    /// Writes the pending registrations and anything staged outside a running
    /// build now, in one transaction, if there is anything: for a process that
    /// declares but builds nothing, at exit or before switching store.
    fn flush(&self) -> PyResult<()> {
        if !self.building().files.is_empty() {
            return Ok(());
        }
        // Every idle thread's leftovers (declaration-time builds), not only
        // this thread's: a running build is its thread's to publish.
        // Their build locks are released once they are published.
        let (builds, _locks): (Vec<Build>, Vec<Option<gdsf_sdk::BuildLock>>) = self
            .building
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values_mut()
            .filter(|building| building.files.is_empty())
            .map(|building| (std::mem::take(&mut building.build), building.lock.take()))
            .unzip();
        // The pending registrations go with the first build, in one
        // transaction.
        let mut builds = builds.into_iter();
        self.publish_leftovers(&builds.next().unwrap_or_default())?;
        for build in builds {
            self.publish_leftovers(&build)?;
        }
        Ok(())
    }

    /// The input revisions of a call's stored candidates this process neither
    /// declared nor observed, as `(factory name, fingerprint, source file)`;
    /// the source is root-relative, or `None` if none was recorded.
    #[pyo3(signature = (name, params, context = 0))]
    fn unknown_inputs(
        &self,
        name: &str,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<Vec<(String, u64, Option<String>)>> {
        // Search the same process-specific call index as the failed lookup.
        let current = self.project.current();
        let session = if current.context == ContextId(context) {
            self.project.session_with(current).map_err(to_py)?
        } else {
            let mut own = (*current).clone();
            own.context = ContextId(context);
            self.project
                .session_with(std::sync::Arc::new(own))
                .map_err(to_py)?
        };
        Ok(session
            .unknown_inputs(definition_id(name), &params_from(params))
            .map_err(to_py)?
            .into_iter()
            .map(|meta| {
                (
                    meta.name,
                    meta.code_hash.0,
                    meta.source.map(|source| source.file),
                )
            })
            .collect())
    }

    /// Holds `fingerprint` current for the factory `name` without declaring
    /// it: the caller fingerprinted its source file and found that value.
    fn observe(&self, name: &str, fingerprint: u64) {
        OBSERVED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(definition_id(name), CodeHash(fingerprint));
        self.project.set_current(declared_current());
        self.clear_lookup_cache();
    }

    /// Opens (or nests into) a build: the outermost factory call's
    /// [`Session::exit`] publishes everything staged under it. `publish` is
    /// `False` for a declaration's own build, which publishes nothing and so
    /// need not check the leftovers.
    /// Callback sources are discovered while encoding the arguments, before
    /// this frame exists. Seed it with the exact digests used for that call.
    #[pyo3(signature = (publish = true, sources = None))]
    fn enter(&self, publish: bool, sources: Option<Vec<(String, u64)>>) -> PyResult<()> {
        let mut building = self.building();
        if building.files.is_empty() && building.lock.is_none() {
            building.lock = Some(self.project.build_lock().map_err(to_py)?);
        }
        if building.files.is_empty() && publish && !building.build.is_empty() {
            // What is staged now is a declaration's leftovers, riding along
            // with this build. Under the lock no cleanup can intervene, so
            // drop the ones a cleanup already made stale before the body can
            // use them.
            let stale = self
                .project
                .session()
                .and_then(|session| session.stale_staged(&building.build));
            match stale {
                Ok(stale) if !stale.is_empty() => {
                    building.build = building.build.without(&stale);
                }
                Ok(_) => {}
                Err(error) => {
                    // Not left holding the lock: `exit` will not run.
                    building.lock = None;
                    return Err(to_py(error));
                }
            }
        }
        building.files.push(
            sources
                .unwrap_or_default()
                .into_iter()
                .map(|(path, digest)| FileInput {
                    path,
                    digest: Some(digest),
                })
                .collect(),
        );
        building.bindings.push(Vec::new());
        Ok(())
    }

    /// Leaves a build level; leaving the outermost publishes the build in one
    /// write transaction. A failed call publishes what completed before it.
    /// With `publish=False` the outermost level keeps what it staged for the
    /// next publish (or [`Session::flush`]): a declaration's own build rides
    /// along like its registration.
    #[pyo3(signature = (publish = true))]
    fn exit(&self, publish: bool) -> PyResult<()> {
        let mut building = self.building();
        if let Some(unpublished) = building.bindings.pop() {
            // A caller may catch a failed build and return a fallback.
            if let Some(parent) = building.bindings.last_mut() {
                parent.extend(unpublished);
            }
        }
        let files = building.files.pop().unwrap_or_default();
        if let Some(parent) = building.files.last_mut() {
            // A caller can catch a failed child read and use a fallback.
            // In that case there is no child artifact to propagate it.
            if publish {
                parent.extend(files);
            }
            return Ok(());
        }
        if !publish {
            // What a declaration built waits for a later publish without the
            // lock (an idle process must not block cleanup); the publish
            // re-checks what it depends on.
            building.lock = None;
            return Ok(());
        }
        let build = std::mem::take(&mut building.build);
        drop(building);
        let published = self.publish(&build);
        self.building().lock = None;
        published
    }

    /// Whether the calling thread holds the store's build lock (for tests).
    fn holds_build_lock(&self) -> bool {
        self.building().lock.is_some()
    }

    /// Inspect a port's exact producer without invoking a provider. Absence
    /// is normal for imported layouts and after cache collection.
    fn profile_origin(&self, py: Python<'_>, port: &PortView) -> PyResult<Option<Py<PyAny>>> {
        let binding = &port.inner.cross_section;
        let Some(origin) = binding.origin() else {
            return Ok(None);
        };
        let (name, id) = origin.parts();
        let session = self.project.session().map_err(to_py)?;
        let building = self.building();
        let artifact = if let Some(staged) = building.build.get(id) {
            staged.artifact.clone()
        } else if let Some(saved) = session.artifact(id).map_err(to_py)? {
            saved
        } else {
            return Ok(None);
        };
        let matches = if let Payload::CrossSection(value) = &artifact.payload {
            Profile::new(value.clone(), String::new(), None)
                .is_ok_and(|p| p.value() == binding.value())
        } else {
            false
        };
        if !matches
            || artifact.id() != id
            || artifact.factory != definition_id(name)
            || session.units().is_ok_and(|u| u != grid())
        {
            return Err(PyValueError::new_err(
                "profile origin does not match the stored artifact",
            ));
        }
        let result = pyo3::types::PyDict::new(py);
        result.set_item(
            "call",
            ReferenceOutput::new(
                &Reference::new(name, artifact.params),
                ParameterReferenceKind::CrossSection,
            ),
        )?;
        result.set_item("revision", artifact.revision.0)?;
        result.set_item("context", artifact.context.0)?;
        Ok(Some(result.into_any().unbind()))
    }

    /// Check an actual argument's inputs, not the artifact that its nominal
    /// reference happens to resolve to now. No flush or body execution.
    fn _argument_is_stale(&self, key: u64) -> PyResult<bool> {
        let session = self.project.session().map_err(to_py)?;
        let building = self.building();
        let id = CellKey(key);
        if let Some(staged) = building.build.get(id) {
            return Ok(!session.is_current(&staged.artifact).map_err(to_py)?);
        }
        // An object from a different store has no local provenance to
        // inspect. Its nominal revision is still checked by the wrapper.
        let Some(artifact) = session.artifact(id).map_err(to_py)? else {
            return Ok(false);
        };
        Ok(!session.is_current(&artifact).map_err(to_py)?)
    }

    /// The current cell for a factory call, if the build or the store holds
    /// one: a lookup, with no writes.
    #[pyo3(signature = (name, code_hash, params, context = 0))]
    fn lookup(
        &self,
        py: Python<'_>,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<Option<Py<Component>>> {
        Ok(self
            .lookup_cell(py, name, code_hash, params, context, false)?
            .0)
    }

    /// Like `lookup`, and on a miss also returns the `unknown_inputs` a caller
    /// would observe for the same call, reusing the lookup's session and call
    /// key.
    #[pyo3(signature = (name, code_hash, params, context = 0))]
    fn lookup_with_unknowns(
        &self,
        py: Python<'_>,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<(Option<Py<Component>>, Vec<(String, u64, Option<String>)>)> {
        self.lookup_cell(py, name, code_hash, params, context, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_cell(
        &self,
        py: Python<'_>,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
        with_unknowns: bool,
    ) -> PyResult<(Option<Py<Component>>, Vec<(String, u64, Option<String>)>)> {
        let session = self.session_for(name, code_hash, context)?;
        let revision = session.snapshot_revision().map_err(to_py)?;
        let factory = definition_id(name);
        let params = params_from(params);
        let call_key = session.call_key_for(factory, &params).map_err(to_py)?;
        let cache_key = (factory, code_hash, call_key.0);
        if let Some(cached) = self.cached_hit(py, &session, &cache_key, revision)? {
            return Ok((Some(cached), Vec::new()));
        }
        let found = {
            let building = self.building();
            session
                .lookup_head_at(&building.build, factory, call_key)
                .map_err(to_py)?
        };
        let component = if let Some(hit) = found {
            let id = hit.id;
            if let Some(cell) = hit.cell {
                let artifact_factory = hit.artifact.factory;
                let settings = hit.artifact.params;
                let deps = std::sync::Arc::new(ArtifactDeps {
                    inputs: hit.artifact.inputs,
                    files: hit.artifact.files,
                    bindings: hit.artifact.bindings,
                });
                let circuit = hit.circuit;
                let mut component = Component::from_cell(cell);
                let cell_name = component.inner.cell_name();
                component.store_path = Some(self.path.clone());
                component.inner.set_units(self.units);
                let tech = Python::attach(|py| current::component_technology(py, None))?;
                component.technology = Some(std::sync::Arc::new(tech));
                component.inner.set_key(id.0);
                component.inner.set_hull_cache(self.hull_cache.clone());
                component
                    .inner
                    .set_instance_summary_cache(self.instance_summaries.clone());
                component
                    .inner
                    .set_reference(Some(Reference::new(name, settings.clone())));
                component.settings = settings;
                component.inner.set_revision(code_hash);
                // A hit shows the same gdsfactory name a fresh stage would.
                if let Ok(Some(display)) =
                    self.display_name_for(&session, id.0, artifact_factory, &component.settings)
                {
                    component.inner.set_display_name(Some(display));
                }
                match circuit {
                    // A store read projects the recorded circuit, never re-runs
                    // the factory; its bytes are decoded only if the circuit is
                    // read.
                    HitCircuit::Encoded(bytes) => {
                        component.inner.adopt_recorded_deferred(bytes);
                    }
                    HitCircuit::Decoded(Some(recorded)) => {
                        component.inner.adopt_recorded(recorded);
                    }
                    HitCircuit::Decoded(None) => {}
                }
                component
                    .inner
                    .resolve_instances(|child| self.load_cell_in(Some(&session), child));
                // A reconstructed child carries its `<name>$<key>` cell name but
                // not the settings-bearing name the store computes from its
                // artifact, and a child without one derives an instance name
                // from its bare leaf: a fiber's core and cladding `circle` at the
                // same place then derive one name and the netlist keeps one of
                // them (the internal deferred-decisions log entry 19).
                component.inner.resolve_display_names(|child| {
                    gdsf_sdk::gdsf_types::parse_cell_name(child).and_then(|(_, key)| {
                        self.display_name_in(Some(&session), key.0).ok().flatten()
                    })
                });
                let component = Py::new(py, component)?;
                self.store_cached_hit(
                    cache_key,
                    CachedHit {
                        id: id.0,
                        cell_name: std::sync::Arc::from(cell_name),
                        deps,
                        revision,
                        scope: session.current().factory_scope.clone(),
                        component: component.clone_ref(py),
                    },
                );
                Some(component)
            } else {
                None
            }
        } else {
            None
        };
        if component.is_some() || !with_unknowns {
            return Ok((component, Vec::new()));
        }
        let unknown = {
            let current = self.project.current();
            let same_revision = current.revisions.get(&factory) == Some(&CodeHash(code_hash));
            let metas = if same_revision {
                session
                    .unknown_inputs_at(factory, call_key)
                    .map_err(to_py)?
            } else {
                let mut current = current;
                if current.context != ContextId(context) {
                    std::sync::Arc::make_mut(&mut current).context = ContextId(context);
                }
                let unknown_session = self.project.session_with(current).map_err(to_py)?;
                unknown_session
                    .unknown_inputs(factory, &params)
                    .map_err(to_py)?
            };
            metas
                .into_iter()
                .map(|meta| {
                    (
                        meta.name,
                        meta.code_hash.0,
                        meta.source.map(|source| source.file),
                    )
                })
                .collect()
        };
        Ok((None, unknown))
    }

    /// The current profile for a cross-section factory call and its artifact
    /// id, if the build or the store holds one.
    #[pyo3(signature = (name, code_hash, params, context = 0))]
    fn lookup_cross_section(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<Option<(CrossSection, u64)>> {
        Ok(self
            .lookup_hit(name, code_hash, params, context)?
            .and_then(|hit| match hit.artifact.payload {
                Payload::CrossSection(profile) => Some((
                    CrossSection {
                        units: self.units,
                        inner: profile,
                        artifact_key: hit.id.0,
                        frozen: None,
                        revision: 0,
                        reference: None,
                    },
                    hit.id.0,
                )),
                _ => None,
            }))
    }

    /// The current config of a materializer factory at `params` and its
    /// artifact id, if the build or the store holds one.
    #[pyo3(signature = (name, code_hash, params, context = 0))]
    fn lookup_materializer(
        &self,
        py: Python<'_>,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        context: u64,
    ) -> PyResult<Option<(Py<PyAny>, u64)>> {
        match self.lookup_hit(name, code_hash, params, context)? {
            Some(HeadHit {
                id,
                artifact:
                    Artifact {
                        payload: Payload::Materializer(config),
                        ..
                    },
                ..
            }) => Ok(Some((config_to_py(py, &config)?, id.0))),
            _ => Ok(None),
        }
    }

    /// Stages a cell a factory produced and returns its artifact id, the key
    /// its cell is named for. `consumed` is the
    /// artifacts its nested factory calls returned; the store adds what the
    /// cell places and the profiles its ports sit on.
    #[pyo3(signature = (name, code_hash, params, component, consumed, context = 0))]
    fn stage(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        component: &mut Component,
        mut consumed: Vec<Consumed>,
        context: u64,
    ) -> PyResult<u64> {
        same_grid(self.units, component.inner.units())?;
        // Every child the component ever referenced, so a flattened cell still
        // consumes what it baked in.
        component.inner.stage_imports(&mut self.building().build);
        consumed.extend(
            component
                .inner
                .dependency_keys()
                .iter()
                .copied()
                .map(Consumed::Artifact),
        );
        let derived_from = component.derived_from.clone();
        // A component that places a reference off grid without marking it
        // exact (settled off-grid) is flattened to the grid before it is
        // stored. An explicitly exact reference
        // (`add_ref_off_grid` or `connect` to an exact port) stays live in the
        // store with its exact origin on the `Sref`, so cache
        // hits match fresh builds (same instances, same netlist, same exact
        // placements). An off-grid component keeps its exact boundary points;
        // any other drops them (issue #29).
        let off_grid = component.inner.is_off_grid();
        let mut owned = if component.inner.has_settled_off_grid_placements() {
            let session = self.session_for(name, code_hash, context)?;
            let building = self.building();
            Some(
                session
                    .flatten_to_grid(&building.build, &component.inner, true)
                    .map_err(to_py)?,
            )
        } else if !off_grid && component.inner.has_exact_boundaries() {
            Some(component.inner.clone())
        } else {
            None
        };
        if let Some(component) = &mut owned {
            if !off_grid {
                component.drop_exact_unless_off_grid();
            }
        }
        let source = owned.as_ref().unwrap_or(&component.inner);
        // The bare children this component placed are published with the
        // build, in its one write.
        for (child_name, cell) in source.in_memory() {
            if source.imported_params(child_name).is_none() {
                self.queue_cell(child_name, cell);
            }
        }
        // The stored circuit carries the `derived_from` the cell declared, so a
        // store read reproduces it.
        let mut recorded = source.recorded_circuit();
        recorded.derived_from = derived_from;
        // The cell carries the circuit it recorded, so a store read projects
        // it.
        let cell = source.to_cell();
        let in_memory = source.in_memory_arc().clone();
        drop(owned);
        self.stage_output(
            name,
            code_hash,
            params,
            Output::Realized(cell, recorded),
            consumed,
            &in_memory,
            Some(&mut component.settings),
            context,
        )
    }

    /// Stages a profile a cross-section factory produced; returns its id.
    #[pyo3(signature = (name, code_hash, params, cross_section, consumed, context = 0))]
    fn stage_cross_section(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        cross_section: &CrossSection,
        consumed: Vec<Consumed>,
        context: u64,
    ) -> PyResult<u64> {
        let mut profile = cross_section.inner.clone();
        profile.name = name.to_owned();
        let key = self.stage_output(
            name,
            code_hash,
            params,
            Output::CrossSection(profile),
            consumed,
            &std::collections::HashMap::new(),
            None,
            context,
        )?;
        Ok(key)
    }

    /// Stages a config a materializer factory produced at `params`; returns its
    /// id.
    #[pyo3(signature = (name, code_hash, params, config, consumed, context = 0))]
    fn stage_materializer(
        &self,
        name: &str,
        code_hash: u64,
        params: Vec<(String, ParamInput)>,
        config: &Bound<'_, PyAny>,
        consumed: Vec<Consumed>,
        context: u64,
    ) -> PyResult<u64> {
        let config = config_from_py(config)?;
        self.stage_output(
            name,
            code_hash,
            params,
            Output::Materializer(config),
            consumed,
            &std::collections::HashMap::new(),
            None,
            context,
        )
    }

    /// Removes what no current artifact reaches, keeping `keep` and what it
    /// consumed.
    /// Returns `(artifacts, cells, revisions)` removed: the cells are
    /// content-addressed plain cells (route cells) nothing kept places. Run it
    /// with no other process writing the store.
    #[pyo3(signature = (keep = Vec::new()))]
    fn cleanup(&self, keep: Vec<u64>) -> PyResult<(usize, usize, usize)> {
        // What this process has pending is published first, so it neither
        // holds the lock nor depends on what cleanup removes.
        self.flush()?;
        let keep: Vec<CellKey> = keep.into_iter().map(CellKey).collect();
        let report = self.project.cleanup(&keep).map_err(to_py)?;
        self.clear_lookup_cache();
        Ok((report.artifacts, report.cells, report.revisions))
    }

    /// Writes a compacted copy of the store to `destination`, a new store
    /// directory (`Project::compact_to`).
    fn compact_to(&self, destination: &str) -> PyResult<()> {
        self.flush()?;
        self.project.compact_to(destination).map_err(to_py)
    }

    /// Writes a component's cell, replacing any existing cell of that name.
    /// With `content_addressed`, the cell is named `<name>@<content hash>`
    /// instead, so it is never replaced: a result that places it (a circuit
    /// placing a route cell) cannot change after it is published. Returns the name
    /// written.
    #[pyo3(signature = (component, content_addressed = false))]
    fn store(&self, component: &Component, content_addressed: bool) -> PyResult<String> {
        let mut cell = component.to_cell();
        if content_addressed {
            // A cell that is already its own content address keeps it: re-naming
            // it would append the hash again (`rectangle@15d2…@15d2…`), which a
            // round trip then carries forever.
            if !gdsf_sdk::is_content_addressed_cell(&cell.name, &cell) {
                cell.name = gdsf_sdk::content_addressed_name(&cell);
            }
            // The same name is the same content: nothing to write.
            if self.load_cell(&cell.name).is_some() {
                return Ok(cell.name);
            }
        }
        let mut txn = self.project.transaction().map_err(to_py)?;
        txn.save_cell(&cell).map_err(to_py)?;
        txn.commit().map_err(to_py)?;
        self.clear_lookup_cache();
        Ok(cell.name)
    }

    /// Remembers a bare (undeclared) cell for the next publish, under the
    /// content-addressed name it is referenced by. Used for a cell-valued
    /// parameter; a placed child is remembered by `stage`.
    ///
    fn remember_cell(&self, component: &Component) -> PyResult<String> {
        same_grid(self.units, component.inner.units())?;
        let cell = component.to_cell();
        // Already its own content address? Then it is already remembered under
        // that name, and re-addressing would append the hash again.
        let name = if gdsf_sdk::is_content_addressed_cell(&cell.name, &cell) {
            cell.name.clone()
        } else {
            gdsf_sdk::content_addressed_name(&cell)
        };
        self.queue_cell(&name, &cell);
        Ok(name)
    }

    /// The store's revision: how many write transactions have committed
    /// changes to it, in any process.
    fn revision(&self) -> PyResult<u64> {
        self.project.revision().map_err(to_py)
    }

    /// Reads a cell by name back into a `Component`, if present.
    fn load_component(&self, name: &str) -> PyResult<Option<Component>> {
        let Some(cell) = self.load_cell(name) else {
            return Ok(None);
        };
        let session = self.project.session().map_err(to_py)?;
        let context = if let Some((_, key)) = gdsf_sdk::gdsf_types::parse_cell_name(name) {
            session
                .artifact(key)
                .map_err(to_py)?
                .map_or(session.current().context, |artifact| artifact.context)
        } else {
            session.current().context
        };
        let cached = self
            .technologies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&context.0)
            .cloned();
        let record = session.context(context).map_err(to_py)?;
        // The process reader and hierarchy each need their own read slot.
        drop(session);
        let technology = if cached.is_some() {
            cached
        } else if let Some(record) = record {
            let mut entries = std::collections::BTreeMap::new();
            for (kind, fingerprint) in record.entries {
                let value = self
                    .process(kind.as_str(), fingerprint)?
                    .ok_or_else(|| PyValueError::new_err(format!("missing stored {kind}")))?;
                entries.insert(kind.as_str().to_owned(), value);
            }
            let restored = std::sync::Arc::new(current::restore_technology(entries)?);
            self.technologies
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(context.0, restored.clone());
            Some(restored)
        } else {
            None
        };
        let mut component = Component::from_cell(cell);
        component.technology = technology;
        component.inner.set_units(self.units);
        component.inner.set_hull_cache(self.hull_cache.clone());
        component
            .inner
            .set_instance_summary_cache(self.instance_summaries.clone());
        component.store_path = Some(self.path.clone());
        if let Some(circuit) = self.load_circuit_for(name) {
            component.inner.adopt_recorded(circuit);
        }
        component
            .inner
            .resolve_instances(|child| self.load_cell(child));
        // A detached copy matches recorded circuit terminals to these
        // placed names, including unnamed instances with settings.
        component.inner.resolve_display_names(|child| {
            parse_store_cell_name(child)
                .and_then(|(_, key)| self.display_name(key.0).ok().flatten())
        });
        // The gdsfactory name of a realization: the store
        // has the parameters and the schema, so a cold read recomputes it.
        //
        if let Ok(Some(display)) = self.display_name(component.inner.key()) {
            component.inner.set_display_name(Some(display));
        }
        Ok(Some(component))
    }

    /// The gdsfactory name for a stored realization.
    ///
    fn display_name(&self, key: u64) -> PyResult<Option<String>> {
        self.display_name_in(None, key)
    }

    /// The name a **staged** (unpublished) artifact carries once published: the
    /// same `<leaf>_<settings>` the store computes from a stored one.
    ///
    fn staged_display_name(&self, key: u64) -> PyResult<Option<String>> {
        let building = self.building();
        let Some(staged) = building.build.get(gdsf_sdk::gdsf_types::CellKey(key)) else {
            return Ok(None);
        };
        let artifact = &staged.artifact;
        // The **declared** schema, not a store read: a session opened here would
        // be a second reader while the build's own transaction is open (LMDB
        // refuses the slot), and the process already holds the declaration.
        Ok(declared_display_name(artifact.factory, &artifact.params))
    }

    /// Reads a project circuit file into a `Circuit`, for its flat exports.
    fn read_circuit(&self, root: &str, name: &str) -> PyResult<Circuit> {
        Ok(Circuit {
            name: name.to_owned(),
            file: load_circuit(root, name)?,
        })
    }

    /// The definitions a project circuit's instances name,
    /// in order, so a caller can import their modules before composing.
    fn circuit_instances(&self, root: &str, name: &str) -> PyResult<Vec<String>> {
        Ok(load_circuit(root, name)?
            .instances
            .iter()
            .map(|instance| instance.definition.clone())
            .collect())
    }

    /// Lowers a gdsfactory `.pic.yml` netlist (as text) into the canonical
    /// circuit JSON, for `gdsfactory.read.from_yaml` to write and
    /// compose.
    fn pic_yml_to_circuit(&self, text: &str) -> PyResult<String> {
        let netlist: gdsf_picyml::Netlist =
            serde_yaml::from_str(text).map_err(|error| PyValueError::new_err(error.to_string()))?;
        let conversion = gdsf_schematic_adapters::from_picyml(&netlist, None, store_units());
        serde_json::to_string(&conversion.circuit)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Composes a project circuit into a `Component`:
    /// parse the circuit file at `<root>/<qualified name>.json`, fold it into a
    /// `Module`, and lay out every placed instance. Every instance must
    /// already be realized, as a host's circuit realization requires; an
    /// unrealized one is an error, never a silently smaller circuit.
    #[pyo3(signature = (root, name, context = 0))]
    fn compose_circuit(
        &self,
        py: Python<'_>,
        root: &str,
        name: &str,
        context: u64,
    ) -> PyResult<Component> {
        self.compose_circuit_with(py, root, name, None, context)
    }

    /// Like `compose_circuit`, but a net named in `component_routes`
    /// contributes a reference to that **materialized route cell** instead of
    /// the composed route: a `.pic.yml` route is run with gdsfactory10's own routing (so it uses
    /// bend and straight cells, as gdsfactory's does), stored, and placed by
    /// name.
    #[pyo3(signature = (root, name, component_routes = None, context = 0))]
    fn compose_circuit_with(
        &self,
        py: Python<'_>,
        root: &str,
        name: &str,
        component_routes: Option<std::collections::HashMap<String, Py<pyo3::PyAny>>>,
        context: u64,
    ) -> PyResult<Component> {
        // A net's route is either one stored cell (a `str`) or the route's own
        // cells placed **in the host** (a list of `(cell, (x, y, angle,
        // mirror))`), which is how gdsfactory materializes a route.
        //
        let mut routes: std::collections::BTreeMap<String, gdsf_sdk::RouteMaterialization> =
            std::collections::BTreeMap::new();
        for (net, value) in component_routes.unwrap_or_default() {
            let value = value.bind(py);
            if let Ok(cell) = value.extract::<String>() {
                routes.insert(net, gdsf_sdk::RouteMaterialization::Cell(cell));
                continue;
            }
            // The placements come in microns, the store's units are database
            // units.
            //
            let scale = self
                .project
                .session()
                .map_err(to_py)?
                .units()
                .unwrap_or_default()
                .dbu_per_um();
            let mut placed = Vec::new();
            for item in value.try_iter()? {
                let item = item?;
                let cell: String = item.get_item(0)?.extract()?;
                let at = item.get_item(1)?;
                let x: f64 = at.get_item(0)?.extract()?;
                let y: f64 = at.get_item(1)?.extract()?;
                let angle: f64 = at.get_item(2)?.extract()?;
                let mirror: bool = at.get_item(3)?.extract()?;
                placed.push((
                    cell,
                    gdsf_sdk::gdsf_types::Placement {
                        origin: [(x * scale).round() as i32, (y * scale).round() as i32],
                        strans: if angle == 0.0 && !mirror {
                            None
                        } else {
                            Some(gdsf_sdk::gdsf_types::Strans {
                                reflection: mirror,
                                abs_mag: false,
                                abs_angle: false,
                                mag: 1.0,
                                angle,
                            })
                        },
                    },
                ));
            }
            routes.insert(net, gdsf_sdk::RouteMaterialization::Placed(placed));
        }
        let file = load_circuit(root, name)?;
        // Resolve authored recipes before opening the read session. This consumes
        // the exact live result in an enclosing build, including on a cache hit.
        // Preserve the authored binding in the recorded circuit below.
        use gdsf_sdk::gdsf_types::{CrossSectionSpec, PortBinding};
        let mut module = file.to_module(name);
        for terminal in &mut module.interface.ports {
            if let PortBinding::Explicit(CrossSectionSpec::Factory(r)) = &terminal.cross_section {
                let reference = ReferenceOutput::new(r, ParameterReferenceKind::CrossSection)
                    .into_pyobject(py)?;
                let xs = current::resolve_cross_section(py, reference.cast()?)?
                    .extract::<CrossSection>()?;
                terminal.cross_section = PortBinding::Explicit(CrossSectionSpec::Literal {
                    dbu_m: grid().db_in_meters,
                    profile: xs.physical()?,
                });
            }
        }
        // A circuit is a parameter-less pcell: composing it
        // is a build that resolves in the enclosing build's context when there
        // is one, else in the project the circuit file belongs to. The caller
        // passes that context (`gdsfactory._context.compose_context`); zero would read the file's own realizations as
        // unrealized.
        //
        // The compose reads the store, but an enclosing build publishes only
        // when it ends. Resolve against the build's staged cells as well, so a
        // compose inside a build reads the instances it just realized.
        let staged = std::sync::Arc::new(self.building().build.clone());
        let mut current = (*self.project.current()).clone();
        current.context = ContextId(context);
        let session = self
            .project
            .session_with_build(std::sync::Arc::new(current), staged)
            .map_err(to_py)?;
        // A netlist that places nothing and routes nothing is still a cell: a
        // `.pic.yml` describes a circuit, and a circuit with no instance and no
        // route is the empty cell of that name, not an error. `bbox`, `C`, `L`
        // and the other polygon-only cells encode exactly that way.
        let mut component = match session
            .compose_layout_with(&module, name, &routes)
            .map_err(to_py)?
        {
            Some(cell) => Component::from_cell(cell),
            None => Component::from_inner(gdsf_sdk::Component::new(name)),
        };
        // Resolve through the session the layout was composed in: `load_cell`
        // begins a store read of its own, and LMDB refuses a second read
        // transaction on a thread that already holds one (MDB_BAD_RSLOT), so
        // every instance's ports came back empty.
        component
            .inner
            .resolve_instances(|child| session.cell(child).ok().flatten());
        // The composed component reports the circuit it was built from, so
        // `get_circuit()` reproduces it.
        let mut names = std::collections::HashMap::new();
        for instance in &file.instances {
            names.insert(
                definition_id(&instance.definition),
                instance.definition.clone(),
            );
        }
        component.inner.adopt_circuit(file.to_module(name), names);
        // The circuit's interface ports come with the composed cell: the SDK
        // places each where the instance port it promotes landed.
        Ok(component)
    }

    /// The names of the factories carrying `tag`, sorted.
    ///
    fn factories_by_tag(&self, tag: &str) -> PyResult<Vec<String>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        session.factories_by_tag(tag).map_err(to_py)
    }

    /// A factory's latest registered revision: its code hash, `(param name,
    /// type)` list and source location, if registered.
    fn definition(&self, name: &str) -> PyResult<Option<DefinitionSummary>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        let stored = session.definition(definition_id(name)).map_err(to_py)?;
        Ok(stored.map(|meta| {
            let params = meta
                .params
                .iter()
                .map(|param| (param.name.clone(), param_type_name(param.ty).to_owned()))
                .collect();
            let source = meta.source.map(|location| (location.file, location.line));
            (meta.code_hash.0, params, source)
        }))
    }

    /// The store's definitions as `(name, kind)`: kind is `cell`, `circuit`,
    /// `xsection`, `materializer` or `abstract`.
    fn definitions(&self) -> PyResult<Vec<(String, String)>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        Ok(session
            .definitions()
            .map_err(to_py)?
            .into_iter()
            .map(|meta| (meta.name, kind_name(meta.kind).to_owned()))
            .collect())
    }

    /// The cell factories matching `name`: the name itself when it is fully
    /// qualified, else every cell factory whose leaf is `name`. A dedicated lookup, not
    /// the whole catalog, so `get_component` needs no cache.
    fn cell_factories(&self, name: &str) -> PyResult<Vec<String>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        session.cell_factories(name).map_err(to_py)
    }

    /// The cross-section factories matching `name`, the name itself when fully
    /// qualified, else every factory whose leaf is `name`.
    fn cross_section_factories(&self, name: &str) -> PyResult<Vec<String>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        session.cross_section_factories(name).map_err(to_py)
    }

    /// Checks the store's structural invariants and returns one line per
    /// violation, empty when the store is self-consistent.
    fn verify(&self) -> PyResult<Vec<String>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        let found = session.verify().map_err(to_py)?;
        Ok(found
            .into_iter()
            .map(|invariant| invariant.to_string())
            .collect())
    }

    /// An artifact's provenance, if the store holds it: `(factory name,
    /// revision, consumed ids, inputs)`, the inputs as `(factory name,
    /// fingerprint)` pairs.
    fn artifact(&self, key: u64) -> PyResult<Option<ArtifactSummary>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        let Some(artifact) = session.artifact(CellKey(key)).map_err(to_py)? else {
            return Ok(None);
        };
        let name = |id: DefinitionId| -> PyResult<String> {
            Ok(session
                .factories()
                .map_err(to_py)?
                .into_iter()
                .find(|record| record.id == id)
                .map_or_else(|| format!("{:016x}", id.0), |record| record.name))
        };
        let inputs = artifact
            .inputs
            .iter()
            .map(|(factory, fingerprint)| Ok((name(*factory)?, fingerprint.0)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Some((
            name(artifact.factory)?,
            artifact.revision.0,
            artifact.consumed.iter().map(|key| key.0).collect(),
            inputs,
        )))
    }

    /// How many artifacts of a factory the store holds, current or not.
    fn realization_count(&self, name: &str) -> PyResult<usize> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        Ok(session
            .realizations(definition_id(name))
            .map_err(to_py)?
            .len())
    }

    /// A cross-section factory's current profiles, as `(params summary, bands,
    /// radius_min, core_bands)` tuples.
    fn cross_sections(&self, name: &str) -> PyResult<Vec<CrossSectionSummary>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        Ok(session
            .cross_sections(definition_id(name))
            .map_err(to_py)?
            .into_iter()
            .map(|(_, realization)| {
                let profile = realization.cross_section;
                (
                    realization.params.summary(),
                    profile
                        .bands
                        .iter()
                        .map(|b| band_um(self.units, b))
                        .collect(),
                    um(self.units, profile.radius_min),
                    profile.core_bands,
                )
            })
            .collect())
    }

    /// Every materializer factory's current config, as `(name, config)` pairs.
    fn materializers(&self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        // A store view: the process reads its own pending writes.
        self.flush()?;
        let session = self.project.session().map_err(to_py)?;
        session
            .materializers()
            .map_err(to_py)?
            .into_iter()
            .map(|(name, config)| Ok((name, config_to_py(py, &config)?)))
            .collect()
    }
}

/// Reads a `.gds` or `.oas` byte stream into a [`Library`], dispatching on the
/// OASIS magic bytes.
///
fn read_library(bytes: &[u8], metadata: bool) -> PyResult<Library> {
    let library = if bytes.starts_with(gdsf_sdk::gdsf_types::oasis::MAGIC) {
        gdsf_sdk::gdsf_types::oasis::from_oasis_with_metadata(bytes, metadata)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
    } else {
        gdsf_sdk::gdsf_types::ingest::ingest_with_metadata(bytes, metadata)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
    };
    if library.discarded_origins != 0 {
        Python::attach(|py| {
            py.import("warnings")?
                .call_method1(
                    "warn",
                    (format!(
                        "discarded {} invalid port origin token(s)",
                        library.discarded_origins
                    ),),
                )
                .map(|_| ())
        })?;
    }
    // Reinterpreting the file's integers
    // on another one scales every shape, placement, path width and port.
    // Compare the physical unit only: GDS user units are a display choice.
    // OASIS stores the reciprocal and normalizes to 15 significant digits.
    let file = library.units.db_in_meters;
    let project = grid().db_in_meters;
    if !file.is_finite() || file <= 0.0 || (file - project).abs() > 32.0 * f64::EPSILON * project {
        return Err(PyValueError::new_err(format!(
            "layout database unit ({} µm) differs from the project grid ({} µm); \
             build with a matching Technology.dbu or rescale the file before import",
            file * 1e6,
            project * 1e6
        )));
    }
    Ok(library)
}

/// Fingerprint the same buffer we parse, not a second read that could
/// already see a different version of the file.
fn layout_components(
    py: Python<'_>,
    path: &str,
    top_only: bool,
    metadata: bool,
) -> PyResult<Vec<Component>> {
    let source = std::fs::read(path).map(|bytes| {
        let digest = gdsf_sdk::gdsf_scan::fingerprint::digest(&bytes);
        (bytes, digest)
    });
    // Record failed reads too: a factory can catch the error and use a fallback.
    if let Some(session) = current::current_session(py) {
        if let Some(frame) = session.borrow(py).building().files.last_mut() {
            frame.push(FileInput {
                path: path.to_owned(),
                digest: source.as_ref().ok().map(|(_, digest)| *digest),
            });
        }
    }
    let (bytes, digest) = source.map_err(|error| PyIOError::new_err(error.to_string()))?;
    let library = read_library(&bytes, metadata)?;
    let cells = gdsf_sdk::Component::from_imported_library(&library, digest, top_only, metadata)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let tech = std::sync::Arc::new(current::component_technology(py, None)?);
    Ok(cells
        .into_iter()
        .map(|inner| {
            let mut component = Component::from_inner(inner);
            component.inner.set_units(grid());
            component.technology = Some(tech.clone());
            component
        })
        .collect())
}

/// Reads a layout into editable components (one per structure).
#[pyfunction]
#[pyo3(signature=(path,metadata=true))]
fn read_gds(py: Python<'_>, path: &str, metadata: bool) -> PyResult<Vec<Component>> {
    layout_components(py, path, false, metadata)
}

/// The top with the most elements, breaking ties by structure name.
#[pyfunction]
#[pyo3(signature=(path,metadata=true))]
fn read_top_cell(py: Python<'_>, path: &str, metadata: bool) -> PyResult<Component> {
    layout_components(py, path, true, metadata)?
        .pop()
        .ok_or_else(|| PyValueError::new_err(format!("{path} holds no cells")))
}

/// Whether `write_gds` should serialize `path` as OASIS: an explicit `format`
/// wins, else the path's extension decides.
fn is_oasis_path(path: &str, format: &str) -> bool {
    match format {
        "gds" | "gdsii" => false,
        "oas" | "oasis" => true,
        _ => path.ends_with(".oas") || path.ends_with(".oasis"),
    }
}

/// so the file carries the whole hierarchy.
///
/// `parameterized_names` writes gdsfactory-like names instead of the
/// content-addressed ones; `project_prefix` prefixes them with the project's
/// `[project].name`. `format` selects the serialization:
/// `""` (the default) takes it from the path's extension, `"gds"` forces
/// GDSII and `"oas"` forces OASIS.
///
#[pyfunction]
#[pyo3(signature = (session, components, path, parameterized_names = true, project_prefix = true, format = "", max_name_length = None, on_name_collision = "suffix", with_metadata = true, strict_foreign = false))]
fn write_gds(
    session: &Session,
    components: Vec<PyRef<Component>>,
    path: &str,
    parameterized_names: bool,
    project_prefix: bool,
    format: &str,
    max_name_length: Option<usize>,
    on_name_collision: &str,
    with_metadata: bool,
    strict_foreign: bool,
) -> PyResult<()> {
    use gdsf_sdk::gdsf_types::export::NameCollision;
    let on_name_collision = match on_name_collision {
        "suffix" => NameCollision::Suffix,
        "error" => NameCollision::Error,
        _ => {
            return Err(PyValueError::new_err(
                "on_name_collision must be 'suffix' or 'error'",
            ))
        }
    };
    let project = if parameterized_names && project_prefix {
        gdsf_project::project_name(&session.root)
    } else {
        None
    };
    let (library, mut settings) = component_library(session, &components)?;
    let cells = library.cells();
    if with_metadata {
        let mut unsupported = Vec::new();
        for cell in cells {
            for port in &cell.ports {
                if !gdsf_sdk::gdsf_types::ports::projectable(port) {
                    unsupported.push(format!("{}:{}", cell.name, port.name));
                }
            }
        }
        if let Some(first) = unsupported.first() {
            let message=format!("{} port(s), including {first}, require native profile metadata; no lossless foreign rectangle",unsupported.len());
            if strict_foreign {
                return Err(PyValueError::new_err(message));
            }
            Python::attach(|py| {
                py.import("warnings")?
                    .call_method1("warn", (message,))
                    .map(|_| ())
            })?;
        }
    }
    // The settings and signature order a parameterized name needs: a passed component's own settings, else the store artifact's for
    // a referenced realization, and the factory schema's parameter order. The
    // schema is read first: `session.definition` flushes pending declarations,
    // which must not overlap the store session below.
    //
    let mut param_order: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for cell in cells {
        let Some((factory, _key)) = parse_store_cell_name(&cell.name) else {
            continue;
        };
        if let Ok(Some(meta)) = session.definition(factory) {
            param_order.insert(
                cell.name.clone(),
                meta.1.iter().map(|(name, _)| name.clone()).collect(),
            );
        }
    }
    let store = session.project.session().map_err(to_py)?;
    for cell in cells {
        let Some((_factory, key)) = parse_store_cell_name(&cell.name) else {
            continue;
        };
        if !settings.contains_key(&cell.name) {
            if let Ok(Some(artifact)) = store.artifact(key) {
                settings.insert(cell.name.clone(), artifact.params);
            }
        }
    }
    let options = GdsWriteOptions {
        settings,
        param_order,
        parameterized_names,
        project,
        max_name_length,
        on_name_collision,
        metadata: with_metadata,
        ..GdsWriteOptions::default()
    };
    let bytes = if is_oasis_path(path, format) {
        to_oasis_with_options(&library, &options)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
    } else {
        to_gds_with_options(&library, &options)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
    };
    std::fs::write(path, bytes).map_err(|error| PyIOError::new_err(error.to_string()))?;
    Ok(())
}

/// Resolve one hierarchy for both rendering and interchange. Only the
/// writers should have to project its polygons into single walks.
fn component_library(
    session: &Session,
    components: &[PyRef<Component>],
) -> PyResult<(Library, std::collections::BTreeMap<String, Params>)> {
    let units = components.first().map_or_else(grid, |c| c.inner.units());
    for component in components {
        same_grid(units, component.inner.units())?;
    }
    let owner = components
        .first()
        .map(|c| c.origin_session(c.py()))
        .transpose()?
        .flatten();
    let bound = owner.as_ref().map(|s| s.borrow(components[0].py()));
    let session = bound.as_deref().unwrap_or(session);
    // A component that places a reference off grid is written as it is
    // stored: flattened to the grid first, so its off-grid
    // references are rounded once, in its frame, from their exact points
    // (issue #29). Written as references, each would be rounded twice.
    let mut cells: Vec<Cell> = Vec::with_capacity(components.len());
    let mut imported = std::collections::HashSet::new();
    for component in components {
        let mut cell = if component.inner.has_off_grid_placements() {
            let building = session.building();
            let store = session.project.session().map_err(to_py)?;
            let flat = store
                .flatten_to_grid(&building.build, &component.inner, false)
                .map_err(to_py)?;
            flat.to_cell()
        } else {
            component.to_cell()
        };
        // A whole-file rewrite can pass both a parent and its child as
        // roots. Give the child the same identity its parent references
        // before walking the hierarchy, or it would be emitted twice.
        if let Some((internal, _)) = component.inner.import_identity() {
            if !imported.insert(internal) {
                continue;
            }
            cell.name = internal.to_owned();
        }
        cells.push(cell);
    }
    let mut settings: std::collections::BTreeMap<String, Params> = components
        .iter()
        .filter(|component| !component.settings.is_empty())
        .map(|component| (component.cell_name(), component.settings.clone()))
        .collect();
    let mut included: std::collections::HashSet<String> =
        cells.iter().map(|cell| cell.name.clone()).collect();
    // Bare (undeclared) children a root component remembers, so a written
    // component that places one resolves it.
    //
    let mut in_memory: std::collections::HashMap<String, Cell> = std::collections::HashMap::new();
    for component in components {
        for (child_name, cell) in component.inner.in_memory() {
            if let Some((_, params)) = component.inner.imported_params(child_name) {
                settings.insert(child_name.clone(), params.clone());
            }
            in_memory
                .entry(child_name.clone())
                .or_insert_with(|| cell.clone());
        }
    }
    let mut index = 0;
    while index < cells.len() {
        for name in referenced_names(&cells[index]) {
            if !included.insert(name.clone()) {
                continue;
            }
            let mut cell = match session.load_cell(&name) {
                Some(cell) => cell,
                None => match in_memory.get(&name) {
                    Some(cell) => cell.clone(),
                    None => {
                        return Err(PyValueError::new_err(format!(
                            "reference {name:?} is not in the store"
                        )))
                    }
                },
            };
            // A stored cell with explicitly exact off-grid references must bake
            // them before GDS/OASIS export so no off-grid Sref is written
            // hierarchically and rounded twice on read-back.
            if gdsf_sdk::cell_has_off_grid_srefs(&cell) {
                let building = session.building();
                let store = session.project.session().map_err(to_py)?;
                let mut comp = gdsf_sdk::Component::from_cell(cell);
                for (child_name, child_cell) in &in_memory {
                    comp.remember_in_memory(child_name.clone(), child_cell.clone());
                }
                let flat = store
                    .flatten_to_grid(&building.build, &comp, false)
                    .map_err(to_py)?;
                cell = flat.to_cell();
            }
            // A bare child is remembered under its content address
            // (`t2@<hash>`) but keeps its own name (`t2`); it is written as
            // the name it is referenced by, or the reference would dangle
            // (issue #139).
            cell.name = name;
            cells.push(cell);
        }
        index += 1;
    }

    let library = gdsf_sdk::gdsf_types::ingest::component_library(cells, units)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;

    Ok((library, settings))
}

/// Streams a `.gds` layout to KLayout's Klive listener.
///
/// `keep_position` keeps KLayout's current view when the file is already open.
/// `extra` is a JSON object of further Klive keys (`lyrdb`, `l2n`,
/// `technology`). The socket lives on the desktop, so the web build refuses.
///
#[pyfunction]
#[pyo3(signature = (path, keep_position, extra = None))]
fn klayout_sync(path: &str, keep_position: bool, extra: Option<&str>) -> PyResult<()> {
    let extra = match extra {
        Some(text) => match serde_json::from_str::<serde_json::Value>(text) {
            Ok(serde_json::Value::Object(map)) => map,
            Ok(_) => {
                return Err(PyValueError::new_err(
                    "klayout_sync extra must be a JSON object",
                ))
            }
            Err(error) => return Err(PyValueError::new_err(error.to_string())),
        },
        None => serde_json::Map::new(),
    };
    gdsf_sdk::klayout_sync::klayout_sync_with(std::path::Path::new(path), keep_position, extra)
        .map_err(|error| PyIOError::new_err(error.to_string()))
}

/// Renders a `.gds` layout to PNG bytes.
///
/// `options` is a JSON document matching `gdsf_render::Options`; the layout is
/// read with `gdsf_scene::load` and drawn by `gdsf_render`.
#[pyfunction]
fn render_png<'py>(
    py: Python<'py>,
    path: &str,
    options: &str,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyBytes>> {
    let scene = gdsf_scene::load(path).map_err(PyValueError::new_err)?;
    draw_scene(py, scene, options)
}

/// Draw native polygons without a GDS round trip.
#[pyfunction]
fn render_component<'py>(
    py: Python<'py>,
    session: &Session,
    component: PyRef<Component>,
    options: &str,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyBytes>> {
    let (library, _) = component_library(session, &[component])?;
    let scene = gdsf_scene::flatten(&library, "layout".to_owned());
    draw_scene(py, scene, options)
}

fn draw_scene<'py>(
    py: Python<'py>,
    mut scene: gdsf_scene::Scene,
    options: &str,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyBytes>> {
    let options: gdsf_render::Options = serde_json::from_str(options)
        .map_err(|error| PyValueError::new_err(format!("plot options: {error}")))?;
    options.apply(&mut scene).map_err(PyValueError::new_err)?;
    let png = gdsf_render::render(&scene, &options).map_err(PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &png))
}

/// The XOR/union/intersection metrics between two components, as JSON — the
/// SDK's [`gdsf_sdk::compare::xor_metrics`], behind `gdsfactory.difftest.xor_metrics`. Each operand is flattened first, as `boolean` flattens its
/// operands.
///
#[pyfunction]
fn component_xor_metrics(
    py: Python<'_>,
    a: PyRef<'_, Component>,
    b: PyRef<'_, Component>,
) -> PyResult<String> {
    let units = a.inner.units();
    same_grid(units, b.inner.units())?;
    let a = boolean_flatten(py, &a.inner, a.store_path.as_deref())?;
    let b = boolean_flatten(py, &b.inner, b.store_path.as_deref())?;
    let metrics = gdsf_sdk::compare::xor_metrics(&a, &b, units.db_in_user);
    serde_json::to_string(&metrics).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// The structure names a cell references.
fn referenced_names(cell: &Cell) -> Vec<String> {
    cell.elements
        .iter()
        .filter_map(|element| match element {
            Element::Sref(sref) => Some(sref.sname.clone()),
            Element::Aref(aref) => Some(aref.sname.clone()),
            _ => None,
        })
        .collect()
}

/// A completed result or the revision of a body whose error was caught.
#[derive(FromPyObject)]
enum Consumed {
    Artifact(u64),
    Revision((String, u64)),
}

/// A parameter value accepted from Python.
enum ParamInput {
    /// Python `None`: the unset value, accepted for any parameter.
    ///
    None(()),
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Reference(ReferenceInput),
    // `Dict` must be tried before `Sequence` because a `dict` is iterable:
    // treating it as a sequence would walk its keys and lose the values (the
    // internal deferred-decisions log entry 18).
    Dict(Vec<(String, ParamInput)>),
    Sequence(Vec<ParamInput>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for ParamInput {
    type Error = PyErr;

    #[cfg(feature = "stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = {
        use pyo3::{type_hint_identifier, type_hint_union};
        type_hint_union!(
            type_hint_identifier!("_typeshed", "Incomplete"),
            type_hint_identifier!("builtins", "bool"),
            type_hint_identifier!("builtins", "int"),
            type_hint_identifier!("builtins", "float"),
            type_hint_identifier!("builtins", "str")
        )
    };

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
        let value = value.to_owned();
        if value.is_none() {
            return Ok(ParamInput::None(()));
        }
        if value.is_exact_instance_of::<PyBool>() {
            return Ok(ParamInput::Bool(value.extract::<bool>()?));
        }
        if value.is_instance_of::<PyInt>() {
            if let Ok(int) = value.extract::<i64>() {
                return Ok(ParamInput::Int(int));
            }
            if let Ok(float) = value.extract::<f64>() {
                return Ok(ParamInput::Float(float));
            }
        }
        if value.is_instance_of::<PyFloat>() {
            return Ok(ParamInput::Float(value.extract::<f64>()?));
        }
        if value.is_instance_of::<PyString>() {
            if let Ok(string) = value.extract::<String>() {
                return Ok(ParamInput::Str(string));
            }
        }
        if value.is_exact_instance_of::<PyDict>() {
            return extract_param_dict_or_reference(&value);
        }
        if value.is_exact_instance_of::<PyList>()
            || value.is_exact_instance_of::<PyTuple>()
            || value.is_exact_instance_of::<PyBytes>()
        {
            return Ok(ParamInput::Sequence(extract_param_sequence(&value)?));
        }
        // Less common Python types (numpy scalars, array-likes, objects with a
        // factory reference) keep the derived variant order.
        if let Ok(boolean) = value.extract::<bool>() {
            return Ok(ParamInput::Bool(boolean));
        }
        if let Ok(int) = value.extract::<i64>() {
            return Ok(ParamInput::Int(int));
        }
        if let Ok(float) = value.extract::<f64>() {
            return Ok(ParamInput::Float(float));
        }
        if let Ok(string) = value.extract::<String>() {
            return Ok(ParamInput::Str(string));
        }
        if let Ok(reference) = extract_param_reference(&value) {
            return Ok(ParamInput::Reference(reference));
        }
        if value.is_instance_of::<PyDict>() {
            return extract_param_dict_or_reference(&value);
        }
        Ok(ParamInput::Sequence(extract_param_sequence(&value)?))
    }
}

fn extract_param_dict_or_reference(value: &Bound<'_, PyAny>) -> PyResult<ParamInput> {
    use pyo3::types::PyDict;
    let dict = value.cast::<PyDict>()?;
    if let Some(kind) = dict.get_item("kind")? {
        if kind
            .extract::<String>()
            .is_ok_and(|kind| matches!(kind.as_str(), "cell" | "cross_section"))
        {
            if let Ok(reference) = value.extract::<ReferenceInput>() {
                return Ok(ParamInput::Reference(reference));
            }
        }
    }
    Ok(ParamInput::Dict(extract_param_dict(value)?))
}

/// The rings a region op reads on `layer`: the component's own, or — with
/// `recursive` — **its children's too**, merged into the parent's frame.
///
/// The recursive read is taken from a **flattened copy**, so the referenced cells
/// are never touched: gdsfactory's own read resolves through references *and*
/// strips them (`remove_layers` recurses by default), which gdsfactory10's shared,
/// immutable realizations cannot accept (the internal deferred-decisions log entry 23).
fn region_rings(
    py: Python<'_>,
    component: &Component,
    layer: (i16, i16),
    recursive: bool,
) -> PyResult<Vec<gdsf_sdk::boolean::Contours>> {
    if !recursive {
        return Ok(gdsf_sdk::boolean::polygons_on(&component.inner, layer));
    }
    flat_region(py, &component.inner, layer)
}

/// The region `layer` holds once the placements are read through, which is the
/// region a reader of this component sees.
fn flat_region(
    py: Python<'_>,
    inner: &gdsf_sdk::Component,
    layer: (i16, i16),
) -> PyResult<Vec<gdsf_sdk::boolean::Contours>> {
    let flat = flatten_copy(py, inner, true)?;
    Ok(gdsf_sdk::boolean::polygons_on(&flat, layer))
}

/// Rounds allowed for the write-back to land as closed as the repair it carries.
const WRITE_BACK_ROUNDS: usize = 4;

/// The material a spacing repair adds, unioned onto the cell's own shapes and
/// checked on the region that write leaves behind.
///
/// The repair is computed over the region read through the placements, so only
/// `repaired - rings` belongs to this cell. Taking it out and unioning it back
/// rounds to the database grid twice, and a patch thinner than those rounds
/// comes out as a zero-width spike: the call then reports success while the gap
/// it was meant to fill is still open in the exported layout. So read the write
/// back the way the next reader will, and add what is still missing until that
/// region is closed.
fn spacing_write_back(
    py: Python<'_>,
    inner: &gdsf_sdk::Component,
    layer: (i16, i16),
    rings: &[gdsf_sdk::boolean::Contours],
    repaired: &[gdsf_sdk::boolean::Contours],
    minimum: f64,
) -> PyResult<Vec<gdsf_sdk::boolean::Contours>> {
    use gdsf_sdk::boolean::{buffer_polygons, combine_polygons, Contours, Op};
    let local = gdsf_sdk::boolean::polygons_on(inner, layer);
    let patch = combine_polygons(repaired, rings, Op::Not);
    let mut written: Vec<Contours> = combine_polygons(&local, &patch, Op::Or);
    // Read back from a copy: a candidate that never lands must leave the
    // component, and its revision, untouched.
    let mut probe = inner.clone();
    for round in 0..WRITE_BACK_ROUNDS {
        probe.replace_region(layer, written.clone());
        let read = flat_region(py, &probe, layer)?;
        let closed = gdsf_sdk::gdsf_types::boolean::fix_spacing(&read, minimum)
            .map_err(PyValueError::new_err)?;
        // The repair hands its input back unchanged when nothing is left to
        // fill, and re-snaps what it touches otherwise, so compare the regions
        // rather than the walks that spell them.
        if closed == read || combine_polygons(&closed, &read, Op::Xor).is_empty() {
            return Ok(written);
        }
        let missing = combine_polygons(&closed, &read, Op::Not);
        // A patch that meets its neighbours only along a shared boundary
        // cancels against them when the region is merged again, and the gap
        // comes back as a hole. After the first attempt, widen what is still
        // missing one database unit into the material it joins, clipped back
        // to the repair so nothing lands outside it.
        let missing = if round == 0 {
            missing
        } else {
            combine_polygons(&buffer_polygons(&missing, 1.0), repaired, Op::And)
        };
        written = combine_polygons(&written, &missing, Op::Or);
    }
    Err(PyValueError::new_err(
        "fix_spacing could not write the repaired region back without leaving the gap open",
    ))
}

fn write_region(
    component: &mut Component,
    layer: (i16, i16),
    buffered: Vec<gdsf_sdk::boolean::Contours>,
    replace: bool,
) {
    if replace {
        component.inner.replace_region(layer, buffered);
    } else {
        for ring in buffered {
            component.inner.add_contours(layer, ring);
        }
    }
}

/// The region `fill` tiles over: `fill_layers` buffered by their keepouts,
/// minus `exclude_layers` buffered by theirs, over `source` (a flattened copy).
///
fn fill_region(
    source: &gdsf_sdk::Component,
    fill_layers: &[gdsf_sdk::fill::FillLayer],
    exclude_layers: &[gdsf_sdk::fill::FillLayer],
) -> Vec<gdsf_sdk::boolean::Contours> {
    let fill = gdsf_sdk::fill::region(source, fill_layers);
    if fill.is_empty() {
        return Vec::new();
    }
    let exclude = gdsf_sdk::fill::region(source, exclude_layers);
    if exclude.is_empty() {
        fill
    } else {
        gdsf_sdk::boolean::combine_polygons(&fill, &exclude, gdsf_sdk::boolean::Op::Not)
    }
}

/// Resolves a `[(layer, keepout_um), ...]` argument to fill region sources.
fn resolve_keepouts(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Vec<gdsf_sdk::fill::FillLayer>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_none() {
        return Ok(Vec::new());
    }
    let mut sources = Vec::new();
    for item in value.try_iter()? {
        let item = item?;
        let layer = resolve_layer(py, &item.get_item(0)?)?;
        let keepout = dbu_of(grid(), what, item.get_item(1)?.extract()?)?;
        sources.push(gdsf_sdk::fill::FillLayer { layer, keepout });
    }
    Ok(sources)
}

/// Refuses a non-empty `fill_regions`/`exclude_regions`: gdsfactory10 has no KLayout
/// `Region`.
///
fn refuse_regions(value: Option<&Bound<'_, PyAny>>, what: &str) -> PyResult<()> {
    let Some(value) = value else {
        return Ok(());
    };
    if !value.is_truthy()? {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "`{what}` needs a KLayout Region, which gdsfactory10 has none of: pass a \
         (layer, keepout) pair in `fill_layers`/`exclude_layers` instead"
    )))
}

/// Extracts a reference parameter, for `ParamInput::Reference`.
///
/// A **built component** carries the reference it records in `.reference`, which is the only spec that names its factory; without
/// this a component would be read as the `{kind, definition, params}` dict it is
/// not, and index as if it were one of its own ports.
///
fn extract_param_reference(value: &Bound<'_, PyAny>) -> PyResult<ReferenceInput> {
    if let Ok(reference) = value.getattr("reference") {
        if !reference.is_none() {
            return reference.extract();
        }
    }
    if value.cast::<Component>().is_ok() {
        return Err(PyTypeError::new_err(
            "an anonymous component cannot be a parameter: it has no factory \
             reference; build it through a @cell factory or pass its name",
        ));
    }
    value.extract()
}

/// Extracts a mapping parameter, for `ParamInput::Dict`.
///
/// The keys must be strings — the stored form is a `BTreeMap<String, _>`, and a
/// parameter is part of a content address, so a key that is not a string is
/// refused rather than coerced. The pairs are sorted, so the encoding does not
/// depend on the order the dict was written in.
fn extract_param_dict(value: &Bound<'_, PyAny>) -> PyResult<Vec<(String, ParamInput)>> {
    let dict = value.cast::<pyo3::types::PyDict>()?;
    let entries = match dict.get_item("kind")? {
        Some(kind) if kind.extract::<String>().is_ok_and(|kind| kind == "map") => Some(
            dict.get_item("entries")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("entries"))?,
        ),
        _ => None,
    };
    let dict = match &entries {
        Some(entries) => entries.cast::<pyo3::types::PyDict>()?,
        None => dict,
    };
    let mut pairs: Vec<(String, ParamInput)> = Vec::with_capacity(dict.len());
    for (key, item) in dict.iter() {
        let key: String = key.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "a mapping parameter needs string keys, got {}",
                key.get_type()
                    .name()
                    .map_or_else(|_| "?".to_owned(), |n| n.to_string())
            ))
        })?;
        pairs.push((key, item.extract()?));
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(pairs)
}

/// Extracts a sequence parameter recursively, for `ParamInput::Sequence`.
fn extract_param_sequence(value: &Bound<'_, PyAny>) -> PyResult<Vec<ParamInput>> {
    use pyo3::types::{PyBytes, PyList, PyTuple};
    if value.is_exact_instance_of::<PyList>() {
        let list = value.cast::<PyList>()?;
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(item.extract()?);
        }
        return Ok(out);
    }
    if value.is_exact_instance_of::<PyTuple>() {
        let tuple = value.cast::<PyTuple>()?;
        let mut out = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            out.push(item.extract()?);
        }
        return Ok(out);
    }
    if value.is_exact_instance_of::<PyBytes>() {
        let bytes = value.cast::<PyBytes>()?;
        return Ok(bytes
            .as_bytes()
            .iter()
            .map(|byte| ParamInput::Int(i64::from(*byte)))
            .collect());
    }
    // A mapping has its own variant, and a set has no order: iterating either
    // here would record something the caller never wrote (its keys, or an
    // arbitrary order), and a parameter is part of a content address.
    if value.is_instance_of::<pyo3::types::PyDict>() {
        return Err(PyTypeError::new_err(
            "a mapping parameter needs string keys (a dict is not a sequence)",
        ));
    }
    if value.is_instance_of::<pyo3::types::PySet>()
        || value.is_instance_of::<pyo3::types::PyFrozenSet>()
    {
        return Err(PyTypeError::new_err(
            "a set has no order, so it cannot be a parameter: pass a tuple",
        ));
    }
    value.try_iter()?.map(|item| item?.extract()).collect()
}

/// Resolve a layer name through the PDK, or take a literal (layer, datatype).
fn resolve_layer(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
    if let Ok(pair) = value.extract::<(i16, i16)>() {
        return Ok(pair);
    }
    current::resolve_layer_spec(py, value)
}

/// A cross-section's port reference: a `CrossSection`, or a name the PDK
/// resolves.
/// A flattened copy of `inner`: references baked in and dropped. Uses the open
/// store when there is one, else the component's remembered cells (like
/// `Component.flatten`).
fn flatten_copy(
    py: Python<'_>,
    inner: &gdsf_sdk::Component,
    merge: bool,
) -> PyResult<gdsf_sdk::Component> {
    flatten_copy_in(py, inner, merge, None)
}

fn flatten_copy_in(
    py: Python<'_>,
    inner: &gdsf_sdk::Component,
    merge: bool,
    store_path: Option<&str>,
) -> PyResult<gdsf_sdk::Component> {
    let session = current::session_for_path(py, store_path, inner.units())?;
    if let Some(session) = session {
        let session = session.bind(py).borrow();
        let building = session.building();
        let store = session.project.session().map_err(to_py)?;
        if let Ok(flat) = store.flatten(&building.build, inner, merge) {
            drop(building);
            return Ok(flat);
        }
        drop(building);
    }
    // A bare (in-memory) child lives on the component, not the store.
    let mut copy = inner.clone();
    let memory = copy.in_memory().clone();
    copy.flatten_with(
        &mut |name: &str| {
            memory
                .get(name)
                .cloned()
                .ok_or_else(|| gdsf_sdk::SdkError::NotFound(name.to_owned()))
        },
        merge,
    )
    .map_err(to_py)?;
    Ok(copy)
}

/// Freeze an authoring input: a `CrossSection`, a factory (called), or a
/// stored kind-tagged reference (rehydrated). A name or gdsfactory's dict spec is
/// normalized by the registered Python resolver, never by importing the package.
///
fn physical_cross_section(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    units: Units,
) -> PyResult<Profile> {
    if let Ok(cross_section) = value.extract::<PyRef<CrossSection>>() {
        same_grid(units, cross_section.units)?;
        return cross_section.physical();
    }
    if value.is_callable() {
        // A partially applied factory, or a plain factory: call it.
        return physical_cross_section(py, &value.call0()?, units);
    }
    if let Ok(mapping) = value.cast::<pyo3::types::PyDict>() {
        // Only a kind-tagged reference is rehydrated: a spec without `kind`
        // would come back unchanged and recurse forever, which is a segfault
        // rather than an exception (the internal deferred-decisions log entry 14).
        //
        if mapping.contains("kind")? {
            let resolved = current::rehydrate(py, value)?;
            if resolved.cast::<pyo3::types::PyDict>().is_err() {
                return physical_cross_section(py, &resolved, units);
            }
        }
    }
    if value.is_instance_of::<pyo3::types::PyString>()
        || value
            .cast::<pyo3::types::PyDict>()
            .is_ok_and(|d| !d.contains("kind").unwrap_or(true))
    {
        let xs = current::resolve_profile_spec(py, value)?;
        same_grid(units, xs.units)?;
        return xs.physical();
    }
    let shown = value
        .repr()
        .map_or_else(|_| "?".to_owned(), |repr| repr.to_string());
    Err(PyTypeError::new_err(format!(
        "a cross-section is a CrossSection, a factory or a stored reference; resolve {shown} \
         with gdsfactory.get_cross_section"
    )))
}

fn receiver_layer(component: &Component, value: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
    let Layer(layer, datatype) = value.extract::<ComponentLayer>()?.resolve(component)?;
    Ok((layer, datatype))
}

/// Resolve a list of layers.
fn resolve_layers(component: &Component, layers: &Bound<'_, PyAny>) -> PyResult<Vec<(i16, i16)>> {
    layers
        .try_iter()?
        .map(|value| receiver_layer(component, &value?))
        .collect()
}

/// Resolve a `{from: to}` layer mapping.
fn resolve_layer_mapping(
    component: &Component,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<Vec<LayerPair>> {
    let dict = mapping.cast::<pyo3::types::PyDict>()?;
    let mut resolved = Vec::new();
    for (from, to) in dict.iter() {
        resolved.push((
            receiver_layer(component, &from)?,
            receiver_layer(component, &to)?,
        ));
    }
    Ok(resolved)
}

/// Defer symbolic names until we have a receiver. PyO3 argument extraction
/// happens before the method sees the component and its process.
enum ComponentLayer {
    Named(String),
    Physical(Layer),
}

impl<'a, 'py> FromPyObject<'a, 'py> for ComponentLayer {
    type Error = PyErr;
    #[cfg(feature = "stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = Layer::INPUT_TYPE;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(name) = value.extract::<String>() {
            Ok(Self::Named(name))
        } else {
            Layer::extract(value).map(Self::Physical)
        }
    }
}

impl ComponentLayer {
    fn resolve(self, component: &Component) -> PyResult<Layer> {
        let Self::Named(name) = self else {
            let Self::Physical(layer) = self else {
                unreachable!()
            };
            return Ok(layer);
        };
        Python::attach(|py| {
            let (l, d) = if let Some(tech) = &component.technology {
                tech.call_method1(py, "get_layer", (name,))?
                    .extract::<(i16, i16)>(py)?
            } else {
                current::resolve_layer_spec(py, &pyo3::types::PyString::new(py, &name).into_any())?
            };
            Ok(Layer(l, d))
        })
    }
}

/// A GDS layer from Python: a `(layer, datatype)` pair -- `(layer, texttype)`
/// on a text -- a bare layer number (datatype 0), or a PDK layer name.
struct Layer(i16, i16);

impl<'a, 'py> FromPyObject<'a, 'py> for Layer {
    type Error = PyErr;

    /// Accept the same layer specs as `resolve_layer_spec`; only the resolved
    /// result is always a `(layer, datatype)` pair.
    #[cfg(feature = "stubs")]
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = {
        use pyo3::{type_hint_identifier, type_hint_subscript, type_hint_union};
        type_hint_union!(
            type_hint_subscript!(
                type_hint_identifier!("builtins", "tuple"),
                type_hint_identifier!("builtins", "int"),
                type_hint_identifier!("builtins", "int")
            ),
            type_hint_identifier!("builtins", "int"),
            type_hint_identifier!("builtins", "str"),
            <LayerValue as pyo3::PyTypeInfo>::TYPE_HINT
        )
    };

    /// Extracts a layer pair, refusing an unknown layer with an error that says
    /// what a layer is. A `LayerValue` (what `LAYER.WG` is) is not a tuple, so
    /// it is resolved through `gdsfactory.get_layer`, as `resolve_layer` already does.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // A name resolves in the current context's layer map, in Rust; a pair, a bare number (datatype 0) or a
        // `LayerValue` is itself.
        //
        let (layer, datatype) = current::resolve_layer_spec(value.py(), &value.to_owned())?;
        Ok(Layer(layer, datatype))
    }
}

/// The only definition kinds that can be carried as parameter values.
#[derive(Clone, Copy)]
enum ParameterReferenceKind {
    Cell,
    CrossSection,
}

impl ParameterReferenceKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cell => "cell",
            Self::CrossSection => "cross_section",
        }
    }
}

fn extract_reference_kind(value: &Bound<'_, PyAny>) -> PyResult<ParameterReferenceKind> {
    match value.extract::<String>()?.as_str() {
        "cell" => Ok(ParameterReferenceKind::Cell),
        "cross_section" => Ok(ParameterReferenceKind::CrossSection),
        kind => Err(PyTypeError::new_err(format!(
            "unsupported parameter reference kind {kind:?}"
        ))),
    }
}

/// A kind-tagged definition reference from Python:
/// `{"kind": "cross_section", "definition": ..., "params": {...}}`.
#[derive(FromPyObject)]
struct ReferenceInput {
    #[pyo3(item, from_py_with = extract_reference_kind)]
    kind: ParameterReferenceKind,
    #[pyo3(item)]
    definition: String,
    #[pyo3(item)]
    params: std::collections::HashMap<String, ParamInput>,
}

/// The floorplan bend radius a function materializer's parameters name, in
/// database units: a planning-relevant default stays literal. `None` when it names no radius.
///
fn radius_from_params(params: &str) -> Option<i32> {
    dbu_param(params, "radius")
}

/// A materializer's `route_spacing` or `width` parameter, in database units,
/// when it names one: the route's spacing cascade reads them.
///
fn dbu_param(params: &str, key: &str) -> Option<i32> {
    let values: std::collections::BTreeMap<String, gdsf_sdk::gdsf_types::CircuitParam> =
        serde_json::from_str(params).ok()?;
    dbu_of(grid(), key, values.get(key)?.0.as_f64()?).ok()
}

/// A Python routing config as a `Materializer`.
fn config_from_py(value: &Bound<'_, PyAny>) -> PyResult<Materializer> {
    let dict = value.cast::<pyo3::types::PyDict>()?;
    let kind_dict = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("config has no kind"))?
        .cast_into::<pyo3::types::PyDict>()?;
    let (name, params) = if kind_dict.contains("polygons")? {
        (
            gdsf_sdk::gdsf_types::BUILTIN_MATERIALIZER.to_owned(),
            "{}".to_owned(),
        )
    } else if let Some(function) = kind_dict.get_item("function")? {
        let function = function.cast_into::<pyo3::types::PyDict>()?;
        (
            function
                .get_item("name")?
                .ok_or_else(|| PyValueError::new_err("function config has no name"))?
                .extract::<String>()?,
            function
                .get_item("params")?
                .ok_or_else(|| PyValueError::new_err("function config has no params"))?
                .extract::<String>()?,
        )
    } else {
        return Err(PyValueError::new_err("unknown materializer kind"));
    };
    let handles_junctions = match dict.get_item("handles_junctions")? {
        Some(value) if !value.is_none() => value.extract::<bool>()?,
        _ => false,
    };
    let radius = radius_from_params(&params);
    let route_spacing = dbu_param(&params, "route_spacing");
    let width = dbu_param(&params, "width");
    let domain = match dict.get_item("domain")? {
        Some(value) if !value.is_none() => Some(value.extract::<String>()?),
        _ => None,
    };
    Ok(Materializer {
        name,
        params,
        radius,
        route_spacing,
        width,
        domain,
        handles_junctions,
    })
}

/// A `Materializer` as a Python config dict (the inverse of
/// [`config_from_py`]).
fn config_to_py(py: Python<'_>, config: &Materializer) -> PyResult<Py<PyAny>> {
    use pyo3::types::PyDict;
    let kind = PyDict::new(py);
    if config.is_builtin() {
        kind.set_item("polygons", PyDict::new(py))?;
    } else {
        let function = PyDict::new(py);
        function.set_item("name", &config.name)?;
        function.set_item("params", &config.params)?;
        kind.set_item("function", function)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("kind", kind)?;
    dict.set_item("handles_junctions", config.handles_junctions)?;
    dict.set_item("domain", config.domain.clone())?;
    Ok(dict.into_any().unbind())
}

impl ReferenceInput {
    fn into_reference(self) -> Reference {
        let mut params = Params::new();
        for (name, value) in self.params {
            params.set(name, ParamValue::from(value));
        }
        Reference::new(self.definition, params)
    }

    fn into_param_value(self) -> ParamValue {
        let kind = self.kind;
        let reference = self.into_reference();
        match kind {
            ParameterReferenceKind::Cell => ParamValue::Cell(reference),
            ParameterReferenceKind::CrossSection => ParamValue::CrossSection(reference),
        }
    }
}

impl From<ParamInput> for ParamValue {
    fn from(value: ParamInput) -> Self {
        match value {
            ParamInput::None(()) => ParamValue::None,
            ParamInput::Bool(value) => ParamValue::Bool(value),
            ParamInput::Int(value) => ParamValue::Int(value),
            ParamInput::Float(value) => ParamValue::Float(value),
            ParamInput::Str(value) => ParamValue::Str(value),
            ParamInput::Reference(reference) => reference.into_param_value(),
            ParamInput::Dict(pairs) => ParamValue::Map(
                pairs
                    .into_iter()
                    .map(|(key, value)| (key, ParamValue::from(value)))
                    .collect(),
            ),
            ParamInput::Sequence(values) => {
                ParamValue::Sequence(values.into_iter().map(ParamValue::from).collect())
            }
        }
    }
}

/// A parameter value returned to Python.
#[derive(IntoPyObject)]
enum ParamOutput {
    None(NoneOutput),
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Reference(ReferenceOutput),
    // A named type, not a bare `Vec<ParamOutput>`, so the introspection
    // metadata for this recursive variant does not cycle.
    Sequence(ParamSequenceOutput),
    Dict(ParamMapOutput),
}

/// Python `None`, for [`ParamOutput::None`].
///
struct NoneOutput;

impl<'py> IntoPyObject<'py> for NoneOutput {
    type Target = pyo3::types::PyAny;
    type Output = Bound<'py, pyo3::types::PyAny>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(py.None().into_bound(py))
    }
}

/// A sequence parameter returned to Python.
struct ParamSequenceOutput(Vec<ParamOutput>);

impl<'py> IntoPyObject<'py> for ParamSequenceOutput {
    type Target = pyo3::types::PyTuple;
    type Output = Bound<'py, pyo3::types::PyTuple>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        pyo3::types::PyTuple::new(py, self.0)
    }
}

/// A mapping parameter returned to Python (a `dict`), in key order.
struct ParamMapOutput(std::collections::BTreeMap<String, ParamOutput>);

impl<'py> IntoPyObject<'py> for ParamMapOutput {
    type Target = pyo3::types::PyDict;
    type Output = Bound<'py, pyo3::types::PyDict>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let dict = pyo3::types::PyDict::new(py);
        for (key, value) in self.0 {
            dict.set_item(key, value)?;
        }
        Ok(dict)
    }
}

/// A kind-tagged definition reference returned to Python.
#[derive(IntoPyObject)]
struct ReferenceOutput {
    kind: String,
    definition: String,
    params: std::collections::BTreeMap<String, ParamOutput>,
}

impl ReferenceOutput {
    fn new(reference: &Reference, kind: ParameterReferenceKind) -> Self {
        ReferenceOutput {
            kind: kind.as_str().to_owned(),
            definition: reference.definition.clone(),
            params: reference
                .params
                .iter()
                .map(|(name, value)| {
                    (
                        name.to_owned(),
                        ParamOutput::from(gdsf_sdk::gdsf_types::Setting::from(value)),
                    )
                })
                .collect(),
        }
    }
}

impl From<&ParamValue> for ParamOutput {
    fn from(value: &ParamValue) -> Self {
        match value {
            ParamValue::None => ParamOutput::None(NoneOutput),
            ParamValue::Bool(value) => ParamOutput::Bool(*value),
            ParamValue::Int(value) => ParamOutput::Int(*value),
            ParamValue::Float(value) => ParamOutput::Float(*value),
            ParamValue::Str(value) => ParamOutput::Str(value.clone()),
            ParamValue::CrossSection(reference) => ParamOutput::Reference(ReferenceOutput::new(
                reference,
                ParameterReferenceKind::CrossSection,
            )),
            ParamValue::Cell(reference) => ParamOutput::Reference(ReferenceOutput::new(
                reference,
                ParameterReferenceKind::Cell,
            )),
            ParamValue::Sequence(values) => ParamOutput::Sequence(ParamSequenceOutput(
                values.iter().map(ParamOutput::from).collect(),
            )),
            ParamValue::Map(map) => ParamOutput::Dict(ParamMapOutput(
                map.iter()
                    .map(|(key, value)| (key.clone(), ParamOutput::from(value)))
                    .collect(),
            )),
        }
    }
}

/// Canonical boundary data for a reference's already encoded parameters.
impl From<gdsf_sdk::gdsf_types::Setting> for ParamOutput {
    fn from(value: gdsf_sdk::gdsf_types::Setting) -> Self {
        use gdsf_sdk::gdsf_types::Setting;
        match value {
            Setting::None => Self::None(NoneOutput),
            Setting::Bool(value) => Self::Bool(value),
            Setting::Int(value) => Self::Int(value),
            Setting::Float(value) => Self::Float(value),
            Setting::Str(value) => Self::Str(value),
            Setting::Sequence(values) => Self::Sequence(ParamSequenceOutput(
                values.into_iter().map(Self::from).collect(),
            )),
            Setting::Map(values) => Self::Dict(ParamMapOutput(
                values
                    .into_iter()
                    .map(|(key, value)| (key, Self::from(value)))
                    .collect(),
            )),
        }
    }
}

/// The content key of a **built-in** profile reference, or `None` when the name
/// is not one. The rule lives in `gdsf-types`, so the Python
/// side cannot key a built-in differently from the store.
///
#[pyfunction]
fn builtin_key(definition: &str, params: Vec<(String, ParamInput)>) -> Option<u64> {
    let mut resolved = Params::new();
    for (key, value) in params {
        resolved.set(key, ParamValue::from(value));
    }
    Reference::new(definition, resolved)
        .builtin_key()
        .map(|key| key.0)
}

/// The content key of `name` at `params`, folding in the given dependency keys.
///
/// Mirrors the Rust registry's key so the Python SDK shares one cache.
#[pyfunction]
fn content_key(
    name: &str,
    code_hash: u64,
    params: Vec<(String, ParamInput)>,
    dependency_keys: Vec<u64>,
) -> u64 {
    let mut resolved = Params::new();
    for (key, value) in params {
        resolved.set(key, ParamValue::from(value));
    }
    let dependencies: Vec<gdsf_sdk::gdsf_types::CellKey> = dependency_keys
        .into_iter()
        .map(gdsf_sdk::gdsf_types::CellKey)
        .collect();
    model_content_key(
        definition_id(name),
        CodeHash(code_hash),
        ContextId(0),
        &resolved,
        &dependencies,
    )
    .0
}

/// The store's cell name for `name` at `key`: the format is
/// owned by `gdsf-types`, so Python does not hand-roll it.
#[pyfunction]
fn cell_name(name: &str, key: u64) -> String {
    gdsf_sdk::gdsf_types::cell_name(name, CellKey(key))
}

/// A store cell name's definition name and key, or `None` when it is not of
/// that form.
#[pyfunction]
fn parse_cell_name(cell: &str) -> Option<(String, u64)> {
    gdsf_sdk::gdsf_types::parse_cell_name(cell).map(|(name, key)| (name.to_owned(), key.0))
}

/// The module of a qualified name: `mzi.components.mmi` -> `mzi.components`.
#[pyfunction]
fn module_of(name: &str) -> String {
    gdsf_sdk::gdsf_types::conventions::module(name).to_owned()
}

/// The leaf of a qualified name: `mzi.components.mmi` -> `mmi`.
#[pyfunction]
fn leaf_of(name: &str) -> String {
    gdsf_sdk::gdsf_types::conventions::leaf(name).to_owned()
}

fn parse_param_type(value: &str) -> PyResult<gdsf_sdk::gdsf_types::ParamType> {
    use gdsf_sdk::gdsf_types::ParamType;
    match value {
        "int" => Ok(ParamType::Int),
        "float" => Ok(ParamType::Float),
        "str" => Ok(ParamType::Str),
        "bool" => Ok(ParamType::Bool),
        "cross_section" => Ok(ParamType::CrossSection),
        "cell" => Ok(ParamType::Cell),
        "sequence" => Ok(ParamType::Sequence),
        "map" => Ok(ParamType::Map),
        "layer" => Ok(ParamType::Layer),
        "any" => Ok(ParamType::Any),
        other => Err(PyValueError::new_err(format!(
            "unknown parameter type {other:?}"
        ))),
    }
}

fn kind_name(kind: DefinitionKind) -> &'static str {
    match kind {
        DefinitionKind::Primitive => "cell",
        DefinitionKind::Composite => "circuit",
        DefinitionKind::CrossSection => "xsection",
        DefinitionKind::Materializer => "materializer",
        DefinitionKind::Abstract => "abstract",
        DefinitionKind::Simulation => "simulation",
    }
}

fn param_type_name(ty: gdsf_sdk::gdsf_types::ParamType) -> &'static str {
    use gdsf_sdk::gdsf_types::ParamType;
    match ty {
        ParamType::Int => "int",
        ParamType::Float => "float",
        ParamType::Str => "str",
        ParamType::Bool => "bool",
        ParamType::CrossSection => "cross_section",
        ParamType::Cell => "cell",
        ParamType::Sequence => "sequence",
        ParamType::Map => "map",
        ParamType::Layer => "layer",
        ParamType::Any => "any",
    }
}

fn to_py(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// Parses a project circuit file at `<root>/<qualified name>.json`.
fn load_circuit(root: &str, name: &str) -> PyResult<CircuitFile> {
    let path =
        gdsf_sdk::gdsf_types::conventions::file_for(std::path::Path::new(root), name, "json")
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let text = std::fs::read_to_string(&path)
        .map_err(|error| PyValueError::new_err(format!("{}: {error}", path.display())))?;
    CircuitFile::parse_repairing(&text)
        .map(|(file, _repairs)| file)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

mod current;
mod kernel;
mod stack;
mod tech;
mod validation;
mod views;

/// Under Pyodide, the page's shared store tables as this extension's table
/// host: the
/// same `window.gdsfTables` the host page uses, reached through Pyodide's `js`
/// module, so what Python publishes is the page's store.
#[cfg(target_os = "emscripten")]
pub mod page_tables {
    use gdsf_sdk::gdsf_db::{set_table_host, wire, Batch, Rows, TableHost, TableRead};
    use pyo3::prelude::*;

    struct PageTables {
        store: String,
    }

    fn tables(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        py.import("js")?.getattr("gdsfTables")
    }

    fn failed(error: PyErr) -> String {
        format!("the page's store tables failed: {error}")
    }

    impl TableRead for PageTables {
        fn get(&self, table: u8, key: &[u8]) -> Result<Option<Vec<u8>>, String> {
            let answer: String = Python::attach(|py| {
                tables(py)?
                    .call_method1("get", (&self.store, table, wire::hex(key)))?
                    .extract()
            })
            .map_err(failed)?;
            wire::value(&answer)
        }

        fn scan(&self, table: u8, prefix: &[u8]) -> Result<Rows, String> {
            let json: String = Python::attach(|py| {
                tables(py)?
                    .call_method1("scan", (&self.store, table, wire::hex(prefix)))?
                    .extract()
            })
            .map_err(failed)?;
            wire::rows_from_json(&json)
        }

        fn len(&self, table: u8) -> Result<usize, String> {
            Python::attach(|py| {
                tables(py)?
                    .call_method1("len", (&self.store, table))?
                    .extract()
            })
            .map_err(failed)
        }
    }

    impl TableHost for PageTables {
        fn read(&self) -> Box<dyn TableRead + '_> {
            // Live: the page is single-threaded.
            Box::new(PageTables {
                store: self.store.clone(),
            })
        }

        fn apply(&self, batch: Batch) -> Result<(), String> {
            Python::attach(|py| {
                tables(py)?
                    .call_method1("apply", (&self.store, wire::batch_json(&batch)))
                    .map(|_| ())
            })
            .map_err(failed)
        }
    }

    /// Registers the page's tables, when the page has them (the Python-only
    /// harness does not: its stores stay in this process).
    pub fn register(py: Python<'_>) {
        if tables(py).is_ok_and(|tables| !tables.is_none()) {
            set_table_host(Box::new(|path: &std::path::Path| {
                Some(std::sync::Arc::new(PageTables {
                    store: path.to_string_lossy().into_owned(),
                }) as std::sync::Arc<dyn TableHost>)
            }));
        }
    }
}

/// The fingerprint of the module file `file` (absolute),
/// from the SDK's process-wide cache while its closure is current
/// (`gdsf_sdk::code`): `(needs_import_root, fingerprint)`.
/// When no `pyproject.toml` roots the file and `import_root` is `None`, the
/// first is `True`: call again with the directory it is imported from. The
/// fingerprint is `None` for a file that is no project module.
///
#[pyfunction]
#[pyo3(signature = (file, import_root = None))]
fn module_fingerprint(
    py: Python<'_>,
    file: &str,
    import_root: Option<&str>,
) -> (bool, Option<u64>) {
    let found = py.detach(|| {
        gdsf_sdk::code::module_fingerprint(
            std::path::Path::new(file),
            import_root.map(std::path::Path::new),
        )
    });
    match found {
        gdsf_sdk::code::Fingerprint::Of(print) => (false, Some(print)),
        gdsf_sdk::code::Fingerprint::NotAModule => (false, None),
        gdsf_sdk::code::Fingerprint::NeedsImportRoot => (true, None),
    }
}

/// The files of `file`'s closure as last fingerprinted, `(absolute path,
/// digest)` in path order, or `None`.
#[pyfunction]
fn closure_digests(file: &str) -> Option<Vec<(String, u64)>> {
    Some(
        gdsf_sdk::code::closure_digests(std::path::Path::new(file))?
            .into_iter()
            .map(|(path, digest)| (path.to_string_lossy().into_owned(), digest))
            .collect(),
    )
}

/// The `pyproject.toml` directory that roots `file`'s fingerprint, if any.
#[pyfunction]
fn pyproject_root(file: &str) -> Option<String> {
    gdsf_sdk::code::pyproject_root(std::path::Path::new(file))
        .map(|root| root.to_string_lossy().into_owned())
}

/// Resolve against the interpreter's import roots without importing dotted
/// packages. Only the chosen module is executed, by the Python caller.
#[pyfunction]
fn resolve_technology(
    target: &str,
    locate: &Bound<'_, PyAny>,
) -> PyResult<Option<(String, String)>> {
    let mut error = None;
    let selection = gdsf_project::technology::resolve_source(target, |name| {
        match locate
            .call1((name,))
            .and_then(|value| value.extract::<Option<String>>())
        {
            Ok(root) => root.map(std::path::PathBuf::from),
            Err(err) => {
                error = Some(err);
                None
            }
        }
    });
    if let Some(err) = error {
        return Err(err);
    }
    selection
        .map(|s| s.map(|s| (s.owner, s.declaration)))
        .map_err(|e| PyValueError::new_err(e.message))
}
/// A project's top-level importable package, or `None`.
///
#[pyfunction]
fn project_package(root: &str) -> Option<String> {
    gdsf_project::package_of(std::path::Path::new(root))
}

/// All discovered libraries for `root` (local + used `.venv` dependencies), returned as JSON.
#[pyfunction]
fn project_libraries(root: &str) -> PyResult<String> {
    let project =
        gdsf_project::open(root).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    serde_json::to_string(&project.libraries)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Store directory `<project_root>/.gdsf/stores/<library_id>`.
#[pyfunction]
fn library_store_dir(project_root: &str, library_id: &str) -> String {
    gdsf_project::store_dir(std::path::Path::new(project_root), library_id)
        .to_string_lossy()
        .into_owned()
}

/// Deterministically resolves the tech-owning library id for `target` within
/// `project_root`, raising `ValueError` with actionable guidance when ambiguous.
#[pyfunction]
fn project_resolve_context(project_root: &str, target: &str) -> PyResult<String> {
    let project = gdsf_project::open(project_root)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    match project.resolve_context(target) {
        gdsf_project::ContextResolution::Resolved { library } => Ok(library),
        other => Err(pyo3::exceptions::PyValueError::new_err(
            other
                .guidance(target)
                .unwrap_or_else(|| format!("ambiguous library context for {target}")),
        )),
    }
}

/// Run the stage-0 migration scaffolder on a project and return its report as
/// JSON: the mechanical edits applied (or, with `check`, that
/// would be), the spots left for judgement, and the gate (import, own tech,
/// realize) run in the project's interpreter.
///
#[pyfunction]
#[pyo3(signature = (root, check = false, store = None, realize = None))]
fn migrate(
    root: &str,
    check: bool,
    store: Option<String>,
    realize: Option<String>,
) -> PyResult<String> {
    let options = gdsf_migrate::Options {
        check,
        store: store.map(std::path::PathBuf::from),
        realize,
    };
    let report = gdsf_migrate::run(std::path::Path::new(root), &options);
    serde_json::to_string(&report).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// The module under `directory` that defines a layer map,
/// named as a module of the project rooted at `root`, or `None`.
///
#[pyfunction]
fn layer_map_module(root: &str, directory: &str) -> Option<String> {
    gdsf_scan::layer_map_module(std::path::Path::new(root), std::path::Path::new(directory))
}

/// The module under `directory` that defines a declaration of `kind` —
/// `LayerMap`, `LayerStack` or `LayerViews`, named as
/// a module of the project rooted at `root`, or `None`.
///
#[pyfunction]
fn declaration_module(root: &str, directory: &str, kind: &str) -> Option<String> {
    gdsf_scan::declaration_module(
        std::path::Path::new(root),
        std::path::Path::new(directory),
        kind,
    )
}

/// Forgets every cached fingerprint, so the next lookup reads the disk.
#[pyfunction]
fn forget_fingerprints() {
    gdsf_sdk::code::forget();
}

/// Raises when a layout's ports do not sit in the same clockwise order as the
/// anchors of the `symbol` it declares.
///
/// A component draws its symbol as a stylized glyph, so the geometry need not
/// match point for point, but a port *name* must land on the same edge and in
/// the same order in both: otherwise the schematic puts `o1` where the layout
/// does not. Port-name sets must match exactly, including electrical contacts;
/// missing/extra anchors fail, and only two portless interfaces match.
///
/// `symbol` is a bundled library name, as before, or a project-authored path
/// whose SVG text is passed as `svg`. The Python wrapper
/// resolves the path against the definition's package.
///
#[pyfunction]
#[pyo3(signature = (component, symbol, svg = None))]
fn validate_layout_vs_symbol_port_order(
    component: &Component,
    symbol: &str,
    svg: Option<&str>,
) -> PyResult<()> {
    let layout: Vec<PortAnchor> = component
        .inner
        .ports()
        .iter()
        .map(|port| PortAnchor {
            name: port.name.clone(),
            position: [f64::from(port.position[0]), f64::from(port.position[1])],
            angle: port.angle,
        })
        .collect();
    let parsed;
    let template = if let Some(template) = SymbolLibrary::embedded().get(symbol) {
        template
    } else if let Some(svg) = svg {
        parsed = parse_svg(component.inner.factory_name(), svg)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        &parsed
    } else {
        return Err(PyValueError::new_err(format!(
            "unknown bundled symbol {symbol:?} and no SVG source given"
        )));
    };
    let mismatches = layout_symbol_mismatches(&layout, template);
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "layout ports are not in the order of symbol {symbol:?}:\n  {}",
            mismatches.join("\n  ")
        )))
    }
}

/// Shared graph spine geometry; public Python lengths remain microns.
#[pyfunction]
#[pyo3(signature = (from_, to, waypoints, free=None, from_direction=None, to_direction=None))]
fn _endpoint_spine(
    from_: (f64, f64, Option<f64>),
    to: (f64, f64, Option<f64>),
    waypoints: Vec<(f64, f64)>,
    free: Option<bool>,
    from_direction: Option<String>,
    to_direction: Option<String>,
) -> PyResult<Vec<(f64, f64)>> {
    if from_
        .2
        .into_iter()
        .chain(to.2)
        .any(|angle| !angle.is_finite())
    {
        return Err(PyValueError::new_err("endpoint angles must be finite"));
    }
    let points = waypoints
        .into_iter()
        .map(|point| dbu_point(grid(), "waypoint", point))
        .collect::<PyResult<Vec<_>>>()?;
    let direction = |value: Option<String>| {
        value
            .map(|value| {
                serde_json::to_string(&value)
                    .and_then(|text| serde_json::from_str::<gdsf_sdk::gdsf_types::Cardinal>(&text))
                    .map_err(|_| {
                        PyValueError::new_err(
                            "junction direction must be north, east, south or west",
                        )
                    })
            })
            .transpose()
    };
    let (from_direction, to_direction) = (direction(from_direction)?, direction(to_direction)?);
    let (a, b) = (
        dbu_point(grid(), "from", (from_.0, from_.1))?,
        dbu_point(grid(), "to", (to.0, to.1))?,
    );
    let spine = gdsf_sdk::gdsf_types::routing::edge_spine(
        a,
        from_direction
            .map(gdsf_sdk::gdsf_types::Cardinal::angle)
            .or(from_.2),
        b,
        to_direction
            .map(gdsf_sdk::gdsf_types::Cardinal::angle)
            .or(to.2),
        &points,
        free.unwrap_or_else(|| gdsf_sdk::gdsf_types::routing::inferred_free(&points)),
    );
    let spine = if from_direction.is_some() || to_direction.is_some() {
        let interiors = spine
            .get(1..spine.len().saturating_sub(1))
            .unwrap_or_default()
            .to_vec();
        let spine = gdsf_sdk::gdsf_types::junction::repair(
            spine,
            a,
            b,
            &interiors,
            from_direction,
            to_direction,
        )
        .ok_or_else(|| PyValueError::new_err("cannot preserve reserved junction approach"))?;
        if !gdsf_sdk::gdsf_types::junction::simple(&spine) {
            return Err(PyValueError::new_err("junction approach intersects itself"));
        }
        spine
    } else {
        spine
    };
    Ok(spine
        .into_iter()
        .map(|[x, y]| (um(grid(), x), um(grid(), y)))
        .collect())
}

/// A `(layer, datatype)` pair that knows its name.
///
/// It behaves as a pair — `[0]`/`[1]`, iteration, `len`, `== (layer, datatype)`
/// and `tuple(x)` all hold — but it is **not** a `tuple` subclass: PyO3 cannot
/// inherit `PyTuple`, so
/// `isinstance(x, tuple)` is the one difference. `technology.source.literal`
/// reads its `to_source`, so a named pair renders as the name.
///
#[pyclass(name = "LayerValue", frozen)]
struct LayerValue {
    layer: i16,
    datatype: i16,
    name: String,
}

#[pymethods]
impl LayerValue {
    #[new]
    #[pyo3(signature = (value, name = String::new()))]
    fn new(value: &Bound<'_, PyAny>, name: String) -> PyResult<Self> {
        let key = extract_pair(value)?;
        Ok(LayerValue {
            layer: key.layer,
            datatype: key.datatype,
            name,
        })
    }

    #[getter]
    fn layer(&self) -> i16 {
        self.layer
    }

    #[getter]
    fn datatype(&self) -> i16 {
        self.datatype
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    fn __len__(&self) -> usize {
        2
    }

    fn __getitem__(&self, index: isize) -> PyResult<i16> {
        let at = if index < 0 { index + 2 } else { index };
        match at {
            0 => Ok(self.layer),
            1 => Ok(self.datatype),
            _ => Err(PyIndexError::new_err("layer index out of range")),
        }
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pyo3::types::PyList::new(py, [self.layer, self.datatype])?
            .try_iter()?
            .into_any()
            .unbind())
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        if let Ok(other) = other.cast::<LayerValue>() {
            let other = other.borrow();
            return other.layer == self.layer && other.datatype == self.datatype;
        }
        if let Ok((layer, datatype)) = other.extract::<(i16, i16)>() {
            return layer == self.layer && datatype == self.datatype;
        }
        false
    }

    /// The hash of the `(layer, datatype)` pair, so it agrees with
    /// `hash((layer, datatype))`: `LayerValue` equals that tuple, and a value
    /// that equals a tuple must hash like it for a dict keyed by tuples to be
    /// indexed by a name.
    ///
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        // A layer value emulates a `(layer, datatype)` tuple: hashing
        // the pair through Python (rather than a Rust hasher) keeps `LAYER.WG`
        // and `(layer, datatype)` one dict key, so a `(layer,
        // datatype)`-keyed dict (`Component.get_polygons()`) can be indexed by
        // a name.
        let pair = (self.layer, self.datatype).into_pyobject(py)?;
        pair.hash()
    }

    /// `copy`/`pickle` rebuild it through `__new__` (the old tuple subclass
    /// needed this too); the pair and name are the arguments.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let args = ((self.layer, self.datatype), self.name.clone());
        (py.get_type::<LayerValue>(), args).into_py_any(py)
    }

    fn __str__(&self) -> String {
        if self.name.is_empty() {
            format!("({}, {})", self.layer, self.datatype)
        } else {
            self.name.clone()
        }
    }

    fn __repr__(&self) -> String {
        format!("({}, {})", self.layer, self.datatype)
    }

    /// The pair as a declaration: the name when it has one.
    ///
    fn to_source(&self) -> String {
        if self.name.is_empty() {
            format!("({}, {})", self.layer, self.datatype)
        } else {
            py_repr(&self.name)
        }
    }
}

/// A string as Python's `repr` writes it: single-quoted, the escapes Python
/// uses, so a rendered declaration is byte-for-byte what `repr` would give.
fn py_repr(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('\'');
    out
}

/// A `(layer, datatype)` pair from a value that is one, or a bare int.
fn extract_pair(value: &Bound<'_, PyAny>) -> PyResult<gdsf_sdk::gdsf_types::LayerKey> {
    if let Ok(value) = value.cast::<LayerValue>() {
        let value = value.borrow();
        return Ok(gdsf_sdk::gdsf_types::LayerKey::new(
            value.layer,
            value.datatype,
        ));
    }
    if let Ok((layer, datatype)) = value.extract::<(i16, i16)>() {
        return Ok(gdsf_sdk::gdsf_types::LayerKey::new(layer, datatype));
    }
    // A pair that travelled through JSON comes back as a **list**.
    if let Ok(pair) = value.extract::<Vec<i16>>() {
        if let [layer, datatype] = pair.as_slice() {
            return Ok(gdsf_sdk::gdsf_types::LayerKey::new(*layer, *datatype));
        }
    }
    if let Ok(layer) = value.extract::<i16>() {
        return Ok(gdsf_sdk::gdsf_types::LayerKey::new(layer, 0));
    }
    Err(PyTypeError::new_err(format!(
        "cannot read {value:?} as a layer"
    )))
}

/// A `LayerValue` for `key`, named `name`.
fn layer_value(
    py: Python<'_>,
    key: gdsf_sdk::gdsf_types::LayerKey,
    name: &str,
) -> PyResult<Py<LayerValue>> {
    Py::new(
        py,
        LayerValue {
            layer: key.layer,
            datatype: key.datatype,
            name: name.to_owned(),
        },
    )
}

/// A foundry's named layers, `name -> (layer, datatype)`: the Rust
/// [`gdsf_sdk::gdsf_types::LayerMap`] with gdsfactory's read surface.
///
#[pyclass(name = "LayerMap", subclass)]
struct PyLayerMap {
    inner: gdsf_sdk::gdsf_types::LayerMap,
}

#[pymethods]
impl PyLayerMap {
    #[new]
    #[pyo3(signature = (name = String::new(), **layers))]
    fn new(name: String, layers: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
        let mut map = gdsf_sdk::gdsf_types::LayerMap::new(name, Vec::new());
        if let Some(layers) = layers {
            for (key, value) in layers.iter() {
                let key: String = key.extract()?;
                let (layer, datatype): (i16, i16) = value.extract()?;
                map.insert(key, gdsf_sdk::gdsf_types::LayerKey::new(layer, datatype));
            }
        }
        Ok(PyLayerMap { inner: map })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    fn __getattr__(&self, py: Python<'_>, key: &str) -> PyResult<Py<LayerValue>> {
        match self.inner.get(key) {
            Some(value) => layer_value(py, value, key),
            None => Err(PyAttributeError::new_err(format!(
                "layer map {:?} has no layer {key:?}",
                if self.inner.name.is_empty() {
                    "LayerMap"
                } else {
                    &self.inner.name
                }
            ))),
        }
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(name) = key.extract::<String>() {
            let value = self
                .inner
                .get(&name)
                .ok_or_else(|| PyKeyError::new_err(name.clone()))?;
            return Ok(layer_value(py, value, &name)?.into_any());
        }
        let key = extract_pair(key)?;
        (key.layer, key.datatype).into_py_any(py)
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(name) = key.extract::<String>() {
            return Ok(self.inner.contains(&name));
        }
        let key = extract_pair(key)?;
        Ok(self.inner.iter().any(|(_, other)| other == key))
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let names: Vec<String> = self.inner.names().map(str::to_owned).collect();
        Ok(pyo3::types::PyList::new(py, names)?
            .try_iter()?
            .into_any()
            .unbind())
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// The `(name, (layer, datatype))` pairs, in declaration order.
    fn items(&self) -> Vec<(String, (i16, i16))> {
        self.inner
            .iter()
            .map(|(name, key)| (name.to_owned(), (key.layer, key.datatype)))
            .collect()
    }

    /// The layer names, in definition order.
    fn names(&self) -> Vec<String> {
        self.inner.names().map(str::to_owned).collect()
    }

    /// This map as the `LayerMap(...)` call that declares it.
    ///
    fn to_source(&self) -> String {
        if self.inner.is_empty() {
            return format!("LayerMap({})", py_repr(&self.inner.name));
        }
        let mut lines = vec![
            "LayerMap(".to_owned(),
            format!("    {},", py_repr(&self.inner.name)),
        ];
        for (name, key) in self.inner.iter() {
            lines.push(format!("    {name}=({}, {}),", key.layer, key.datatype));
        }
        lines.push(")".to_owned());
        lines.join("\n")
    }

    /// A layer by name, or `default`.
    #[pyo3(signature = (key, default = None))]
    fn get(&self, py: Python<'_>, key: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        match self.inner.get(key) {
            Some(value) => (value.layer, value.datatype).into_py_any(py),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    /// A layer spec as a `(layer, datatype)` pair: a name through the map, a
    /// pair itself, a bare int as `(int, 0)`.
    fn get_layer(&self, spec: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
        if let Ok(name) = spec.extract::<String>() {
            return self
                .inner
                .get(&name)
                .map(|key| (key.layer, key.datatype))
                .ok_or_else(|| PyKeyError::new_err(format!("unknown layer name {name:?}")));
        }
        let key = extract_pair(spec)?;
        Ok((key.layer, key.datatype))
    }

    /// A layer spec as a `(layer, datatype)` pair, as gdsfactory's.
    fn get_layer_tuple(&self, spec: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
        self.get_layer(spec)
    }

    /// The first name bound to a layer spec, or `""`.
    fn get_layer_name(&self, spec: &Bound<'_, PyAny>) -> PyResult<String> {
        let (layer, datatype) = self.get_layer(spec)?;
        Ok(self
            .inner
            .iter()
            .find(|(_, key)| key.layer == layer && key.datatype == datatype)
            .map(|(name, _)| name.to_owned())
            .unwrap_or_default())
    }
}

#[pymodule]
mod _gdsf {
    use pyo3::prelude::*;

    // The web's page tables are registered before anything else; the imperative module body is replaced by the declarative form
    // so PyO3 records the module's members for type-stub generation.
    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        #[cfg(target_os = "emscripten")]
        super::page_tables::register(module.py());
        // The exceptions and the sequence subclasses the extension raises and
        // returns.
        //
        let py = module.py();
        module.add(
            "GdsfDivergenceWarning",
            py.get_type::<super::GdsfDivergenceWarning>(),
        )?;
        module.add("MigrationError", py.get_type::<super::MigrationError>())?;
        super::views::add_sequences(module)?;
        Ok(())
    }

    #[pymodule_export]
    use super::current::clear_build_session;
    #[pymodule_export]
    use super::current::clear_current_session;
    #[pymodule_export]
    use super::current::current_session;
    #[pymodule_export]
    use super::current::factory;
    #[pymodule_export]
    use super::current::factory_names;
    #[pymodule_export]
    use super::current::flush_all_sessions;
    #[pymodule_export]
    use super::current::get_layer;
    #[pymodule_export]
    use super::current::get_layer_name;
    #[pymodule_export]
    use super::current::open_pooled_session;
    #[pymodule_export]
    use super::current::register_factory;
    #[pymodule_export]
    use super::current::register_model_name;
    #[pymodule_export]
    use super::current::rehydrate;
    #[pymodule_export]
    use super::current::resolve_cell_name;
    #[pymodule_export]
    use super::current::resolve_cross_section;
    #[pymodule_export]
    use super::current::resolve_cross_section_name;
    #[pymodule_export]
    use super::current::resolve_materializer_name;
    #[pymodule_export]
    use super::current::resolve_model_name;
    #[pymodule_export]
    use super::current::set_cell_resolver;
    #[pymodule_export]
    use super::current::set_context_provider;
    #[pymodule_export]
    use super::current::set_current_session;
    #[pymodule_export]
    #[pymodule_export]
    use super::current::set_legacy_cross_section;
    #[pymodule_export]
    use super::current::set_profile_consumer;
    #[pymodule_export]
    use super::current::set_profile_resolver;
    #[pymodule_export]
    use super::views::kcl;
    #[pymodule_export]
    use super::views::Bounds;
    #[pymodule_export]
    use super::views::Kcl;
    #[pymodule_export]
    use super::views::MetadataFor;
    #[pymodule_export]
    use super::views::SizeInfo;
    #[pymodule_export]
    use super::views::Trans;
    #[pymodule_export]
    use super::views::Vector;

    #[pymodule_export]
    use super::_endpoint_spine;
    #[pymodule_export]
    use super::_snap_width;
    #[pymodule_export]
    use super::boolean;
    #[pymodule_export]
    use super::builtin_cross_section;
    #[pymodule_export]
    use super::builtin_key;
    #[pymodule_export]
    use super::cell_name;
    #[pymodule_export]
    use super::closure_digests;
    #[pymodule_export]
    use super::component_xor_metrics;
    #[pymodule_export]
    use super::content_key;
    #[pymodule_export]
    use super::dbu;
    #[pymodule_export]
    use super::declaration_module;
    #[pymodule_export]
    use super::extrude;
    #[pymodule_export]
    use super::forget_fingerprints;
    #[pymodule_export]
    use super::klayout_sync;
    #[pymodule_export]
    use super::layer_map_module;
    #[pymodule_export]
    use super::leaf_of;
    #[pymodule_export]
    use super::library_store_dir;
    #[pymodule_export]
    use super::merge;
    #[pymodule_export]
    use super::migrate;
    #[pymodule_export]
    use super::module_fingerprint;
    #[pymodule_export]
    use super::module_of;
    #[pymodule_export]
    use super::parse_cell_name;
    #[pymodule_export]
    use super::project_libraries;
    #[pymodule_export]
    use super::project_package;
    #[pymodule_export]
    use super::project_resolve_context;
    #[pymodule_export]
    use super::pyproject_root;
    #[pymodule_export]
    use super::qr_matrix;
    #[pymodule_export]
    use super::read_gds;
    #[pymodule_export]
    use super::read_top_cell;
    #[pymodule_export]
    use super::rect;
    #[pymodule_export]
    use super::render_component;
    #[pymodule_export]
    use super::render_png;
    #[pymodule_export]
    use super::resolve_technology;
    #[pymodule_export]
    use super::select;
    #[pymodule_export]
    use super::set_grid;
    #[pymodule_export]
    use super::simplify;
    #[pymodule_export]
    use super::snap;
    #[pymodule_export]
    use super::stack::DerivedLayer;
    #[pymodule_export]
    use super::stack::LayerLevel;
    #[pymodule_export]
    use super::stack::LayerStack;
    #[pymodule_export]
    use super::stack::LogicalLayer;
    #[pymodule_export]
    use super::tech::HatchPattern;
    #[pymodule_export]
    use super::tech::LayerView;
    #[pymodule_export]
    use super::tech::LayerViews;
    #[pymodule_export]
    use super::tech::LineStyle;
    #[pymodule_export]
    use super::tech::Material;
    #[pymodule_export]
    use super::text_freetype;
    #[pymodule_export]
    use super::validate_layout_vs_symbol_port_order;
    #[pymodule_export]
    use super::validation::DefaultExpression;
    #[pymodule_export]
    use super::validation::ScalarAnnotation;
    #[pymodule_export]
    use super::write_gds;
    #[pymodule]
    mod kernel {
        #[pymodule_export]
        use crate::kernel::{
            boolean, difference, intersection, orient2d, union, xor, PyBbox, PyBooleanRule,
            PyContour, PyCplxTrans, PyEdge, PyEdgeMode, PyEdgePair, PyEdgePairs, PyEdges,
            PyFillRule, PyMatrix2d, PyMatrix3d, PyMetrics, PyOppositeFilter, PyOrientation,
            PyPointLocation, PyPolygon, PyRectFilter, PyRecursiveShapeIterator, PyRegion,
            PyRegionBuilder, PyShape, PyTrans, PyZeroDistanceMode,
        };

        #[pymodule_export]
        const COORD_MIN: crate::kernel::Scalar = crate::kernel::COORD_MIN;
        #[pymodule_export]
        const COORD_MAX: crate::kernel::Scalar = crate::kernel::COORD_MAX;
    }

    #[pymodule_export]
    use super::Circuit;
    #[pymodule_export]
    use super::Component;
    #[pymodule_export]
    use super::CrossSection;
    #[pymodule_export]
    use super::InfoView;
    #[pymodule_export]
    use super::Instance;
    #[pymodule_export]
    use super::LayerValue;
    #[pymodule_export]
    use super::PortView;
    #[pymodule_export]
    use super::Ports;
    #[pymodule_export]
    use super::PyLayerMap;
    #[pymodule_export]
    use super::Session;
    #[pymodule_export]
    use super::SettingsView;
}
