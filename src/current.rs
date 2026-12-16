//! What the extension holds for the process: the current
//! session, the factory registry, the context provider and the calling cell's
//! module, and the resolution that reads them.
//!
//! The extension imports nothing from `gdsfactory`. It calls Python only through
//! a callable it was handed: a factory wrapper (registered by the decorators)
//! or the context provider (registered by `gdsfactory._context`). A stored
//! reference names its factory by qualified name, so a factory this process has
//! not declared yet is found by importing the module the name names — the
//! reference is data, and its module is the factory's home.
//!

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use gdsf_sdk::gdsf_types::{
    ContextId, FactoryKind, LayerKey, LayerMap, NameBinding, ProcessEntry, ProcessKind,
};

use super::{
    builtin_cross_section, extract_pair, Component, PyLayerMap, ReferenceInput, Session, GRID,
};

/// The open session and the project root it was opened for (`None` when the
/// store was opened lazily, with no `open_store`).
struct CurrentSession {
    session: Py<Session>,
    project_root: Option<String>,
}

/// The process's current session. A `Session`
/// constructed directly is not current until it is made so.
static CURRENT: Mutex<Option<CurrentSession>> = Mutex::new(None);

/// Pool of open sessions keyed by normalized store path, so
/// switching libraries in one Python process reuses each library's LMDB
/// environment without double-opening it.
static SESSIONS: Mutex<Option<HashMap<String, Py<Session>>>> = Mutex::new(None);

/// The callable returning the current build's context id, registered by `gdsfactory._context`.
static CONTEXT_PROVIDER: Mutex<Option<Py<PyAny>>> = Mutex::new(None);

// The Python build driver owns the thread-local consumption stack. Register
// its hook in the same direction as the context provider (no package imports).
static CELL_RESOLVER: Mutex<Option<Py<PyAny>>> = Mutex::new(None);

#[pyfunction]
pub(crate) fn set_cell_resolver(resolver: Py<PyAny>) {
    *lock(&CELL_RESOLVER) = Some(resolver);
}

/// The Python boundary loads a matching lazy export before comparing
/// declarations. Use the same path for a short name in serialized settings.
fn short_cell_factory(py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
    let resolver = lock(&CELL_RESOLVER)
        .as_ref()
        .map(|f| f.clone_ref(py))
        .ok_or_else(|| PyValueError::new_err("no cell resolver registered"))?;
    let qualified = resolver.call1(py, (name,))?.extract::<String>(py)?;
    callable_named(py, &qualified, "cell")?
        .ok_or_else(|| PyValueError::new_err(format!("unknown component {qualified:?}")))
}

static PROFILE_RESOLVER: Mutex<Option<Py<PyAny>>> = Mutex::new(None);
#[pyfunction]
pub(crate) fn set_profile_resolver(resolver: Py<PyAny>) {
    *lock(&PROFILE_RESOLVER) = Some(resolver);
}
pub(crate) fn resolve_profile_spec(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<super::CrossSection> {
    let resolver = lock(&PROFILE_RESOLVER)
        .as_ref()
        .map(|f| f.clone_ref(py))
        .ok_or_else(|| PyValueError::new_err("no cross-section resolver registered"))?;
    Ok(resolver.call1(py, (value,))?.extract(py)?)
}

static PROFILE_CONSUMER: Mutex<Option<Py<PyAny>>> = Mutex::new(None);
#[pyfunction]
pub(crate) fn set_profile_consumer(consumer: Py<PyAny>) {
    *lock(&PROFILE_CONSUMER) = Some(consumer);
}
pub(crate) fn consume_profile(py: Python<'_>, key: u64) -> PyResult<()> {
    let hook = lock(&PROFILE_CONSUMER).as_ref().map(|f| f.clone_ref(py));
    if let Some(f) = hook {
        f.call1(py, (key,))?;
    }
    Ok(())
}

/// gdsfactory 9's `CrossSection(...)` reduction, handed over by
/// `gdsfactory.cross_section.utils` when it is imported.
///
static LEGACY_CROSS_SECTION: Mutex<Option<Py<PyAny>>> = Mutex::new(None);

/// Registers the callable that reduces gdsfactory 9's `CrossSection`
/// arguments to a canonical profile.
#[pyfunction]
pub(crate) fn set_legacy_cross_section(reducer: Py<PyAny>) {
    *lock(&LEGACY_CROSS_SECTION) = Some(reducer);
}

/// The registered gdsfactory9 `CrossSection` reduction, if any.
pub(crate) fn legacy_cross_section(py: Python<'_>) -> Option<Py<PyAny>> {
    lock(&LEGACY_CROSS_SECTION)
        .as_ref()
        .map(|reducer| reducer.clone_ref(py))
}

// Read the same Python context variable as process and store selection.
static BUILD_ORIGIN: Mutex<Option<Py<PyAny>>> = Mutex::new(None);
// Models are declared in the host, not stored layout factories. Keep only
// the engine tags required to replay a selection, not the model bodies.
static MODEL_ENGINES: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

/// Every factory this process declared, by qualified name, with its kind
/// (`cell`, `xsection` or `materializer`). A later
/// declaration under the same name replaces the wrapper.
static FACTORIES: Mutex<BTreeMap<String, (String, Py<PyAny>)>> = Mutex::new(BTreeMap::new());

/// gdsfactory10's generic layer map, the map of context zero.
static GENERIC_LAYERS: Mutex<Option<LayerMap>> = Mutex::new(None);

/// The layer map of each stored context, by id. An id is the content hash of
/// its binding, so one id is one map in every store.
static CONTEXT_LAYERS: Mutex<Option<HashMap<u64, LayerMap>>> = Mutex::new(None);

/// Remembers the layer map of a context this process declared, so names
/// resolve in it before its binding is written: a declaration is written with
/// the build that uses it.
pub(crate) fn remember_context_layers(id: u64, map: LayerMap) {
    lock(&CONTEXT_LAYERS)
        .get_or_insert_with(HashMap::new)
        .entry(id)
        .or_insert(map);
}

thread_local! {
    /// Whether this thread is inside the context provider, so a layer name
    /// resolved while the provider declares a context does not re-enter it.
    static IN_PROVIDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Makes `session` the current session; the grid
/// becomes its grid. `project_root` is the project `open_store` opened it for.
#[pyfunction]
#[pyo3(signature = (session, project_root = None))]
pub(crate) fn set_current_session(
    py: Python<'_>,
    session: Py<Session>,
    project_root: Option<String>,
) {
    let (units, path) = {
        let borrowed = session.borrow(py);
        (borrowed.units, borrowed.path.clone())
    };
    *GRID
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = units;
    let normalized = std::fs::canonicalize(&path)
        .unwrap_or_else(|_| std::path::PathBuf::from(&path))
        .to_string_lossy()
        .into_owned();
    lock(&SESSIONS)
        .get_or_insert_with(HashMap::new)
        .insert(normalized, session.clone_ref(py));
    *lock(&CURRENT) = Some(CurrentSession {
        session,
        project_root,
    });
}

/// Opens (or reuses from the session pool) the store at `path` and makes it
/// the current session.
///
/// When `replace` is true (used by an explicit `open_store(path)`), every other
/// open session is dropped from the pool before `path` is opened so switching
/// stores in a script, test suite, or benchmark releases the previous LMDB
/// environments instead of leaking file descriptors and virtual address space.
#[pyfunction]
#[pyo3(signature = (path, project_root = None, replace = false))]
pub(crate) fn open_pooled_session(
    py: Python<'_>,
    path: &str,
    project_root: Option<String>,
    replace: bool,
) -> PyResult<Py<Session>> {
    let normalized = std::fs::canonicalize(path)
        .unwrap_or_else(|_| std::path::PathBuf::from(path))
        .to_string_lossy()
        .into_owned();
    if replace {
        // Release every other session before opening `path` (dropping outside
        // the mutexes so `Session::drop` cannot re-enter them).
        let kept = {
            let mut pool = lock(&SESSIONS);
            let kept = pool
                .as_mut()
                .and_then(|map| map.remove(&normalized).or_else(|| map.remove(path)));
            let dropped_pool = pool.take();
            drop(pool);
            let dropped_current = lock(&CURRENT).take();
            drop(dropped_pool);
            drop(dropped_current);
            kept
        };
        let session = match kept {
            Some(session) => session,
            None => Py::new(py, Session::new(path)?)?,
        };
        set_current_session(py, session.clone_ref(py), project_root);
        return Ok(session);
    }
    let existing = lock(&SESSIONS)
        .as_ref()
        .and_then(|pool| pool.get(&normalized).or_else(|| pool.get(path)))
        .map(|s| s.clone_ref(py));
    let session = match existing {
        Some(session) => session,
        None => {
            let created = Session::new(path)?;
            let py_session = Py::new(py, created)?;
            let canonical = std::fs::canonicalize(path)
                .unwrap_or_else(|_| std::path::PathBuf::from(path))
                .to_string_lossy()
                .into_owned();
            lock(&SESSIONS)
                .get_or_insert_with(HashMap::new)
                .insert(canonical, py_session.clone_ref(py));
            py_session
        }
    };
    set_current_session(py, session.clone_ref(py), project_root);
    Ok(session)
}

/// Flushes pending declarations on every pooled session.
#[pyfunction]
pub(crate) fn flush_all_sessions(py: Python<'_>) -> PyResult<()> {
    let sessions: Vec<Py<Session>> = {
        let mut all = Vec::new();
        if let Some(pool) = lock(&SESSIONS).as_ref() {
            for session in pool.values() {
                all.push(session.clone_ref(py));
            }
        }
        if let Some(current) = lock(&CURRENT).as_ref() {
            let cur_path = current.session.borrow(py).path.clone();
            if !all.iter().any(|s| s.borrow(py).path == cur_path) {
                all.push(current.session.clone_ref(py));
            }
        }
        all
    };
    for session in sessions {
        let _ = session.borrow(py).flush();
    }
    Ok(())
}

/// The current session, if one is open.
#[pyfunction]
pub(crate) fn current_session(py: Python<'_>) -> Option<Py<Session>> {
    lock(&CURRENT)
        .as_ref()
        .map(|current| current.session.clone_ref(py))
}

/// The store path of the current session, if one is open.
pub(crate) fn current_store_path() -> Option<String> {
    Python::attach(|py| {
        lock(&CURRENT)
            .as_ref()
            .map(|current| current.session.borrow(py).path.clone())
    })
}

/// Returns the pooled session for `path` when known, else the current session: lets a `Component` created in library store B flatten,
/// boolean, or show its child references even after the process moves on to
/// library store A.
pub(crate) fn session_for_path(py: Python<'_>, path: Option<&str>) -> Option<Py<Session>> {
    if let Some(path) = path {
        if let Some(pool) = lock(&SESSIONS).as_ref() {
            if let Some(session) = pool.get(path) {
                return Some(session.clone_ref(py));
            }
            if let Ok(canon) = std::fs::canonicalize(path) {
                let canon_str = canon.to_string_lossy();
                if let Some(session) = pool.get(canon_str.as_ref()) {
                    return Some(session.clone_ref(py));
                }
            }
        }
    }
    current_session(py)
}

/// The project root the current session was opened for, if any.
pub(crate) fn current_project_root() -> Option<String> {
    lock(&CURRENT)
        .as_ref()
        .and_then(|current| current.project_root.clone())
}

/// Registers the callable that returns the current build's context id.
#[pyfunction]
pub(crate) fn set_context_provider(provider: Py<PyAny>, origin: Py<PyAny>) {
    *lock(&BUILD_ORIGIN) = Some(origin);
    *lock(&CONTEXT_PROVIDER) = Some(provider);
}

/// The current build's context id, through the registered provider; zero (gdsfactory10's
/// generic process) when there is none, when it fails, or when the provider is
/// itself running on this thread.
pub(crate) fn context_id(py: Python<'_>) -> u64 {
    if IN_PROVIDER.with(std::cell::Cell::get) {
        return 0;
    }
    let Some(provider) = lock(&CONTEXT_PROVIDER)
        .as_ref()
        .map(|provider| provider.clone_ref(py))
    else {
        return 0;
    };
    IN_PROVIDER.with(|flag| flag.set(true));
    let id = provider
        .call0(py)
        .and_then(|id| id.extract::<u64>(py))
        .unwrap_or(0);
    IN_PROVIDER.with(|flag| flag.set(false));
    id
}

fn build_origin() -> PyResult<String> {
    Python::attach(|py| {
        let provider = lock(&BUILD_ORIGIN).as_ref().map(|p| p.clone_ref(py));
        match provider {
            Some(p) => p.call0(py)?.extract(py),
            None => Ok(String::new()),
        }
    })
}

#[pyfunction]
pub(crate) fn register_model_name(name: String, engine: String) {
    lock(&MODEL_ENGINES).insert(name, engine);
    *lock(&LIVE_NAMES) = None;
}

/// Registers a declared factory's wrapper under its qualified name.
#[pyfunction]
pub(crate) fn register_factory(kind: String, name: String, wrapper: Py<PyAny>) {
    lock(&FACTORIES).insert(name, (kind, wrapper));
    *lock(&LIVE_NAMES) = None;
}

/// The wrapper this process declared under `name`, if any; only one of `kind`
/// when it is given.
#[pyfunction]
#[pyo3(signature = (name, kind = None))]
pub(crate) fn factory(py: Python<'_>, name: &str, kind: Option<&str>) -> Option<Py<PyAny>> {
    lock(&FACTORIES).get(name).and_then(|(found, wrapper)| {
        (kind.is_none_or(|kind| kind == found)).then(|| wrapper.clone_ref(py))
    })
}

/// The qualified names this process declared, sorted; only one kind when
/// `kind` is given.
#[pyfunction]
#[pyo3(signature = (kind = None))]
pub(crate) fn factory_names(kind: Option<&str>) -> Vec<String> {
    lock(&FACTORIES)
        .iter()
        .filter(|(_, (found, _))| kind.is_none_or(|kind| kind == found))
        .map(|(name, _)| name.clone())
        .collect()
}

fn leaf(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

// Registration is infrequent compared with lookup. A snapshot contains
// only names, not Python objects; holding it across a read cannot run Python.
static LIVE_NAMES: Mutex<Option<std::sync::Arc<gdsf_sdk::LiveNames>>> = Mutex::new(None);

pub(crate) fn factory_scope() -> PyResult<gdsf_sdk::FactoryScope> {
    let live = lock(&LIVE_NAMES)
        .get_or_insert_with(|| {
            let mut names = gdsf_sdk::LiveNames::default();
            for (name, (kind, _)) in lock(&FACTORIES).iter() {
                let map = match kind.as_str() {
                    "cell" => &mut names.cells,
                    "xsection" => &mut names.profiles,
                    "materializer" => &mut names.materializers,
                    _ => continue,
                };
                map.entry(leaf(name).to_owned())
                    .or_default()
                    .push(name.clone());
            }
            for (name, engine) in lock(&MODEL_ENGINES).iter() {
                names
                    .models
                    .entry(leaf(name).to_owned())
                    .or_default()
                    .push((name.clone(), engine.clone()));
            }
            std::sync::Arc::new(names)
        })
        .clone();
    Ok(gdsf_sdk::FactoryScope {
        origin: build_origin()?,
        live,
        root: current_project_root(),
    })
}

fn session_call<T>(
    py: Python<'_>,
    read: impl FnOnce(&Session) -> PyResult<T>,
) -> PyResult<Option<T>> {
    let Some(session) = current_session(py) else {
        return Ok(None);
    };
    let session = session.borrow(py);
    read(&session).map(Some)
}

/// Resolve over stored factories and, when requested, live declarations.
/// Building a cell publishes it; publication must not change which of two
/// already declared factories a caller sees.
#[pyfunction]
#[pyo3(signature = (name, process = false, *, record_missing = true))]
pub(crate) fn resolve_cell_name(
    py: Python<'_>,
    name: &str,
    process: bool,
    record_missing: bool,
) -> PyResult<Option<String>> {
    let candidates = session_call(py, |session| session.cell_factories(name))?.unwrap_or_default();
    if name.contains('.') {
        let found = candidates.iter().any(|candidate| candidate == name)
            || (process
                && lock(&FACTORIES)
                    .get(name)
                    .is_some_and(|(kind, _)| kind == "cell"));
        if process && (found || record_missing) {
            session_call(py, |session| {
                session.record_binding(gdsf_sdk::gdsf_types::NameBinding::QualifiedCell {
                    name: name.to_owned(),
                    present: found,
                });
                Ok(())
            })?;
        }
        return Ok(found.then(|| name.to_owned()));
    }
    let scope = if process {
        factory_scope()?
    } else {
        gdsf_sdk::FactoryScope {
            origin: build_origin()?,
            root: current_project_root(),
            ..Default::default()
        }
    };
    resolve_short(
        py,
        &scope,
        FactoryKind::Cell,
        name,
        candidates,
        process,
        record_missing,
    )
}

/// Record the observable answer, not a particular call stack. A provisional
/// miss while loading lazy categories is not an observed absence.
fn resolve_short(
    py: Python<'_>,
    scope: &gdsf_sdk::FactoryScope,
    kind: FactoryKind,
    name: &str,
    stored: Vec<String>,
    record: bool,
    record_missing: bool,
) -> PyResult<Option<String>> {
    let candidates = scope.select(&kind, name, stored);
    let model = matches!(kind, FactoryKind::Model(_));
    if record && (record_missing || !candidates.is_empty()) {
        session_call(py, |session| {
            session.record_binding(NameBinding::Factory {
                kind,
                name: name.to_owned(),
                candidates: candidates.clone(),
            });
            Ok(())
        })?;
    }
    match candidates.as_slice() {
        [target] => Ok(Some(target.clone())),
        [] => Ok(None),
        _ if model => Ok(None), // model lookup is optional, including on ambiguity
        _ => Err(PyValueError::new_err(format!(
            "{name:?} is ambiguous: {}",
            candidates.join(", ")
        ))),
    }
}

#[pyfunction]
pub(crate) fn resolve_materializer_name(py: Python<'_>, name: &str) -> PyResult<Option<String>> {
    let stored = session_call(py, |session| {
        session.flush()?;
        session
            .project
            .session()
            .map_err(super::to_py)?
            .factories_named(name, gdsf_sdk::gdsf_types::DefinitionKind::Materializer)
            .map_err(super::to_py)
    })?
    .unwrap_or_default();
    resolve_short(
        py,
        &factory_scope()?,
        FactoryKind::Materializer,
        name,
        stored,
        true,
        true,
    )
}

#[pyfunction]
#[pyo3(signature=(name, engine=None))]
pub(crate) fn resolve_model_name(
    py: Python<'_>,
    name: &str,
    engine: Option<String>,
) -> PyResult<Option<String>> {
    resolve_short(
        py,
        &factory_scope()?,
        FactoryKind::Model(engine),
        name,
        vec![],
        true,
        true,
    )
}

/// The qualified name a cross-section `name` stands for:
/// itself when it has a dot, else the one cross-section factory with that leaf,
/// the store's and this process's. A PDK prefix restricts the search to
/// that package; an unscoped lookup uses the build.
/// A name nothing matches comes back unchanged for the library fallback.
#[pyfunction]
#[pyo3(signature = (name, prefix = None))]
pub(crate) fn resolve_cross_section_name(
    py: Python<'_>,
    name: &str,
    prefix: Option<&str>,
) -> PyResult<String> {
    if name.contains('.') {
        return Ok(name.to_owned());
    }
    let stored =
        session_call(py, |session| session.cross_section_factories(name))?.unwrap_or_default();
    let scope = factory_scope()?;
    if let Some(prefix) = prefix.filter(|prefix| !prefix.is_empty()) {
        let candidates = scope.scoped_profiles(name, prefix, stored);
        // Record before returning or raising: even a caught ambiguity can
        // determine the geometry of a cached ancestor.
        if let Some(session) = current_session(py) {
            session
                .borrow(py)
                .record_binding(gdsf_sdk::gdsf_types::NameBinding::ScopedProfile {
                    prefix: prefix.to_owned(),
                    name: name.to_owned(),
                    candidates: candidates.clone(),
                });
        }
        return match candidates.as_slice() {
            [] => Ok(name.to_owned()),
            [target] => Ok(target.clone()),
            _ => Err(PyValueError::new_err(format!(
                "{name:?} is ambiguous: {}",
                candidates.join(", ")
            ))),
        };
    }
    Ok(
        resolve_short(py, &scope, FactoryKind::Profile, name, stored, true, true)?
            .unwrap_or_else(|| name.to_owned()),
    )
}

/// The callable a qualified `name` names: this process's wrapper, else the
/// attribute of the module the name names, imported (declaring it registers its
/// wrapper).
pub(crate) fn callable_named(
    py: Python<'_>,
    name: &str,
    kind: &str,
) -> PyResult<Option<Py<PyAny>>> {
    if let Some(wrapper) = factory(py, name, Some(kind)) {
        return Ok(Some(wrapper));
    }
    let (module, attribute) = match name.rsplit_once('.') {
        Some(parts) => parts,
        None => return Ok(None),
    };
    let Ok(module) = py.import(module) else {
        return Ok(None);
    };
    if let Some(wrapper) = factory(py, name, Some(kind)) {
        return Ok(Some(wrapper));
    }
    Ok(module.getattr(attribute).ok().map(Bound::unbind))
}

/// A stored cross-section reference resolved to its profile: the built-in,
/// else the factory it names called with its parameters.
#[pyfunction]
pub(crate) fn resolve_cross_section<'py>(
    py: Python<'py>,
    reference: &Bound<'py, pyo3::types::PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let definition: String = reference
        .get_item("definition")?
        .ok_or_else(|| PyKeyError::new_err("definition"))?
        .extract()?;
    if definition == gdsf_sdk::gdsf_types::BUILTIN_CROSS_SECTION
        || definition == gdsf_sdk::gdsf_types::BUILTIN_INLINE_CROSS_SECTION
    {
        let full = pyo3::types::PyDict::new(py);
        full.set_item("kind", "cross_section")?;
        for (key, value) in reference.iter() {
            full.set_item(key, value)?;
        }
        let input: ReferenceInput = full.extract()?;
        return Ok(Bound::new(py, builtin_cross_section(input)?)?.into_any());
    }
    let definition = resolve_cross_section_name(py, &definition, None)?;
    let wrapper = callable_named(py, &definition, "xsection")?
        .ok_or_else(|| PyValueError::new_err(format!("unknown cross-section {definition:?}")))?;
    let params = rehydrate_params(py, reference)?;
    wrapper.bind(py).call((), Some(&params))
}

/// The inverse of the boundary form: a kind-tagged reference dict becomes the
/// object it names — a cross-section factory call, or a sub-cell — and anything
/// else comes back unchanged.
#[pyfunction]
pub(crate) fn rehydrate<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(sequence) = value.cast::<pyo3::types::PyList>() {
        let items = sequence
            .iter()
            .map(|item| rehydrate(py, &item))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(pyo3::types::PyList::new(py, items)?.into_any());
    }
    if let Ok(sequence) = value.cast::<pyo3::types::PyTuple>() {
        let items = sequence
            .iter()
            .map(|item| rehydrate(py, &item))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(pyo3::types::PyTuple::new(py, items)?.into_any());
    }
    let Ok(dict) = value.cast::<pyo3::types::PyDict>() else {
        return Ok(value.clone());
    };
    let Some(kind) = dict.get_item("kind")? else {
        return rehydrate_map(py, dict);
    };
    let Ok(kind) = kind.extract::<String>() else {
        return rehydrate_map(py, dict);
    };
    if kind == "literal" {
        // Share the strict authored schema with circuit parameters and terminals.
        use gdsf_sdk::gdsf_types::{CircuitParam, CrossSectionSpec, ParamValue};
        let text: String = py
            .import("json")?
            .call_method1("dumps", (dict,))?
            .extract()?;
        let CircuitParam(ParamValue::CrossSection(r)) = serde_json::from_str::<CircuitParam>(&text)
            .map_err(|e| PyValueError::new_err(format!("invalid literal cross-section: {e}")))?
        else {
            return Err(PyValueError::new_err("invalid literal cross-section"));
        };
        let CrossSectionSpec::Literal { dbu_m, profile } = CrossSectionSpec::from_reference(&r)
        else {
            return Err(PyValueError::new_err("invalid physical profile"));
        };
        if dbu_m != super::grid().db_in_meters {
            return Err(PyValueError::new_err("incompatible profile grid"));
        }
        return Ok(Bound::new(py, super::CrossSection::frozen(profile))?.into_any());
    }
    if kind == "map" {
        let entries = dict
            .get_item("entries")?
            .ok_or_else(|| PyKeyError::new_err("entries"))?;
        return rehydrate_map(py, entries.cast::<pyo3::types::PyDict>()?);
    }
    if kind != "cell" && kind != "cross_section" {
        return rehydrate_map(py, dict);
    }
    if kind == "cross_section" {
        return resolve_cross_section(py, dict);
    }
    let definition: String = dict
        .get_item("definition")?
        .ok_or_else(|| PyKeyError::new_err("definition"))?
        .extract()?;
    let params = rehydrate_params(py, dict)?;
    if !definition.contains(['.', '@']) {
        return short_cell_factory(py, &definition)?
            .bind(py)
            .call((), Some(&params));
    }
    if let Some(wrapper) = factory(py, &definition, Some("cell")) {
        return wrapper.bind(py).call((), Some(&params));
    }
    load_component(py, &definition)?
        .map(|component| Bound::new(py, component).map(Bound::into_any))
        .transpose()?
        .ok_or_else(|| PyValueError::new_err(format!("unknown component {definition:?}")))
}

/// Decode a serialized reference's arguments once, before calling its factory.
fn rehydrate_params<'py>(
    py: Python<'py>,
    reference: &Bound<'py, pyo3::types::PyDict>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let params = pyo3::types::PyDict::new(py);
    if let Some(recorded) = reference.get_item("params")? {
        if !recorded.is_none() {
            for (name, inner) in recorded.cast::<pyo3::types::PyDict>()?.iter() {
                params.set_item(name, rehydrate(py, &inner)?)?;
            }
        }
    }
    Ok(params)
}

/// Resolve the entries of a literal dictionary without interpreting its own
/// keys as a reference discriminator.
fn rehydrate_map<'py>(
    py: Python<'py>,
    entries: &Bound<'py, pyo3::types::PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let result = pyo3::types::PyDict::new(py);
    for (name, inner) in entries.iter() {
        result.set_item(name, rehydrate(py, &inner)?)?;
    }
    Ok(result.into_any())
}

/// A stored cell by name from the current session, with the settings its
/// artifact recorded.
pub(crate) fn load_component(py: Python<'_>, name: &str) -> PyResult<Option<Component>> {
    Ok(session_call(py, |session| session.load_with_settings(name))?.flatten())
}

/// A cell factory by name, called with no arguments: this process's wrapper,
/// the store's resolution of the name, or the module the name names.
pub(crate) fn build_named_cell<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if !name.contains('.') {
        return short_cell_factory(py, name)?.bind(py).call0();
    }
    let qualified = resolve_cell_name(py, name, true, true)?.unwrap_or_else(|| name.to_owned());
    let wrapper = callable_named(py, &qualified, "cell")?
        .ok_or_else(|| PyValueError::new_err(format!("no cell factory named {name:?}")))?;
    wrapper.bind(py).call0()
}

/// Registers gdsfactory10's generic layer map, the map context zero resolves names in.
#[pyfunction]
pub(crate) fn set_generic_layers(layers: PyRef<'_, PyLayerMap>) {
    *lock(&GENERIC_LAYERS) = Some(layers.inner.clone());
}

/// The layer map the current build's context resolves names in: its stored record's, else gdsfactory10's generic map.
fn context_layers(py: Python<'_>) -> Option<LayerMap> {
    let id = context_id(py);
    if id != 0 {
        if let Some(map) = lock(&CONTEXT_LAYERS)
            .get_or_insert_with(HashMap::new)
            .get(&id)
        {
            return Some(map.clone());
        }
        let stored = session_call(py, |session| {
            let store = session.project.session().map_err(super::to_py)?;
            let Some(record) = store.context(ContextId(id)).map_err(super::to_py)? else {
                return Ok(None);
            };
            let Some(fingerprint) = record.entries.get(&ProcessKind::LayerMap) else {
                return Ok(None);
            };
            let bytes = store
                .process(ProcessKind::LayerMap, *fingerprint)
                .map_err(super::to_py)?;
            Ok(bytes.and_then(|bytes| match ProcessEntry::decode(&bytes) {
                Some(ProcessEntry::LayerMap(map)) => Some(map),
                _ => None,
            }))
        })
        .ok()
        .flatten()
        .flatten();
        if let Some(map) = stored {
            lock(&CONTEXT_LAYERS)
                .get_or_insert_with(HashMap::new)
                .insert(id, map.clone());
            return Some(map);
        }
    }
    lock(&GENERIC_LAYERS).clone()
}

/// A layer spec as a `(layer, datatype)` pair: a name through the current
/// context's layer map, else a pair, a `LayerValue` or a bare number.
pub(crate) fn resolve_layer_spec(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
    if let Ok(name) = value.extract::<String>() {
        let map = context_layers(py);
        return map
            .as_ref()
            .and_then(|map| map.get(&name))
            .map(|key| (key.layer, key.datatype))
            .ok_or_else(|| PyKeyError::new_err(format!("unknown layer name {name:?}")));
    }
    extract_pair(value)
        .map(|key: LayerKey| (key.layer, key.datatype))
        .map_err(|_| {
            let shown = value
                .repr()
                .map_or_else(|_| "?".to_owned(), |repr| repr.to_string());
            PyTypeError::new_err(format!(
                "a layer is a (layer, datatype) pair of 16-bit integers, e.g. (1, 0); got {shown}"
            ))
        })
}

/// A layer spec as the current context resolves it.
#[pyfunction]
pub(crate) fn get_layer(py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<(i16, i16)> {
    resolve_layer_spec(py, spec)
}

/// The name the current context's layer map binds to a layer spec, or `""`.
#[pyfunction]
pub(crate) fn get_layer_name(py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(layer_name(py, resolve_layer_spec(py, spec)?))
}

/// The first name the current context's layer map binds to `pair`, or `""`.
pub(crate) fn layer_name(py: Python<'_>, pair: (i16, i16)) -> String {
    context_layers(py)
        .and_then(|map| {
            map.iter()
                .find(|(_, key)| key.layer == pair.0 && key.datatype == pair.1)
                .map(|(name, _)| name.to_owned())
        })
        .unwrap_or_default()
}
