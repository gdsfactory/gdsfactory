//! Scanning a Python project for gdsfactory10 `@cell` pcells.
//!
//! This is the component browser's data source. It walks a project
//! directory, parses each `.py` file with ruff's parser, and reports every
//! function decorated with `cell` or `<something>.cell`, together with the
//! decorator's source location and the function's parameters.
//!
//! Paths are relative to the project root — the folder holding `pyproject.toml`
//! and the `.gdsf` store — so they are machine-independent and match the
//! locations `@cell` records in the store.

pub mod author;
pub mod libraries;
pub mod symbols;
pub mod testbenches;
pub mod workspace;
pub use libraries::{
    all_packages, declared_dependencies, declared_dependencies_of, default_active_library,
    default_library_hint, ensure_generic_library, generic_library, library_for_definition,
    list_store_dirs, resolve_context, sanitize_store_id, scan_package, set_library_hint_fallback,
    source_dirs, store_dir, stores_root, AmbiguityReason, ContextResolution, DependencyDefinitions,
    Library, LibraryHintFallback, LibraryKind, LibrarySource, GENERIC_LIBRARY_ID,
};
pub use testbenches::Testbench;
pub use workspace::{default_projects_path, WorkspaceProject, WorkspaceProjects};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use gdsf_scan::fingerprint::{self, ScanCache};
use gdsf_types::CircuitFile;

pub use gdsf_scan::analysis::{layer_names_in, layers_by_function};
pub use gdsf_scan::{
    cross_sections_in, is_relevant, materializers_in, models_in, pcells_in, CrossSectionDef,
    MaterializerDef, ModelDef, ModelPort, Param, Pcell,
};

/// The process's [`ScanCache`]: a rescan reads and parses only the files that
/// changed, and fingerprints read from the same cache.
static CACHE: std::sync::Mutex<Option<ScanCache>> = std::sync::Mutex::new(None);

fn with_cache<R>(f: impl FnOnce(&mut ScanCache) -> R) -> R {
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(cache.get_or_insert_with(ScanCache::default))
}

/// A discovered circuit: an un-realized composite authored as a JSON file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Circuit {
    /// The circuit component's declared symbol, if any.
    pub symbol: Option<String>,
    /// Qualified name derived from the file's path (`circuits/mzi.json` ->
    /// `mzi/circuits/mzi.json` -> `mzi.circuits.mzi`), which becomes its `DefinitionId`.
    pub name: String,
    /// Source file, relative to the project root.
    pub file: PathBuf,
}

/// A file a scan could not read, or could only read in part.
///
/// The scan is per file: one unreadable or unparseable file
/// is reported here and the rest of the project is still read. A file listed
/// here keeps the definitions the previous scan had for it, so a broken file
/// never looks deleted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanFailure {
    /// Source file, relative to the project root.
    pub file: PathBuf,
    /// Why it could not be read, or what the parser could not read.
    pub message: String,
}

/// A scanned Python project.
#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    /// Absolute project root.
    pub root: PathBuf,
    /// `[project].name` from `pyproject.toml`, if any.
    pub name: Option<String>,
    /// Discovered pcells, ordered by file then line.
    pub pcells: Vec<Pcell>,
    /// Discovered circuits, ordered by file.
    pub circuits: Vec<Circuit>,
    /// Saved experiments, associated with their separately authored DUT circuit.
    pub testbenches: Vec<Testbench>,
    /// Every `.pic.yml` (gdsfactory netlist) under a `circuits/` directory, as
    /// root-relative files, sorted.
    /// They are importable, not yet circuits: a host can offer to convert one.
    pub pic_yml: Vec<PathBuf>,
    /// Legacy Mosaic/Livewire schematics anywhere in the project source trees.
    pub gsch: Vec<PathBuf>,
    /// Discovered cross-sections, ordered by file then line.
    pub cross_sections: Vec<CrossSectionDef>,
    /// Discovered routing materializers, ordered by file then line.
    pub materializers: Vec<MaterializerDef>,
    /// Discovered models, ordered by file then line.
    ///
    pub models: Vec<ModelDef>,
    /// Every Python module the scan found, as root-relative files, sorted:
    /// where a new definition can go.
    pub modules: Vec<PathBuf>,
    /// Files this scan could not read, or could only read in part, ordered by
    /// file, one entry per file.
    pub failed: Vec<ScanFailure>,
    /// Discovered libraries (local + used `.venv` dependencies),
    /// ordered local-first, then editable, then venv, then built-in `gdsfactory`.
    pub libraries: Vec<Library>,
    /// Definitions discovered in dependency libraries (`.venv` / editable /
    /// built-in `gdsfactory`).
    pub dependencies: DependencyDefinitions,
}

impl Project {
    /// Re-scans the project, keeping the definitions of files the scan could
    /// not read.
    ///
    /// A file that fails to scan must not look deleted: its definitions keep
    /// the identity the previous scan gave them — including their code hash —
    /// so the store neither invalidates them nor drops their realizations. What the scan *did* read from that file still wins,
    /// so a definition the parser recovered is the new one. A file that parsed
    /// cleanly is replaced wholesale, so removing a `@cell` still removes it.
    #[must_use]
    pub fn rescan(&self) -> Project {
        keep_unread(scan_project(&self.root), self)
    }

    /// Re-scans the project from in-memory `sources` — the web build's
    /// filesystem-free counterpart of [`Project::rescan`], which a web host calls
    /// because `wasm32-unknown-unknown` has no filesystem.
    ///
    /// It keeps the definitions of files the scan could not read exactly as
    /// [`Project::rescan`] does.
    #[must_use]
    pub fn rescan_sources(&self, sources: &Sources) -> Project {
        let mut project = keep_unread(open_sources(&self.root, sources), self);
        // A precomputed dependency surface (the wasm `gdsfactory` library) is not
        // in the sources; carry it across a rescan.
        if !self.dependencies.libraries.is_empty() {
            project.attach_dependencies(self.dependencies.clone());
        }
        project
    }

    /// Merges dependency definitions into this project: their libraries join
    /// `libraries` (replacing a synthetic generic entry), their definitions are
    /// kept in `dependencies`, and stores re-resolve. Used by
    /// the web build to attach the precomputed `gdsfactory` surface it cannot
    /// scan from sources.
    pub fn attach_dependencies(&mut self, dependencies: DependencyDefinitions) {
        for lib in &dependencies.libraries {
            match self
                .libraries
                .iter_mut()
                .find(|existing| existing.id == lib.id)
            {
                Some(existing) => *existing = lib.clone(),
                None => self.libraries.push(lib.clone()),
            }
        }
        self.dependencies = dependencies;
        let root = self.root.clone();
        libraries::resolve_library_stores(&root, &mut self.libraries);
        libraries::sort_libraries(&mut self.libraries);
    }

    /// The project's single top-level package, if it has exactly one, from the
    /// scan ([`package_dir_of`]): where a host places a new pcell or circuit.
    #[must_use]
    pub fn package_dir(&self) -> Option<PathBuf> {
        package_dir_of(&self.modules)
    }

    /// The default active tech-owning library id for this project.
    #[must_use]
    pub fn default_active_library(&self) -> String {
        default_active_library(&self.root, &self.libraries)
    }

    /// The library owning `qualified_name`, matched by longest `Library::id` prefix.
    #[must_use]
    pub fn library_for(&self, qualified_name: &str) -> Option<&Library> {
        library_for_definition(&self.libraries, qualified_name)
    }

    /// Deterministically resolves the tech-owning library store for `target`.
    #[must_use]
    pub fn resolve_context(&self, target: &str) -> ContextResolution {
        resolve_context(&self.root, &self.libraries, target)
    }

    /// All tech-owning libraries in this project (each owns a store under
    /// `<root>/.gdsf/stores/<id>/`).
    pub fn tech_owning_libraries(&self) -> impl Iterator<Item = &Library> {
        self.libraries
            .iter()
            .filter(|lib| lib.kind == LibraryKind::TechOwning)
    }
}

/// Keeps the previous scan's definitions for every file this scan could not
/// read: a broken file must not look deleted. Shared by
/// [`Project::rescan`] (the filesystem) and [`Project::rescan_sources`] (the
/// web build's in-memory sources).
fn keep_unread(mut project: Project, previous: &Project) -> Project {
    if project.failed.is_empty() {
        return project;
    }
    carry_over(
        &mut project.pcells,
        &previous.pcells,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    carry_over(
        &mut project.circuits,
        &previous.circuits,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    carry_over(
        &mut project.testbenches,
        &previous.testbenches,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    carry_over(
        &mut project.cross_sections,
        &previous.cross_sections,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    carry_over(
        &mut project.materializers,
        &previous.materializers,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    carry_over(
        &mut project.models,
        &previous.models,
        &project.failed,
        |item| &item.file,
        |item| &item.name,
    );
    project
        .pcells
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    project.circuits.sort_by(|a, b| a.file.cmp(&b.file));
    project.testbenches.sort_by(|a, b| a.file.cmp(&b.file));
    project
        .cross_sections
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    project
        .materializers
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    project
        .models
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    project
}

/// Errors from opening a project.
#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// The project root could not be resolved.
    #[error("reading {path}: {source}")]
    Io {
        /// The path being read.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
}

/// Each file's module fingerprint, against its own root: the
/// nearest `pyproject.toml`, else `root`. A file that is not a module under
/// its root is left out, and its definitions keep their per-function hash.
fn fingerprints_of(
    root: &Path,
    files: impl IntoIterator<Item = PathBuf>,
) -> BTreeMap<PathBuf, u64> {
    with_cache(|cache| {
        let mut out = BTreeMap::new();
        for file in files {
            if out.contains_key(&file) {
                continue;
            }
            let absolute = root.join(&file);
            let (base, pyproject) = fingerprint::fingerprint_root_of(&absolute, root);
            let Ok(relative) = absolute.strip_prefix(&base) else {
                continue;
            };
            let relative = posix(relative);
            if let Some(closure) =
                fingerprint::disk_closure_cached(cache, &base, &relative, pyproject)
            {
                out.insert(file, closure.fingerprint);
            }
        }
        out
    })
}

/// Sets every definition's code hash to its module's fingerprint
/// ([`fingerprints_of`]).
fn fingerprint_definitions(
    root: &Path,
    pcells: &mut [Pcell],
    cross_sections: &mut [CrossSectionDef],
    materializers: &mut [MaterializerDef],
    models: &mut [ModelDef],
) {
    let files = pcells
        .iter()
        .map(|item| item.file.clone())
        .chain(cross_sections.iter().map(|item| item.file.clone()))
        .chain(materializers.iter().map(|item| item.file.clone()))
        .chain(models.iter().map(|item| item.file.clone()));
    let prints = fingerprints_of(root, files);
    for pcell in pcells {
        if let Some(print) = prints.get(&pcell.file) {
            pcell.code_hash = *print;
        }
    }
    for cross in cross_sections {
        if let Some(print) = prints.get(&cross.file) {
            cross.code_hash = *print;
        }
    }
    for materializer in materializers {
        if let Some(print) = prints.get(&materializer.file) {
            materializer.code_hash = *print;
        }
    }
    for model in models {
        if let Some(print) = prints.get(&model.file) {
            model.code_hash = *print;
        }
    }
}

/// A root-relative path, `/`-separated.
fn posix(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Recomputes every definition's fingerprint from the files on disk: after a
/// one-file rescan, a module that imports the file changed too.
pub fn refingerprint(project: &mut Project) {
    fingerprint_definitions(
        &project.root,
        &mut project.pcells,
        &mut project.cross_sections,
        &mut project.materializers,
        &mut project.models,
    );
}

/// Opens and scans a project directory.
///
/// # Errors
///
/// Returns [`ProjectError`] only if the root itself cannot be resolved. A file
/// the scan cannot read is reported in [`Project::failed`] instead, and the
/// rest of the project is still scanned.
pub fn open(root: impl AsRef<Path>) -> Result<Project, ProjectError> {
    let root = dunce::canonicalize(root.as_ref()).map_err(|source| ProjectError::Io {
        path: root.as_ref().to_owned(),
        source,
    })?;
    Ok(scan_project(&root))
}

/// Scans a resolved root, collecting what could not be read: one walk reads
/// each Python file once for all three kinds of definitions, and another the
/// circuits. One file that fails is listed once.
fn scan_project(root: &Path) -> Project {
    let mut python = scan_python(root);
    let (circuits, circuits_failed) = scan_circuits(root);
    let (testbenches, bench_failures) = testbenches::scan(root);
    python.failed.extend(bench_failures);
    let pic_yml = scan_pic_yml(root);
    let gsch = scan_gsch(root);
    python.failed.extend(circuits_failed);
    python
        .failed
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.message.cmp(&b.message)));
    python
        .failed
        .dedup_by(|a, b| a.file == b.file && a.message == b.message);
    let local_libraries = libraries::discover_local_libraries(root, &circuits);
    let mut dependencies =
        libraries::discover_venv_libraries(root, &local_libraries, &python.imports);
    let mut libraries = local_libraries;
    for dep_lib in &dependencies.libraries {
        if !libraries.iter().any(|existing| existing.id == dep_lib.id) {
            libraries.push(dep_lib.clone());
        }
    }
    libraries::resolve_library_stores(root, &mut libraries);
    libraries::sort_libraries(&mut libraries);
    // Sync resolved store_ids back into dependencies.libraries for callers
    // inspecting `dependencies` directly.
    for dep_lib in &mut dependencies.libraries {
        if let Some(resolved) = libraries.iter().find(|l| l.id == dep_lib.id) {
            dep_lib.store_id = resolved.store_id.clone();
        }
    }
    Project {
        root: root.to_owned(),
        name: project_name(root),
        pcells: python.pcells,
        circuits,
        testbenches,
        pic_yml,
        gsch,
        cross_sections: python.cross_sections,
        materializers: python.materializers,
        models: python.models,
        modules: python.files,
        failed: python.failed,
        libraries,
        dependencies,
    }
}

/// What the Python files of a project, or of one file, declare.
#[derive(Default)]
struct Python {
    /// Every Python file seen, root-relative.
    files: Vec<PathBuf>,
    /// Every module imported by any of those files. The venv
    /// dependency scan is seeded from these, not from `pyproject.toml`.
    imports: BTreeSet<String>,
    pcells: Vec<Pcell>,
    cross_sections: Vec<CrossSectionDef>,
    materializers: Vec<MaterializerDef>,
    models: Vec<ModelDef>,
    failed: Vec<ScanFailure>,
}

impl Python {
    /// Adds one file's definitions, read and parsed once through the cache.
    /// Nothing here fails the scan: a file that cannot be read is reported
    /// and skipped, and a file that cannot be fully parsed contributes
    /// everything the parser recovered.
    fn add_file(&mut self, root: &Path, path: &Path) {
        let file = relative(root, path);
        self.files.push(file.clone());
        with_cache(|cache| match cache.analysis(root, path) {
            Ok(analysis) => {
                self.imports.extend(analysis.imports.iter().cloned());
                self.pcells.extend(analysis.pcells.iter().cloned());
                self.cross_sections
                    .extend(analysis.cross_sections.iter().cloned());
                self.materializers
                    .extend(analysis.materializers.iter().cloned());
                self.models.extend(analysis.models.iter().cloned());
                if let Some(message) = &analysis.syntax_error {
                    self.failed.push(ScanFailure {
                        file: file.clone(),
                        message: message.clone(),
                    });
                }
            }
            Err(error) => self.failed.push(ScanFailure {
                file: file.clone(),
                message: format!("could not be read: {error}"),
            }),
        });
    }

    /// Fingerprints the definitions and orders them by file, then line.
    fn finish(mut self, root: &Path) -> Self {
        fingerprint_definitions(
            root,
            &mut self.pcells,
            &mut self.cross_sections,
            &mut self.materializers,
            &mut self.models,
        );
        self.pcells
            .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
        self.cross_sections
            .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
        self.materializers
            .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
        self.models
            .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
        self.files.sort();
        self
    }
}

/// Every Python file of the project's source set (every local library package),
/// read once.
fn scan_python(root: &Path) -> Python {
    let mut python = Python::default();
    for dir in source_dirs(root) {
        for entry in walkdir::WalkDir::new(dir)
            .into_iter()
            .filter_entry(|entry| {
                is_relevant(root, entry.path()) && !libraries::is_nested_project(root, entry.path())
            })
        {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    python.failed.push(walk_failure(root, error));
                    continue;
                }
            };
            if entry.file_type().is_file() && is_python(entry.path()) {
                python.add_file(root, entry.path());
            }
        }
    }
    python.finish(root)
}

/// One Python file, read through the cache.
fn scan_python_file(root: &Path, path: &Path) -> Python {
    let mut python = Python::default();
    if is_python(path) {
        python.add_file(root, path);
    }
    python.finish(root)
}

/// A project's files held in memory, for scanning without a filesystem — the web
/// build. Each entry is a
/// `(root-relative path, source)` pair.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sources {
    /// `[project].name`, if known.
    pub name: Option<String>,
    /// The files: `(root-relative path, source text)`.
    pub files: Vec<(String, String)>,
}

/// Scans in-memory sources into a [`Project`], the filesystem-free counterpart
/// of [`open`].
///
/// A source it cannot read is reported in [`Project::failed`] rather than
/// failing the scan, exactly as `open` does.
#[must_use]
pub fn open_sources(root: impl AsRef<Path>, sources: &Sources) -> Project {
    let root = root.as_ref().to_owned();
    // The in-memory path scans the same source set as the filesystem one: when it cannot derive a package directory (a browser
    // has no `pyproject.toml` to read) the whole served set is the set.
    //
    let sets = source_dirs(&root);
    let in_set = |path: &Path| sets.iter().any(|set| path.starts_with(set));
    let mut pcells = Vec::new();
    let mut cross_sections = Vec::new();
    let mut materializers = Vec::new();
    let mut models = Vec::new();
    let mut circuits = Vec::new();
    let mut testbenches = Vec::new();
    let mut pic_yml = Vec::new();
    let mut gsch = Vec::new();
    let mut failed = Vec::new();
    let mut imports = HashMap::new();
    let mut files = Vec::new();
    for (relative, source) in &sources.files {
        let path = root.join(relative);
        let file = PathBuf::from(relative);
        if is_python(&path) && is_relevant(&root, &path) && in_set(&path) {
            files.push(file.clone());
        }
        if is_python(&path) && in_set(&path) {
            // One parse serves all three kinds and the imports, so a source
            // that does not parse is one failure, not three.
            let analysis = gdsf_scan::analyze(&root, &path, source);
            if let Some(message) = analysis.syntax_error {
                failed.push(ScanFailure { file, message });
            }
            pcells.extend(analysis.pcells);
            cross_sections.extend(analysis.cross_sections);
            materializers.extend(analysis.materializers);
            models.extend(analysis.models);
            imports.insert(relative.replace('\\', "/"), analysis.imports);
        } else if is_pic_yml(&path) {
            if in_circuits_dir(&path) && in_set(&path) {
                pic_yml.push(file.clone());
            }
        } else if is_gsch(&path) && in_set(&path) {
            gsch.push(file);
        } else if is_json(&path) && in_set(&path) {
            if testbenches::is_testbench(source) || testbenches::in_testbenches_dir(&file) {
                match Testbench::parse(&root, &path, source) {
                    Ok(bench) => testbenches.push(bench),
                    Err(message) => failed.push(ScanFailure { file, message }),
                }
                continue;
            }
            match CircuitFile::parse_repairing(source) {
                Ok((circuit, _repairs)) => {
                    if let Some(name) = circuit_name(&root, &path) {
                        circuits.push(Circuit {
                            name,
                            file,
                            symbol: circuit.symbol,
                        });
                    }
                }
                Err(error) => {
                    // Ours by its marker, or by where circuits live.
                    if CircuitFile::declares_circuit(source) || in_circuits_dir(&path) {
                        failed.push(ScanFailure {
                            file,
                            message: format!("could not be parsed: {error}"),
                        });
                    }
                }
            }
        }
    }
    let modules: fingerprint::Modules = sources
        .files
        .iter()
        .filter(|(relative, _)| {
            is_python(Path::new(relative)) && is_relevant(&root, &root.join(relative))
        })
        .map(|(relative, source)| (relative.replace('\\', "/"), source.as_bytes().to_vec()))
        .collect();
    imports.retain(|relative, _| modules.contains_key(relative));
    let prints = fingerprint::fingerprints_in_memory(&modules, imports);
    for pcell in &mut pcells {
        if let Some(print) = prints.get(&posix(&pcell.file)) {
            pcell.code_hash = *print;
        }
    }
    for cross in &mut cross_sections {
        if let Some(print) = prints.get(&posix(&cross.file)) {
            cross.code_hash = *print;
        }
    }
    for materializer in &mut materializers {
        if let Some(print) = prints.get(&posix(&materializer.file)) {
            materializer.code_hash = *print;
        }
    }
    for model in &mut models {
        if let Some(print) = prints.get(&posix(&model.file)) {
            model.code_hash = *print;
        }
    }
    pcells.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    cross_sections.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    materializers.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    models.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    circuits.sort_by(|a, b| a.file.cmp(&b.file));
    testbenches.sort_by(|a, b| a.file.cmp(&b.file));
    pic_yml.sort();
    gsch.sort();
    failed.sort_by(|a, b| a.file.cmp(&b.file).then(a.message.cmp(&b.message)));
    files.sort();
    let libraries = libraries::discover_sources_libraries(
        &root,
        sources.name.as_deref(),
        &sources.files,
        &circuits,
    );
    Project {
        root,
        name: sources.name.clone(),
        pcells,
        circuits,
        testbenches,
        pic_yml,
        gsch,
        cross_sections,
        materializers,
        models,
        modules: files,
        failed,
        libraries,
        dependencies: DependencyDefinitions::default(),
    }
}

/// Scans a project directory for `@cell` pcells.
///
/// A file the scan cannot read, or can only read in part, is reported in the
/// returned failures instead of failing the scan.
pub fn scan(root: impl AsRef<Path>) -> (Vec<Pcell>, Vec<ScanFailure>) {
    let python = scan_python(root.as_ref());
    (python.pcells, python.failed)
}

/// Scans a single Python file for `@cell` pcells.
///
/// The returned pcells' `file` is relative to `root`. This is the targeted
/// counterpart of [`scan`], for re-reading one saved file.
///
/// A file it cannot read, or can only read in part, comes back as a failure
/// rather than an error.
pub fn scan_file(root: impl AsRef<Path>, path: impl AsRef<Path>) -> (Vec<Pcell>, Vec<ScanFailure>) {
    let python = scan_python_file(root.as_ref(), path.as_ref());
    (python.pcells, python.failed)
}

/// Scans a project directory for `@gdsfactory.xsection` declarations.
///
/// A file the scan cannot read, or can only read in part, is reported in the
/// returned failures instead of failing the scan.
pub fn scan_cross_sections(root: impl AsRef<Path>) -> (Vec<CrossSectionDef>, Vec<ScanFailure>) {
    let python = scan_python(root.as_ref());
    (python.cross_sections, python.failed)
}

/// Scans a single Python file for `@gdsfactory.xsection` declarations.
///
/// A file it cannot read, or can only read in part, comes back as a failure
/// rather than an error.
pub fn scan_cross_sections_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
) -> (Vec<CrossSectionDef>, Vec<ScanFailure>) {
    let python = scan_python_file(root.as_ref(), path.as_ref());
    (python.cross_sections, python.failed)
}

/// Scans a project directory for `@gdsfactory.materializer` declarations.
///
/// A file the scan cannot read, or can only read in part, is reported in the
/// returned failures instead of failing the scan.
pub fn scan_materializers(root: impl AsRef<Path>) -> (Vec<MaterializerDef>, Vec<ScanFailure>) {
    let python = scan_python(root.as_ref());
    (python.materializers, python.failed)
}

/// Scans a single Python file for `@gdsfactory.materializer` declarations.
///
/// A file it cannot read, or can only read in part, comes back as a failure
/// rather than an error.
pub fn scan_materializers_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
) -> (Vec<MaterializerDef>, Vec<ScanFailure>) {
    let python = scan_python_file(root.as_ref(), path.as_ref());
    (python.materializers, python.failed)
}

/// Scans a project directory for `@gdsfactory.model` declarations.
///
/// A file the scan cannot read, or can only read in part, is reported in the
/// returned failures instead of failing the scan.
///
pub fn scan_models(root: impl AsRef<Path>) -> (Vec<ModelDef>, Vec<ScanFailure>) {
    let python = scan_python(root.as_ref());
    (python.models, python.failed)
}

/// Scans a single Python file for `@gdsfactory.model` declarations.
///
/// A file it cannot read, or can only read in part, comes back as a failure
/// rather than an error.
pub fn scan_models_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
) -> (Vec<ModelDef>, Vec<ScanFailure>) {
    let python = scan_python_file(root.as_ref(), path.as_ref());
    (python.models, python.failed)
}

/// Re-reads one file's model declarations, keeping the ones the previous scan
/// had for it that this read did not see. See [`rescan_file`].
#[must_use]
pub fn rescan_models_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
    previous: &[ModelDef],
) -> (Vec<ModelDef>, Vec<ScanFailure>) {
    let (mut models, failed) = scan_models_file(&root, &path);
    carry_over(
        &mut models,
        previous,
        &failed,
        |item| &item.file,
        |item| &item.name,
    );
    models.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    (models, failed)
}

/// Re-reads one file, keeping the definitions the previous scan had for it that
/// this read did not see.
///
/// The targeted counterpart of [`Project::rescan`], for re-reading one saved
/// file: a file that cannot be read — a buffer saved mid-edit — keeps what the
/// browser already had for it instead of emptying a list, and a file that reads
/// cleanly is replaced wholesale.
#[must_use]
pub fn rescan_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
    previous: &[Pcell],
) -> (Vec<Pcell>, Vec<ScanFailure>) {
    let (mut pcells, failed) = scan_file(&root, &path);
    carry_over(
        &mut pcells,
        previous,
        &failed,
        |item| &item.file,
        |item| &item.name,
    );
    pcells.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    (pcells, failed)
}

/// Re-reads one file's cross-section declarations, keeping the ones the previous
/// scan had for it that this read did not see. See [`rescan_file`].
#[must_use]
pub fn rescan_cross_sections_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
    previous: &[CrossSectionDef],
) -> (Vec<CrossSectionDef>, Vec<ScanFailure>) {
    let (mut cross_sections, failed) = scan_cross_sections_file(&root, &path);
    carry_over(
        &mut cross_sections,
        previous,
        &failed,
        |item| &item.file,
        |item| &item.name,
    );
    cross_sections.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    (cross_sections, failed)
}

/// Re-reads one file's materializer declarations, keeping the ones the previous
/// scan had for it that this read did not see. See [`rescan_file`].
#[must_use]
pub fn rescan_materializers_file(
    root: impl AsRef<Path>,
    path: impl AsRef<Path>,
    previous: &[MaterializerDef],
) -> (Vec<MaterializerDef>, Vec<ScanFailure>) {
    let (mut materializers, failed) = scan_materializers_file(&root, &path);
    carry_over(
        &mut materializers,
        previous,
        &failed,
        |item| &item.file,
        |item| &item.name,
    );
    materializers.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    (materializers, failed)
}

/// Scans a project directory for circuit files.
///
/// A JSON file is a circuit when it carries the marker field; its name is its
/// root-relative path, without the extension, with dots for directories.
///
/// A circuit file that cannot be read, or that is not valid JSON, is reported
/// in the returned failures instead of failing the scan.
pub fn scan_circuits(root: impl AsRef<Path>) -> (Vec<Circuit>, Vec<ScanFailure>) {
    let root = root.as_ref();
    let mut circuits = Vec::new();
    let mut failed = Vec::new();
    for dir in source_dirs(root) {
        for entry in walkdir::WalkDir::new(dir)
            .into_iter()
            .filter_entry(|entry| {
                is_relevant(root, entry.path()) && !libraries::is_nested_project(root, entry.path())
            })
        {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    failed.push(walk_failure(root, error));
                    continue;
                }
            };
            if !entry.file_type().is_file() || !is_json(entry.path()) {
                continue;
            }
            let path = entry.path();
            let file = relative(root, path);
            let Some(source) = read_source(path, &file, &mut failed) else {
                continue;
            };
            if testbenches::is_testbench(&source) || testbenches::in_testbenches_dir(&file) {
                continue;
            }
            let circuit = match CircuitFile::parse_repairing(&source) {
                Ok((circuit, _repairs)) => circuit,
                Err(error) => {
                    // A JSON file that is not a circuit is none of our business; one
                    // that says it is a circuit and does not parse is a failure, so
                    // it is reported and its previous definition is kept.
                    if CircuitFile::declares_circuit(&source) || in_circuits_dir(path) {
                        failed.push(ScanFailure {
                            file,
                            message: format!("could not be parsed: {error}"),
                        });
                    }
                    continue;
                }
            };
            if let Some(name) = circuit_name(root, path) {
                circuits.push(Circuit {
                    name,
                    file,
                    symbol: circuit.symbol,
                });
            }
        }
    }
    circuits.sort_by(|a, b| a.file.cmp(&b.file));
    (circuits, failed)
}

/// `[project].name` from `pyproject.toml`, if present and parseable. The one
/// owner of a project's name; the Python `write_gds` reads it
/// through here.
///
#[must_use]
pub fn project_name(root: &Path) -> Option<String> {
    let text = fs::read_to_string(root.join("pyproject.toml")).ok()?;
    let value: toml::Value = text.parse().ok()?;
    value
        .get("project")?
        .get("name")?
        .as_str()
        .map(str::to_owned)
}

/// `[tool.gdsfactory.units] dbu` from `pyproject.toml`, if present and
/// parseable: the project's database unit in microns. `None`
/// when the file, the table or a positive value is absent, so the caller keeps
/// the default 1 nm grid.
///
#[must_use]
pub fn project_dbu(root: &Path) -> Option<f64> {
    let text = fs::read_to_string(root.join("pyproject.toml")).ok()?;
    let value: toml::Value = text.parse().ok()?;
    let dbu = value
        .get("tool")?
        .get("gdsfactory")?
        .get("units")?
        .get("dbu")?;
    let dbu = dbu
        .as_float()
        .or_else(|| dbu.as_integer().map(|n| n as f64))?;
    (dbu.is_finite() && dbu > 0.0).then_some(dbu)
}

/// The top-level import names a project's `pyproject.toml` declares it ships,
/// in declaration order.
///
/// Reads the declarations the build backends in use make: hatchling
/// (`[tool.hatch.build.targets.wheel] packages`), setuptools
/// (`[tool.setuptools] packages` / `py-modules`), poetry
/// (`[[tool.poetry.packages]] include`), flit (`[tool.flit.module] name`) and
/// maturin (`[tool.maturin] module-name`). A path (`src/my_pdk`) contributes its
/// last component, a dotted name (`cspdk.si220`) its top-level package.
#[must_use]
pub fn declared_packages(root: &Path) -> Vec<String> {
    fs::read_to_string(root.join("pyproject.toml"))
        .map(|text| declared_packages_of(&text))
        .unwrap_or_default()
}

/// [`declared_packages`] over a `pyproject.toml` body that is already read.
#[must_use]
pub fn declared_packages_of(text: &str) -> Vec<String> {
    let Ok(value) = text.parse::<toml::Value>() else {
        return Vec::new();
    };
    let tool = value.get("tool");
    let mut names: Vec<String> = Vec::new();
    let mut add = |entry: Option<&str>| {
        let Some(entry) = entry else {
            return;
        };
        let leaf = entry.replace('\\', "/");
        let leaf = leaf.trim_end_matches('/');
        let leaf = leaf.rsplit('/').next().unwrap_or(leaf);
        let name = leaf.split('.').next().unwrap_or(leaf);
        if !name.is_empty() && !names.iter().any(|existing| existing == name) {
            names.push(name.to_owned());
        }
    };
    let targets = tool
        .and_then(|tool| tool.get("hatch"))
        .and_then(|hatch| hatch.get("build"))
        .and_then(|build| build.get("targets"));
    for target in ["wheel", "sdist"] {
        if let Some(packages) = targets
            .and_then(|targets| targets.get(target))
            .and_then(|target| target.get("packages"))
            .and_then(toml::Value::as_array)
        {
            for entry in packages {
                add(entry.as_str());
            }
        }
    }
    if let Some(setuptools) = tool.and_then(|tool| tool.get("setuptools")) {
        if let Some(packages) = setuptools.get("packages").and_then(toml::Value::as_array) {
            for entry in packages {
                add(entry.as_str());
            }
        }
        if let Some(modules) = setuptools.get("py-modules").and_then(toml::Value::as_array) {
            for entry in modules {
                add(entry.as_str());
            }
        }
    }
    if let Some(packages) = tool
        .and_then(|tool| tool.get("poetry"))
        .and_then(|poetry| poetry.get("packages"))
        .and_then(toml::Value::as_array)
    {
        for entry in packages {
            add(entry.get("include").and_then(toml::Value::as_str));
        }
    }
    add(tool
        .and_then(|tool| tool.get("flit"))
        .and_then(|flit| flit.get("module"))
        .and_then(|module| module.get("name"))
        .and_then(toml::Value::as_str));
    add(tool
        .and_then(|tool| tool.get("maturin"))
        .and_then(|maturin| maturin.get("module-name"))
        .and_then(toml::Value::as_str));
    names
}

/// A project's top-level **importable** package, or `None`.
///
/// The **declared** packages ([`declared_packages`]) are read in order and the
/// first that resolves to a directory is the package. A distribution
/// `[project] name` is **not** used: `my-pdk` distributes the package `my_pdk`
/// and is not an import name. A project that declares none, or names only
/// packages that are not there, falls back to the first top-level package
/// directory under the root or `src/`, then to the root's own name when the
/// root *is* the package directory (`demo/` holding `demo/`), and to `None` —
/// which is what sends a build of a workspace root to the generic PDK.
///
#[must_use]
pub fn package_of(root: &Path) -> Option<String> {
    for name in declared_packages(root) {
        if package_named(root, &name) {
            return Some(name);
        }
    }
    for base in [root.to_path_buf(), root.join("src")] {
        let Ok(entries) = fs::read_dir(&base) else {
            continue;
        };
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter(|entry| entry.path().join("__init__.py").is_file())
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|name| !name.starts_with('.') && name != "__pycache__")
            .collect();
        names.sort();
        if let Some(name) = names.into_iter().next() {
            return Some(name);
        }
    }
    let basename = root.file_name().and_then(|name| name.to_str())?;
    root.join(basename).is_dir().then(|| basename.to_owned())
}

/// Whether `<root>/<name>` or `<root>/src/<name>` is an importable package.
fn package_named(root: &Path, name: &str) -> bool {
    root.join(name).join("__init__.py").is_file()
        || root.join("src").join(name).join("__init__.py").is_file()
}

/// The directory a project's **source set** starts at: its main library
/// package ([`package_of`]), or the root itself when it has none.
///
/// The scan walks from here, so a `references/` regression tree, a vendored
/// PDK or a nested sample project beside the library is not indexed as if it
/// were the project's own cells.
#[must_use]
pub fn sources_dir(root: &Path) -> PathBuf {
    source_dirs(root)
        .into_iter()
        .next()
        .unwrap_or_else(|| root.to_owned())
}

/// Whether `path` is in the project's source set: relevant ([`is_relevant`]),
/// not inside a nested project, and under one of [`source_dirs`] (each package's, in a multi-package project).
#[must_use]
pub fn in_sources(root: &Path, path: &Path) -> bool {
    is_relevant(root, path) && source_dirs(root).iter().any(|dir| path.starts_with(dir))
}

/// The project's single top-level package, from its scanned modules: a
/// directory directly under the root that has an `__init__.py`, or `None` when
/// there is none or more than one (ambiguous), so the caller falls back to the
/// project root.
///
/// It reads the **scan** rather than the directory, so it works where there is
/// no filesystem — the web build.
#[must_use]
pub fn package_dir_of(modules: &[PathBuf]) -> Option<PathBuf> {
    let mut found: Option<PathBuf> = None;
    for module in modules {
        let mut components = module.components();
        let Some(front) = components.next() else {
            continue;
        };
        // A top-level module is not in a package.
        if components.next().is_none() {
            continue;
        }
        let dir = PathBuf::from(front.as_os_str());
        if !modules
            .iter()
            .any(|module| module == &dir.join("__init__.py"))
        {
            continue;
        }
        match &found {
            Some(package) if package == &dir => {}
            Some(_) => return None,
            None => found = Some(dir),
        }
    }
    found
}

/// Whether a file is a Python source file.
fn is_python(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()) == Some("py")
}

/// Whether a file is a JSON file (a candidate circuit).
fn is_json(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()) == Some("json")
}

/// Whether a file is a gdsfactory `.pic.yml` netlist (a candidate to convert).
fn is_pic_yml(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".pic.yml"))
}

/// Scans for `.pic.yml` netlists under a `circuits/` directory, as root-relative
/// files, sorted. They are not parsed: a document is read only when it is
/// converted.
///
fn scan_pic_yml(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in source_dirs(root) {
        for entry in walkdir::WalkDir::new(dir)
            .into_iter()
            .filter_entry(|entry| {
                is_relevant(root, entry.path()) && !libraries::is_nested_project(root, entry.path())
            })
        {
            let Ok(entry) = entry else { continue };
            if entry.file_type().is_file()
                && is_pic_yml(entry.path())
                && in_circuits_dir(entry.path())
            {
                files.push(relative(root, entry.path()));
            }
        }
    }
    files.sort();
    files
}

fn is_gsch(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()) == Some("gsch")
}

fn scan_gsch(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in source_dirs(root) {
        for entry in walkdir::WalkDir::new(dir)
            .into_iter()
            .filter_entry(|entry| {
                is_relevant(root, entry.path()) && !libraries::is_nested_project(root, entry.path())
            })
        {
            let Ok(entry) = entry else { continue };
            if entry.file_type().is_file() && is_gsch(entry.path()) {
                files.push(relative(root, entry.path()));
            }
        }
    }
    files.sort();
    files
}

/// Whether a path is a circuit file by its place: something under a
/// `circuits/` directory.
///
/// A circuit whose JSON is caught mid-save cannot report its own marker — the
/// marker is what fails to parse — so the place is what tells the scan that the
/// file is ours and has to be reported.
fn in_circuits_dir(path: &Path) -> bool {
    path.parent().is_some_and(|parent| {
        parent
            .components()
            .any(|component| component.as_os_str() == "circuits")
    })
}

/// A path as the scan reports it: relative to the root when it is inside it.
fn relative(root: &Path, path: &Path) -> PathBuf {
    path.strip_prefix(root).unwrap_or(path).to_owned()
}

/// Reads one source file, reporting a failure instead of returning it.
fn read_source(path: &Path, file: &Path, failed: &mut Vec<ScanFailure>) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(source) => Some(source),
        Err(error) => {
            failed.push(ScanFailure {
                file: file.to_owned(),
                message: format!("could not be read: {error}"),
            });
            None
        }
    }
}

/// A walk error as a scan failure; the walk continues past it.
fn walk_failure(root: &Path, error: walkdir::Error) -> ScanFailure {
    let file = relative(root, error.path().unwrap_or(root));
    let message = match error.into_io_error() {
        Some(error) => format!("could not be read: {error}"),
        None => "could not be read".to_owned(),
    };
    ScanFailure { file, message }
}

/// Adds the previous scan's entries for what this scan could not read.
///
/// What could not be read must not look deleted: its entries that the scan did
/// not see keep the identity the previous scan gave them, code hash included,
/// so the store neither invalidates them nor drops their realizations.
///
/// A failure path covers itself **and everything under it**, because a failure
/// is not always a file: a directory the walk could not read — a permission
/// problem, a root that vanished — reports the directory, and matching by
/// equality would drop every definition it contained. An empty path is every
/// path, so a root that cannot be walked keeps the whole previous scan.
fn carry_over<T: Clone>(
    fresh: &mut Vec<T>,
    previous: &[T],
    failed: &[ScanFailure],
    file_of: impl Fn(&T) -> &Path,
    name_of: impl Fn(&T) -> &str,
) {
    for failure in failed {
        for old in previous
            .iter()
            .filter(|item| file_of(item).starts_with(&failure.file))
        {
            let seen = fresh
                .iter()
                .any(|item| file_of(item) == file_of(old) && name_of(item) == name_of(old));
            if !seen {
                fresh.push(old.clone());
            }
        }
    }
}

/// A circuit's qualified name from its path relative to the root.
///
/// `mzi/circuits/mzi.json` becomes `mzi.circuits.mzi`: directories separate with dots,
/// matching the Python-module convention so a rename moves the definition.
fn circuit_name(root: &Path, path: &Path) -> Option<String> {
    // The rule lives in gdsf-types.
    gdsf_types::conventions::qualified_name(root, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_packages_reads_the_build_backends() {
        let text = r#"
            [tool.hatch.build.targets.wheel]
            packages = ["src/my_pdk"]
            [tool.setuptools]
            packages = ["other", "other.sub"]
            py-modules = ["tool"]
            [[tool.poetry.packages]]
            include = "poetic"
            [tool.flit.module]
            name = "flitty"
            [tool.maturin]
            module-name = "rusty._native"
        "#;
        assert_eq!(
            declared_packages_of(text),
            ["my_pdk", "other", "tool", "poetic", "flitty", "rusty"]
        );
    }

    #[test]
    fn a_dotted_declared_package_contributes_its_top_level() {
        let text = "[tool.hatch.build.targets.wheel]\npackages = [\"cspdk.si220\"]\n";
        assert_eq!(declared_packages_of(text), ["cspdk"]);
    }

    #[test]
    fn declared_packages_win_over_other_directories() {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("pyproject.toml"),
            "[tool.hatch.build.targets.wheel]\npackages = [\"my_pdk\"]\n",
        )
        .unwrap();
        for name in ["aaa", "my_pdk"] {
            fs::create_dir(root.path().join(name)).unwrap();
            fs::write(root.path().join(name).join("__init__.py"), "").unwrap();
        }
        assert_eq!(package_of(root.path()).as_deref(), Some("my_pdk"));
    }

    #[test]
    fn a_src_layout_package_is_found() {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("pyproject.toml"),
            "[tool.hatch.build.targets.wheel]\npackages = [\"src/my_pdk\"]\n",
        )
        .unwrap();
        fs::create_dir_all(root.path().join("src/my_pdk")).unwrap();
        fs::write(root.path().join("src/my_pdk/__init__.py"), "").unwrap();
        assert_eq!(package_of(root.path()).as_deref(), Some("my_pdk"));
    }

    #[test]
    fn a_workspace_root_has_no_package() {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("pyproject.toml"),
            "[project]\nname = \"my-pdk\"\n",
        )
        .unwrap();
        fs::create_dir(root.path().join("crates")).unwrap();
        assert_eq!(package_of(root.path()), None);
    }

    #[test]
    fn the_source_set_is_the_declared_package() {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("pyproject.toml"),
            "[tool.hatch.build.targets.wheel]\npackages = [\"my_pdk\"]\n",
        )
        .unwrap();
        fs::create_dir_all(root.path().join("my_pdk/cells")).unwrap();
        fs::write(root.path().join("my_pdk/__init__.py"), "").unwrap();
        fs::write(root.path().join("my_pdk/cells/mmi.py"), "").unwrap();
        // Beside the library: a regression tree and a nested project, each of
        // which would otherwise be scanned as if it were the library's cells.
        fs::create_dir_all(root.path().join("references/pcells")).unwrap();
        fs::write(root.path().join("references/pcells/mmi.py"), "").unwrap();
        fs::create_dir_all(root.path().join("samples/demo/my_pdk")).unwrap();
        fs::write(root.path().join("samples/demo/pyproject.toml"), "").unwrap();
        fs::write(root.path().join("samples/demo/my_pdk/cell.py"), "").unwrap();

        assert_eq!(sources_dir(root.path()), root.path().join("my_pdk"));
        assert!(in_sources(
            root.path(),
            &root.path().join("my_pdk/cells/mmi.py")
        ));
        assert!(!in_sources(
            root.path(),
            &root.path().join("references/pcells/mmi.py")
        ));
        assert!(!in_sources(
            root.path(),
            &root.path().join("samples/demo/my_pdk/cell.py")
        ));
    }

    #[test]
    fn a_project_without_a_package_scans_the_whole_root() {
        let root = tempfile::tempdir().unwrap();
        fs::write(
            root.path().join("pyproject.toml"),
            "[project]\nname=\"x\"\n",
        )
        .unwrap();
        fs::create_dir(root.path().join("scripts")).unwrap();
        assert_eq!(sources_dir(root.path()), root.path());
        assert!(in_sources(
            root.path(),
            &root.path().join("scripts/build.py")
        ));
    }
}
