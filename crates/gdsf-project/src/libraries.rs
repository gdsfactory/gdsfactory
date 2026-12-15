//! Multi-library discovery, tech-owning partitioning, used-`.venv` dependency
//! indexing, and per-library store paths.
//!
//! A project has one `.venv` and one `.gdsf/` state directory, and may contain
//! or depend on several **libraries**:
//!
//! - **Tech-owning libraries** declare their own `LayerMap` (e.g.
//!   `cspdk.si220.cband`, `cspdk.si500`, `ph18da`, `ph18dab`, `demo`,
//!   `gdsfactory`) and own a self-contained LMDB store under
//!   `<project>/.gdsf/stores/<library-id>/`.
//! - **Tech-inheriting (design) libraries** declare definitions or circuits
//!   without declaring a `LayerMap` of their own (e.g. `mycspdk`, `myph18da`)
//!   and reuse the tech and store of the tech-owning library they inherit.
//!

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::UNIX_EPOCH;

use gdsf_scan::{is_relevant, CrossSectionDef, MaterializerDef, ModelDef, Pcell};
use serde::{Deserialize, Serialize};

use crate::{
    declared_packages, fingerprint_definitions, is_json, is_python, relative, with_cache, Circuit,
};

/// The built-in generic library id (`gdsfactory`).
pub const GENERIC_LIBRARY_ID: &str = "gdsfactory";

/// Directories ignored when auto-discovering fallback top-level packages under
/// a project root without explicit backend `packages` declarations.
const FALLBACK_IGNORED_DIRS: &[&str] = &[
    "__pycache__",
    "bench",
    "benchmarks",
    "build",
    "dist",
    "doc",
    "docs",
    "examples",
    "node_modules",
    "notebooks",
    "references",
    "scripts",
    "target",
    "test",
    "tests",
    "tools",
    "venv",
];

/// Where a discovered library's source lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibrarySource {
    /// Inside the open project's source tree (editable and watched).
    Local,
    /// Installed as an editable/path dependency from outside `site-packages`.
    Editable,
    /// Installed inside `.venv`'s `site-packages` (read-only).
    Venv,
    /// Built-in `gdsfactory` SDK library.
    Builtin,
}

/// Whether a library declares its own tech (`LayerMap`) or inherits one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryKind {
    /// Declares its own `LayerMap` and owns a self-contained store.
    TechOwning,
    /// Declares definitions/circuits without a `LayerMap`; inherits a base
    /// tech-owning library's tech and store.
    TechInheriting,
}

/// A discovered Python library (local or dependency).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Library {
    /// Dotted package or subpackage id (e.g. `cspdk.si220.cband`, `ph18da`,
    /// `mycspdk`, `gdsfactory`).
    pub id: String,
    /// Whether the library owns a tech stack or inherits one.
    pub kind: LibraryKind,
    /// The tech-owning library id whose store and process this library uses.
    /// Equal to `id` when `kind == LibraryKind::TechOwning`.
    pub store_id: String,
    /// Where the library's files live.
    pub source: LibrarySource,
    /// Whether in-place source edits are disallowed (`Venv` / `Builtin`).
    pub read_only: bool,
    /// Import root against which relative module paths resolve.
    pub root: PathBuf,
    /// Package directory on disk for this library.
    pub dir: PathBuf,
    /// Module declaring `LayerMap`, when `TechOwning`.
    pub layer_map_module: Option<String>,
    /// Dotted import names referenced by modules in this library.
    pub imports: Vec<String>,
}

/// Definitions collected from a scanned dependency package.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DependencyDefinitions {
    /// Discovered dependency libraries.
    pub libraries: Vec<Library>,
    /// Discovered pcells across dependency libraries.
    pub pcells: Vec<Pcell>,
    /// Discovered cross-sections across dependency libraries.
    pub cross_sections: Vec<CrossSectionDef>,
    /// Discovered materializers across dependency libraries.
    pub materializers: Vec<MaterializerDef>,
    /// Discovered models across dependency libraries.
    pub models: Vec<ModelDef>,
    /// Discovered circuits across dependency libraries.
    pub circuits: Vec<Circuit>,
    /// Testbench templates in dependency packages, relative to their import root.
    #[serde(default)]
    pub testbenches: Vec<crate::Testbench>,
}

/// Directory holding all per-library LMDB stores for `project_root`:
/// `<project_root>/.gdsf/stores`.
#[must_use]
pub fn stores_root(project_root: &Path) -> PathBuf {
    project_root.join(".gdsf").join("stores")
}

/// Sanitizes a library id into a single safe directory name under `.gdsf/stores/`.
#[must_use]
pub fn sanitize_store_id(store_id: &str) -> String {
    let mut out = String::with_capacity(store_id.len());
    for ch in store_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('.');
    if trimmed.is_empty() || trimmed.contains("..") {
        GENERIC_LIBRARY_ID.to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Path to the LMDB store directory for `store_id` inside `project_root`:
/// `<project_root>/.gdsf/stores/<store_id>`.
#[must_use]
pub fn store_dir(project_root: &Path, store_id: &str) -> PathBuf {
    stores_root(project_root).join(sanitize_store_id(store_id))
}

/// Lists existing library store directories under `<project_root>/.gdsf/stores/`,
/// returning `(store_id, path)` sorted by `store_id`.
#[must_use]
pub fn list_store_dirs(project_root: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = fs::read_dir(stores_root(project_root)) else {
        return Vec::new();
    };
    let mut stores: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if name.starts_with('.') {
                return None;
            }
            Some((name, entry.path()))
        })
        .collect();
    stores.sort_by(|a, b| a.0.cmp(&b.0));
    stores
}

/// A host's extra source of a project's default library, consulted when
/// `pyproject.toml` names none (see [`set_library_hint_fallback`]).
pub type LibraryHintFallback = fn(&Path) -> Option<String>;

static LIBRARY_HINT_FALLBACK: std::sync::OnceLock<LibraryHintFallback> = std::sync::OnceLock::new();

/// Registers, once per process, where [`default_library_hint`] looks when
/// `[tool.gdsfactory].default_library` is unset: a host that kept the default
/// library under its own `pyproject.toml` table reads it here. Returns `false`
/// (and keeps the first) when a fallback is already registered.
pub fn set_library_hint_fallback(fallback: LibraryHintFallback) -> bool {
    LIBRARY_HINT_FALLBACK.set(fallback).is_ok()
}

/// Optional tie-breaking default library from `pyproject.toml`:
/// `[tool.gdsfactory].default_library`, else the host's registered
/// [`set_library_hint_fallback`]. Never a gate or required registry.
#[must_use]
pub fn default_library_hint(project_root: &Path) -> Option<String> {
    let declared = fs::read_to_string(project_root.join("pyproject.toml"))
        .ok()
        .and_then(|text| text.parse::<toml::Value>().ok())
        .and_then(|value| {
            let name = value
                .get("tool")?
                .get("gdsfactory")?
                .get("default_library")?
                .as_str()?
                .trim();
            (!name.is_empty()).then(|| name.to_owned())
        });
    declared.or_else(|| {
        let name = LIBRARY_HINT_FALLBACK.get()?(project_root)?;
        let name = name.trim();
        (!name.is_empty()).then(|| name.to_owned())
    })
}

/// Direct Python distribution names declared in `pyproject.toml`
/// (`[project].dependencies`, `[project.optional-dependencies].*`, and
/// `[dependency-groups].*`), normalized to lowercase hyphenated names.
#[must_use]
pub fn declared_dependencies(root: &Path) -> Vec<String> {
    fs::read_to_string(root.join("pyproject.toml"))
        .map(|text| declared_dependencies_of(&text))
        .unwrap_or_default()
}

/// [`declared_dependencies`] over a `pyproject.toml` body already in memory.
#[must_use]
pub fn declared_dependencies_of(text: &str) -> Vec<String> {
    let Ok(value) = text.parse::<toml::Value>() else {
        return Vec::new();
    };
    let mut out = BTreeSet::new();
    let mut add_spec = |spec: &str| {
        if let Some(name) = parse_pep508_name(spec) {
            out.insert(normalize_dist_name(&name));
        }
    };
    if let Some(project) = value.get("project") {
        if let Some(deps) = project.get("dependencies").and_then(toml::Value::as_array) {
            for dep in deps {
                if let Some(spec) = dep.as_str() {
                    add_spec(spec);
                }
            }
        }
        if let Some(opt) = project
            .get("optional-dependencies")
            .and_then(toml::Value::as_table)
        {
            for group in opt.values() {
                if let Some(deps) = group.as_array() {
                    for dep in deps {
                        if let Some(spec) = dep.as_str() {
                            add_spec(spec);
                        }
                    }
                }
            }
        }
    }
    if let Some(groups) = value
        .get("dependency-groups")
        .and_then(toml::Value::as_table)
    {
        for group in groups.values() {
            if let Some(deps) = group.as_array() {
                for dep in deps {
                    if let Some(spec) = dep.as_str() {
                        add_spec(spec);
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

fn parse_pep508_name(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let end = trimmed
        .find(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_' | '.'))
        .unwrap_or(trimmed.len());
    let name = &trimmed[..end];
    (!name.is_empty()).then(|| name.to_owned())
}

/// PEP 503 distribution-name normalization (lowercase, runs of `[-_.]` → `-`).
#[must_use]
pub fn normalize_dist_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_sep = false;
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !prev_sep && !out.is_empty() {
                out.push('-');
                prev_sep = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// All importable top-level packages a project ships:
///
/// 1. Every declared package from `pyproject.toml` (`declared_packages`) that
///    resolves to `<root>/<pkg>` or `<root>/src/<pkg>` (so sibling-package
///    repos like `ph18da` return `ph18da`, `ph18dab`, `ph18dac`).
/// 2. Otherwise every top-level package directory (containing `__init__.py`)
///    under `<root>` or `<root>/src/`, skipping noise/test/nested-project
///    directories.
/// 3. Otherwise `<root>/<basename>` if it is a directory.
#[must_use]
pub fn all_packages(root: &Path) -> Vec<(String, PathBuf)> {
    let mut declared = Vec::new();
    for name in declared_packages(root) {
        if let Some(dir) = resolve_package_dir(root, &name) {
            if !declared.iter().any(|(existing, _)| existing == &name) {
                declared.push((name, dir));
            }
        }
    }
    if !declared.is_empty() {
        return declared;
    }

    let mut found = Vec::new();
    for base in [root.to_path_buf(), root.join("src")] {
        let Ok(entries) = fs::read_dir(&base) else {
            continue;
        };
        let mut names: Vec<(String, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let path = entry.path();
                if !path.join("__init__.py").is_file() {
                    return None;
                }
                if path != root && path.join("pyproject.toml").is_file() {
                    return None;
                }
                let name = entry.file_name().into_string().ok()?;
                if name.starts_with('.') || FALLBACK_IGNORED_DIRS.contains(&name.as_str()) {
                    return None;
                }
                Some((name, path))
            })
            .collect();
        names.sort_by(|a, b| a.0.cmp(&b.0));
        for pair in names {
            if !found.iter().any(|(existing, _)| existing == &pair.0) {
                found.push(pair);
            }
        }
    }
    if !found.is_empty() {
        return found;
    }

    if let Some(basename) = root.file_name().and_then(|name| name.to_str()) {
        let candidate = root.join(basename);
        if candidate.is_dir() && !candidate.join("pyproject.toml").is_file() {
            return vec![(basename.to_owned(), candidate)];
        }
    }
    Vec::new()
}

fn resolve_package_dir(root: &Path, name: &str) -> Option<PathBuf> {
    let direct = root.join(name);
    if direct.join("__init__.py").is_file() {
        return Some(direct);
    }
    let src = root.join("src").join(name);
    if src.join("__init__.py").is_file() {
        return Some(src);
    }
    None
}

/// All directories forming the project's local source set: every package in
/// [`all_packages`], or `[root]` when the project has no top-level packages.
#[must_use]
pub fn source_dirs(root: &Path) -> Vec<PathBuf> {
    let packages = all_packages(root);
    if packages.is_empty() {
        vec![root.to_owned()]
    } else {
        packages.into_iter().map(|(_, dir)| dir).collect()
    }
}

/// Whether `dir` is a nested Python project inside `root` (holds its own
/// `pyproject.toml` and is not `root` itself).
#[must_use]
pub fn is_nested_project(root: &Path, path: &Path) -> bool {
    path != root && path.is_dir() && path.join("pyproject.toml").is_file()
}

/// Per-file summary collected during library partitioning.
#[derive(Clone, Debug)]
struct ScannedFile {
    path: PathBuf,
    module: String,
    has_layer_map: bool,
    has_tech: bool,
    has_definitions: bool,
    imports: Vec<String>,
}

/// Partitions a package directory into one or more [`Library`] entries using
/// static tech discovery:
///
/// - If 2+ distinct package directories under `pkg_dir` declare a `LayerMap`
///   (e.g. `cspdk`'s eight flavors), each becomes a separate `TechOwning`
///   library.
/// - If exactly 1 directory declares a `LayerMap`:
///   - When definitions exist outside that directory (e.g. `gdsfactory/gpdk`
///     beside `gdsfactory/components`, or `my_pdk/tech` beside `my_pdk/cells`),
///     the single tech promotes to the whole `pkg_dir` as one `TechOwning`
///     library.
///   - Otherwise that directory itself is the `TechOwning` library.
/// - If no directory declares a `LayerMap`, `pkg_dir` becomes a single
///   `TechInheriting` library iff it contains any definitions, circuits, or
///   tech declarations.
fn partition_tree(
    import_root: &Path,
    pkg_dir: &Path,
    pkg_id_fallback: Option<&str>,
    source: LibrarySource,
    read_only: bool,
    files: &[ScannedFile],
    circuit_files: &[PathBuf],
) -> Vec<Library> {
    let mut tech_dirs: BTreeMap<PathBuf, String> = BTreeMap::new();
    for file in files {
        if !file.has_layer_map {
            continue;
        }
        let dir = file.path.parent().unwrap_or(pkg_dir).to_path_buf();
        tech_dirs
            .entry(dir)
            .and_modify(|existing| {
                if file.module.len() < existing.len()
                    || (file.module.len() == existing.len() && file.module < *existing)
                {
                    *existing = file.module.clone();
                }
            })
            .or_insert_with(|| file.module.clone());
    }

    // If exactly one subdirectory declares a LayerMap and the enclosing
    // package holds definitions/circuits outside that subdirectory, that tech
    // belongs to the enclosing package (e.g. `gdsfactory/gpdk` + `components`).
    if tech_dirs.len() == 1 {
        let (only_dir, only_mod) = tech_dirs.iter().next().unwrap();
        let only_dir = only_dir.clone();
        let only_mod = only_mod.clone();
        if only_dir != pkg_dir {
            let defs_outside = files
                .iter()
                .any(|f| f.has_definitions && !f.path.starts_with(&only_dir))
                || circuit_files.iter().any(|c| !c.starts_with(&only_dir));
            if defs_outside {
                tech_dirs.clear();
                tech_dirs.insert(pkg_dir.to_path_buf(), only_mod);
            }
        }
    }

    if tech_dirs.is_empty() {
        let has_anything =
            files.iter().any(|f| f.has_definitions || f.has_tech) || !circuit_files.is_empty();
        if !has_anything {
            return Vec::new();
        }
        let id = directory_library_id(import_root, pkg_dir, pkg_id_fallback);
        let imports = collect_imports(files.iter());
        return vec![Library {
            id,
            kind: LibraryKind::TechInheriting,
            store_id: GENERIC_LIBRARY_ID.to_owned(),
            source,
            read_only,
            root: import_root.to_path_buf(),
            dir: pkg_dir.to_path_buf(),
            layer_map_module: None,
            imports,
        }];
    }

    // Assign each file to the deepest tech-owning directory containing it.
    let mut grouped_files: BTreeMap<Option<PathBuf>, Vec<&ScannedFile>> = BTreeMap::new();
    for file in files {
        let owner = deepest_owner(&file.path, &tech_dirs);
        grouped_files.entry(owner).or_default().push(file);
    }
    let mut grouped_circuits: BTreeMap<Option<PathBuf>, Vec<&PathBuf>> = BTreeMap::new();
    for circuit in circuit_files {
        let owner = deepest_owner(circuit, &tech_dirs);
        grouped_circuits.entry(owner).or_default().push(circuit);
    }

    let mut out = Vec::new();
    for (dir, layer_map_module) in &tech_dirs {
        let id = directory_library_id(import_root, dir, pkg_id_fallback);
        let imports = grouped_files
            .get(&Some(dir.clone()))
            .map(|group| collect_imports(group.iter().copied()))
            .unwrap_or_default();
        out.push(Library {
            id: id.clone(),
            kind: LibraryKind::TechOwning,
            store_id: id,
            source,
            read_only,
            root: import_root.to_path_buf(),
            dir: dir.clone(),
            layer_map_module: Some(layer_map_module.clone()),
            imports,
        });
    }

    // Files outside all tech-owning subdirectories only form a residual
    // tech-inheriting library if they actually declare definitions or circuits.
    let orphan_files = grouped_files.get(&None).cloned().unwrap_or_default();
    let orphan_circuits = grouped_circuits.get(&None).cloned().unwrap_or_default();
    if orphan_files.iter().any(|f| f.has_definitions) || !orphan_circuits.is_empty() {
        let id = directory_library_id(import_root, pkg_dir, pkg_id_fallback);
        if !out.iter().any(|lib| lib.id == id) {
            out.push(Library {
                id,
                kind: LibraryKind::TechInheriting,
                store_id: GENERIC_LIBRARY_ID.to_owned(),
                source,
                read_only,
                root: import_root.to_path_buf(),
                dir: pkg_dir.to_path_buf(),
                layer_map_module: None,
                imports: collect_imports(orphan_files.into_iter()),
            });
        }
    }

    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

fn deepest_owner(path: &Path, tech_dirs: &BTreeMap<PathBuf, String>) -> Option<PathBuf> {
    tech_dirs
        .keys()
        .filter(|dir| path.starts_with(dir))
        .max_by_key(|dir| dir.components().count())
        .cloned()
}

fn directory_library_id(import_root: &Path, dir: &Path, fallback: Option<&str>) -> String {
    if let Ok(rel) = dir.strip_prefix(import_root) {
        let mut parts: Vec<String> = rel
            .components()
            .filter_map(|c| c.as_os_str().to_str().map(str::to_owned))
            .collect();
        if parts.first().map(String::as_str) == Some("src") && parts.len() > 1 {
            parts.remove(0);
        }
        if !parts.is_empty() {
            return parts.join(".");
        }
    }
    fallback
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .or_else(|| dir.file_name().and_then(|n| n.to_str()).map(str::to_owned))
        .unwrap_or_else(|| GENERIC_LIBRARY_ID.to_owned())
}

fn collect_imports<'a>(files: impl Iterator<Item = &'a ScannedFile>) -> Vec<String> {
    let mut set = BTreeSet::new();
    for file in files {
        for import in &file.imports {
            set.insert(import.clone());
        }
    }
    set.into_iter().collect()
}

/// Discovers local libraries under `root` from the already-scanned project
/// root (reading through the shared `ScanCache`).
#[must_use]
pub fn discover_local_libraries(root: &Path, circuits: &[Circuit]) -> Vec<Library> {
    let packages = all_packages(root);
    let mut libraries = Vec::new();
    if packages.is_empty() {
        // No top-level package: scan the tree, but not the dev dirs
        // (`tests/`, `scripts/`, `examples/`, …). A project with no package can
        // have a stray `LayerMap` in a test module, and treating that as the
        // project's own tech makes it tech-owning: its components then build in
        // a store the library's cells do not live in.
        let files = collect_scanned_files(root, root, true, true);
        let circuit_paths: Vec<PathBuf> = circuits.iter().map(|c| root.join(&c.file)).collect();
        let fallback = crate::project_name(root);
        libraries.extend(partition_tree(
            root,
            root,
            fallback.as_deref(),
            LibrarySource::Local,
            false,
            &files,
            &circuit_paths,
        ));
    } else {
        for (pkg_name, pkg_dir) in &packages {
            let files = collect_scanned_files(root, pkg_dir, true, false);
            let circuit_paths: Vec<PathBuf> = circuits
                .iter()
                .map(|c| root.join(&c.file))
                .filter(|p| p.starts_with(pkg_dir))
                .collect();
            libraries.extend(partition_tree(
                root,
                pkg_dir,
                Some(pkg_name.as_str()),
                LibrarySource::Local,
                false,
                &files,
                &circuit_paths,
            ));
        }
    }
    libraries.sort_by(|a, b| a.id.cmp(&b.id));
    libraries
}

/// Discovers local libraries from in-memory [`crate::Sources`] (web build).
#[must_use]
pub fn discover_sources_libraries(
    root: &Path,
    project_name: Option<&str>,
    sources: &[(String, String)],
    circuits: &[Circuit],
) -> Vec<Library> {
    let mut files = Vec::new();
    for (rel, source) in sources {
        let path = root.join(rel);
        if !is_python(&path) || !is_relevant(root, &path) {
            continue;
        }
        let analysis = gdsf_scan::analyze(root, &path, source);
        let module = gdsf_types::conventions::module_name(root, &path);
        let has_definitions = !analysis.pcells.is_empty()
            || !analysis.cross_sections.is_empty()
            || !analysis.materializers.is_empty()
            || !analysis.models.is_empty();
        files.push(ScannedFile {
            path,
            module,
            has_layer_map: analysis.has_layer_map,
            has_tech: analysis.has_tech,
            has_definitions,
            imports: analysis.imports,
        });
    }
    let circuit_paths: Vec<PathBuf> = circuits.iter().map(|c| root.join(&c.file)).collect();

    // Group by top-level package directory if present.
    let mut top_packages: BTreeSet<PathBuf> = BTreeSet::new();
    for file in &files {
        if let Ok(rel) = file.path.strip_prefix(root) {
            let mut comps = rel.components();
            if let Some(first) = comps.next() {
                if comps.next().is_some() {
                    let pkg = root.join(first.as_os_str());
                    if files.iter().any(|f| f.path == pkg.join("__init__.py")) {
                        top_packages.insert(pkg);
                    }
                }
            }
        }
    }

    let mut libraries = Vec::new();
    if top_packages.is_empty() {
        libraries.extend(partition_tree(
            root,
            root,
            project_name,
            LibrarySource::Local,
            false,
            &files,
            &circuit_paths,
        ));
    } else {
        for pkg_dir in &top_packages {
            let pkg_files: Vec<ScannedFile> = files
                .iter()
                .filter(|f| f.path.starts_with(pkg_dir))
                .cloned()
                .collect();
            let pkg_circuits: Vec<PathBuf> = circuit_paths
                .iter()
                .filter(|c| c.starts_with(pkg_dir))
                .cloned()
                .collect();
            libraries.extend(partition_tree(
                root,
                pkg_dir,
                None,
                LibrarySource::Local,
                false,
                &pkg_files,
                &pkg_circuits,
            ));
        }
    }
    ensure_generic_library(&mut libraries, root);
    resolve_library_stores(root, &mut libraries);
    sort_libraries(&mut libraries);
    libraries
}

fn collect_scanned_files(
    import_root: &Path,
    dir: &Path,
    skip_nested: bool,
    skip_dev_dirs: bool,
) -> Vec<ScannedFile> {
    let mut out = Vec::new();
    for entry in walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_entry(|entry| {
            if !is_relevant(import_root, entry.path()) {
                return false;
            }
            if skip_nested && is_nested_project(import_root, entry.path()) {
                return false;
            }
            if skip_dev_dirs && in_dev_dir(import_root, entry.path()) {
                return false;
            }
            true
        })
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || !is_python(entry.path()) {
            continue;
        }
        let path = entry.path();
        with_cache(|cache| {
            if let Ok(analysis) = cache.analysis(import_root, path) {
                let module = gdsf_types::conventions::module_name(import_root, path);
                let has_definitions = !analysis.pcells.is_empty()
                    || !analysis.cross_sections.is_empty()
                    || !analysis.materializers.is_empty()
                    || !analysis.models.is_empty();
                out.push(ScannedFile {
                    path: path.to_path_buf(),
                    module,
                    has_layer_map: analysis.has_layer_map,
                    has_tech: analysis.has_tech,
                    has_definitions,
                    imports: analysis.imports.clone(),
                });
            }
        });
    }
    out
}

/// Whether any path component below `root` names a dev dir that
/// [`all_packages`] skips (`tests`, `scripts`, `examples`, …).
fn in_dev_dir(root: &Path, path: &Path) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    relative.components().any(|component| match component {
        std::path::Component::Normal(name) => name
            .to_str()
            .is_some_and(|name| FALLBACK_IGNORED_DIRS.contains(&name)),
        _ => false,
    })
}

/// Process-wide cache for scanned installed dependency packages, keyed by
/// `(package_dir, stamp)` so rescans of the local project do not re-walk
/// unchanged `.venv` wheels.
static DEP_CACHE: Mutex<Option<HashMap<(PathBuf, u64), CachedDepPackage>>> = Mutex::new(None);

#[derive(Clone)]
struct CachedDepPackage {
    defs: DependencyDefinitions,
    external_imports: Vec<String>,
    dist_dependencies: Vec<String>,
}

/// Metadata for an installed distribution found in `site-packages`.
#[derive(Clone, Debug)]
struct InstalledDist {
    /// Normalized distribution name.
    dist_name: String,
    /// Top-level Python package names exposed by this distribution.
    top_levels: Vec<String>,
    /// Resolved package directories `(top_level, import_root, pkg_dir, source)`.
    packages: Vec<(String, PathBuf, PathBuf, LibrarySource)>,
    /// Distribution dependencies from `METADATA` (`Requires-Dist`).
    requires_dist: Vec<String>,
    /// Stamp of the `.dist-info` directory for cache validation.
    stamp: u64,
}

/// Finds `site-packages` directories belonging to `project_root`'s `.venv`
/// (or active `VIRTUAL_ENV` if none is inside `project_root`).
#[must_use]
pub fn venv_site_packages(project_root: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let local_venv = project_root.join(".venv");
    if local_venv.is_dir() {
        collect_site_packages(&local_venv, &mut candidates);
    }
    if candidates.is_empty() {
        let alt_venv = project_root.join("venv");
        if alt_venv.is_dir() {
            collect_site_packages(&alt_venv, &mut candidates);
        }
    }
    candidates
}

fn collect_site_packages(venv_root: &Path, out: &mut Vec<PathBuf>) {
    // Windows: <venv>/Lib/site-packages
    let win = venv_root.join("Lib").join("site-packages");
    if win.is_dir() {
        out.push(win);
    }
    // Unix: <venv>/lib/python3.*/site-packages (and lib64)
    for lib_dir in ["lib", "lib64"] {
        let base = venv_root.join(lib_dir);
        let Ok(entries) = fs::read_dir(&base) else {
            continue;
        };
        let mut py_dirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("python"))
            })
            .collect();
        py_dirs.sort();
        for py in py_dirs {
            let sp = py.join("site-packages");
            if sp.is_dir() && !out.contains(&sp) {
                out.push(sp);
            }
        }
    }
}

/// Discovers dependency libraries used by `project_root` from its `.venv`
/// (amended). Candidate packages come **only** from what
/// the project's scanned modules import (`project_imports`, plus
/// `gdsfactory`/`gdsf` itself): a package merely declared in `pyproject.toml`
/// is not scanned. A candidate is scanned only when it belongs to the gdsfactory10
/// ecosystem — it is `gdsfactory`/`gdsf`/`kfactory`, declares a requirement on
/// one of them, or is an editable/path install (see [`is_gdsf_ecosystem`]).
/// This keeps the scan off the scientific packages a project imports
/// (`numpy`, `jax`, …), which cannot contribute gdsfactory10 artifacts anyway.
#[must_use]
pub fn discover_venv_libraries(
    project_root: &Path,
    local_libraries: &[Library],
    project_imports: &BTreeSet<String>,
) -> DependencyDefinitions {
    let site_packages = venv_site_packages(project_root);
    if site_packages.is_empty() {
        return DependencyDefinitions::default();
    }

    let local_top_levels: BTreeSet<String> = local_libraries
        .iter()
        .filter_map(|lib| lib.id.split('.').next().map(str::to_owned))
        .chain(all_packages(project_root).into_iter().map(|(n, _)| n))
        .collect();

    // Index installed distributions once per site-packages directory (lightweight:
    // only reads `.dist-info` headers, never walks package source trees).
    let mut dist_by_name: HashMap<String, InstalledDist> = HashMap::new();
    let mut dist_by_top_level: HashMap<String, String> = HashMap::new();
    for sp in &site_packages {
        for dist in index_site_packages(sp) {
            for top in &dist.top_levels {
                dist_by_top_level
                    .entry(top.clone())
                    .or_insert_with(|| dist.dist_name.clone());
            }
            dist_by_name.entry(dist.dist_name.clone()).or_insert(dist);
        }
    }

    // Seed BFS queue with:
    // 1. External top-level packages imported by the project's modules
    // 2. `gdsfactory` / `gdsf` itself
    // Declared-but-never-imported dependencies are deliberately **not** seeded:
    // a project's `dev`/`docs` groups pull in trees that can never contain a
    // gdsfactory10 artifact.
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut seen_dists: BTreeSet<String> = BTreeSet::new();
    let mut seen_dirs: BTreeSet<PathBuf> = BTreeSet::new();

    for import in project_imports {
        if let Some(top) = import.split('.').next() {
            if !top.is_empty() && !local_top_levels.contains(top) {
                if let Some(dist_name) = dist_by_top_level.get(top) {
                    queue.push_back(dist_name.clone());
                } else {
                    queue.push_back(normalize_dist_name(top));
                }
            }
        }
    }
    // Always include gdsfactory (distributed as `gdsf` or `gdsfactory`).
    queue.push_back("gdsf".to_owned());
    queue.push_back("gdsfactory".to_owned());

    let mut result = DependencyDefinitions::default();

    while let Some(candidate) = queue.pop_front() {
        let norm = normalize_dist_name(&candidate);
        if !seen_dists.insert(norm.clone()) {
            continue;
        }
        // Skip the project's own distribution if installed editable in its own venv.
        if let Some(proj_name) = crate::project_name(project_root) {
            if normalize_dist_name(&proj_name) == norm {
                continue;
            }
        }
        // Only gdsf-ecosystem distributions are deep-scanned. Editable/path
        // installs are kept regardless: they may declare tech without shipping
        // distribution metadata. A package with no dist-info falls through to
        // the directory fallback below and is scanned.
        if let Some(dist) = dist_by_name.get(&norm) {
            let editable = dist
                .packages
                .iter()
                .any(|(_, _, _, source)| matches!(source, LibrarySource::Editable));
            if !editable && !is_gdsf_ecosystem(dist) {
                continue;
            }
        }

        let resolved_packages: Vec<(String, PathBuf, PathBuf, LibrarySource, u64, Vec<String>)> =
            if let Some(dist) = dist_by_name.get(&norm) {
                dist.packages
                    .iter()
                    .map(|(top, import_root, pkg_dir, source)| {
                        (
                            top.clone(),
                            import_root.clone(),
                            pkg_dir.clone(),
                            *source,
                            dist.stamp,
                            dist.requires_dist.clone(),
                        )
                    })
                    .collect()
            } else {
                // Direct package directory fallback (e.g. an import without dist-info).
                let pkg_name = norm.replace('-', "_");
                let mut found = Vec::new();
                for sp in &site_packages {
                    let pkg_dir = sp.join(&pkg_name);
                    if pkg_dir.join("__init__.py").is_file() {
                        found.push((
                            pkg_name.clone(),
                            sp.clone(),
                            pkg_dir.clone(),
                            LibrarySource::Venv,
                            dir_stamp(&pkg_dir),
                            Vec::new(),
                        ));
                        break;
                    }
                }
                found
            };

        for (top_name, import_root, pkg_dir, mut source, stamp, requires_dist) in resolved_packages
        {
            if local_top_levels.contains(&top_name) {
                continue;
            }
            let canonical_dir = dunce::canonicalize(&pkg_dir).unwrap_or_else(|_| pkg_dir.clone());
            // Never re-scan a package living inside project_root as a dependency.
            if canonical_dir.starts_with(project_root)
                && !canonical_dir.starts_with(project_root.join(".venv"))
                && !canonical_dir.starts_with(project_root.join("venv"))
            {
                continue;
            }
            if !seen_dirs.insert(canonical_dir.clone()) {
                continue;
            }
            if top_name == GENERIC_LIBRARY_ID {
                source = LibrarySource::Builtin;
            }

            let cached = scan_dependency_package(
                &import_root,
                &pkg_dir,
                &top_name,
                source,
                stamp,
                requires_dist,
            );
            if cached.defs.libraries.is_empty() {
                continue;
            }

            // Transitive PDK dependencies: only follow out of packages that
            // actually qualified as gdsfactory10 libraries.
            for req in &cached.dist_dependencies {
                if !seen_dists.contains(req) {
                    queue.push_back(req.clone());
                }
            }
            for import in &cached.external_imports {
                if let Some(top) = import.split('.').next() {
                    if !top.is_empty() && !local_top_levels.contains(top) {
                        if let Some(dist_name) = dist_by_top_level.get(top) {
                            if !seen_dists.contains(dist_name) {
                                queue.push_back(dist_name.clone());
                            }
                        }
                    }
                }
            }

            result.libraries.extend(cached.defs.libraries);
            result.pcells.extend(cached.defs.pcells);
            result.cross_sections.extend(cached.defs.cross_sections);
            result.materializers.extend(cached.defs.materializers);
            result.models.extend(cached.defs.models);
            result.circuits.extend(cached.defs.circuits);
            result.testbenches.extend(cached.defs.testbenches);
        }
    }

    result.libraries.sort_by(|a, b| a.id.cmp(&b.id));
    result.libraries.dedup_by(|a, b| a.id == b.id);
    result
        .pcells
        .sort_by(|a, b| a.name.cmp(&b.name).then(a.line.cmp(&b.line)));
    result
        .cross_sections
        .sort_by(|a, b| a.name.cmp(&b.name).then(a.line.cmp(&b.line)));
    result
        .materializers
        .sort_by(|a, b| a.name.cmp(&b.name).then(a.line.cmp(&b.line)));
    result
        .models
        .sort_by(|a, b| a.name.cmp(&b.name).then(a.line.cmp(&b.line)));
    result.circuits.sort_by(|a, b| a.name.cmp(&b.name));
    result.testbenches.sort_by(|a, b| a.name.cmp(&b.name));
    result
}

/// Scans one installed package directory into dependency definitions, with no
/// project `.venv` and no distribution metadata. Used to precompute the
/// built-in `gdsfactory` surface for the wasm bundle: the
/// browser scan cannot walk the package Pyodide installs, so `just wasm-app`
/// runs this on the host and ships the JSON.
#[must_use]
pub fn scan_package(
    import_root: &Path,
    pkg_dir: &Path,
    top_name: &str,
    source: LibrarySource,
) -> DependencyDefinitions {
    scan_dependency_package(import_root, pkg_dir, top_name, source, 0, Vec::new()).defs
}

fn scan_dependency_package(
    import_root: &Path,
    pkg_dir: &Path,
    top_name: &str,
    source: LibrarySource,
    stamp: u64,
    dist_dependencies: Vec<String>,
) -> CachedDepPackage {
    let key = (pkg_dir.to_path_buf(), stamp);
    // Editable dependencies may change on disk without moving dist-info stamp.
    if source != LibrarySource::Editable {
        let guard = DEP_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.as_ref().and_then(|map| map.get(&key)) {
            return cached.clone();
        }
    }

    let read_only = !matches!(source, LibrarySource::Local | LibrarySource::Editable);
    let mut scanned = Vec::new();
    let mut pcells = Vec::new();
    let mut cross_sections = Vec::new();
    let mut materializers = Vec::new();
    let mut models = Vec::new();
    let mut circuits = Vec::new();
    let mut testbenches = Vec::new();
    let mut external_imports = BTreeSet::new();

    for entry in walkdir::WalkDir::new(pkg_dir)
        .into_iter()
        .filter_entry(|entry| is_relevant(import_root, entry.path()))
    {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if is_python(path) {
            with_cache(|cache| {
                if let Ok(analysis) = cache.analysis(import_root, path) {
                    let module = gdsf_types::conventions::module_name(import_root, path);
                    let has_definitions = !analysis.pcells.is_empty()
                        || !analysis.cross_sections.is_empty()
                        || !analysis.materializers.is_empty()
                        || !analysis.models.is_empty();
                    for imp in &analysis.imports {
                        if !imp.starts_with(top_name) {
                            external_imports.insert(imp.clone());
                        }
                    }
                    pcells.extend(analysis.pcells.iter().cloned());
                    cross_sections.extend(analysis.cross_sections.iter().cloned());
                    materializers.extend(analysis.materializers.iter().cloned());
                    models.extend(analysis.models.iter().cloned());
                    scanned.push(ScannedFile {
                        path: path.to_path_buf(),
                        module,
                        has_layer_map: analysis.has_layer_map,
                        has_tech: analysis.has_tech,
                        has_definitions,
                        imports: analysis.imports.clone(),
                    });
                }
            });
        } else if is_json(path) {
            if let Ok(text) = fs::read_to_string(path) {
                if crate::testbenches::is_testbench(&text) {
                    if let Ok(bench) = crate::Testbench::parse(import_root, path, &text) {
                        testbenches.push(bench);
                    }
                } else if gdsf_types::CircuitFile::declares_circuit(&text) {
                    if let Ok((circuit, _)) = gdsf_types::CircuitFile::parse_repairing(&text) {
                        if let Some(name) =
                            gdsf_types::conventions::qualified_name(import_root, path)
                        {
                            circuits.push(Circuit {
                                symbol: circuit.symbol,
                                name,
                                file: relative(import_root, path),
                            });
                        }
                    }
                }
            }
        }
    }

    let circuit_paths: Vec<PathBuf> = circuits.iter().map(|c| import_root.join(&c.file)).collect();
    let libraries = partition_tree(
        import_root,
        pkg_dir,
        Some(top_name),
        source,
        read_only,
        &scanned,
        &circuit_paths,
    );

    if !libraries.is_empty() {
        fingerprint_definitions(
            import_root,
            &mut pcells,
            &mut cross_sections,
            &mut materializers,
            &mut models,
        );
    } else {
        pcells.clear();
        cross_sections.clear();
        materializers.clear();
        models.clear();
        circuits.clear();
        testbenches.clear();
    }

    let entry = CachedDepPackage {
        defs: DependencyDefinitions {
            libraries,
            pcells,
            cross_sections,
            materializers,
            models,
            circuits,
            testbenches,
        },
        external_imports: external_imports.into_iter().collect(),
        dist_dependencies,
    };

    if source != LibrarySource::Editable {
        let mut guard = DEP_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get_or_insert_with(HashMap::new)
            .insert(key, entry.clone());
    }
    entry
}

/// Whether an installed distribution belongs to the gdsfactory10 ecosystem and can
/// therefore contribute definition libraries: the frameworks a gdsfactory10 PDK is
/// built on, or a distribution that declares a requirement on one.
///
/// This is the cheap gate that keeps `discover_venv_libraries` from walking and
/// ruff-parsing the scientific packages a project imports. A real PDK always
/// declares `gdsfactory` or `kfactory`.
fn is_gdsf_ecosystem(dist: &InstalledDist) -> bool {
    const ROOTS: [&str; 3] = ["gdsfactory", "gdsf", "kfactory"];
    ROOTS.contains(&dist.dist_name.as_str())
        || dist
            .requires_dist
            .iter()
            .any(|req| ROOTS.contains(&req.as_str()))
}

fn index_site_packages(site_packages: &Path) -> Vec<InstalledDist> {
    let Ok(entries) = fs::read_dir(site_packages) else {
        return Vec::new();
    };
    let mut dists = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".dist-info") {
            continue;
        }
        if let Some(dist) = parse_dist_info(site_packages, &path) {
            dists.push(dist);
        }
    }
    dists
}

fn parse_dist_info(site_packages: &Path, dist_info: &Path) -> Option<InstalledDist> {
    let metadata = fs::read_to_string(dist_info.join("METADATA")).ok()?;
    let mut raw_name: Option<String> = None;
    let mut requires_dist = BTreeSet::new();
    for line in metadata.lines() {
        if line.is_empty() {
            break;
        }
        if let Some(rest) = line.strip_prefix("Name:") {
            raw_name = Some(rest.trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("Requires-Dist:") {
            let spec = rest.trim();
            // Skip optional extra-only dependencies (e.g. `; extra == "docs"`).
            if spec.contains("extra ==") || spec.contains("extra==") {
                continue;
            }
            if let Some(dep) = parse_pep508_name(spec) {
                requires_dist.insert(normalize_dist_name(&dep));
            }
        }
    }
    let dist_name = normalize_dist_name(&raw_name?);

    // Check `direct_url.json` for editable local installs.
    let editable_root = parse_editable_root(dist_info);

    // Determine top-level packages exposed by this distribution.
    let mut top_levels = BTreeSet::new();
    if let Ok(top) = fs::read_to_string(dist_info.join("top_level.txt")) {
        for line in top.lines() {
            let name = line.trim();
            if !name.is_empty() && !name.starts_with('_') {
                top_levels.insert(name.to_owned());
            }
        }
    }
    if top_levels.is_empty() {
        if let Ok(record) = fs::read_to_string(dist_info.join("RECORD")) {
            for line in record.lines() {
                let rel = line.split(',').next().unwrap_or("").trim();
                if rel.is_empty() || rel.contains(".dist-info/") || rel.starts_with("..") {
                    continue;
                }
                if let Some((head, tail)) = rel.split_once('/') {
                    if !head.starts_with('_')
                        && !head.ends_with(".data")
                        && (tail == "__init__.py" || tail.ends_with(".py"))
                    {
                        top_levels.insert(head.to_owned());
                    }
                }
            }
        }
    }

    let mut packages = Vec::new();
    if let Some(editable_dir) = editable_root {
        // An editable install points to a local project directory; discover its
        // packages using the exact same `all_packages` rule.
        for (pkg_name, pkg_dir) in all_packages(&editable_dir) {
            top_levels.insert(pkg_name.clone());
            let import_root = pkg_dir.parent().unwrap_or(&editable_dir).to_path_buf();
            packages.push((pkg_name, import_root, pkg_dir, LibrarySource::Editable));
        }
    }

    if packages.is_empty() {
        // Also inspect any `.pth` file named in `RECORD` (hatch/setuptools editable installs).
        if let Ok(record) = fs::read_to_string(dist_info.join("RECORD")) {
            for line in record.lines() {
                let rel = line.split(',').next().unwrap_or("").trim();
                if rel.ends_with(".pth") {
                    if let Ok(pth) = fs::read_to_string(site_packages.join(rel)) {
                        for pth_line in pth.lines() {
                            let pth_line = pth_line.trim();
                            if pth_line.is_empty()
                                || pth_line.starts_with('#')
                                || pth_line.starts_with("import ")
                            {
                                continue;
                            }
                            let dir = PathBuf::from(pth_line);
                            if dir.is_dir() {
                                for (pkg_name, pkg_dir) in all_packages(&dir) {
                                    top_levels.insert(pkg_name.clone());
                                    let import_root =
                                        pkg_dir.parent().unwrap_or(&dir).to_path_buf();
                                    packages.push((
                                        pkg_name,
                                        import_root,
                                        pkg_dir,
                                        LibrarySource::Editable,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if packages.is_empty() {
        if top_levels.is_empty() {
            let guess = dist_name.replace('-', "_");
            if site_packages.join(&guess).join("__init__.py").is_file() {
                top_levels.insert(guess);
            }
        }
        for top in &top_levels {
            let pkg_dir = site_packages.join(top);
            if pkg_dir.join("__init__.py").is_file() {
                packages.push((
                    top.clone(),
                    site_packages.to_path_buf(),
                    pkg_dir,
                    LibrarySource::Venv,
                ));
            }
        }
    }

    Some(InstalledDist {
        dist_name,
        top_levels: top_levels.into_iter().collect(),
        packages,
        requires_dist: requires_dist.into_iter().collect(),
        stamp: dir_stamp(dist_info),
    })
}

fn parse_editable_root(dist_info: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(dist_info.join("direct_url.json")).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let editable = json
        .get("dir_info")
        .and_then(|d| d.get("editable"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if !editable {
        return None;
    }
    let url = json.get("url")?.as_str()?;
    let path_str = url.strip_prefix("file://")?;
    #[cfg(windows)]
    let path_str = path_str.strip_prefix('/').unwrap_or(path_str);
    let path = PathBuf::from(percent_decode(path_str));
    path.is_dir().then_some(path)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_owned())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn dir_stamp(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64)
}

/// The built-in generic `gdsfactory` library descriptor. The SDK always ships
/// this library, so it is part of a project's library list even when the source
/// scan cannot walk an installed package — notably on wasm, where only the
/// in-memory sources are scanned.
#[must_use]
pub fn generic_library(project_root: &Path) -> Library {
    Library {
        id: GENERIC_LIBRARY_ID.to_owned(),
        kind: LibraryKind::TechOwning,
        store_id: GENERIC_LIBRARY_ID.to_owned(),
        source: LibrarySource::Builtin,
        read_only: true,
        root: project_root.to_owned(),
        dir: project_root.join(GENERIC_LIBRARY_ID),
        layer_map_module: None,
        imports: Vec::new(),
    }
}

/// Appends [`generic_library`] unless the scan already discovered it (a venv
/// dependency scan can, with real definitions and a site-packages `root`).
pub fn ensure_generic_library(libraries: &mut Vec<Library>, project_root: &Path) {
    if !libraries.iter().any(|lib| lib.id == GENERIC_LIBRARY_ID) {
        libraries.push(generic_library(project_root));
    }
}

/// Resolves `store_id` for every `TechInheriting` library in `libraries`:
///
/// 1. Longest-prefix match of its modules' imports against discovered
///    non-generic `TechOwning` libraries (unique match wins).
/// 2. The [`default_library_hint`] if it names a discovered `TechOwning`
///    library.
/// 3. If exactly one non-generic `TechOwning` library is present, inherit it.
/// 4. Fallback to `"gdsfactory"`.
pub fn resolve_library_stores(project_root: &Path, libraries: &mut [Library]) {
    let tech_owning: Vec<String> = libraries
        .iter()
        .filter(|lib| lib.kind == LibraryKind::TechOwning)
        .map(|lib| lib.id.clone())
        .collect();
    let non_generic: Vec<&String> = tech_owning
        .iter()
        .filter(|id| id.as_str() != GENERIC_LIBRARY_ID)
        .collect();
    let hint = default_library_hint(project_root);

    for lib in libraries.iter_mut() {
        if lib.kind == LibraryKind::TechOwning {
            lib.store_id = lib.id.clone();
            continue;
        }
        // Match imports against non-generic tech-owning libraries by longest prefix.
        let mut matched: BTreeSet<&str> = BTreeSet::new();
        for import in &lib.imports {
            if let Some(best) = non_generic
                .iter()
                .filter(|id| {
                    import == id.as_str()
                        || import
                            .strip_prefix(id.as_str())
                            .is_some_and(|rest| rest.starts_with('.'))
                })
                .max_by_key(|id| id.len())
            {
                matched.insert(best.as_str());
            }
        }
        if matched.len() == 1 {
            lib.store_id = (*matched.iter().next().unwrap()).to_owned();
        } else if let Some(hint) = hint
            .as_deref()
            .filter(|h| tech_owning.iter().any(|id| id == h))
        {
            lib.store_id = hint.to_owned();
        } else if non_generic.len() == 1 {
            lib.store_id = non_generic[0].clone();
        } else if let Some(first_matched) = matched.into_iter().next() {
            lib.store_id = first_matched.to_owned();
        } else {
            lib.store_id = GENERIC_LIBRARY_ID.to_owned();
        }
    }
}

/// Chooses the default active tech-owning library id for a project on first open:
///
/// 1. The [`default_library_hint`] if it names a discovered tech-owning
///    library.
/// 2. First local `TechOwning` library.
/// 3. The inherited `store_id` of the first local `TechInheriting` library.
/// 4. First non-generic `TechOwning` dependency library.
/// 5. `"gdsfactory"`.
#[must_use]
pub fn default_active_library(project_root: &Path, libraries: &[Library]) -> String {
    let is_tech_owning = |id: &str| {
        libraries
            .iter()
            .any(|lib| lib.kind == LibraryKind::TechOwning && lib.id == id)
    };
    if let Some(hint) = default_library_hint(project_root) {
        if is_tech_owning(&hint) {
            return hint;
        }
    }
    if let Some(local_tech) = libraries
        .iter()
        .find(|lib| lib.source == LibrarySource::Local && lib.kind == LibraryKind::TechOwning)
    {
        return local_tech.id.clone();
    }
    if let Some(local_design) = libraries
        .iter()
        .find(|lib| lib.source == LibrarySource::Local && lib.kind == LibraryKind::TechInheriting)
    {
        return local_design.store_id.clone();
    }
    if let Some(dep_tech) = libraries
        .iter()
        .find(|lib| lib.kind == LibraryKind::TechOwning && lib.id != GENERIC_LIBRARY_ID)
    {
        return dep_tech.id.clone();
    }
    GENERIC_LIBRARY_ID.to_owned()
}

/// Why a target's build context could not be deduced unambiguously.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AmbiguityReason {
    /// Target is not placed inside any discovered library (e.g. a loose root
    /// `.json` circuit) and the project has multiple non-generic PDKs.
    LooseTarget,
    /// A tech-inheriting library imports definitions from multiple libraries
    /// with different tech stacks.
    TechInheritingMultipleImports { library: String },
    /// A tech-inheriting library imports no tech-owning library while the
    /// project has multiple non-generic PDKs.
    TechInheritingNoTechImport { library: String },
}

/// 100% deterministic build-context resolution for a target definition or
/// circuit.
///
/// Pure function of `(project_root, libraries, target)` — never depends on
/// open tabs, MRU state, or circuit file contents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ContextResolution {
    /// Unambiguously resolved to a tech-owning library store id.
    Resolved { library: String },
    /// Context is genuinely ambiguous across `candidates` (deterministic, sorted).
    Ambiguous {
        candidates: Vec<String>,
        reason: AmbiguityReason,
    },
}

impl ContextResolution {
    /// Returns the resolved library id if unambiguous.
    #[must_use]
    pub fn resolved(&self) -> Option<&str> {
        match self {
            Self::Resolved { library } => Some(library.as_str()),
            Self::Ambiguous { .. } => None,
        }
    }

    /// Actionable message explaining why `target` is ambiguous and how to remove
    /// ambiguity permanently (or pass an explicit context).
    #[must_use]
    pub fn guidance(&self, target: &str) -> Option<String> {
        let Self::Ambiguous { candidates, reason } = self else {
            return None;
        };
        let list = candidates.join(", ");
        let msg = match reason {
            AmbiguityReason::LooseTarget => format!(
                "{target} is not inside any library, and this project has multiple PDKs ({list}). \
                 Move it into a library to set its context automatically, set \
                 [tool.gdsfactory].default_library in pyproject.toml, or choose a build context."
            ),
            AmbiguityReason::TechInheritingMultipleImports { library } => format!(
                "Library {library} imports multiple libraries with different tech ({list}). \
                 Define a LayerMap in {library} to make its tech explicit, set \
                 [tool.gdsfactory].default_library in pyproject.toml, or choose a build context."
            ),
            AmbiguityReason::TechInheritingNoTechImport { library } => format!(
                "Library {library} does not declare or import a tech stack, and this project has \
                 multiple PDKs ({list}). Define a LayerMap (or import a single PDK) in {library}, \
                 set [tool.gdsfactory].default_library in pyproject.toml, or choose a build context."
            ),
        };
        Some(msg)
    }
}

/// Deterministically resolves the tech-owning library store for `target`
/// (a qualified definition, module, or circuit name) without inspecting
/// circuit contents or UI state.
///
/// Rules:
/// 1. If `target` belongs to a `TechOwning` library (including `gdsfactory`),
///    returns that library (`gdsfactory.*` has no special-case exception).
/// 2. If `target` belongs to a `TechInheriting` library:
///    - If it statically imports exactly 1 non-generic `TechOwning` library,
///      returns that library.
///    - If it imports >1 non-generic `TechOwning` libraries, checks the
///      `pyproject.toml` default hint; otherwise returns `Ambiguous` naming
///      the imported tech libraries and advising the user to define their own
///      tech.
///    - If it imports 0 non-generic `TechOwning` libraries: returns the sole
///      non-generic PDK (if 1), `"gdsfactory"` (if 0), the `pyproject.toml`
///      default hint (if valid), else `Ambiguous`.
/// 3. If `target` is outside every discovered library (e.g. a loose `.json`
///    circuit): returns the sole non-generic PDK (if 1), `"gdsfactory"` (if
///    0), the `pyproject.toml` default hint (if valid), else `Ambiguous`
///    advising the user to move it into a library.
#[must_use]
pub fn resolve_context(
    project_root: &Path,
    libraries: &[Library],
    target: &str,
) -> ContextResolution {
    let mut non_generic: Vec<String> = libraries
        .iter()
        .filter(|lib| lib.kind == LibraryKind::TechOwning && lib.id != GENERIC_LIBRARY_ID)
        .map(|lib| lib.id.clone())
        .collect();
    non_generic.sort();
    non_generic.dedup();

    let hint = default_library_hint(project_root);
    let hint_in = |candidates: &[String]| -> Option<String> {
        let h = hint.as_deref()?;
        if h == GENERIC_LIBRARY_ID || candidates.iter().any(|c| c == h) {
            Some(h.to_owned())
        } else {
            None
        }
    };

    if let Some(owner) = library_for_definition(libraries, target) {
        if owner.kind == LibraryKind::TechOwning {
            return ContextResolution::Resolved {
                library: owner.id.clone(),
            };
        }
        // Tech-inheriting library: check statically imported non-generic tech-owning libs.
        let mut matched: BTreeSet<String> = BTreeSet::new();
        for import in &owner.imports {
            if let Some(best) = non_generic
                .iter()
                .filter(|id| {
                    import == id.as_str()
                        || import
                            .strip_prefix(id.as_str())
                            .is_some_and(|rest| rest.starts_with('.'))
                })
                .max_by_key(|id| id.len())
            {
                matched.insert(best.clone());
            }
        }
        if matched.len() == 1 {
            return ContextResolution::Resolved {
                library: matched.into_iter().next().unwrap(),
            };
        }
        if matched.len() > 1 {
            let candidates: Vec<String> = matched.into_iter().collect();
            if let Some(h) = hint_in(&candidates) {
                return ContextResolution::Resolved { library: h };
            }
            return ContextResolution::Ambiguous {
                candidates,
                reason: AmbiguityReason::TechInheritingMultipleImports {
                    library: owner.id.clone(),
                },
            };
        }
        // Zero tech-owning imports in this tech-inheriting library.
        return match non_generic.as_slice() {
            [] => ContextResolution::Resolved {
                library: GENERIC_LIBRARY_ID.to_owned(),
            },
            [only] => ContextResolution::Resolved {
                library: only.clone(),
            },
            _ => {
                if let Some(h) = hint_in(&non_generic) {
                    ContextResolution::Resolved { library: h }
                } else {
                    ContextResolution::Ambiguous {
                        candidates: non_generic,
                        reason: AmbiguityReason::TechInheritingNoTechImport {
                            library: owner.id.clone(),
                        },
                    }
                }
            }
        };
    }

    // Target is outside any library (e.g. loose root `.json` circuit).
    match non_generic.as_slice() {
        [] => ContextResolution::Resolved {
            library: GENERIC_LIBRARY_ID.to_owned(),
        },
        [only] => ContextResolution::Resolved {
            library: only.clone(),
        },
        _ => {
            if let Some(h) = hint_in(&non_generic) {
                ContextResolution::Resolved { library: h }
            } else {
                ContextResolution::Ambiguous {
                    candidates: non_generic,
                    reason: AmbiguityReason::LooseTarget,
                }
            }
        }
    }
}

/// Returns the library owning `qualified_name` by longest `lib.id` prefix match.
#[must_use]
pub fn library_for_definition<'a>(
    libraries: &'a [Library],
    qualified_name: &str,
) -> Option<&'a Library> {
    libraries
        .iter()
        .filter(|lib| {
            qualified_name == lib.id
                || qualified_name
                    .strip_prefix(&lib.id)
                    .is_some_and(|rest| rest.starts_with('.'))
        })
        .max_by_key(|lib| lib.id.len())
}

/// Sorts libraries in canonical display order: local first, then editable deps,
/// then venv deps, then built-in `gdsfactory`; alphabetically within each group.
pub fn sort_libraries(libraries: &mut [Library]) {
    libraries.sort_by(|a, b| a.source.cmp(&b.source).then_with(|| a.id.cmp(&b.id)));
}
