//! Reading Python source for gdsfactory10: the definitions a
//! file declares and the modules it imports, from one parse with ruff's
//! parser ([`analysis`]), and a module's code fingerprint over its import
//! closure ([`fingerprint`]), in memory or from disk through a stamp-checked
//! [`fingerprint::ScanCache`].
//!
//! It holds no project state and no store: `gdsf-project` builds a host's
//! project scan on it, and `gdsf-sdk` the Python SDK's fingerprints.

pub mod analysis;
mod contract;
pub use analysis::{contract_diagnostics, ContractDiagnostic};
pub use contract::Contract;
pub mod bindings;
pub mod fingerprint;

use std::path::Path;

pub use analysis::{
    analyze, cross_sections_in, layer_map_in, materializers_in, models_in, pcells_in, symbol_arg,
    Analysis, CrossSectionDef, MaterializerDef, ModelDef, ModelPort, Param, Pcell, SymbolArg,
};
pub use bindings::{bindings, Bindings, Bound};
pub use fingerprint::ScanCache;

/// Whether `path` belongs to the project's source set: no component of it
/// **below `root`** is a dot-directory or a build directory.
///
/// The scanner walks with this rule and a host's file watcher prunes with it,
/// so what is read and what is watched cannot drift.
#[must_use]
pub fn is_relevant(root: &Path, path: &Path) -> bool {
    // Only the components **below** the root count: a project inside a
    // dot-directory (`~/.local/share/proj`) is still a project.
    let relative = path.strip_prefix(root).unwrap_or(path);
    relative.components().all(|component| match component {
        std::path::Component::Normal(name) => name.to_str().is_some_and(|name| {
            !name.starts_with('.')
                && !matches!(
                    name,
                    "__pycache__" | "build" | "dist" | "node_modules" | "venv" | "target"
                )
        }),
        _ => true,
    })
}

/// Whether `path` is under `root` and [`is_relevant`] there: a module of the
/// project rooted at `root`.
#[must_use]
pub fn in_project(root: &Path, path: &Path) -> bool {
    path.strip_prefix(root).is_ok() && is_relevant(root, path)
}

/// The **shallowest** module under `directory` that defines a declaration of
/// `kind`, named as a module of the project rooted at
/// `root` — `cspdk.si220.layers` for `pdks/cspdk` — or `None` when none does.
///
/// `kind` is the class name a declaration binds a call of: `LayerMap`,
/// `LayerStack` or `LayerViews`. This finds a module
/// that **defines** such a declaration. A module that only re-exports one
/// (`from myproject.tech import LAYER`) has no call of its own in its source, so
/// the re-export is answered where the declaration is made, or - for one that
/// lives outside the project - by the caller's in-process check once the package
/// has imported it. The rule is structural (see [`analysis::declaration_in`]),
/// so no filename is special.
///
#[must_use]
pub fn declaration_module(root: &Path, directory: &Path, kind: &str) -> Option<String> {
    shallowest_module(root, directory, |source| {
        analysis::declaration_in(source, kind)
    })
}

/// The shallowest module under `directory` for which `declares` is true, named
/// as a module of the project rooted at `root`.
fn shallowest_module(
    root: &Path,
    directory: &Path,
    declares: impl Fn(&str) -> bool,
) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    let walk = walkdir::WalkDir::new(directory)
        .into_iter()
        .filter_entry(|entry| {
            is_relevant(directory, entry.path())
                && !skipped_for_declaration(directory, entry.path())
        });
    for entry in walk {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !entry.file_type().is_file()
            || path.extension().and_then(std::ffi::OsStr::to_str) != Some("py")
        {
            continue;
        }
        let depth = path
            .strip_prefix(directory)
            .unwrap_or(path)
            .components()
            .count();
        if best.as_ref().is_some_and(|(found, _)| *found < depth) {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        if !declares(&source) {
            continue;
        }
        // Same depth is a tie, broken by module name so the answer does not
        // depend on directory order (which differs between filesystems).
        let candidate = (depth, analysis::module_name(root, path));
        if best.as_ref().is_none_or(|best| candidate < *best) {
            best = Some(candidate);
        }
    }
    best.map(|(_, name)| name)
}

/// Directories that never hold a project's own declarations: a `LayerMap` in a
/// `tests/` fixture is the fixture's, not the package's tech, and treating it as
/// one makes the package a process it is not. `gdsf-project`'s fallback package
/// list skips the same names.
const DECLARATION_SKIP_DIRS: &[&str] = &[
    "__pycache__",
    "bench",
    "benchmarks",
    "doc",
    "docs",
    "examples",
    "node_modules",
    "notebooks",
    "references",
    "scripts",
    "test",
    "tests",
    "tools",
];

/// Whether `directory` itself, or a component of `path` below it, is a
/// [`DECLARATION_SKIP_DIRS`] name.
fn skipped_for_declaration(directory: &Path, path: &Path) -> bool {
    if directory
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| DECLARATION_SKIP_DIRS.contains(&name))
    {
        return true;
    }
    let relative = path.strip_prefix(directory).unwrap_or(path);
    relative.components().any(|component| match component {
        std::path::Component::Normal(name) => name
            .to_str()
            .is_some_and(|name| DECLARATION_SKIP_DIRS.contains(&name)),
        _ => false,
    })
}

/// The shallowest module defining a layer map, as [`declaration_module`] with
/// the kind this crate first needed.
///
#[must_use]
pub fn layer_map_module(root: &Path, directory: &Path) -> Option<String> {
    declaration_module(root, directory, "LayerMap")
}

/// The modules the package at `directory` imports, as dotted names resolved
/// against `import_root` — the imports of its **tech-inheriting** part only: a
/// file in a directory that declares a layer map belongs to that tech-owning
/// library, not to the package's design code.
///
/// Reads only `directory`, so a build can ask which process a design package
/// inherits without scanning the rest of the project or its environment.
///
#[must_use]
pub fn package_imports(import_root: &Path, directory: &Path) -> Vec<String> {
    let mut files: Vec<(std::path::PathBuf, Vec<String>)> = Vec::new();
    let mut tech_dirs: Vec<std::path::PathBuf> = Vec::new();
    let walk = walkdir::WalkDir::new(directory)
        .into_iter()
        .filter_entry(|entry| is_relevant(directory, entry.path()));
    for entry in walk {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !entry.file_type().is_file()
            || path.extension().and_then(std::ffi::OsStr::to_str) != Some("py")
        {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        if analysis::declaration_in(&source, "LayerMap") {
            if let Some(parent) = path.parent() {
                tech_dirs.push(parent.to_path_buf());
            }
            continue;
        }
        let relative = path
            .strip_prefix(import_root)
            .unwrap_or(path)
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");
        let imports = analysis::named_imports(&relative, source.as_bytes());
        files.push((path.to_path_buf(), imports));
    }
    let mut out: Vec<String> = files
        .into_iter()
        .filter(|(path, _)| !tech_dirs.iter().any(|dir| path.starts_with(dir)))
        .flat_map(|(_, imports)| imports)
        .collect();
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::{analysis::declaration_in, layer_map_module};
    use std::path::Path;

    #[test]
    fn a_layer_map_is_found_by_its_structure() {
        // Not by a filename: the module is `tech.py`. A re-export is found
        // where it is defined, which is what this answers.
        assert!(declaration_in(
            "LAYER = LayerMapCornerstone()\n",
            "LayerMap"
        ));
        assert!(declaration_in(
            "from gdsfactory.technology.layer_map import LayerMap\nLAYER = LayerMap('x')\n",
            "LayerMap"
        ));
        assert!(!declaration_in("from other import LAYER\n", "LayerMap"));
        assert!(!declaration_in(
            "def build():\n    return LayerMap()\n",
            "LayerMap"
        ));
        // gdsfactory9's class form is a declaration too.
        assert!(declaration_in(
            "from gdsfactory.technology.layer_map import LayerMap\nclass LAYER(LayerMap):\n    WG = (1, 0)\n",
            "LayerMap"
        ));
        assert!(declaration_in(
            "class LAYER(LayerMap):\n    WG = (1, 0)\n",
            "LayerMap"
        ));
        // A class that only annotates one is not the map, and an aliased base
        // hides it as an aliased callee does.
        assert!(!declaration_in(
            "class LAYER:\n    WG: LayerMap = (1, 0)\n",
            "LayerMap"
        ));
        assert!(!declaration_in(
            "class LAYER(LM):\n    WG = (1, 0)\n",
            "LayerMap"
        ));
        // The same rule answers a stack and a view set.
        assert!(declaration_in(
            "LAYER_STACK = LayerStack(layers={})\n",
            "LayerStack"
        ));
        assert!(declaration_in("LAYER_VIEWS = LayerViews()\n", "LayerViews"));
        // A `class LAYER_STACK(LayerStack)` names the stack, not the map.
        assert!(declaration_in(
            "class LAYER_STACK(LayerStack):\n    x = 1\n",
            "LayerStack"
        ));
        assert!(!declaration_in(
            "class LAYER_STACK(LayerStack):\n    x = 1\n",
            "LayerViews"
        ));
        assert!(!declaration_in(
            "LAYER_STACK = LayerStack(layers={})\n",
            "LayerViews"
        ));
    }

    #[test]
    fn the_shallowest_defining_module_wins() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("pkg");
        std::fs::create_dir_all(package.join("deep")).unwrap();
        std::fs::write(package.join("__init__.py"), "").unwrap();
        std::fs::write(package.join("deep").join("__init__.py"), "").unwrap();
        std::fs::write(
            package.join("deep").join("helper.py"),
            "LAYER = LayerMap('deep')\n",
        )
        .unwrap();
        std::fs::write(package.join("tech.py"), "LAYER = LayerMap('shallow')\n").unwrap();
        assert_eq!(
            layer_map_module(root.path(), &package).as_deref(),
            Some("pkg.tech")
        );
        let empty = root.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(layer_map_module(root.path(), &empty), None);
    }

    #[test]
    fn a_same_depth_tie_is_broken_by_module_name() {
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("pkg");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join("__init__.py"), "").unwrap();
        std::fs::write(package.join("zeta.py"), "LAYER = LayerMap('z')\n").unwrap();
        std::fs::write(package.join("alpha.py"), "LAYER = LayerMap('a')\n").unwrap();
        assert_eq!(
            layer_map_module(root.path(), &package).as_deref(),
            Some("pkg.alpha")
        );
    }

    #[test]
    fn a_reexport_and_its_base_split_the_kinds() {
        use super::declaration_module;
        let root = tempfile::tempdir().unwrap();
        let package = root.path().join("demo");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join("__init__.py"), "").unwrap();
        std::fs::write(
            package.join("tech_base.py"),
            "LAYER = LayerMap('d')\nLAYER_STACK = LayerStack(layers={})\n",
        )
        .unwrap();
        std::fs::write(
            package.join("tech.py"),
            "from demo.tech_base import LAYER\nLAYER_STACK = LayerStack(layers={'m': 1})\n",
        )
        .unwrap();
        assert_eq!(
            declaration_module(root.path(), &package, "LayerMap").as_deref(),
            Some("demo.tech_base")
        );
        assert_eq!(
            declaration_module(root.path(), &package, "LayerStack").as_deref(),
            Some("demo.tech")
        );
    }

    #[test]
    fn a_project_inside_a_dot_directory_is_still_a_project() {
        let root = Path::new("/tmp/.files/proj");
        assert!(super::is_relevant(root, &root.join("pkg").join("tech.py")));
    }
}
