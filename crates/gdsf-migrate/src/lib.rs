//! `gdsf-migrate`: the mechanical stage-0 scaffolder.
//!
//! A gdsfactory9 → gdsfactory10 first pass is almost all mechanical: route engine
//! imports to the SDK's stub namespaces, drop a stale compiled `__init__*.so`
//! (`.pyd` on Windows),
//! rewrite `LayerViews(path)`, and check that the package imports, its own tech
//! resolves, and a cell realizes. This crate applies the deterministic part,
//! **refuses** what needs judgement into a `needs_judgement` list, runs the gate
//! in the project's interpreter, and reports all of it — so an agent, a person
//! and CI share one implementation and one verdict.
//!

pub mod annotations;
pub mod deps;
pub mod edits;
pub mod gate;
pub mod private;
pub mod root;

use std::path::{Path, PathBuf};

use serde::Serialize;

pub use edits::Gap;
pub use gate::Gate;

/// What to do.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Compute the edits and the gate but write nothing (a dry run).
    pub check: bool,
    /// The store the realize check writes to; `<root>/.gdsf` by default.
    pub store: Option<PathBuf>,
    /// The cell the realize check builds; the package's first pcell by default.
    pub realize: Option<String>,
}

/// One edit the tool made.
#[derive(Clone, Debug, Serialize)]
pub struct Applied {
    /// The file, relative to the project root.
    pub file: String,
    /// The step, e.g. `route-engine-import`.
    pub step: String,
    /// Byte span start.
    pub start: usize,
    /// Byte span end.
    pub end: usize,
    /// What the span became (an artifact removal leaves it empty).
    pub replacement: String,
}

/// The scaffolder's verdict.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    /// The project root.
    pub root: String,
    /// The project's package.
    pub package: String,
    /// Whether this was a dry run.
    pub check: bool,
    /// The edits made (or, in `--check`, that would be).
    pub applied: Vec<Applied>,
    /// Spots the tool refused to touch.
    pub needs_judgement: Vec<Gap>,
    /// The stage-0 gate.
    pub gate: Gate,
    /// A fatal error, if the run could not proceed.
    pub error: Option<String>,
}

impl Report {
    /// Whether the stage-0 gate holds.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.error.is_none() && gate::passed(&self.gate)
    }
}

/// Runs the scaffolder on the project at `root`.
#[must_use]
pub fn run(root: &Path, options: &Options) -> Report {
    let root = root.to_path_buf();
    let mut report = Report {
        root: root.display().to_string(),
        package: String::new(),
        check: options.check,
        applied: Vec::new(),
        needs_judgement: Vec::new(),
        gate: Gate::default(),
        error: None,
    };
    let Some(package) = gdsf_project::package_of(&root) else {
        report.error = Some("no import package found under the root".to_owned());
        return report;
    };
    report.package = package.clone();
    let package_dir = gdsf_project::sources_dir(&root);

    // 1. Source edits (route engine imports, rewrite `LayerViews(path)`).
    for entry in walkdir::WalkDir::new(&package_dir).into_iter().flatten() {
        let path = entry.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("py") {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        let relative = path.strip_prefix(&root).unwrap_or(path);
        let file = posix(relative);
        let (mut patches, gaps) = edits::analyze(&file, &source);
        report.needs_judgement.extend(gaps);
        patches.extend(private::relocate(&package_dir, &package, &source));
        if let Some(patch) = annotations::future_import(&source) {
            patches.push(patch);
        }
        // Insertions (an empty span) sort before replacements at the same byte,
        // so applying back to front lands them last.
        patches.sort_by(|a, b| a.start.cmp(&b.start).then(a.end.cmp(&b.end)));
        if patches.is_empty() {
            continue;
        }
        for patch in &patches {
            report.applied.push(Applied {
                file: file.clone(),
                step: patch.step.clone(),
                start: patch.start,
                end: patch.end,
                replacement: patch.replacement.clone(),
            });
        }
        if !options.check {
            let rewritten = edits::apply(&source, &patches);
            if let Err(error) = std::fs::write(path, rewritten) {
                report.error = Some(format!("write {}: {error}", file));
                return report;
            }
        }
    }

    // 1b. The package's root `__init__.py`: keep the metadata stack out of it,
    //     or `import <package>` runs its providers and the gate never passes.
    let root_init = package_dir.join("__init__.py");
    if let Ok(source) = std::fs::read_to_string(&root_init) {
        let patches = root::patches(&package_dir, &package, &source);
        if !patches.is_empty() {
            let file = posix(root_init.strip_prefix(&root).unwrap_or(&root_init));
            for patch in &patches {
                report.applied.push(Applied {
                    file: file.clone(),
                    step: patch.step.clone(),
                    start: patch.start,
                    end: patch.end,
                    replacement: patch.replacement.clone(),
                });
            }
            if !options.check {
                let rewritten = edits::apply(&source, &patches);
                if let Err(error) = std::fs::write(&root_init, rewritten) {
                    report.error = Some(format!("write {file}: {error}"));
                    return report;
                }
            }
        }
    }

    // 2. Upgrade legacy SDK requirements, without replacing modern pins or
    //    direct references, and remove the legacy extension distribution.
    let pyproject = root.join("pyproject.toml");
    if pyproject.is_file() {
        match deps::upgrade_sdk(&pyproject, options.check) {
            Ok(changes) if !changes.is_empty() => report.applied.push(Applied {
                file: "pyproject.toml".to_owned(),
                step: "upgrade-sdk-dependency".to_owned(),
                start: 0,
                end: 0,
                replacement: changes.join("\n"),
            }),
            Ok(_) => {}
            Err(error) => {
                report.error = Some(error);
                return report;
            }
        }
        match deps::add_third_party(&package_dir, &package, &pyproject, options.check) {
            Ok(added) if !added.is_empty() => report.applied.push(Applied {
                file: "pyproject.toml".to_owned(),
                step: "add-transitive-dependency".to_owned(),
                start: 0,
                end: 0,
                replacement: added.join(", "),
            }),
            Ok(_) => {}
            Err(error) => {
                report.error = Some(error);
                return report;
            }
        }
    }

    // 3. Compiled artifacts a stale `__init__*.so`/`.pyd` leaves behind.
    for artifact in edits::stale_artifacts(&package_dir) {
        let relative = posix(artifact.strip_prefix(&root).unwrap_or(&artifact));
        report.applied.push(Applied {
            file: relative.clone(),
            step: "remove-stale-artifact".to_owned(),
            start: 0,
            end: 0,
            replacement: String::new(),
        });
        if !options.check {
            if let Err(error) = std::fs::remove_file(&artifact) {
                report.error = Some(format!("remove {relative}: {error}"));
                return report;
            }
        }
    }

    // 4. The gate, in the project's interpreter.
    let store = options.store.clone().unwrap_or_else(|| root.join(".gdsf"));
    let definition = options
        .realize
        .clone()
        .or_else(|| first_pcell(&root, &package));
    match gate::run(&root, &package, &store, definition.as_deref()) {
        Ok(gate) => report.gate = gate,
        Err(error) => report.error = Some(error),
    }
    report
}

/// The package's first pcell to realize: the first whose qualified name is in the
/// package, else the project's first pcell.
#[must_use]
fn first_pcell(root: &Path, package: &str) -> Option<String> {
    let (pcells, _) = gdsf_project::scan(root);
    let prefix = format!("{package}.");
    pcells
        .iter()
        .map(|pcell| pcell.name.clone())
        .find(|name| name.starts_with(&prefix))
        .or_else(|| pcells.first().map(|pcell| pcell.name.clone()))
}

/// A `/`-separated path, as the SDK's other relative paths are.
#[must_use]
fn posix(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::edits::{analyze, apply};

    fn rewritten(source: &str) -> String {
        let (patches, gaps) = analyze("m.py", source);
        assert!(gaps.is_empty(), "unexpected gaps: {gaps:?}");
        apply(source, &patches)
    }

    #[test]
    fn an_aliased_engine_import_routes_to_the_stub() {
        assert_eq!(
            rewritten("import kfactory as kf\n"),
            "import gdsfactory.kf as kf\n"
        );
        assert_eq!(
            rewritten("import klayout.db as kdb\n"),
            "import gdsfactory.kdb as kdb\n"
        );
    }

    #[test]
    fn a_bare_engine_import_keeps_its_binding_name() {
        assert_eq!(
            rewritten("import kfactory\n"),
            "import gdsfactory.kf as kfactory\n"
        );
    }

    #[test]
    fn a_from_engine_import_routes_to_the_stub() {
        assert_eq!(
            rewritten("from kfactory import Pin\n"),
            "from gdsfactory.kf import Pin\n"
        );
        assert_eq!(
            rewritten("from klayout.db import DBox\n"),
            "from gdsfactory.kdb import DBox\n"
        );
    }

    #[test]
    fn an_unroutable_engine_import_is_a_gap_not_a_guess() {
        let (patches, gaps) = analyze("m.py", "from kfactory.decorators import wrapped\n");
        assert!(patches.is_empty());
        assert_eq!(gaps.len(), 1);
        assert!(gaps[0].reason.contains("no stub submodule"));
    }

    #[test]
    fn a_layer_views_path_is_left_alone() {
        // The constructor reads the file itself now, detecting the format, so a path needs no patch and is not a gap.
        for source in [
            "views = LayerViews(PATH.lyp_yaml)\n",
            "views = LayerViews(\"layers.yaml\")\n",
            "views = LayerViews(views)\n",
        ] {
            assert_eq!(rewritten(source), source);
            let (patches, gaps) = analyze("m.py", source);
            assert!(
                patches.is_empty() && gaps.is_empty(),
                "{patches:?} {gaps:?}"
            );
        }
    }

    #[test]
    fn the_kdb_submodule_routes_to_the_kdb_stub() {
        assert_eq!(
            rewritten("from kfactory import kdb\n"),
            "import gdsfactory.kdb as kdb\n"
        );
        assert_eq!(
            rewritten("from kfactory import kdb as db\n"),
            "import gdsfactory.kdb as db\n"
        );
        assert_eq!(
            rewritten("from kfactory.kdb import DBox\n"),
            "from gdsfactory.kdb import DBox\n"
        );
        assert_eq!(
            rewritten("import kfactory.kdb as kdb\n"),
            "import gdsfactory.kdb as kdb\n"
        );
        assert_eq!(
            rewritten("from kfactory import kdb, Pin\n"),
            "from gdsfactory.kf import Pin\nimport gdsfactory.kdb as kdb\n"
        );
    }

    #[test]
    fn the_legacy_extension_import_routes_to_the_root() {
        assert_eq!(
            rewritten("from gdsfactoryplus.core.shared import validate_access\n"),
            "from gdsfactoryplus import validate_access\n"
        );
        // The new root is not an engine and is left alone.
        assert_eq!(
            rewritten("from gdsfactoryplus import validate_access\n"),
            "from gdsfactoryplus import validate_access\n"
        );
    }

    #[test]
    fn a_pdk_model_field_is_dropped() {
        let source = "pdk = IntelPdk(\n    name=\"intel\",\n    models=get_models(),\n    model_cards={},\n    material_cards=MATERIAL_CARDS,\n)\n";
        let rewritten = rewritten(source);
        assert!(!rewritten.contains("models="), "{rewritten}");
        assert!(!rewritten.contains("model_cards="), "{rewritten}");
        assert!(
            rewritten.contains("material_cards=MATERIAL_CARDS"),
            "{rewritten}"
        );
    }

    #[test]
    fn an_ordinary_import_is_untouched() {
        let source = "import gdsfactory as gf\nfrom x import y\n";
        assert_eq!(rewritten(source), source);
    }
}
