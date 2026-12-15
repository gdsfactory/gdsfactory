//! The `pyproject.toml` edit a gdsfactory-9 → gdsf migration needs: drop the
//! legacy SDK distributions, so `uv sync` prunes them before a host installs
//! its `gdsfactory` wheel and any downstream extension's.
//!
//! The old and new SDKs own the same `gdsfactory/` and `gdsfactoryplus/` import
//! names; leaving the old requirement in place lets `uv sync` build a hybrid
//! that stage 1 then fights.
//!

use std::collections::BTreeSet;
use std::path::Path;

use ruff_python_ast::{PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;

/// The distributions gdsf replaces. `gdsfactory` is gdsfactory 9 and earlier;
/// `gdsfactoryplus` is the legacy extension distribution layered on it, whose
/// import name a downstream extension now provides.
///
const LEGACY: &[&str] = &["gdsfactory", "gdsfactoryplus"];

/// The package name of a PEP 508 requirement (`gdsfactory~=9.51.0` →
/// `gdsfactory`).
#[must_use]
fn requirement_name(requirement: &str) -> String {
    requirement
        .split(['[', '=', '<', '>', '!', '~', ';', ' ', '@'])
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Whether a requirement string names a legacy SDK distribution.
#[must_use]
fn is_legacy(requirement: &str) -> bool {
    LEGACY.contains(&requirement_name(requirement).as_str())
}

/// Drops the legacy SDK requirements from `[project].dependencies` and from
/// every `[project.optional-dependencies]` group, preserving the rest of the
/// file. With `check`, nothing is written. Returns the removed requirements
/// (empty when there is nothing to do).
pub fn drop_legacy(path: &Path, check: bool) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut document: toml_edit::DocumentMut = text
        .parse()
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let mut removed = Vec::new();
    {
        let Some(project) = document
            .get_mut("project")
            .and_then(toml_edit::Item::as_table_like_mut)
        else {
            return Ok(removed);
        };
        if let Some(dependencies) = project
            .get_mut("dependencies")
            .and_then(toml_edit::Item::as_array_mut)
        {
            drop_from(dependencies, &mut removed);
        }
        if let Some(groups) = project
            .get_mut("optional-dependencies")
            .and_then(toml_edit::Item::as_table_like_mut)
        {
            let keys: Vec<String> = groups.iter().map(|(key, _)| key.to_owned()).collect();
            for key in keys {
                if let Some(dependencies) =
                    groups.get_mut(&key).and_then(toml_edit::Item::as_array_mut)
                {
                    drop_from(dependencies, &mut removed);
                }
            }
        }
    }
    if removed.is_empty() || check {
        return Ok(removed);
    }
    std::fs::write(path, document.to_string())
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    Ok(removed)
}

/// Removes every legacy requirement from `array`, in place, recording its text.
fn drop_from(array: &mut toml_edit::Array, removed: &mut Vec<String>) {
    let mut index = 0;
    while index < array.len() {
        let legacy = array
            .get(index)
            .and_then(toml_edit::Value::as_str)
            .is_some_and(is_legacy);
        if legacy {
            let value = array.remove(index);
            if let Some(requirement) = value.as_str() {
                removed.push(requirement.to_owned());
            }
        } else {
            index += 1;
        }
    }
}

/// Top-level modules the package imports that are not the project, the SDK, the
/// engines, or the standard library.
#[must_use]
fn imported_third_party(package_dir: &Path, package: &str) -> BTreeSet<String> {
    const SKIP: &[&str] = &[
        "gdsfactory",
        "gdsfactoryplus",
        "kfactory",
        "klayout",
        "gdsf",
        "gdsf_plus",
    ];
    let mut out = BTreeSet::new();
    for entry in walkdir::WalkDir::new(package_dir).into_iter().flatten() {
        let path = entry.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("py") {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        for stmt in parse_unchecked_source(&source, PySourceType::Python).suite() {
            match stmt {
                Stmt::Import(import) => {
                    for alias in &import.names {
                        out.insert(
                            alias
                                .name
                                .as_str()
                                .split('.')
                                .next()
                                .unwrap_or("")
                                .to_owned(),
                        );
                    }
                }
                Stmt::ImportFrom(from) if from.level == 0 => {
                    if let Some(module) = &from.module {
                        out.insert(module.as_str().split('.').next().unwrap_or("").to_owned());
                    }
                }
                _ => {}
            }
        }
    }
    out.retain(|name| {
        !name.is_empty()
            // `__future__`, dunders, private names: never distributions.
            && !name.starts_with('_')
            && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && name != package
            && !SKIP.contains(&name.as_str())
            && !ruff_python_stdlib::sys::is_known_standard_library(12, name)
    });
    out
}

/// The distribution name a module name suggests (`pdk_schema` → `pdk-schema`).
#[must_use]
fn distribution(module: &str) -> String {
    module.to_ascii_lowercase().replace('_', "-")
}

/// Adds a line to `[project].dependencies` for every third-party module the
/// package imports and gdsfactory was providing transitively, so a later
/// `uv sync` keeps them after it prunes the old SDK. With `check`, nothing is
/// written. Returns the requirements added.
pub fn add_third_party(
    package_dir: &Path,
    package: &str,
    pyproject: &Path,
    check: bool,
) -> Result<Vec<String>, String> {
    let modules = imported_third_party(package_dir, package);
    if modules.is_empty() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(pyproject)
        .map_err(|error| format!("read {}: {error}", pyproject.display()))?;
    let mut document: toml_edit::DocumentMut = text
        .parse()
        .map_err(|error| format!("parse {}: {error}", pyproject.display()))?;
    let Some(dependencies) = document
        .get_mut("project")
        .and_then(toml_edit::Item::as_table_like_mut)
        .and_then(|project| project.get_mut("dependencies"))
        .and_then(toml_edit::Item::as_array_mut)
    else {
        return Ok(Vec::new());
    };
    let declared: BTreeSet<String> = dependencies
        .iter()
        .filter_map(toml_edit::Value::as_str)
        .map(requirement_name)
        .collect();
    let mut added = Vec::new();
    for module in modules {
        let name = distribution(&module);
        if declared.contains(&name) {
            continue;
        }
        dependencies.push(&name);
        added.push(name);
    }
    if added.is_empty() || check {
        return Ok(added);
    }
    std::fs::write(pyproject, document.to_string())
        .map_err(|error| format!("write {}: {error}", pyproject.display()))?;
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::{add_third_party, drop_legacy};

    #[test]
    fn the_legacy_distributions_go_and_the_rest_stays() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        std::fs::write(
            &path,
            "[project]\nname = \"pkg\"\nversion = \"0.1.0\"\ndependencies = [\n  \
             \"gdsfactory~=9.51.0\",\n  \"gdsfactoryplus\",\n  \"pdk-schema~=0.3.0\",\n]\n\n\
             [project.optional-dependencies]\ndev = [\"gdsfactoryplus\", \"pytest\"]\n",
        )
        .unwrap();
        let removed = drop_legacy(&path, false).unwrap();
        assert_eq!(
            removed,
            ["gdsfactory~=9.51.0", "gdsfactoryplus", "gdsfactoryplus"]
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("gdsfactory~=9.51.0"), "{text}");
        assert!(!text.contains("\"gdsfactoryplus\""), "{text}");
        assert!(text.contains("pdk-schema~=0.3.0"), "{text}");
        assert!(text.contains("pytest"), "{text}");
        // A second run has nothing to do.
        assert!(drop_legacy(&path, false).unwrap().is_empty());
    }

    #[test]
    fn a_third_party_import_becomes_a_dependency() {
        let dir = tempfile::tempdir().unwrap();
        let pkg = dir.path().join("pkg");
        std::fs::create_dir_all(&pkg).unwrap();
        std::fs::write(
            pkg.join("m.py"),
            "import os, json\nfrom __future__ import annotations\nfrom cachetools.func import ttl_cache\nfrom pkg import x\nimport gdsfactory as gf\n",
        )
        .unwrap();
        let pyproject = dir.path().join("pyproject.toml");
        std::fs::write(
            &pyproject,
            "[project]\nname = \"pkg\"\ndependencies = [\"pdk-schema\"]\n",
        )
        .unwrap();
        let added = add_third_party(&pkg, "pkg", &pyproject, false).unwrap();
        assert_eq!(added, ["cachetools"]);
        let text = std::fs::read_to_string(&pyproject).unwrap();
        assert!(text.contains("\"cachetools\""), "{text}");
        assert!(!text.contains("os"), "{text}");
        assert!(!text.contains("--future--"), "{text}");
        assert!(!text.contains("gdsfactory\""), "{text}");
        assert!(add_third_party(&pkg, "pkg", &pyproject, false)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_check_run_reports_without_writing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        let source = "[project]\ndependencies = [\"gdsfactory\"]\n";
        std::fs::write(&path, source).unwrap();
        assert_eq!(drop_legacy(&path, true).unwrap(), ["gdsfactory"]);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
    }
}
