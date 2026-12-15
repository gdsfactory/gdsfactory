//! Upgrade legacy `gdsfactory` requirements to the v10 SDK and remove the
//! legacy `gdsfactoryplus` distribution. Keep modern constraints and direct
//! references: a later `uv sync` must not reinstall the old SDK or downgrade
//! a project's chosen modern wheel.
//!

use std::collections::BTreeSet;
use std::path::Path;

use pep440_rs::{Operator, Version, VersionSpecifiers};
use ruff_python_ast::{PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;

const SDK_FLOOR: &str = ">=10.0.0rc2";

/// The package name of a PEP 508 requirement (`gdsfactory~=9.51.0` →
/// `gdsfactory`).
#[must_use]
fn requirement_name(requirement: &str) -> String {
    requirement
        .trim_start()
        .split(|c: char| {
            c.is_whitespace() || matches!(c, '[' | '(' | '=' | '<' | '>' | '!' | '~' | ';' | '@')
        })
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Only replace constraints expressed entirely in legacy versions. A modern
/// operand makes the intent ambiguous (e.g. `>=9,<11` or `!=10.*`), so leave it
/// alone. `<10` is the exception: PEP 440 excludes v10 prereleases too.
fn legacy_specifiers(specifiers: &str) -> bool {
    let Ok(specifiers) = specifiers.parse::<VersionSpecifiers>() else {
        return false;
    };
    let modern: Version = "10.dev0".parse().expect("valid version");
    let stable: Version = "10".parse().expect("valid version");
    specifiers.iter().all(|specifier| {
        specifier.version() < &modern
            || (specifier.operator() == &Operator::LessThan && specifier.version() == &stable)
    })
}

fn upgraded_requirement(requirement: &str) -> Option<String> {
    if requirement_name(requirement) != "gdsfactory" {
        return None;
    }
    let mut prefix_end = requirement.len() - requirement.trim_start().len() + "gdsfactory".len();
    let rest = &requirement[prefix_end..];
    let extras = rest.trim_start();
    if extras.starts_with('[') {
        prefix_end += rest.len() - extras.len() + extras.find(']')? + 1;
    }
    let rest = &requirement[prefix_end..];
    // URLs can themselves contain semicolons; do not parse direct references.
    if rest.trim_start().starts_with('@') {
        return None;
    }
    let version_end = rest.find(';').unwrap_or(rest.len());
    let version = rest[..version_end].trim();
    let specifiers = if version.starts_with('(') {
        version.strip_prefix('(')?.strip_suffix(')')?.trim()
    } else {
        version
    };
    if !legacy_specifiers(specifiers) {
        return None;
    }
    let suffix = &rest[rest[..version_end].trim_end().len()..];
    Some(format!("{}{SDK_FLOOR}{suffix}", &requirement[..prefix_end]))
}

/// Upgrades legacy/unversioned SDK requirements in `[project].dependencies`
/// and every `[project.optional-dependencies]` group, and removes the legacy
/// extension distribution. Returns descriptions (`old -> new` or `remove old`)
/// of actual changes. With `check`, nothing is written.
pub fn upgrade_sdk(path: &Path, check: bool) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let mut document: toml_edit::DocumentMut = text
        .parse()
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let mut changes = Vec::new();
    {
        let Some(project) = document
            .get_mut("project")
            .and_then(toml_edit::Item::as_table_like_mut)
        else {
            return Ok(changes);
        };
        if let Some(dependencies) = project
            .get_mut("dependencies")
            .and_then(toml_edit::Item::as_array_mut)
        {
            upgrade_in(dependencies, &mut changes);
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
                    upgrade_in(dependencies, &mut changes);
                }
            }
        }
    }
    if changes.is_empty() || check {
        return Ok(changes);
    }
    std::fs::write(path, document.to_string())
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    Ok(changes)
}

fn upgrade_in(array: &mut toml_edit::Array, changes: &mut Vec<String>) {
    let mut index = 0;
    while index < array.len() {
        let value = array.get_mut(index).expect("array index in bounds");
        let Some(requirement) = value.as_str() else {
            index += 1;
            continue;
        };
        if requirement_name(requirement) == "gdsfactoryplus" {
            changes.push(format!("remove {requirement}"));
            let removed = array.remove(index);
            // Array comments can be attached to the next element's prefix,
            // including an inline comment on the previous SDK requirement.
            let decor: String = [removed.decor().prefix(), removed.decor().suffix()]
                .into_iter()
                .flatten()
                .filter_map(toml_edit::RawString::as_str)
                .collect();
            if decor.contains('#') {
                if let Some(next) = array.get_mut(index) {
                    let prefix = format!(
                        "{decor}{}",
                        next.decor()
                            .prefix()
                            .and_then(toml_edit::RawString::as_str)
                            .unwrap_or("")
                    );
                    next.decor_mut().set_prefix(prefix);
                } else {
                    array.set_trailing(format!(
                        "{decor}{}",
                        array.trailing().as_str().unwrap_or("")
                    ));
                }
            }
            continue;
        }
        if let Some(replacement) = upgraded_requirement(requirement) {
            changes.push(format!("{requirement} -> {replacement}"));
            let mut upgraded = toml_edit::Value::from(replacement);
            *upgraded.decor_mut() = value.decor().clone();
            *value = upgraded;
        }
        index += 1;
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
    use super::{add_third_party, upgrade_sdk, upgraded_requirement};

    #[test]
    fn the_legacy_sdk_is_upgraded_the_extension_goes_and_the_rest_stays() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        std::fs::write(
            &path,
            "[project]\nname = \"pkg\"\nversion = \"0.1.0\"\ndependencies = [\n  \
             \"gdsfactory~=9.51.0\",\n  \"gdsfactoryplus\",\n  \"pdk-schema~=0.3.0\",\n]\n\n\
             [project.optional-dependencies]\ndev = [\"gdsfactoryplus\", \"pytest\"]\n",
        )
        .unwrap();
        let changes = upgrade_sdk(&path, false).unwrap();
        assert_eq!(
            changes,
            [
                "gdsfactory~=9.51.0 -> gdsfactory>=10.0.0rc2",
                "remove gdsfactoryplus",
                "remove gdsfactoryplus",
            ]
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("gdsfactory~=9.51.0"), "{text}");
        assert!(text.contains("gdsfactory>=10.0.0rc2"), "{text}");
        assert!(!text.contains("\"gdsfactoryplus\""), "{text}");
        assert!(text.contains("pdk-schema~=0.3.0"), "{text}");
        assert!(text.contains("pytest"), "{text}");
        // A second run has nothing to do.
        assert!(upgrade_sdk(&path, false).unwrap().is_empty());
    }

    #[test]
    fn legacy_constraints_get_an_explicit_prerelease_floor() {
        for requirement in [
            "gdsfactory",
            "gdsfactory~=9.51.0",
            "gdsfactory==9.51.0",
            "gdsfactory==9.*",
            "gdsfactory===9.51.0",
            "gdsfactory>=9",
            "gdsfactory>=9,!=9.1,<10",
            "gdsfactory<10.0.0",
            "gdsfactory<=9.99",
            "gdsfactory==9.0rc1",
            "gdsfactory==9.0.post1",
            "gdsfactory==9.0.dev1",
            "gdsfactory==9.0+local",
            "gdsfactory==0!9.51",
            "gdsfactory (>=9, <10)",
        ] {
            assert_eq!(
                upgraded_requirement(requirement).as_deref(),
                Some("gdsfactory>=10.0.0rc2"),
                "{requirement}"
            );
        }
        for (requirement, expected) in [
            (
                "gdsfactory[full]>=9; python_version < '3.13'",
                "gdsfactory[full]>=10.0.0rc2; python_version < '3.13'",
            ),
            (
                " GDSFACTORY [full, dev]\t(==9.*)  ; sys_platform == 'linux'",
                " GDSFACTORY [full, dev]>=10.0.0rc2  ; sys_platform == 'linux'",
            ),
            (
                "gdsfactory[full] ; python_version >= '3.11'",
                "gdsfactory[full]>=10.0.0rc2 ; python_version >= '3.11'",
            ),
        ] {
            assert_eq!(
                upgraded_requirement(requirement).as_deref(),
                Some(expected),
                "{requirement}"
            );
        }
    }

    #[test]
    fn modern_direct_and_ambiguous_requirements_are_not_replaced() {
        for requirement in [
            "gdsfactory>=10.0.0rc2",
            "gdsfactory==10.0.0rc1",
            "gdsfactory==10.0.0rc3",
            "gdsfactory>=10",
            "gdsfactory>=10.0.0rc3,<11",
            "gdsfactory==10.1.2",
            "gdsfactory~=10.1",
            "gdsfactory==10.*",
            "gdsfactory==11.0.dev1",
            "gdsfactory==10.0.post1",
            "gdsfactory==10.0+local",
            "gdsfactory==1!9.0",
            "gdsfactory (>=10.0.0rc2) ; python_version >= '3.11'",
            "gdsfactory>=9,<11",
            "gdsfactory<10.0.0rc2",
            "gdsfactory<=10",
            "gdsfactory!=10.*",
            "gdsfactory>=10,<10",
            "gdsfactory===custom",
            "gdsfactory=>9",
            "gdsfactory[unclosed",
            "gdsfactory @ https://example.org/gdsfactory-10.0.0rc2-py3-none-any.whl",
            "gdsfactory[full] @ file:///wheels/gdsfactory-10.1-py3-none-any.whl ; sys_platform == 'linux'",
            "gdsfactory @ git+https://example.org/sdk.git@main#subdirectory=python",
            "gdsfactory @ https://example.org/sdk;download.whl",
            "gdsfactory-tools==9",
            "gdsfactoryplus==9",
            "numpy>=2",
        ] {
            assert_eq!(upgraded_requirement(requirement), None, "{requirement}");
        }
    }

    #[test]
    fn optional_groups_extras_markers_and_comments_survive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        let source = r#"# Project comment
[project]
name = "pkg"
dependencies = [
  # SDK comment
  "gdsfactory[full]~=9.51 ; python_version >= '3.11'", # Keep this comment
  "gdsfactory==10.1.2", # Keep this pin
  "gdsfactory @ file:///wheels/sdk.whl",
  "numpy>=2",
]

[project.optional-dependencies]
dev = ["gdsfactory", "pytest"] # Group comment
modern = ["gdsfactory>=10.0.0rc3,<11"]

[tool.example]
dependencies = ["gdsfactory==9"]
"#;
        std::fs::write(&path, source).unwrap();
        let dry_run = upgrade_sdk(&path, true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
        assert_eq!(
            dry_run,
            [
                "gdsfactory[full]~=9.51 ; python_version >= '3.11' -> gdsfactory[full]>=10.0.0rc2 ; python_version >= '3.11'",
                "gdsfactory -> gdsfactory>=10.0.0rc2",
            ]
        );
        assert_eq!(upgrade_sdk(&path, false).unwrap(), dry_run);
        let expected = source
            .replace("gdsfactory[full]~=9.51", "gdsfactory[full]>=10.0.0rc2")
            .replace("\"gdsfactory\",", "\"gdsfactory>=10.0.0rc2\",");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
        assert!(upgrade_sdk(&path, false).unwrap().is_empty());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
    }

    #[test]
    fn removing_extensions_keeps_adjacent_comments() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        let source = r#"[project]
dependencies = [
  "gdsfactory~=9.51", # SDK inline
  # Extension comment
  "gdsfactoryplus", # Extension inline
  "numpy",
]
[project.optional-dependencies]
legacy = [
  # Last extension comment
  "GDSFACTORYPLUS[full]>=1; sys_platform == 'linux'", # Last inline
]
"#;
        std::fs::write(&path, source).unwrap();
        let dry_run = upgrade_sdk(&path, true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
        assert_eq!(
            dry_run,
            [
                "gdsfactory~=9.51 -> gdsfactory>=10.0.0rc2",
                "remove gdsfactoryplus",
                "remove GDSFACTORYPLUS[full]>=1; sys_platform == 'linux'",
            ]
        );
        assert_eq!(upgrade_sdk(&path, false).unwrap(), dry_run);
        let text = std::fs::read_to_string(&path).unwrap();
        for comment in [
            "# SDK inline",
            "# Extension comment",
            "# Extension inline",
            "# Last extension comment",
            "# Last inline",
        ] {
            assert!(text.contains(comment), "{text}");
        }
        let document: toml_edit::DocumentMut = text.parse().unwrap();
        let dependencies = document["project"]["dependencies"].as_array().unwrap();
        assert_eq!(dependencies.len(), 2);
        assert_eq!(
            dependencies.get(0).unwrap().as_str(),
            Some("gdsfactory>=10.0.0rc2")
        );
        assert!(document["project"]["optional-dependencies"]["legacy"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(upgrade_sdk(&path, false).unwrap().is_empty());
    }

    #[test]
    fn a_modern_project_is_a_byte_for_byte_noop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pyproject.toml");
        let source =
            "[project]\ndependencies = ['gdsfactory>=10.0.0rc3', 'gdsfactory @ file:///sdk.whl']\n";
        std::fs::write(&path, source).unwrap();
        assert!(upgrade_sdk(&path, true).unwrap().is_empty());
        assert!(upgrade_sdk(&path, false).unwrap().is_empty());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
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
        assert_eq!(
            upgrade_sdk(&path, true).unwrap(),
            ["gdsfactory -> gdsfactory>=10.0.0rc2"]
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), source);
    }
}
