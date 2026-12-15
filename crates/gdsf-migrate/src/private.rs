//! Relocate a private gdsfactory name the package itself defines.
//!
//! gdsfactory 9 exposed some private module-level maps (notably
//! `_cross_section_default_names`) that a PDK imports from
//! `gdsfactory.cross_section`. gdsfactory10 does not carry them, but the package usually
//! defines its own copy (the map it passes to `gf.xsection`). The mechanical fix
//! is to import that copy from the package instead of gdsfactory.
//!
//! The rule only fires when the package really defines the name — a private
//! name with no local home is left for stage 1.

use std::path::Path;

use ruff_python_ast::{PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;
use ruff_text_size::Ranged;

use crate::edits::Patch;

/// The dotted module of `path` under `package` (`intel/tech.py` →
/// `intel.tech`), given `package_dir` is the package directory.
#[must_use]
fn module_of(package_dir: &Path, package: &str, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(package_dir).ok()?;
    let mut parts: Vec<String> = relative
        .parent()
        .into_iter()
        .flat_map(|dir| dir.components())
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    // An `__init__.py` defines its names on the package itself.
    if relative.file_name().and_then(std::ffi::OsStr::to_str) != Some("__init__.py") {
        parts.push(relative.file_stem()?.to_string_lossy().into_owned());
    }
    if parts.is_empty()
        && relative.file_name().and_then(std::ffi::OsStr::to_str) == Some("__init__.py")
    {
        return Some(package.to_owned());
    }
    parts.insert(0, package.to_owned());
    Some(parts.join("."))
}

/// Whether a top-level statement assigns `name`.
fn assigns(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Assign(assign) => assign.targets.iter().any(|target| {
            matches!(target, ruff_python_ast::Expr::Name(expr) if expr.id.as_str() == name)
        }),
        Stmt::AnnAssign(assign) => {
            matches!(&*assign.target, ruff_python_ast::Expr::Name(expr) if expr.id.as_str() == name)
        }
        _ => false,
    }
}

/// The module of the package that defines `name` at module level, if any.
#[must_use]
fn home_module(package_dir: &Path, package: &str, name: &str) -> Option<String> {
    for entry in walkdir::WalkDir::new(package_dir).into_iter().flatten() {
        let path = entry.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("py") {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        let parsed = parse_unchecked_source(&source, PySourceType::Python);
        if parsed.suite().iter().any(|stmt| assigns(stmt, name)) {
            return module_of(package_dir, package, path);
        }
    }
    None
}

/// The patches that move a private gdsfactory import to the package's own home.
#[must_use]
pub fn relocate(package_dir: &Path, package: &str, source: &str) -> Vec<Patch> {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut patches = Vec::new();
    for stmt in parsed.suite() {
        let Stmt::ImportFrom(from) = stmt else {
            continue;
        };
        let Some(module) = &from.module else {
            continue;
        };
        if from.level > 0 || !module.to_string().starts_with("gdsfactory") {
            continue;
        }
        let mut kept: Vec<String> = Vec::new();
        let mut moved: Vec<(String, String)> = Vec::new();
        for alias in &from.names {
            let name = alias.name.as_str();
            if name.starts_with('_') {
                if let Some(home) = home_module(package_dir, package, name) {
                    moved.push((home, name.to_owned()));
                    continue;
                }
            }
            kept.push(match &alias.asname {
                Some(asname) => format!("{} as {asname}", alias.name),
                None => alias.name.to_string(),
            });
        }
        if moved.is_empty() {
            continue;
        }
        let mut replacement = if kept.is_empty() {
            String::new()
        } else {
            format!("from {module} import {}", kept.join(", "))
        };
        for (home, name) in moved {
            if !replacement.is_empty() {
                replacement.push('\n');
            }
            replacement.push_str(&format!("from {home} import {name}"));
        }
        patches.push(Patch {
            step: "relocate-private-gdsfactory-name".to_owned(),
            start: from.start().to_usize(),
            end: from.end().to_usize(),
            replacement,
        });
    }
    patches
}

#[cfg(test)]
mod tests {
    use super::relocate;
    use crate::edits::apply;

    #[test]
    fn a_private_name_with_a_local_home_moves() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tech.py"), "_map: dict = {}\n").unwrap();
        let source =
            "from gdsfactory.cross_section import (\n    _map,\n    get_cross_sections,\n)\n";
        let patch = relocate(dir.path(), "pkg", source);
        assert_eq!(patch.len(), 1);
        assert_eq!(
            apply(source, &patch),
            "from gdsfactory.cross_section import get_cross_sections\nfrom pkg.tech import _map\n"
        );
    }

    #[test]
    fn a_private_name_with_no_local_home_is_left() {
        let dir = tempfile::tempdir().unwrap();
        let source = "from gdsfactory.cross_section import _map\n";
        assert!(relocate(dir.path(), "pkg", source).is_empty());
    }
}
