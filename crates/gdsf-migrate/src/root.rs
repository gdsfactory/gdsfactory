//! Keep the model stack out of the package's **root import**.
//!
//! A gdsfactory9 PDK's `__init__.py` usually imports the modules that register
//! SAX/model metadata providers at import (`_sax_metadata`, `_schematic`, …).
//! Under gdsfactory10 those providers run during `import <package>` and raise (a
//! kfactory wrapper type gdsfactory10 does not have), so the gate can never go green
//! until the metadata registration is off the import path. The model stage owns
//! the registration; stage 0 only prunes the import.
//!
//! The rule is mechanical: a submodule of the package whose source references
//! `metadata_for` — the provider hook — is one that registers at import.
//!

use std::path::Path;

use ruff_python_ast::PySourceType;
use ruff_python_parser::parse_unchecked_source;
use ruff_text_size::Ranged;

use crate::edits::Patch;

/// Whether `name` names a submodule of the package that registers metadata
/// providers when it is imported.
#[must_use]
fn registers_metadata(package_dir: &Path, name: &str) -> bool {
    let path = package_dir.join(format!("{name}.py"));
    std::fs::read_to_string(path).is_ok_and(|text| text.contains("metadata_for"))
}

/// The patches that drop a root `from <package> import <module>` of a
/// metadata-registering submodule. A module that cannot be read is left alone.
#[must_use]
pub fn patches(package_dir: &Path, package: &str, source: &str) -> Vec<Patch> {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut patches = Vec::new();
    for stmt in parsed.suite() {
        let ruff_python_ast::Stmt::ImportFrom(from) = stmt else {
            continue;
        };
        let Some(module) = &from.module else {
            continue;
        };
        if module.as_str() != package || from.level > 0 {
            continue;
        }
        if !from
            .names
            .iter()
            .any(|alias| registers_metadata(package_dir, alias.name.as_str()))
        {
            continue;
        }
        let kept: Vec<String> = from
            .names
            .iter()
            .filter(|alias| !registers_metadata(package_dir, alias.name.as_str()))
            .map(|alias| match &alias.asname {
                Some(asname) => format!("{} as {asname}", alias.name),
                None => alias.name.to_string(),
            })
            .collect();
        let replacement = if kept.is_empty() {
            String::new()
        } else {
            format!("from {package} import {}", kept.join(", "))
        };
        patches.push(Patch {
            step: "prune-root-metadata-import".to_owned(),
            start: from.start().to_usize(),
            end: from.end().to_usize(),
            replacement,
        });
    }
    patches
}

#[cfg(test)]
mod tests {
    use super::patches;
    use crate::edits::apply;

    #[test]
    fn a_metadata_submodule_leaves_the_root_import() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("_sax.py"),
            "import gdsfactory as gf\ngf.kcl.metadata_for('x')(lambda: {})\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("cells.py"), "x = 1\n").unwrap();
        let source = "from pkg import (\n    _sax,\n    cells,\n)\n";
        let patch = patches(dir.path(), "pkg", source);
        assert_eq!(patch.len(), 1);
        assert_eq!(apply(source, &patch), "from pkg import cells\n");
    }

    #[test]
    fn an_ordinary_root_import_is_untouched() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("cells.py"), "x = 1\n").unwrap();
        let source = "from pkg import cells\n";
        assert!(patches(dir.path(), "pkg", source).is_empty());
    }
}
