//! The project's naming conventions, owned in one place.
//!
//! A project file's location *is* its qualified name: `mzi/circuits/mzi.json`
//! is `mzi.circuits.mzi`, `mzi/ring.py` is the module `mzi.ring` — dots for
//! directories, the extension dropped. The rule, its inverse and its
//! validation live here so every caller delegates instead of re-deriving them.
//!

use std::path::{Path, PathBuf};

/// Why a name is not a valid project path.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NameError {
    /// The name is empty.
    #[error("a name must not be empty")]
    Empty,
    /// The name is a filesystem path, not a dotted module path.
    #[error("a name is a dotted module path, not a file path: {0:?}")]
    Path(String),
    /// A segment is empty, `..`, or otherwise reserved.
    #[error("a name segment is empty or reserved: {0:?}")]
    Segment(String),
}

/// Whether a name segment is a portable file name on Windows too. Characters
/// `< > : " / \ | ? *`, control bytes, trailing dots/spaces and reserved
/// device stems (`CON`, `NUL`, `COM1`, ...) cannot be created on Windows, so
/// refusing them everywhere keeps project naming portable.
fn portable_segment(part: &str) -> bool {
    if part.ends_with([' ', '.'])
        || part.chars().any(|ch| {
            ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        })
    {
        return false;
    }
    let device = part.split('.').next().unwrap_or(part).to_ascii_uppercase();
    if matches!(
        device.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return false;
    }
    !(device.len() == 4
        && (device.starts_with("COM") || device.starts_with("LPT"))
        && matches!(device.as_bytes()[3], b'1'..=b'9'))
}

/// The parts of a qualified name: `mzi.circuits.mzi` becomes
/// `["mzi", "circuits", "mzi"]`.
///
/// A separator (`/`, `\`), a leading dot, an empty segment, `..`, or a segment
/// Windows cannot use as a file name is **rejected**, so a name can never escape
/// the project or fail only on Windows — validation is part of the convention,
/// not something each caller remembers.
///
/// # Errors
///
/// [`NameError`] when the name is empty, a path, or has a bad segment.
pub fn module_parts(name: &str) -> Result<Vec<String>, NameError> {
    if name.is_empty() {
        return Err(NameError::Empty);
    }
    if name.starts_with('.') || name.contains(['/', '\\']) {
        return Err(NameError::Path(name.to_owned()));
    }
    let parts: Vec<String> = name.split('.').map(str::to_owned).collect();
    if parts
        .iter()
        .any(|part| part.is_empty() || part == ".." || !portable_segment(part))
    {
        return Err(NameError::Segment(name.to_owned()));
    }
    Ok(parts)
}

/// The file a qualified name lives at: `file_for(root, "mzi.circuits.mzi",
/// "json")` is `<root>/mzi/circuits/mzi.json`.
///
/// # Errors
///
/// [`NameError`] when the name is not a valid module path (see
/// [`module_parts`]).
pub fn file_for(root: &Path, name: &str, extension: &str) -> Result<PathBuf, NameError> {
    let parts = module_parts(name)?;
    let mut path = root.to_path_buf();
    for part in &parts {
        path.push(part);
    }
    path.set_extension(extension);
    Ok(path)
}

/// The qualified name of a file under `root`: its root-relative path with the
/// extension dropped, directories joining with dots
/// (`mzi/circuits/mzi.json` -> `mzi.circuits.mzi`). `None` when `path` is not
/// under `root` or is not valid UTF-8.
///
/// This is the general rule (a `src/` directory is **not** special, matching a
/// circuit file); the Python-module rule is [`module_name`].
#[must_use]
pub fn qualified_name(root: &Path, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(root).ok()?.with_extension("");
    let mut out = String::new();
    for component in relative.components() {
        let part = component.as_os_str().to_str()?;
        if !out.is_empty() {
            out.push('.');
        }
        out.push_str(part);
    }
    (!out.is_empty()).then_some(out)
}

/// The dotted **module** name a Python file would have when imported: a leading
/// `src/` is dropped, and `__init__.py` names the package itself. Nested
/// directories are treated as (namespace) packages, mirroring Python's naming,
/// which is what `@cell` records as `module.qualname`.
#[must_use]
pub fn module_name(root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path);
    let mut components: Vec<String> = relative
        .components()
        .filter_map(|component| component.as_os_str().to_str().map(str::to_owned))
        .collect();
    let Some(file_name) = components.pop() else {
        return String::new();
    };
    if components.first().map(String::as_str) == Some("src") {
        components.remove(0);
    }
    if file_name != "__init__.py" {
        components.push(file_name.trim_end_matches(".py").to_owned());
    }
    components.join(".")
}

/// The leaf of a qualified name: `mzi.components.mmi` -> `mmi`.
#[must_use]
pub fn leaf(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |(_, leaf)| leaf)
}

/// The module of a qualified name: `mzi.components.mmi` ->
/// `mzi.components`; an unqualified name has no module (`""`).
#[must_use]
pub fn module(name: &str) -> &str {
    name.rsplit_once('.').map_or("", |(module, _)| module)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        PathBuf::from("/p")
    }

    #[test]
    fn a_name_maps_to_a_path_and_back() {
        assert_eq!(module_parts("mzi.ring").unwrap(), vec!["mzi", "ring"]);
        assert_eq!(
            file_for(&root(), "mzi.circuits.mzi", "json").unwrap(),
            root().join("mzi/circuits/mzi.json")
        );
        assert_eq!(
            qualified_name(&root(), Path::new("/p/mzi/circuits/mzi.json")).unwrap(),
            "mzi.circuits.mzi"
        );
        // The inverse is not strict across a `src/` layout; the module rule is.
        assert_eq!(
            module_name(&root(), Path::new("/p/src/mzi/ring.py")),
            "mzi.ring"
        );
        assert_eq!(module_name(&root(), Path::new("/p/mzi/__init__.py")), "mzi");
    }

    #[test]
    fn a_name_cannot_escape_the_project() {
        for bad in ["", "..", ".foo", "a..b", "mzi/foo", "mzi\\foo", "a/../b"] {
            assert!(
                module_parts(bad).is_err() && file_for(&root(), bad, "json").is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn a_name_segment_must_be_a_portable_file_name() {
        for bad in [
            "mzi.CON",
            "mzi.nul",
            "mzi.COM1",
            "mzi.bad:name",
            "mzi.bad?name",
            "mzi.<bad>",
            "mzi.trailing ",
        ] {
            assert!(module_parts(bad).is_err(), "{bad:?} must be rejected");
        }
        assert_eq!(
            module_parts("mzi.ring-2.optical").unwrap(),
            vec!["mzi", "ring-2", "optical"]
        );
    }

    #[test]
    fn a_name_splits_into_its_leaf_and_module() {
        assert_eq!(leaf("mzi.components.mmi"), "mmi");
        assert_eq!(module("mzi.components.mmi"), "mzi.components");
        assert_eq!(leaf("mmi"), "mmi");
        assert_eq!(module("mmi"), "");
    }
}
