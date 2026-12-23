//! A process's code fingerprints: each
//! module file's fingerprint, computed by `gdsf-scan` from its import
//! closure on disk and kept while that closure is current — every file of
//! it unchanged and every directory probed for a missing module unchanged.
//!
//! The state is process-wide, as the Python SDK that uses it declares its
//! factories once per process.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use gdsf_scan::fingerprint::{self, DiskClosure, ScanCache};

/// A module file's fingerprint lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fingerprint {
    /// The module's fingerprint.
    Of(u64),
    /// The file is no module of a project: outside its root, or in a hidden
    /// or ignored directory under it.
    NotAModule,
    /// No `pyproject.toml` roots the file: the caller must say where it is
    /// imported from (the `sys.path` entry its module came from).
    NeedsImportRoot,
}

struct Entry {
    root: PathBuf,
    closure: DiskClosure,
    /// The validation scope generation that last validated this closure, or 0
    /// outside a scope.
    validated_generation: u64,
}

#[derive(Default)]
struct State {
    cache: ScanCache,
    entries: HashMap<PathBuf, Entry>,
}

static STATE: std::sync::Mutex<Option<State>> = std::sync::Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut state = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(state.get_or_insert_with(State::default))
}

/// Opens a validation scope for module fingerprints on this thread (see
/// [`ScanCache::begin_validation_scope`]): closures validated until the
/// matching [`end_validation_scope`] share one check of the disk.
pub fn begin_validation_scope() {
    with_state(|state| state.cache.begin_validation_scope());
}

/// Closes a validation scope opened by [`begin_validation_scope`].
pub fn end_validation_scope() {
    with_state(|state| state.cache.end_validation_scope());
}

/// The fingerprint of the module at `file` (absolute): from the process's
/// cache while its closure is current, else computed against its root — the
/// nearest `pyproject.toml` ([`fingerprint::pyproject_root`]), else
/// `import_root`. Inside a validation scope an entry validated once keeps its
/// fingerprint until the scope ends.
#[must_use]
pub fn module_fingerprint(file: &Path, import_root: Option<&Path>) -> Fingerprint {
    with_state(|state| {
        let scope_generation = state.cache.validation_scope_generation();
        if let Some(entry) = state.entries.get_mut(file) {
            if let Some(generation) = scope_generation {
                if entry.validated_generation == generation {
                    return Fingerprint::Of(entry.closure.fingerprint);
                }
            }
            if entry.closure.is_current(&entry.root) {
                if let Some(generation) = scope_generation {
                    entry.validated_generation = generation;
                }
                return Fingerprint::Of(entry.closure.fingerprint);
            }
        }
        let (root, pyproject) = match fingerprint::pyproject_root(file) {
            Some(root) => (root, true),
            None => match import_root {
                Some(root) => (root.to_owned(), false),
                None => return Fingerprint::NeedsImportRoot,
            },
        };
        if !gdsf_scan::in_project(&root, file) {
            return Fingerprint::NotAModule;
        }
        let relative = file
            .strip_prefix(&root)
            .unwrap_or(file)
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        match fingerprint::disk_closure_cached(&mut state.cache, &root, &relative, pyproject) {
            Some(closure) => {
                let print = closure.fingerprint;
                let validated_generation = state.cache.validation_scope_generation().unwrap_or(0);
                state.entries.insert(
                    file.to_owned(),
                    Entry {
                        root,
                        closure,
                        validated_generation,
                    },
                );
                Fingerprint::Of(print)
            }
            None => Fingerprint::NotAModule,
        }
    })
}

/// The files of `file`'s closure as last fingerprinted, each absolute with
/// the blake2b-64 digest of its bytes, in path order; `None` when it has not
/// been fingerprinted.
#[must_use]
pub fn closure_digests(file: &Path) -> Option<Vec<(PathBuf, u64)>> {
    with_state(|state| {
        let entry = state.entries.get(file)?;
        Some(
            entry
                .closure
                .files
                .iter()
                .map(|closure_file| {
                    let path = entry
                        .root
                        .join(closure_file.path.split('/').collect::<PathBuf>());
                    (path, closure_file.digest)
                })
                .collect(),
        )
    })
}

/// The `pyproject.toml` directory that roots `file`'s fingerprint, if any
/// ([`fingerprint::pyproject_root`]).
#[must_use]
pub fn pyproject_root(file: &Path) -> Option<PathBuf> {
    fingerprint::pyproject_root(file)
}

/// Forgets every fingerprint and cached file, so the next lookup reads the
/// disk again: for an edit that kept a file's size within one tick of its
/// modification time.
pub fn forget() {
    with_state(|state| *state = State::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    // The code cache and its validation scope are process-wide, so these tests
    // must not race each other.
    static STATE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn a_validation_scope_validates_a_module_once_until_it_ends() {
        let _guard = STATE_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let cells = root.join("cells.py");
        begin_validation_scope();
        let Fingerprint::Of(before) = module_fingerprint(&cells, None) else {
            panic!("a module under a pyproject.toml");
        };
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        assert_eq!(
            module_fingerprint(&cells, None),
            Fingerprint::Of(before),
            "a scope keeps the validated closure until it ends"
        );
        end_validation_scope();
        assert_ne!(
            module_fingerprint(&cells, None),
            Fingerprint::Of(before),
            "the next lookup after the scope reads the disk again"
        );
    }

    #[test]
    fn forgetting_inside_a_validation_scope_is_safe() {
        let _guard = STATE_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let cells = root.join("cells.py");
        begin_validation_scope();
        let Fingerprint::Of(before) = module_fingerprint(&cells, None) else {
            panic!("a module under a pyproject.toml");
        };
        forget();
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        assert_ne!(module_fingerprint(&cells, None), Fingerprint::Of(before));
        end_validation_scope();
        assert!(
            matches!(module_fingerprint(&cells, None), Fingerprint::Of(_)),
            "ending a scope after forget is harmless"
        );
    }

    #[test]
    fn a_fingerprint_follows_its_closure_and_its_root() {
        let _guard = STATE_TEST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let cells = root.join("cells.py");
        let Fingerprint::Of(before) = module_fingerprint(&cells, None) else {
            panic!("a module under a pyproject.toml");
        };
        assert_eq!(module_fingerprint(&cells, None), Fingerprint::Of(before));
        let digests = closure_digests(&cells).unwrap();
        assert_eq!(digests.len(), 2, "cells.py and helpers.py: {digests:?}");
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        assert_ne!(module_fingerprint(&cells, None), Fingerprint::Of(before));

        let loose = tempfile::tempdir().unwrap();
        let loose = loose.path().canonicalize().unwrap();
        std::fs::write(loose.join("cells.py"), "").unwrap();
        assert_eq!(
            module_fingerprint(&loose.join("cells.py"), None),
            Fingerprint::NeedsImportRoot
        );
        assert!(matches!(
            module_fingerprint(&loose.join("cells.py"), Some(&loose)),
            Fingerprint::Of(_)
        ));
        std::fs::create_dir(root.join(".venv")).unwrap();
        std::fs::write(root.join(".venv/x.py"), "").unwrap();
        assert_eq!(
            pyproject_root(&root.join(".venv/x.py")),
            None,
            "a file in a hidden directory under the pyproject.toml is no project module"
        );
    }
}
