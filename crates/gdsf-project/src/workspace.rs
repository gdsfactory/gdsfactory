//! Workspace project list (`~/.gdsfactory/projects.json`).
//!
//! Tracks unrelated projects a user jumps between in the same host window: each
//! entry holds the project's canonical path, display name, remembered active
//! library, and whether it is pinned.
//!

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One project tracked in `~/.gdsfactory/projects.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceProject {
    /// Absolute project root path.
    pub path: PathBuf,
    /// Display name (from `[project].name` or directory basename).
    pub name: String,
    /// Last active tech-owning library selected in this project, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_active_library: Option<String>,
    /// Whether the user explicitly pinned/added this project to the workspace.
    #[serde(default)]
    pub pinned: bool,
}

/// Contents of `~/.gdsfactory/projects.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceProjects {
    /// Tracked projects, pinned first, each tier in the order the user
    /// arranged; a newly recorded project joins the end of its tier.
    #[serde(default)]
    pub projects: Vec<WorkspaceProject>,
}

impl WorkspaceProjects {
    /// Parses a JSON document; returns empty on blank or malformed input.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        serde_json::from_str(text).unwrap_or_default()
    }

    /// Serializes to pretty JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Loads `~/.gdsfactory/projects.json` (or empty when absent).
    #[must_use]
    pub fn load(path: &Path) -> Self {
        fs::read_to_string(path)
            .map(|text| Self::parse(&text))
            .unwrap_or_default()
    }

    /// Persists to `path`, creating parent directories as needed.
    ///
    /// # Errors
    ///
    /// Returns any filesystem error creating directories or writing the file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_json())
    }

    /// Records a project visit: adds it if absent (at the end of its tier) and
    /// updates its name and active library. A visit does not reorder the
    /// list — the user arranges it ([`Self::move_to`], [`Self::set_pinned`]);
    /// a changed `pinned` moves it to its new tier.
    pub fn record(
        &mut self,
        path: PathBuf,
        name: Option<String>,
        active_library: Option<String>,
        pinned: Option<bool>,
    ) {
        let canonical = dunce::canonicalize(&path).unwrap_or(path);
        let fallback_name = canonical
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("project")
            .to_owned();
        if let Some(entry) = self
            .projects
            .iter_mut()
            .find(|entry| entry.path == canonical)
        {
            if let Some(name) = name.filter(|n| !n.is_empty()) {
                entry.name = name;
            }
            if active_library.is_some() {
                entry.last_active_library = active_library;
            }
            if let Some(pin) = pinned {
                let path = entry.path.clone();
                self.set_pinned(&path, pin);
            }
            return;
        }
        let entry = WorkspaceProject {
            path: canonical,
            name: name.filter(|n| !n.is_empty()).unwrap_or(fallback_name),
            last_active_library: active_library,
            pinned: pinned.unwrap_or(false),
        };
        self.insert_at_tier_end(entry);
    }

    /// Inserts `entry` at the end of its tier (the pinned ones, or the list).
    fn insert_at_tier_end(&mut self, entry: WorkspaceProject) {
        let pos = if entry.pinned {
            self.projects
                .iter()
                .position(|item| !item.pinned)
                .unwrap_or(self.projects.len())
        } else {
            self.projects.len()
        };
        self.projects.insert(pos, entry);
    }

    fn position(&self, path: &Path) -> Option<usize> {
        let canonical = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.projects
            .iter()
            .position(|entry| entry.path == canonical || entry.path == path)
    }

    /// Pins or unpins the project at `path`: a pinned one joins the end of the
    /// pinned projects, an unpinned one the start of the others. Returns
    /// whether it is listed.
    pub fn set_pinned(&mut self, path: &Path, pinned: bool) -> bool {
        let Some(index) = self.position(path) else {
            return false;
        };
        if self.projects[index].pinned == pinned {
            return true;
        }
        let mut entry = self.projects.remove(index);
        entry.pinned = pinned;
        let pos = self
            .projects
            .iter()
            .position(|item| !item.pinned)
            .unwrap_or(self.projects.len());
        self.projects.insert(pos, entry);
        true
    }

    /// Moves the project at `path` to `index` in the list (clamped). It takes
    /// the tier of the project it now sits before — or, at the end, the one
    /// after which it sits — so the pinned ones stay first. Returns whether it
    /// is listed.
    pub fn move_to(&mut self, path: &Path, index: usize) -> bool {
        let Some(from) = self.position(path) else {
            return false;
        };
        let mut entry = self.projects.remove(from);
        let index = index.min(self.projects.len());
        if let Some(next) = self.projects.get(index) {
            entry.pinned = next.pinned;
        } else if let Some(previous) = index.checked_sub(1).and_then(|i| self.projects.get(i)) {
            entry.pinned = previous.pinned;
        }
        self.projects.insert(index, entry);
        true
    }

    /// Updates `last_active_library` for `path`, recording the project if absent.
    pub fn set_active_library(&mut self, path: &Path, library: &str) {
        let canonical = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Some(entry) = self.projects.iter_mut().find(|e| e.path == canonical) {
            entry.last_active_library = Some(library.to_owned());
        } else {
            self.record(
                canonical.clone(),
                crate::project_name(&canonical),
                Some(library.to_owned()),
                None,
            );
        }
    }

    /// Removes a project by path; returns whether an entry was removed.
    pub fn remove(&mut self, path: &Path) -> bool {
        let canonical = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let before = self.projects.len();
        self.projects
            .retain(|entry| entry.path != path && entry.path != canonical);
        self.projects.len() != before
    }

    /// Looks up the remembered active library for `path`.
    #[must_use]
    pub fn remembered_library(&self, path: &Path) -> Option<&str> {
        let canonical = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.projects
            .iter()
            .find(|entry| entry.path == canonical || entry.path == path)
            .and_then(|entry| entry.last_active_library.as_deref())
    }
}

/// Default global path: `~/.gdsfactory/projects.json`.
#[must_use]
pub fn default_projects_path() -> Option<PathBuf> {
    home_dir().map(|home| home.join(".gdsfactory").join("projects.json"))
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(ws: &WorkspaceProjects) -> Vec<(&str, bool)> {
        ws.projects
            .iter()
            .map(|entry| (entry.name.as_str(), entry.pinned))
            .collect()
    }

    fn list() -> WorkspaceProjects {
        let mut ws = WorkspaceProjects::default();
        for name in ["a", "b", "c"] {
            ws.record(
                PathBuf::from(format!("/nowhere/{name}")),
                Some(name.into()),
                None,
                None,
            );
        }
        ws
    }

    #[test]
    fn a_visit_does_not_reorder_the_list() {
        let mut ws = list();
        ws.record(PathBuf::from("/nowhere/c"), None, Some("lib".into()), None);
        assert_eq!(names(&ws), vec![("a", false), ("b", false), ("c", false)]);
        ws.record(PathBuf::from("/nowhere/d"), Some("d".into()), None, None);
        assert_eq!(
            names(&ws).last(),
            Some(&("d", false)),
            "a new one joins the end"
        );
    }

    #[test]
    fn pinning_and_moving_keep_the_pinned_first() {
        let mut ws = list();
        assert!(ws.set_pinned(Path::new("/nowhere/c"), true));
        assert_eq!(names(&ws), vec![("c", true), ("a", false), ("b", false)]);
        // Before a pinned one, it is pinned; at the end, unpinned.
        assert!(ws.move_to(Path::new("/nowhere/b"), 0));
        assert_eq!(names(&ws), vec![("b", true), ("c", true), ("a", false)]);
        assert!(ws.move_to(Path::new("/nowhere/c"), 3));
        assert_eq!(names(&ws), vec![("b", true), ("a", false), ("c", false)]);
        assert!(ws.set_pinned(Path::new("/nowhere/b"), false));
        assert_eq!(names(&ws), vec![("b", false), ("a", false), ("c", false)]);
        assert!(!ws.move_to(Path::new("/nowhere/z"), 0));
    }
}
