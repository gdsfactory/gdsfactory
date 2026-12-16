//! Replaying a short-name choice never imports a module or runs a factory.

use std::collections::BTreeMap;
use std::sync::Arc;

/// A host's factory names grouped by leaf; no interpreter objects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveNames {
    /// Cells by short name.
    pub cells: BTreeMap<String, Vec<String>>,
    /// Cross-sections by short name.
    pub profiles: BTreeMap<String, Vec<String>>,
}

/// The declarations a host sees in addition to those in the store.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoryScope {
    /// Bare name to qualified names. Shared across calls until registration changes.
    pub live: Arc<LiveNames>,
    /// The open project, used to break a tie after the calling module.
    pub root: Option<String>,
}

impl FactoryScope {
    /// Resolve a bare profile as the Python declaration view does. Leave
    /// an absent name bare so the preset lookup remains a fallback.
    #[must_use]
    pub fn select_profile(&self, name: &str, mut candidates: Vec<String>) -> String {
        if let Some(names) = self.live.profiles.get(name) {
            candidates.extend_from_slice(names);
        }
        candidates.sort();
        candidates.dedup();
        if candidates.len() > 1 {
            if let Some(package) = self.package() {
                let mut preferred = candidates
                    .iter()
                    .filter(|v| v.split('.').next() == Some(package.as_str()));
                if let Some(first) = preferred.next() {
                    if preferred.next().is_none() {
                        return first.clone();
                    }
                }
            }
        }
        candidates
            .into_iter()
            .next()
            .unwrap_or_else(|| name.to_owned())
    }

    fn package(&self) -> Option<String> {
        self.root
            .as_deref()
            .and_then(|root| gdsf_project::package_of(std::path::Path::new(root)))
    }

    /// Choose between stored and live declarations. Returns the sorted
    /// candidates on ambiguity or absence.
    ///
    /// # Errors
    /// No unique selection can be made.
    pub fn select(
        &self,
        name: &str,
        caller: &str,
        mut candidates: Vec<String>,
    ) -> Result<String, Vec<String>> {
        if let Some(names) = self.live.cells.get(name) {
            candidates.extend_from_slice(names);
        }
        if candidates.is_empty() {
            return Err(candidates);
        }
        candidates.sort();
        candidates.dedup();
        if let [only] = candidates.as_slice() {
            return Ok(only.clone());
        }
        let common = |candidate: &str| {
            caller
                .split('.')
                .zip(candidate.split('.'))
                .take_while(|(a, b)| a == b)
                .count()
        };
        let best = candidates
            .iter()
            .map(|candidate| common(candidate))
            .max()
            .unwrap_or_default();
        let unique = |matches: &dyn Fn(&str) -> bool| {
            let mut found = candidates.iter().filter(|name| matches(name));
            let first = found.next()?;
            found.next().is_none().then(|| first.clone())
        };
        if best > 0 {
            if let Some(closest) = unique(&|candidate| common(candidate) == best) {
                return Ok(closest);
            }
        }
        if let Some(package) = self.package() {
            if let Some(local) = unique(&|name| name.split('.').next() == Some(package.as_str())) {
                return Ok(local);
            }
        }
        unique(&|name| name.starts_with("gdsfactory.components.")).ok_or(candidates)
    }
}
