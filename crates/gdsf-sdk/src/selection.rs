//! Replaying a short-name choice never imports a module or runs a factory.

use std::collections::BTreeMap;
use std::sync::Arc;

/// The declarations a host sees in addition to those in the store.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CellScope {
    /// Bare name to qualified names. Shared across calls until registration changes.
    pub live: Arc<BTreeMap<String, Vec<String>>>,
    /// The open project, used to break a tie after the calling module.
    pub root: Option<String>,
}

impl CellScope {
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
        if let Some(names) = self.live.get(name) {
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
        if let Some(package) = self
            .root
            .as_deref()
            .and_then(|root| gdsf_project::package_of(std::path::Path::new(root)))
        {
            if let Some(local) = unique(&|name| name.split('.').next() == Some(package.as_str())) {
                return Ok(local);
            }
        }
        unique(&|name| name.starts_with("gdsfactory.components.")).ok_or(candidates)
    }
}
