//! Replaying a short-name choice never imports a module or runs a factory.

use gdsf_types::FactoryKind;
use std::collections::BTreeMap;
use std::sync::Arc;

/// A host's factory names grouped by leaf; no interpreter objects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveNames {
    /// Cells by short name.
    pub cells: BTreeMap<String, Vec<String>>,
    /// Cross-sections by short name.
    pub profiles: BTreeMap<String, Vec<String>>,
    /// Routing materializers by leaf.
    pub materializers: BTreeMap<String, Vec<String>>,
    /// Live models by leaf, with their engine.
    pub models: BTreeMap<String, Vec<(String, String)>>,
}

/// The declarations a host sees in addition to those in the store.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoryScope {
    /// Bare name to qualified names. Shared across calls until registration changes.
    pub live: Arc<LiveNames>,
    /// The namespace entered by the outermost factory or explicit build.
    pub origin: String,
    /// The open project, used to break a tie after the build origin.
    pub root: Option<String>,
}

// Publication must not change the choice: a factory can be both live and stored.
fn candidates(mut stored: Vec<String>, live: Option<&Vec<String>>) -> Vec<String> {
    if let Some(names) = live {
        stored.extend_from_slice(names);
    }
    stored.sort();
    stored.dedup();
    stored
}

impl FactoryScope {
    /// All matches within an explicit PDK package. Unlike caller proximity,
    /// a PDK prefix is a hard boundary. The exact list matters on ambiguity:
    /// a caller can catch the error and inspect the names.
    #[must_use]
    pub fn scoped_profiles(&self, name: &str, prefix: &str, stored: Vec<String>) -> Vec<String> {
        let mut matches = candidates(stored, self.live.profiles.get(name));
        matches.retain(|qualified| {
            qualified
                .strip_prefix(prefix)
                .is_some_and(|suffix| suffix.starts_with('.'))
        });
        matches
    }

    fn package(&self) -> Option<String> {
        let root = std::path::Path::new(self.root.as_deref()?);
        gdsf_project::package_of(root).or_else(|| {
            // A single-module project need not have a package directory.
            let name = gdsf_project::project_name(root)?.replace('-', "_");
            root.join(format!("{name}.py")).is_file().then_some(name)
        })
    }

    /// The same selection for first use and cache replay. Return just the
    /// winner, or all candidates if the choice is ambiguous. A new *losing*
    /// declaration must not invalidate a successful lookup.
    #[must_use]
    pub fn select(&self, kind: &FactoryKind, name: &str, mut stored: Vec<String>) -> Vec<String> {
        let live = match kind {
            FactoryKind::Cell => self.live.cells.get(name),
            FactoryKind::Profile => self.live.profiles.get(name),
            FactoryKind::Materializer => self.live.materializers.get(name),
            FactoryKind::Model(engine) => {
                if let Some(models) = self.live.models.get(name) {
                    stored.extend(
                        models
                            .iter()
                            .filter(|(_, e)| engine.as_ref().is_none_or(|wanted| wanted == e))
                            .map(|(name, _)| name.clone()),
                    );
                }
                None
            }
        };
        let candidates = candidates(stored, live);
        if candidates.len() < 2 {
            return candidates;
        }
        let common = |candidate: &str| {
            self.origin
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
            return candidates
                .into_iter()
                .filter(|candidate| common(candidate) == best)
                .collect();
        }
        if let Some(package) = self.package() {
            if let Some(local) = unique(&|name| name.split('.').next() == Some(package.as_str())) {
                return vec![local];
            }
        }
        unique(&|name| name.starts_with("gdsfactory.")).map_or(candidates, |sdk| vec![sdk])
    }
}
