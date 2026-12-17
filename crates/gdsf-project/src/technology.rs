//! Technology selection is a source query, not a side effect of importing Python.
//! The host supplies a scanned catalog (including in-memory sources). The SDK
//! supplies just the packages reached from the requested module.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use gdsf_scan::{Analysis, Bound};
use serde::{Deserialize, Serialize};

use crate::{with_cache, GENERIC_LIBRARY_ID};

/// Facts needed even for modules without factories (for example a facade).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Module {
    pub package: String,
    pub imports: Vec<String>,
    /// A local declaration names the module itself. A re-export points to
    /// the module supplying TECH, not to the package that imports it.
    pub binding: Option<String>,
}

impl Module {
    pub(crate) fn new(name: &str, path: &Path, analysis: &Analysis) -> Self {
        let package = if path.ends_with("__init__.py") {
            name
        } else {
            name.rsplit_once('.').map_or(name, |(p, _)| p)
        };
        let binding = analysis.technology.as_ref().map(|binding| match binding {
            Bound::Name {
                module,
                name: symbol,
            } if symbol == "TECH" => module.clone(),
            _ => name.to_owned(),
        });
        Self {
            package: package.into(),
            binding,
            imports: analysis.technology_imports.clone(),
        }
    }
}

/// The owner determines the qualified library and store. Only the declaration
/// module is imported to materialize its technology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub owner: String,
    pub declaration: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    pub candidates: Vec<String>,
    pub message: String,
}

impl Conflict {
    fn invalid(message: String) -> Self {
        Self {
            candidates: Vec::new(),
            message,
        }
    }
}

#[derive(Default)]
pub(crate) struct Graph {
    modules: BTreeMap<String, Module>,
    // A declaration is scoped to its immediate package, never hoisted from
    // a child just because that child happens to be the only flavor.
    declarations: BTreeMap<String, BTreeSet<String>>,
}

fn prefixes(name: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(name), |s| s.rsplit_once('.').map(|(p, _)| p))
}

impl Graph {
    pub(crate) fn insert(&mut self, name: String, module: Module) {
        if module.binding.is_some() {
            self.declarations
                .entry(module.package.clone())
                .or_default()
                .insert(name.clone());
        }
        self.modules.insert(name, module);
    }

    pub(crate) fn declarations(&self, package: &str) -> Vec<&str> {
        let Some(names) = self.declarations.get(package) else {
            return Vec::new();
        };
        if let Some(preferred) = names.get(&format!("{package}.tech")) {
            return vec![preferred];
        }
        names.iter().map(String::as_str).collect()
    }

    /// Follow a binding *exactly*. A broken re-export must not fall through
    /// to a different declaration in its package or to generic geometry.
    fn canonical(
        &mut self,
        start: &str,
        load: &mut impl FnMut(&mut Self, &str) -> Result<(), Conflict>,
    ) -> Result<Selection, Conflict> {
        let mut name = start.to_owned();
        let mut seen = BTreeSet::new();
        loop {
            if !seen.insert(name.clone()) {
                return Err(Conflict::invalid(format!(
                    "cyclic TECH re-export from {start} through {name}"
                )));
            }
            if name == "gdsfactory.gpdk" || name == "gdsfactory.gpdk.tech" {
                return Ok(Selection {
                    owner: GENERIC_LIBRARY_ID.into(),
                    declaration: "gdsfactory.gpdk.tech".into(),
                });
            }
            load(self, &name)?;
            let Some(module) = self.modules.get(&name).filter(|m| m.binding.is_some()) else {
                return Err(Conflict::invalid(format!(
                    "{start} re-exports missing {name}.TECH"
                )));
            };
            let target = module.binding.as_ref().unwrap();
            if *target == name {
                return Ok(Selection {
                    owner: module.package.clone(),
                    declaration: name,
                });
            }
            name = target.clone();
        }
    }

    pub(crate) fn resolve(
        &mut self,
        target: &str,
        mut load: impl FnMut(&mut Self, &str) -> Result<(), Conflict>,
    ) -> Result<Option<Selection>, Conflict> {
        let mut queue = VecDeque::from([(target.to_owned(), Vec::<String>::new())]);
        let mut visited = BTreeSet::new();
        let mut matches = BTreeMap::new();
        while let Some((name, mut trace)) = queue.pop_front() {
            let top = name.split('.').next().unwrap_or_default();
            if top == GENERIC_LIBRARY_ID || top.is_empty() {
                continue;
            }
            load(self, &name)?;
            let Some(module) = prefixes(&name)
                .find(|m| self.modules.contains_key(*m) || self.declarations.contains_key(*m))
            else {
                continue;
            };
            if !visited.insert(module.to_owned()) {
                continue;
            }
            trace.push(module.to_owned());
            let package = self.modules.get(module).map_or(module, |m| &m.package);
            let boundary = prefixes(package).find(|p| self.declarations.contains_key(*p));
            if let Some(scope) = boundary {
                let declarations: Vec<_> = self
                    .declarations(scope)
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                for declaration in declarations {
                    let selection = self.canonical(&declaration, &mut load)?;
                    matches
                        .entry(selection.declaration.clone())
                        .or_insert_with(|| (selection, trace.join(" → ")));
                }
            } else if let Some(source) = self.modules.get(module) {
                queue.extend(
                    source
                        .imports
                        .iter()
                        .map(|edge| (edge.clone(), trace.clone())),
                );
            }
        }
        if matches.len() > 1 {
            let candidates = matches
                .values()
                .map(|(s, _)| s.owner.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let paths = matches
                .values()
                .map(|(s, path)| format!("{path} → {}.TECH", s.declaration))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(Conflict { candidates, message: format!("Ambiguous technology for {target}: {paths}. Declare TECH or select a technology explicitly.") });
        }
        Ok(matches.into_values().next().map(|(s, _)| s))
    }
}

/// Read only the requested module and its package boundaries. The caller
/// supplies the import root for a top-level name without importing parents.
pub fn resolve_source(
    target: &str,
    mut root_for: impl FnMut(&str) -> Option<std::path::PathBuf>,
) -> Result<Option<Selection>, Conflict> {
    let mut scanned = BTreeSet::new();
    let mut roots = BTreeMap::new();
    Graph::default().resolve(target, |graph, name| {
        let top = name.split('.').next().unwrap_or_default();
        let Some(root) = roots.entry(top.to_owned()).or_insert_with(|| root_for(top)) else {
            return Ok(());
        };
        let mut path = root.to_path_buf();
        for part in name.split('.') {
            if part.is_empty() || part.contains(['/', '\\']) {
                break;
            }
            path.push(part);
            if !path.is_dir() {
                let file = path.with_extension("py");
                if file.is_file() && scanned.insert(file.clone()) {
                    graph.read(root, &file)?;
                }
                break;
            }
            if !scanned.insert(path.clone()) {
                continue;
            }
            let preferred = path.join("tech.py");
            // No need to parse siblings for competing bindings when tech.py
            // declares TECH. A reached sibling's imports are immaterial here.
            if preferred.is_file() && graph.read(root, &preferred)? {
                if path.join("__init__.py").is_file() {
                    graph.read(root, &path.join("__init__.py"))?;
                }
                continue;
            }
            for item in std::fs::read_dir(&path)
                .map_err(|e| Conflict::invalid(format!("{}: {e}", path.display())))?
            {
                let file = item.map_err(|e| Conflict::invalid(e.to_string()))?.path();
                if file.extension().is_some_and(|s| s == "py")
                    && file != preferred
                    && file.is_file()
                {
                    graph.read(root, &file)?;
                }
            }
        }
        Ok(())
    })
}

impl Graph {
    fn read(&mut self, root: &Path, file: &Path) -> Result<bool, Conflict> {
        let name = gdsf_types::conventions::module_name(root, file);
        let facts = with_cache(|cache| {
            cache
                .analysis(root, file)
                .map(|analysis| Module::new(&name, file, analysis))
        })
        .map_err(|e| Conflict::invalid(format!("{}: {e}", file.display())))?;
        let declared = facts.binding.is_some();
        self.insert(name, facts);
        Ok(declared)
    }
}
