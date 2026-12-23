//! A file is a namespace. Its structure names are display names, never keys
//! in the combined layout or the store.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use gdsf_types::definition::BUILTIN_IMPORT_CELL;
use gdsf_types::{
    cell_name, Artifact, Cell, CellKey, CodeHash, ContextId, DefinitionKind, DefinitionMeta,
    Element, Library, ParamSpec, ParamType, ParamValue, Params, Payload, Reference,
};

use super::Component;
use crate::{build_identity, placed_names, Build, SdkError, Staged};

/// The decoder's revision, independent of the caller's process.
pub(crate) const REVISION: CodeHash = CodeHash(5);

pub(crate) fn decoder() -> (gdsf_types::DefinitionId, CodeHash) {
    (gdsf_types::definition_id(BUILTIN_IMPORT_CELL), REVISION)
}

#[derive(Debug)]
pub(super) struct ImportedLayout {
    meta: DefinitionMeta,
    cells: Arc<HashMap<String, Cell>>,
    // Internal name -> original name and provenance.
    records: HashMap<String, (String, Artifact)>,
    // Publish children first, just as for nested factory calls.
    order: Vec<String>,
}

impl ImportedLayout {
    fn new(
        library: &Library,
        digest: u64,
        metadata: bool,
    ) -> Result<(Arc<Self>, Vec<String>), SdkError> {
        let meta = DefinitionMeta::new(
            BUILTIN_IMPORT_CELL,
            DefinitionKind::Primitive,
            ["source", "name"]
                .map(|name| ParamSpec {
                    name: name.into(),
                    ty: ParamType::Str,
                    default: None,
                })
                .to_vec(),
            REVISION,
        );
        // Same source bytes, different observable interface and payload.
        let source = if metadata {
            format!("{digest:016x}")
        } else {
            format!("geometry:{digest:016x}")
        };
        let originals = library.cells();
        let mut pending = vec![0; originals.len()];
        let mut parents: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut ready = Vec::new();
        for (i, cell) in originals.iter().enumerate() {
            for name in placed_names(cell) {
                parents.entry(name).or_default().push(i);
                pending[i] += 1;
            }
            if pending[i] == 0 {
                ready.push(i);
            }
        }
        let mut identities: HashMap<&str, (String, CellKey)> = HashMap::new();
        let mut cells = HashMap::new();
        let mut records = HashMap::new();
        let mut order = Vec::new();
        while let Some(i) = ready.pop() {
            let original = &originals[i];
            let mut cell = original.clone();
            gdsf_types::boolean::resolve_import(&mut cell).map_err(SdkError::Polygon)?;
            let mut consumed = BTreeSet::new();
            for element in &mut cell.elements {
                let name = match element {
                    Element::Sref(s) => &mut s.sname,
                    Element::Aref(a) => &mut a.sname,
                    _ => continue,
                };
                let (internal, key) = &identities[name.as_str()];
                consumed.insert(*key);
                name.clone_from(internal);
            }
            let mut params = Params::new();
            params.set("source", ParamValue::Str(source.clone()));
            params.set("name", ParamValue::Str(original.name.clone()));
            let (build_factory, build_revision) = build_identity();
            let mut inputs = vec![(meta.id, meta.code_hash), (build_factory, build_revision)];
            inputs.sort_unstable();
            let artifact = Artifact {
                factory: meta.id,
                revision: meta.code_hash,
                context: ContextId(0),
                params,
                consumed: consumed.into_iter().collect(),
                inputs,
                files: Vec::new(),
                extra: vec![(build_factory, build_revision)],
                bindings: Vec::new(),
                payload: Payload::Cell,
                circuit: None,
            };
            let id = artifact.id();
            cell.name = cell_name(BUILTIN_IMPORT_CELL, id);
            identities.insert(&original.name, (cell.name.clone(), id));
            records.insert(cell.name.clone(), (original.name.clone(), artifact));
            order.push(cell.name.clone());
            cells.insert(cell.name.clone(), cell);
            for parent in parents.remove(original.name.as_str()).unwrap_or_default() {
                pending[parent] -= 1;
                if pending[parent] == 0 {
                    ready.push(parent);
                }
            }
        }
        if order.len() != originals.len() {
            return Err(SdkError::ForeignReference(
                "unresolved imported hierarchy".into(),
            ));
        }
        let names = originals
            .iter()
            .map(|c| identities[c.name.as_str()].0.clone())
            .collect();
        Ok((
            Arc::new(Self {
                meta,
                cells: Arc::new(cells),
                records,
                order,
            }),
            names,
        ))
    }

    fn component(self: &Arc<Self>, internal: &str) -> Component {
        let mut cell = self.cells[internal].clone();
        let original = &self.records[internal].0;
        // A foreign name can itself end in $<hex>. Do not interpret that
        // as a local store identity.
        cell.name.clear();
        let mut component = Component::from_cell(cell);
        component.name.clone_from(original);
        // Unparameterized exports use factory$key. Preserve their familiar
        // display spelling without adopting that (possibly foreign) key.
        component.display =
            gdsf_types::parse_cell_name(original).map(|(factory, _)| factory.to_owned());
        component.resolve_instances(|name| self.cells.get(name).cloned());
        for placed in &mut component.placed {
            let (name, artifact) = &self.records[&placed.child.cell_name];
            placed.child.display_name = Some(name.clone());
            placed.child.reference =
                Some(Reference::new(BUILTIN_IMPORT_CELL, artifact.params.clone()));
        }
        // A factory may return the editable root directly, possibly after
        // flattening it or adding ports. Retain the input in its provenance.
        component.dependencies.push(self.records[internal].1.id().0);
        component.in_memory = self.cells.clone();
        component.imports.push(self.clone());
        // Public readers return an editable root. Only a still-identical
        // value may place the original artifact; edited roots are anonymous.
        component.origin = Some(Arc::new((internal.to_owned(), component.to_cell())));
        component
    }
}

impl Component {
    /// Projects the requested roots from one parse, sharing their file-local
    /// hierarchy. Merely reading a layout does not write to the project.
    ///
    /// # Errors
    /// Returns an error if the hierarchy is not closed and acyclic.
    pub fn from_imported_library(
        library: &Library,
        digest: u64,
        top_only: bool,
        metadata: bool,
    ) -> Result<Vec<Self>, SdkError> {
        let (layout, names) = ImportedLayout::new(library, digest, metadata)?;
        if top_only {
            let top = library.tops().iter().map(|id| id.index()).max_by_key(|&i| {
                let c = &library.cells()[i];
                (c.elements.len(), &c.name)
            });
            return Ok(top
                .into_iter()
                .map(|i| layout.component(&names[i]))
                .collect());
        }
        Ok(names.iter().map(|name| layout.component(name)).collect())
    }

    /// A file reader lists the file's own structure names for top selection.
    /// In a composition, report internal identities, just like a store hit.
    #[must_use]
    pub fn called_name(&self, internal: String) -> String {
        if self.key == 0 && self.origin.is_some() {
            if let Some((name, _)) = self.imported_params(&internal) {
                return name.to_owned();
            }
        }
        internal
    }

    /// Project an imported child, including its descendants, before publish.
    #[must_use]
    pub fn imported_child(&self, internal: &str) -> Option<Self> {
        self.imports
            .iter()
            .find(|source| source.records.contains_key(internal))
            .map(|source| {
                let mut child = source.component(internal);
                if self.key != 0 || self.origin.is_none() {
                    let (name, artifact) = &source.records[internal];
                    child.origin = None;
                    child.name = BUILTIN_IMPORT_CELL.to_owned();
                    child.display = Some(name.clone());
                    child.key = artifact.id().0;
                    child.reference =
                        Some(Reference::new(BUILTIN_IMPORT_CELL, artifact.params.clone()));
                }
                child
            })
    }

    /// Its original structure name and source parameters, if imported.
    #[must_use]
    pub fn imported_params(&self, internal: &str) -> Option<(&str, &Params)> {
        self.imports
            .iter()
            .find_map(|source| source.records.get(internal))
            .map(|(name, artifact)| (name.as_str(), &artifact.params))
    }

    /// The unchanged imported root's internal name and factory reference.
    #[must_use]
    pub fn import_identity(&self) -> Option<(&str, Reference)> {
        let origin = self.origin.as_ref()?;
        if self.key != 0 || self.to_cell() != origin.1 {
            return None;
        }
        let (_, params) = self.imported_params(&origin.0)?;
        Some((
            &origin.0,
            Reference::new(BUILTIN_IMPORT_CELL, params.clone()),
        ))
    }

    /// Stage imports in the same transaction as their first consumer.
    pub fn stage_imports(&self, build: &mut Build) {
        for source in &self.imports {
            for name in &source.order {
                let artifact = &source.records[name].1;
                let id = artifact.id();
                if build.get(id).is_none() {
                    build.push(
                        &source.meta,
                        Staged {
                            id,
                            artifact: artifact.clone(),
                            cell: Some(source.cells[name].clone()),
                        },
                    );
                }
            }
        }
    }
}
