//! Factories, revisions and artifacts: the store's model of what a project
//! declares and what its declarations produce.
//!
//! A *factory* is anything declared that produces results from parameters: a
//! cell, cross-section or materializer factory, or a circuit. Each declaration
//! of it is an immutable *revision*, keyed by its code fingerprint (a
//! [`DefinitionMeta`] is a revision's declaration). Each result is an immutable
//! *artifact*: a typed payload with one provenance, whatever the kind.

use std::collections::BTreeMap;

use crate::cross_section::CrossSection;
use crate::definition::{
    content_key, CellKey, CodeHash, ContextId, DefinitionId, DefinitionKind, Params, Provenance,
    Reference,
};
use crate::routing::Materializer;
use crate::schematic::Module;

/// The target includes the requested leaf. A transitive consumer must
/// replay a cell choice from the module which actually wrote the lookup.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum NameBinding {
    /// A cell selected in the given module (empty outside a cell).
    Cell { caller: String, target: String },
    /// A dotted cell can fall back to its leaf only when the exact
    /// declaration is absent.
    QualifiedCell { name: String, present: bool },
    /// A caught failed lookup. Ambiguity exposes the sorted candidates
    /// in the exception; a missing declaration has no candidates.
    UnresolvedCell {
        caller: String,
        name: String,
        candidates: Vec<String>,
    },
    /// A profile declaration, or its bare name on library fallback.
    Profile { target: String },
    /// A PDK lookup: no match falls back to presets, one wins, more are ambiguous.
    ScopedProfile {
        prefix: String,
        name: String,
        candidates: Vec<String>,
    },
}

impl NameBinding {
    fn key(&self) -> CellKey {
        let value = match self {
            Self::Cell { caller, target } => {
                format!("cell-binding:{}:{}{}", caller.len(), caller, target)
            }
            Self::QualifiedCell { name, present } => format!("qualified-cell:{present}:{name}"),
            Self::UnresolvedCell {
                caller,
                name,
                candidates,
            }
            | Self::ScopedProfile {
                prefix: caller,
                name,
                candidates,
            } => {
                use std::fmt::Write;
                let kind = if matches!(self, Self::ScopedProfile { .. }) {
                    "scoped-profile"
                } else {
                    "unresolved-cell"
                };
                let mut value =
                    format!("{kind}:{}:{}{}:{}", caller.len(), caller, name.len(), name);
                for candidate in candidates {
                    write!(&mut value, "{}:{}", candidate.len(), candidate)
                        .expect("writing to a String");
                }
                value
            }
            Self::Profile { target } => format!("profile-binding:{target}"),
        };
        CellKey(crate::definition::fnv1a(value.as_bytes()))
    }
}

/// A factory's row: its name, kind and the most recently registered revision.
/// The `latest` pointer is a browsing hint; validity is decided against a
/// caller's [`Revisions`], never against it.
#[derive(Clone, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub struct FactoryRecord {
    /// The factory's id (`definition_id` of its qualified name).
    pub id: DefinitionId,
    /// The qualified name.
    pub name: String,
    /// What the factory produces.
    pub kind: DefinitionKind,
    /// The fingerprint of the most recently registered revision.
    pub latest: CodeHash,
}

/// The revisions a caller resolves against: the fingerprint of every factory
/// it knows, by factory id.
pub type Revisions = BTreeMap<DefinitionId, CodeHash>;

/// What an artifact holds. A cell's geometry lives in the store's `cells`
/// table under `name$id`, so the payload only says it is a cell.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum Payload {
    /// A cell, stored in `cells` under `name$id`.
    Cell,
    /// A cross-section profile.
    CrossSection(CrossSection),
    /// A routing materializer config.
    Materializer(Materializer),
    /// Opaque versioned analysis data; its owning SDK validates the format.
    Simulation { format: String, bytes: Vec<u8> },
}

/// One external file read by a factory, fingerprinted from the bytes it
/// consumed. Keep the path as requested, including symlinks: replacing a
/// link must be visible at the next lookup.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, serde::Serialize, serde::Deserialize)]
pub struct FileInput {
    /// The path to re-read when checking an artifact.
    pub path: String,
    /// BLAKE2b-64 of the input bytes. A failed read is never a cache hit.
    pub digest: Option<u64>,
}

impl FileInput {
    fn key(&self) -> CellKey {
        let mut bytes = b"gdsf:file\0".to_vec();
        bytes.extend_from_slice(self.path.as_bytes());
        bytes.push(0);
        if let Some(digest) = self.digest {
            bytes.extend_from_slice(&digest.to_le_bytes());
        }
        CellKey(crate::definition::fnv1a(&bytes))
    }
}

/// A factory's result: an immutable payload with its provenance.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Artifact {
    /// The factory that produced it.
    pub factory: DefinitionId,
    /// The fingerprint of the revision that produced it.
    pub revision: CodeHash,
    /// The process it was produced in: an implicit input, so
    /// two contexts' artifacts of one factory do not collide.
    ///
    #[serde(default)]
    pub context: ContextId,
    /// The parameters, resolved against the revision's schema.
    pub params: Params,
    /// The artifacts the factory consumed while producing it, one entry per
    /// use: the cells it placed, the profiles it used, the artifacts passed to
    /// it as parameters.
    pub consumed: Vec<CellKey>,
    /// Every factory revision it depends on, flattened at publish: its own,
    /// plus the inputs of everything it consumed. Sorted, without duplicates.
    pub inputs: Vec<(DefinitionId, CodeHash)>,
    /// Direct and transitive external inputs, sorted and deduplicated.
    pub files: Vec<FileInput>,
    /// Revisions used without a result artifact (an unresolved reference
    /// or a caught failure): part of `inputs` and the id, so results differing
    /// only there do not share one. Sorted.
    pub extra: Vec<(DefinitionId, CodeHash)>,
    /// Short-name decisions made here or by consumed artifacts, sorted and unique.
    pub bindings: Vec<NameBinding>,
    /// What it holds.
    pub payload: Payload,
    /// The circuit the factory recorded, when it recorded one: its
    /// instances and nets, and the definition names to render them. Recomputing
    /// it is part of the rebuild, so it is not a second source of truth, and
    /// [`Artifact::id`] ignores it. `None` for a cross-section, a materializer,
    /// or a cell that placed nothing and connected nothing.
    #[serde(default)]
    pub circuit: Option<RecordedCircuit>,
}

/// A recorded circuit, stored with its artifact so a store read projects it
/// without re-running the factory.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct RecordedCircuit {
    /// The recorded module: its interface, instances and nets, with the
    /// schematic and layout facets.
    pub module: Module,
    /// Each instance's [`DefinitionId`] to its qualified name, which the
    /// in-memory [`Module`] drops but a circuit file needs.
    pub names: BTreeMap<DefinitionId, String>,
    /// The hand-authored circuit a `@cell(derived_from=…)` declares this one
    /// realizes, when it declared one. `None`
    /// for a plain cell, whose circuit derives from the artifact's own
    /// provenance instead.
    #[serde(default)]
    pub derived_from: Option<Reference>,
}

impl Artifact {
    /// The artifact's id: the content address of its provenance.
    #[must_use]
    pub fn id(&self) -> CellKey {
        content_key(
            self.factory,
            self.revision,
            self.context,
            &self.params,
            &self.dependency_keys(),
        )
    }

    fn dependency_keys(&self) -> std::borrow::Cow<'_, [CellKey]> {
        if self.extra.is_empty() && self.bindings.is_empty() && self.files.is_empty() {
            return std::borrow::Cow::Borrowed(&self.consumed);
        }
        let mut keys = self.consumed.clone();
        keys.extend(self.files.iter().map(FileInput::key));
        keys.extend(self.bindings.iter().map(NameBinding::key));
        keys.extend(self.extra.iter().map(|(factory, fingerprint)| {
            content_key(*factory, *fingerprint, ContextId(0), &Params::new(), &[])
        }));
        std::borrow::Cow::Owned(keys)
    }

    /// The call this artifact answers: its factory at its parameters, in its
    /// context.
    #[must_use]
    pub fn call_key(&self) -> CellKey {
        call_key(self.factory, self.context, &self.params)
    }

    /// Whether every input revision it recorded is the one `revisions` names:
    /// a factory `revisions` does not know makes it invalid. Revisions
    /// alone cannot establish the validity of name bindings or external files.
    #[must_use]
    pub fn valid_for(&self, revisions: &Revisions) -> bool {
        self.files.is_empty()
            && self.bindings.is_empty()
            && self
                .inputs
                .iter()
                .all(|(factory, fingerprint)| revisions.get(factory) == Some(fingerprint))
    }

    /// The artifact as the [`Provenance`] of a realization, for the views that
    /// still speak in realizations.
    #[must_use]
    pub fn provenance(&self) -> Provenance {
        Provenance {
            definition: self.factory,
            params: self.params.clone(),
            code_hash: self.revision,
            dependencies: self.dependency_keys().into_owned(),
            context: self.context,
        }
    }
}

/// The key of a call: a factory at canonical parameters, without a revision,
/// so every revision's result for the call is a candidate under it.
#[must_use]
pub fn call_key(factory: DefinitionId, context: ContextId, params: &Params) -> CellKey {
    content_key(factory, CodeHash(0), context, params, &[])
}

/// Flattens an artifact's inputs: its own revision plus everything its
/// consumed artifacts depend on, sorted and without duplicates.
#[must_use]
pub fn flatten_inputs<'a>(
    own: (DefinitionId, CodeHash),
    consumed: impl IntoIterator<Item = &'a [(DefinitionId, CodeHash)]>,
) -> Vec<(DefinitionId, CodeHash)> {
    let mut inputs = vec![own];
    for child in consumed {
        inputs.extend_from_slice(child);
    }
    inputs.sort_unstable_by_key(|(factory, fingerprint)| (factory.0, fingerprint.0));
    inputs.dedup();
    inputs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::ParamValue;

    fn artifact(inputs: Vec<(DefinitionId, CodeHash)>) -> Artifact {
        let mut params = Params::new();
        params.set("length", ParamValue::Float(10.0));
        Artifact {
            factory: DefinitionId(1),
            revision: CodeHash(7),
            context: ContextId(0),
            params,
            consumed: vec![CellKey(3), CellKey(2)],
            inputs,
            files: Vec::new(),
            extra: Vec::new(),
            bindings: Vec::new(),
            payload: Payload::Cell,
            circuit: None,
        }
    }

    #[test]
    fn the_id_is_the_provenance_and_the_call_key_ignores_the_revision() {
        let a = artifact(vec![(DefinitionId(1), CodeHash(7))]);
        let mut b = a.clone();
        b.consumed.reverse();
        assert_eq!(a.id(), b.id(), "consumed order does not move the id");
        let mut c = a.clone();
        c.revision = CodeHash(8);
        assert_ne!(a.id(), c.id());
        assert_eq!(a.call_key(), c.call_key());
        let mut d = a.clone();
        d.extra = vec![(DefinitionId(9), CodeHash(1))];
        assert_ne!(a.id(), d.id(), "an extra input moves the id");
        d.bindings.push(NameBinding::Cell {
            caller: "demo.panel".into(),
            target: "demo.pad".into(),
        });
        let first = d.id();
        assert_eq!(d.provenance().cell_key(), first);
        d.bindings[0] = NameBinding::Profile {
            target: "demo.pad".into(),
        };
        assert_ne!(d.id(), first);
        assert_eq!(a.call_key(), d.call_key());
    }

    #[test]
    fn file_dependencies_move_the_id_but_not_the_call() {
        let mut a = artifact(Vec::new());
        a.files.push(FileInput {
            path: "track.gds".into(),
            digest: Some(2),
        });
        let mut b = a.clone();
        b.files[0].digest = Some(3);
        assert_ne!(a.id(), b.id());
        assert_eq!(a.call_key(), b.call_key());
        assert_eq!(a.id(), a.provenance().cell_key());
        assert!(!a.valid_for(&Revisions::default()));
    }

    #[test]
    fn valid_only_when_every_input_is_the_callers_revision() {
        let a = artifact(vec![
            (DefinitionId(1), CodeHash(7)),
            (DefinitionId(2), CodeHash(5)),
        ]);
        let mut revisions = Revisions::new();
        revisions.insert(DefinitionId(1), CodeHash(7));
        assert!(
            !a.valid_for(&revisions),
            "an unknown factory is not current"
        );
        revisions.insert(DefinitionId(2), CodeHash(5));
        assert!(a.valid_for(&revisions));
        revisions.insert(DefinitionId(2), CodeHash(6));
        assert!(!a.valid_for(&revisions), "a changed child invalidates");
    }

    #[test]
    fn inputs_flatten_sorted_and_deduplicated() {
        let child = [
            (DefinitionId(2), CodeHash(5)),
            (DefinitionId(3), CodeHash(1)),
        ];
        let other = [(DefinitionId(2), CodeHash(5))];
        let inputs = flatten_inputs((DefinitionId(1), CodeHash(7)), [&child[..], &other[..]]);
        assert_eq!(
            inputs,
            vec![
                (DefinitionId(1), CodeHash(7)),
                (DefinitionId(2), CodeHash(5)),
                (DefinitionId(3), CodeHash(1)),
            ]
        );
    }
}
