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

/// The namespace of a symbolic lookup. Models live in the host and may
/// additionally be restricted to a particular simulation engine.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum FactoryKind {
    /// A layout primitive.
    Cell,
    /// A declared cross-section.
    Profile,
    /// A routing implementation.
    Materializer,
    /// A model, optionally for just one engine.
    Model(Option<String>),
}

/// Replay a choice in the *current* build. An empty list means absence, one
/// match is the winner, and multiple matches record a caught ambiguity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum NameBinding {
    /// An unqualified name resolved in the inherited build namespace.
    Factory {
        kind: FactoryKind,
        name: String,
        candidates: Vec<String>,
    },
    /// A dotted cell can fall back to its leaf only when the exact
    /// declaration is absent.
    QualifiedCell { name: String, present: bool },
    /// An explicitly scoped PDK, independent of the surrounding build.
    ScopedProfile {
        prefix: String,
        name: String,
        candidates: Vec<String>,
    },
}

impl NameBinding {
    fn key(&self) -> CellKey {
        // Tagged variants, escaped strings and ordered lists: no delimiter
        // collisions between kinds, engine names or candidate boundaries.
        let bytes = serde_json::to_vec(self).expect("a name binding contains only strings");
        CellKey(crate::definition::fnv1a(&bytes))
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

/// The validity inputs of an artifact, readable without decoding its payload or
/// circuit: what the resolver checks against the current revisions and files.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ArtifactDeps {
    /// Every factory revision it depends on, flattened at publish.
    pub inputs: Vec<(DefinitionId, CodeHash)>,
    /// Direct and transitive external inputs, sorted and deduplicated.
    pub files: Vec<FileInput>,
    /// Short-name decisions made here or by consumed artifacts, sorted and unique.
    pub bindings: Vec<NameBinding>,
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

/// The artifact fields that precede its `circuit` in the postcard encoding.
/// Kept in field order so a prefix decode stops before the circuit payload.
#[derive(serde::Deserialize)]
struct ArtifactHead {
    factory: DefinitionId,
    revision: CodeHash,
    context: ContextId,
    params: Params,
    consumed: Vec<CellKey>,
    inputs: Vec<(DefinitionId, CodeHash)>,
    files: Vec<FileInput>,
    extra: Vec<(DefinitionId, CodeHash)>,
    bindings: Vec<NameBinding>,
    payload: Payload,
}

/// The leading fields of an encoded artifact, through its parameters.
#[derive(serde::Deserialize)]
struct ArtifactIdentity {
    factory: DefinitionId,
    _revision: CodeHash,
    _context: ContextId,
    params: Params,
}

impl Artifact {
    /// Decodes an encoded artifact up to its recorded circuit, returning the
    /// artifact with `circuit: None` and the undecoded circuit bytes.
    ///
    /// # Errors
    ///
    /// Returns the decoder message when the prefix is not a valid artifact.
    pub fn decode_without_circuit(bytes: &[u8]) -> Result<(Self, &[u8]), String> {
        let (head, tail) =
            postcard::take_from_bytes::<ArtifactHead>(bytes).map_err(|error| error.to_string())?;
        Ok((
            Artifact {
                factory: head.factory,
                revision: head.revision,
                context: head.context,
                params: head.params,
                consumed: head.consumed,
                inputs: head.inputs,
                files: head.files,
                extra: head.extra,
                bindings: head.bindings,
                payload: head.payload,
                circuit: None,
            },
            tail,
        ))
    }

    /// The factory and parameters of an encoded artifact, without decoding the
    /// remaining fields.
    ///
    /// # Errors
    ///
    /// Returns the decoder message when the prefix is not a valid artifact.
    pub fn decode_identity(bytes: &[u8]) -> Result<(DefinitionId, Params), String> {
        let (identity, _) = postcard::take_from_bytes::<ArtifactIdentity>(bytes)
            .map_err(|error| error.to_string())?;
        Ok((identity.factory, identity.params))
    }

    /// Decodes the circuit field left by [`Artifact::decode_without_circuit`].
    ///
    /// # Errors
    ///
    /// Returns the decoder message when the bytes are not a recorded circuit.
    pub fn decode_circuit(bytes: &[u8]) -> Result<Option<RecordedCircuit>, String> {
        postcard::from_bytes::<Option<RecordedCircuit>>(bytes).map_err(|error| error.to_string())
    }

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
    use quickcheck_macros::quickcheck;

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
        d.bindings.push(NameBinding::Factory {
            kind: FactoryKind::Cell,
            name: "pad".into(),
            candidates: vec!["demo.pad".into()],
        });
        let first = d.id();
        assert_eq!(d.provenance().cell_key(), first);
        d.bindings[0] = NameBinding::Factory {
            kind: FactoryKind::Profile,
            name: "pad".into(),
            candidates: vec!["demo.pad".into()],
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
    #[test]
    fn an_artifact_decodes_without_its_recorded_circuit() {
        let mut a = artifact(vec![(DefinitionId(1), CodeHash(7))]);
        a.circuit = Some(RecordedCircuit {
            module: Module {
                name: "demo.pad".into(),
                ..Module::default()
            },
            names: BTreeMap::from([(DefinitionId(2), "demo.strip".into())]),
            derived_from: None,
        });
        let encoded = postcard::to_allocvec(&a).unwrap();
        let (head, tail) = Artifact::decode_without_circuit(&encoded).unwrap();
        let mut expected = a.clone();
        expected.circuit = None;
        assert_eq!(head, expected);
        assert_eq!(
            Artifact::decode_identity(&encoded).unwrap(),
            (a.factory, a.params.clone())
        );
        assert_eq!(Artifact::decode_circuit(tail).unwrap(), a.circuit);
        assert!(
            Artifact::decode_identity(tail).is_err(),
            "only the full artifact starts with the identity fields"
        );

        let mut plain = artifact(Vec::new());
        plain.circuit = None;
        let encoded = postcard::to_allocvec(&plain).unwrap();
        let (head, tail) = Artifact::decode_without_circuit(&encoded).unwrap();
        assert_eq!(head, plain);
        assert_eq!(Artifact::decode_circuit(tail).unwrap(), None);
    }

    fn bounded(text: String) -> String {
        text.chars().take(24).collect()
    }

    /// The identity and head prefix decodes both match the full postcard
    /// artifact, and the tail restores the circuit field.
    #[quickcheck]
    fn qc_artifact_head_identity_and_circuit_round_trip(
        meta: (u64, u64, u64, String, i64, i16, Vec<u64>, Vec<(u64, u64)>),
        rest: (
            Vec<(String, Option<u64>)>,
            Vec<(u64, u64)>,
            Vec<String>,
            bool,
            Option<String>,
            Vec<(u64, String)>,
            Option<String>,
        ),
    ) -> bool {
        let (
            factory,
            revision,
            context,
            param_key,
            param_int,
            param_float_quarters,
            consumed,
            inputs,
        ) = meta;
        let (files, extra, bindings, payload_extra, circuit_name, circuit_names, derived_from) =
            rest;
        let mut params = Params::new();
        let key = bounded(param_key);
        if !key.is_empty() {
            params.set(
                key,
                ParamValue::Sequence(vec![
                    ParamValue::Int(param_int),
                    ParamValue::Float(f64::from(param_float_quarters) / 4.0),
                    ParamValue::Str(bounded(format!("v{}", param_int))),
                ]),
            );
        }
        let artifact = Artifact {
            factory: DefinitionId(factory),
            revision: CodeHash(revision),
            context: ContextId(context),
            params,
            consumed: consumed.into_iter().take(4).map(CellKey).collect(),
            inputs: inputs
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            files: files
                .into_iter()
                .take(4)
                .map(|(path, digest)| FileInput {
                    path: bounded(path),
                    digest,
                })
                .collect(),
            extra: extra
                .into_iter()
                .take(4)
                .map(|(f, h)| (DefinitionId(f), CodeHash(h)))
                .collect(),
            bindings: bindings
                .into_iter()
                .take(4)
                .enumerate()
                .map(|(index, name)| NameBinding::QualifiedCell {
                    name: bounded(name),
                    present: index % 2 == 0,
                })
                .collect(),
            payload: if payload_extra {
                Payload::Simulation {
                    format: "demo.v1".to_owned(),
                    bytes: vec![u8::try_from(factory % 256).unwrap(); 4],
                }
            } else {
                Payload::Cell
            },
            circuit: circuit_name.map(|name| RecordedCircuit {
                module: Module {
                    name: bounded(name),
                    ..Module::default()
                },
                names: circuit_names
                    .into_iter()
                    .take(3)
                    .map(|(id, name)| (DefinitionId(id), bounded(name)))
                    .collect(),
                derived_from: derived_from.map(|name| Reference::new(bounded(name), Params::new())),
            }),
        };
        let encoded = postcard::to_allocvec(&artifact).unwrap();
        let Ok((head, tail)) = Artifact::decode_without_circuit(&encoded) else {
            return false;
        };
        let Ok((identity_factory, identity_params)) = Artifact::decode_identity(&encoded) else {
            return false;
        };
        let mut expected = artifact.clone();
        expected.circuit = None;
        let Ok(circuit) = Artifact::decode_circuit(tail) else {
            return false;
        };
        let Ok(back) = postcard::from_bytes::<Artifact>(&encoded) else {
            return false;
        };
        head == expected
            && identity_factory == artifact.factory
            && identity_params == artifact.params
            && circuit == artifact.circuit
            && back == artifact
    }
}
