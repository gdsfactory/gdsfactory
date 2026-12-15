//! `info`: a component's derived metadata.
//!
//! A component carries an [`Info`] map of metadata it derives while it builds
//! — polarization, simulation settings, `test_protocol`, docs — which consumers
//! read back. It is part of the result, so it is stored with the cell and
//! returned on a cache hit.
//!
//! The value model is a canonical, serializable JSON-like value: null, bool,
//! number, string, list and string-keyed map. Maps are ordered (a
//! [`BTreeMap`]), so a value hashes and compares stably, and a cell's content
//! address stays sound. A float is finite and `-0.0` is stored as `0.0`; the
//! Python boundary enforces this (see `InfoValue::canonical_float`).
//!

use std::collections::BTreeMap;

/// A component's `info` metadata: string keys to [`InfoValue`]s.
pub type Info = BTreeMap<String, InfoValue>;

/// One `info` value: a canonical JSON-like value.
#[derive(Clone, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum InfoValue {
    /// `None`.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A finite float; `-0.0` is `0.0`.
    Float(f64),
    /// A string.
    String(String),
    /// A list.
    List(Vec<InfoValue>),
    /// A string-keyed map.
    Map(BTreeMap<String, InfoValue>),
}

impl InfoValue {
    /// A float, canonicalized: `-0.0` becomes `0.0`. `None` for NaN or an
    /// infinity, which the model does not carry.
    #[must_use]
    pub fn canonical_float(value: f64) -> Option<Self> {
        if value.is_finite() {
            Some(InfoValue::Float(if value == 0.0 { 0.0 } else { value }))
        } else {
            None
        }
    }
}

impl From<bool> for InfoValue {
    fn from(value: bool) -> Self {
        InfoValue::Bool(value)
    }
}

impl From<i64> for InfoValue {
    fn from(value: i64) -> Self {
        InfoValue::Int(value)
    }
}

impl From<String> for InfoValue {
    fn from(value: String) -> Self {
        InfoValue::String(value)
    }
}

impl From<&str> for InfoValue {
    fn from(value: &str) -> Self {
        InfoValue::String(value.to_owned())
    }
}
