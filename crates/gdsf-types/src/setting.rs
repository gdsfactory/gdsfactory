//! Values carried by external circuit documents and their extension fields.

use crate::ParamValue;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Plain document data. References in an external document are ordinary maps;
/// the native circuit parameter codec gives those maps their semantic meaning.
/// Converting a native map escapes discriminator keys using that same codec's
/// `kind: map` envelope, preserving literal maps that resemble references.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Setting {
    #[default]
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Sequence(Vec<Setting>),
    Map(BTreeMap<String, Setting>),
}

impl From<&ParamValue> for Setting {
    fn from(value: &ParamValue) -> Self {
        match value {
            ParamValue::None => Self::None,
            ParamValue::Bool(v) => Self::Bool(*v),
            ParamValue::Int(v) => Self::Int(*v),
            ParamValue::Float(v) => Self::Float(*v),
            ParamValue::Str(v) => Self::Str(v.clone()),
            ParamValue::Sequence(v) => Self::Sequence(v.iter().map(Self::from).collect()),
            ParamValue::Map(v) => {
                let entries =
                    Self::Map(v.iter().map(|(k, v)| (k.clone(), Self::from(v))).collect());
                if v.contains_key("kind") {
                    Self::Map(BTreeMap::from([
                        ("kind".into(), Self::Str("map".into())),
                        ("entries".into(), entries),
                    ]))
                } else {
                    entries
                }
            }
            ParamValue::Cell(r) | ParamValue::CrossSection(r) => Self::Map(BTreeMap::from([
                (
                    "kind".into(),
                    Self::Str(
                        if matches!(value, ParamValue::Cell(_)) {
                            "cell"
                        } else {
                            "cross_section"
                        }
                        .into(),
                    ),
                ),
                ("definition".into(), Self::Str(r.definition.clone())),
                (
                    "params".into(),
                    Self::Map(
                        r.params
                            .iter()
                            .map(|(k, v)| (k.to_owned(), Self::from(v)))
                            .collect(),
                    ),
                ),
            ])),
        }
    }
}

impl Setting {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(value) => Some(value),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(value) => Some(*value as f64),
            Self::Float(value) => Some(*value),
            _ => None,
        }
    }
}
