//! Identity-preserving assignment of real ports to bundled symbol anchors.
use crate::SymbolLibrary;
use std::collections::BTreeMap;

/// A port's physical domain: what kind of signal it
/// carries. A cross-section declares one and its ports inherit it; a port may
/// override it. `Unspecified` connects to anything.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum PortDomain {
    Optical,
    Electrical,
    #[default]
    Unspecified,
}

impl PortDomain {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "optical" => Some(Self::Optical),
            "electrical" => Some(Self::Electrical),
            "unspecified" => Some(Self::Unspecified),
            _ => None,
        }
    }

    /// The domain a gdsfactory `port_type` string implies, or `None` for an
    /// unrecognized custom label.
    #[must_use]
    pub fn from_port_type(value: &str) -> Option<Self> {
        match value {
            "optical" | "edge_coupler" => Some(Self::Optical),
            "electrical" => Some(Self::Electrical),
            "unspecified" | "placement" => Some(Self::Unspecified),
            _ if value.starts_with("vertical") => Some(Self::Optical),
            _ => None,
        }
    }

    /// The domain's byte tag in the content address.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Unspecified => 0,
            Self::Optical => 1,
            Self::Electrical => 2,
        }
    }

    /// The domain a [`tag`](Self::tag) names.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Unspecified),
            1 => Some(Self::Optical),
            2 => Some(Self::Electrical),
            _ => None,
        }
    }

    /// Whether ports of the two domains may connect: equal domains, or either
    /// one unspecified.
    #[must_use]
    pub fn compatible(self, other: Self) -> bool {
        self == other || self == Self::Unspecified || other == Self::Unspecified
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Optical => "optical",
            Self::Electrical => "electrical",
            Self::Unspecified => "unspecified",
        }
    }

    /// Conventional names are editable hints, never physical-domain assertions.
    pub fn suggested(name: &str) -> Self {
        let numbered = |prefix| {
            name.strip_prefix(prefix).is_some_and(|suffix| {
                !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
            })
        };
        if numbered('o') {
            Self::Optical
        } else if numbered('e') {
            Self::Electrical
        } else {
            Self::Unspecified
        }
    }
}

/// Domain labels live in the bundled SVG, with optional per-anchor overrides.
pub fn preset_domains(name: &str) -> BTreeMap<String, PortDomain> {
    let Some(source) = SymbolLibrary::embedded().source(name) else {
        return BTreeMap::new();
    };
    svg_domains(source)
}

/// Per-port domain hints from SVG root defaults and individual overrides.
#[must_use]
pub fn svg_domains(source: &str) -> BTreeMap<String, PortDomain> {
    let Ok(document) = roxmltree::Document::parse(source) else {
        return BTreeMap::new();
    };
    let default = document
        .root_element()
        .attribute("data-port-domain")
        .and_then(PortDomain::parse)
        .unwrap_or_default();
    document
        .descendants()
        .filter_map(|node| {
            if !node
                .attribute("class")
                .is_some_and(|v| v.split_whitespace().any(|v| v == "port"))
            {
                return None;
            }
            let name = node.attribute("data-name")?;
            Some((
                name.to_owned(),
                node.attribute("data-domain")
                    .and_then(PortDomain::parse)
                    .unwrap_or(default),
            ))
        })
        .collect()
}
