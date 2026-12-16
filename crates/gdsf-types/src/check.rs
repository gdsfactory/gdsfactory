//! A stored check result.
//!
//! A check — LVS, DRC or connectivity — is a **rewritable record** in the
//! store, keyed by the artifact it checked, the check kind and an opaque input
//! fingerprint. It is not an artifact (a check is produced after the build,
//! repeatedly, with options, and carries mutable tags) and it is not a file
//! (a result is derived and rebuildable, and the web has no folder). Provenance
//! is the `checked` link: the factory, revision, parameters, inputs, consumed
//! set and recorded circuit are read through the artifact, never copied.
//!

use std::collections::BTreeMap;

use crate::CellKey;

/// Which check produced a record.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CheckKind {
    /// The schematic-free connectivity check.
    Connectivity,
    /// Layout vs. schematic.
    Lvs,
    /// Design rule checking.
    Drc,
}

impl CheckKind {
    /// A stable display name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Connectivity => "connectivity",
            Self::Lvs => "lvs",
            Self::Drc => "drc",
        }
    }

    /// The kind's stable code, as the store keys it.
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            Self::Connectivity => 0,
            Self::Lvs => 1,
            Self::Drc => 2,
        }
    }

    /// A kind from its stable code.
    #[must_use]
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Connectivity),
            1 => Some(Self::Lvs),
            2 => Some(Self::Drc),
            _ => None,
        }
    }
}

/// A check's outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// The design passed.
    Passed,
    /// The design has problems.
    Failed,
    /// The check did not finish.
    Error,
}

impl CheckStatus {
    /// A stable display name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Error => "error",
        }
    }
}

/// An opaque, versioned report: the checker owns `format` and interprets
/// `bytes`.
///
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CheckReport {
    /// The report's format identifier, owned by the checker.
    pub format: String,
    /// The encoded report.
    pub bytes: Vec<u8>,
}

/// A link to an authoritative external result (a remote DRC service's
/// submission).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SubmissionRef {
    /// The submission UUID.
    pub id: String,
    /// The public integer id.
    pub sub_id: i32,
}

/// A stored check result: a rewritable record keyed by the artifact it checked.
///
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CheckRecord {
    /// The artifact the check ran on — the provenance link.
    pub checked: CellKey,
    /// Which check this is.
    pub kind: CheckKind,
    /// An opaque fingerprint of the check's inputs and tool version, compared
    /// for equality only.
    ///
    pub input_hash: [u8; 32],
    /// The outcome.
    pub status: CheckStatus,
    /// The checker's own version string.
    pub tool_version: String,
    /// The problems, in the checker's own format.
    pub report: CheckReport,
    /// Problem index → its tag names (`viewed`, `waived`, …). Mutable.
    pub tags: BTreeMap<u32, Vec<String>>,
    /// The authoritative external result, when there is one (DRC). `None` for a
    /// local check, whose stored report is itself the authority.
    pub remote: Option<SubmissionRef>,
    /// When the record was written, as the caller spells it.
    pub created_at: String,
}
