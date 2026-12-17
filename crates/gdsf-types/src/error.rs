//! Ingest errors.

use gdsii::parser::ParseError;

/// Errors that can occur while turning GDSII bytes into a [`crate::Library`].
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("cell {0:?}, port {1}: invalid or missing physical profile or port metadata")]
    InvalidPort(String, u32),
    #[error("cell {0:?}: malformed port metadata")]
    InvalidPortMetadata(String),
    /// The underlying record parser failed.
    #[error(transparent)]
    Parse(#[from] ParseError),
    /// Two structures share a name.
    #[error("cell {0:?} is defined more than once")]
    DuplicateCell(String),
    /// A reference names a structure that does not exist.
    #[error("structure reference {0:?} is not defined in the library")]
    UnknownReference(String),
    /// Structure references form a cycle, which GDSII forbids.
    #[error("cyclic structure reference involving cell {0:?}")]
    Cycle(String),
}
