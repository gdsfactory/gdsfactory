//! Stream a layout to KLayout's **Klive** viewer.
//!
//! Klive is a small TCP service KLayout runs on `127.0.0.1:8082`. A JSON line
//! `{"gds": "<path>", "keep_position": true}` makes KLayout open that GDS file,
//! or reload it when the same path is already shown, leaving the view where it
//! is. Optional `lyrdb`, `l2n` and `technology` keys open a report database,
//! a netlist database, or pick a KLayout technology alongside it
//! ([`klayout_sync_with`]). gdsfactory10 speaks that protocol directly: no KLayout dependency, only a
//! socket and the GDS writer the SDK already has
//! ([`gdsf_types::to_gds`]).
//!
//! The service only exists on a desktop, so the module is **native-only**; on
//! the web [`klayout_sync`] and [`klayout_sync_bytes`] refuse with
//! [`KlayoutSyncError::Unsupported`] rather than a bare connection failure.
//!

use std::path::{Path, PathBuf};

/// The address KLayout's Klive plugin listens on.
pub const KLIVE_ADDR: &str = "127.0.0.1:8082";

/// A failure syncing a layout to KLayout.
#[derive(Debug, thiserror::Error)]
pub enum KlayoutSyncError {
    /// The layout path was not valid UTF-8, so it cannot be sent as JSON.
    #[error("the layout path is not valid UTF-8: {0:?}")]
    Path(PathBuf),
    /// Writing the staged GDS file failed.
    #[error("could not stage the layout for KLayout: {0}")]
    Stage(#[from] std::io::Error),
    /// No Klive listener answered.
    #[error(
        "could not reach KLayout on {KLIVE_ADDR} (is KLayout running with the Klive plugin?): {0}"
    )]
    Connect(#[source] std::io::Error),
    /// The message could not be sent.
    #[error("could not send the layout to KLayout: {0}")]
    Send(#[source] std::io::Error),
    /// KLayout sync needs a desktop; the browser has no TCP socket.
    #[error("syncing to KLayout needs a native host (the browser has no socket)")]
    Unsupported,
}

/// Sends `gds` to KLayout's Klive listener, opening or reloading the file.
///
/// `keep_position` keeps KLayout's current view when the file is already open.
///
/// # Errors
///
/// Returns [`KlayoutSyncError::Connect`] when no listener answers,
/// [`KlayoutSyncError::Send`] when the message cannot be written, or
/// [`KlayoutSyncError::Unsupported`] on the web.
#[cfg(not(target_family = "wasm"))]
pub fn klayout_sync(gds: &Path, keep_position: bool) -> Result<(), KlayoutSyncError> {
    klayout_sync_with(gds, keep_position, serde_json::Map::new())
}

/// Sends `gds` to KLayout's Klive listener with further Klive keys.
///
/// `extra` carries the optional keys of the Klive message, as kfactory's
/// `show` sends them: `"lyrdb"` (a report database file), `"l2n"` (a netlist
/// database file) and `"technology"` (a KLayout technology name). They are
/// added after `gds`/`keep_position`, which they cannot override.
///
/// # Errors
///
/// As [`klayout_sync`].
#[cfg(not(target_family = "wasm"))]
pub fn klayout_sync_with(
    gds: &Path,
    keep_position: bool,
    extra: serde_json::Map<String, serde_json::Value>,
) -> Result<(), KlayoutSyncError> {
    use std::io::Write as _;
    use std::net::TcpStream;

    let absolute = dunce::canonicalize(gds).unwrap_or_else(|_| gds.to_path_buf());
    let Some(gds) = absolute.to_str() else {
        return Err(KlayoutSyncError::Path(absolute));
    };
    let mut message = extra;
    message.insert("gds".to_owned(), serde_json::Value::from(gds));
    message.insert(
        "keep_position".to_owned(),
        serde_json::Value::from(keep_position),
    );
    let message = serde_json::Value::Object(message);
    let mut line = serde_json::to_string(&message).expect("a JSON object serializes");
    line.push('\n');

    let mut stream = TcpStream::connect(KLIVE_ADDR).map_err(KlayoutSyncError::Connect)?;
    stream
        .write_all(line.as_bytes())
        .map_err(KlayoutSyncError::Send)?;
    Ok(())
}

/// The web has no TCP socket; say so rather than failing obscurely.
///
/// # Errors
///
/// Always [`KlayoutSyncError::Unsupported`].
#[cfg(target_family = "wasm")]
pub fn klayout_sync(_gds: &Path, _keep_position: bool) -> Result<(), KlayoutSyncError> {
    Err(KlayoutSyncError::Unsupported)
}

/// The web has no TCP socket; say so rather than failing obscurely.
///
/// # Errors
///
/// Always [`KlayoutSyncError::Unsupported`].
#[cfg(target_family = "wasm")]
pub fn klayout_sync_with(
    _gds: &Path,
    _keep_position: bool,
    _extra: serde_json::Map<String, serde_json::Value>,
) -> Result<(), KlayoutSyncError> {
    Err(KlayoutSyncError::Unsupported)
}

/// Stages `bytes` as a GDS file and syncs it, returning the staged path.
///
/// The path is one per process, so calling this again overwrites the same file
/// and KLayout **reloads** it (one view) instead of opening a new one. The file
/// is left in the temp directory because KLayout reads it after the call.
///
/// # Errors
///
/// As [`klayout_sync`], plus [`KlayoutSyncError::Stage`] when the temp file
/// cannot be written.
#[cfg(not(target_family = "wasm"))]
pub fn klayout_sync_bytes(bytes: &[u8], keep_position: bool) -> Result<PathBuf, KlayoutSyncError> {
    let path = std::env::temp_dir().join(format!("gdsf-klive-{}.gds", std::process::id()));
    std::fs::write(&path, bytes)?;
    klayout_sync(&path, keep_position)?;
    Ok(path)
}

/// The web has no TCP socket; say so rather than failing obscurely.
///
/// # Errors
///
/// Always [`KlayoutSyncError::Unsupported`].
#[cfg(target_family = "wasm")]
pub fn klayout_sync_bytes(
    _bytes: &[u8],
    _keep_position: bool,
) -> Result<PathBuf, KlayoutSyncError> {
    Err(KlayoutSyncError::Unsupported)
}
