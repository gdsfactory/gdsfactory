//! Project-authored symbols: an SVG under the package's `symbols/` directory,
//! named by a cell/model decorator or a circuit JSON declaration.
//!
//! A `symbol=` that ends in `.svg` is a path relative to the definition's
//! top-level package; anything else is a bundled-library symbol name and is
//! skipped here. There is no manifest: the source declaration is the reference.
//!

use crate::Project;
use gdsf_types::{
    symbol_edit::to_svg,
    symbol_placement::{svg_domains, PortDomain},
    Symbol,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Project-authored appearance and its explicit per-port domain hints.
pub struct ProjectSymbol {
    pub symbol: Symbol,
    pub port_domains: BTreeMap<String, PortDomain>,
}

/// Project text files, supplied by the host (disk or the browser file bridge).
pub trait Files {
    fn read(&self, path: &Path) -> Result<String, String>;
    fn write(&self, path: &Path, contents: &str) -> Result<(), String>;
}

/// Disk-backed symbol files, with atomic replacement on writes.
pub struct NativeFiles;
impl Files for NativeFiles {
    fn read(&self, path: &Path) -> Result<String, String> {
        fs::read_to_string(path).map_err(|error| error.to_string())
    }
    fn write(&self, path: &Path, contents: &str) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        atomic(path, contents.as_bytes())
    }
}

/// Whether a `symbol=` value names a project SVG rather than a bundled symbol.
#[must_use]
pub fn is_path(value: &str) -> bool {
    value.ends_with(".svg")
}

/// The package directory a definition's symbols live in: the first segment of
/// its qualified name, under the project root (`demo.bends.x.f` -> `demo/demo`).
#[must_use]
pub fn package_dir(root: &Path, definition: &str) -> PathBuf {
    root.join(definition.split('.').next().unwrap_or_default())
}

/// The directory a save writes into: `<package>/symbols/`.
#[must_use]
pub fn symbols_dir(root: &Path, definition: &str) -> PathBuf {
    package_dir(root, definition).join("symbols")
}

/// The absolute path a `symbol=` value names, relative to the definition's
/// package directory. `None` for a bundled symbol name.
#[must_use]
pub fn resolve(root: &Path, definition: &str, value: &str) -> Option<PathBuf> {
    is_path(value).then(|| package_dir(root, definition).join(value))
}

/// The absolute path a save to `filename` would write. The editor checks this to
/// confirm an overwrite before saving.
#[must_use]
pub fn target(root: &Path, definition: &str, filename: &str) -> PathBuf {
    symbols_dir(root, definition).join(filename)
}

/// Every project-authored symbol the project references, by qualified
/// definition name. A `symbol=` that names a bundled symbol is skipped.
///
/// # Errors
///
/// A referenced SVG that is missing, malformed or has an invalid size.
pub fn load(project: &Project) -> Result<BTreeMap<String, Symbol>, String> {
    load_with(project, &NativeFiles)
}

/// Loads referenced symbols through the host's project files.
pub fn load_with(
    project: &Project,
    files: &impl Files,
) -> Result<BTreeMap<String, Symbol>, String> {
    load_with_metadata(project, files).map(|symbols| {
        symbols
            .into_iter()
            .map(|(name, loaded)| (name, loaded.symbol))
            .collect()
    })
}

/// Loads geometry and domain hints from the same referenced SVG files.
pub fn load_with_metadata(
    project: &Project,
    files: &impl Files,
) -> Result<BTreeMap<String, ProjectSymbol>, String> {
    let mut symbols = BTreeMap::new();
    let declared = project
        .pcells
        .iter()
        .map(|pcell| (pcell.name.as_str(), pcell.symbol.as_deref()))
        .chain(
            project
                .models
                .iter()
                .map(|model| (model.name.as_str(), model.symbol.as_deref())),
        );
    let declared = declared.chain(
        project
            .circuits
            .iter()
            .map(|circuit| (circuit.name.as_str(), circuit.symbol.as_deref())),
    );
    for (name, value) in declared {
        let Some(value) = value else {
            continue;
        };
        if let Some(symbol) = load_value_with_metadata(&project.root, name, value, files)? {
            symbols.insert(name.to_owned(), symbol);
        }
    }
    Ok(symbols)
}

/// Reads the SVG a `symbol=` value names, if it is a project path. `Ok(None)`
/// for a bundled symbol name.
///
/// # Errors
///
/// A referenced SVG that is missing, malformed or has an invalid size.
pub fn load_value(root: &Path, definition: &str, value: &str) -> Result<Option<Symbol>, String> {
    load_value_with(root, definition, value, &NativeFiles)
}

/// Loads a path-valued decorator through the host's project files.
pub fn load_value_with(
    root: &Path,
    definition: &str,
    value: &str,
    files: &impl Files,
) -> Result<Option<Symbol>, String> {
    load_value_with_metadata(root, definition, value, files)
        .map(|loaded| loaded.map(|loaded| loaded.symbol))
}

/// Loads a project symbol together with its domain metadata.
pub fn load_value_with_metadata(
    root: &Path,
    definition: &str,
    value: &str,
    files: &impl Files,
) -> Result<Option<ProjectSymbol>, String> {
    let Some(path) = resolve(root, definition, value) else {
        return Ok(None);
    };
    read_with_metadata(&path, definition, files).map(Some)
}

/// Reads geometry and domain hints from the same SVG at `path`.
fn read_with_metadata(
    path: &Path,
    definition: &str,
    files: &impl Files,
) -> Result<ProjectSymbol, String> {
    let source = files
        .read(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let symbol = gdsf_types::parse_svg(definition, &source)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if symbol.size.iter().any(|n| !n.is_finite() || *n <= 0.) {
        return Err(format!("{}: invalid symbol size", path.display()));
    }
    Ok(ProjectSymbol {
        symbol,
        port_domains: svg_domains(&source),
    })
}

/// A safe SVG basename: one `.svg` file, no directory components, and a name
/// Windows can create. Windows rejects `< > : " / \\ | ? *` and control
/// characters, trailing dots/spaces, and reserved device stems (`CON`, `NUL`,
/// `COM1`, ...) even with an extension; refusing them on every host keeps a
/// symbol portable and the save error deterministic.
fn safe_filename(filename: &str) -> bool {
    let Some(stem) = filename.strip_suffix(".svg") else {
        return false;
    };
    if stem.is_empty()
        || stem.ends_with([' ', '.'])
        || filename.chars().any(|ch| {
            ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        })
    {
        return false;
    }
    let device = stem.split('.').next().unwrap_or(stem).to_ascii_uppercase();
    if matches!(
        device.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return false;
    }
    !(device.len() == 4
        && (device.starts_with("COM") || device.starts_with("LPT"))
        && matches!(device.as_bytes()[3], b'1'..=b'9'))
}

/// Writes `symbol` to `<package>/symbols/<filename>` and rewrites the `symbol=`
/// of `function`'s `decorator` in its source file to `symbols/<filename>`.
/// Returns the written value. Ports from a previous file of the same definition
/// are kept, so other parameter variants keep their anchors.
///
/// # Errors
///
/// A bad filename, an unreadable source file, a source without that decorator,
/// or a failed write.
pub fn save(
    root: &Path,
    definition: &str,
    source_file: &Path,
    function: &str,
    decorator: &str,
    filename: &str,
    symbol: &Symbol,
) -> Result<String, String> {
    save_with(
        root,
        definition,
        source_file,
        function,
        decorator,
        filename,
        symbol,
        &NativeFiles,
    )
}

/// Saves the SVG and declaring decorator through the host's project files.
#[allow(clippy::too_many_arguments)]
pub fn save_with(
    root: &Path,
    definition: &str,
    source_file: &Path,
    function: &str,
    decorator: &str,
    filename: &str,
    symbol: &Symbol,
    files: &impl Files,
) -> Result<String, String> {
    save_with_metadata(
        root,
        definition,
        source_file,
        function,
        decorator,
        filename,
        &ProjectSymbol {
            symbol: symbol.clone(),
            port_domains: BTreeMap::new(),
        },
        files,
    )
}

/// Saves editable geometry and domain hints without losing previous port metadata.
#[allow(clippy::too_many_arguments)]
pub fn save_with_metadata(
    root: &Path,
    definition: &str,
    source_file: &Path,
    function: &str,
    decorator: &str,
    filename: &str,
    appearance: &ProjectSymbol,
    files: &impl Files,
) -> Result<String, String> {
    let symbol = &appearance.symbol;
    if !safe_filename(filename) {
        return Err("the symbol filename must be a bare .svg name".into());
    }
    let dir = symbols_dir(root, definition);
    let path = dir.join(filename);
    let mut symbol = symbol.clone();
    let mut domains = BTreeMap::new();
    if let Ok(previous) = read_with_metadata(&path, definition, files) {
        domains = previous.port_domains;
        for port in &previous.symbol.ports {
            if symbol.port(&port.name).is_none() {
                symbol.ports.push(port.clone());
            }
        }
    }
    let source_path = root.join(source_file);
    let source = files.read(&source_path)?;
    let value = format!("symbols/{filename}");
    let rewritten = crate::author::set_symbol(
        &source,
        &source_file.display().to_string(),
        function,
        decorator,
        &value,
    )
    .map_err(|error| error.to_string())?;
    domains.extend(appearance.port_domains.clone());
    files.write(&path, &svg_with_domains(&symbol, &domains))?;
    files.write(&source_path, &rewritten)?;
    Ok(value)
}

/// Saves a circuit component's symbol and updates only its JSON declaration.
/// Circuit files have no Python decorator; their `symbol` uses the same
/// package-relative SVG reference as cells and models.
pub fn save_circuit_with(
    root: &Path,
    definition: &str,
    source_file: &Path,
    filename: &str,
    symbol: &Symbol,
    files: &impl Files,
) -> Result<String, String> {
    save_circuit_with_metadata(
        root,
        definition,
        source_file,
        filename,
        &ProjectSymbol {
            symbol: symbol.clone(),
            port_domains: BTreeMap::new(),
        },
        files,
    )
}

/// Saves a circuit symbol's appearance and domain hints.
pub fn save_circuit_with_metadata(
    root: &Path,
    definition: &str,
    source_file: &Path,
    filename: &str,
    appearance: &ProjectSymbol,
    files: &impl Files,
) -> Result<String, String> {
    let symbol = &appearance.symbol;
    if !safe_filename(filename) {
        return Err("the symbol filename must be a bare .svg name".into());
    }
    let source_path = root.join(source_file);
    let source = files.read(&source_path)?;
    gdsf_types::CircuitFile::parse_repairing(&source).map_err(|error| error.to_string())?;
    // Preserve other fields, including metadata not interpreted by this version.
    let mut document: serde_json::Value =
        serde_json::from_str(&source).map_err(|error| error.to_string())?;
    let value = format!("symbols/{filename}");
    document["symbol"] = serde_json::json!(value);
    let rewritten = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?;
    let path = target(root, definition, filename);
    let mut symbol = symbol.clone();
    let mut domains = BTreeMap::new();
    if let Ok(previous) = read_with_metadata(&path, definition, files) {
        domains = previous.port_domains;
        for port in previous.symbol.ports {
            if symbol.port(&port.name).is_none() {
                symbol.ports.push(port);
            }
        }
    }
    domains.extend(appearance.port_domains.clone());
    files.write(&path, &svg_with_domains(&symbol, &domains))?;
    files.write(&source_path, &rewritten)?;
    Ok(value)
}

fn svg_with_domains(symbol: &Symbol, domains: &BTreeMap<String, PortDomain>) -> String {
    let mut svg = to_svg(symbol);
    for (name, domain) in domains {
        if *domain == PortDomain::Unspecified {
            continue;
        }
        let escaped = name
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        let key = format!("data-name=\"{escaped}\"");
        svg = svg.replace(&key, &format!("{key} data-domain=\"{}\"", domain.name()));
    }
    svg
}

/// Rewrites the `symbol=` of `function`'s `decorator` to `value` in its source
/// file, without writing an SVG. References a bundled symbol by name instead of
/// saving an identical project copy.
///
/// # Errors
///
/// An unreadable source file, a source without that decorator, or a failed
/// write.
pub fn declare_with(
    root: &Path,
    source_file: &Path,
    function: &str,
    decorator: &str,
    value: &str,
    files: &impl Files,
) -> Result<(), String> {
    let source_path = root.join(source_file);
    let source = files.read(&source_path)?;
    let rewritten = crate::author::set_symbol(
        &source,
        &source_file.display().to_string(),
        function,
        decorator,
        value,
    )
    .map_err(|error| error.to_string())?;
    files.write(&source_path, &rewritten)
}

/// Rewrites only a circuit file's top-level `symbol` declaration, preserving
/// other fields including metadata this version does not interpret.
///
/// # Errors
///
/// An unreadable or malformed circuit file, or a failed write.
pub fn declare_circuit_with(
    root: &Path,
    source_file: &Path,
    value: &str,
    files: &impl Files,
) -> Result<(), String> {
    let source_path = root.join(source_file);
    let source = files.read(&source_path)?;
    gdsf_types::CircuitFile::parse_repairing(&source).map_err(|error| error.to_string())?;
    let mut document: serde_json::Value =
        serde_json::from_str(&source).map_err(|error| error.to_string())?;
    document["symbol"] = serde_json::json!(value);
    let rewritten = serde_json::to_string_pretty(&document).map_err(|error| error.to_string())?;
    files.write(&source_path, &rewritten)
}

fn atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = path.with_extension(format!("tmp-{}-{stamp}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|error| error.to_string())?;
    let result = fs::rename(&tmp, path).map_err(|error| error.to_string());
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
