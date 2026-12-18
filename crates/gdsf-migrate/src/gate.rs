//! The stage-0 gate: does the package import, does `gdsf tech`
//! show its **own** tech, does a cell realize — all run in the project's own
//! interpreter, because importing Python is the one thing Rust cannot do.
//!

use std::path::Path;
use std::process::Command;

use serde::Deserialize;

/// The gate's three answers.
#[derive(Clone, Debug, Default, Deserialize, serde::Serialize)]
pub struct Gate {
    /// The package imports under gdsfactory10.
    pub import: bool,
    /// Why the import failed, if it did.
    #[serde(default)]
    pub import_error: Option<String>,
    /// The full Python traceback for a failed import, so the file and line of the
    /// failing statement is in the report — the agent edits it without a second
    /// `import` run.
    #[serde(default)]
    pub import_traceback: Option<String>,
    /// The project's own layer map, when the scan found one.
    #[serde(default)]
    pub tech: Option<Tech>,
    /// Why the tech check failed, if it did.
    #[serde(default)]
    pub tech_error: Option<String>,
    /// The realized cell, when one was realized.
    #[serde(default)]
    pub realize: Option<Realize>,
    /// The definition the realize check built: the one `--realize` named, else
    /// the package's first pcell. Set whether realize passed or failed, so a
    /// failure says which cell it came from.
    #[serde(default)]
    pub realize_definition: Option<String>,
    /// Why realize failed, if it did.
    #[serde(default)]
    pub realize_error: Option<String>,
    /// The full Python traceback for a failed realize, so the file and line of
    /// the failing statement is in the report, as for `import_traceback`.
    #[serde(default)]
    pub realize_traceback: Option<String>,
}

/// The tech check: the module the map is declared in, its name and size.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct Tech {
    /// The declaring module, e.g. `intel.tech`.
    pub module: String,
    /// The map's own name.
    pub name: String,
    /// How many names it defines.
    pub layers: usize,
    /// Whether it is the project's own (not the SDK's `gdsfactory.gpdk`).
    pub own: bool,
}

/// The realize check.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct Realize {
    /// The cell name the realize produced.
    pub name: String,
}

/// Whether the gate holds: all three checks passed.
#[must_use]
pub fn passed(gate: &Gate) -> bool {
    gate.import && gate.tech.as_ref().is_some_and(|tech| tech.own) && gate.realize.is_some()
}

/// Runs the gate in the project's interpreter. `definition` may be `None` (no
/// cell to realize — the check is then reported as absent, not failed).
pub fn run(
    root: &Path,
    package: &str,
    store: &Path,
    definition: Option<&str>,
) -> Result<Gate, String> {
    let python = interpreter(root);
    let output = gate_command(&python, root, package, store, definition.unwrap_or(""))
        .output()
        .map_err(|error| format!("run {}: {error}", python.display()))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with('{'))
        .ok_or_else(|| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            format!(
                "the gate printed no result (exit {:?}): {}",
                output.status.code(),
                stderr.lines().last().unwrap_or("").trim()
            )
        })?;
    let mut gate: Gate =
        serde_json::from_str(line).map_err(|error| format!("parse the gate result: {error}"))?;
    gate.realize_definition = definition.map(str::to_owned);
    Ok(gate)
}

/// The gate's child interpreter invocation: hidden on Windows, with UTF-8
/// stdio so JSON and tracebacks survive beyond cp1252.
fn gate_command(
    python: &Path,
    root: &Path,
    package: &str,
    store: &Path,
    definition: &str,
) -> Command {
    let mut command = Command::new(python);
    command
        .arg("-c")
        .arg(SNIPPET)
        .arg(root)
        .arg(package)
        .arg(store)
        .arg(definition)
        .current_dir(root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// The project's interpreter: its venv, else the ambient python.
#[must_use]
pub fn interpreter(root: &Path) -> std::path::PathBuf {
    let venv = if cfg!(windows) {
        root.join(".venv").join("Scripts").join("python.exe")
    } else {
        root.join(".venv").join("bin").join("python")
    };
    if venv.is_file() {
        venv
    } else if cfg!(windows) {
        std::path::PathBuf::from("python")
    } else {
        std::path::PathBuf::from("python3")
    }
}

/// The gate, as one snippet. It answers the same three questions the migration
/// skill defines, so the tool, the agent and a person grade the same things.
const SNIPPET: &str = r#"
import importlib, json, sys, traceback
root, package, store, definition = sys.argv[1:5]
out = {"import": False}
try:
    importlib.import_module(package)
    out["import"] = True
except BaseException as error:
    out["import_error"] = f"{type(error).__name__}: {error}"
    out["import_traceback"] = traceback.format_exc()
try:
    from gdsfactory._context import _resolve
    selected = _resolve(package, required=True)
    layer_map = selected.tech.layers
    out["tech"] = {
        "module": selected.declaration,
        "name": layer_map.name,
        "layers": len(layer_map),
        "own": selected.owner == package or selected.owner.startswith(package + "."),
    }
except BaseException as error:
    out["tech_error"] = f"{type(error).__name__}: {error}"
if definition:
    try:
        import gdsfactory as gf
        out["realize"] = {"name": gf.realize(root, store, definition, {})}
    except BaseException as error:
        out["realize_error"] = f"{type(error).__name__}: {error}"
        out["realize_traceback"] = traceback.format_exc()
print(json.dumps(out))
"#;

#[cfg(test)]
mod tests {
    use super::gate_command;
    use std::path::Path;

    #[test]
    fn gate_command_requests_utf8_output() {
        let command = gate_command(
            Path::new("python"),
            Path::new("project"),
            "kit",
            Path::new("store"),
            "kit.cell",
        );
        let env: std::collections::BTreeMap<_, _> = command
            .get_envs()
            .filter_map(|(name, value)| {
                Some((
                    name.to_string_lossy().into_owned(),
                    value?.to_string_lossy().into_owned(),
                ))
            })
            .collect();
        assert_eq!(env.get("PYTHONUTF8").map(String::as_str), Some("1"));
        assert_eq!(
            env.get("PYTHONIOENCODING").map(String::as_str),
            Some("utf-8")
        );
    }
}
