//! The project's Python interpreter: the one owner of that rule.
//!
use std::path::{Path, PathBuf};
use std::process::Command;

/// The project's Python: its virtualenv's interpreter, else `uv run --project
/// <root> python`.
///
/// It runs **in the project root**, never in the caller's working directory:
/// `python -m …` puts the working directory first on `sys.path`, so a child that
/// inherited the host's would import whatever sits there ahead of the project's
/// environment. Started from a gdsfactory10 checkout (whose root holds a `gdsfactory`
/// link to the SDK source) the host then ran a **different SDK** than the
/// project's `.venv` installs — and two SDKs read one project's tech two ways,
/// so they stored its artifacts under two contexts.
pub fn project_python(root: &Path) -> Command {
    let mut command = if let Some(venv) = venv_python(&root.join(".venv")) {
        Command::new(venv)
    } else {
        let mut command = Command::new("uv");
        command.arg("run").arg("--project").arg(root).arg("python");
        command
    };
    command.current_dir(root);
    crate::process::hide_console(&mut command);
    command
}

/// A virtualenv's interpreter, when one exists: `.venv/bin/python` on Unix,
/// `.venv/Scripts/python.exe` on Windows.
///
pub fn venv_python(venv: &Path) -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["Scripts/python.exe", "Scripts/python3.exe"]
    } else {
        &["bin/python", "bin/python3"]
    };
    names
        .iter()
        .map(|name| venv.join(name))
        .find(|path| path.exists())
}
