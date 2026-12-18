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
    // Without UTF-8 mode, Windows selects the locale code page (cp1252) when
    // stdout is a pipe, corrupting `µm` and raising on characters such as `→`.
    command.env("PYTHONUTF8", "1");
    command.env("PYTHONIOENCODING", "utf-8");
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

#[cfg(test)]
mod tests {
    use super::project_python;
    use std::path::Path;

    #[test]
    fn project_python_uses_utf8_for_piped_output() {
        let command = project_python(Path::new("missing-gdsf-project"));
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
