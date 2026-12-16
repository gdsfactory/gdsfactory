//! A host's library-hint fallback. Its own test binary: the fallback is
//! registered once per process.

use std::path::Path;

use gdsf_project::{default_library_hint, set_library_hint_fallback};

fn host_table(root: &Path) -> Option<String> {
    let text = std::fs::read_to_string(root.join("pyproject.toml")).ok()?;
    let value: toml::Value = text.parse().ok()?;
    Some(
        value
            .get("tool")?
            .get("host")?
            .get("library")?
            .as_str()?
            .to_owned(),
    )
}

#[test]
fn the_fallback_answers_only_when_pyproject_names_no_default() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let write = |text: &str| std::fs::write(root.join("pyproject.toml"), text).unwrap();

    write("[tool.host]\nlibrary = \"pdk.cband\"\n");
    assert_eq!(default_library_hint(root), None);

    assert!(set_library_hint_fallback(host_table));
    assert!(!set_library_hint_fallback(|_| None));
    assert_eq!(default_library_hint(root).as_deref(), Some("pdk.cband"));

    write("[tool.gdsfactory]\ndefault_library = \"pdk.oband\"\n[tool.host]\nlibrary = \"pdk.cband\"\n");
    assert_eq!(default_library_hint(root).as_deref(), Some("pdk.oband"));

    write("[tool.host]\nlibrary = \"  \"\n");
    assert_eq!(default_library_hint(root), None);
}
