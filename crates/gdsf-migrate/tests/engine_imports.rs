//! Rewriting an import must preserve the binding used by the rest of the file.

use gdsf_migrate::edits::{analyze, apply};

#[test]
fn dotted_import_without_an_alias_needs_a_binding_decision() {
    for module in ["klayout.db", "kfactory.kdb"] {
        let source = format!(
            "# keep the package binding\nimport os, {module}\nbox = {module}.Box(0, 0, 1, 1)\n"
        );
        let (patches, gaps) = analyze("shapes.py", &source);
        assert!(patches.is_empty(), "{patches:?}");
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].line, 2);
        assert!(gaps[0].reason.contains(module));
        assert!(gaps[0].reason.contains("alias"));
    }
}

#[test]
fn mixed_submodule_import_stays_in_its_suite() {
    for prefix in ["def draw():\n    ", "if enabled: ", "if enabled:\n\t"] {
        let source = format!("{prefix}from kfactory import Pin as P, kdb as db\n");
        let (patches, gaps) = analyze("shapes.py", &source);
        assert!(gaps.is_empty());
        let output = apply(&source, &patches);
        let second = if prefix.ends_with(' ') && !prefix.contains('\n') {
            "; "
        } else {
            &prefix[prefix.find('\n').unwrap()..]
        };
        assert_eq!(
            output,
            format!(
                "{prefix}from gdsfactory.kf import Pin as P{second}import gdsfactory.kdb as db\n"
            )
        );
        assert!(analyze("shapes.py", &output).0.is_empty());
    }
}
