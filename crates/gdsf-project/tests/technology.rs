//! Same source graph as a web project, without importing or executing a package.
use gdsf_project::{open_sources, LibraryKind, Sources};

fn scan(rows: &[(&str, &str)]) -> gdsf_project::Project {
    open_sources(
        "/project",
        &Sources {
            name: None,
            files: rows
                .iter()
                .map(|(name, code)| (name.to_string(), code.to_string()))
                .collect(),
        },
    )
}

const CELL: &str = "@gf.cell\ndef draw(): pass";

#[test]
fn technology_follows_only_reachable_modules_across_packages() {
    let project = scan(&[
        ("fab/__init__.py", "raise Exception('static only')"),
        ("fab/blue/tech.py", "TECH = make_blue()"),
        ("fab/blue/cells.py", CELL),
        ("fab/red/process.py", "TECH = make_red()"),
        ("fab/red/cells.py", CELL),
        ("parts/__init__.py", "from .block import draw"),
        (
            "parts/block.py",
            "from fab.blue.cells import draw\nfrom . import helper",
        ),
        ("parts/helper.py", "from .block import draw"),
        ("chip/__init__.py", ""),
        (
            "chip/layout.py",
            "from parts import draw\n@gf.cell\ndef top(): pass",
        ),
        (
            "chip/other.py",
            "import fab.red.cells as red\n@gf.cell\ndef top(): pass",
        ),
        (
            "chip/mixed.py",
            "from .layout import top\nfrom .other import top as other",
        ),
        (
            "chip/neutral.py",
            "class LAYER(LayerMap): pass\n@gf.cell\ndef tile(): pass",
        ),
    ]);
    for (name, expected) in [
        ("chip.layout.top", "fab.blue"),
        ("chip.other.top", "fab.red"),
        ("chip.neutral.tile", "gdsfactory"),
    ] {
        assert_eq!(
            project.resolve_context(name).resolved(),
            Some(expected),
            "{name}"
        );
    }
    let error = project
        .resolve_context("chip.mixed.top")
        .guidance("chip.mixed.top")
        .unwrap();
    for step in [
        "chip.layout",
        "parts.block",
        "fab.blue",
        "chip.other",
        "fab.red",
    ] {
        assert!(error.contains(step), "{error}");
    }
}

#[test]
fn preferred_declaration_does_not_hide_nested_domains_or_factories() {
    let project = scan(&[
        ("kit/__init__.py", "from .tech import TECH"),
        ("kit/tech.py", "TECH = make()"),
        ("kit/experimental.py", "TECH = other()"),
        ("kit/cells.py", CELL),
        ("kit/special/__init__.py", ""),
        ("kit/special/process.py", "TECH = derive()"),
        ("kit/special/cells.py", CELL),
        ("design/__init__.py", ""),
        ("design/tech.py", "from kit.tech import TECH"),
        ("design/cells.py", CELL),
    ]);
    assert_eq!(project.pcells.len(), 3);
    assert_eq!(
        project.resolve_context("kit.cells.draw").resolved(),
        Some("kit")
    );
    assert_eq!(
        project.resolve_context("kit.special.cells.draw").resolved(),
        Some("kit.special")
    );
    assert_eq!(
        project.resolve_context("design.cells.draw").resolved(),
        Some("kit")
    );
    let design = project.libraries.iter().find(|l| l.id == "design").unwrap();
    assert_eq!(design.kind, LibraryKind::TechInheriting);
    assert_eq!(design.store_id, "kit");
}

#[test]
fn alias_assignment_preserves_identity_but_copy_is_a_declaration() {
    for (binding, owner) in [
        ("from kit.tech import TECH as BASE\nTECH = BASE", "kit"),
        ("import kit.tech as kt\nTECH: object = kt.TECH", "kit"),
        ("from kit import tech\nTECH = tech.TECH", "kit"),
        (
            "from kit.tech import TECH as BASE\nTECH = BASE.copy()",
            "design",
        ),
    ] {
        let project = scan(&[
            ("kit/__init__.py", ""),
            ("kit/tech.py", "TECH = make()"),
            ("design/__init__.py", ""),
            ("design/tech.py", binding),
            ("design/cells.py", CELL),
        ]);
        assert_eq!(
            project.resolve_context("design.cells.draw").resolved(),
            Some(owner),
            "{binding}"
        );
    }
}

#[test]
fn multiple_fallback_declarations_and_broken_exports_are_not_generic() {
    for (a, b) in [
        ("TECH = make()", "TECH = other()"),
        ("from missing import TECH", ""),
        ("from .b import TECH", "from .a import TECH"),
    ] {
        let project = scan(&[
            ("kit/__init__.py", ""),
            ("kit/a.py", a),
            ("kit/b.py", b),
            ("kit/cells.py", CELL),
        ]);
        assert!(
            project
                .resolve_context("kit.cells.draw")
                .resolved()
                .is_none(),
            "{a}"
        );
    }
}
