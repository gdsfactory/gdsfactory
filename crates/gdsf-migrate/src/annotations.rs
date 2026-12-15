//! Stop a module-level annotation from evaluating a stub namespace.
//!
//! A gdsfactory9 PDK annotates with klayout/kfactory types — `def f() ->
//! kf.kdb.Region:`, `xs: kdb.Region` — and an annotation is evaluated at import
//! unless the module has `from __future__ import annotations` (PEP 563). Under
//! gdsfactory10 `kf.kdb` / `kdb.X` raise, so the import dies on a line that never runs
//! at runtime. Adding the future import defers every annotation to a string,
//! which is what a 9→gdsfactory10 port did by hand.
//!
//! The rule is mechanical and narrow: only a module whose *annotations* name a
//! binding of `kfactory` / `klayout` / `gdsfactory.kf` / `gdsfactory.kdb` gets
//! it, and an annotation already written as a string is left alone.
//!

use std::collections::BTreeSet;

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{Expr, PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;
use ruff_text_size::{Ranged, TextRange};

use crate::edits::Patch;

/// The module-level names bound to a stub namespace.
#[must_use]
fn stub_bindings(suite: &[Stmt]) -> BTreeSet<String> {
    fn is_stub_path(path: &str) -> bool {
        let root = path.split('.').next().unwrap_or("");
        root == "kfactory"
            || root == "klayout"
            || path.starts_with("gdsfactory.kf")
            || path.starts_with("gdsfactory.kdb")
    }
    let mut bindings = BTreeSet::new();
    for stmt in suite {
        match stmt {
            Stmt::Import(import) => {
                for alias in &import.names {
                    if is_stub_path(alias.name.as_str()) {
                        let bound = alias.asname.as_ref().map_or_else(
                            || {
                                alias
                                    .name
                                    .as_str()
                                    .split('.')
                                    .next()
                                    .unwrap_or("")
                                    .to_owned()
                            },
                            |name| name.to_string(),
                        );
                        bindings.insert(bound);
                    }
                }
            }
            Stmt::ImportFrom(from) => {
                if from.level > 0 {
                    continue;
                }
                let Some(module) = &from.module else {
                    continue;
                };
                // `from kfactory import kdb`, `from gdsfactory import kf`.
                if is_stub_path(module.as_str()) {
                    for alias in &from.names {
                        let bound = alias
                            .asname
                            .as_ref()
                            .map_or_else(|| alias.name.to_string(), |name| name.to_string());
                        if alias.name.as_str() == "kdb" || alias.name.as_str() == "kf" {
                            bindings.insert(bound);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    bindings
}

/// Whether the expression tree names one of `stubs`.
#[must_use]
fn names_stub(expr: &Expr, stubs: &BTreeSet<String>) -> bool {
    struct Find<'a> {
        stubs: &'a BTreeSet<String>,
        found: bool,
    }
    impl<'a> Visitor<'a> for Find<'a> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Name(name) = expr {
                if self.stubs.contains(name.id.as_str()) {
                    self.found = true;
                }
            }
            visitor::walk_expr(self, expr);
        }
    }
    let mut find = Find {
        stubs,
        found: false,
    };
    find.visit_expr(expr);
    find.found
}

/// Whether any annotation in the module names a stub binding.
#[must_use]
fn has_stub_annotation(suite: &[Stmt], stubs: &BTreeSet<String>) -> bool {
    struct Scan<'a> {
        stubs: &'a BTreeSet<String>,
        found: bool,
    }
    impl<'a> Visitor<'a> for Scan<'a> {
        fn visit_annotation(&mut self, annotation: &'a Expr) {
            if names_stub(annotation, self.stubs) {
                self.found = true;
            }
            visitor::walk_annotation(self, annotation);
        }
    }
    let mut scan = Scan {
        stubs,
        found: false,
    };
    for stmt in suite {
        scan.visit_stmt(stmt);
    }
    scan.found
}

/// Whether the module already imports `annotations` from `__future__`.
#[must_use]
fn has_future_import(suite: &[Stmt]) -> bool {
    suite.iter().any(|stmt| {
        let Stmt::ImportFrom(from) = stmt else {
            return false;
        };
        from.module
            .as_ref()
            .is_some_and(|module| module.as_str() == "__future__")
            && from
                .names
                .iter()
                .any(|alias| alias.name.as_str() == "annotations")
    })
}

/// The docstring's range, when the first statement is one.
#[must_use]
fn docstring_range(suite: &[Stmt]) -> Option<TextRange> {
    match suite.first() {
        Some(Stmt::Expr(expr)) => match &*expr.value {
            Expr::StringLiteral(_) => Some(expr.range()),
            _ => None,
        },
        _ => None,
    }
}

/// The patch that adds `from __future__ import annotations`, when a stub is
/// annotated and the future import is absent.
#[must_use]
pub fn future_import(source: &str) -> Option<Patch> {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let suite = parsed.suite();
    let stubs = stub_bindings(suite);
    if stubs.is_empty() || has_future_import(suite) || !has_stub_annotation(suite, &stubs) {
        return None;
    }
    // PEP 236 puts the future import after the docstring and before anything
    // else; anywhere else is a `SyntaxError`.
    let (start, replacement) = match docstring_range(suite) {
        Some(range) => (
            range.end().to_usize(),
            "\nfrom __future__ import annotations".to_owned(),
        ),
        None => (0, "from __future__ import annotations\n".to_owned()),
    };
    Some(Patch {
        step: "future-annotations".to_owned(),
        start,
        end: start,
        replacement,
    })
}

#[cfg(test)]
mod tests {
    use super::future_import;
    use crate::edits::apply;

    #[test]
    fn a_stub_annotation_adds_the_future_import() {
        let source = "\"\"\"doc\"\"\"\n\nimport kfactory as kf\n\n\ndef f() -> kf.kdb.Region:\n    return kf.kdb.Region()\n";
        let patch = future_import(source).expect("a patch");
        let rewritten = apply(source, &[patch]);
        assert!(
            rewritten.starts_with("\"\"\"doc\"\"\"\nfrom __future__ import annotations\n"),
            "{rewritten}"
        );
    }

    #[test]
    fn the_kdb_binding_alone_is_enough() {
        let source = "from kfactory import kdb\n\n\ndef f(x: kdb.Region) -> None:\n    pass\n";
        assert!(future_import(source).is_some());
    }

    #[test]
    fn an_ordinary_annotation_is_left_alone() {
        let source = "import gdsfactory as gf\n\n\ndef f(c: gf.Component) -> None:\n    pass\n";
        assert!(future_import(source).is_none());
    }

    #[test]
    fn an_already_deferred_annotation_is_left_alone() {
        let source = "import kfactory as kf\n\n\ndef f() -> \"kf.kdb.Region\":\n    pass\n";
        assert!(future_import(source).is_none());
    }

    #[test]
    fn an_existing_future_import_is_not_duplicated() {
        let source = "from __future__ import annotations\nimport kfactory as kf\n\n\ndef f() -> kf.kdb.Region:\n    pass\n";
        assert!(future_import(source).is_none());
    }
}
