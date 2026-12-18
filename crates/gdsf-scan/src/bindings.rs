//! A module's top-level bindings: the names its top-level
//! statements bind and, for an import, what each binds, with where the
//! module's docstring and last top-level import end, so new code can be added
//! to a module in its own terms (its aliases, its imports).
//!

use std::collections::BTreeMap;

use ruff_python_ast::{Expr, PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;
use ruff_text_size::Ranged;

use crate::analysis::{package_of, parse_message};

/// What a top-level name is bound to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Bound {
    /// A module, by its absolute dotted name: `import a.b as x` binds `x` to
    /// `a.b`, and `import a.b` binds `a` to `a`.
    Module(String),
    /// A name imported from a module: `from a.b import c as x` binds `x` to
    /// `c` of `a.b` (a relative module resolved against the importer). The
    /// name may itself be a submodule.
    Name { module: String, name: String },
    /// Anything else: a `def`, a `class`, an assignment, a loop or `with`
    /// target, or an import inside a top-level compound statement.
    Other,
}

/// A module's top-level bindings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    /// Each bound name and what it is bound to last.
    pub names: BTreeMap<String, Bound>,
    /// Modules spelled out by a plain `import a.b.c`: `a.b.c` and its
    /// parents can be named in full while `a` is still bound to `a`.
    pub dotted: Vec<String>,
    /// The byte offset where the module docstring ends, if it has one.
    pub docstring_end: Option<usize>,
    /// The byte offset where the last top-level import statement ends.
    pub last_import_end: Option<usize>,
    /// The first syntax error by line, if the module does not parse.
    pub syntax_error: Option<String>,
}

impl Bindings {
    /// Whether `name` is bound at the top level.
    #[must_use]
    pub fn is_bound(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// The expression that names `module` itself here, if an import makes it
    /// reachable: an alias bound to it (`import a.b as x`, or `from a import
    /// b` for a submodule `b`), else its full name when a plain `import`
    /// spells it out and its first segment is still bound to that package.
    #[must_use]
    pub fn module_reference(&self, module: &str) -> Option<String> {
        for (name, bound) in &self.names {
            match bound {
                Bound::Module(bound) if bound == module => return Some(name.clone()),
                Bound::Name {
                    module: parent,
                    name: child,
                } if format!("{parent}.{child}") == module => return Some(name.clone()),
                _ => {}
            }
        }
        let top = module.split('.').next().unwrap_or(module);
        let spelled = self
            .dotted
            .iter()
            .any(|dotted| dotted == module || dotted.starts_with(&format!("{module}.")));
        (spelled && self.names.get(top) == Some(&Bound::Module(top.to_owned())))
            .then(|| module.to_owned())
    }

    /// The name under which `name` of `module` is imported here, if a
    /// `from module import name` (under any alias) still binds it.
    #[must_use]
    pub fn name_reference(&self, module: &str, name: &str) -> Option<String> {
        self.names
            .iter()
            .find_map(|(bound_name, bound)| match bound {
                Bound::Name {
                    module: from,
                    name: imported,
                } if from == module && imported == name => Some(bound_name.clone()),
                _ => None,
            })
    }
}

/// Reads the top-level bindings of `source`, the module at `relative` (its
/// root-relative, `/`-separated path, for resolving relative imports).
#[must_use]
pub fn bindings(relative: &str, source: &str) -> Bindings {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut out = Bindings::default();
    if parsed.has_syntax_errors() {
        out.syntax_error = Some(parse_message(source, &parsed));
    }
    let suite = parsed.suite();
    if let Some(Stmt::Expr(expression)) = suite.first() {
        if matches!(*expression.value, Expr::StringLiteral(_)) {
            out.docstring_end = Some(expression.end().to_usize());
        }
    }
    collect_bindings(suite, relative, &mut out);
    out
}

pub(crate) fn technology_binding(suite: &[Stmt], relative: &str) -> Option<Bound> {
    let mut out = Bindings::default();
    for stmt in suite {
        // Capture the RHS before the assignment shadows an import. Only an
        // identity expression is transparent: even BASE.copy() is a new owner.
        let assignment = match stmt {
            Stmt::Assign(a) if a.targets.len() == 1 => Some((&a.targets[0], a.value.as_ref())),
            Stmt::AnnAssign(a) => a.value.as_deref().map(|v| (a.target.as_ref(), v)),
            _ => None,
        };
        if let Some((Expr::Name(target), value)) = assignment {
            let source = match value {
                Expr::Name(n) => out.names.get(n.id.as_str()).cloned(),
                Expr::Attribute(attr) if attr.attr.as_str() == "TECH" => {
                    imported_path(&attr.value, &out.names).map(|module| Bound::Name {
                        module,
                        name: "TECH".into(),
                    })
                }
                _ => None,
            };
            if let Some(binding) = source {
                out.names.insert(target.id.to_string(), binding);
                continue;
            }
        }
        collect_bindings(std::slice::from_ref(stmt), relative, &mut out);
    }
    out.names.remove("TECH")
}

fn imported_path(expr: &Expr, names: &BTreeMap<String, Bound>) -> Option<String> {
    match expr {
        Expr::Name(n) => match names.get(n.id.as_str())? {
            Bound::Module(module) => Some(module.clone()),
            Bound::Name { module, name } => Some(format!("{module}.{name}")),
            Bound::Other => None,
        },
        Expr::Attribute(a) => Some(format!("{}.{}", imported_path(&a.value, names)?, a.attr)),
        _ => None,
    }
}

fn collect_bindings(suite: &[Stmt], relative: &str, out: &mut Bindings) {
    for stmt in suite {
        match stmt {
            Stmt::Import(import) => {
                out.last_import_end = Some(import.end().to_usize());
                for alias in &import.names {
                    let module = alias.name.to_string();
                    match &alias.asname {
                        Some(asname) => {
                            out.names
                                .insert(asname.to_string(), Bound::Module(module.clone()));
                        }
                        None => {
                            let top = module.split('.').next().unwrap_or(&module).to_owned();
                            out.names.insert(top.clone(), Bound::Module(top));
                            out.dotted.push(module.clone());
                        }
                    }
                }
            }
            Stmt::ImportFrom(import) => {
                out.last_import_end = Some(import.end().to_usize());
                let Some(module) = from_module(import, relative) else {
                    continue;
                };
                for alias in &import.names {
                    let name = alias.name.to_string();
                    if name == "*" {
                        continue;
                    }
                    let bound = alias
                        .asname
                        .as_ref()
                        .map_or(name.clone(), ToString::to_string);
                    out.names.insert(
                        bound,
                        Bound::Name {
                            module: module.clone(),
                            name,
                        },
                    );
                }
            }
            other => bind_other(other, &mut out.names),
        }
    }
}

/// The absolute module a `from … import` reads, or `None` when a relative one
/// climbs above the root.
fn from_module(import: &ruff_python_ast::StmtImportFrom, relative: &str) -> Option<String> {
    let mut base: Vec<String> = if import.level > 0 {
        let mut package = package_of(relative);
        let up = (import.level - 1) as usize;
        if up > package.len() {
            return None;
        }
        package.truncate(package.len() - up);
        package
    } else {
        Vec::new()
    };
    if let Some(module) = &import.module {
        base.extend(module.as_str().split('.').map(str::to_owned));
    }
    Some(base.join("."))
}

/// The names a non-import top-level statement binds, as [`Bound::Other`]:
/// a `def`, a `class`, assignment and loop or `with` targets, and every name
/// bound inside a top-level compound statement (an `if`, `try`, `for`,
/// `while` or `with` body binds at module level too).
fn bind_other(stmt: &Stmt, names: &mut BTreeMap<String, Bound>) {
    let mut bind = |name: &str| {
        names.insert(name.to_owned(), Bound::Other);
    };
    match stmt {
        Stmt::FunctionDef(function) => bind(function.name.as_str()),
        Stmt::ClassDef(class) => bind(class.name.as_str()),
        Stmt::Assign(assign) => {
            for target in &assign.targets {
                target_names(target, &mut bind);
            }
        }
        Stmt::AnnAssign(assign) => target_names(&assign.target, &mut bind),
        Stmt::AugAssign(assign) => target_names(&assign.target, &mut bind),
        Stmt::TypeAlias(alias) => target_names(&alias.name, &mut bind),
        Stmt::For(stmt) => {
            target_names(&stmt.target, &mut bind);
            bind_block(&stmt.body, names);
            bind_block(&stmt.orelse, names);
        }
        Stmt::While(stmt) => {
            bind_block(&stmt.body, names);
            bind_block(&stmt.orelse, names);
        }
        Stmt::If(stmt) => {
            bind_block(&stmt.body, names);
            for clause in &stmt.elif_else_clauses {
                bind_block(&clause.body, names);
            }
        }
        Stmt::With(stmt) => {
            for item in &stmt.items {
                if let Some(target) = &item.optional_vars {
                    target_names(target, &mut bind);
                }
            }
            bind_block(&stmt.body, names);
        }
        Stmt::Try(stmt) => {
            bind_block(&stmt.body, names);
            for handler in &stmt.handlers {
                let ruff_python_ast::ExceptHandler::ExceptHandler(handler) = handler;
                if let Some(name) = &handler.name {
                    names.insert(name.to_string(), Bound::Other);
                }
                bind_block(&handler.body, names);
            }
            bind_block(&stmt.orelse, names);
            bind_block(&stmt.finalbody, names);
        }
        _ => {}
    }
}

/// A nested block's bindings, imports included, all as [`Bound::Other`]: a
/// conditional import does not reliably bind a name for new code.
fn bind_block(stmts: &[Stmt], names: &mut BTreeMap<String, Bound>) {
    for stmt in stmts {
        match stmt {
            Stmt::Import(import) => {
                for alias in &import.names {
                    let name = alias.asname.as_ref().map_or_else(
                        || {
                            let full = alias.name.to_string();
                            full.split('.').next().unwrap_or(&full).to_owned()
                        },
                        ToString::to_string,
                    );
                    names.insert(name, Bound::Other);
                }
            }
            Stmt::ImportFrom(import) => {
                for alias in &import.names {
                    let name = alias
                        .asname
                        .as_ref()
                        .map_or_else(|| alias.name.to_string(), ToString::to_string);
                    names.insert(name, Bound::Other);
                }
            }
            other => bind_other(other, names),
        }
    }
}

/// The plain names an assignment target binds (through tuples, lists and
/// starred targets).
fn target_names(target: &Expr, bind: &mut impl FnMut(&str)) {
    match target {
        Expr::Name(name) => bind(name.id.as_str()),
        Expr::Tuple(tuple) => {
            for element in &tuple.elts {
                target_names(element, bind);
            }
        }
        Expr::List(list) => {
            for element in &list.elts {
                target_names(element, bind);
            }
        }
        Expr::Starred(starred) => target_names(&starred.value, bind),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_bind_modules_and_names_under_their_aliases() {
        let source = "\"\"\"Doc.\"\"\"\n\nimport gdsfactory as gf\nimport demo.layers\nfrom demo import xsections as xs\nfrom .tapers import core, profile as p\n\nWIDTH = 1\n\ndef straight():\n    import math\n    pass\n";
        let bindings = bindings("demo/bends.py", source);
        assert_eq!(bindings.syntax_error, None);
        assert_eq!(bindings.names["gf"], Bound::Module("gdsfactory".to_owned()));
        assert_eq!(bindings.names["demo"], Bound::Module("demo".to_owned()));
        assert_eq!(
            bindings.names["xs"],
            Bound::Name {
                module: "demo".to_owned(),
                name: "xsections".to_owned()
            }
        );
        assert_eq!(
            bindings.names["p"],
            Bound::Name {
                module: "demo.tapers".to_owned(),
                name: "profile".to_owned()
            }
        );
        assert_eq!(bindings.names["WIDTH"], Bound::Other);
        assert_eq!(bindings.names["straight"], Bound::Other);
        // An import inside a function binds nothing at the top level.
        assert!(!bindings.is_bound("math"));
        assert_eq!(
            bindings.module_reference("gdsfactory").as_deref(),
            Some("gf")
        );
        assert_eq!(
            bindings.module_reference("demo.xsections").as_deref(),
            Some("xs")
        );
        assert_eq!(
            bindings.module_reference("demo.layers").as_deref(),
            Some("demo.layers")
        );
        assert_eq!(bindings.module_reference("numpy"), None);
        assert_eq!(
            bindings.name_reference("demo.tapers", "profile").as_deref(),
            Some("p")
        );
        assert_eq!(bindings.docstring_end, Some(10));
        let last = &source[..bindings.last_import_end.unwrap()];
        assert!(last.ends_with("profile as p"));
    }

    #[test]
    fn a_rebinding_wins_and_a_syntax_error_is_reported() {
        let rebound = bindings("m.py", "import gdsfactory\ngdsfactory = 1\n");
        assert_eq!(rebound.names["gdsfactory"], Bound::Other);
        assert_eq!(rebound.module_reference("gdsfactory"), None);
        let broken = bindings("m.py", "def f(:\n    pass\n");
        assert!(broken.syntax_error.is_some());
    }
}
