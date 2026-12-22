//! One Python file's analysis, from one parse: the gdsfactory10 definitions it
//! declares (`@cell`, `@xsection`, `@materializer`) and the module names its
//! import statements name.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use ruff_python_ast::{
    visitor::{self, Visitor},
    Decorator, Expr, ModModule, Parameter, Parameters, PySourceType, Stmt, StmtImportFrom,
};
use ruff_python_parser::{parse_unchecked_source, Parsed};
use ruff_text_size::{Ranged, TextRange};

/// A parameter of a pcell, as written in the source.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Param {
    /// Parameter name.
    pub name: String,
    /// Annotation source text, if present.
    pub annotation: Option<String>,
    /// Default-value source text, if present.
    pub default: Option<String>,
    /// Whether this is a `*args`/`**kwargs` variadic, not a real parameter.
    pub variadic: bool,
}

/// A discovered `@cell` pcell.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Pcell {
    /// `module.qualname`, matching what `@cell` registers.
    pub name: String,
    /// The function's short name.
    pub function: String,
    /// Source file, relative to the project root.
    pub file: PathBuf,
    /// 1-based line of the decorator.
    pub line: usize,
    /// 1-based line of the function's last statement, inclusive (so a caret
    /// between `line` and `end_line` is inside this pcell).
    pub end_line: usize,
    /// The `symbol=` name from the `@cell` decorator, if any.
    pub symbol: Option<String>,
    /// The literal `schematic=` path on the `@cell` decorator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schematic: Option<String>,
    /// The function's code fingerprint, matching the Python SDK's: its
    /// module and the project modules it imports.
    pub code_hash: u64,
    /// Parameters, in signature order.
    pub params: Vec<Param>,
    /// Units explicitly stated for named parameters in the function docstring.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameter_units: BTreeMap<String, String>,
}

/// A discovered cross-section declaration: a `@gdsfactory.xsection`-decorated
/// zero-argument function.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CrossSectionDef {
    /// Qualified name (`module.function`), which becomes the profile's name.
    pub name: String,
    /// Source file, relative to the project root.
    pub file: PathBuf,
    /// 1-based line of the decorator.
    pub line: usize,
    /// 1-based line of the function's last statement, inclusive (so a caret
    /// between `line` and `end_line` is inside this factory).
    pub end_line: usize,
    /// The factory's code fingerprint, matching the Python SDK's.
    pub code_hash: u64,
    /// Parameters, in signature order.
    pub params: Vec<Param>,
}

/// A discovered routing materializer declaration: a
/// `@gdsfactory.materializer`-decorated function.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MaterializerDef {
    /// Qualified name (`module.function`), matching what `@materializer`
    /// registers.
    pub name: String,
    /// Source file, relative to the project root.
    pub file: PathBuf,
    /// 1-based line of the decorator.
    pub line: usize,
    /// 1-based line of the function's last statement, inclusive (so a caret
    /// between `line` and `end_line` is inside this factory).
    pub end_line: usize,
    /// The factory's code fingerprint, matching the Python SDK's.
    pub code_hash: u64,
    /// Parameters, in signature order.
    pub params: Vec<Param>,
    /// The routing domain the decorator declares (`"optical"`, `"electrical"`),
    /// as written. It replaces the cross-section gate for
    /// selection: the schematic picks a materializer by intent, not by the
    /// net's profile.
    ///
    pub domain: Option<String>,
    /// Whether the decorator declares the materializer can take a junction
    /// graph (`handles_junctions=True`), a **capability**.
    /// The editor checks it before realizing, so a non-capable materializer is
    /// refused a junction rather than producing one it cannot join.
    ///
    pub handles_junctions: bool,
}

/// A port a model declares: its name and, when given, the
/// schematic stub as written — the source text of the value, which gdsfactory10
/// records and draws but never interprets.
///
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelPort {
    /// Port name, the mapping's key.
    pub name: String,
    /// The declared stub, as source text (`(0, 0, 180)`), or `None` when the
    /// value was not a literal gdsfactory10 can record.
    pub placement: Option<String>,
}

/// A discovered `@gdsfactory.model` declaration: a marker-decorated
/// function an engine evaluates.
///
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelDef {
    /// Qualified name (`module.qualname`, or the `name=` override), the model's
    /// identity.
    pub name: String,
    /// The function's short name.
    pub function: String,
    /// The engine whose model convention the function follows (`sox` by
    /// default).
    pub engine: String,
    /// Explicit placed-source quantity from `source=`, independent of its function name.
    pub source: Option<String>,
    /// Source file, relative to the project root.
    pub file: PathBuf,
    /// 1-based line of the decorator.
    pub line: usize,
    /// 1-based line of the function's last statement, inclusive.
    pub end_line: usize,
    /// The function's code fingerprint, matching the Python SDK's.
    pub code_hash: u64,
    /// Parameters, in signature order.
    pub params: Vec<Param>,
    /// Cells the model links itself to, from `cells=[...]` (full or short
    /// names), in source order.
    pub cells: Vec<String>,
    /// Ports the model declares, from `ports={...}`, in source order.
    pub ports: Vec<ModelPort>,
    /// The embedded SVG symbol the model draws, from `symbol=...`.
    pub symbol: Option<String>,
}

/// What one parse of a file gives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Analysis {
    /// The `@cell` pcells, in source order. Their `code_hash` is the
    /// per-function hash; a scan replaces it with the module's fingerprint.
    pub pcells: Vec<Pcell>,
    /// The `@xsection` factories, in source order.
    pub cross_sections: Vec<CrossSectionDef>,
    /// The `@materializer` factories, in source order.
    pub materializers: Vec<MaterializerDef>,
    /// The `@gdsfactory.model` declarations, in source order.
    pub models: Vec<ModelDef>,
    /// The dotted names its import statements name, wherever they sit
    /// (relative imports resolved against its package); none when the file
    /// has a syntax error.
    pub imports: Vec<String>,
    /// The names the module's own top-level source binds with `def`, `class` or
    /// an assignment: what a re-export of it, or an attribute read on it,
    /// resolves to.
    ///
    pub defined: BTreeSet<String>,
    /// Explicit `from <source> import <name>` re-exports, both dotted-resolved,
    /// so an attribute read can be traced to the module that defines it.
    pub re_exports: Vec<(String, String)>,
    /// `from <source> import *` re-exports (the source module), so a symbol a
    /// star re-exports can still be traced.
    pub star_exports: Vec<String>,
    /// `<module>.<name>` reads on an imported module handle (`import X as
    /// handle`), as `(X, name)`: what the module actually uses of `X`.
    pub symbol_reads: Vec<(String, String)>,
    /// A top-level TECH binding. Imports preserve their original declaration.
    pub technology: Option<crate::Bound>,
    /// Direct syntactic edges, including unused aliases. Unlike a fingerprint,
    /// technology inference follows an import even before a name is read.
    pub technology_imports: Vec<String>,
    /// The layer **names** its source spells, as `layer*=` keyword values: a
    /// cell's `layer="WG"`, a cross-section's `layer_slab="SLAB90"`, a pin's
    /// `layer="PORT"`. Nothing is resolved - the map is where a name means
    /// something - but a rename can find the
    /// definitions that say the name, pins included.
    ///
    pub layer_names: BTreeSet<String>,
    /// Whether the module declares a `LayerMap` at top level (`LAYER = LayerMap(...)`
    /// or `class LAYER(LayerMap):`).
    pub has_layer_map: bool,
    /// Whether the module declares any tech structure (`LayerMap`, `LayerStack`,
    /// or `LayerViews`).
    pub has_tech: bool,
    /// The syntax error, when the file has one: its first error by line and
    /// how many more. The definitions are what the parser recovered.
    pub syntax_error: Option<String>,
}

/// Analyzes the source of the file at `path` under `root`: one lenient parse
/// (ruff recovers at statement boundaries, so a broken function does not hide
/// the rest of the file). `path` may be absolute or relative to `root`.
#[must_use]
pub fn analyze(root: &Path, path: &Path, source: &str) -> Analysis {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let module = module_name(root, path);
    let file = path.strip_prefix(root).unwrap_or(path).to_owned();
    let mut analysis = Analysis::default();
    collect(
        source,
        &module,
        "",
        parsed.suite(),
        &file,
        &mut analysis.pcells,
    );
    collect_cross_sections(
        source,
        &module,
        "",
        parsed.suite(),
        &file,
        &mut analysis.cross_sections,
    );
    collect_materializers(
        source,
        &module,
        "",
        parsed.suite(),
        &file,
        &mut analysis.materializers,
    );
    collect_models(
        source,
        &module,
        "",
        parsed.suite(),
        &file,
        &mut analysis.models,
    );
    // A file with a parse error names no imports, as a strict parse would
    // reject it; a version-related problem alone does not stop them.
    if !parsed.has_invalid_syntax() {
        let facts = facts(parsed.suite(), &posix(&file));
        analysis.technology_imports = facts.technology_imports;
        analysis.imports = facts.imports;
        analysis.defined = facts.defined;
        analysis.re_exports = facts.re_exports;
        analysis.star_exports = facts.star_exports;
        analysis.symbol_reads = facts.symbol_reads;
    }
    if source.contains("TECH") {
        analysis.technology = crate::bindings::technology_binding(parsed.suite(), &posix(&file));
    }
    if parsed.has_syntax_errors() {
        analysis.syntax_error = Some(parse_message(source, &parsed));
    }
    // The layer names the source spells, so a rename can find the definitions
    // that say one.
    analysis.layer_names = layer_names_in_suite(parsed.suite());
    analysis.has_layer_map = suite_declares_kind(parsed.suite(), "LayerMap");
    analysis.has_tech = analysis.has_layer_map
        || suite_declares_kind(parsed.suite(), "LayerStack")
        || suite_declares_kind(parsed.suite(), "LayerViews");
    analysis
}

/// The module names `content` (the file at `relative`, `/`-separated) imports
/// and reads; none when it is not UTF-8 or has a syntax error.
#[must_use]
pub fn named_imports(relative: &str, content: &[u8]) -> Vec<String> {
    content_facts(relative, content).imports
}

/// One module's [`ModuleFacts`] from its bytes (the in-memory source).
#[must_use]
pub fn content_facts(relative: &str, content: &[u8]) -> ModuleFacts {
    let Ok(source) = std::str::from_utf8(content) else {
        return ModuleFacts::default();
    };
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    if parsed.has_invalid_syntax() {
        return ModuleFacts::default();
    }
    facts(parsed.suite(), relative)
}

/// What one module's source tells the fingerprint about it.
///
#[derive(Default, Clone, Debug)]
pub struct ModuleFacts {
    /// Import targets without synthetic parent edges.
    pub technology_imports: Vec<String>,
    /// The dotted names its import statements name (see [`Analysis::imports`]).
    pub imports: Vec<String>,
    /// The names its own top level binds (see [`Analysis::defined`]).
    pub defined: BTreeSet<String>,
    /// Its explicit re-exports (see [`Analysis::re_exports`]).
    pub re_exports: Vec<(String, String)>,
    /// Its star re-exports (see [`Analysis::star_exports`]).
    pub star_exports: Vec<String>,
    /// The attributes it reads on imported module handles (see
    /// [`Analysis::symbol_reads`]).
    pub symbol_reads: Vec<(String, String)>,
}

/// One module's [`ModuleFacts`] from its parsed top level.
#[must_use]
pub fn facts(body: &[Stmt], relative: &str) -> ModuleFacts {
    let aliases = module_aliases(body, relative);
    let (reads, symbol_reads) = code_reads(body, &aliases);
    let mut facts = ModuleFacts {
        symbol_reads: symbol_reads.clone(),
        defined: defined_names(body),
        ..ModuleFacts::default()
    };
    collect_imports(body, relative, &reads, &symbol_reads, &mut facts, true);
    // A module handle's attribute reads are the symbols it uses of that
    // module, resolved like a `from module import name`.
    let attribute_imports: Vec<String> = symbol_reads
        .iter()
        .map(|(module, name)| format!("{module}.{name}"))
        .collect();
    facts.imports.extend(attribute_imports);
    facts
}

/// The names the top level binds with `def`, `class` or an assignment.
fn defined_names(body: &[Stmt]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for stmt in body {
        match stmt {
            Stmt::FunctionDef(function) => {
                out.insert(function.name.to_string());
            }
            Stmt::ClassDef(class) => {
                out.insert(class.name.to_string());
            }
            Stmt::Assign(assign) => {
                for target in &assign.targets {
                    if let Expr::Name(name) = target {
                        out.insert(name.id.to_string());
                    }
                }
            }
            Stmt::AnnAssign(assign) => {
                if let Expr::Name(name) = assign.target.as_ref() {
                    out.insert(name.id.to_string());
                }
            }
            _ => {}
        }
    }
    out
}

/// Imported handles, anywhere in the file: bound name -> absolute import target.
/// A `from` target can be a module or an object; symbol resolution determines
/// which, so attribute reads work without expanding a package's re-exports.
fn module_aliases(body: &[Stmt], relative: &str) -> BTreeMap<String, String> {
    struct Aliases<'a>(BTreeMap<String, String>, &'a str);
    impl<'a> Visitor<'a> for Aliases<'_> {
        // Imports are statements; their expressions hold no bindings.
        fn visit_expr(&mut self, _expr: &'a Expr) {}

        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::Import(import) = stmt {
                for alias in &import.names {
                    if let Some(asname) = &alias.asname {
                        self.0.insert(asname.to_string(), alias.name.to_string());
                    } else {
                        // A plain `import a.b` binds `a`; its attributes are
                        // read through that name. `import gdsfactory` therefore
                        // makes `gdsfactory.cross_section.X` a read on `gdsfactory`.
                        let name = alias.name.to_string();
                        let top = name.split('.').next().unwrap_or(&name).to_owned();
                        self.0.insert(top.clone(), top);
                    }
                }
            }
            if let Stmt::ImportFrom(import) = stmt {
                if let Some(base) = from_import_base(import, self.1) {
                    for alias in &import.names {
                        if alias.name.as_str() != "*" {
                            let bound = alias.asname.as_ref().unwrap_or(&alias.name);
                            let target = if base.is_empty() {
                                alias.name.to_string()
                            } else {
                                format!("{base}.{}", alias.name)
                            };
                            self.0.insert(bound.to_string(), target);
                        }
                    }
                }
            }
            visitor::walk_stmt(self, stmt);
        }
    }
    let mut aliases = Aliases(BTreeMap::new(), relative);
    for stmt in body {
        aliases.visit_stmt(stmt);
    }
    aliases.0
}

/// The names the code in `body` reads (a name loaded anywhere, nested code
/// included), and the `<module>.<name>` reads on imported module handles, as
/// `(module, name)`. One walk of the syntax tree collects both.
fn code_reads<'a>(
    body: &'a [Stmt],
    aliases: &BTreeMap<String, String>,
) -> (HashSet<&'a str>, Vec<(String, String)>) {
    struct Reads<'a, 'b> {
        aliases: &'a BTreeMap<String, String>,
        names: HashSet<&'b str>,
        out: Vec<(String, String)>,
    }
    impl<'a, 'b> Visitor<'b> for Reads<'a, 'b> {
        fn visit_expr(&mut self, expr: &'b Expr) {
            match expr {
                Expr::Name(name) => {
                    if matches!(name.ctx, ruff_python_ast::ExprContext::Load) {
                        self.names.insert(name.id.as_str());
                    }
                }
                Expr::Attribute(_) => {
                    // The whole chain from the handle: `gdsfactory.cross_section.X`
                    // names symbol `X` on module `gdsfactory.cross_section`, not
                    // `cross_section` on `gdsfactory`. The resolver peels the longest
                    // module prefix off the recorded name.
                    let mut attributes: Vec<&str> = Vec::new();
                    let mut node = expr;
                    while let Expr::Attribute(attribute) = node {
                        attributes.push(attribute.attr.as_str());
                        node = attribute.value.as_ref();
                    }
                    attributes.reverse();
                    match node {
                        Expr::Name(name) => {
                            if let Some(module) = self.aliases.get(name.id.as_str()) {
                                self.out.push((module.clone(), attributes.join(".")));
                            }
                            if matches!(name.ctx, ruff_python_ast::ExprContext::Load) {
                                self.names.insert(name.id.as_str());
                            }
                        }
                        other => self.visit_expr(other),
                    }
                }
                _ => visitor::walk_expr(self, expr),
            }
        }
    }
    let mut reads = Reads {
        aliases,
        names: HashSet::new(),
        out: Vec::new(),
    };
    for stmt in body {
        reads.visit_stmt(stmt);
    }
    // `a.b` names the deepest read, not its prefixes: sorted, a deeper read
    // follows its prefix directly because `.` sorts below every identifier
    // character. Comparing neighbours keeps the filter linear.
    let mut out = reads.out;
    out.sort();
    out.dedup();
    let deeper = |(module, name): &(String, String), next: Option<&(String, String)>| {
        next.is_some_and(|(next_module, other)| {
            next_module == module
                && other.len() > name.len()
                && other.starts_with(name.as_str())
                && other.as_bytes()[name.len()] == b'.'
        })
    };
    let out = (0..out.len())
        .filter(|&index| !deeper(&out[index], out.get(index + 1)))
        .map(|index| out[index].clone())
        .collect();
    (reads.names, out)
}

/// Whether `source` declares a top-level name for `kind` — the structural rule,
/// generalised to a project's whole tech (its layer
/// map, its stack, its views) — as a call
/// (`LAYER = LayerMap(...)`) or as gdsfactory9's class body
/// (`class LAYER(LayerMap): …`).
///
/// A module that only re-exports (`from myproject.tech import LAYER`) has no
/// declaration of its own in its source, so it does not match: the declaration
/// is answered where it is made.
///
#[must_use]
pub fn declaration_in(source: &str, kind: &str) -> bool {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    suite_declares_kind(parsed.suite(), kind)
}

fn suite_declares_kind(suite: &[Stmt], kind: &str) -> bool {
    suite.iter().any(|statement| match statement {
        // gdsfactory9's class form: `class LAYER(LayerMap):`. The base is
        // read by name, so an aliased base hides the declaration as an aliased
        // callee does.
        Stmt::ClassDef(class) => class
            .bases()
            .iter()
            .any(|base| callable_name(base).is_some_and(|name| name.contains(kind))),
        Stmt::Assign(assign) => names_kind_call(&assign.value, kind),
        Stmt::AnnAssign(assign) => assign
            .value
            .as_deref()
            .is_some_and(|value| names_kind_call(value, kind)),
        _ => false,
    })
}

/// Whether `value` is a call whose callee is named for `kind`.
fn names_kind_call(value: &Expr, kind: &str) -> bool {
    let Expr::Call(call) = value else {
        return false;
    };
    callable_name(call.func.as_ref()).is_some_and(|name| name.contains(kind))
}

/// Whether `source` binds a layer map, as [`declaration_in`] with the kind this
/// crate first needed.
#[must_use]
pub fn layer_map_in(source: &str) -> bool {
    declaration_in(source, "LayerMap")
}

/// A root-relative path, `/`-separated.
fn posix(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Names the first syntax error by line, and counts the rest.
pub(crate) fn parse_message(source: &str, parsed: &Parsed<ModModule>) -> String {
    let errors = parsed.errors();
    let Some(first) = errors.first() else {
        return "the parser reported a problem it did not describe".to_owned();
    };
    let offset = first.location.start().to_usize().min(source.len());
    let head = source.get(..offset).unwrap_or_default();
    let line = 1 + head.bytes().filter(|byte| *byte == b'\n').count();
    let more = errors.len() - 1;
    if more == 0 {
        format!("line {line}: {first}")
    } else {
        format!("line {line}: {first} (+{more} more)")
    }
}

/// Recursively collects `@gdsfactory.xsection`-decorated functions.
fn collect_cross_sections(
    source: &str,
    module: &str,
    prefix: &str,
    stmts: &[Stmt],
    file: &Path,
    out: &mut Vec<CrossSectionDef>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(function) => {
                if is_cross_section_decorated(&function.decorator_list) {
                    let name = if prefix.is_empty() {
                        format!("{module}.{}", function.name)
                    } else {
                        format!("{module}.{prefix}.{}", function.name)
                    };
                    out.push(CrossSectionDef {
                        name,
                        file: file.to_owned(),
                        line: line_of(source, function.range.start().to_u32()),
                        end_line: line_of(source, function.range.end().to_u32()),
                        code_hash: cell_code_hash(source, function),
                        params: managed_parameters(source, stmts, function),
                    });
                }
            }
            Stmt::ClassDef(class) => {
                let nested = if prefix.is_empty() {
                    class.name.to_string()
                } else {
                    format!("{prefix}.{}", class.name)
                };
                collect_cross_sections(source, module, &nested, &class.body, file, out);
            }
            _ => {}
        }
    }
}

/// Recursively collects `@gdsfactory.materializer`-decorated functions.
fn collect_materializers(
    source: &str,
    module: &str,
    prefix: &str,
    stmts: &[Stmt],
    file: &Path,
    out: &mut Vec<MaterializerDef>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(function) => {
                if is_materializer_decorated(&function.decorator_list) {
                    let name = if prefix.is_empty() {
                        format!("{module}.{}", function.name)
                    } else {
                        format!("{module}.{prefix}.{}", function.name)
                    };
                    out.push(MaterializerDef {
                        name,
                        file: file.to_owned(),
                        line: line_of(source, function.range.start().to_u32()),
                        end_line: line_of(source, function.range.end().to_u32()),
                        code_hash: cell_code_hash(source, function),
                        params: materializer_parameters(source, stmts, function),
                        domain: materializer_domain(source, &function.decorator_list),
                        handles_junctions: materializer_handles_junctions(
                            source,
                            &function.decorator_list,
                        ),
                    });
                }
            }
            Stmt::ClassDef(class) => {
                let nested = if prefix.is_empty() {
                    class.name.to_string()
                } else {
                    format!("{prefix}.{}", class.name)
                };
                collect_materializers(source, module, &nested, &class.body, file, out);
            }
            _ => {}
        }
    }
}

/// Recursively collects `@gdsfactory.model`-decorated functions.
///
fn collect_models(
    source: &str,
    module: &str,
    prefix: &str,
    stmts: &[Stmt],
    file: &Path,
    out: &mut Vec<ModelDef>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(function) => {
                if is_model_decorated(&function.decorator_list) {
                    let default = if prefix.is_empty() {
                        format!("{module}.{}", function.name)
                    } else {
                        format!("{module}.{prefix}.{}", function.name)
                    };
                    let decorator = model_decorator(&function.decorator_list);
                    out.push(ModelDef {
                        name: decorator
                            .and_then(|expr| model_keyword(expr, "name"))
                            .and_then(string_literal)
                            .unwrap_or(default),
                        function: function.name.to_string(),
                        engine: decorator
                            .and_then(|expr| model_keyword(expr, "engine"))
                            .and_then(string_literal)
                            .unwrap_or_else(|| "circulox".to_owned()),
                        source: decorator
                            .and_then(|expr| model_keyword(expr, "source"))
                            .and_then(string_literal),
                        file: file.to_owned(),
                        line: line_of(source, function.range.start().to_u32()),
                        end_line: line_of(source, function.range.end().to_u32()),
                        code_hash: cell_code_hash(source, function),
                        params: parameters(source, &function.parameters),
                        cells: decorator
                            .and_then(|expr| model_keyword(expr, "cells"))
                            .map(string_sequence)
                            .unwrap_or_default(),
                        ports: decorator
                            .and_then(|expr| model_keyword(expr, "ports"))
                            .map(|expr| model_ports(source, expr))
                            .unwrap_or_default(),
                        symbol: model_symbol(&function.decorator_list),
                    });
                }
            }
            Stmt::ClassDef(class) => {
                let nested = if prefix.is_empty() {
                    class.name.to_string()
                } else {
                    format!("{prefix}.{}", class.name)
                };
                collect_models(source, module, &nested, &class.body, file, out);
            }
            _ => {}
        }
    }
}

/// The models in a source string, as if it were the file at `path` (relative to
/// `root`).
///
#[must_use]
pub fn models_in(root: &Path, path: &Path, source: &str) -> Vec<ModelDef> {
    analyze(root, path, source).models
}

/// The pcells in a source string, as if it were the file at `path` (relative to
/// `root`). Lets an editor map a caret to a pcell from the buffer it is editing,
/// rather than the possibly staler on-disk scan. A buffer caught mid-edit still
/// yields the pcells that parse. Their `code_hash` is the
/// per-function hash of the buffer, not the module fingerprint: locating a
/// pcell does not read the rest of the project.
#[must_use]
pub fn pcells_in(root: &Path, path: &Path, source: &str) -> Vec<Pcell> {
    analyze(root, path, source).pcells
}

/// The cross-section factories in a source string, as if it were the file at
/// `path` (relative to `root`). Lets an editor map a caret to a factory from the
/// buffer it is editing, rather than the possibly staler on-disk scan. A buffer
/// caught mid-edit still yields the factories that parse.
#[must_use]
pub fn cross_sections_in(root: &Path, path: &Path, source: &str) -> Vec<CrossSectionDef> {
    analyze(root, path, source).cross_sections
}

/// The materializer factories in a source string, as if it were the file at
/// `path` (relative to `root`). Lets an editor map a caret to a factory from the
/// buffer it is editing, rather than the possibly staler on-disk scan.
#[must_use]
pub fn materializers_in(root: &Path, path: &Path, source: &str) -> Vec<MaterializerDef> {
    analyze(root, path, source).materializers
}

/// Recursively collects `@cell`-decorated functions, tracking class nesting.
fn collect(
    source: &str,
    module: &str,
    prefix: &str,
    stmts: &[Stmt],
    file: &Path,
    out: &mut Vec<Pcell>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::FunctionDef(function) => {
                if is_cell_decorated(&function.decorator_list) {
                    let name = if prefix.is_empty() {
                        format!("{module}.{}", function.name)
                    } else {
                        format!("{module}.{prefix}.{}", function.name)
                    };
                    let params = managed_parameters(source, stmts, function);
                    let parameter_units = documented_parameter_units(&function.body, &params);
                    out.push(Pcell {
                        name,
                        function: function.name.to_string(),
                        file: file.to_owned(),
                        line: line_of(source, function.range.start().to_u32()),
                        end_line: line_of(source, function.range.end().to_u32()),
                        symbol: decorator_string(&function.decorator_list, "cell", "symbol"),
                        schematic: decorator_string(&function.decorator_list, "cell", "schematic"),
                        code_hash: cell_code_hash(source, function),
                        params,
                        parameter_units,
                    });
                }
            }
            Stmt::ClassDef(class) => {
                let nested = if prefix.is_empty() {
                    class.name.to_string()
                } else {
                    format!("{prefix}.{}", class.name)
                };
                collect(source, module, &nested, &class.body, file, out);
            }
            _ => {}
        }
    }
}

/// Reads named entries in an indented `Args:` section of the function's docstring.
fn documented_parameter_units(body: &[Stmt], params: &[Param]) -> BTreeMap<String, String> {
    let Some(Stmt::Expr(statement)) = body.first() else {
        return BTreeMap::new();
    };
    let Expr::StringLiteral(docstring) = statement.value.as_ref() else {
        return BTreeMap::new();
    };
    let indent = |line: &str| line.len() - line.trim_start().len();
    let mut lines = docstring.value.to_str().lines();
    let Some(heading) =
        lines.find(|line| matches!(line.trim(), "Args:" | "Arguments:" | "Parameters:"))
    else {
        return BTreeMap::new();
    };
    let mut entries = lines
        .filter(|line| !line.trim().is_empty())
        .take_while(|line| indent(line) > indent(heading))
        .peekable();
    let Some(entry_indent) = entries.peek().map(|line| indent(line)) else {
        return BTreeMap::new();
    };
    let mut descriptions = BTreeMap::<&str, String>::new();
    let mut current = None;
    for line in entries {
        let line_indent = indent(line);
        if line_indent < entry_indent {
            break;
        }
        if line_indent == entry_indent {
            current = line
                .trim()
                .split_once(':')
                .and_then(|(label, description)| {
                    let name = label.split(['(', '[']).next()?.trim();
                    if params
                        .iter()
                        .any(|param| param.name == name && !param.variadic)
                    {
                        let text = descriptions.entry(name).or_default();
                        text.push(' ');
                        text.push_str(&label[name.len()..]);
                        text.push(' ');
                        text.push_str(description);
                        Some(name)
                    } else {
                        None
                    }
                });
        } else if let Some(text) = current.and_then(|name| descriptions.get_mut(name)) {
            text.push(' ');
            text.push_str(line.trim());
        }
    }
    descriptions
        .into_iter()
        .filter_map(|(name, description)| {
            let unit = documented_unit(&description)?;
            Some((name.to_owned(), unit.to_owned()))
        })
        .collect()
}

/// A recognized unit follows `in` or occupies a full pair of brackets.
/// A description with conflicting declarations contributes no unit.
fn documented_unit(description: &str) -> Option<&str> {
    let words = description
        .split(|c: char| {
            c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | ',' | '.' | ';' | ':')
        })
        .filter(|word| !word.is_empty());
    let prose = words
        .clone()
        .zip(words.clone().skip(1))
        .filter_map(|(before, unit)| before.eq_ignore_ascii_case("in").then_some(unit));
    let bracketed = description
        .match_indices(['(', '['])
        .filter_map(|(index, open)| {
            let close = if open == "(" { ')' } else { ']' };
            let (unit, _) = description[index + 1..].split_once(close)?;
            Some(unit.trim())
        });
    let mut declared = prose.chain(bracketed).filter_map(canonical_unit);
    let first = declared.next()?;
    // Both units in "in nm or µm" are part of the declaration.
    let alternatives = words
        .clone()
        .zip(words.skip(1))
        .filter_map(|(before, unit)| {
            (before.eq_ignore_ascii_case("or") || before.eq_ignore_ascii_case("and"))
                .then_some(unit)
        })
        .filter_map(canonical_unit);
    declared
        .chain(alternatives)
        .all(|unit| unit == first)
        .then_some(first)
}

fn canonical_unit(unit: &str) -> Option<&str> {
    match unit {
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" | "micrometre"
        | "micrometres" => Some("µm"),
        "deg" | "degree" | "degrees" | "°" => Some("°"),
        "rad" | "radian" | "radians" => Some("rad"),
        "ohm" | "ohms" | "Ω" => Some("Ω"),
        "us" | "µs" | "μs" => Some("µs"),
        "nm" | "mm" | "cm" | "m" | "fs" | "ps" | "ns" | "ms" | "s" | "Hz" | "kHz" | "MHz"
        | "GHz" | "THz" | "dB" | "dBm" | "dB/cm" | "dB/m" | "V" | "mV" | "A" | "mA" | "W"
        | "mW" => Some(unit),
        _ => None,
    }
}

/// The pcell's code hash, matching the Python SDK's `_code_hash`: blake2b of
/// `inspect.getsource(func)` (from the first decorator to the end of the
/// function, including its trailing newline), 8-byte little-endian digest.
fn cell_code_hash(source: &str, function: &ruff_python_ast::StmtFunctionDef) -> u64 {
    use blake2::digest::consts::U8;
    use blake2::{Blake2b, Digest};

    let bytes = source.as_bytes();
    let start = function
        .decorator_list
        .first()
        .map_or(function.range.start(), |decorator| decorator.range.start());
    let mut start = start.to_usize();
    while start > 0 && bytes[start - 1] != b'\n' {
        start -= 1;
    }
    let mut end = function.range.end().to_usize();
    while end < bytes.len() && bytes[end] != b'\n' {
        end += 1;
    }
    if end < bytes.len() {
        end += 1;
    }
    let digest = Blake2b::<U8>::digest(&bytes[start..end]);
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest);
    u64::from_le_bytes(out)
}

/// Whether any decorator names `cell`.
fn is_cell_decorated(decorators: &[Decorator]) -> bool {
    decorators
        .iter()
        .any(|decorator| callable_name(&decorator.expression).as_deref() == Some("cell"))
}

/// Whether any decorator names `xsection`.
fn is_cross_section_decorated(decorators: &[Decorator]) -> bool {
    decorators
        .iter()
        .any(|decorator| callable_name(&decorator.expression).as_deref() == Some("xsection"))
}

/// A declaration or literal call rejected by a managed numeric signature.
/// Offsets index the supplied (possibly unsaved) UTF-8 source, not a disk file.
#[derive(Debug)]
pub struct ContractDiagnostic {
    /// Byte range of the function name or call.
    pub offsets: std::ops::Range<usize>,
    /// Qualified by the local function name.
    pub message: String,
}

/// Check managed definitions and direct module-level calls without executing
/// Python. Leave dynamic arguments, star-unpacking and unknown callees to Python.
pub fn contract_diagnostics(source: &str) -> Vec<ContractDiagnostic> {
    use crate::{contract::literal, Contract};
    let mut diagnostics = Vec::new();
    if !source.contains("Annotated") && !source.contains("expr") {
        return diagnostics;
    }
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    if !parsed.errors().is_empty() {
        return diagnostics;
    }
    let mut signatures = BTreeMap::new();
    let mut report = |range: TextRange, name: &str, error: String| {
        diagnostics.push(ContractDiagnostic {
            offsets: range.start().to_usize()..range.end().to_usize(),
            message: format!("{name}: {error}"),
        });
    };
    for stmt in parsed.suite() {
        let expr = match stmt {
            Stmt::FunctionDef(f) => {
                let name = f.name.as_str();
                signatures.remove(name);
                let decorators = &f.decorator_list;
                let params = if is_materializer_decorated(decorators) {
                    materializer_parameters(source, parsed.suite(), f)
                } else if is_cell_decorated(decorators)
                    || is_cross_section_decorated(decorators)
                    || decorators.iter().any(|d| {
                        matches!(
                            source_text(source, d.expression.range()).as_str(),
                            "gf.validate" | "gdsfactory.validate"
                        )
                    })
                {
                    managed_parameters(source, parsed.suite(), f)
                } else {
                    continue;
                };
                match Contract::compile(&params) {
                    Err(e) => report(f.name.range(), name, e),
                    Ok(contract) if !contract.is_empty() => {
                        signatures.insert(name, (params, contract));
                    }
                    _ => {}
                }
                continue;
            }
            Stmt::Expr(e) => e.value.as_ref(),
            Stmt::Assign(a) => {
                for target in &a.targets {
                    if let Expr::Name(n) = target {
                        signatures.remove(n.id.as_str());
                    }
                }
                a.value.as_ref()
            }
            _ => continue,
        };
        let Expr::Call(call) = expr else { continue };
        let Expr::Name(n) = call.func.as_ref() else {
            continue;
        };
        let Some((params, contract)) = signatures.get(n.id.as_str()) else {
            continue;
        };
        let arguments = &call.arguments;
        if arguments.args.len() > params.len() || params.iter().any(|p| p.variadic) {
            continue;
        }
        let positional = arguments
            .args
            .iter()
            .zip(params)
            .map(|(v, p)| Some((p.name.as_str(), literal(v)?)));
        let keywords = arguments
            .keywords
            .iter()
            .map(|kw| Some((kw.arg.as_ref()?.as_str(), literal(&kw.value)?)));
        let Some(values) = positional.chain(keywords).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let mut provided = gdsf_types::Params::new();
        for (key, value) in values {
            provided.set(key, value);
        }
        if let Err(e) = contract.resolve(&provided) {
            report(call.range(), n.id.as_str(), e);
        }
    }
    diagnostics
}

fn managed_parameters(
    source: &str,
    stmts: &[Stmt],
    function: &ruff_python_ast::StmtFunctionDef,
) -> Vec<Param> {
    let mut params = parameters(source, &function.parameters);
    crate::contract::expand_aliases(source, stmts, function, &mut params);
    params
}

/// The **config** parameters a materializer declares. The
/// new shape is `(c, spines, **config)`: the first two are the materialization
/// inputs, not config, so they are not offered as editable parameters. A legacy
/// shape (no `c`/`spines`) is taken as written.
///
fn materializer_parameters(
    source: &str,
    stmts: &[Stmt],
    function: &ruff_python_ast::StmtFunctionDef,
) -> Vec<Param> {
    let mut params = managed_parameters(source, stmts, function);
    if params.len() >= 2
        && matches!(params[0].name.as_str(), "c" | "component")
        && matches!(params[1].name.as_str(), "spines" | "spine")
    {
        params.drain(0..2);
    }
    params
}

fn is_materializer_decorated(decorators: &[Decorator]) -> bool {
    decorators
        .iter()
        .any(|decorator| callable_name(&decorator.expression).as_deref() == Some("materializer"))
}

/// The value of a keyword on a `@materializer(...)` decorator, if present.
fn materializer_keyword<'a>(decorators: &'a [Decorator], name: &str) -> Option<&'a Expr> {
    let Some(Expr::Call(call)) = decorators.iter().find_map(|decorator| {
        (callable_name(&decorator.expression).as_deref() == Some("materializer"))
            .then_some(&decorator.expression)
    }) else {
        return None;
    };
    call.arguments.keywords.iter().find_map(|keyword| {
        (keyword.arg.as_ref().map(|id| id.id.to_string()).as_deref() == Some(name))
            .then_some(&keyword.value)
    })
}

/// The `domain=` a `@gdsfactory.materializer(...)` declares: a string literal's value,
/// or a bare name/dotted path as written.
fn materializer_domain(source: &str, decorators: &[Decorator]) -> Option<String> {
    Some(match materializer_keyword(decorators, "domain")? {
        Expr::StringLiteral(text) => text.value.to_str().to_owned(),
        other => source_text(source, other.range()),
    })
}

/// Whether a `@gdsfactory.materializer(handles_junctions=True)` decorator is present.
fn materializer_handles_junctions(source: &str, decorators: &[Decorator]) -> bool {
    match materializer_keyword(decorators, "handles_junctions") {
        Some(Expr::BooleanLiteral(literal)) => literal.value,
        Some(other) => source_text(source, other.range()).eq_ignore_ascii_case("true"),
        None => false,
    }
}

/// Whether any decorator names `model`.
///
fn is_model_decorated(decorators: &[Decorator]) -> bool {
    decorators
        .iter()
        .any(|decorator| callable_name(&decorator.expression).as_deref() == Some("model"))
}

/// The `@gdsfactory.model(...)` decorator expression, if present.
fn model_decorator(decorators: &[Decorator]) -> Option<&Expr> {
    decorators.iter().find_map(|decorator| {
        (callable_name(&decorator.expression).as_deref() == Some("model"))
            .then_some(&decorator.expression)
    })
}

/// The layer **names** a source spells, as `layer*=` keyword values (a string
/// literal, or a list/tuple of them): `layer="WG"`, `layer_slab="SLAB90"`, a
/// pin's `layer="PORT"`. Nothing is resolved - the map is where a name means
/// something - but a rename can find the definitions
/// whose source says the name, pins included.
///
#[must_use]
pub fn layer_names_in(source: &str) -> BTreeSet<String> {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    layer_names_in_suite(parsed.suite())
}

fn layer_names_in_suite(suite: &[Stmt]) -> BTreeSet<String> {
    struct Names(BTreeSet<String>);
    impl<'a> Visitor<'a> for Names {
        /// A definition may *declare* the layers it draws on as `layer*=`
        /// parameter defaults (`def rib(layer="WG", layer_slab="SLAB90")`),
        /// which is how a cross-section names them, so the signature counts
        /// too.
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::FunctionDef(def) = stmt {
                collect_layer_defaults(&def.parameters, &mut self.0);
            }
            visitor::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(call) = expr {
                self.0.extend(layer_keywords(call));
            }
            visitor::walk_expr(self, expr);
        }
    }
    let mut names = Names(BTreeSet::new());
    for statement in suite {
        names.visit_stmt(statement);
    }
    names.0
}

/// The layer names each **function** in the source spells, by the function's own
/// name: its signature's `layer*=` defaults and every `layer*=` keyword its body
/// uses. Per function, so a cell that draws on `WG` is told apart from the
/// neighbour in the same file that draws on `M1` - the reach names definitions,
/// not files.
///
#[must_use]
pub fn layers_by_function(source: &str) -> BTreeMap<String, BTreeSet<String>> {
    /// The `layer*=` names a statement's expressions spell.
    fn in_statement(statement: &Stmt) -> BTreeSet<String> {
        struct Calls(BTreeSet<String>);
        impl<'a> Visitor<'a> for Calls {
            fn visit_expr(&mut self, expr: &'a Expr) {
                if let Expr::Call(call) = expr {
                    self.0.extend(layer_keywords(call));
                }
                visitor::walk_expr(self, expr);
            }
        }
        let mut calls = Calls(BTreeSet::new());
        calls.visit_stmt(statement);
        calls.0
    }

    struct Functions(BTreeMap<String, BTreeSet<String>>);
    impl<'a> Visitor<'a> for Functions {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if let Stmt::FunctionDef(def) = stmt {
                let mut names = BTreeSet::new();
                collect_layer_defaults(&def.parameters, &mut names);
                for statement in &def.body {
                    names.extend(in_statement(statement));
                }
                self.0
                    .entry(def.name.id.to_string())
                    .or_default()
                    .extend(names);
            }
            visitor::walk_stmt(self, stmt);
        }
    }
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut functions = Functions(BTreeMap::new());
    for statement in parsed.suite() {
        functions.visit_stmt(statement);
    }
    functions.0
}

/// The `layer*=` keyword values of a call.
fn layer_keywords(call: &ruff_python_ast::ExprCall) -> Vec<String> {
    let mut out = Vec::new();
    for keyword in call.arguments.keywords.iter() {
        let is_layer = keyword.arg.as_ref().is_some_and(|id| {
            let name = id.id.as_str();
            name == "layer" || name.starts_with("layer_")
        });
        if is_layer {
            out.extend(layer_strings(&keyword.value));
        }
    }
    out
}

/// The `layer*=` parameter defaults a signature declares.
fn collect_layer_defaults(parameters: &Parameters, out: &mut BTreeSet<String>) {
    for parameter in parameters.iter() {
        let name = parameter.name().as_str();
        if name == "layer" || name.starts_with("layer_") {
            if let Some(default) = parameter.default() {
                out.extend(layer_strings(default));
            }
        }
    }
}

/// The layer names a spec expression spells: a string literal, or a list/tuple
/// of them (`layer=("WG", "SLAB90")`).
fn layer_strings(expression: &Expr) -> Vec<String> {
    match expression {
        Expr::StringLiteral(text) => vec![text.value.to_str().to_owned()],
        Expr::List(list) => list.elts.iter().flat_map(layer_strings).collect(),
        Expr::Tuple(tuple) => tuple.elts.iter().flat_map(layer_strings).collect(),
        _ => Vec::new(),
    }
}

/// A keyword argument's value of a call expression, if present.
fn model_keyword<'a>(expression: &'a Expr, key: &str) -> Option<&'a Expr> {
    let Expr::Call(call) = expression else {
        return None;
    };
    call.arguments.keywords.iter().find_map(|keyword| {
        (keyword.arg.as_ref().map(|id| id.id.as_str()) == Some(key)).then_some(&keyword.value)
    })
}

/// A string literal's value.
fn string_literal(expression: &Expr) -> Option<String> {
    match expression {
        Expr::StringLiteral(text) => Some(text.value.to_str().to_owned()),
        _ => None,
    }
}

/// A list or tuple of string literals.
fn string_sequence(expression: &Expr) -> Vec<String> {
    let elements: &[Expr] = match expression {
        Expr::List(list) => &list.elts,
        Expr::Tuple(tuple) => &tuple.elts,
        _ => return Vec::new(),
    };
    elements.iter().filter_map(string_literal).collect()
}

/// A `ports={name: stub}` mapping, its values as source text.
fn model_ports(source: &str, expression: &Expr) -> Vec<ModelPort> {
    let Expr::Dict(dict) = expression else {
        return Vec::new();
    };
    dict.items
        .iter()
        .filter_map(|item| {
            let name = item.key.as_ref().and_then(string_literal)?;
            let placement = Some(source_text(source, item.value.range()));
            Some(ModelPort { name, placement })
        })
        .collect()
}

/// The `symbol=` keyword of the `@gdsfactory.model` decorator, if present.
fn model_symbol(decorators: &[Decorator]) -> Option<String> {
    decorator_string(decorators, "model", "symbol")
}

/// Where a decorator's `symbol=` keyword is, so an authoring caller can rewrite
/// it or add it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolArg {
    /// The `symbol=` string literal's byte range.
    Literal {
        /// Start offset, in bytes.
        start: usize,
        /// End offset, in bytes.
        end: usize,
    },
    /// No `symbol=` keyword: insert before the decorator call's closing `)`,
    /// whose byte offset in the source is `before`.
    Missing {
        /// The byte offset of the call's closing `)`.
        before: usize,
    },
    /// The decorator is a bare `@gdsfactory.cell` (no call): append a call after this
    /// byte offset.
    NoCall {
        /// The byte offset just past the decorator expression.
        after: usize,
    },
}

/// Finds the `symbol=` keyword of the `decorator` (`"cell"` or `"model"`) on the
/// top-level function `function`, so the caller can replace or inject it. `None`
/// when the function or that decorator is absent.
#[must_use]
pub fn symbol_arg(source: &str, function: &str, decorator: &str) -> Option<SymbolArg> {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    for stmt in parsed.suite() {
        let Stmt::FunctionDef(func) = stmt else {
            continue;
        };
        if func.name.as_str() != function {
            continue;
        }
        for dec in &func.decorator_list {
            if callable_name(&dec.expression).as_deref() != Some(decorator) {
                continue;
            }
            let Expr::Call(call) = &dec.expression else {
                return Some(SymbolArg::NoCall {
                    after: dec.expression.range().end().to_u32() as usize,
                });
            };
            for keyword in &call.arguments.keywords {
                if keyword.arg.as_ref().map(|id| id.id.to_string()).as_deref() == Some("symbol") {
                    let range = keyword.value.range();
                    return Some(SymbolArg::Literal {
                        start: range.start().to_u32() as usize,
                        end: range.end().to_u32() as usize,
                    });
                }
            }
            return Some(SymbolArg::Missing {
                before: call.range().end().to_u32() as usize - 1,
            });
        }
    }
    None
}

/// A literal string keyword of a decorator named `name`, if present.
fn decorator_string(decorators: &[Decorator], name: &str, argument: &str) -> Option<String> {
    decorators.iter().find_map(|decorator| {
        if callable_name(&decorator.expression).as_deref() != Some(name) {
            return None;
        }
        let Expr::Call(call) = &decorator.expression else {
            return None;
        };
        call.arguments.keywords.iter().find_map(|keyword| {
            if keyword.arg.as_ref().map(|id| id.id.as_str()) != Some(argument) {
                return None;
            }
            string_literal(&keyword.value)
        })
    })
}

/// The short callable name of a decorator expression (`cell`, `gdsfactory.cell`).
fn callable_name(expression: &Expr) -> Option<String> {
    match expression {
        Expr::Name(name) => Some(name.id.to_string()),
        Expr::Attribute(attribute) => Some(attribute.attr.to_string()),
        Expr::Call(call) => callable_name(&call.func),
        _ => None,
    }
}

/// Collects a function's parameters in signature order.
fn parameters(source: &str, parameters: &Parameters) -> Vec<Param> {
    let mut out = Vec::new();
    for parameter in parameters.posonlyargs.iter().chain(&parameters.args) {
        out.push(param(
            source,
            &parameter.parameter,
            parameter.default.as_deref(),
            false,
        ));
    }
    if let Some(vararg) = &parameters.vararg {
        out.push(param(source, vararg, None, true));
    }
    for parameter in &parameters.kwonlyargs {
        out.push(param(
            source,
            &parameter.parameter,
            parameter.default.as_deref(),
            false,
        ));
    }
    if let Some(kwarg) = &parameters.kwarg {
        out.push(param(source, kwarg, None, true));
    }
    out
}

/// One parameter, taking annotation and default source text from `source`.
fn param(source: &str, parameter: &Parameter, default: Option<&Expr>, variadic: bool) -> Param {
    Param {
        name: parameter.name.to_string(),
        annotation: parameter
            .annotation
            .as_deref()
            .map(|annotation| source_text(source, annotation.range())),
        default: default.map(|default| source_text(source, default.range())),
        variadic,
    }
}

/// The source slice for a node's range.
fn source_text(source: &str, range: TextRange) -> String {
    source[range.start().to_usize()..range.end().to_usize()].to_owned()
}

/// The 1-based line of a byte offset.
fn line_of(source: &str, offset: u32) -> usize {
    source.as_bytes()[..offset as usize]
        .iter()
        .filter(|byte| **byte == b'\n')
        .count()
        + 1
}

/// The dotted module name a file would have when imported.
///
/// A leading `src/` is dropped; the remaining directory components and the file
/// stem (or package for `__init__.py`) form the module. Nested directories are
/// treated as (namespace) packages. This mirrors Python's naming for the common
/// layouts, which is what `@cell` records as `module.qualname`.
pub fn module_name(root: &Path, path: &Path) -> String {
    // The rule lives in gdsf-types.
    gdsf_types::conventions::module_name(root, path)
}

/// The dotted package a module at `path` belongs to: the module's own name
/// for an `__init__.py`, else its parent's. A leading `src/` is dropped.
pub(crate) fn package_of(path: &str) -> Vec<String> {
    let mut parts: Vec<String> = path.split('/').map(str::to_owned).collect();
    if parts.first().map(String::as_str) == Some("src") {
        parts.remove(0);
    }
    // The file itself: an `__init__.py` names its package, a module is a
    // member of its directory's package; either way the file name goes.
    parts.pop();
    parts
}

/// A `…import_module("a.b.c")` call's target, added to the closure so a wrapper's
/// hidden implementation is part of its code hash.
fn collect_import_module(value: &Expr, names: &mut Vec<String>) {
    let Expr::Call(call) = value else {
        return;
    };
    let Expr::Attribute(attribute) = call.func.as_ref() else {
        return;
    };
    if attribute.attr.as_str() != "import_module" {
        return;
    }
    if let Some(Expr::StringLiteral(text)) = call.arguments.args.first() {
        let module = text.value.to_str();
        if !module.is_empty() {
            names.push(module.to_owned());
        }
    }
}

fn collect_imports(
    body: &[Stmt],
    path: &str,
    reads: &HashSet<&str>,
    attrs: &[(String, String)],
    facts: &mut ModuleFacts,
    module_level: bool,
) {
    for stmt in body {
        match stmt {
            Stmt::Import(import) => {
                for alias in &import.names {
                    let module = alias.name.to_string();
                    facts.technology_imports.push(module.clone());
                    match &alias.asname {
                        Some(asname) => {
                            if reads.contains(asname.as_str()) {
                                // A handle whose attributes are read follows
                                // only those symbols, not the whole module.
                                if !attrs.iter().any(|(read, _)| read == &module) {
                                    facts.imports.push(module);
                                }
                            }
                        }
                        None => {
                            // Without `as`, `import a.b.c` binds `a`, through
                            // which `a` and `a.b` are read too.
                            let top = module.split('.').next().unwrap_or(&module).to_owned();
                            if reads.contains(top.as_str()) {
                                // When the bound name is read only through its
                                // attributes, follow those symbols, not the
                                // module: `gdsfactory.cross_section.X` names the
                                // symbol, and the package's re-export surface
                                // stays out of the closure.
                                let by_attribute = attrs.iter().any(|(read, _)| read == &top);
                                if !by_attribute {
                                    let parts: Vec<&str> = module.split('.').collect();
                                    for end in 1..parts.len() {
                                        facts.imports.push(parts[..end].join("."));
                                    }
                                    facts.imports.push(module);
                                }
                            }
                        }
                    }
                }
            }
            Stmt::ImportFrom(import) => {
                let start = facts.imports.len();
                from_import(import, path, facts);
                facts
                    .technology_imports
                    .extend_from_slice(&facts.imports[start..]);
            }
            Stmt::Assign(assign) if module_level => {
                collect_import_module(&assign.value, &mut facts.imports)
            }
            Stmt::AnnAssign(assign) if module_level => {
                if let Some(value) = &assign.value {
                    collect_import_module(value, &mut facts.imports);
                }
            }
            Stmt::Expr(expr) if module_level => {
                collect_import_module(&expr.value, &mut facts.imports)
            }
            Stmt::FunctionDef(function) => {
                collect_imports(&function.body, path, reads, attrs, facts, false)
            }
            Stmt::ClassDef(class) => {
                collect_imports(&class.body, path, reads, attrs, facts, module_level)
            }
            Stmt::If(branch) => {
                collect_imports(&branch.body, path, reads, attrs, facts, module_level);
                for clause in &branch.elif_else_clauses {
                    collect_imports(&clause.body, path, reads, attrs, facts, module_level);
                }
            }
            Stmt::For(stmt) => {
                collect_imports(&stmt.body, path, reads, attrs, facts, module_level);
                collect_imports(&stmt.orelse, path, reads, attrs, facts, module_level);
            }
            Stmt::While(stmt) => {
                collect_imports(&stmt.body, path, reads, attrs, facts, module_level);
                collect_imports(&stmt.orelse, path, reads, attrs, facts, module_level);
            }
            Stmt::With(stmt) => {
                collect_imports(&stmt.body, path, reads, attrs, facts, module_level)
            }
            Stmt::Try(stmt) => {
                collect_imports(&stmt.body, path, reads, attrs, facts, module_level);
                for handler in &stmt.handlers {
                    let ruff_python_ast::ExceptHandler::ExceptHandler(handler) = handler;
                    collect_imports(&handler.body, path, reads, attrs, facts, module_level);
                }
                collect_imports(&stmt.orelse, path, reads, attrs, facts, module_level);
                collect_imports(&stmt.finalbody, path, reads, attrs, facts, module_level);
            }
            Stmt::Match(stmt) => {
                for case in &stmt.cases {
                    collect_imports(&case.body, path, reads, attrs, facts, module_level);
                }
            }
            _ => {}
        }
    }
}

/// Resolve a `from` module against the importing file's package; a relative
/// import that climbs above the root names nothing.
fn from_import_base(import: &StmtImportFrom, path: &str) -> Option<String> {
    let mut base: Vec<String> = if import.level > 0 {
        let mut package = package_of(path);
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

/// Record every explicit `from` target, read or not. Attribute reads add
/// dependencies, but do not remove this edge: an imported object can itself
/// be re-exported and must still track its defining module.
fn from_import(import: &StmtImportFrom, path: &str, facts: &mut ModuleFacts) {
    let Some(base) = from_import_base(import, path) else {
        return;
    };
    for alias in &import.names {
        let name = alias.name.as_str();
        if name == "*" {
            if !base.is_empty() {
                facts.imports.push(base.clone());
                facts.star_exports.push(base.clone());
            }
            continue;
        }
        if !base.is_empty() {
            facts.re_exports.push((base.clone(), name.to_owned()));
        }
        facts.imports.push(if base.is_empty() {
            name.to_owned()
        } else {
            format!("{base}.{name}")
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcell_docstrings_supply_optional_parameter_units() {
        let source = r#"
@gf.cell
def shape(length=10, angle=90, npoints=16, width=None, gap=0.1, loss=1, delay=1, **kwargs):
    """Shape.

    Args:
        length (float): A straight length (um).
        angle: angle of the turn
            in degrees.
        npoints: Number of points per 360 degrees.
        gap: Gap in nm or µm.
        loss: In dB/m.
        delay [ps]: Group delay.
        kwargs: Extra settings (nm).
        missing: Unused parameter [nm].

    Notes:
        width: width in mm.
    """
    pass

@gf.cell
def undocumented(width=1):
    pass
"#;
        let found = pcells_in(Path::new("/p"), Path::new("/p/cells.py"), source);
        assert_eq!(
            found[0].parameter_units,
            [
                ("angle".to_owned(), "°".to_owned()),
                ("delay".to_owned(), "ps".to_owned()),
                ("length".to_owned(), "µm".to_owned()),
                ("loss".to_owned(), "dB/m".to_owned()),
            ]
            .into()
        );
        assert!(found[1].parameter_units.is_empty());
    }

    #[test]
    fn one_parse_gives_definitions_and_imports() {
        let source = "import gdsfactory as gf\nfrom .helpers import width\n\n@gf.cell(symbol=\"bend\")\ndef arc(r=1.0):\n    import math\n    return r * width * math.pi\n\n@gf.xsection\ndef strip(width=0.5):\n    pass\n";
        let analysis = analyze(Path::new("/p"), Path::new("/p/pkg/cells.py"), source);
        assert_eq!(analysis.syntax_error, None);
        assert_eq!(analysis.pcells.len(), 1);
        assert_eq!(analysis.pcells[0].name, "pkg.cells.arc");
        assert_eq!(analysis.pcells[0].symbol.as_deref(), Some("bend"));
        assert_eq!(analysis.cross_sections[0].name, "pkg.cells.strip");
        assert_eq!(analysis.cross_sections[0].params.len(), 1);
        assert_eq!(analysis.cross_sections[0].params[0].name, "width");
        assert_eq!(
            analysis.cross_sections[0].params[0].default.as_deref(),
            Some("0.5")
        );
        assert!(analysis.cross_sections[0].end_line >= analysis.cross_sections[0].line);
        // `import gdsfactory` whose attributes are read follows the symbols read
        // (`gdsfactory.cell`, `gdsfactory.xsection`), not the whole module; the same for
        // the function-body `import math`.
        assert_eq!(
            analysis.imports,
            [
                "pkg.helpers.width",
                "gdsfactory.cell",
                "gdsfactory.xsection",
                "math.pi"
            ]
        );
    }

    #[test]
    fn from_handles_preserve_technology_targets_and_unread_imports() {
        let facts = content_facts(
            "pkg/cells.py",
            b"from . import routing as rt, unused\nfrom .defaults import DEFAULT\nfrom .more import *\nUSES = (rt.route_bundle, DEFAULT.width)\n",
        );
        assert_eq!(
            facts.technology_imports,
            [
                "pkg.routing",
                "pkg.unused",
                "pkg.defaults.DEFAULT",
                "pkg.more"
            ]
        );
        assert_eq!(
            facts.imports,
            [
                "pkg.routing",
                "pkg.unused",
                "pkg.defaults.DEFAULT",
                "pkg.more",
                "pkg.defaults.DEFAULT.width",
                "pkg.routing.route_bundle"
            ]
        );
        assert_eq!(facts.star_exports, ["pkg.more"]);
        assert!(content_facts(
            "pkg/cells.py",
            b"from ... import routing\nUSES = routing.route_bundle\n"
        )
        .imports
        .is_empty());
    }

    #[test]
    fn layer_names_in_reads_what_the_source_spells() {
        let source = "\
@gdsfactory.cell\ndef straight(length: float = 10.0):\n    return gdsfactory.rectangle(layer=\"WG\", size=(1.0, 1.0))\n\n\
@gdsfactory.xsection\ndef rib(width=0.5, layer=\"WG\", layer_slab=\"SLAB90\"):\n    pass\n\n\
def with_pins(component):\n    gdsfactory.add_pins_siepic(component, layer=\"PORT\")\n    gdsfactory.label(text=\"hi\", layer=[\"TEXT\", \"LABEL\"])\n    gdsfactory.rectangle(layer=LAYER.M1, size=(1.0, 1.0))\n";
        let names = super::layer_names_in(source);
        assert!(names.contains("WG"), "{names:?}");
        assert!(
            names.contains("SLAB90"),
            "a `layer_*=` keyword counts: {names:?}"
        );
        assert!(names.contains("PORT"), "a pin's layer counts: {names:?}");
        assert!(
            names.contains("TEXT") && names.contains("LABEL"),
            "a list counts: {names:?}"
        );
        assert!(
            !names.contains("hi"),
            "a non-layer string does not: {names:?}"
        );
        // A layer spelled as a name *expression* (`LAYER.M1`) is not a string:
        // the map resolves it, and a rename finds it by the
        // name the expression spells only when it is a literal.
        assert!(!names.contains("M1"), "{names:?}");
        assert!(super::layer_names_in("x = 1 + 2\n").is_empty());
    }

    #[test]
    fn a_placed_source_declares_its_quantity_independently_of_its_name() {
        let found = models_in(Path::new("/p"), Path::new("/p/models.py"), "@gdsfactory.model(engine=\"circulox\", source=\"voltage\", ports={\"p1\": (0,0,180), \"p2\": (0,0,0)})\ndef smooth_pulse(V=1.0):\n    pass\n");
        assert_eq!(found[0].source.as_deref(), Some("voltage"));
        assert!(!found[0].name.contains("source"));
    }

    #[test]
    fn pcells_in_reads_literal_circuit_intent() {
        let source = r#"
@gf.cell(symbol="bend", schematic="demo/circuits/reference_sch.json")
def layout(length=10.0):
    pass

@gf.cell(schematic=reference)
def computed():
    pass
"#;
        let found = pcells_in(Path::new("/p"), Path::new("pkg/cells.py"), source);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].symbol.as_deref(), Some("bend"));
        assert_eq!(
            found[0].schematic.as_deref(),
            Some("demo/circuits/reference_sch.json")
        );
        assert_eq!(found[1].schematic, None);
    }

    #[test]
    fn models_in_reads_the_decorator_keywords() {
        let source = "\
@gdsfactory.model(engine=\"circulox\", cells=[\"pkg.cells.bend\"], ports={\"o1\": (0, 0, 180), \"o2\": (10, 0, 0)}, symbol=\"bend\")\
\
\ndef straight(length: Annotated[float, 'um'] = 10.0, wl=1.55):\n    pass\n\n\
@gdsfactory.model\ndef mystery(engine: str = \"x\"):\n    pass\n";
        let found = models_in(Path::new("/p"), Path::new("/p/pkg/models.py"), source);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "pkg.models.straight");
        assert_eq!(found[0].engine, "circulox");
        assert_eq!(found[0].cells, ["pkg.cells.bend"]);
        assert_eq!(found[0].ports.len(), 2);
        assert_eq!(found[0].ports[0].name, "o1");
        assert_eq!(found[0].ports[0].placement.as_deref(), Some("(0, 0, 180)"));
        assert_eq!(found[0].symbol.as_deref(), Some("bend"));
        assert_eq!(
            found[0].params[0].annotation.as_deref(),
            Some("Annotated[float, 'um']")
        );
        assert_eq!(found[0].params.len(), 2);
        // A bare decorator defaults to the Circulox contract and declares nothing.
        assert_eq!(found[1].name, "pkg.models.mystery");
        assert_eq!(found[1].engine, "circulox");
        assert!(found[1].cells.is_empty() && found[1].ports.is_empty());
    }

    #[test]
    fn materializers_in_reads_domain_and_handles_junctions() {
        // The decorator declares a routing `domain` for
        // selection and whether the materializer can take a junction graph.
        //
        let source = "\
import gdsfactory\n\
\
@gdsfactory.materializer(domain=\"electrical\", handles_junctions=True)\n\
def metal():\n    return {}\n\
\
@gdsfactory.materializer(domain=\"optical\")\n\
def bends(radius=10.0):\n    return {}\n\
\
@gdsfactory.materializer(domain=domain_name, handles_junctions=False)\n\
def named() -> None: ...\n\
\
@gdsfactory.materializer\ndef plain(radius=1.0) -> None: ...\n";
        let found = materializers_in(Path::new("/p"), Path::new("/p/pkg/mat.py"), source);
        assert_eq!(found.len(), 4);
        assert_eq!(found[0].domain.as_deref(), Some("electrical"));
        assert!(found[0].handles_junctions);
        assert_eq!(found[1].domain.as_deref(), Some("optical"));
        assert!(!found[1].handles_junctions);
        assert_eq!(found[2].domain.as_deref(), Some("domain_name"));
        assert!(!found[2].handles_junctions);
        assert_eq!(found[3].domain, None, "no domain is unset");
        assert!(!found[3].handles_junctions);
    }

    #[test]
    fn a_new_shape_materializers_config_parameters_exclude_its_inputs() {
        // The new shape is `(c, spines, **config)`: the first two are the
        // materialization inputs, not editable config.
        //
        let source = "\
import gdsfactory\n\
\
@gdsfactory.materializer\n\
def bends(c, spines, radius=10.0, taper_slope=0.1):\n    return {}\n";
        let found = materializers_in(Path::new("/p"), Path::new("/p/pkg/mat.py"), source);
        let names: Vec<&str> = found[0].params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["radius", "taper_slope"]);
    }

    #[test]
    fn cross_sections_in_maps_a_buffer() {
        let source = "@gf.xsection\ndef strip(width=0.5):\n    return None\n";
        let found = cross_sections_in(Path::new("/p"), Path::new("/p/pkg/x.py"), source);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "pkg.x.strip");
        assert_eq!(found[0].end_line, 3);
        assert_eq!(found[0].params.len(), 1);
    }

    #[test]
    fn a_syntax_error_keeps_what_parses_and_names_no_imports() {
        let source = "import helpers\n\n@cell\ndef ok():\n    pass\n\ndef broken(:\n    pass\n";
        let analysis = analyze(Path::new("/p"), Path::new("/p/cells.py"), source);
        assert_eq!(
            analysis.pcells.len(),
            1,
            "the parser recovers around the error"
        );
        assert!(analysis
            .syntax_error
            .as_deref()
            .is_some_and(|message| message.starts_with("line 7")));
        assert!(
            analysis.imports.is_empty(),
            "a module that does not parse names none"
        );
    }

    #[test]
    fn facts_collect_nested_attribute_reads_and_relative_imports() {
        let facts = content_facts(
            "pkg/mod.py",
            b"import pkg as p\nfrom .helpers import width\n\ndef f():\n    return p.one.two + width\n",
        );
        assert_eq!(
            facts.symbol_reads,
            vec![("pkg".to_owned(), "one.two".to_owned())]
        );
        assert_eq!(
            facts.imports,
            vec!["pkg.helpers.width".to_owned(), "pkg.one.two".to_owned()]
        );
        assert!(facts
            .re_exports
            .contains(&("pkg.helpers".to_owned(), "width".to_owned())));
    }
}
