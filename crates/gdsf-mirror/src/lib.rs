//! Check that the gdsfactory10 Python tree mirrors the pinned gdsfactory9 package.
//!
//! It reads both trees with ruff's parser — never importing them, so kfactory
//! and klayout are never touched — and computes, per gdsfactory9 module, the
//! names its gdsfactory10 mirror must bind:
//!
//! - **defined** names: every public top-level `def`/`class`/assignment, with
//!   no `__all__` filter;
//! - **refused re-exports**: names imported from `kfactory`/`klayout` that the
//!   module explicitly re-exports — in its `__all__`, or (for an `__init__.py`
//!   or `typings.py`) any of its top-level bindings;
//! - for an `__init__.py`/`typings.py`, also its public gdsfactory-internal
//!   re-exports, so `gdsfactory.Component`, `gdsfactory.snap`, … exist at the root.
//!
//! A required name is satisfied by a binding or by a top-level
//! `removed(module, name, …)` call (`gdsfactory._removed`).
//!
//! The mirror tree is the source of truth: this is the assurance, not a
//! generator. `containers.py` and `samples/` are excluded for now.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{Expr, PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;
use walkdir::WalkDir;

/// Third-party origins gdsfactory10 refuses to depend on; their names become stubs.
pub const REFUSED: &[&str] = &["kfactory", "klayout"];

/// Top-level entries the mirror does not cover yet.
pub const EXCLUDED: &[&str] = &["samples"];

/// Names gdsfactory9 re-exports at the root from the component tree, declared
/// exceptions there: `gf.components`, `gf.component_functions`,
/// `gf.containers` and the `c = components` alias are not required in
/// `gdsf/__init__.py` (their own modules are mirrored and checked).
pub const NOT_MIRRORED: &[&str] = &["c", "component_functions", "components", "containers"];

/// Refused names gdsfactory10 adopts under its own spelling and home, so they are not
/// stubbed in the leaf. `Port` lives in `port.py`; `Instance` (the placed
/// reference) lives in its own module;
/// `show` is gdsfactory10's viewer entry point.
pub const ADOPTED: &[&str] = &["Instance", "Port", "show"];

/// gdsfactory10-only component arguments the checker tolerates:
/// `cross_section` is gdsfactory10's profile model and stays even where gdsfactory9 has
/// none; `taper_cross_section` mirrors a gdsfactory9 name that is misspelled; and
/// `name` is `taper_from_csv`'s table stem where gdsfactory9 takes a `filepath`.
pub const COMPONENT_VOCABULARY: &[&str] = &["cross_section", "taper_cross_section", "name"];

/// What a defined name is, for rendering a stub.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Function,
    Class,
    Value,
}

/// A `@mirrors(...)` declaration on an implemented mirrored callable.
#[derive(Clone, Debug, Default)]
pub struct MirrorDecl {
    /// The gdsfactory9 path the callable mirrors, the decorator's first argument.
    pub path: Option<String>,
    /// gdsfactory9 argument -> gdsfactory10 alternative.
    pub alternative: BTreeMap<String, String>,
    /// gdsfactory9 arguments gdsfactory10 does not implement yet.
    pub pending: BTreeSet<String>,
    /// gdsfactory9 argument -> why gdsfactory10 will not carry it.
    pub removed: BTreeMap<String, String>,
    /// gdsfactory9 arguments whose disposition awaits a maintainer.
    pub review: BTreeSet<String>,
    /// Parameter (or `"return"`) -> note describing a type divergence from upstream.
    pub type_divergence: BTreeMap<String, String>,
    /// gdsfactory10 parameters gdsfactory9 does not have.
    pub adds: BTreeSet<String>,
}

/// One parameter of a mirrored callable with no declared disposition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamIssue {
    pub module: String,
    pub function: String,
    pub kind: &'static str,
    pub name: String,
}

/// A component-library signature that breaks the library-signature rule: a
/// `components`/`component_functions` mismatch, or an argument
/// gdsfactory9 does not have.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SignatureIssue {
    pub module: String,
    pub function: String,
    pub kind: &'static str,
    pub name: String,
}

/// One call that passes a function's `**kwargs` on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Forward {
    /// The callee's local dotted name.
    pub callee: String,
    /// How many arguments the call passes positionally.
    pub positional: usize,
    /// The keywords the call passes explicitly.
    pub keywords: BTreeSet<String>,
}

/// The arguments a callable accepts by keyword, and its positional ones in
/// order (so a forwarding call's positional arguments can be discounted).
#[derive(Clone, Debug, Default)]
struct Accepted {
    names: BTreeSet<String>,
    positional: Vec<String>,
}

/// What one Python module defines, imports and requires of its mirror.
#[derive(Clone, Debug, Default)]
pub struct Module {
    /// Public names defined here (`def`/`class`/assignment).
    pub defined: BTreeSet<String>,
    /// The kind of each defined name.
    pub kinds: BTreeMap<String, Kind>,
    /// The named parameters of each function defined here.
    pub params: BTreeMap<String, BTreeSet<String>>,
    /// Each function's **injected parts**: the parameters that are keyword-only
    /// and take no default. Only these may differ between
    /// `components/` and `component_functions/`, or be absent in gdsfactory9 — a
    /// plain extra parameter is still a mismatch.
    pub injected: BTreeMap<String, BTreeSet<String>>,
    /// Each function's `@mirrors(...)` declaration, if it has one.
    pub mirrors: BTreeMap<String, MirrorDecl>,
    /// Functions marked `@stub` (exempt from the checks).
    pub stubs: BTreeSet<String>,
    /// The absolute dotted origin of each top-level import binding:
    /// `import gdsfactory as gf` binds `gf` to `gdsfactory`, and
    /// `from .x import y` in `gdsfactory.pkg` binds `y` to `gdsfactory.pkg.x.y`.
    pub origins: BTreeMap<String, String>,
    /// A top-level assignment that names another callable — `x = f`,
    /// `x = partial(f, …)`, `x = CellAlias(f, …)` — and that callable's local
    /// dotted name. The alias accepts what the callable accepts.
    pub aliases: BTreeMap<String, String>,
    /// The calls a function passes its own `**kwargs` on to: a keyword the
    /// function does not name is still accepted when a callee takes it and the
    /// call does not already pass it.
    pub forwards: BTreeMap<String, Vec<Forward>>,
    /// Each function's positional parameters, in order.
    pub positional: BTreeMap<String, Vec<String>>,
    /// Functions that declare a `**kwargs` (so any keyword is accepted).
    pub var_kwargs: BTreeSet<String>,
    /// Each `TypedDict` class's fields, by class name.
    pub typed_dicts: BTreeMap<String, BTreeSet<String>>,
    /// Each function's `Unpack[TypedDict]` name, when it takes one.
    pub typed_dict_refs: BTreeMap<String, String>,
    /// Keywords contributed solely by an Unpack annotation.
    unpacked: BTreeMap<String, BTreeSet<String>>,
    /// Public refused-origin names this module explicitly re-exports, and the
    /// origin each came from.
    pub refused: BTreeMap<String, String>,
    /// The names in a literal top-level `__all__`, if the module declares one.
    pub declared_all: BTreeSet<String>,
    /// Every public top-level name the module binds, imports included.
    pub bound: BTreeSet<String>,
    /// Names recorded as removed by a top-level `removed(module, name, …)`
    /// call, which satisfy the mirror in place of a binding.
    pub removed: BTreeSet<String>,
    /// The names its mirror must bind (the check).
    pub required: BTreeSet<String>,
}

/// The surface of the package rooted at `root`, keyed by root-relative,
/// `/`-separated module path.
#[must_use]
pub fn surface(root: &Path) -> BTreeMap<String, Module> {
    let mut out = BTreeMap::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("py") {
            continue;
        }
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let relative = relative.to_string_lossy().replace('\\', "/");
        if excluded(&relative) {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        out.insert(relative.clone(), parse(&relative, &source));
    }
    apply_component_public_surface(&mut out);
    out
}

/// Give every function the fields of the `TypedDict` its `**kwargs` unpacks, so
/// the checker sees the accepted names. Applied to **both**
/// trees: a callable that takes `**kwargs: Unpack[XxxOptions]` accepts `XxxOptions`'
/// fields on either side, so the fields are *shared* parameters where both
/// declare the bag and an `adds`/`extra argument` only when they do not.
pub fn apply_typed_dicts(modules: &mut BTreeMap<String, Module>) {
    let mut all: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for module in modules.values() {
        for (name, fields) in &module.typed_dicts {
            all.insert(name.clone(), fields.clone());
        }
    }
    for module in modules.values_mut() {
        for (function, typed_dict) in &module.typed_dict_refs {
            if let Some(fields) = all.get(typed_dict) {
                let params = module.params.entry(function.clone()).or_default();
                module
                    .unpacked
                    .entry(function.clone())
                    .or_default()
                    .extend(fields.difference(params).cloned());
                params.extend(fields.iter().cloned());
            }
        }
    }
}

/// Whether a root-relative module path is inside the component library
/// (`components/` or `component_functions/`).
fn in_component_tree(relative: &str) -> bool {
    matches!(
        relative.split('/').next(),
        Some("components" | "component_functions")
    )
}

/// Scope the component library's name parity to its **public cell surface**:
/// a leaf module defines a required name only when some package `__init__.py`
/// under the two trees re-exports it (in `__all__` or an explicit import). A
/// module-level helper or constant nobody re-exports is an implementation
/// detail, not part of the `gdsfactory.components`/`gdsfactory.c.<name>` surface.
fn apply_component_public_surface(modules: &mut BTreeMap<String, Module>) {
    let mut public: BTreeSet<String> = BTreeSet::new();
    for (relative, module) in modules.iter() {
        if in_component_tree(relative) && relative.ends_with("__init__.py") {
            public.extend(module.declared_all.iter().cloned());
            public.extend(module.bound.iter().cloned());
        }
    }
    for (relative, module) in modules.iter_mut() {
        if in_component_tree(relative) && !relative.ends_with("__init__.py") {
            module.required.retain(|name| public.contains(name));
        }
    }
}

/// Whether a root-relative module path is out of the mirror.
fn excluded(relative: &str) -> bool {
    if relative == "containers.py" {
        return true;
    }
    let mut components = relative.split('/');
    if let Some(first) = components.next() {
        if EXCLUDED.contains(&first) {
            return true;
        }
    }
    relative
        .split('/')
        .any(|component| component == "__pycache__")
}

/// The top-level surface of one module.
fn parse(relative: &str, source: &str) -> Module {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut defined = BTreeSet::new();
    let mut kinds: BTreeMap<String, Kind> = BTreeMap::new();
    let mut params: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut injected: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut mirrors: BTreeMap<String, MirrorDecl> = BTreeMap::new();
    let mut stubs: BTreeSet<String> = BTreeSet::new();
    let mut var_kwargs: BTreeSet<String> = BTreeSet::new();
    let mut typed_dicts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut typed_dict_refs: BTreeMap<String, String> = BTreeMap::new();
    let mut imports: BTreeMap<String, String> = BTreeMap::new();
    let mut origins: BTreeMap<String, String> = BTreeMap::new();
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut forwards: BTreeMap<String, Vec<Forward>> = BTreeMap::new();
    let mut positional: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let package = package_path(relative);
    let mut all: Option<BTreeSet<String>> = None;
    let mut assignments = BTreeMap::new();
    let mut removed: BTreeSet<String> = BTreeSet::new();

    for stmt in parsed.suite() {
        match stmt {
            Stmt::FunctionDef(function) => {
                let name = function.name.to_string();
                // Only the final definition is bound at runtime. In particular,
                // an @overload can describe legacy keywords accepted by a
                // decorator without the implementation forwarding **kwargs.
                var_kwargs.remove(&name);
                forwards.remove(&name);
                typed_dict_refs.remove(&name);
                injected.remove(&name);
                stubs.remove(&name);
                mirrors.remove(&name);
                defined.insert(name.clone());
                kinds.insert(name.clone(), Kind::Function);
                params.insert(name.clone(), parameter_names(&function.parameters));
                positional.insert(
                    name.clone(),
                    function
                        .parameters
                        .posonlyargs
                        .iter()
                        .chain(function.parameters.args.iter())
                        .map(|parameter| parameter.parameter.name.to_string())
                        .collect(),
                );
                let parts = injected_parts(&function.parameters);
                if !parts.is_empty() {
                    injected.insert(name.clone(), parts);
                }
                if let Some(kwarg) = function.parameters.kwarg.as_ref() {
                    var_kwargs.insert(name.clone());
                    let callees = forwarded_to(function, kwarg.name.as_str());
                    if !callees.is_empty() {
                        forwards.insert(name.clone(), callees);
                    }
                    if let Some(typed_dict) = function
                        .parameters
                        .kwarg
                        .as_ref()
                        .and_then(|kwarg| unpack_typed_dict(kwarg.annotation.as_deref()))
                    {
                        typed_dict_refs.insert(name.clone(), typed_dict);
                    }
                }
                if has_stub(&function.decorator_list) {
                    stubs.insert(name.clone());
                }
                if let Some(declaration) = mirror_decl(&function.decorator_list) {
                    mirrors.insert(name, declaration);
                }
            }
            Stmt::ClassDef(class) => {
                let name = class.name.to_string();
                defined.insert(name.clone());
                kinds.insert(name.clone(), Kind::Class);
                if is_typed_dict(class) {
                    let mut fields = BTreeSet::new();
                    for statement in &class.body {
                        if let Stmt::AnnAssign(assign) = statement {
                            if let Expr::Name(target) = assign.target.as_ref() {
                                fields.insert(target.id.to_string());
                            }
                        }
                    }
                    typed_dicts.insert(name, fields);
                }
            }
            Stmt::Assign(assign) => {
                if let Some(names) = literal_all(assign, &assignments) {
                    all = Some(names);
                }
                for target in &assign.targets {
                    if let Expr::Name(name) = target {
                        assignments.insert(name.id.as_str(), assign.value.as_ref());
                    }
                }
                for target in &assign.targets {
                    target_names(target, &mut defined, &mut kinds);
                }
                if let ([Expr::Name(target)], Some(callee)) =
                    (assign.targets.as_slice(), aliased_callable(&assign.value))
                {
                    aliases.insert(target.id.to_string(), callee);
                }
            }
            Stmt::AnnAssign(assign) => target_names(&assign.target, &mut defined, &mut kinds),
            Stmt::Import(import) => {
                for alias in &import.names {
                    let full = alias.name.to_string();
                    let top = full.split('.').next().unwrap_or(&full).to_owned();
                    let (bound, origin) = match alias.asname.as_ref() {
                        Some(asname) => (asname.to_string(), full.clone()),
                        None => (top.clone(), top.clone()),
                    };
                    origins.insert(bound.clone(), origin);
                    imports.insert(bound, top);
                }
            }
            Stmt::ImportFrom(import) => {
                let origin = import.module.as_ref().map_or_else(
                    || "self".to_owned(),
                    |module| {
                        module
                            .as_str()
                            .split('.')
                            .next()
                            .unwrap_or(module.as_str())
                            .to_owned()
                    },
                );
                for alias in &import.names {
                    if alias.name.as_str() == "*" {
                        continue;
                    }
                    let bound = alias
                        .asname
                        .as_ref()
                        .map_or_else(|| alias.name.to_string(), ToString::to_string);
                    if let Some(source) = absolute_module(
                        &package,
                        import.level,
                        import.module.as_ref().map(|module| module.as_str()),
                    ) {
                        origins.insert(bound.clone(), format!("{source}.{}", alias.name));
                    }
                    imports.insert(bound, origin.clone());
                }
            }
            Stmt::TypeAlias(alias) => target_names(&alias.name, &mut defined, &mut kinds),
            Stmt::Expr(expression) => {
                if let Some((module, name)) = removed_call(&expression.value) {
                    if module == import_path(relative) {
                        removed.insert(name);
                    }
                }
            }
            _ => {}
        }
    }

    defined.retain(|name| !name.starts_with('_'));
    kinds.retain(|name, _| !name.starts_with('_'));
    let re_export = relative.ends_with("__init__.py") || relative == "typings.py";
    let declared_all = all.clone().unwrap_or_default();
    let explicit = |name: &str| re_export || all.as_ref().is_some_and(|names| names.contains(name));

    let mut bound = defined.clone();
    let mut refused = BTreeMap::new();
    for (name, origin) in &imports {
        if name.starts_with('_') {
            continue;
        }
        bound.insert(name.clone());
        if REFUSED.contains(&origin.as_str()) && explicit(name) {
            refused.insert(name.clone(), origin.clone());
        }
    }

    let mut required = defined.clone();
    required.extend(refused.keys().cloned());
    if re_export {
        for (name, origin) in &imports {
            if name.starts_with('_') || NOT_MIRRORED.contains(&name.as_str()) {
                continue;
            }
            if origin == "self" || origin == "gdsfactory" {
                required.insert(name.clone());
            }
        }
    }
    // The demo-owned names are declared exceptions even when defined, not
    // re-exported (`c = components`).
    required.retain(|name| !NOT_MIRRORED.contains(&name.as_str()));

    Module {
        defined,
        kinds,
        params,
        injected,
        mirrors,
        stubs,
        origins,
        aliases,
        forwards,
        positional,
        var_kwargs,
        typed_dicts,
        typed_dict_refs,
        unpacked: BTreeMap::new(),
        refused,
        declared_all,
        bound,
        removed,
        required,
    }
}

/// The `(module, name)` a top-level `removed(module, name, message)` call
/// records, if the expression is one.
fn removed_call(expression: &Expr) -> Option<(String, String)> {
    let Expr::Call(call) = expression else {
        return None;
    };
    let is_removed = match call.func.as_ref() {
        Expr::Name(name) => name.id.as_str() == "removed",
        Expr::Attribute(attribute) => attribute.attr.as_str() == "removed",
        _ => false,
    };
    if !is_removed {
        return None;
    }
    let args = &call.arguments.args;
    let module = match args.first()? {
        Expr::StringLiteral(text) => text.value.to_str().to_owned(),
        _ => return None,
    };
    let name = match args.get(1)? {
        Expr::StringLiteral(text) => text.value.to_str().to_owned(),
        _ => return None,
    };
    Some((module, name))
}

/// The named parameters of a function (positional-only, positional-or-keyword
/// and keyword-only); `*args`/`**kwargs` are not named arguments. The
/// keyword-only, default-less parameters are also the **injected parts**
/// ([`injected_parts`]), and are returned here too so a
/// parameter both trees share is always compared.
fn parameter_names(parameters: &ruff_python_ast::Parameters) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for parameter in parameters
        .posonlyargs
        .iter()
        .chain(parameters.args.iter())
        .chain(parameters.kwonlyargs.iter())
    {
        names.insert(parameter.parameter.name.to_string());
    }
    names
}

/// A function's **injected parts**: the parameters that are keyword-only and
/// take no default. The implementation takes the cell
/// factories it builds from here, so the wrapper injects them; only these may
/// differ between `components/` and `component_functions/` — or be absent
/// gdsfactory9 — while a plain extra parameter is still a mismatch.
fn injected_parts(parameters: &ruff_python_ast::Parameters) -> BTreeSet<String> {
    parameters
        .kwonlyargs
        .iter()
        .filter(|parameter| parameter.default.is_none())
        .map(|parameter| parameter.parameter.name.to_string())
        .collect()
}

/// The `TypedDict` name in an `Unpack[...]` annotation, if the annotation is
/// one.
fn unpack_typed_dict(annotation: Option<&Expr>) -> Option<String> {
    let Expr::Subscript(subscript) = annotation? else {
        return None;
    };
    let is_unpack = matches!(
        subscript.value.as_ref(),
        Expr::Name(name) if name.id.as_str() == "Unpack"
    );
    if !is_unpack {
        return None;
    }
    match subscript.slice.as_ref() {
        Expr::Name(name) => Some(name.id.to_string()),
        _ => None,
    }
}

/// Whether a class's bases name `TypedDict`.
fn is_typed_dict(class: &ruff_python_ast::StmtClassDef) -> bool {
    class.bases().iter().any(|base| {
        let name = match base {
            Expr::Name(name) => name.id.as_str(),
            Expr::Attribute(attribute) => attribute.attr.as_str(),
            Expr::Subscript(subscript) => match subscript.value.as_ref() {
                Expr::Name(name) => name.id.as_str(),
                Expr::Attribute(attribute) => attribute.attr.as_str(),
                _ => "",
            },
            _ => "",
        };
        name == "TypedDict"
    })
}

/// Whether a function is marked `@stub` (bare or called), which exempts it from
/// the parameter and divergence checks.
fn has_stub(decorators: &[ruff_python_ast::Decorator]) -> bool {
    decorators.iter().any(|decorator| {
        let target = match &decorator.expression {
            Expr::Call(call) => call.func.as_ref(),
            expression => expression,
        };
        match target {
            Expr::Name(name) => name.id.as_str() == "stub",
            Expr::Attribute(attribute) => attribute.attr.as_str() == "stub",
            _ => false,
        }
    })
}

/// The `@mirrors(...)` declaration on a function, if it has one.
fn mirror_decl(decorators: &[ruff_python_ast::Decorator]) -> Option<MirrorDecl> {
    for decorator in decorators {
        let Expr::Call(call) = &decorator.expression else {
            continue;
        };
        let is_mirrors = match call.func.as_ref() {
            Expr::Name(name) => name.id.as_str() == "mirrors",
            Expr::Attribute(attribute) => attribute.attr.as_str() == "mirrors",
            _ => false,
        };
        if !is_mirrors {
            continue;
        }
        let mut declaration = MirrorDecl {
            path: match call.arguments.args.first() {
                Some(Expr::StringLiteral(text)) => Some(text.value.to_str().to_owned()),
                _ => None,
            },
            ..MirrorDecl::default()
        };
        for keyword in &call.arguments.keywords {
            let Some(argument) = &keyword.arg else {
                continue;
            };
            match argument.as_str() {
                "alternative" => declaration.alternative = string_map(&keyword.value),
                "pending" => declaration.pending = string_set(&keyword.value),
                "removed" => declaration.removed = string_map(&keyword.value),
                "review" => declaration.review = string_set(&keyword.value),
                "type_divergence" => declaration.type_divergence = string_map(&keyword.value),
                "adds" => declaration.adds = string_set(&keyword.value),
                _ => {}
            }
        }
        return Some(declaration);
    }
    None
}

/// The dotted name an expression spells (`f`, `gf.routing.route_bundle`), if
/// it is a plain name or attribute chain.
fn dotted(expression: &Expr) -> Option<String> {
    match expression {
        Expr::Name(name) => Some(name.id.to_string()),
        Expr::Attribute(attribute) => {
            Some(format!("{}.{}", dotted(&attribute.value)?, attribute.attr))
        }
        _ => None,
    }
}

/// The callable an assignment's value aliases: a bare reference (`x = f`), or
/// the first argument of `partial(f, …)` / `CellAlias(f, …)`, whose bound
/// keywords stay overridable.
fn aliased_callable(value: &Expr) -> Option<String> {
    match value {
        Expr::Name(_) | Expr::Attribute(_) => dotted(value),
        Expr::Call(call) => {
            let callee = dotted(&call.func)?;
            let last = callee.rsplit('.').next().unwrap_or(&callee);
            if last != "partial" && last != "CellAlias" {
                return None;
            }
            dotted(call.arguments.args.first()?)
        }
        _ => None,
    }
}

/// The local dotted callees `function` passes its `**kwarg` to. A callee named
/// by one of the function's own parameters is a value the caller chose, not a
/// callable this check can follow, and is left out.
fn forwarded_to(function: &ruff_python_ast::StmtFunctionDef, kwarg: &str) -> Vec<Forward> {
    struct Find<'a> {
        kwarg: &'a str,
        locals: BTreeSet<String>,
        callees: Vec<Forward>,
    }
    impl<'a> Visitor<'a> for Find<'_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(call) = expr {
                let forwards = call.arguments.keywords.iter().any(|keyword| {
                    keyword.arg.is_none()
                        && matches!(&keyword.value, Expr::Name(name) if name.id.as_str() == self.kwarg)
                });
                if let Some(callee) = forwards.then(|| dotted(&call.func)).flatten() {
                    let head = callee.split('.').next().unwrap_or(&callee);
                    if !self.locals.contains(head) {
                        let forward = Forward {
                            callee,
                            positional: call
                                .arguments
                                .args
                                .iter()
                                .take_while(|argument| !matches!(argument, Expr::Starred(_)))
                                .count(),
                            keywords: call
                                .arguments
                                .keywords
                                .iter()
                                .filter_map(|keyword| keyword.arg.as_ref().map(ToString::to_string))
                                .collect(),
                        };
                        if !self.callees.contains(&forward) {
                            self.callees.push(forward);
                        }
                    }
                }
            }
            visitor::walk_expr(self, expr);
        }
    }
    let mut locals = parameter_names(&function.parameters);
    locals.insert(kwarg.to_owned());
    if let Some(args) = function.parameters.vararg.as_ref() {
        locals.insert(args.name.to_string());
    }
    let mut find = Find {
        kwarg,
        locals,
        callees: Vec::new(),
    };
    for statement in &function.body {
        find.visit_stmt(statement);
    }
    find.callees
}

/// The package a root-relative module belongs to, as an import path: the
/// module itself for an `__init__.py`, its parent otherwise.
fn package_path(relative: &str) -> String {
    let path = import_path(relative);
    if relative.ends_with("__init__.py") {
        path
    } else {
        path.rsplit_once('.')
            .map_or(path.clone(), |(parent, _)| parent.to_owned())
    }
}

/// The absolute module a `from … import` names, relative imports resolved
/// against `package`.
fn absolute_module(package: &str, level: u32, module: Option<&str>) -> Option<String> {
    if level == 0 {
        return module.map(ToOwned::to_owned);
    }
    let mut base: Vec<&str> = package.split('.').collect();
    for _ in 1..level {
        base.pop()?;
    }
    let mut out = base.join(".");
    if let Some(module) = module {
        out = format!("{out}.{module}");
    }
    Some(out)
}

/// Deepest alias/re-export/forwarding chain the resolver follows.
const RESOLVE_DEPTH: usize = 24;

/// The root-relative file of an absolute `gdsfactory…` module path, if the
/// tree has one.
fn module_file(modules: &BTreeMap<String, Module>, module: &str) -> Option<String> {
    let rest = match module.strip_prefix("gdsfactory") {
        Some("") => {
            return Some("__init__.py".to_owned()).filter(|file| modules.contains_key(file))
        }
        Some(rest) => rest.strip_prefix('.')?,
        None => return None,
    };
    let base = rest.replace('.', "/");
    [format!("{base}.py"), format!("{base}/__init__.py")]
        .into_iter()
        .find(|file| modules.contains_key(file))
}

/// Every keyword argument the callable at the absolute dotted `path` accepts
/// (`gdsfactory.routing.route_bundle`), followed through re-exports,
/// `x = f` / `partial` / `CellAlias` aliases and `**kwargs` forwarding. `None`
/// when the path does not lead to a function this tree defines (a class, a
/// value, or a name from outside the package).
#[must_use]
pub fn accepted_arguments(
    modules: &BTreeMap<String, Module>,
    path: &str,
) -> Option<BTreeSet<String>> {
    resolve_absolute(modules, path, 0).map(|accepted| accepted.names)
}

/// What a function `name` defined (or aliased, or re-exported) in the
/// root-relative module `file` accepts by keyword.
fn accepted_in(
    modules: &BTreeMap<String, Module>,
    file: &str,
    name: &str,
) -> Option<BTreeSet<String>> {
    resolve_name(modules, file, name, &[], 0).map(|accepted| accepted.names)
}

fn resolve_absolute(
    modules: &BTreeMap<String, Module>,
    path: &str,
    depth: usize,
) -> Option<Accepted> {
    if depth > RESOLVE_DEPTH {
        return None;
    }
    let parts: Vec<&str> = path.split('.').collect();
    for cut in (1..parts.len()).rev() {
        if let Some(file) = module_file(modules, &parts[..cut].join(".")) {
            if let Some(found) =
                resolve_name(modules, &file, parts[cut], &parts[cut + 1..], depth + 1)
            {
                return Some(found);
            }
        }
    }
    None
}

/// What `name` (then the attribute chain `rest`) resolves to in `file`.
fn resolve_name(
    modules: &BTreeMap<String, Module>,
    file: &str,
    name: &str,
    rest: &[&str],
    depth: usize,
) -> Option<Accepted> {
    if depth > RESOLVE_DEPTH {
        return None;
    }
    let module = modules.get(file)?;
    if rest.is_empty() {
        if let Some(params) = module.params.get(name) {
            let mut accepted = Accepted {
                names: params.clone(),
                positional: module.positional.get(name).cloned().unwrap_or_default(),
            };
            for forward in module.forwards.get(name).into_iter().flatten() {
                let Some(callee) = resolve_local(modules, file, &forward.callee, depth + 1) else {
                    continue;
                };
                let taken: BTreeSet<&String> =
                    callee.positional.iter().take(forward.positional).collect();
                accepted.names.extend(
                    callee
                        .names
                        .into_iter()
                        .filter(|name| !taken.contains(name) && !forward.keywords.contains(name)),
                );
            }
            return Some(accepted);
        }
        if let Some(callee) = module.aliases.get(name) {
            if callee.split('.').next() != Some(name) {
                return resolve_local(modules, file, callee, depth + 1);
            }
        }
    }
    if let Some(origin) = module.origins.get(name) {
        let mut full = origin.clone();
        for part in rest {
            full = format!("{full}.{part}");
        }
        return resolve_absolute(modules, &full, depth + 1);
    }
    // A submodule of this package; a path naming the module itself means the
    // function of the same name in it (`gdsfactory.routing.route_bundle`).
    if file.ends_with("__init__.py") {
        let submodule = module_file(modules, &format!("{}.{name}", import_path(file)))?;
        return match rest.split_first() {
            Some((next, more)) => resolve_name(modules, &submodule, next, more, depth + 1),
            None => resolve_name(modules, &submodule, name, &[], depth + 1),
        };
    }
    None
}

/// What a local dotted name (`route_bundle`, `gf.get_cross_section`) in `file`
/// resolves to.
fn resolve_local(
    modules: &BTreeMap<String, Module>,
    file: &str,
    name: &str,
    depth: usize,
) -> Option<Accepted> {
    let parts: Vec<&str> = name.split('.').collect();
    resolve_name(modules, file, parts[0], &parts[1..], depth)
}

fn string_map(expression: &Expr) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if let Expr::Dict(dict) = expression {
        for item in &dict.items {
            if let (Some(Expr::StringLiteral(key)), Expr::StringLiteral(value)) =
                (item.key.as_ref(), &item.value)
            {
                out.insert(
                    key.value.to_str().to_owned(),
                    value.value.to_str().to_owned(),
                );
            }
        }
    }
    out
}

fn string_set(expression: &Expr) -> BTreeSet<String> {
    if let Expr::Dict(dict) = expression {
        return dict
            .items
            .iter()
            .filter_map(|item| match item.key.as_ref() {
                Some(Expr::StringLiteral(text)) => Some(text.value.to_str().to_owned()),
                _ => None,
            })
            .collect();
    }
    let elements = match expression {
        Expr::Tuple(tuple) => &tuple.elts,
        Expr::List(list) => &list.elts,
        Expr::Set(set) => &set.elts,
        _ => return BTreeSet::new(),
    };
    elements
        .iter()
        .filter_map(|element| match element {
            Expr::StringLiteral(text) => Some(text.value.to_str().to_owned()),
            _ => None,
        })
        .collect()
}

/// Check that every parameter of a `@mirrors`-decorated callable is classified:
/// a gdsfactory9 argument is shared, an `alternative`, `pending`, `removed` or
/// `review`; a gdsfactory10 parameter is shared, `adds`, or an `alternative` target.
fn check_parameters(
    gdsfactory: &BTreeMap<String, Module>,
    gdsf: &BTreeMap<String, Module>,
) -> Vec<ParamIssue> {
    let mut issues = Vec::new();
    for (relative, module) in gdsf {
        if in_component_tree(relative) {
            // Governed by `check_component_signatures`.
            continue;
        }
        for (function, declaration) in &module.mirrors {
            // Everything gdsfactory9's callable accepts: the decorator's own path
            // first, followed through re-exports, aliases and `**kwargs`
            // forwarding, else the function of the same name at the same path.
            let resolved = declaration
                .path
                .as_deref()
                .and_then(|path| accepted_arguments(gdsfactory, path))
                .or_else(|| accepted_in(gdsfactory, relative, function));
            let Some(gdsfactory_params) = resolved.as_ref() else {
                continue;
            };
            let Some(gdsf_params) = module.params.get(function) else {
                continue;
            };
            let mut push = |kind, name: &str| {
                issues.push(ParamIssue {
                    module: relative.clone(),
                    function: function.clone(),
                    kind,
                    name: name.to_owned(),
                });
            };
            // No gdsfactory10 callable takes a `**kwargs` pass-through: its
            // signature is the set of keywords it accepts.
            if module.var_kwargs.contains(function) {
                push("takes **kwargs", "**kwargs");
            }
            for parameter in gdsfactory_params.difference(gdsf_params) {
                if !declaration.alternative.contains_key(parameter)
                    && !declaration.pending.contains(parameter)
                    && !declaration.removed.contains_key(parameter)
                    && !declaration.review.contains(parameter)
                {
                    push("unclassified gdsfactory argument", parameter);
                }
            }
            for parameter in gdsf_params.difference(gdsfactory_params) {
                if !declaration.adds.contains(parameter)
                    && !declaration
                        .alternative
                        .values()
                        .any(|value| value == parameter)
                {
                    push("unclassified gdsfactory10 parameter", parameter);
                }
            }
            for parameter in declaration.alternative.keys() {
                if !gdsfactory_params.contains(parameter) {
                    push("stale alternative (not a gdsfactory argument)", parameter);
                }
            }
            for parameter in declaration.alternative.values() {
                if !gdsf_params.contains(parameter) {
                    push(
                        "alternative target is not a gdsfactory10 parameter",
                        parameter,
                    );
                }
            }
            for parameter in &declaration.pending {
                if !gdsfactory_params.contains(parameter) {
                    push("stale pending (not a gdsfactory argument)", parameter);
                }
            }
            for parameter in declaration.removed.keys() {
                if !gdsfactory_params.contains(parameter) {
                    push("stale removed (not a gdsfactory argument)", parameter);
                }
            }
            for parameter in &declaration.review {
                if !gdsfactory_params.contains(parameter) {
                    push("stale review (not a gdsfactory argument)", parameter);
                }
            }
            for parameter in &declaration.adds {
                if !gdsf_params.contains(parameter) {
                    push("stale adds (not a gdsfactory10 parameter)", parameter);
                }
            }
            for parameter in declaration.type_divergence.keys() {
                if parameter != "return" && !gdsf_params.contains(parameter) {
                    push(
                        "stale type_divergence (not a gdsfactory10 parameter)",
                        parameter,
                    );
                }
            }
        }
    }
    issues
}

/// An implemented mirrored callable whose parameters diverge from gdsfactory9's
/// must carry `@mirrors`; one with the same named parameters is API-compatible
/// as far as this check sees and needs nothing. Stubs and private helpers are
/// exempt.
fn check_undecorated(
    gdsfactory: &BTreeMap<String, Module>,
    gdsf: &BTreeMap<String, Module>,
) -> Vec<(String, String)> {
    let mut issues = Vec::new();
    for (relative, module) in gdsf {
        if in_component_tree(relative) {
            // The component trees are governed by `check_component_signatures`,
            // not by the `@mirrors` divergence check.
            continue;
        }
        if !gdsfactory.contains_key(relative) {
            continue;
        }
        for (function, params) in &module.params {
            if function.starts_with('_')
                || module.stubs.contains(function)
                || module.mirrors.contains_key(function)
            {
                continue;
            }
            let Some(gdsfactory_params) = accepted_in(gdsfactory, relative, function) else {
                continue;
            };
            // Resolved the same way on both sides, so a callable that forwards
            // `**kwargs` like gdsfactory9's does matches it.
            let accepted = accepted_in(gdsf, relative, function).unwrap_or_else(|| params.clone());
            // Annotating an existing open **kwargs with Unpack does not
            // introduce new runtime parameters. Still compare explicit names,
            // missing arguments, and two closed keyword sets normally.
            let reference = &gdsfactory[relative];
            let open = reference.var_kwargs.contains(function)
                && !reference.typed_dict_refs.contains_key(function);
            let covered = |name: &String| {
                open && module
                    .unpacked
                    .get(function)
                    .is_some_and(|fields| fields.contains(name))
            };
            if !gdsfactory_params.is_subset(&accepted)
                || !accepted.difference(&gdsfactory_params).all(covered)
            {
                issues.push((relative.clone(), function.clone()));
            }
        }
    }
    issues
}

/// The component library's signature rule: a public function
/// of `components/<path>` and `component_functions/<path>` share one signature,
/// and neither may declare an argument gdsfactory9 does not have. A
/// missing argument is allowed.
fn check_component_signatures(
    gdsfactory: &BTreeMap<String, Module>,
    gdsf: &BTreeMap<String, Module>,
) -> Vec<SignatureIssue> {
    let mut issues = Vec::new();
    for (relative, module) in gdsf {
        if !in_component_tree(relative) {
            continue;
        }
        let gdsfactory_module = gdsfactory.get(relative);
        for (function, params) in &module.params {
            if function.starts_with('_') || module.stubs.contains(function) {
                continue;
            }
            if let Some(upstream_module) = gdsfactory_module {
                // A `CellAlias`/`partial` in gdsfactory9 accepts its target's arguments,
                // and a `**kwargs` the arguments of what it forwards to.
                if let Some(upstream) = accepted_in(gdsfactory, relative, function).as_ref() {
                    // gdsfactory9's `**kwargs` accepts any keyword, so a named gdsfactory10
                    // argument is not a fork when gdsfactory9 declares one.
                    let variadic = upstream_module.var_kwargs.contains(function);
                    let parts = module.injected.get(function);
                    for name in params.difference(upstream) {
                        if variadic
                            || COMPONENT_VOCABULARY.contains(&name.as_str())
                            || parts.is_some_and(|parts| parts.contains(name))
                        {
                            continue;
                        }
                        issues.push(SignatureIssue {
                            module: relative.clone(),
                            function: function.clone(),
                            kind: "extra argument",
                            name: name.clone(),
                        });
                    }
                    for name in upstream.difference(params) {
                        issues.push(SignatureIssue {
                            module: relative.clone(),
                            function: function.clone(),
                            kind: "pending argument",
                            name: name.clone(),
                        });
                    }
                }
            }
            // The `components` side owns each report, so a mismatch is listed
            // once.
            let Some(rest) = relative.strip_prefix("components/") else {
                continue;
            };
            let counterpart = format!("component_functions/{rest}");
            let Some(other) = gdsf.get(&counterpart) else {
                continue;
            };
            let Some(other_params) = other.params.get(function) else {
                continue;
            };
            if params != other_params {
                let parts = other.injected.get(function);
                let mut names: Vec<String> = params
                    .symmetric_difference(other_params)
                    .filter(|name| !parts.is_some_and(|parts| parts.contains(*name)))
                    .cloned()
                    .collect();
                names.sort();
                for name in names {
                    issues.push(SignatureIssue {
                        module: relative.clone(),
                        function: function.clone(),
                        kind: "components/component_functions mismatch",
                        name,
                    });
                }
            }
        }
    }
    issues.sort();
    issues
}

/// Read literals and unpacked export tables without importing the Python module.
fn literal_all(
    assign: &ruff_python_ast::StmtAssign,
    assignments: &BTreeMap<&str, &Expr>,
) -> Option<BTreeSet<String>> {
    let is_all = assign
        .targets
        .iter()
        .any(|target| matches!(target, Expr::Name(name) if name.id.as_str() == "__all__"));
    if !is_all {
        return None;
    }
    let elements = match assign.value.as_ref() {
        Expr::List(list) => &list.elts,
        Expr::Tuple(tuple) => &tuple.elts,
        _ => return None,
    };
    let mut names = string_set(&assign.value);
    for element in elements {
        let Expr::Starred(star) = element else {
            continue;
        };
        let Expr::Name(name) = star.value.as_ref() else {
            continue;
        };
        if let Some(table) = assignments.get(name.id.as_str()) {
            names.extend(string_set(table));
        }
    }
    Some(names)
}

/// The plain names an assignment target binds.
fn target_names(target: &Expr, names: &mut BTreeSet<String>, kinds: &mut BTreeMap<String, Kind>) {
    match target {
        Expr::Name(name) => {
            let bound = name.id.to_string();
            names.insert(bound.clone());
            kinds.insert(bound, Kind::Value);
        }
        Expr::Tuple(tuple) => {
            for element in &tuple.elts {
                target_names(element, names, kinds);
            }
        }
        Expr::List(list) => {
            for element in &list.elts {
                target_names(element, names, kinds);
            }
        }
        Expr::Starred(starred) => target_names(&starred.value, names, kinds),
        _ => {}
    }
}

/// The refused names' one canonical home, a root-relative gdsfactory10 module.
fn refused_home(name: &str, origin: &str) -> String {
    if name == "kcl" {
        "kcl.py".to_owned()
    } else if origin == "klayout" {
        "kdb.py".to_owned()
    } else {
        "kf.py".to_owned()
    }
}

/// What the mirror is missing.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// gdsfactory9 modules with no gdsfactory10 module at the same path.
    pub missing_files: Vec<String>,
    /// `(module, name)` required but not bound in the gdsfactory10 module.
    pub missing_names: Vec<(String, String)>,
    /// `(home, name)` a refused name with no canonical home binding.
    pub missing_refused: Vec<(String, String)>,
    /// Parameters of a `@mirrors` callable with no declared disposition.
    pub param_issues: Vec<ParamIssue>,
    /// `(module, function)` a diverging mirrored callable without `@mirrors`.
    pub undecorated: Vec<(String, String)>,
    /// A component-library signature divergence.
    pub signature_issues: Vec<SignatureIssue>,
    /// Every required name, for a coverage count.
    pub required: usize,
    /// Every covered name.
    pub covered: usize,
}

impl Report {
    /// Whether the mirror is complete.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.missing_files.is_empty()
            && self.missing_names.is_empty()
            && self.missing_refused.is_empty()
            && self.param_issues.is_empty()
            && self.undecorated.is_empty()
            && self
                .signature_issues
                .iter()
                .all(|issue| issue.kind == "pending argument")
    }
}

/// Compare the gdsfactory9 package at `gdsfactory_root` with the gdsfactory10 package
/// at `gdsf_root`.
#[must_use]
pub fn check(gdsfactory_root: &Path, gdsf_root: &Path) -> Report {
    let mut gdsfactory = surface(gdsfactory_root);
    let mut gdsf = surface(gdsf_root);
    apply_typed_dicts(&mut gdsf);
    apply_typed_dicts(&mut gdsfactory);
    let mut report = Report::default();

    for (relative, module) in &gdsfactory {
        report.required += module.required.len();
        match gdsf.get(relative) {
            None => report.missing_files.push(relative.clone()),
            Some(mirror) => {
                for name in &module.required {
                    // A literal `__all__` declares the module's surface even when
                    // the name is resolved lazily (a PEP 562 `__getattr__`):
                    // `gdsfactory.components` re-exports 395 names that way so
                    // importing it does not execute the whole library. A declaration is as good as a binding
                    // for parity; the module still answers the name at runtime.
                    if mirror.bound.contains(name)
                        || mirror.declared_all.contains(name)
                        || mirror.removed.contains(name)
                    {
                        report.covered += 1;
                    } else {
                        report.missing_names.push((relative.clone(), name.clone()));
                    }
                }
            }
        }
    }

    let mut refused: BTreeMap<String, String> = BTreeMap::new();
    for module in gdsfactory.values() {
        for (name, origin) in &module.refused {
            refused.insert(name.clone(), origin.clone());
        }
    }
    for (name, origin) in &refused {
        if name == "kf" || name == "kdb" || name == "kcl" || ADOPTED.contains(&name.as_str()) {
            // The namespace modules themselves, and the names gdsfactory10 adopts
            // elsewhere: existence is a file-parity or mirrored-module
            // concern, not a binding in the leaf.
            continue;
        }
        let home = refused_home(name, origin);
        let bound = gdsf
            .get(&home)
            .is_some_and(|module| module.bound.contains(name));
        if !bound {
            report.missing_refused.push((home, name.clone()));
        }
    }

    report.missing_names.sort();
    report.missing_refused.sort();
    report.param_issues = check_parameters(&gdsfactory, &gdsf);
    report.undecorated = check_undecorated(&gdsfactory, &gdsf);
    report.signature_issues = check_component_signatures(&gdsfactory, &gdsf);
    report
}

/// The gdsfactory10 names the Rust extension already provides: a mirror module
/// re-exports them rather than stubbing them.
const RUST: &[&str] = &[
    "Component",
    "CrossSection",
    "Instance",
    "Port",
    "Ports",
    "boolean",
    "merge",
    "cell_name",
    "content_key",
    "extrude",
    "leaf_of",
    "module_of",
    "parse_cell_name",
    "qr_matrix",
    "read_gds",
    "simplify",
    "snap",
    "text_freetype",
];

/// Write a **create-only** stub module for every gdsfactory9 module the gdsfactory10
/// tree lacks, returning the root-relative paths written. Existing files are
/// never touched; `__init__.py` modules are hand-written and skipped.
pub fn scaffold(gdsfactory_root: &Path, gdsf_root: &Path) -> Vec<String> {
    let gdsfactory = surface(gdsfactory_root);
    // Where the gdsfactory10 tree already binds each name, so the scaffolder re-exports
    // an existing implementation instead of seeding a duplicate stub over it.
    let existing = surface(gdsf_root);
    let mut homes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (relative, module) in &existing {
        let path = import_path(relative);
        for name in &module.bound {
            homes.entry(name.clone()).or_default().insert(path.clone());
        }
    }
    let mut written = Vec::new();
    for (relative, module) in &gdsfactory {
        if relative.ends_with("__init__.py") {
            continue;
        }
        let target = gdsf_root.join(relative);
        if target.exists() {
            continue;
        }
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(&target, render(relative, module, &homes)).is_ok() {
            written.push(relative.clone());
        }
    }
    written.sort();
    written
}

/// Every required name of the package at `root`, as `(import path, name)`, the
/// authoritative surface the mirror ledger enumerates.
#[must_use]
pub fn required_names(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (relative, module) in surface(root) {
        let path = import_path(&relative);
        for name in &module.required {
            out.push((path.clone(), name.clone()));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The import path of a root-relative module file, an `__init__.py` being its
/// package.
fn import_path(relative: &str) -> String {
    let stripped = relative.strip_suffix(".py").unwrap_or(relative);
    let parts: Vec<&str> = stripped.split('/').collect();
    if parts.last() == Some(&"__init__") {
        let package = &parts[..parts.len() - 1];
        if package.is_empty() {
            "gdsfactory".to_owned()
        } else {
            format!("gdsfactory.{}", package.join("."))
        }
    } else {
        format!("gdsfactory.{}", parts.join("."))
    }
}

/// One stub module's source. A name the gdsfactory10 tree already binds elsewhere is
/// re-exported from there instead of stubbed, so the scaffolder can never seed
/// a duplicate stub over an implementation.
fn render(relative: &str, module: &Module, homes: &BTreeMap<String, BTreeSet<String>>) -> String {
    let dotted = relative.trim_end_matches(".py").replace('/', ".");
    let mut out = String::new();
    let mut reexports: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut ambiguous: Vec<(&str, &BTreeSet<String>)> = Vec::new();
    out.push_str(&format!(
        "\"\"\"gdsfactory10's mirror of gdsfactory9's ``{relative}``.\"\"\"\n\n"
    ));
    out.push_str("from __future__ import annotations\n\nfrom typing import Any\n\n");
    out.push_str("from gdsfactory._stub import stub, stub_value\n");

    let rust: Vec<&str> = module
        .defined
        .iter()
        .filter(|name| RUST.contains(&name.as_str()))
        .map(String::as_str)
        .collect();
    if !rust.is_empty() {
        out.push_str(&format!(
            "\nfrom gdsfactory._gdsf import {}\n",
            rust.join(", ")
        ));
    }

    let mut refused: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for (name, origin) in &module.refused {
        if matches!(name.as_str(), "kf" | "kdb" | "kcl") {
            // The namespace module itself: bind the module, not a name in it.
            out.push_str(&format!("import gdsfactory.{name} as {name}\n"));
            continue;
        }
        if let Some(set) = homes.get(name) {
            match set.iter().next().filter(|_| set.len() == 1) {
                Some(home) => reexports.entry(home.clone()).or_default().push(name),
                None => ambiguous.push((name, set)),
            }
            continue;
        }
        let source = if ADOPTED.contains(&name.as_str()) {
            "gdsfactory._gdsf".to_owned()
        } else {
            format!(
                "gdsfactory.{}",
                refused_home(name, origin).trim_end_matches(".py")
            )
        };
        refused.entry(source).or_default().push(name);
    }
    for (source, mut names) in refused {
        names.sort_unstable();
        out.push_str(&format!("from {source} import {}\n", names.join(", ")));
    }

    for name in &module.defined {
        if RUST.contains(&name.as_str()) {
            continue;
        }
        if let Some(set) = homes.get(name) {
            match set.iter().next().filter(|_| set.len() == 1) {
                Some(home) => reexports.entry(home.clone()).or_default().push(name),
                None => ambiguous.push((name, set)),
            }
            continue;
        }
        match module.kinds.get(name) {
            Some(Kind::Class) => out.push_str(&format!(
                "\n\n@stub(reason=\"needs: port\")\nclass {name}:\n    \"\"\"gdsfactory's ``{name}``.\"\"\"\n"
            )),
            Some(Kind::Function) => out.push_str(&format!(
                "\n\n@stub(reason=\"needs: port\")\ndef {name}(*args: Any, **kwargs: Any) -> Any:\n    \"\"\"gdsfactory's ``{name}``.\"\"\"\n"
            )),
            _ => out.push_str(&format!(
                "\n\n{name} = stub_value(\"gdsfactory.{dotted}.{name}\")\n"
            )),
        }
    }

    for (source, mut names) in reexports {
        names.sort_unstable();
        out.push_str(&format!("from {source} import {}\n", names.join(", ")));
    }
    for (name, set) in ambiguous {
        let homes: Vec<&str> = set.iter().map(String::as_str).collect();
        out.push_str(&format!(
            "# TODO: {name} is already bound in {}; re-export or move it\n",
            homes.join(", ")
        ));
    }
    out
}
