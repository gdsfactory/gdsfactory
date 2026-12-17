//! The mechanical source edits a stage-0 migration applies.
//!
//! Every edit is a byte span and its replacement, so applying them is a splice
//! and the analysis never rewrites more than the construct it matched. Anything
//! the tool cannot route is a **gap** (a `needs_judgement` entry), never a guess.
//!

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{PySourceType, Stmt};
use ruff_python_parser::parse_unchecked_source;
use ruff_text_size::Ranged;

/// One source edit: replace `source[start..end]` with `replacement`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Patch {
    /// The step that produced it, e.g. `route-engine-import`.
    pub step: String,
    /// Byte offset of the span's start in the file.
    pub start: usize,
    /// Byte offset of the span's end in the file.
    pub end: usize,
    /// What the span is rewritten to.
    pub replacement: String,
}

/// A spot the tool would not touch: it needs judgement.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Gap {
    /// The file, relative to the project root.
    pub file: String,
    /// 1-based line.
    pub line: u32,
    /// Why the tool left it alone.
    pub reason: String,
}

/// The SDK stub module an engine import is routed to.
///
/// Only the two exact modules the SDK ships a stub for: `kfactory` →
/// `gdsfactory.kf`, `klayout.db` → `gdsfactory.kdb`. A submodule
/// (`kfactory.decorators`) has no stub and is a gap.
///
#[must_use]
fn route(module: &str) -> Option<&'static str> {
    match module {
        "kfactory" => Some("gdsfactory.kf"),
        "kfactory.kdb" => Some("gdsfactory.kdb"),
        "klayout.db" => Some("gdsfactory.kdb"),
        // The legacy extension package's import root is `gdsfactoryplus`; the gdsfactory9 `gdsfactoryplus.core.shared` path
        // is gone.
        //
        "gdsfactoryplus.core.shared" => Some("gdsfactoryplus"),
        _ => None,
    }
}

/// Whether `module` names an engine gdsfactory10 does not depend on at all.
#[must_use]
fn is_engine(module: &str) -> bool {
    matches!(module.split('.').next(), Some("kfactory" | "klayout"))
}

/// Top-level import spellings only. They support a review hint, not a
/// rewrite: a local binding can shadow a name and overloads depend on types.
fn imports(suite: &[Stmt]) -> BTreeMap<String, String> {
    let mut paths = BTreeMap::new();
    for stmt in suite {
        match stmt {
            Stmt::Import(import) => {
                for alias in &import.names {
                    let module = alias.name.as_str();
                    if let Some(name) = &alias.asname {
                        paths.insert(name.to_string(), module.to_owned());
                    } else if let Some(root) = module.split('.').next() {
                        paths.insert(root.to_owned(), root.to_owned());
                    }
                }
            }
            Stmt::ImportFrom(from) if from.level == 0 => {
                let Some(module) = &from.module else { continue };
                for alias in &from.names {
                    let name = alias.asname.as_ref().unwrap_or(&alias.name);
                    paths.insert(name.to_string(), format!("{module}.{}", alias.name));
                }
            }
            _ => {}
        }
    }
    paths
}

fn transform_hint(
    func: &ruff_python_ast::Expr,
    paths: &BTreeMap<String, String>,
) -> Option<&'static str> {
    use ruff_python_ast::Expr;
    fn path(expr: &Expr, paths: &BTreeMap<String, String>) -> Option<String> {
        match expr {
            Expr::Name(name) => paths.get(name.id.as_str()).cloned(),
            Expr::Attribute(attr) => Some(format!("{}.{}", path(&attr.value, paths)?, attr.attr)),
            _ => None,
        }
    }
    if let Expr::Attribute(attr) = func {
        if !matches!(attr.attr.as_str(), "Trans" | "DTrans") {
            return None;
        }
    }
    let qualified = path(func, paths)?;
    let (module, name) = qualified.rsplit_once('.')?;
    if !matches!(module, "klayout.db" | "kfactory.kdb" | "gdsfactory.kdb") {
        return None;
    }
    match name {
        "Trans" => Some(
            "review Trans: KLayout rotation codes are quarter turns and displacements are DBU; \
             the SDK uses degrees and microns. Convert DBU with gf.kcl.to_um; \
             two arguments mean (x, y) in the SDK",
        ),
        "DTrans" => Some(
            "review DTrans: KLayout rotation codes are quarter turns; the SDK uses degrees \
             and treats two arguments as (x, y), not (rotation, mirror)",
        ),
        _ => None,
    }
}

/// A from-import resolves members immediately, even if the names
/// are only used in postponed annotations.
fn member_gap(module: &str, name: &str) -> Option<String> {
    if name == "*" && (is_engine(module) || module == "gdsfactory.kdb") {
        return Some(format!(
            "replace `from {module} import *` with explicit names; the compatibility module exports different members"
        ));
    }
    // Include previously routed imports: kdb exposes value constructors,
    // not an engine. Keep this list aligned with gdsfactory.kdb.__all__.
    const VALUES: &[&str] = &[
        "Box", "DBox", "Point", "DPoint", "Polygon", "DPolygon", "Trans", "DTrans",
    ];
    if !(route(module) == Some("gdsfactory.kdb") || module == "gdsfactory.kdb")
        || VALUES.contains(&name)
    {
        return None;
    }
    let hint = match name {
        "Region" => "use gf.boolean or component polygon queries for region operations",
        "LayerInfo" => "use a (layer, datatype) pair or gf.get_layer_info",
        "Layout" => "use gf.Component for construction or an external tool for database access",
        _ => "port its uses before routing this import",
    };
    Some(format!(
        "`{module}.{name}` is not a supported `gdsfactory.kdb` value; {hint}"
    ))
}

/// Collects the patches and gaps of one file's source.
struct Collect<'a> {
    source: &'a str,
    patches: Vec<Patch>,
    gaps: Vec<(usize, String)>,
    imports: BTreeMap<String, String>,
}

impl Collect<'_> {
    fn patch(&mut self, step: &str, start: usize, end: usize, replacement: String) {
        self.patches.push(Patch {
            step: step.to_owned(),
            start,
            end,
            replacement,
        });
    }

    fn gap(&mut self, at: usize, reason: impl Into<String>) {
        self.gaps.push((at, reason.into()));
    }
}

impl<'a> Visitor<'a> for Collect<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        self.stmt(stmt);
        visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a ruff_python_ast::Expr) {
        if let ruff_python_ast::Expr::Call(call) = expr {
            if !call.arguments.args.is_empty() || !call.arguments.keywords.is_empty() {
                if let Some(reason) = transform_hint(&call.func, &self.imports) {
                    self.gap(call.start().to_usize(), reason);
                }
            }
            if is_pdk_call(&call.func) {
                for keyword in &call.arguments.keywords {
                    let Some(arg) = keyword.arg.as_ref() else {
                        continue;
                    };
                    if !matches!(arg.as_str(), "models" | "model_cards") {
                        continue;
                    }
                    let (start, end) = keyword_removal(
                        self.source,
                        keyword.start().to_usize(),
                        keyword.end().to_usize(),
                    );
                    self.patch("drop-pdk-model-field", start, end, String::new());
                }
            }
        }
        visitor::walk_expr(self, expr);
    }
}

/// Whether `func` names a `Pdk` (or `…Pdk`, e.g. `IntelPdk`) call.
#[must_use]
fn is_pdk_call(func: &ruff_python_ast::Expr) -> bool {
    let name = match func {
        ruff_python_ast::Expr::Name(name) => name.id.as_str(),
        ruff_python_ast::Expr::Attribute(attr) => attr.attr.as_str(),
        _ => return false,
    };
    name == "Pdk" || name.ends_with("Pdk")
}

/// The span that removes a keyword argument cleanly: the keyword with its
/// trailing comma and the whitespace after it, or the comma before it when it
/// is the last argument.
#[must_use]
fn keyword_removal(source: &str, start: usize, end: usize) -> (usize, usize) {
    let bytes = source.as_bytes();
    let mut after = end;
    while after < bytes.len() && bytes[after].is_ascii_whitespace() {
        after += 1;
    }
    if after < bytes.len() && bytes[after] == b',' {
        let mut stop = after + 1;
        while stop < bytes.len() && bytes[stop].is_ascii_whitespace() {
            stop += 1;
        }
        return (start, stop);
    }
    let mut before = start;
    while before > 0 && bytes[before - 1].is_ascii_whitespace() {
        before -= 1;
    }
    if before > 0 && bytes[before - 1] == b',' {
        return (before - 1, end);
    }
    (start, end)
}

impl Collect<'_> {
    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Import(import) => {
                let mut parts = Vec::new();
                let mut changed = false;
                for alias in &import.names {
                    let name = alias.name.to_string();
                    match route(&name) {
                        Some(new) => {
                            // Python binds the *package*, not the submodule,
                            // for an unaliased dotted import. Rebinding the
                            // package to the shim breaks e.g. klayout.db.Box.
                            if alias.asname.is_none() && name.contains('.') {
                                self.gap(
                                    alias.start().to_usize(),
                                    format!(
                                        "cannot preserve the package binding of `import {name}`; use an explicit alias and update qualified uses first"
                                    ),
                                );
                                return;
                            }
                            let bound = alias
                                .asname
                                .as_ref()
                                .map_or_else(|| name.clone(), |name| name.to_string());
                            parts.push(format!("{new} as {bound}"));
                            changed = true;
                        }
                        None if is_engine(&name) => {
                            self.gap(
                                import.start().to_usize(),
                                format!(
                                    "cannot route `import {name}` to a stub module — do it by hand"
                                ),
                            );
                            return;
                        }
                        None => parts.push(match &alias.asname {
                            Some(asname) => format!("{name} as {asname}"),
                            None => name,
                        }),
                    }
                }
                if changed {
                    self.patch(
                        "route-engine-import",
                        import.start().to_usize(),
                        import.end().to_usize(),
                        format!("import {}", parts.join(", ")),
                    );
                }
            }
            Stmt::ImportFrom(from) => {
                let Some(module) = &from.module else {
                    return;
                };
                let module = module.to_string();
                // A routed module patches; an unrouted engine module is a gap;
                // anything else is left alone.
                let routed = route(&module);
                if from.level == 0 {
                    let mut refused = false;
                    for alias in &from.names {
                        if let Some(reason) = member_gap(&module, alias.name.as_str()) {
                            self.gap(alias.start().to_usize(), reason);
                            refused = true;
                        }
                    }
                    if refused {
                        return;
                    }
                }
                if routed.is_none() && !is_engine(&module) {
                    return;
                }
                if from.level > 0 {
                    self.gap(
                        from.start().to_usize(),
                        format!(
                            "cannot route the relative engine import `from .{module} import …`"
                        ),
                    );
                    return;
                }
                let Some(new) = routed else {
                    self.gap(
                        from.start().to_usize(),
                        format!("`{module}` has no stub submodule — route `import {module}` instead, by hand"),
                    );
                    return;
                };
                // `from kfactory import kdb` imports a *submodule*: route it to
                // the `gdsfactory.kdb` stub, not to a name in `gdsfactory.kf`.
                if module == "kfactory" {
                    let mut from_names: Vec<String> = Vec::new();
                    let mut sub_imports: Vec<String> = Vec::new();
                    for alias in &from.names {
                        let bound = alias
                            .asname
                            .as_ref()
                            .map_or_else(|| alias.name.to_string(), |name| name.to_string());
                        if alias.name.as_str() == "kdb" {
                            sub_imports.push(format!("import gdsfactory.kdb as {bound}"));
                        } else {
                            from_names.push(match &alias.asname {
                                Some(asname) => format!("{} as {asname}", alias.name),
                                None => alias.name.to_string(),
                            });
                        }
                    }
                    if !sub_imports.is_empty() {
                        let mut replacement = Vec::new();
                        if !from_names.is_empty() {
                            replacement
                                .push(format!("from {new} import {}", from_names.join(", ")));
                        }
                        replacement.extend(sub_imports);
                        // A split import must stay in the original suite.
                        // After a colon or semicolon the suite is inline.
                        let prefix = self.source[..from.start().to_usize()]
                            .rsplit('\n')
                            .next()
                            .unwrap_or_default();
                        let separator = if prefix.trim().is_empty() {
                            format!("\n{prefix}")
                        } else {
                            "; ".to_owned()
                        };
                        self.patch(
                            "route-engine-import",
                            from.start().to_usize(),
                            from.end().to_usize(),
                            replacement.join(&separator),
                        );
                        return;
                    }
                }
                let names = from
                    .names
                    .iter()
                    .map(|alias| match &alias.asname {
                        Some(asname) => format!("{} as {asname}", alias.name),
                        None => alias.name.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                self.patch(
                    "route-engine-import",
                    from.start().to_usize(),
                    from.end().to_usize(),
                    format!("from {new} import {names}"),
                );
            }
            _ => {}
        }
    }
}

/// The patches and gaps for one file's source. `file` is the root-relative path
/// the gaps are reported under.
#[must_use]
pub fn analyze(file: &str, source: &str) -> (Vec<Patch>, Vec<Gap>) {
    let parsed = parse_unchecked_source(source, PySourceType::Python);
    let mut collect = Collect {
        source,
        patches: Vec::new(),
        gaps: Vec::new(),
        imports: imports(parsed.suite()),
    };
    for stmt in parsed.suite() {
        collect.visit_stmt(stmt);
    }
    // Applying spans back to front keeps the earlier offsets valid.
    collect.patches.sort_by_key(|patch| patch.start);
    let gaps = collect
        .gaps
        .into_iter()
        .map(|(at, reason)| Gap {
            file: file.to_owned(),
            line: line_of(source, at),
            reason,
        })
        .collect();
    (collect.patches, gaps)
}

/// Apply `patches` (already sorted by start) to `source`, back to front.
#[must_use]
pub fn apply(source: &str, patches: &[Patch]) -> String {
    let mut out = source.to_owned();
    for patch in patches.iter().rev() {
        out.replace_range(patch.start..patch.end, &patch.replacement);
    }
    out
}

/// The 1-based line of byte offset `at`.
#[must_use]
pub fn line_of(source: &str, at: usize) -> u32 {
    let at = at.min(source.len());
    1 + source.as_bytes()[..at]
        .iter()
        .filter(|byte| **byte == b'\n')
        .count() as u32
}

/// Compiled artifacts a stale build leaves behind: a
/// `<package>/**/__init__*.so` (`.pyd` on Windows) that shadows the edited
/// `.py`.
///
#[must_use]
pub fn stale_artifacts(package_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in walkdir::WalkDir::new(package_dir).into_iter().flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
            continue;
        };
        // Python extensions are `.so` on Unix and `.pyd` on Windows.
        let compiled = name.ends_with(".so") || name.ends_with(".pyd");
        if path.is_file() && name.starts_with("__init__") && compiled {
            out.push(path.to_owned());
        }
    }
    out.sort();
    out
}
