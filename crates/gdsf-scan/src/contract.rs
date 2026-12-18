//! Static part of a managed signature. No imports or project code execution.
use crate::Param;
use gdsf_types::{ParamValue, Params};
use gdsf_units::{Annotation, Expression};
use ruff_python_ast::{Expr, UnaryOp};
use ruff_python_parser::parse_expression;
use ruff_text_size::Ranged;

// Only expand type positions. A string literal, a mapping key's value or an
// unrelated variable with the same spelling must never become an expression.
pub(crate) fn expand_aliases(
    source: &str,
    stmts: &[ruff_python_ast::Stmt],
    function: &ruff_python_ast::StmtFunctionDef,
    params: &mut [Param],
) {
    use ruff_python_ast::Stmt;
    if !source.contains("Annotated") {
        return;
    }
    let mut aliases = BTreeMap::new();
    for stmt in stmts
        .iter()
        .take_while(|s| s.range().start() < function.range.start())
    {
        let (key, value) = match stmt {
            Stmt::Assign(a) if a.targets.len() == 1 => (&a.targets[0], a.value.as_ref()),
            Stmt::TypeAlias(a) => (a.name.as_ref(), a.value.as_ref()),
            _ => continue,
        };
        let Expr::Name(key) = key else { continue };
        let raw = &source[value.range()];
        let expanded = expand(raw, &aliases);
        if expanded.contains("Annotated") {
            aliases.insert(key.id.to_string(), expanded);
        } else {
            aliases.remove(key.id.as_str());
        }
    }
    if aliases.is_empty() {
        return;
    }
    for p in params {
        if let Some(s) = &mut p.annotation {
            *s = expand(s, &aliases);
        }
    }
}

fn expand(raw: &str, aliases: &BTreeMap<String, String>) -> String {
    fn positions<'a>(e: &'a Expr, out: &mut Vec<&'a ruff_python_ast::ExprName>) {
        match e {
            Expr::Name(n) => out.push(n),
            Expr::Subscript(s) => match s.slice.as_ref() {
                Expr::Tuple(t) if name(&s.value) == "Annotated" => {
                    if let Some(base) = t.elts.first() {
                        positions(base, out)
                    }
                }
                Expr::Tuple(t) => {
                    for arg in &t.elts {
                        positions(arg, out)
                    }
                }
                e => positions(e, out),
            },
            _ => {}
        }
    }
    let mut result = raw.to_owned();
    if !aliases.is_empty() {
        if let Ok(parsed) = parse_expression(raw) {
            let mut names = vec![];
            positions(parsed.expr(), &mut names);
            for n in names.into_iter().rev() {
                if let Some(replacement) = aliases.get(n.id.as_str()) {
                    if result.len() + replacement.len() > 8192 {
                        return raw.to_owned();
                    }
                    result.replace_range(
                        n.range.start().to_usize()..n.range.end().to_usize(),
                        replacement,
                    );
                }
            }
        }
    }
    result
}
use std::collections::{BTreeMap, BTreeSet};

fn name(expr: &Expr) -> &str {
    match expr {
        Expr::Name(n) => &n.id,
        Expr::Attribute(a) => &a.attr,
        _ => "",
    }
}

fn string(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::StringLiteral(s) => Some(s.value.to_str()),
        _ => None,
    }
}

/// Constraints attach to numerical leaves, not mapping keys or container sizes.
#[derive(Debug)]
enum Check {
    Leaf(Annotation, String),
    Values(Box<Check>),
    Tuple(Vec<Check>),
    Skip,
}

impl Check {
    fn parse(mut expr: &Expr, mut metadata: Vec<String>) -> Result<Self, String> {
        while let Expr::Subscript(s) = expr {
            let args = match s.slice.as_ref() {
                Expr::Tuple(t) => t.elts.as_slice(),
                other => std::slice::from_ref(other),
            };
            let Some(first) = args.first() else {
                return Ok(Self::Skip);
            };
            match name(&s.value) {
                "Annotated" => {
                    metadata.extend(args[1..].iter().filter_map(string).map(str::to_owned));
                    expr = first;
                }
                "tuple" | "Tuple" if !matches!(args.get(1), Some(Expr::EllipsisLiteral(_))) => {
                    return args
                        .iter()
                        .map(|arg| Self::parse(arg, metadata.clone()))
                        .collect::<Result<_, _>>()
                        .map(Self::Tuple);
                }
                "list" | "List" | "Sequence" | "tuple" | "Tuple" => {
                    return Ok(Self::Values(Box::new(Self::parse(first, metadata)?)))
                }
                "dict" | "Dict" | "Mapping" if args.len() == 2 => {
                    return Ok(Self::Values(Box::new(Self::parse(&args[1], metadata)?)))
                }
                _ => return Ok(Self::Skip),
            }
        }
        if metadata.is_empty() || !matches!(name(expr), "float" | "int") {
            return Ok(Self::Skip);
        }
        let annotation = Annotation::from_metadata(metadata.iter().map(String::as_str))
            .map_err(|e| e.to_string())?;
        Ok(Self::Leaf(annotation, metadata.join(", ")))
    }

    fn active(&self) -> bool {
        match self {
            Self::Leaf(a, _) => a.has_predicates(),
            Self::Values(c) => c.active(),
            Self::Tuple(cs) => cs.iter().any(Self::active),
            Self::Skip => false,
        }
    }

    fn validate(&self, path: &str, value: &ParamValue) -> Result<(), String> {
        match (self, value) {
            (Self::Leaf(a, expected), v) if a.has_predicates() => {
                if !number(v).is_some_and(|n| a.accepts(n)) {
                    return Err(format!("{path} = {v:?}: expected {expected}"));
                }
            }
            (Self::Values(check), ParamValue::Sequence(vs)) => {
                for (i, v) in vs.iter().enumerate() {
                    check.validate(&format!("{path}[{i}]"), v)?
                }
            }
            (Self::Values(check), ParamValue::Map(vs)) => {
                for (k, v) in vs {
                    check.validate(&format!("{path}[{k:?}]"), v)?
                }
            }
            (Self::Tuple(cs), ParamValue::Sequence(vs)) if cs.len() == vs.len() => {
                for (i, (c, v)) in cs.iter().zip(vs).enumerate() {
                    c.validate(&format!("{path}[{i}]"), v)?
                }
            }
            _ if self.active() => return Err(format!("{path}: incompatible value {value:?}")),
            _ => {}
        }
        Ok(())
    }
}

fn number(v: &ParamValue) -> Option<f64> {
    if matches!(v,ParamValue::Int(i) if i.unsigned_abs()>1<<53) {
        return None;
    }
    v.as_f64().filter(|v| v.is_finite())
}

pub(crate) fn literal(expr: &Expr) -> Option<ParamValue> {
    match expr {
        Expr::NumberLiteral(n) => match &n.value {
            ruff_python_ast::Number::Int(i) => i.as_i64().map(ParamValue::Int),
            ruff_python_ast::Number::Float(f) => Some(ParamValue::Float(*f)),
            _ => None,
        },
        Expr::UnaryOp(u) if matches!(u.op, UnaryOp::USub | UnaryOp::UAdd) => {
            let v = literal(&u.operand)?;
            if u.op == UnaryOp::UAdd {
                return Some(v);
            }
            match v {
                ParamValue::Int(i) => i.checked_neg().map(ParamValue::Int),
                ParamValue::Float(n) => Some(ParamValue::Float(-n)),
                _ => None,
            }
        }
        Expr::List(l) => l
            .elts
            .iter()
            .map(literal)
            .collect::<Option<_>>()
            .map(ParamValue::Sequence),
        Expr::Tuple(t) => t
            .elts
            .iter()
            .map(literal)
            .collect::<Option<_>>()
            .map(ParamValue::Sequence),
        Expr::Dict(d) => d
            .items
            .iter()
            .map(|pair| {
                Some((
                    string(pair.key.as_ref()?)?.to_owned(),
                    literal(&pair.value)?,
                ))
            })
            .collect::<Option<_>>()
            .map(ParamValue::Map),
        Expr::BooleanLiteral(b) => Some(ParamValue::Bool(b.value)),
        Expr::NoneLiteral(_) => Some(ParamValue::None),
        Expr::StringLiteral(s) => Some(ParamValue::Str(s.value.to_str().to_owned())),
        _ => None,
    }
}

#[derive(Debug)]
struct Formula {
    target: String,
    expression: Expression,
    integer: bool,
}

/// Compiled predicates and ordered, overridable defaults for one signature.
#[derive(Debug, Default)]
pub struct Contract {
    defaults: Params,
    checks: BTreeMap<String, Check>,
    formulas: Vec<Formula>,
    labels: BTreeMap<String, String>,
    has_pi: bool,
}

impl Contract {
    /// Parse literal metadata and expressions; dynamic Python defaults remain unknown.
    pub fn compile(params: &[Param]) -> Result<Self, String> {
        let mut result = Self::default();
        let mut pending = BTreeMap::new();
        let mut units = BTreeMap::new();
        let mut non_numeric = BTreeSet::new();
        for p in params.iter().filter(|p| !p.variadic) {
            let key = &p.name;
            let mut integer = false;
            let mut label = Vec::new();
            if let Some(parsed) = p
                .annotation
                .as_deref()
                .and_then(|s| parse_expression(s).ok())
            {
                let mut base = parsed.expr();
                let check = Check::parse(base, vec![]).map_err(|e| format!("{key}: {e}"))?;
                while let Expr::Subscript(sub) = base {
                    if name(&sub.value) != "Annotated" {
                        break;
                    }
                    let Expr::Tuple(args) = sub.slice.as_ref() else {
                        break;
                    };
                    let Some(arg) = args.elts.first() else { break };
                    base = arg;
                }
                integer = name(base) == "int";
                if matches!(name(base), "str" | "bool") || matches!(base, Expr::Subscript(_)) {
                    non_numeric.insert(key.clone());
                }
                if let Check::Leaf(a, text) = &check {
                    units.insert(key.clone(), a.unit());
                    label.push(text.clone());
                }
                if check.active() {
                    result.checks.insert(key.clone(), check);
                }
            }
            if let Some(parsed) = p.default.as_deref().and_then(|s| parse_expression(s).ok()) {
                let expr = parsed.expr();
                if let Expr::Call(call) = expr {
                    if matches!(call.func.as_ref(), Expr::Attribute(a) if a.attr.as_str()=="expr" && matches!(name(&a.value),"gf"|"gdsfactory"))
                    {
                        if let ([arg], []) = (
                            call.arguments.args.as_ref(),
                            call.arguments.keywords.as_ref(),
                        ) {
                            if let Some(src) = string(arg) {
                                let expression = src
                                    .parse::<Expression>()
                                    .map_err(|e| format!("{key}: {e}"))?;
                                pending.insert(
                                    key.clone(),
                                    Formula {
                                        target: key.clone(),
                                        expression,
                                        integer,
                                    },
                                );
                                label.push(format!("= {src}"));
                            }
                        }
                    }
                } else if let Some(v) = literal(expr) {
                    result.defaults.set(key, v);
                }
            }
            if !label.is_empty() {
                result.labels.insert(key.clone(), label.join(" "));
            }
        }
        let names: BTreeSet<_> = params
            .iter()
            .filter(|p| !p.variadic)
            .map(|p| p.name.as_str())
            .collect();
        result.has_pi = names.contains("pi");
        while !pending.is_empty() {
            let Some(key) = pending
                .iter()
                .find(|(_, f)| {
                    f.expression
                        .names()
                        .iter()
                        .all(|n| !pending.contains_key(n))
                })
                .map(|(k, _)| k.clone())
            else {
                return Err(format!(
                    "circular expression defaults: {:?}",
                    pending.keys()
                ));
            };
            let formula = pending.remove(&key).unwrap();
            let mut unit = units.get(&key).copied().flatten();
            for n in formula.expression.names() {
                if !names.contains(n.as_str()) && n != "pi" {
                    return Err(format!("{key}: unknown parameter {n}"));
                }
                if non_numeric.contains(n) {
                    return Err(format!("{key}: {n} must be a real scalar"));
                }
                if let Some(&Some(other)) = units.get(n) {
                    if unit.is_some_and(|u| u != other) {
                        return Err(format!("{key}: mixed units in expression"));
                    }
                    unit = Some(other);
                }
            }
            if non_numeric.contains(&key) {
                return Err(format!("{key}: expression target must be int or float"));
            }
            units.insert(key, unit);
            result.formulas.push(formula);
        }
        result.resolve(&Params::new())?;
        Ok(result)
    }

    /// Metadata suitable for a field hint; not a guessed interval.
    pub fn label(&self, key: &str) -> Option<&str> {
        self.labels.get(key).map(String::as_str)
    }
    /// Formula targets, whose concrete schema defaults must not count as overrides.
    pub fn derived(&self) -> impl Iterator<Item = &str> {
        self.formulas.iter().map(|f| f.target.as_str())
    }
    /// A partial call for a typed consumer: keep explicit arguments and
    /// resolved formula targets, but do not inject ordinary Python defaults
    /// (a source string might denote a typed reference in the consumer).
    pub fn effective(&self, provided: &Params) -> Result<Params, String> {
        let resolved = self.resolve(provided)?;
        let mut out = provided.clone();
        for key in self.derived() {
            if let Some(value) = resolved.get(key) {
                out.set(key, value.clone());
            }
        }
        Ok(out)
    }

    /// Whether any field has numerical metadata or an expression.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.checks.is_empty()
    }

    /// Check a sparse argument set with known defaults. Never mutate authored overrides.
    pub fn resolve(&self, provided: &Params) -> Result<Params, String> {
        let mut out = self.defaults.clone();
        for (k, v) in provided.iter() {
            out.set(k, v.clone());
        }
        'formula: for f in &self.formulas {
            let key = &f.target;
            if provided.get(key).is_some() {
                continue;
            }
            let mut args = Vec::new();
            for dep in f.expression.names() {
                if dep == "pi" && !self.has_pi {
                    args.push(std::f64::consts::PI);
                    continue;
                }
                let Some(v) = out.get(dep) else {
                    continue 'formula;
                };
                args.push(
                    number(v)
                        .ok_or_else(|| format!("{key}: {dep} must be a finite, exact scalar"))?,
                );
            }
            let v = f
                .expression
                .evaluate(&args)
                .ok_or_else(|| format!("{key}: invalid arithmetic"))?;
            let value = if f.integer {
                if v.fract() != 0. || v.abs() > 9007199254740992. {
                    return Err(format!("{key}: expected exact integer"));
                }
                ParamValue::Int(v as i64)
            } else {
                ParamValue::Float(v)
            };
            out.set(key, value);
        }
        for (k, check) in &self.checks {
            if let Some(v) = out.get(k) {
                check.validate(k, v)?
            }
        }
        Ok(out)
    }
}
