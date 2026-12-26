//! Adding a new definition to a module: a buildable
//! template for a component (`@gdsfactory.cell`) or a cross-section
//! (`@gdsfactory.xsection`), written in the module's own terms. The names the
//! template needs (`gdsfactory`, a cross-section factory) are used under the names
//! the module already binds, and only what is missing is imported, after the
//! module's last import. Nothing else in the module changes.
//!
//! Text in, text out: no filesystem, so a host application, the web build and the tests
//! share it.
//!

use gdsf_scan::Bindings;

/// What kind of definition to add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A pcell, `@gdsfactory.cell`.
    Component,
    /// A cross-section factory, `@gdsfactory.xsection`.
    CrossSection,
    /// A routing materializer factory, `@gdsfactory.materializer` ().
    ///
    Materializer,
    /// A simulation model, `@gdsfactory.model` ().
    ///
    Model,
}

impl Kind {
    /// The stem of a default name: `component1`, `cross_section1`, `model1`.
    #[must_use]
    pub fn stem(self) -> &'static str {
        match self {
            Kind::Component => "component",
            Kind::CrossSection => "cross_section",
            Kind::Materializer => "materializer",
            Kind::Model => "model",
        }
    }
}

/// Why a definition could not be added.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AuthorError {
    /// The module does not parse; nothing is written into a broken file.
    #[error("{file} does not parse ({message}); fix it first")]
    Syntax { file: String, message: String },
    /// Model templates always author qualified immutable descriptors.
    #[error(
        "unknown native model template {0:?}; choose waveguide, bend, coupler, mmi2x2, \
         splitter, mmi1x2, crossing, attenuator, phase_shifter, grating_coupler, reflector, \
         isolator, circulator, terminator, resistor, capacitor, inductor, transmission_line \
         or touchstone"
    )]
    ModelTemplate(String),
    /// A model was asked for without the runtime module its starter imports.
    #[error("a model definition needs a runtime module; use add_model")]
    NoModelRuntime,
    /// The model runtime is not a dotted Python module path.
    #[error("{0:?} is not a Python module path")]
    BadRuntime(String),
    /// The name is not a Python identifier, or is a keyword.
    #[error("{0:?} is not a valid Python function name")]
    BadName(String),
    /// The function has no `@cell`/`@model` decorator to carry `symbol=`.
    #[error("{function:?} has no @{decorator} decorator in {file}")]
    NoDecorator {
        /// The function's short name.
        function: String,
        /// The decorator looked for (`cell` or `model`).
        decorator: String,
        /// The module's path, for the message.
        file: String,
    },
    /// The name is already bound at the module's top level.
    #[error("{name:?} is already defined or imported in {file}")]
    Taken { name: String, file: String },
}

/// A module with the new definition added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Authored {
    /// The module's new source.
    pub source: String,
    /// The byte range of the new function's name in it, to select.
    pub name_range: std::ops::Range<usize>,
}

/// Python's keywords, which no function may be named.
const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

/// Whether `name` is a Python identifier (ASCII) and not a keyword.
#[must_use]
pub fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first == '_' || first.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
        && !KEYWORDS.contains(&name)
}

/// The module's top-level bindings, or the error that it does not parse.
/// `relative` is the module's root-relative, `/`-separated path.
fn read(source: Option<&str>, relative: &str) -> Result<Bindings, AuthorError> {
    let bindings = gdsf_scan::bindings(relative, source.unwrap_or_default());
    match bindings.syntax_error {
        Some(message) => Err(AuthorError::Syntax {
            file: relative.to_owned(),
            message,
        }),
        None => Ok(bindings),
    }
}

/// The first free default name for `kind` in the module: `component1`,
/// `component2`, …
#[must_use]
pub fn default_name(source: Option<&str>, relative: &str, kind: Kind) -> String {
    let bindings = gdsf_scan::bindings(relative, source.unwrap_or_default());
    (1..)
        .map(|index| format!("{}{index}", kind.stem()))
        .find(|name| !bindings.is_bound(name))
        .unwrap_or_else(|| kind.stem().to_owned())
}

/// Checks that `name` can be added to the module: an identifier, not a
/// keyword, and not bound at its top level.
///
/// # Errors
///
/// [`AuthorError::BadName`], [`AuthorError::Taken`], or
/// [`AuthorError::Syntax`] when the module does not parse.
pub fn check_name(source: Option<&str>, relative: &str, name: &str) -> Result<(), AuthorError> {
    if !is_identifier(name) {
        return Err(AuthorError::BadName(name.to_owned()));
    }
    if read(source, relative)?.is_bound(name) {
        return Err(AuthorError::Taken {
            name: name.to_owned(),
            file: relative.to_owned(),
        });
    }
    Ok(())
}

/// Returns `source` with the `symbol=` keyword of the `decorator` (`"cell"` or
/// `"model"`) on the top-level function `function` set to `value`, adding the
/// keyword — or the call, for a bare `@gdsfactory.cell` — when it is absent. Nothing
/// else in the module changes.
///
/// # Errors
///
/// [`AuthorError::NoDecorator`] when the function or that decorator is absent.
pub fn set_symbol(
    source: &str,
    file: &str,
    function: &str,
    decorator: &str,
    value: &str,
) -> Result<String, AuthorError> {
    let Some(arg) = gdsf_scan::symbol_arg(source, function, decorator) else {
        return Err(AuthorError::NoDecorator {
            function: function.to_owned(),
            decorator: decorator.to_owned(),
            file: file.to_owned(),
        });
    };
    let literal = format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""));
    let mut out = source.to_owned();
    match arg {
        gdsf_scan::SymbolArg::Literal { start, end } => out.replace_range(start..end, &literal),
        gdsf_scan::SymbolArg::Missing { before } => {
            let comma = !out[..before].trim_end().ends_with('(')
                && !out[..before].trim_end().ends_with(',');
            let insert = if comma {
                format!(", symbol={literal}")
            } else {
                format!("symbol={literal}")
            };
            out.insert_str(before, &insert);
        }
        gdsf_scan::SymbolArg::NoCall { after } => {
            out.insert_str(after, &format!("(symbol={literal})"));
        }
    }
    Ok(out)
}

/// Adds a `kind` definition named `name` to the module at `relative` (its
/// root-relative, `/`-separated path), whose source is `source` (`None` for a
/// new module). A model needs a runtime module, so it goes through
/// [`add_model`] instead.
///
/// # Errors
///
/// As [`check_name`]; [`AuthorError::NoModelRuntime`] for [`Kind::Model`].
pub fn add_definition(
    source: Option<&str>,
    relative: &str,
    kind: Kind,
    name: &str,
    engine: Option<&str>,
) -> Result<Authored, AuthorError> {
    if kind == Kind::Model {
        return Err(AuthorError::NoModelRuntime);
    }
    add(source, relative, kind, name, engine, None)
}

/// The native model templates, each with its starter's own port names in
/// channel order: a common SAX model catalog on native
/// Circulox laws. `touchstone` reads its ports from the data file, so it
/// names none.
const MODEL_TEMPLATES: [(&str, &[&str]); 19] = [
    ("waveguide", &["o1", "o2"]),
    ("bend", &["o1", "o2"]),
    ("coupler", &["o1", "o2", "o4", "o3"]),
    ("mmi2x2", &["o1", "o2", "o4", "o3"]),
    ("splitter", &["o1", "o2", "o3"]),
    ("mmi1x2", &["o1", "o2", "o3"]),
    ("crossing", &["o1", "o2", "o3", "o4"]),
    ("attenuator", &["o1", "o2"]),
    ("phase_shifter", &["o1", "o2"]),
    ("grating_coupler", &["o1", "o2"]),
    ("reflector", &["o1", "o2"]),
    ("isolator", &["o1", "o2"]),
    ("circulator", &["o1", "o2", "o3"]),
    ("terminator", &["o1"]),
    ("resistor", &["p1", "p2"]),
    ("capacitor", &["p1", "p2"]),
    ("inductor", &["p1", "p2"]),
    ("transmission_line", &["p1", "p2"]),
    ("touchstone", &[]),
];

/// The native model template names, in the order a picker lists them.
pub fn model_templates() -> impl Iterator<Item = &'static str> {
    MODEL_TEMPLATES.iter().map(|(name, _)| *name)
}

/// How many ports `template`'s starter orders, or `None` for an unknown
/// template; `touchstone` has none.
#[must_use]
pub fn model_template_ports(template: &str) -> Option<usize> {
    MODEL_TEMPLATES
        .iter()
        .find(|(name, _)| *name == template)
        .map(|(_, ports)| ports.len())
}

/// The cell a new model is linked to: its qualified name,
/// written as `cells=["<cell>"]`, and the cell's port names in the template's
/// channel order, which replace the starter's own when their count matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelLink<'a> {
    /// The linked pcell's qualified name.
    pub cell: &'a str,
    /// The cell's port names, in channel order, or `None` to keep the starter's.
    pub ports: Option<&'a [&'a str]>,
}

/// Adds a native `template` model named `name` (`waveguide` when `None`) to
/// the module at `relative`. The starter imports its descriptor classes,
/// `NativeOpticalModel` and `NativeElectricalModel`, from `runtime`: the
/// dotted Python module of the simulation runtime the host provides. With a
/// `link`, the starter carries `cells=[…]` on its decorator and, when known,
/// the cell's port names; a linked electrical starter declares no `ports=`, the
/// cell supplies them.
///
/// # Errors
///
/// As [`check_name`]; [`AuthorError::ModelTemplate`] for an unknown template,
/// [`AuthorError::BadRuntime`] when `runtime` is not a dotted module path.
pub fn add_model(
    source: Option<&str>,
    relative: &str,
    name: &str,
    template: Option<&str>,
    runtime: &str,
    link: Option<&ModelLink<'_>>,
) -> Result<Authored, AuthorError> {
    if runtime.is_empty() || !runtime.split('.').all(is_identifier) {
        return Err(AuthorError::BadRuntime(runtime.to_owned()));
    }
    add(
        source,
        relative,
        Kind::Model,
        name,
        Some(template.unwrap_or("waveguide")),
        Some(ModelSpec { runtime, link }),
    )
}

/// What a model definition needs beyond its template name.
#[derive(Clone, Copy)]
struct ModelSpec<'a> {
    /// The dotted runtime module the descriptor classes come from.
    runtime: &'a str,
    /// The cell the model is linked to, if any.
    link: Option<&'a ModelLink<'a>>,
}

/// [`add_definition`], with what a model needs.
fn add(
    source: Option<&str>,
    relative: &str,
    kind: Kind,
    name: &str,
    engine: Option<&str>,
    model: Option<ModelSpec<'_>>,
) -> Result<Authored, AuthorError> {
    check_name(source, relative, name)?;
    if kind == Kind::Model && engine.is_some_and(|t| model_template_ports(t).is_none()) {
        return Err(AuthorError::ModelTemplate(engine.unwrap().to_owned()));
    }
    let bindings = read(source, relative)?;
    let mut imports = Imports {
        bindings: &bindings,
        reserved: vec![name.to_owned()],
        lines: Vec::new(),
    };
    let gdsf = imports.module("gdsfactory");
    let template = match kind {
        Kind::CrossSection => cross_section_template(&gdsf, name),
        Kind::Materializer => materializer_template(&gdsf, name, engine.unwrap_or("polygons")),
        Kind::Model => {
            let model = model.ok_or(AuthorError::NoModelRuntime)?;
            model_template(
                &gdsf,
                engine.unwrap_or("waveguide"),
                name,
                model.runtime,
                model.link,
            )
        }
        Kind::Component => component_template(&gdsf, name),
    };
    let lines = imports.lines;
    let mut text = source.unwrap_or_default().to_owned();
    if !lines.is_empty() {
        insert_imports(&mut text, &bindings, &lines);
    }
    let body = text.trim_end();
    let start = if body.is_empty() { 0 } else { body.len() + 3 };
    let source = if body.is_empty() {
        format!("{template}\n")
    } else {
        format!("{body}\n\n\n{template}\n")
    };
    let def = source[start..]
        .find(&format!("def {name}("))
        .map_or(start, |at| start + at + 4);
    Ok(Authored {
        source,
        name_range: def..def + name.len(),
    })
}

/// The imports a template needs, resolved against the module's bindings.
struct Imports<'a> {
    bindings: &'a Bindings,
    /// Names the new code binds or adds, which an import may not take.
    reserved: Vec<String>,
    /// The import statements to add, in order.
    lines: Vec<String>,
}

impl Imports<'_> {
    /// Whether `name` is free: neither bound by the module nor reserved.
    fn free(&self, name: &str) -> bool {
        !self.bindings.is_bound(name) && !self.reserved.iter().any(|taken| taken == name)
    }

    /// A free name from `base`: itself, else `base_<suffix>`, else numbered.
    fn free_name(&self, base: &str, suffix: &str) -> String {
        if self.free(base) {
            return base.to_owned();
        }
        let suffixed = format!("{base}_{suffix}");
        if self.free(&suffixed) {
            return suffixed;
        }
        (2..)
            .map(|index| format!("{suffixed}{index}"))
            .find(|candidate| self.free(candidate))
            .unwrap_or(suffixed)
    }

    /// The expression naming `module`: its existing reference, else a new
    /// `import module` (under a free alias if its name is taken).
    fn module(&mut self, module: &str) -> String {
        if let Some(reference) = self.bindings.module_reference(module) {
            return reference;
        }
        // The short alias the templates read best under, when it is free.
        let alias = if module == "gdsfactory" && self.free("gf") {
            "gf".to_owned()
        } else {
            self.free_name(module, "module")
        };
        self.lines.push(if alias == module {
            format!("import {module}")
        } else {
            format!("import {module} as {alias}")
        });
        self.reserved.push(alias.clone());
        alias
    }
}

/// A Python string literal for `text`.
fn py_string(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Native descriptor templates: numerical laws and interpolation belong to
/// Circulox. A `link` adds `cells=[…]` and renames the ports when it names as
/// many as the starter has.
fn model_template(
    gdsf: &str,
    template: &str,
    name: &str,
    runtime: &str,
    link: Option<&ModelLink<'_>>,
) -> String {
    model_body(gdsf, template, name, link).replace("$runtime", runtime)
}

/// [`model_template`]'s text, with `$runtime` standing for the runtime module.
fn model_body(gdsf: &str, template: &str, name: &str, link: Option<&ModelLink<'_>>) -> String {
    let cells = link.map_or_else(String::new, |link| {
        format!(", cells=[{}]", py_string(link.cell))
    });
    let defaults = MODEL_TEMPLATES
        .iter()
        .find(|(known, _)| *known == template)
        .map_or(&[][..], |(_, ports)| *ports);
    let names = link
        .and_then(|link| link.ports)
        .filter(|names| names.len() == defaults.len())
        .unwrap_or(defaults);
    let ports = format!(
        "[{}]",
        names
            .iter()
            .map(|port| py_string(port))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let decorator = format!("@{gdsf}.model(engine=\"circulox\"{cells}");
    // `$ports` stands for the channel list in the Python bodies below, so
    // their braces need no escaping.
    let native = |signature: &str, doc: &str, body: &str| {
        format!(
            "{decorator})\ndef {name}({signature}**layout):\n    \"\"\"{doc}\"\"\"\n{}",
            body.replace("$ports", &ports)
        )
    };
    let compiled = |signature: &str, doc: &str, model: &str, parameters: &str| {
        native(
            signature,
            doc,
            &format!(
                "    from $runtime import NativeOpticalModel\n    return NativeOpticalModel.compiled(\"std.{model}\", $ports, {{{parameters}}})"
            ),
        )
    };
    let constant = |signature: &str, doc: &str, setup: &str, matrix: &str| {
        native(
            signature,
            doc,
            &format!(
                "    from $runtime import NativeOpticalModel\n{setup}    o = [0.0, 0.0]\n    return NativeOpticalModel($ports, {{\"kind\": \"constant\", \"matrix\": {matrix}}})"
            ),
        )
    };
    let electrical = |signature: &str, doc: &str, call: &str| {
        let declared = if link.is_some() {
            String::new()
        } else {
            ", ports={\"p1\": (0, 0, 180), \"p2\": (0, 0, 0)}".to_owned()
        };
        format!(
            "{decorator}{declared})\ndef {name}({signature}**layout):\n    \"\"\"{doc}\"\"\"\n    from $runtime import NativeElectricalModel\n    return NativeElectricalModel.{}",
            call.replace("$ports", &ports)
        )
    };
    let waveguide = |signature: &str, doc: &str, length: &str| {
        let math = if length.contains("math.") {
            "    import math\n"
        } else {
            ""
        };
        native(
            signature,
            doc,
            &format!(
                "{math}    from $runtime import NativeOpticalModel\n    return NativeOpticalModel($ports, {{\n        \"kind\": \"analytic_waveguide\", \"phase\": \"positive\",\n        \"index\": {{\"kind\": \"constant\", \"effective_index\": neff}},\n        \"length_m\": {length}, \"loss_db_per_m\": loss_dB_cm * 100.0,\n    }}, wavelength_m=1.55e-6)"
            ),
        )
    };
    match template {
        "resistor" => electrical(
            "R=1e3, ",
            "A resistor with ordered terminals and resistance in ohms.",
            "resistor($ports, resistance_ohm=R)",
        ),
        "capacitor" => electrical(
            "C=1e-12, ",
            "A capacitor with ordered terminals and capacitance in farads.",
            "capacitor($ports, capacitance_f=C)",
        ),
        "inductor" => electrical(
            "L=1e-9, ",
            "An inductor with ordered terminals and inductance in henries.",
            "inductor($ports, inductance_h=L)",
        ),
        "transmission_line" => electrical(
            "delay=1e-12, Z0=50.0, attenuation=1.0, ",
            "A lossy line such as a coplanar waveguide or microstrip: delay in seconds, \
             impedance in ohms, amplitude attenuation 0..1.",
            "transmission_line($ports, delay_s=delay, impedance_ohm=Z0, attenuation=attenuation)",
        ),
        "touchstone" => format!(
            "{decorator})\ndef {name}(**layout):\n    \"\"\"Immutable optical data from `{name}.s2p`.\"\"\"\n    from pathlib import Path\n    from $runtime import NativeOpticalModel\n    return NativeOpticalModel.touchstone(str(Path(__file__).with_name(\"{name}.s2p\")))"
        ),
        "coupler" => compiled(
            "coupling=0.5, ",
            "A 2x2 coupler: inputs p0, p1; p2 is p0's through port; power coupling 0..1.",
            "coupler",
            "\"coupling\": coupling",
        ),
        "splitter" => compiled(
            "coupling=0.5, ",
            "A 1x2 splitter: input p0 to outputs p1, p2; power split 0..1.",
            "splitter",
            "\"coupling\": coupling",
        ),
        "attenuator" => compiled(
            "loss_dB=3.0, ",
            "A lossy 2-port, such as an edge coupler: insertion loss in dB.",
            "attenuator",
            "\"loss_dB\": loss_dB",
        ),
        "phase_shifter" => compiled(
            "phase_rad=0.0, ",
            "A lossless 2-port adding `phase_rad` radians.",
            "phase_shifter",
            "\"phase_rad\": phase_rad",
        ),
        "terminator" => compiled("", "A matched, absorbing 1-port.", "terminator", ""),
        "bend" => waveguide(
            "radius=10.0, angle=90.0, neff=2.4, loss_dB_cm=0.0, ",
            "A circular bend: radius in micrometres, angle in degrees, loss in dB/cm.",
            "radius * math.radians(angle) * 1e-6",
        ),
        "crossing" => constant(
            "loss_dB=0.0, ",
            "A waveguide crossing, ports counter-clockwise from west: p0 to p2 and p1 to p3, \
             insertion loss in dB.",
            "    t = [10 ** (-loss_dB / 20), 0.0]\n",
            "[[o, o, t, o], [o, o, o, t], [t, o, o, o], [o, t, o, o]]",
        ),
        "reflector" => constant(
            "reflection=0.5, loss_dB=0.0, ",
            "A partial mirror: power reflection 0..1 on both sides, excess loss in dB; \
             reflection=1 is a mirror.",
            "    a = 10 ** (-loss_dB / 20)\n    r, t = [a * reflection**0.5, 0.0], [a * (1 - reflection) ** 0.5, 0.0]\n",
            "[[r, t], [t, r]]",
        ),
        "isolator" => constant(
            "insertion_loss_dB=0.0, isolation_dB=40.0, ",
            "An isolator: p0 to p1 passes with the insertion loss, p1 to p0 is blocked by the \
             isolation, both in dB.",
            "    f = [10 ** (-insertion_loss_dB / 20), 0.0]\n    b = [10 ** (-isolation_dB / 20), 0.0]\n",
            "[[o, b], [f, o]]",
        ),
        "circulator" => constant(
            "insertion_loss_dB=0.0, isolation_dB=40.0, ",
            "A circulator: p0 to p1 to p2 to p0 pass with the insertion loss, the reverse \
             paths are blocked by the isolation, both in dB.",
            "    f = [10 ** (-insertion_loss_dB / 20), 0.0]\n    b = [10 ** (-isolation_dB / 20), 0.0]\n",
            "[[o, b, f], [f, o, b], [b, f, o]]",
        ),
        "grating_coupler" => native(
            "wl0=1.55, loss_dB=3.0, bandwidth=0.04, reflection=0.0, reflection_fiber=0.0, ",
            "A grating coupler, waveguide p0 to fiber p1: a Gaussian passband `bandwidth` \
             micrometres wide (3 dB) around `wl0`, peak insertion loss in dB, amplitude \
             reflections on the waveguide and fiber sides.",
            "    import math\n    from $runtime import NativeOpticalModel\n    sigma = bandwidth / (2 * math.sqrt(2 * math.log(2)))\n    wavelengths = [wl0 + bandwidth * (2 - i / 25) for i in range(101)]\n\n    def matrix(wl):\n        t = 10 ** (-loss_dB / 20) * math.exp(-((wl - wl0) ** 2) / (4 * sigma**2))\n        return [[[reflection, 0.0], [t, 0.0]], [[t, 0.0], [reflection_fiber, 0.0]]]\n\n    return NativeOpticalModel($ports, {\n        \"kind\": \"table\", \"outside\": \"clamp\",\n        \"frequency_hz\": [299792458e6 / wl for wl in wavelengths],\n        \"matrices\": [matrix(wl) for wl in wavelengths],\n    })",
        ),
        "mmi1x2" => native(
            "wl0=1.55, fwhm=0.2, loss_dB=0.3, ",
            "A 1x2 MMI, input p0 to outputs p1, p2: an even split with a Gaussian passband \
             `fwhm` micrometres wide around `wl0`, peak insertion loss in dB.",
            &format!(
                "{MMI_PASSBAND}\n    def matrix(f):\n        a = [amplitude(f, f0) / math.sqrt(2), 0.0]\n        o = [0.0, 0.0]\n        return [[o, a, a], [a, o, o], [a, o, o]]\n{MMI_TABLE}"
            ),
        ),
        "mmi2x2" => native(
            "wl0=1.55, fwhm=0.2, loss_dB=0.3, shift=0.0, coupling=0.5, ",
            "A 2x2 MMI, inputs p0, p1; p2 is p0's through port: power coupling 0..1, a \
             Gaussian passband `fwhm` micrometres wide around `wl0` (the cross path's \
             shifted by `shift`), peak insertion loss in dB.",
            &format!(
                "{MMI_PASSBAND}\n    fx = c / (wl0 + shift)\n\n    def matrix(f):\n        bar = [amplitude(f, f0) * math.sqrt(1 - coupling), 0.0]\n        cross = [0.0, amplitude(f, fx) * math.sqrt(coupling)]\n        o = [0.0, 0.0]\n        return [[o, o, bar, cross], [o, o, cross, bar], [bar, cross, o, o], [cross, bar, o, o]]\n{MMI_TABLE}"
            ),
        ),
        _ => waveguide(
            "length=10.0, neff=2.4, loss_dB_cm=0.0, ",
            "A straight: length in micrometres, loss in dB/cm.",
            "length * 1e-6",
        ),
    }
}

/// An MMI's Gaussian passband in frequency: `c` in micrometres per second,
/// `f0` the centre, `amplitude(f, centre)` the peak-normalized field.
const MMI_PASSBAND: &str = "    import math\n    from $runtime import NativeOpticalModel\n    c = 299792458e6\n    f0, f1, f2 = c / wl0, c / (wl0 + fwhm / 2), c / (wl0 - fwhm / 2)\n    sigma = (f2 - f1) / (2 * math.sqrt(2 * math.log(2)))\n\n    def amplitude(f, centre):\n        return 10 ** (-abs(loss_dB) / 20) * math.exp(-((f - centre) ** 2) / (2 * sigma**2))\n";

/// An MMI's table: 101 frequencies two passband widths either side of `f0`.
const MMI_TABLE: &str = "\n    frequencies = [f0 + (f2 - f1) * (i / 25 - 2) for i in range(101)]\n    return NativeOpticalModel($ports, {\n        \"kind\": \"table\", \"outside\": \"clamp\",\n        \"frequency_hz\": frequencies,\n        \"matrices\": [matrix(f) for f in frequencies],\n    })";

/// A placed straight on the builtin `strip` cross-section (
/// point 4): a parameter and a placed component to start from.
///
fn component_template(gdsf: &str, name: &str) -> String {
    format!(
        "@{gdsf}.cell\n\
         def {name}(length=10.0, cross_section=\"strip\"):\n    \
             \"\"\"A straight `length` long: a starting point to edit.\"\"\"\n    \
             c = {gdsf}.Component(\"{name}\")\n    \
             c << {gdsf}.get_component(\"straight\", length=length, cross_section=cross_section)\n    \
             return c"
    )
}

/// One band on `(1, 0)`, `width` wide.
fn cross_section_template(gdsf: &str, name: &str) -> String {
    format!(
        "@{gdsf}.xsection\n\
         def {name}(width=0.5):\n    \
             \"\"\"A single-layer core `width` wide: a starting point to edit.\"\"\"\n    \
             return {gdsf}.CrossSection(\"{name}\", [((1, 0), -width / 2, width / 2)])"
    )
}

/// A materializer template: `polygons` sweeps the route's own profile, or
/// `bends_and_straights` places a straight and a bend ().
///
fn materializer_template(gdsf: &str, name: &str, template: &str) -> String {
    match template {
        "bends_and_straights" => format!(
            "@{gdsf}.materializer(domain=\"optical\", bend={gdsf}.expr(\"radius\"))\n\
             def {name}(c, spines, radius=10.0):\n    \
                 \"\"\"Place floorplan bends and straights: a starting point to edit.\"\"\"\n    \
                 leftover = []\n    \
                 for spine in spines:\n        \
                     bend = {gdsf}.components.bend_euler(radius=radius)\n        \
                     runs = {gdsf}.materialize.place_bends_at_corners(c, spine, bend)\n        \
                     leftover.extend(\n            \
                         {gdsf}.materialize.place_straights(c, runs, {gdsf}.components.straight)\n        \
                     )\n    \
                 return leftover"
        ),
        _ => format!(
            "@{gdsf}.materializer\n\
             def {name}(c, spines, width=0.5):\n    \
                 \"\"\"Sweep a `width`-wide polygon: a catch-all starting point to edit.\"\"\"\n    \
                 return {gdsf}.materialize.place_extrude(c, spines)"
        ),
    }
}

/// Inserts `lines` (import statements) after the module's last top-level
/// import; with none, after its docstring; else at the top, each time
/// keeping a blank line before the code that follows.
fn insert_imports(text: &mut String, bindings: &Bindings, lines: &[String]) {
    let block = lines.join("\n");
    let line_after = |text: &str, offset: usize| {
        text[offset.min(text.len())..]
            .find('\n')
            .map_or(text.len(), |newline| offset + newline + 1)
    };
    if let Some(end) = bindings.last_import_end {
        let at = line_after(text, end);
        if at == text.len() && !text.ends_with('\n') {
            text.push('\n');
        }
        let at = at.min(text.len());
        text.insert_str(at, &format!("{block}\n"));
    } else if let Some(end) = bindings.docstring_end {
        let at = line_after(text, end);
        if at == text.len() && !text.ends_with('\n') {
            text.push('\n');
        }
        let at = at.min(text.len());
        let rest_blank = text[at..].starts_with('\n') || text[at..].trim().is_empty();
        let tail = if rest_blank { "" } else { "\n" };
        text.insert_str(at, &format!("\n{block}\n{tail}"));
    } else {
        let rest_blank = text.starts_with('\n') || text.trim().is_empty();
        let tail = if rest_blank { "" } else { "\n" };
        text.insert_str(0, &format!("{block}\n{tail}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_module_imports_what_its_template_needs() {
        let authored = add_definition(None, "demo/ring.py", Kind::Component, "ring", None).unwrap();
        assert_eq!(
            authored.source,
            "import gdsfactory as gf\n\n\n@gf.cell\ndef ring(length=10.0, \
             cross_section=\"strip\"):\n    \"\"\"A straight `length` long: a starting point to \
             edit.\"\"\"\n    c = gf.Component(\"ring\")\n    c << \
             gf.get_component(\"straight\", length=length, cross_section=cross_section)\n    \
             return c\n"
        );
        assert_eq!(&authored.source[authored.name_range], "ring");
    }

    #[test]
    fn existing_imports_are_reused_under_their_aliases() {
        let source = "\"\"\"Bends.\"\"\"\n\nimport gdsfactory as gf\nfrom demo import xsections as x\n\n\n@gf.cell\ndef bend():\n    pass\n";
        let authored =
            add_definition(Some(source), "demo/bends.py", Kind::Component, "arc", None).unwrap();
        // Nothing imported: `gf` is already the module's binding.
        assert!(authored.source.starts_with(source.trim_end()));
        assert!(authored
            .source
            .contains("@gf.cell\ndef arc(length=10.0, cross_section=\"strip\"):"));
        assert!(authored.source.contains("c = gf.Component(\"arc\")"));
        assert_eq!(authored.source.matches("import").count(), 2);
    }

    #[test]
    fn a_materializer_template_is_a_catch_all_sweep() {
        let authored =
            add_definition(None, "demo/routing.py", Kind::Materializer, "m1", None).unwrap();
        assert!(authored.source.starts_with("import gdsfactory as gf\n"));
        assert!(authored
            .source
            .contains("@gf.materializer\ndef m1(c, spines, width=0.5):"));
        assert!(authored
            .source
            .contains("gf.materialize.place_extrude(c, spines)"));
        assert!(!authored.name_range.is_empty());
    }

    #[test]
    fn a_bends_materializer_template_places_a_straight_and_a_bend() {
        let authored = add_definition(
            None,
            "demo/routing.py",
            Kind::Materializer,
            "b1",
            Some("bends_and_straights"),
        )
        .unwrap();
        assert!(authored.source.contains("bend=gf.expr(\"radius\")"));
        assert!(authored.source.contains("def b1(c, spines, radius=10.0):"));
        assert!(authored
            .source
            .contains("gf.components.bend_euler(radius=radius)"));
        assert!(authored
            .source
            .contains("gf.materialize.place_straights(c, runs, gf.components.straight)"));
    }

    #[test]
    fn missing_imports_go_after_the_last_import() {
        // A module without gdsfactory gets it right after its last import,
        // under the short alias.
        let source = "\"\"\"Doc.\"\"\"\n\nimport math\n\nX = 1\n";
        let authored =
            add_definition(Some(source), "demo/w.py", Kind::CrossSection, "core", None).unwrap();
        assert!(authored.source.starts_with(
            "\"\"\"Doc.\"\"\"\n\nimport math\nimport gdsfactory as gf\n\nX = 1\n\n\n@gf.xsection\ndef core("
        ));
    }

    #[test]
    fn imports_follow_a_docstring_or_go_on_top() {
        let authored = add_definition(
            Some("\"\"\"Doc.\"\"\"\nX = 1\n"),
            "demo/w.py",
            Kind::CrossSection,
            "core",
            None,
        )
        .unwrap();
        assert!(authored
            .source
            .starts_with("\"\"\"Doc.\"\"\"\n\nimport gdsfactory as gf\n\nX = 1\n\n\n@gf.xsection"));
        let authored = add_definition(
            Some("X = 1\n"),
            "demo/w.py",
            Kind::CrossSection,
            "core",
            None,
        )
        .unwrap();
        assert!(authored
            .source
            .starts_with("import gdsfactory as gf\n\nX = 1\n\n\n@gf.xsection"));
    }

    #[test]
    fn a_bound_gdsfactory_is_imported_under_a_free_alias() {
        // `gdsfactory` names something else here, so the alias is taken too:
        // the plain name is bound, `gf` is not.
        let authored = add_definition(
            Some("gdsfactory = 1\n"),
            "demo/w.py",
            Kind::CrossSection,
            "core",
            None,
        )
        .unwrap();
        assert!(authored.source.starts_with("import gdsfactory as gf\n"));
        assert!(authored.source.contains("@gf.xsection"));
        // Both taken: the aliased module name, then the numbered one.
        let authored = add_definition(
            Some("gdsfactory = 1\ngf = 2\n"),
            "demo/w.py",
            Kind::CrossSection,
            "core",
            None,
        )
        .unwrap();
        assert!(authored
            .source
            .starts_with("import gdsfactory as gdsfactory_module\n"));
        assert!(authored.source.contains("@gdsfactory_module.xsection"));
    }

    #[test]
    fn names_are_checked_and_defaults_are_free() {
        let source = "import gdsfactory as gf\ndef component1():\n    pass\n";
        assert_eq!(
            default_name(Some(source), "demo/m.py", Kind::Component),
            "component2"
        );
        assert_eq!(
            default_name(None, "demo/m.py", Kind::CrossSection),
            "cross_section1"
        );
        assert!(matches!(
            check_name(Some(source), "demo/m.py", "component1"),
            Err(AuthorError::Taken { .. })
        ));
        assert!(matches!(
            check_name(Some(source), "demo/m.py", "class"),
            Err(AuthorError::BadName(_))
        ));
        assert!(matches!(
            check_name(Some(source), "demo/m.py", "2x"),
            Err(AuthorError::BadName(_))
        ));
        assert!(matches!(
            add_definition(Some("def f(:\n"), "demo/m.py", Kind::Component, "c", None),
            Err(AuthorError::Syntax { .. })
        ));
    }

    /// A host's model runtime module, as the model tests supply it.
    const RUNTIME: &str = "host.models";

    #[test]
    fn a_model_needs_a_runtime_module() {
        assert_eq!(
            add_definition(None, "models.py", Kind::Model, "part", None),
            Err(AuthorError::NoModelRuntime)
        );
        for bad in ["", "host..models", "host-models", "import"] {
            assert_eq!(
                add_model(None, "models.py", "part", None, bad, None),
                Err(AuthorError::BadRuntime(bad.to_owned()))
            );
        }
        let authored = add_model(None, "models.py", "part", None, "sim", None).unwrap();
        assert!(authored
            .source
            .contains("from sim import NativeOpticalModel"));
        assert!(authored.source.contains("\"analytic_waveguide\""));
    }

    #[test]
    fn unknown_model_templates_do_not_silently_author_another_law() {
        assert!(matches!(
            add_model(None, "models.py", "part", Some("sox"), RUNTIME, None),
            Err(AuthorError::ModelTemplate(_))
        ));
    }

    #[test]
    fn native_model_templates_produce_descriptors() {
        for (kind, expected) in [
            ("waveguide", "analytic_waveguide"),
            (
                "coupler",
                "compiled(\"std.coupler\", [\"o1\", \"o2\", \"o4\", \"o3\"]",
            ),
            (
                "splitter",
                "compiled(\"std.splitter\", [\"o1\", \"o2\", \"o3\"]",
            ),
            (
                "attenuator",
                "compiled(\"std.attenuator\", [\"o1\", \"o2\"]",
            ),
            ("phase_shifter", "{\"phase_rad\": phase_rad}"),
            ("terminator", "compiled(\"std.terminator\", [\"o1\"], {})"),
            ("bend", "math.radians(angle)"),
            ("mmi2x2", "\"kind\": \"table\""),
            (
                "mmi1x2",
                "NativeOpticalModel([\"o1\", \"o2\", \"o3\"], {\n        \"kind\": \"table\"",
            ),
            ("crossing", "\"kind\": \"constant\""),
            ("grating_coupler", "4 * sigma**2"),
            ("reflector", "[[r, t], [t, r]]"),
            ("isolator", "[[o, b], [f, o]]"),
            ("circulator", "[[o, b, f], [f, o, b], [b, f, o]]"),
            ("resistor", "NativeElectricalModel.resistor"),
            (
                "capacitor",
                "NativeElectricalModel.capacitor([\"p1\", \"p2\"], capacitance_f=C)",
            ),
            (
                "inductor",
                "NativeElectricalModel.inductor([\"p1\", \"p2\"], inductance_h=L)",
            ),
            (
                "transmission_line",
                "NativeElectricalModel.transmission_line(",
            ),
            ("touchstone", "NativeOpticalModel.touchstone"),
        ] {
            let authored =
                add_model(None, "demo/models.py", "sample", Some(kind), RUNTIME, None).unwrap();
            assert!(authored.source.contains("@gf.model(engine=\"circulox\""));
            assert!(authored.source.contains(expected));
            assert!(!authored.source.contains("import sax"));
            assert!(authored.source.contains("from host.models import Native"));
        }
    }

    #[test]
    fn a_linked_model_names_its_cell_and_ports() {
        let link = ModelLink {
            cell: "demo.heater.heater",
            ports: Some(&["e1", "e2"]),
        };
        let electrical = add_model(
            None,
            "demo/models.py",
            "heater_model",
            Some("resistor"),
            RUNTIME,
            Some(&link),
        )
        .unwrap();
        assert!(electrical
            .source
            .contains("@gf.model(engine=\"circulox\", cells=[\"demo.heater.heater\"])"));
        assert!(electrical
            .source
            .contains("NativeElectricalModel.resistor([\"e1\", \"e2\"]"));
        assert!(!electrical.source.contains("ports={"));
        assert_eq!(&electrical.source[electrical.name_range], "heater_model");

        let unknown = ModelLink {
            cell: "demo.ring.ring",
            ports: None,
        };
        let optical = add_model(
            None,
            "demo/models.py",
            "ring_model",
            Some("waveguide"),
            RUNTIME,
            Some(&unknown),
        )
        .unwrap();
        assert!(optical.source.contains("cells=[\"demo.ring.ring\"]"));
        assert!(optical
            .source
            .contains("NativeOpticalModel([\"o1\", \"o2\"]"));
        assert_eq!(
            add_model(
                None,
                "demo/models.py",
                "m",
                Some("sox"),
                RUNTIME,
                Some(&unknown)
            ),
            Err(AuthorError::ModelTemplate("sox".to_owned()))
        );
    }

    #[test]
    fn a_linked_model_takes_the_cells_ports_only_when_the_count_fits() {
        let mmi = ModelLink {
            cell: "demo.mmi.mmi2x2",
            ports: Some(&["a", "b", "d", "c"]),
        };
        let coupler = add_model(
            None,
            "demo/models.py",
            "mmi_model",
            Some("coupler"),
            RUNTIME,
            Some(&mmi),
        )
        .unwrap();
        assert!(coupler.source.contains(
            "compiled(\"std.coupler\", [\"a\", \"b\", \"d\", \"c\"], {\"coupling\": coupling})"
        ));
        let table = add_model(
            None,
            "demo/models.py",
            "mmi_model",
            Some("mmi2x2"),
            RUNTIME,
            Some(&mmi),
        )
        .unwrap();
        assert!(table
            .source
            .contains("NativeOpticalModel([\"a\", \"b\", \"d\", \"c\"], {"));
        let misfit = add_model(
            None,
            "demo/models.py",
            "mmi_model",
            Some("splitter"),
            RUNTIME,
            Some(&mmi),
        )
        .unwrap();
        assert!(misfit
            .source
            .contains("compiled(\"std.splitter\", [\"o1\", \"o2\", \"o3\"]"));
    }

    #[test]
    fn every_template_is_known_and_counts_its_ports() {
        let names: Vec<_> = model_templates().collect();
        assert_eq!(names.first(), Some(&"waveguide"));
        assert!(names
            .iter()
            .all(|name| model_template_ports(name).is_some()));
        assert_eq!(model_template_ports("coupler"), Some(4));
        assert_eq!(model_template_ports("touchstone"), Some(0));
        assert_eq!(model_template_ports("circulator"), Some(3));
        assert_eq!(model_template_ports("crossing"), Some(4));
        assert_eq!(names.len(), 19);
        assert_eq!(model_template_ports("circulox"), None);
        assert_eq!(model_template_ports("electrical"), None);
    }
}
