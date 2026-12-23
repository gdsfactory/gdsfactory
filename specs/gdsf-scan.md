# `gdsf-scan` crate

Path: `crates/gdsf-scan`. A UI-free Rust library.

Reads Python source for gdsfactory10. One parse of a file gives the
gdsfactory10 definitions it declares and the modules it imports. From those imports,
it computes a module's code fingerprint over its import closure, either over
sources in memory or from disk through a stamp-checked cache.

It holds no project state and has no store. `gdsf-project` builds a host's
project scan on it, and `gdsf-sdk` the Python SDK's fingerprints (`code`).

## Dependencies

- `gdsf-types`, for the module and qualified-name conventions
  (`gdsf_types::conventions`).
- `ruff_python_parser`, `ruff_python_ast` and `ruff_text_size`: ruff's parser
  and syntax tree. The Pyodide build of the extension compiles them with Rust
  1.97 (ruff's minimum).
- `blake2`, `walkdir`.

## Relevance

- **`is_relevant(root, path)`** — whether `path` belongs to the project's
  source set: no component of it **below** `root` is a dot-directory or a
  dot-file, or one of the usual noise directories: `__pycache__`, `build`,
  `dist`, `node_modules`, `venv`, `target`. The root itself never counts.
  This is the **noise** rule; `gdsf-project` narrows it further to the
  project's main library, walking from `sources_dir` and testing `in_sources`. The scan
  walks with this rule and a host's file watcher prunes with it, so what is
  read and what is watched cannot drift. `gdsf-project` re-exports
  it.
- **`in_project(root, path)`** — `path` is under `root` and relevant there.

## Analysis (`analysis`)

- **`analyze(root, path, source) -> Analysis`.** One lenient parse
  (`parse_unchecked_source`). Ruff's parser recovers at statement boundaries,
  so a broken function does not hide the rest of the file. `path` may be
  absolute or relative to `root`. The result:
  - `pcells`, `cross_sections`, `materializers` and `models`: the definitions
    the parser recovered;
  - `imports`: the dotted names its import statements name;
  - `technology` is the static top-level `TECH` binding. Local construction is
    opaque, but direct named imports and identity assignments such as
    `TECH = BASE` or `TECH = kit.TECH` retain the imported binding.
    `technology_imports` records syntactic dependency targets (including
    relative and aliased imports) separately from fingerprint reads, so
    an import does not introduce artificial parent-package candidates.
  - `has_layer_map` and `has_tech`: whether the module declares a `LayerMap`
    subclass or any tech declaration (`LayerMap`, `LayerStack`, `LayerViews`),
    used by `gdsf-project`'s zero-config library discovery;
  - `syntax_error`: when the file has one, its first error by line and how
    many more there are.
- **Imports.** Import statements are read wherever they sit: in function and
  class bodies, `if`, `for`, `while`, `with`, `try` and `match`.
  - `import a.b` names `a.b`, and without `as` also its parents (`import
    a.b.c` names `a` and `a.b`).
  - `from a.b import c` names `a.b` and `a.b.c`.
  - A relative import resolves against the module's package (`src/` dropped).
  - A file with a parse error names **no** imports, as a strict parse would
    reject it. A version-related problem alone does not stop them, though the
    scan still reports it.
  - A byte-order mark is not part of the source.
- **`named_imports(relative, content)`** — just the imports of some bytes,
  for sources the scan did not analyze. Bytes that aren't UTF-8 name none.
- **`@cell` detection.** Module-level and class-body functions whose
  decorators include `cell` or `<something>.cell`; the call form `@cell(...)`
  is accepted too. A `symbol="..."` keyword in that call is read into
  `Pcell.symbol`. For named parameters, an indented `Args:`, `Arguments:` or
  `Parameters:` docstring section can supply `Pcell.parameter_units`. The
  scanner recognizes common units explicitly written after `in` or enclosed
  in brackets or parentheses. Unknown and conflicting units are omitted.
- **`@gf.model` detection**. A
  function whose decorators include `model` (or `<something>.model`), called or
  bare. The call's keywords are read: `engine` (a string literal, `sox` by
  default), `name` (a string literal overriding the qualified name), `cells` (a
  list or tuple of string literals, into `ModelDef.cells`) and `ports` (a
  `{name: stub}` mapping, into `ModelDef.ports`, each stub as source text —
  gdsfactory10 records and draws it but never interprets it). A model is
  `models_in(...)` from a buffer, beside `pcells_in`.
- **Naming.** `name` is `module.qualname`, matching what the `@cell`
  decorator registers, from `gdsf_types::conventions::module_name`. A
  leading `src/` is dropped, the remaining directories are (namespace)
  packages, and the file stem completes it (`__init__.py` names the package
  itself).
- **Location.**
  - `file` is relative to the root.
  - `line` is the 1-based line of the decorator: the same location `@cell`
    records, so a scanned pcell can be matched to a stored definition.
  - `end_line` is the 1-based line of the function's last statement, so a
    line in `line..=end_line` is inside the definition (a pcell or a
    cross-section factory).
- **Numerical contracts.** `Contract::compile` reads a managed factory's
  scanned parameters without importing the module. Numeric Annotated strings,
  literal scalar and container defaults and literal `gf.expr` defaults use the
  shared gdsf-units grammar. Local simple Annotated aliases are expanded in
  managed parameter annotations; imported aliases and dynamic Python values
  remain runtime concerns. `resolve` checks a proposed set of overrides as a
  whole, evaluates omitted targets in dependency order, defers unresolved
  inputs, and returns known values without modifying the overrides. Field
  labels preserve predicates rather than approximating them as intervals.
  `contract_diagnostics` checks module-level managed declarations (also
  `@gf.validate`) and simple direct literal calls to those local definitions.
  It reports byte offsets in the supplied text. It skips dynamic arguments,
  variadic calls and unknown callees rather than guessing their values.
- **Parameters.** In signature order: positional-only, positional, `*args`,
  keyword-only, `**kwargs`. Annotation and default are kept as source text, and
  a `*args`/`**kwargs` name is flagged `variadic` so a consumer's union schema
  does not offer it.
- **Code hash.** A definition's `code_hash` starts as the per-function
  blake2b-64 of its source, from its first decorator to the end of the
  function. A scan replaces it with the module's fingerprint.
- **Cross-sections and materializers.** A function decorated with
  `@gf.xsection` is a `CrossSectionDef`; one decorated with
  `@gf.materializer` is a `MaterializerDef`. For each: the qualified name, file,
  decorator line, `end_line` and code hash, and its parameters, so a host can
  select it, offer its schema, and **preview** it. A
  materializer additionally carries its declared `domain` and
  `handles_junctions`, **as written**, so a host can offer it for a net and
  gate a junction before its factory is realized.
- **`pcells_in(root, path, source)`** — the pcells of a buffer, as if it were
  the file at `path`. Their hash is the per-function one, not the module
  fingerprint. A pcell carries the literal `schematic=` string from its
  `@cell` decorator when one is present.
- **`cross_sections_in(root, path, source)`** — the cross-section factories of
  a buffer, the same way, so an editor maps its caret to one.
- **`materializers_in(root, path, source)`** — the materializer factories of a
  buffer, likewise.
- **Types:**
  - `Pcell { name, function, file, line, end_line, symbol, code_hash, params }`;
  - `Param { name, annotation, default, variadic }`;
  - `CrossSectionDef { name, file, line, end_line, code_hash, params }`;
  - `MaterializerDef { name, file, line, end_line, code_hash, params, domain, handles_junctions }`.

## Bindings (`bindings`)

`bindings(relative, source) -> Bindings` reads a module's **top-level**
bindings,
so new code can be written in the module's own terms:

- `names`: each bound name and what it is bound to last (`Bound`):
  `Module(dotted)` for `import a.b as x` (`x`) and `import a.b` (`a`);
  `Name { module, name }` for `from m import n as x`, a relative `m` resolved
  against the importer's package; `Other` for a `def`, `class`, assignment,
  loop or `with` target, and every name bound inside a top-level `if`, `try`,
  `for`, `while` or `with`, imports included. An import inside a function
  binds nothing.
- `dotted`: the modules a plain `import a.b.c` spells out.
- `docstring_end` and `last_import_end`: byte offsets where the module
  docstring and the last top-level import statement end.
- `syntax_error`: the first syntax error by line, when it does not parse.
- `module_reference(module)`: the expression naming `module` (an alias bound
  to it, a `from parent import child` binding, or its full name when a plain
  import spells it out and its first segment is still bound to the package).
  `name_reference(module, name)`: the name a `from module import name` binds.
  `is_bound(name)`.

## Fingerprints (`fingerprint`)

- **The hash.** A module's fingerprint is blake2b-64, read little-endian,
  over its import closure in path order. For each module: its root-relative
  `/`-separated path, a zero byte, its length as a little-endian `u64`, and
  its bytes. `digest(content)` is one file's blake2b-64, the SDK's per-file
  digest.
- **The closure.** The module, then the modules its imports **name**,
  transitively. Implicitly executed parent packages are not followed, and a
  package `__init__.py` is a **junction**.
  - A dotted name resolves to the package `a/b/__init__.py`, else `a/b.py`.
  - An `import`/`from` names a module. A `from X import name` is followed
    whether or not `name` is **read**: an explicit import is executed, and a
    package `__init__`'s re-export (`from .pad import pad`) names the module it
    re-exports. A plain `import x` (or `import x as y`) whose attributes are
    read follows the symbols read, not the module. Attribute reads through
    `from package import x` (also aliased or relative) additionally follow
    the used symbols, so this import spelling cannot hide implementation edits.
    Explicit `from` targets remain dependencies and technology-import facts;
    a package target stays a junction and does not expand unrelated re-exports.
  - An `importlib.import_module("a.b.c")` call with a literal argument names a
    module where it runs at import time (module level, or a conditional/loop/try
    block at module level); inside a function body it is a lazy call and names
    nothing.
  - A **symbol read** on an imported handle (`import X as handle` or
    `from package import X as handle`, then `handle.name`, or a chain
    `handle.a.name`) names the deepest symbol on its
    module path: `handle.a.name` names `name` on `X.a`, not `a` on `X`, and an
    intermediate read is dropped. The symbol resolves to the module that
    **defines** it: the submodule `X.a.name`, else the module `X.a` when its
    own top level defines `name`, else the explicit or star re-export that
    carries it, recursively. Only that defining module joins the closure, not
    the modules the re-export chain passed through.
  - A package `__init__.py` reached as a **dependency** is a junction: its
    imports are not followed, and a *routing* `__init__` (reached by a plain
    module import or the unresolved-symbol parent fallback) does not enter the
    closure. It is hashed only where it is the module that **defines** a used
    symbol, and the module being fingerprinted is always expanded. So a
    package's re-export surface (`gdsf/__init__.py`, the `component_functions`
    umbrella) never enters a reader's closure.
  - A generated component wrapper imports the umbrella
    (`import gdsfactory.component_functions as cf`) and calls `cf.<fn>`, and the
    symbol resolution puts the one defining implementation file in the closure,
    so a change to it changes the wrapper's fingerprint (per-file) and does not
    stay hidden behind a cached artifact.
  - It is tried under each base: the root, `src/`, and each directory
    between the root and the importing file (`bases`, the same with or
    without a `pyproject.toml`), except inside a package container below.
  - Every base that resolves the name counts, since which comes first
    depends on `sys.path`.
  - Symbol splits try the longest module prefix first (`a.b` + `c` before
    `a` + `b.c`).
  - **Package containers (`site-packages` / `dist-packages`).**
    When `disk_closure` / `disk_closure_cached` runs with `pyproject = false`
    and `root`'s final component is `site-packages` or `dist-packages`,
    resolution stays inside the starting module's own top-level package
    (`<top>/`) against base `""` only (a top-level single-file module follows
    no siblings). Sibling distributions (`numpy`, `yaml`, …) are never probed,
    hashed, or watched, and the container directory itself is not listed or
    vouched. Both `gdsf-project` and `gdsf-sdk` share this rule.
- **One walk for every source.** A private `Source` provides each module's
  imports and what they resolve to. Two sources implement it:
  - **In memory** (`Modules`, a map from root-relative path to bytes): a
    candidate counts when the map holds it, and a module's imports are taken
    from a scan when given, else parsed.
  - **On disk** under a root, through a `ScanCache`: a candidate counts when
    it is a file `is_relevant` keeps.
- **In memory:**
  - `read_modules(root)` reads every relevant `.py` file under `root`,
    following symlinks as `import` does.
  - `fingerprint(path, modules)` gives one module's fingerprint, and
    `fingerprint_with` takes the `pyproject` flag, which no longer changes
    anything.
  - `fingerprints(modules)` covers every module.
  - `fingerprints_in_memory(modules, imports)` covers sources with no
    filesystem (the web): the root is the in-memory project directory, and
    `imports` holds the imports a scan already parsed.
- **Roots:**
  - `pyproject_root(file)` is the nearest directory above `file` holding a
    `pyproject.toml`, or `None` when there is none. It is also `None` when
    `file` sits in a hidden or ignored directory under it (the project's own
    `.venv`): such a file is no project module and is rooted where it is
    imported from.
  - `fingerprint_root_of(file, scan_root)` is that directory with `true`,
    else `scan_root` with `false`.
- **From disk.** `disk_closure(root, start, pyproject)` and
  `disk_closure_cached(cache, ...)` give a `DiskClosure` holding:
  - the `fingerprint`;
  - `files`: each `ClosureFile { path, digest, mtime_ns, size }` of the
    closure, in path order;
  - `watched`: each directory where an import probed for a module and found
    none (or its nearest existing ancestor), with its modification time.

  It is `None` when `start` is not a relevant file, or when a module the walk
  reaches cannot be read. A closure whose vouching directories (see below)
  moved while it was read is read again. `DiskClosure::is_current(root)`
  checks every file's stamp and every watched directory's time. On Windows,
  NTFS updates a directory's modification time lazily, so a module that
  appears in the same tick may not move a watched time and the closure can
  stay current; a host's watcher still rescans. Elsewhere the stamp is trusted, so a module that appears within the
  filesystem's timestamp tick of the directory's last change (a few
  milliseconds on Linux) leaves the closure current until the next change or
  `forget`.
- **`ScanCache`.** It keeps Python files by absolute path (`OsString` key)
  while their modification time and size hold:
  - each file's digest, indexed symbol facts (`SymbolFacts`, populated on a
    single parse for fingerprinting) and lazy full `Analysis` (populated on
    `ScanCache::analysis`, or both together in one parse when `analysis` runs
    first), against the root it was made for; bytes that aren't UTF-8 count
    in a fingerprint, but have no analysis;
  - each module's resolved imports, while the directories that vouch for
    them keep their times (or relevant names when noise like `__pycache__`
    moves a directory's stamp, refreshing the vouch's mtime in place): those
    its candidates were probed in vain (or their nearest existing ancestors,
    found top-down from cached directory listings), and those of the modules
    found. A module appearing or disappearing in one moves its time;
  - resolved symbol lookups shared by files importing the same names, keyed
    by root, import bases, package scope, module and symbol. Each remembers
    the directories it probed and the module facts it read, so a moved
    directory or an edited re-exporting module invalidates it;
  - candidate probes shared across modules resolving the same names, keyed
    by root, package scope and candidate, remembering the directories whose
    listings they read, so a module appearing or disappearing invalidates
    the probe;
  - transitive closures by root, pyproject flag and starting module, with the
    module stamps and vouching directories they contain. A walk reaching an
    unchanged cached module reuses its closure; an edited module or a moved
    vouch directory drops the entry and walks it again;
  - a validation scope (`begin_validation_scope` / `end_validation_scope`).
    While one is open on its thread, `disk_closure_cached` calls share the
    walk generation and the file and directory stamps of the scope's first
    call, so modules sharing a closure validate it once instead of stamping
    every shared file again. A change made inside the scope is seen once it
    ends, or by a lookup on another thread. Nested scopes share the outermost
    scope.

  `ScanCache::analysis(root, path)` is one file's analysis through it.
  A missing or unreadable file, or bytes that aren't UTF-8, are the error a
  scan reports.

## Examples

- `examples/fingerprint_bench.rs` times reading, parsing, hashing and whole
  closures (no cache, cold, warm) over a project: `cargo run --release -p
  gdsf-scan --example fingerprint_bench -- demo`.

## Tests

- `tests/fingerprint.rs` checks the golden fixture `tests/fixtures/fingerprint/`
  against fixed values, the same values the Python SDK's test checks. It also
  checks that a namespace package without a `pyproject.toml` resolves its
  absolute imports from the root.
- The `fingerprint` unit tests cover:
  - the closure, including a sibling imported by its top-level name
    (`designs/cells.py`'s `import helpers` takes both `designs/helpers.py`
    and `helpers.py`);
  - that an edit moves every importer and nothing else;
  - that a module that does not parse names nothing;
  - that `disk_closure` gives the in-memory fingerprint, closure and digests,
    skips hidden and missing files, and ignores a byte-order mark;
  - that cached symbol resolutions follow edits to the re-exporting module and
    notice a new package shadowing a re-exported symbol;
  - that a validation scope keeps the validated closure until it ends, nested
    scopes share one generation, and another thread does not reuse the scope.
- The `analysis` unit tests check that one parse gives definitions and
  imports, and that a syntax error keeps what parses but names no imports.
- The `bindings` unit tests check aliases, relative imports, assignments,
  that an import in a function binds nothing, the references, the docstring
  and last-import offsets, that a rebinding wins, and a syntax error.

### The layer names a source spells

`analysis::layer_names_in(source)` is every `layer*=` keyword value a source
spells - a call's `layer="WG"`, a signature's `layer_slab="SLAB90"` default, a
pin's `layer="PORT"` - as a set, and `analysis::layers_by_function(source)` is the
same per function, so a cell that draws on one layer is told apart from its
neighbour in the same file. Nothing is resolved (the map is where a name means
something); it is how a rename can name the definitions
that say a name, pins included. `gdsf-project`
re-exports both.

### Finding a project's tech declarations

`declaration_module(root, directory, kind)` (bound to Python as
`_gdsf.declaration_module`) returns the **shallowest** module under `directory`
that declares `kind` — `LayerMap`, `LayerStack` or `LayerViews` — as a
module-level name bound to a call named for the kind, **or as a class whose base
names it** (gdsfactory9's `class LAYER(LayerMap): …`) — named as a module of
the project rooted at `root`, or `None`. A tie at the shallowest
depth is broken
by module name
(smallest first), so the answer never depends on directory order — which
differs between filesystems. It is how the Python SDK finds a project's tech
without a filename convention (generalised to a project's
whole tech):
each structure is found as the *structure*, and a module that only re-exports
another project's is not an answer. The walk skips the **dev directories**
(`tests`, `scripts`, `examples`, …): a `LayerMap` in a `tests/` fixture is the
fixture's, not the package's tech, and treating it as one makes a project that
only has tests a process it is not. `analysis::declaration_in(source, kind)` is
the one-file form; `analysis::layer_map_in` and `layer_map_module` are the kind
this crate first needed, kept as its own spelling of the same rule.

Model declarations also capture optional literal `source` quantity metadata
(`voltage`, `current` or `optical_field`) in `ModelDef.source`. Settings use this
explicit declaration to list placed source instances, including names such as
`smooth_pulse`; scanning never executes the model body to infer capabilities.
