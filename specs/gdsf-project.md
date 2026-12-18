# `gdsf-project` crate

Path: `crates/gdsf-project`. A UI-free Rust library.

Scans a Python project for gdsfactory10 `@cell` pcells and circuit files. This is the
component browser's data source; it has no GPUI and no
store dependency. Reading a file — its definitions, imports and fingerprint —
is [`gdsf-scan`](gdsf-scan.md)'s; this crate walks a project,
keeps what a scan found and reads circuits.

## Dependencies

- `gdsf-scan` — a file's analysis and the code fingerprint.
- `gdsf-types`, `walkdir`, `toml`, `thiserror`.

## API

- `open(root) -> Result<Project, ProjectError>` — resolves the root to an
  absolute path, reads `[project].name` from `pyproject.toml`, and scans. The
  only error is a root that cannot be resolved: a file the scan cannot read is
  reported in `Project::failed` instead.
- `Sources { name, files }` and `open_sources(root, &Sources) -> Result<Project,
  ProjectError>` — scan a project held **in memory** (`files` are
  root-relative `(path, source)` pairs), the filesystem-free counterpart of
  `open`. This is what the web build scans, since a browser has no project
  directory.
- `scan(root) -> (Vec<Pcell>, Vec<ScanFailure>)` — scans pcells without the rest.
- `scan_file(root, path) -> (Vec<Pcell>, Vec<ScanFailure>)` — scans a single
  `.py` file (its pcells' `file` is relative to `root`).
- `scan_circuits(root) -> (Vec<Circuit>, Vec<ScanFailure>)` — scans circuits.
- `.pic.yml` netlists (gdsfactory) under a `circuits/` directory are discovered
  too, as `Project::pic_yml` (root-relative files, sorted), but are not parsed
  at scan time: a document is read when it is converted.
- `scan_cross_sections(root) -> (Vec<CrossSectionDef>, Vec<ScanFailure>)` and
  `scan_cross_sections_file(root, path)` — scan `@gf.xsection`
  declarations.
- `scan_materializers(root) -> (Vec<MaterializerDef>, Vec<ScanFailure>)` and
  `scan_materializers_file(root, path)` — scan `@gf.materializer`
  declarations.
- `scan_models(root) -> (Vec<ModelDef>, Vec<ScanFailure>)` and
  `scan_models_file(root, path)` — scan `@gf.model` declarations.
- `Project { root, name, pcells, circuits, pic_yml, cross_sections,
  materializers, models, modules, failed }`, and `Project::rescan(&self) -> Project` —
  scans again,
  keeping the definitions of the files the scan could not read.
  `modules` lists every Python file the scan found (relevant, root-relative,
  sorted), definitions or not, parsing or not: where a new definition can go.
- `Project::rescan_sources(&self, &Sources) -> Project` — the web build's
  filesystem-free counterpart of `rescan`: scans the in-memory sources again,
  keeping the definitions of the files the scan could not read exactly as
  `rescan` does.
- `author`:
  adding a definition to a module, text in, text out.
  - `Kind::{Component, CrossSection, Materializer, Model}`; `is_identifier(name)` (ASCII,
    not a keyword); `default_name(source, relative, kind)`, the first of
    `component1`, `component2`, … (or `cross_section…` / `materializer…` /
    `model…`) the module does not bind; `check_name(source, relative, name)`.
  - `add_definition(source, relative, kind, name, engine) ->
    Result<Authored, AuthorError>`: `source` is the module's text (`None` for a
    new module), `relative` its root-relative `/`-separated path,
    and `engine` names the template a materializer's does (`polygons` or
    `bends_and_straights`). A model goes through `add_model` (below);
    `add_definition` rejects `Kind::Model` with `NoModelRuntime`.
    `Authored { source, name_range }` is the new text and the byte range of
    the function's name; `AuthorError` is `Syntax` (the module does not parse;
    nothing is written), `BadName`, `Taken`, `ModelTemplate` (unknown model
    kind), `NoModelRuntime` or `BadRuntime` (a model runtime that is not a
    dotted Python module path).
  - The module's top-level bindings come from `gdsf_scan::bindings`.
    `gdsfactory` is used under the name the module already binds (any alias),
    else `import gdsfactory as gf` is added for a new one (`import gdsfactory
    as gdsfactory_module` — then numbered — when `gf` is taken too).
  - The templates: a component places a `straight` on the builtin `strip`
    cross-section in a `Component`; a cross-section is
    one band `((1, 0), -width / 2, width / 2)`; a model is
    one of the native descriptors `model_templates()` lists, in this order, which carries a common SAX model catalog onto native
    Circulox laws:
    - `waveguide` (analytic optical propagation, `length`, `neff`,
      `loss_dB_cm`, `o1`, `o2`) and `bend` (the same law over
      `radius * angle`, angle in degrees).
    - `coupler` (`std.coupler`, `coupling=0.5`, `o1`, `o2`, `o4`, `o3`: p0, p1
      in, p2 p0's through port) and `mmi2x2` (the same channels, a frequency
      table with a Gaussian passband: `wl0`, `fwhm`, `loss_dB`, `shift`,
      `coupling`; the cross path carries +90 degrees).
    - `splitter` (`std.splitter`, `coupling=0.5`, `o1`, `o2`, `o3`) and
      `mmi1x2` (an even split, a frequency table: `wl0`, `fwhm`, `loss_dB`).
    - `crossing` (a constant matrix, `o1`..`o4` counter-clockwise from west:
      p0 to p2, p1 to p3, `loss_dB`).
    - `attenuator` (`std.attenuator`, `loss_dB=3.0`, for an edge coupler or
      any lossy 2-port) and `phase_shifter` (`std.phase_shifter`,
      `phase_rad=0.0`).
    - `grating_coupler` (waveguide p0 to fiber p1, a wavelength table with a
      Gaussian passband: `wl0`, `loss_dB`, `bandwidth`, amplitude
      `reflection` and `reflection_fiber`).
    - `reflector` (constant, power `reflection`, `loss_dB`; reflection 1 is a
      mirror), `isolator` (constant, non-reciprocal: p0 to p1 with
      `insertion_loss_dB`, back with `isolation_dB`) and `circulator`
      (constant, p0 to p1 to p2 to p0, the reverse paths isolated).
    - `terminator` (`std.terminator`, `o1`).
    - `resistor` (`R` ohms), `capacitor` (`C` farads), `inductor` (`L`
      henries) and `transmission_line` (`delay` seconds, `Z0` ohms,
      `attenuation`; a coplanar waveguide or microstrip), each an
      ordered-terminal `NativeElectricalModel` on `p1`, `p2`.
    - `touchstone` (immutable Touchstone data).
    Tables span 101 points, two passband widths either side of the centre,
    and clamp outside it. The other common SAX models are covered by
    these (ideal couplers, splitters and MMIs by `coupler`/`splitter`,
    `straight` by `waveguide`, `mirror` by `reflector`, coplanar waveguide and
    microstrip by `transmission_line`) or have no template: the RF
    impedance, admittance, tee, short, open, matched-load and LC-shunt
    building blocks, and the measurement probe.
    `model_template_ports(template)` is the starter's port count (`None` for
    an unknown template, 0 for `touchstone`). Unknown templates reject.
  - `add_model(source, relative, name, template, runtime, link)` adds the
    `template` starter (`waveguide` when `None`). The starter imports its
    descriptor classes (`NativeOpticalModel`, `NativeElectricalModel`) from
    `runtime`, the dotted Python module of the simulation runtime the host
    provides; this crate names no runtime of its own. With a `link`, the
    starter carries `cells=[link.cell]`. `ModelLink {
    cell, ports }` carries the cell's port names in the template's channel
    order; they replace the starter's own only when their count matches, else
    the starter keeps its names. A linked electrical starter (`resistor`,
    `capacitor`, `inductor`, `transmission_line`) declares no `ports=`.
  - Added imports go after the last top-level import; with none, after the
    docstring (a blank line before and after); else at the top. The template
    is appended after two blank lines, and the module ends with one newline.
    Nothing else changes.
- `rescan_file(root, path, previous) -> (Vec<Pcell>, Vec<ScanFailure>)` and
  `rescan_cross_sections_file(root, path, previous)` — re-read one file, keeping
  the definitions the previous scan had for it that this read did not see. The
  one-file counterparts of `rescan`, for re-reading a saved file.
- `ScanFailure { file, message }` — a file the scan could not read, or could
  only read in part; `file` is relative to the root.
- `Project::package_dir()` — the project's single top-level package (a
  directory with an `__init__.py`), or `None` when there is none or several,
  derived from the scan by `package_dir_of(modules)`. A host uses it to place
  a new pcell or circuit inside the package; deriving it
  from the scan rather than the directory is what also lets the web build place
  files without a filesystem.
- `package_of(root) -> Option<String>` and `declared_packages(root) -> Vec<String>`
  — the project's top-level **importable** package, and the import names its
  `pyproject.toml` declares it ships, in order (hatchling `packages`,
  setuptools `packages`/`py-modules`, poetry `include`, flit `module.name`,
  maturin `module-name`; a path contributes its last component, a dotted name
  its first). `package_of` takes the first declared package that resolves to a
  directory, else the first top-level package under the root or `src/`, else the
  root's own name. The distribution `[project] name` is deliberately **not**
  used — `my-pdk` distributes `my_pdk`. The Python SDK resolves its
  context's package through it.
- `sources_dir(root) -> PathBuf` and `in_sources(root, path) -> bool` — the
  directory the scan's source set starts at, and whether a path is in it. The
  source set is the project's **main library**: the directory `package_of`
  names (`<root>/<package>` or `<root>/src/<package>`), else the root. Every
  walk starts at `sources_dir`, and a host's watcher uses `in_sources`, so the
  browser indexes the library the project ships and not a `references/`
  regression tree, a vendored PDK or a nested sample project beside it.
- `Circuit { name, file }`.
- Re-exported from `gdsf-scan`: `Pcell`, `Param`, `CrossSectionDef`,
  `MaterializerDef`, `ModelDef`, `ModelPort`, `is_relevant`, `pcells_in`,
  `cross_sections_in` and `models_in`.

## Behaviour

- **One walk, one read per file.** Every `.py` under the **source set**
  (`sources_dir`, the main library package, else the root) is read and parsed
  **once** for all four kinds of definitions, skipping what `is_relevant`
  excludes (hidden and noise directories and hidden files; the root itself
  never counts), the rule a host's file watcher also prunes with. The watcher uses
  `in_sources`, the same source set, so what is scanned and what is watched do
  not drift. Files are read
  through the process's `ScanCache` (`gdsf-scan`), so a rescan reads and
  parses only the files whose modification time or size changed. `open` and
  `Project::rescan` walk the Python files and the circuits; `scan`,
  `scan_cross_sections` and `scan_materializers` return one kind from the
  same walk, and the `*_file` functions read one file. `open_sources` and
  `Project::rescan_sources` do the same read over in-memory sources instead
  (no cache: the web project is small).
- **Code fingerprint.** Each pcell's, cross-section factory's, materializer's
  and model's `code_hash` is its **module's fingerprint**
  (`gdsf_scan::fingerprint`), the value the
  Python SDK computes, so a scan can tell whether a stored result is current.
  A file's imports resolve against its own root (`fingerprint_root_of`): the
  nearest `pyproject.toml` above it (unless the file is in a hidden or
  ignored directory under it), else the scan root, the directory `gdsf
  realize` imports the project from, so a nested `pyproject.toml` starts its
  own project and a namespace package's absolute imports resolve. Its
  closure is read from disk through the same `ScanCache`, so a scan parses no
  file twice. The closure follows only the imports the module **reads** — a
  bound name the code never loads contributes nothing — and a `from a import
  c` resolves to the file that defines `c` (the submodule `a/c.py`, not the
  package `a/__init__.py` it triggers), so a re-exporting `__init__` does not
  fold its whole package into every consumer. A
  factory whose file is not a module under its root keeps the
  per-function hash. `refingerprint(project)` recomputes every fingerprint
  from disk after a one-file rescan. `open_sources` fingerprints in-memory
  sources (`fingerprints_in_memory`, the no-`pyproject.toml` rule, the root
  the in-memory project directory) with the imports its one analysis per
  source already found. `examples/fingerprints.rs` prints a project's
  fingerprints (`cargo run -p gdsf-project --example fingerprints -- demo`), and
  `tests/fingerprint.rs` checks that a scan carries the golden fixture's
  value (the fixture is `gdsf-scan`'s).
- **From a buffer.** `pcells_in(root, path, source)` and
  `cross_sections_in(root, path, source)` (`gdsf-scan`) scan a
  source string as if it were the file at `path`, so an editor can map a
  caret to a pcell or a cross-section factory from the buffer it is editing
  when the on-disk scan is
  stale. Their definitions carry the per-function hash of the buffer, not the module
  fingerprint, and they read the buffer the same tolerant way the scan reads a
  file.
- **Per file, never all-or-nothing.** A file that cannot be read, or that the
  parser cannot make sense of, does not fail the scan: it is listed in
  `failed` with the reason (the first syntax error by line, and how many more),
  and everything else is still read. Parsing is ruff's own recovery
  (`gdsf_scan::analyze`), which keeps the statements around an error, so one
  broken function does not hide the rest of its file. A walk error (a directory
  that cannot be listed) is reported the same way and the walk continues.
- **A broken file never looks deleted.** `Project::rescan` **merges**: a file
  that parsed is replaced wholesale (so removing a `@cell` still removes it), and
  a file that failed keeps the definitions the previous scan had that this scan
  did not see — name, file, line and `code_hash` — with what the scan did read
  from it winning. `Project::rescan_sources` merges the same way. A failure path
  covers itself **and everything under it**: a directory the walk could not read
  reports the directory, so its definitions are
  kept, and a root that cannot be walked keeps the whole previous scan.
  Without that, a truncated scan would read as "these definitions are gone".
  A file that has *disappeared* is not a failure: it drops its definitions.
- **What a file declares.** Detection, naming, location, parameters and the
  per-function hash are `gdsf-scan`'s analysis ([`gdsf-scan.md`](gdsf-scan.md)):
  `@cell` (or `<something>.cell`, called or not) pcells, `@gf.xsection`
  cross-sections,
  `@gf.materializer` materializers and `@gf.model` models, each
  with its qualified name, file, decorator line and code hash. A cross-section's
  profile, a materializer's config and a model's body are not read statically;
  the store holds a profile and a config once the project has been imported, and
  a model is never run by the scan at all.
- **Ordering.** Pcells, cross-sections, materializers and models are sorted by
  file then line; circuits by file.
- **Circuits.** Every `.json` file under the root is read and kept when it
  parses as a circuit (`CircuitFile::parse_repairing`, which carries the
  `"gdsf": "circuit"` marker and drops a stale facet graph naming a net the file
  no longer has).
  A JSON file that is not a circuit is ignored; one
  that cannot be parsed is reported only if it says it is a circuit
  (`CircuitFile::declares_circuit`) **or** it sits under a `circuits/`
  directory — a circuit caught mid-save cannot report its own marker, and
  silence there would look like a deleted circuit.
  The circuit's name is its root-relative path
  without the extension, dots for directories (`mzi/circuits/mzi.json` ->
  `mzi.circuits.mzi`), matching the Python-module convention.
## Tests

`author`'s unit tests cover a new module's imports, reusing aliased imports
(`gf`, `x.strip`), an imported factory by its alias, a local factory winning,
imports after the last import, after a docstring or on top, a taken name
imported under an alias, the rectangle without cross-sections, and name
checks and defaults.

`tests/scan.rs`:

- Scans `demo/`, asserting its 216 pcells (the demo is a package) with a few by
  name, `demo.waveguides.straight.straight`'s file, decorator line and parameters, the
  `demo.xsections.strip` cross-section, the `demo/circuits/mzi.json`
  circuit file (`demo.circuits.mzi`), and that `modules` holds a module with
  no definitions (`demo/_geometry.py`).
- Scans a temporary file to check annotated, defaulted and variadic parameters.
- Scans a temporary directory to check circuit discovery and name derivation,
  and that a JSON file without the marker is ignored.
- Checks that a file with a syntax error still yields the pcells around it and is
  reported with a line; that a file the parser can read nothing from keeps the
  definitions of the previous scan (hash included) while a file that parses is
  replaced wholesale, so a removal still removes; that one broken file does not
  hide another; that a broken circuit file is reported and kept — by its marker
  wherever it lives, and by its place in `circuits/` when the marker is
  unreadable — while a JSON file that is not a circuit stays ignored; that a
  broken file keeps its cross-sections and materializers too; that a root that
  cannot be walked keeps the whole previous scan and an unreadable directory
  keeps the definitions under it; that re-reading one file keeps what it could not
  read while a clean read still replaces that file's definitions; and that
  `pcells_in` reads a buffer mid-edit.

`tests/sources.rs` scans in-memory sources: a module's pcells and
cross-section, a source that does not parse reported against its file, every
module listed, `rescan_sources` keeping a broken file's definitions (hash
included) while a clean source is replaced wholesale, and `package_dir`
derived from the scan (a directory with an `__init__.py`, `None` without one or
with two).

## Not implemented

- Watching a project for changes: the **host** owns the watcher, this crate owns
  the relevance rule it prunes with.
- Cross-referencing the store's `definitions` to attach realized contracts;
  that is done by the application, which has both crates.

## Authored symbols

A project-authored symbol is source, not a catalog.
`symbols::save(root, definition, file, function, decorator, filename, symbol)`
writes the SVG to `<package>/symbols/<filename>` and rewrites — or injects — the
function's `@cell`/`@model` `symbol=` to `symbols/<filename>`, the path relative
(only bare basenames are accepted; Windows-reserved names, control characters,
`< > : " | ? *`, separators and trailing dots/spaces are refused on every host),
to the definition's top-level package. Saving a parameter variant retains
previously authored anchors absent from that variant, for other parameter sets.
`symbols::load(&project)` resolves every path-valued `symbol=` it finds; a bare
name is a bundled library symbol, not a file. The `save_with`, `load_with` and
`load_value_with` variants accept host-provided `symbols::Files`, so the browser
reads and writes through its project-file bridge; the default functions use
disk files and atomic writes. Authored symbols are source beside
the Python, separate from `.gdsf`, and survive cache regeneration.
The metadata-aware load variants retain root `data-port-domain` and per-anchor
`data-domain` hints alongside the geometry. Metadata-aware saves persist edited
hints on the SVG anchors; geometry-only saves retain existing hints, including
those on anchors preserved for other parameter sets.

Circuit declarations also accept a top-level `symbol`. Both native circuit
scans and `rescan_sources` retain it on `Circuit.symbol`; `symbols::load_with`
loads the referenced SVG alongside cell/model symbols. `save_circuit_with`
writes the SVG and updates the circuit JSON reference through the host's
`Files`, preserving all other JSON fields. Circuit components use the same
filename checks, package-relative resolution and existing-anchor preservation.

## Multi-library discovery, stores, and workspace projects

Implemented:

- **Multi-package scanning (`all_packages`, `source_dirs`).** Every package
  declared in `pyproject.toml` (falling back to top-level packages under the
  root or `src/`, else the root itself) is walked, skipping nested sub-projects
  that contain their own `pyproject.toml`. `in_sources(root, path)` checks all
  source directories.
- **Tech-partitioned local libraries (`libraries::discover_local_libraries`).**
  A package's module-level Python `TECH` declares its process. A binding in
  `tech.py` wins over other files in the same directory; otherwise all immediate
  modules (including `__init__.py`) participate. A bare layer map or an empty
  `tech.py` has no ownership meaning. Nested declarations partition the tree
  without being promoted into the parent, even when there is only one child.
  The scan retains factories and imports independently of which file wins.
  A re-export creates a boundary but points at the originating declaration
  and its store. Development directories are excluded from loose-root discovery.
- **Used `.venv` dependency libraries (`libraries::discover_venv_libraries`).**
  Candidates come **only** from the external top-level packages the project's
  scanned modules import (plus `gdsfactory`/`gdsf` itself) — a distribution
  merely declared in `pyproject.toml`, including the optional-dependency and
  dependency-group entries, is not scanned unless something imports it.
  A candidate is deep-scanned only when it belongs to the gdsfactory10 ecosystem
  (`is_gdsf_ecosystem`: it is `gdsfactory`/`gdsf`/`kfactory`, declares a
  direct or transitive `Requires-Dist` on one of them, or is an editable/path install), so the
  scientific packages a project imports (`numpy`, `jax`, …) are never walked;
  follows transitive dependencies only out of packages that qualify as gdsfactory10
  libraries; marks `site-packages` installs as `LibrarySource::Venv`
  (`read_only = true`) and editable/path installs as `LibrarySource::Editable`
  (`read_only = false`); reads a PEP 610 `direct_url.json` `file://` URL by
  percent-decoding it, with Windows drive URLs mapped to `C:/...` and UNC
  hosts to `\\host\share\...`; and caches dependency scans by package stamp.
  A dependency can ship testbench JSON with its circuit definitions.
  The scan keeps these templates in `Project::dependencies.testbenches`
  with their import-root-relative paths and qualified DUT names. They are
  separate from the active project's editable `Project::testbenches`.
- **Store paths & deterministic context resolution (`stores_root`, `store_dir`,
  `list_store_dirs`, `resolve_context`).** Each tech-owning library owns
  `<project>/.gdsf/stores/<library-id>/`. `resolve_context` (and
  `Project::resolve_context`) deterministically resolves any target name to
  `ContextResolution::Resolved { library }` or
  `ContextResolution::Ambiguous { candidates, reason }` using only static
  ownership and reachable imports. The same graph accepts in-memory module
  facts and on-demand source paths (`technology::resolve_source`). It walks from
  the requested module, stops at the nearest enclosing boundary on each path,
  canonicalizes re-exports and deduplicates owners. Import cycles terminate.
  Broken exports, export cycles and distinct declarations fail with evidence;
  where nothing contributes a technology the result is generic. Browsing
  defaults and package-wide store summaries never break ties or override
  an individual target. No project TOML field or host callback selects a process.
- **Workspace persistence (`workspace::WorkspaceProjects`).** Stores pinned and
  recent unrelated projects (`path`, `name`, `pinned`) in
  `~/.gdsfactory/projects.json` (overridable via `GDSF_PROJECTS_FILE`).
- **The built-in generic library (`generic_library`, `ensure_generic_library`).**
  A `Library` for `gdsfactory` (kind `TechOwning`, source `Builtin`,
  `read_only`, `store_id == "gdsfactory"`) is appended when a scan did not
  discover the installed package. `open_sources` always appends it, so the
  web build's in-memory project lists `gdsfactory` even though it cannot walk
  the installed package.
- **Precomputed dependency surfaces (`scan_package`, `attach_dependencies`).**
  `scan_package(import_root, pkg_dir, top_name, source)` scans one installed
  package directory into a `DependencyDefinitions` with the venv scan's own
  worker and no `.venv` (the `library-surface` example prints it as JSON).
  `Project::attach_dependencies` merges one: each of its libraries replaces
  the matching entry (or is appended), the definitions are kept in
  `Project::dependencies`, and stores re-resolve; `rescan_sources` carries the
  previous project's `dependencies` across a rescan because they are not in the
  sources. The scan types and `DependencyDefinitions` are serde-serializable,
  so a browser build can ship the SDK's own `gdsfactory` surface as
  `gdsf-surface.json`.

Legacy Mosaic/Livewire `.gsch` files in the source trees are listed, sorted and
root-relative, in `Project.gsch` by filesystem and supplied-source scans. They
are not parsed until import and need not live under `circuits/`. Normal ignored
directories and nested-project boundaries still apply.
