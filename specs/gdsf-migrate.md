# gdsf-migrate

The mechanical stage-0 scaffolder: the deterministic first-pass edits a
gdsfactory9 → gdsfactory10 migration needs, the spots it refuses, and the gate.

It sits beside `gdsf-scan`/`gdsf-project` and depends on them (ruff's parser for
the AST, project shape); it does **not** touch the store. The same logic serves
the agent, a person and CI.

## `run(root, options) -> Report`

`Options { check, store, realize }`:

- `check` — analyze and edit nothing: the report lists what *would* change.
- `store` — the store the realize check writes to, `<root>/.gdsf` by default.
- `realize` — the cell the realize check builds; the package's first pcell by
  default.

`Report { root, package, check, applied, needs_judgement, gate, error }` with
`Report::passed()` true when the gate holds.

## The edits (`edits`)

Each is a byte span and its replacement; applying them is a splice, so nothing
outside the matched construct is touched.

- **Route engine imports.** `import kfactory as kf` → `import gdsfactory.kf as
  kf`, `import klayout.db as kdb` → `import gdsfactory.kdb as kdb`, and the
  `from kfactory import X` / `from klayout.db import X` forms. A bare
  `import kfactory` keeps its binding (`import gdsfactory.kf as kfactory`).
  A dotted import without an alias (`import klayout.db`, for example)
  binds the package, not the imported submodule. The tool leaves that
  entire import statement untouched and reports the need for an explicit
  alias and updated uses. Splitting `from kfactory import Pin, kdb` keeps
  both bindings in the same indented or inline suite.
  `from gdsfactoryplus.core.shared import X` → `from gdsfactoryplus import X`:
  the legacy extension package's import root moved in
  Only the modules the SDK ships a stub for route; `kfactory.decorators`,
  a relative engine import, or any other `klayout.*` are **gaps**.
  Wildcard engine imports are left for an explicit choice of names.
  A direct import from `klayout.db` or `kfactory.kdb` routes only if every
  member is a supported value constructor (`Box`, `Point`, `Polygon`,
  `Trans` and their `D` variants). Otherwise the statement stays intact
  and each unsupported member is reported at its own line. Direct imports
  already pointing at `gdsfactory.kdb` get the same check. This is not
  an analysis of attribute uses after a module import.
- **Flag transform units at the call.** Nonempty `Trans` and `DTrans`
  calls reached through top-level absolute imports of `klayout.db`,
  `kfactory.kdb` or `gdsfactory.kdb` (including aliases) get a
  `needs_judgement` entry before and after import routing. KLayout uses
  quarter turns and integer `Trans` displacements are DBU; the SDK uses
  degrees and microns. Two arguments can also select a different overload.
  The hint is syntactic, not scope or type inference; arguments stay intact.
- **Keep the model stack out of the root import.** In the package's
  `__init__.py`, a `from <package> import <module>` whose submodule source
  references `metadata_for` (it registers model/provider metadata at import)
  drops that module. Under gdsfactory10 those providers raise during
  `import <package>`, so the gate cannot pass until they are off the import
  path; the model stage owns the registration.
- **Add the PDK's third-party dependencies.** Every top-level module the
  package imports that is not the project, the SDK, the engines, or the standard
  library is added to `[project].dependencies` under its normalized name
  (`cachetools`). gdsfactory was providing them transitively, so `uv sync`
  drops them with it — the list is exactly what the package imports.
- **Relocate a private gdsfactory name the package defines.** A
  `from gdsfactory.… import _name` whose private `_name` the package defines at
  module level imports it from that module instead (`from <pkg>.tech import
  _name`). A private name with no local home is left for stage 1.
- **Drop the `Pdk` model fields.** A `Pdk(...)` / `IntelPdk(...)` call loses its
  `models=` and `model_cards=` keyword arguments — gdsfactory10's `Pdk` rejects the
  keywords, and the model stage owns the values.
- **A `LayerViews(path)` is left alone.** The constructor reads the file itself,
  detecting YAML, JSON or KLayout `.lyp` ([gdsf-python](gdsf-python.md)), so
  gdsfactory 9 source needs no `from_yaml`/`from_lyp` rewrite.
- **Add `from __future__ import annotations` where a stub is annotated.** An
  annotation is evaluated at import, so `def f() -> kf.kdb.Region` raises under
  gdsfactory10 even though the line never runs. A module whose annotations name a
  `kfactory`/`klayout`/`gdsfactory.kf`/`gdsfactory.kdb` binding gets the future
  import (PEP 563) inserted after its docstring; an annotation already written as
  a string is left alone.
- **Remove a stale `__init__*.so`.** A compiled `<package>/**/__init__*.so`
  shadows the edited `.py`; it is deleted.
- **Upgrade the SDK dependency.** In `pyproject.toml`'s
  `[project].dependencies` and every `[project.optional-dependencies]` group,
  unversioned and clearly legacy `gdsfactory` requirements become
  `gdsfactory>=10.0.0rc2`, explicitly allowing the v10 prerelease rather than
  letting `uv sync` reinstall the old SDK. Extras, environment markers and
  comments survive. `pep440_rs` parses and compares the version specifiers:
  constraints expressed entirely in pre-v10 versions (also `<10`, which
  excludes v10 prereleases under PEP 440) are replaced. Modern requirements,
  including higher pins and epochs, and direct wheel/VCS references are left
  alone. Mixed or ambiguous modern constraints (`>=9,<11`, `!=10.*`) and
  unparseable specifiers are conservatively left unchanged, not downgraded.
  The legacy `gdsfactoryplus` distribution is still removed; unrelated names
  and tables are untouched. The `upgrade-sdk-dependency` report entry carries
  newline-separated `old -> new` / `remove old` descriptions in `replacement`,
  only for requirements actually changed. Check mode returns the same changes
  without writing, and a second run makes no dependency changes.

Anything routed by neither is a `needs_judgement` entry: `{ file, line, reason }`
(an unroutable engine import). The tool never guesses
— refusing is the point.

## The gate (`gate`)

`run` finishes with the three stage-0 checks, run in the project's interpreter
(`<root>/.venv/bin/python`, else `python3`) as one Python snippet, because
importing Python is the one thing Rust cannot do:

- **`import`** — `importlib.import_module(package)`; on failure the check is
  false, `import_error` is the one-line `type: message`, and `import_traceback`
  is the full Python traceback, so the failing file and line is in the report.
- **`tech`** — `_gdsf.declaration_module(root, <package dir>, "LayerMap")`, then
  the map it names: `{ module, name, layers, own }`, `own` false for the SDK's
  `gdsfactory.gpdk`.
- **`realize`** — `gdsfactory.realize(root, store, definition, {})`, its cell
  name. `realize_definition` is the definition it built (the one `--realize`
  named, else the package's first pcell), whether it passed or failed; on
  failure `realize_error` is the one-line `type: message` and
  `realize_traceback` is the full Python traceback, as for `import`.

`gate::passed` is import **and** own tech **and** realize.

## Exposure

- **A host command** — a host can expose `migrate {root?, check?, realize?}`
  and apply the edits **in-process** via `gdsf_migrate::run`, returning the
  report, so a migration needs no project virtualenv and no `gdsf` CLI. The
  gate still drives the project's
  interpreter — that is the one thing Rust cannot do in-process.
- **`gdsf-python`** — `gdsfactory._gdsf.migrate(root, check, store, realize)`
  returns the report as JSON, for the project's own interpreter.
- **A command line** — `gdsf migrate <root> [--check] [--store …]
  [--realize …]` prints the report, for a human; it is a separate distribution
  that dispatches into this crate.

## Idempotence

A second run is a no-op: the routed imports and rewritten calls no longer match,
and the stale artifacts are gone. Re-verification is therefore cheap.
