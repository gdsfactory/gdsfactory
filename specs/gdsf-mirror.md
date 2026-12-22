# `gdsf-mirror` crate

Path: `crates/gdsf-mirror`. A UI-free Rust library with a `gdsf-mirror` binary.

Checks that the SDK's Python tree mirrors the pinned gdsfactory9 package. It
reads both trees with ruff's parser and never imports either, so kfactory and
klayout are never touched.

## Surface

`surface(root)` walks a package and returns, per root-relative, `/`-separated
module path, a `Module`:

- `defined` — every public top-level `def`/`class`/assignment, with no
  `__all__` filter;
- `refused` — kfactory/klayout-origin names the module explicitly re-exports
  (in its `__all__`, or — for an `__init__.py` or `typings.py` — any top-level
  binding), each with its origin;
- `bound` — every public top-level name, imports included;
- `required` — `defined` plus `refused`, plus (for an `__init__.py` or
  `typings.py`) the module's gdsfactory-internal re-exports, so `gf.Component`
  and friends exist at the root.

Only top-level statements count: an import nested in an `if TYPE_CHECKING:`
binds nothing here. `containers.py` and `samples/` are excluded.

The `components/` and `component_functions/` trees are scoped to their
**public cell surface**: a leaf module there requires a name only when one of
the tree's package `__init__.py` modules re-exports it (its `__all__`, or an
explicit import), so `gf.components`/`gf.c.<name>` is what has to exist and
a module-level helper nobody re-exports is an implementation detail. Every
other module requires its own public definitions the usual way.

## Check

`check(gdsfactory_root, gdsf_root)` reports:

- a gdsfactory9 module with no gdsfactory10 module at the same path (`missing_files`);
- a required name neither bound in the mirrored module, nor named in its
  literal top-level `__all__`, nor recorded as removed there by a top-level
  `removed(module, name, …)` call (`missing_names`). The checker expands starred names in `__all__`
  from preceding literal lists, tuples, sets and dictionary keys. This is a
  re-export declaration even when the module resolves the name lazily (a PEP
  562 `__getattr__`), which is how `gf.components`, `gf.component_functions`
  and their category packages keep their surfaces while importing only the
  module a name needs;
- a refused name not bound in its one canonical home — `gdsfactory/kf.py`,
  `gdsfactory/kdb.py` or `gdsfactory/kcl.py` (`missing_refused`);
- a parameter of a `@mirrors`-decorated callable with no declared disposition
  (`param_issues`): a gdsfactory9 argument must be accepted by gdsfactory10, an
  `alternative`, `pending`, `removed` or `review` (a sequence or a mapping of
  argument -> recommendation & reason), and a gdsfactory10 parameter must be
  shared, `adds`, or an `alternative` target. `type_divergence` maps a local
  parameter name (or `"return"`) to a type-divergence review note; any key not
  in the local signature (other than `"return"`) is reported as stale. A stale
  declaration — one naming a parameter that no longer exists — is reported too,
  and so is a mirrored gdsfactory10 callable that takes `**kwargs`
  (`takes **kwargs`);
- an implemented mirrored callable whose named parameters differ from
  gdsfactory9's but which carries no `@mirrors` (`undecorated`); one with the
  same named parameters is API-compatible as far as this sees and needs none;
- a component-library signature divergence (`signature_issues`): `gdsfactory9 − gdsfactory10` is a `pending argument` (not implemented yet, the
  backlog — not an error); `gdsfactory10 − gdsfactory9` is an `extra argument` unless the
  name is in `COMPONENT_VOCABULARY` (`cross_section`, `taper_cross_section`,
  `name`) or gdsfactory9 declares `**kwargs`; and a public function's parameters
  differing between `components/<path>.py` and `component_functions/<path>.py`
  is a `components/component_functions mismatch`. Only `extra argument` and
  the mismatch fail. A gdsfactory10 `**kwargs: Unpack[T]` contributes `T`'s fields as
  accepted names, and a `_`-prefixed parameter is an injected factory and is
  ignored. The two trees are exempt from the `undecorated` check above — this
  is their signature rule.

What a callable **accepts** is resolved statically, in both trees, from its
`@mirrors` path (else the same name at the same module path):

- a top-level `def` accepts its named parameters;
- a name imported into the module (a re-export, absolute or relative) accepts
  what its origin accepts, followed through submodules and package
  `__init__.py` re-exports;
- an alias — `x = f`, `x = partial(f, …)` or `x = CellAlias(f, …)` — accepts
  what `f` accepts;
- a gdsfactory9 `def` with `**kwargs` also accepts what each callee it forwards
  `**kwargs` to accepts, less the callee's parameters it already fills
  positionally or by an explicit keyword in that call. A callee that is itself
  one of the function's parameters is not followed.

When a function has multiple declarations, only the last definition supplies
the runtime signature; `@overload` variants do not contribute extra keywords.
A name the trees do not define (a kfactory or klayout origin) is not resolved,
so its callable is not checked. A gdsfactory10 callable never forwards `**kwargs`, so a
gdsfactory10 parameter is compared by its own name only; the `undecorated` check
resolves both sides the same way. When gdsfactory9 has open `**kwargs`,
fields contributed solely by annotating that bag with `Unpack` are not new
runtime parameters. Explicit names and missing arguments still count. The component trees use the same resolution, so a
`CellAlias` component is compared with the arguments of its target.


`gdsfactory/__init__.py` re-exports `components`, `component_functions`,
`containers` and the `c = components` alias; those four are declared
exceptions (`NOT_MIRRORED`) and are not required at the root (their modules are
still mirrored, and `gf.components`/`gf.component_functions` are checked
like any other tree).

The binary prints the report and exits non-zero when it is incomplete:

```text
gdsf-mirror surface  <gdsfactory-root>
gdsf-mirror required <gdsfactory-root>
gdsf-mirror check    <gdsfactory-root> <gdsf-root>
```

`required` prints every required `(import path, name)`, tab-separated — the
surface the disposition ledger (`just ledger-mirror`) enumerates.

`just mirror-surface` and `just mirror-check` pass the pinned gdsfactory9 path
from the root environment. The check is the assurance that the mirror has not
drifted by omission.

## Scaffold

`scaffold(gdsfactory_root, gdsf_root)` is a **create-only** bootstrap for the
mirror: for each gdsfactory9 module the gdsfactory10 tree lacks, it writes a stub
module — a Rust re-export where `_gdsf` provides the name, else `@stub`. It
never overwrites an existing file, and, so it can never seed a duplicate stub
over an implementation, a name the gdsfactory10 tree already binds somewhere is
**re-exported from that existing home** instead of stubbed; a name bound in
more than one place is left as a `TODO` comment for a human.
`gdsf-mirror scaffold <gdsfactory-root> <gdsf-root>`.

## Dependencies

- `ruff_python_parser` and `ruff_python_ast`: ruff's parser and syntax tree,
  the same used by `gdsf-scan`.
- `walkdir`.

## The disposition ledger

The module map is complete and the checker is all-zero. `just ledger-mirror`
(`scripts/ledger_mirror.py`) generates `mirror.toml` at the repository root from
this crate's own required surface ([`parity.md`](parity.md)): every
required name gets exactly one status, and never `skipped`:

- **fully-ported** — implemented, every gdsfactory9 parameter accepted under its
  own name;
- **semi-ported** — implemented, with gdsfactory9 arguments the `@mirrors`
  declaration marks `pending`, `removed`, `review`, or redirects as an
  `alternative`;
- **pending** — a live `@stub`; gdsfactory10 means to build it, it is not built;
- **review** — a live `@stub` whose port needs a maintainer's decision: the
  subsystem is deferred, a dependency is missing, or the model has to be
  chosen. The note names what it needs (see `work.md`);
- **removed-with-alternative** — gdsfactory10 does not carry it, and the refusal
  names a replacement (the refused kfactory/klayout namespaces);
- **removed** — gdsfactory10 does not carry it, and there is no replacement.

The **review** names are the decision queue: `work.md` slices them, each with
one of the maintainer's decisions — port, expose the Rust model, build a new
subsystem, or remove. The slices are, at the time of writing:

- **S1** remove gdsfactory9's CLI, installers and watcher (gdsfactory10 has its own);
- **S2–S5** build the **PDK** and the **layer stack / views / processes**, with
  `gf.gpdk` and `gf.generic_tech` aliased onto the demo project for now;
- **S6** the KLayout DRC/LVS runners;
- **S7–S9** expose the Rust **schematic**, **netlist** and `.pic.yml` importer;
- **S10–S13** labels, `write_cells`, `difftest`, pins;
- **S14–S17** the `Path` model, the deferred routers, export, and the
  geometry helpers;
- **S18–S19** cross-section presets and the port selectors/renamers;
- **S20** the root re-exports and remaining modules.
