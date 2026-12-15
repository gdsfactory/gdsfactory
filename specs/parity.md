# Parity tracking

How the SDK's distance from pinned gdsfactory9 is recorded, checked and
shown. Each metric has exactly one source; everything else
reads it.

| Metric | Source | Written by |
|---|---|---|
| API surface: what of gdsfactory is ported, partial, removed | `mirror.toml` | `just ledger-mirror` |
| Model divergences: behaviour the SDK changes by design | `docs/migration/divergences/*.md`, one page each | hand |
| Per-cell divergences: which cells may differ, in which check, why | `divergences.toml` | hand |
| The SDK's own build status and timings | the benchmark's CI records in S3 ([`benchmark.md`](benchmark.md)) | `just bench` in CI |
| Ported test results | `ported/tests/LEDGER.md` | `just test-ledger` |

## Per-cell divergences

`divergences.toml` is the only hand-kept list of cells that may differ. Each
`[cells.<name>]` entry has a `kind` (`rounding`, `model`, `netlist`,
`uncomparable`), the `checks` that accept it (`gds`, `netlist`,
`parity`), a one-line `reason` and an optional `page` under
`docs/migration/divergences/`.

- The ported tests do not read it at run time: `just divergences`
  (`scripts/divergences.py`) writes each check's set into a generated region
  of `test_components.py`, `test_netlists.py` and `test_upstream_parity.py`,
  and writes the docs page `docs/migration/divergences/cells.md`.
- `just divergences --check` exits 1 when a region or the page drifts;
  `just docs-gen` runs it.
- Stale entries are caught by the checks themselves:
  `test_components.py::test_gds` and `test_netlists.py::test_netlists` fail with a stale-entry message when an
  accepted cell now matches its reference.

## Interactive triage

`just triage-scan` (`scripts/triage.py scan`) enumerates every cell in
`gf.components` and runs live Rust GDS diffs
(`vendor/gdsfactory-test-data/gds/`) and live netlist structure diffs
(`ported/tests/test-data-regression/`) across the whole library by default,
falling back in one batched `upstream/.venv` subprocess for any cell without a
committed GDS or netlist reference. Results are joined with `divergences.toml`,
`docs/migration/divergences/*.md`, `mirror.toml` (`review`/`pending` items),
and the `skip_test` sets in `ported/tests/components/test_components.py` and
`test_netlists.py`, writing `target/triage.json` (or stdout with `--json`).
The parity check comes from `--parity-log` (default `target/parity.log`), read
when present, so a local scan, the local server and the CI status export show
the same checks given the same inputs; `sources` in the state
(`parity_log_path`, `parity_seed`) names what was read and the dashboard header
shows it as a `parity:` pill (`none` when absent). The benchmark is not a
check: it times only the SDK ([`benchmark.md`](benchmark.md)). `LEDGER.md` is not read by default, and checks that did
not run show as `not_run`; pass `--with-recorded` to overlay the ledger's
failures, or `--no-live` to skip the live scan. Every cell is placed in one bucket:
`needs_decision` (unaccepted GDS, netlist connectivity, parity, or build
failures), `stale`, `accepted`, `decomp` (netlist component-decomposition
differences), `no_ref` (no committed or gdsfactory9 reference
available), or `ok`.

Cells are built bare, except those listed in `scripts/triage_args.toml`: a cell
that takes a required argument (`component_sequence`, `extend_ports_list`,
`straight_piecewise`, ...) or needs a non-default one to build gets its
arguments there, and both sides use them (`build_cell` for the SDK,
`upstream_default_params` for the `upstream/.venv` batch and
`upstream/worker.py`). A `{ __gdsf_component__ = "<name>" }` value, at any
depth, is built with `gf.get_component` on each side. A required argument
alone is therefore never a status-page failure.

`just triage [port]` (`scripts/triage.py serve`, UI in `scripts/triage_ui.html`)
runs the full-library live scan on startup (`--no-live` skips it,
`--with-recorded` overlays recorded snapshots) and serves a local web app on
`127.0.0.1`:

- Visual, netlist and cache requests select a name from the exported component
  library or return 404. Mirror edits select a package source by its exact
  repository-relative name (using `/` on every platform) and resolve the gdsfactory9 symbol from the matching
  decorator. New divergence pages are created exclusively, never overwriting
  an existing file or following a link at the destination.
- Switch between two separate top-level pages in the header: **Cells**
  (`#cells`, cell parity across `All cells`, `Needs decision`, `Stale`,
  `Accepted`, `Decomp`, `No ref`, `OK`, `Test fails`, with `skip_test`
  badges) and **API** (`#api`, all `@mirrors(...)` callables in
  `python/gdsfactory/` grouped into `Review args`, `Type review`,
  `Pending args`, `Removed / Alt`, `Clean`, plus unported `mirror.toml` stubs).
  Each `@mirrors` item shows its local syntax-highlighted signature and
  docstring alongside the corresponding gdsfactory9 (`v9.51.0`)
  signature, docstring, and GitHub source link (AST-resolved from a cached
  `v9.51.0` `.py` tree under `target/triage/upstream-v9.51.0/`), and renders its
  docstring `Example:` as an editable, runnable code cell
  (`POST /api/run-example` locally; Pyodide in static `/status/#api`).
  In local editable mode, `POST /api/mirrors` rewrites `@mirrors(...)`
  decorators directly in source, validating that each disposition fits the
  local and gdsfactory9 signatures (e.g. `adds` only for local-only parameters,
  `review` — optionally carrying a `"<category>: <reason>"` recommendation —
  and `pending`/`removed`/`alternative` for gdsfactory9 parameters, including
  `removed` on parameters still kept in the local signature, `type_divergence`
  for local parameters or `"return"`, and `alternative` targets pointing to real
  local parameters); the UI dropdown restricts each row to the same valid
  choices. `scripts/gen_api_docs.py` (run by
  `just docs-gen`) also generates `docs/api/*.md` with the same ```gdsf
  examples for zensical and `just docs-exec-check`.
- Click any cell to inspect its status across `gds`, `netlist` and `parity`, render GDSFactory / reference-or-oracle / XOR PNGs on demand via
  `gf.plot` (cached under `target/triage/cache/`), view per-layer XOR area,
  IoU, port diffs, and netlist structure diffs (instances, ports, and nets
  against `tests/test-data-regression/test_netlists_<cell>_.yml`), or
  click **Run parity** to launch a randomized Hypothesis sweep for that cell
  (`POST /api/cell/<cell>/parity`, auto-provisioning `upstream/.venv` if needed
  and recording the replayable seed and output).
- Accept, update, or remove entries in `divergences.toml` directly from the UI
  (which re-runs `scripts/divergences.py` to keep the ported tests and
  `cells.md` in sync and re-buckets all cells immediately from the cached live
  scan), or scaffold a new model divergence page under
  `docs/migration/divergences/`.

The local server and the static status page share `triage_ui.html`, so both
modes behave the same in these respects:

- **Deep links.** Selecting an item sets the hash to `#cells/<cell>` or
  `#api/<gdsfactory path>`; loading or changing to such a hash opens it.
- **GitHub issues.** Each cell and `@mirrors` item header has a **New issue**
  link, and each row of the argument, stubs and test-fails tables an
  **issue** link. They open a pre-filled `gdsfactory/gdsfactory`
  `issues/new` page (title, statuses, recorded divergence or signature,
  repro commands, and a link to the item on `/status/`), so no token is
  needed. The `/status/` URL comes from `sources.status_url` in the state
  (`site_url` in `zensical.toml` plus `status/`).
- **Phones.** Below 760px wide the list and the detail are one pane each:
  picking an item shows its detail, and `← List` goes back.

## The API surface

`just ledger-mirror` (`scripts/ledger_mirror.py`, finding the oracle in `upstream/`)
writes `mirror.toml` from `gdsf-mirror`'s required surface
([`gdsf-mirror.md`](gdsf-mirror.md)). `just mirror-surface` and
`just mirror-check` run `gdsf-mirror` against the oracle's gdsfactory. All
three auto-provision `upstream/.venv` if missing.

## Ported test results

`just test-ledger` (`scripts/ledger_tests.py`) runs the deterministic offline
ported suite once in `ported/` (excluding `test_upstream_parity.py`, Hypothesis
seed `GDSF_LEDGER_SEED`, default 0) and writes `ported/tests/LEDGER.md`: a
history row per run (date, commit, pass, fail, error, import error, skip) and
one row per red test with its reason.

## The randomized sweep

`just parity [examples]` auto-provisions `upstream/.venv` if missing and runs
`ported/tests/components/test_upstream_parity.py`:
Hypothesis draws a cell and non-default arguments, builds it in the SDK and in
the oracle, and diffs geometry and ports. `just parity-cell <name>` restricts
the draw to one cell. Extra arguments go to pytest
(`--hypothesis-seed=<seed>` replays a run).

## The status page

The public `/status/` page on the docs site is a read-only static export of
the triage dashboard, built outside zensical by `just status-site`
(`scripts/triage.py export`, default output `status-site/`, ignored by git):

- Live comparisons and static export start fresh worker processes using
  `spawn`. The parent has already opened the SDK store to build components;
  forking would inherit its process-bound LMDB reader slots and could report
  spurious cell errors or abort the dashboard while drawing an XOR.
- `export_static` runs the live all-cells GDS + netlist scan (with batched
  `upstream/.venv` fallback), renders per-cell PNGs (reusing `ours.png` for
  `ref` when geometry is identical) and `data/cells/<cell>.json` in parallel,
  writes `data/state.json`, and writes `index.html` from
  `scripts/triage_ui.html` with `window.TRIAGE_STATIC = true`.
- In static mode, `triage_ui.html` loads `data/state.json` and
  `data/cells/<cell>.json`, hides all mutating controls (`Re-scan all`,
  `Git diff`, `Run parity`, `Re-check`, decision form), and shows a
  read-only recorded-divergence summary card plus a `← Guide` link back to
  `../`.
- `zensical.toml` links `"Parity status"` to `/gdsfactory/status/`, and the
  `Bench & Docs` workflow (`.github/workflows/docs.yml`) runs `bench` and
  `archive-v9` first, then `build` runs a deterministic
  `just parity 1000 --hypothesis-seed=0` sweep, passes
  `--parity-log target/parity.log` into `just status-site`, builds the
  benchmarks page from the commit's record and the S3 history, and copies
  `status-site/` into `site/status/`. `just status` (`scripts/status.py`) remains available to
  generate the Markdown summary report on demand.

## SDK notebooks

`notebooks/` holds standalone SDK notebooks (tutorials and materializer/geometry
explorations) that run against `gdsfactory` alone without the gdsfactory9 oracle.
Their outputs are not committed. `just notebooks-check`
(`scripts/check_notebooks.py`) validates every notebook (imports `gdsfactory`,
no outputs, valid Python syntax, local links resolve) and executes each in a
temporary working directory with a disposable store. `--only <glob>` executes a
subset.

`scripts/gen_notebook_docs.py` (run by `just docs-gen`) renders every notebook
in `notebooks/` into `docs/notebooks/*.md` with executable ```` ```gdsf ````
code blocks and stages referenced sidecar data files (such as
`spine_catalogue.json`) into `docs/assets/notebooks/`. The browser runtime
(`docs/javascripts/gdsf-exec.js`) preloads declared sidecar files into Pyodide's
working directory and lazily loads `matplotlib` (capturing `plt.show()` PNGs)
when a page imports it, so every notebook cell executes in WebAssembly.
`just docs-exec-check` verifies `docs/guide/*.md`, `docs/notebooks/*.md`, and
`docs/api/*.md` natively.
