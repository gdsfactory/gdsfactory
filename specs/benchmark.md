# Benchmark

The performance evidence for the SDK: its own timings, tracked over history.
It lives beside the SDK because the workload is the SDK's own component
library, `gdsfactory.components`. It times only gdsfactory10; a regression is a change
against an earlier record, never a comparison with another package.

## The harness

`bench/` is a uv project (`bench/pyproject.toml`) holding the harness — the
local `gdsfactory` extension and pandas for the frozen-clock trick — plus:

- `bench/bench.py` — the benchmark and its `compare` mode.
- `bench/bench_compose.py` — the `compose` scenario's top-level cells.
- `bench/bench_gate.py` — the advisory pull-request gate's record comparison.

The benchmark does not use the gdsfactory9 oracle (`upstream/`); that serves the
parity tests ([`parity.md`](parity.md)).

The workload is `gdsf_cells()`: every cell in `gdsfactory.components`, keyed by
its registered name. `dir(gdsfactory.components)` names every export and
`getattr` imports the category that declares one, so it both lists the library
and loads it.

## Scenarios

First every selected cell is built once with its default arguments. A cell
that raises (a required argument without a default, say) is recorded as a
build `error` with the exception as its reason and is not timed; every other
cell is `ok`. Then, for the `ok` cells: `import` (empty and warm store),
`cells` (cold and hit, per cell), `library` (one build of every cell), `rerun`
(a new process over a store an earlier process filled), `compose` (a new
top-level cell over `--compose` references to the cached cells) and `compose
rerun` (the same in a new process). Each scenario runs with the store on disk
(`target/bench/`, the headline) and in RAM (`/dev/shm`, skipped with
`--no-ram`). Records carry the samples; reports show medians.

## Records

A record is a JSON object:

- `revision`, `dirty`, `date`, `python`, `machine`, `ci`, `gdsf_version`,
  `stale_extension`, `repeats`, `hits`;
- `storages`: per store kind (`disk`, `ram`), its path and filesystem;
- `build`: per cell, `{"status": "ok"}` or
  `{"status": "error", "reason": ...}`;
- `scenarios`: per scenario, samples keyed `gdsf/<kind>` (`import` adds
  `/empty` or `/warm`; `cells` nests them per cell; `compose` and
  `compose_rerun` also carry `references` and `children`).

`stale_extension` reports a Rust source newer than the loaded extension,
checking the root binding's `src/` and the `gdsf-sdk`, `gdsf-db`, and
`gdsf-types` source trees. This timestamp heuristic warns about stale builds;
it is not a substitute for rebuilding after changes to other build inputs.

Records from before the benchmark timed only the SDK also hold gdsfactory9
timings, an equivalence map and `storages` as a list. Every reader
(`bench-compare`, the gate, `scripts/status.py`, `scripts/bench_site.py`)
reads only the `gdsf/...` timings, so those records stay in the history and
their other entries are ignored.

A record is written to `benchmarks/<commit>[-dirty].json`, a scratch file that
is not tracked. CI publishes records: a `main` run uploads its record to the
S3 prefix named by the `BENCH_S3_PREFIX` repository variable, and that prefix
is the source of truth (unset, CI neither uploads nor gates); `latest.json` beside them is a copy of the newest `main` record for
the gate, a pointer rather than a record. A developer's local run stays scratch
and does not upload. The gate's baseline is read from the prefix by the
workflow, and `bench-compare` is run against records the caller has synced
from it (`aws s3 sync`).

## The benchmarks page

The public `/benchmarks/` page on the docs site is a standalone static
dashboard built outside zensical by `just benchmarks-site`
(`scripts/bench_site.py`, UI in `scripts/bench_site_ui.html`, output
`benchmarks-site/`, ignored by git):

- Reads every record in `--records` (default `benchmarks/`, skipping
  `latest.json`), sorted chronologically, and writes `data/benchmarks.json`
  plus `index.html`.
- Shows the latest summary table (scenario, disk and RAM previous/latest/Δ),
  interactive SVG grouped bar charts of disk and RAM time per headline
  scenario (`import`, `library`, `rerun`, `compose`, `compose_rerun`,
  `cells_cold`, `cells_hit`) with a platform filter, the cells that failed to
  build in the latest record with their reasons, and a searchable per-cell
  timing table (disk and RAM, cold and hit) for the latest run.
- In CI (`.github/workflows/docs.yml`), `build` (after `bench` and
  `archive-v9`) syncs all
  historical records from S3, overlays the commit's fresh record, builds
  benchmarks-site/`, and copies it into `site/benchmarks/`.

## The gate

`bench/bench.py --cells-from <record>` skips the build pass and times the
cells a prior record timed (its `scenarios.cells` keys that the library still
has), so the pull request's record and the baseline time the same workload and
the gate fits in CI. `bench/bench_gate.py` warns when a summary row (import
empty and warm, library, rerun, compose, compose rerun) is more than 20%
slower than the newest `main` record; it never fails the pull request.

## Recipes and CI

`just bench`, `just bench-compare`, `just bench-fast` and `just bench-test`
run the harness. The core's CI (`.github/workflows/`) carries the pull-request
gate (`bench-gate.yml`) and the full benchmark on `main` (`docs.yml`); both
use the shared mbx build cache and neither sets up the gdsfactory9 oracle.
`just status` (`scripts/status.py`) reports the latest record's library build
time, its change over a week, and the cells that do not build.
