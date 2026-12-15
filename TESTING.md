# Testing

One-time setup for reference layouts:

```sh
git submodule update --init vendor/gdsfactory-test-data
```

## Which suite should I run?

Start with `just test`. The root [`tests/`](tests/) suite includes the v9
regressions ported to the SDK, including default component GDS, netlists,
settings and routing. These run in correctness CI.

[`ported/tests/`](ported/tests/) keeps cases that still need the separate
compatibility environment or document differences from v9. Many are skipped
by design. Its [ledger](ported/tests/LEDGER.md) counts **only those remaining
cases**, not all tests ported from v9. Use `just parity` for randomized
comparisons with the pinned v9.51.0 implementation.

## Day-to-day commands

| Command | What it runs | Notes |
| --- | --- | --- |
| `uv run --locked ruff check` | Python lint, import order and function annotations (no `Any` outside stubs) | Also enforced by pre-commit alongside `ruff format` |
| `uv run --locked ty check` | Python type checking, including notebooks and the extension stub | CI checks for new diagnostics against [`ty-baseline.json`](ty-baseline.json); see [testing policy](specs/testing.md) |
| `just test` | Rust workspace (`cargo test --workspace`) + Python SDK tests (`tests/`) | Rebuilds `gdsfactory` before running pytest; pass pytest args after `just test` |
| `just test-ported` | Remaining v9 compatibility cases (`ported/tests/`) | Deterministic and offline (excludes gdsfactory9 parity fuzzing); filter with `-k <cell>` |
| `just parity` | Randomized non-default argument sweep against pinned gdsfactory9 | Auto-provisions `upstream/.venv` if missing; use `just parity-cell <name>` for one cell |
| `just bench` | Timing benchmark of the SDK over every cell in `gdsfactory.components`, compared with earlier records | Records cells that do not build with their defaults; filter with `--only <name>` |
| `just triage` | Local web dashboard over all cells (`http://127.0.0.1:8787`) | Runs live GDS + netlist diffs across all cells on startup; lets you inspect diffs and update `divergences.toml` + synced tests directly |

For focused Rust runs:

```sh
cargo test -p <crate>
cargo clippy --workspace --all-targets
```

## Triage (`just triage`)

`just triage` scans every cell in `gf.components` live against the committed
reference GDS (`vendor/gdsfactory-test-data/gds/`) and recorded netlists
(`tests/test-data-regression/`), without mixing in stale `LEDGER.md`
snapshots (pass `--with-recorded` to overlay those, or
`--no-live` to skip the live scan).

- Accepting, updating, or removing an entry in the UI writes `divergences.toml`
  and automatically syncs the skip sets in `tests/components/` and `ported/tests/components/`
  and `docs/migration/divergences/cells.md` (same as `just divergences`).
- Click **Run parity** on any cell to run a randomized Hypothesis parity sweep
  for that cell on demand (auto-provisions `upstream/.venv` if needed and shows
  the replayable seed and output).
- Use `just triage-scan` (or `just triage-scan --json`) to run the same scan
  without starting the web UI.

## Ledger

- `just test-ledger` runs the deterministic ported suite and rewrites
  `ported/tests/LEDGER.md`.

The full inventory of suites and fixtures is in
[`specs/testing.md`](specs/testing.md) and [`specs/parity.md`](specs/parity.md).
