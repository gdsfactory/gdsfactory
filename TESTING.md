# Testing

One-time setup for reference layouts:

```sh
git submodule update --init vendor/gdsfactory-test-data
```

## Day-to-day commands

| Command | What it runs | Notes |
| --- | --- | --- |
| `just test` | Rust workspace (`cargo test --workspace`) + Python SDK tests (`tests/`) | Rebuilds `gdsfactory` before running pytest; pass pytest args after `just test` |
| `just test-ported` | Ported gdsfactory suite (`ported/tests/`: default-arg GDS, netlists, settings, routing) | Deterministic and offline (excludes upstream parity fuzzing); filter with `-k <cell>` |
| `just parity` | Randomized non-default argument sweep against pinned upstream gdsfactory | Auto-provisions `upstream/.venv` if missing; use `just parity-cell <name>` for one cell |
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
(`ported/tests/test-data-regression/`), without mixing in stale `LEDGER.md`
snapshots (pass `--with-recorded` to overlay those, or
`--no-live` to skip the live scan).

- Accepting, updating, or removing an entry in the UI writes `divergences.toml`
  and automatically syncs the generated skip sets in `ported/tests/components/`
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
