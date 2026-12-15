# Testing

Every crate's tests live in the crate: unit tests beside the code
(`#[cfg(test)]`), integration tests under `tests/`, and data under
`tests/fixtures/` or `tests/data/`. Nothing reads outside the repository.

## Rust

```sh
cargo test --workspace          # every crate
cargo test -p gdsf-types        # one crate
cargo clippy --workspace --all-targets
```

The GDS-reading tests in `gdsf-types`, `gdsf-db`, `gdsf-sdk` and `gdsf-render`
read the reference layouts in `vendor/gdsfactory-test-data/gds/`, so the
submodule must be initialised ([`vendoring.md`](vendoring.md)).

Fixtures that stand in for a whole project are snapshots:
`gdsf-project/tests/fixtures/demo/` is a copy of a sample project (its
`pyproject.toml` and `demo/` package; the scan tests pin its counts), and
`gdsf-picyml` and `gdsf-schematic-adapters` each carry the same corpus of
`.pic.yml` circuits under `tests/fixtures/circuits/`.

## Python

The `gdsf` package's tests are `tests/` (pytest). From
the repository root:

```sh
just test                       # cargo test --workspace + uv run --reinstall-package gdsf pytest
uv run --reinstall-package gdsf pytest
```

`--reinstall-package gdsf` rebuilds the extension, which uv would otherwise
serve from its cache. The committed type stub is checked as described in
[`gdsf-python.md`](gdsf-python.md), "Type stubs".

## The ported gdsfactory suite

`ported/tests/` is the ported gdsfactory suite against the SDK,
run in the `ported/` test environment:

```sh
just test-ported            # deterministic offline suite (ignores test_upstream_parity.py)
```

It diffs layouts through kfactory and klayout, and reads the same
`vendor/gdsfactory-test-data/gds/` references as the Rust tests. It excludes
`tests/components/test_upstream_parity.py` so results do not depend on whether
`upstream/.venv` is installed; randomized upstream parity runs separately via
`just parity` (which auto-provisions `upstream/.venv`). The cells
allowed to differ come from `divergences.toml` (and `test_gds`/`test_netlists`
fail if a listed cell now matches its reference); `just test-ledger` records a
deterministic run in `ported/tests/LEDGER.md`, `just parity` runs the randomized
sweep against the oracle, and `just triage` opens the live local triage UI
([`parity.md`](parity.md)).
