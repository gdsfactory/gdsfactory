# Testing

Every crate's tests live in the crate: unit tests beside the code
(`#[cfg(test)]`), integration tests under `tests/`, and data under
`tests/fixtures/` or `tests/data/`. Nothing reads outside the repository.

## Continuous integration

`.github/workflows/test.yml` runs on every pull request, merge-queue group,
push to `main`, and manual dispatch. It is also reusable: the release workflow
calls it on the exact commit for tag and manual validation runs. On Linux it
runs the locked Rust
workspace tests, the Python SDK suite on Python 3.12 and 3.14 (rebuilding the
extension from the checkout), and all pre-commit hooks. Both test jobs
initialise the reference-data submodule; none requires repository secrets.
The pinned Rust toolchain comes from `rust-toolchain.toml`.

Pre-commit runs Ruff format on Python files, type stubs and notebooks. It
excludes `vendor/` and `python/gdsfactory/_gdsf.pyi` so that the committed
extension stub matches the Rust generator's output.

The final `correctness` check succeeds only if all jobs succeed; failures,
cancellations and skipped prerequisites fail the gate. Branch rules should
require this check instead of the legacy `test_code (...)`,
`test_code_coverage`, and `test_samples` checks. This workflow does not run
the ported/parity suites, benchmarks, docs, or macOS/Windows tests.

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

The `gdsfactory` package's tests are `tests/` (pytest). From
the repository root:

```sh
just test                       # cargo test --workspace + uv run --reinstall-package gdsfactory pytest
uv run --reinstall-package gdsfactory pytest
```

`--reinstall-package gdsfactory` rebuilds the extension, which uv would otherwise
serve from its cache. The committed type stub is checked as described in
[`gdsf-python.md`](gdsf-python.md), "Type stubs".

## The ported gdsfactory suite

The root `tests/` suite runs ported SDK regressions, including the default
GDS, netlist and settings checks. `ported/tests/` retains the remaining
compatibility cases, many skipped with a reason, in a separate environment:

```sh
just test-ported            # deterministic offline suite (ignores test_upstream_parity.py)
```

The separate environment includes kfactory and KLayout. The command excludes
`tests/components/test_upstream_parity.py` so results do not depend on whether
`upstream/.venv` is installed; randomized gdsfactory9 parity runs separately via
`just parity` (which auto-provisions `upstream/.venv`). The cells
allowed to differ come from `divergences.toml` (and `test_gds`/`test_netlists`
fail if a listed cell now matches its reference). `just test-ledger` records
only the remaining deterministic cases in `ported/tests/LEDGER.md`.
`just triage` opens the live local triage UI
([`parity.md`](parity.md)).
