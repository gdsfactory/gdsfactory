# Testing

Every crate's tests live in the crate: unit tests beside the code
(`#[cfg(test)]`), integration tests under `tests/`, and data under
`tests/fixtures/` or `tests/data/`. Nothing reads outside the repository.

## Continuous integration

`.github/workflows/test.yml` runs on every pull request, merge-queue group,
push to `main`, and manual dispatch. It is also reusable: the release workflow
calls it on the exact commit for tag and manual validation runs. On Blacksmith runners it tests the locked Rust workspace and the rebuilt
Python 3.12 SDK on Linux, Apple Silicon macOS and Windows. Linux also runs the
Python 3.14 suite. Pull requests and merge-queue groups run only the Linux
legs with Python 3.12: the macOS and Windows legs on every PR push were most
of the CI bill. Pushes to `main` (where a newer push cancels the older run),
manual dispatches on any branch, and the release's call run the full matrix.
Both matrices initialise the reference-data submodule and use the mbx Cargo
shim backed by the Actions cache (served from Blacksmith's colocated cache on
Blacksmith runners); neither requires repository secrets or AWS OIDC.
Post-merge pushes to `main` run on Blacksmith flex scheduling
(`;scheduling=flex`), while pull requests, merge groups, manual dispatches and
release calls run on standard runners. Prek runs separately. Every job
in these workflows runs on Blacksmith, including the required `correctness`
gate, `prek`, the docs archive and deploy jobs, and the release control
jobs. The only GitHub-hosted leg is the `x86_64-apple-darwin` wheel smoke
test, which needs `macos-15-intel`; Blacksmith's macOS runners are Apple
Silicon only.
The pinned Rust toolchain comes from `rust-toolchain.toml`.

Prek checks file integrity, merge conflicts, private keys, Python debug
statements, structured files, whitespace, spelling in prose, workflow syntax
(including the Blacksmith runner labels) and workspace Rust formatting.
Circuit templates are not plain YAML before Jinja processing.

Hooks run in priority groups. Read-only checks and linters share the first
group and run in parallel. Hooks that rewrite files each have their own
priority, ordered as notebook stripping, Python formatting, end-of-file fixing
and trailing-whitespace cleanup.

Prek runs `ruff check` and `ruff format` on Python files, type stubs and
notebooks. Both exclude `vendor/` and `python/gdsfactory/_gdsf/` so that the
committed extension stub matches its generator. Ruff checks syntax, Pyflakes,
import order, unused `noqa` directives and function annotations, including tests
and fixtures. Explicit `Any` is confined to the generated extension stub and
the `kdb.py` and `kf.py` compatibility stubs. Ruff checks signatures with `ANN401`
and bans `typing.Any` and `typing_extensions.Any` with `TID251` so aliases
and nested annotations cannot bypass the signature rule. A test of inference without an annotation
leaves its input unannotated on purpose.

The Linux Python 3.12 job also runs `uv run --locked ty check` with the SDK's locked
dependencies. It checks the repository, including notebooks and the generated
stub, excluding `vendor/`. `ty-baseline.json` records individual outstanding
diagnostics rather than exempting whole files or rules. When fixing one, run
`uv run --locked ty check --update-baseline` and review the diff for removals;
do not refresh the baseline to accept new errors.

The final `correctness` check requires both matrices, prek and the
documentation check. A failed, cancelled or skipped prerequisite fails the
gate. The docs check regenerates the guide, checks for drift, builds the site
in strict mode without staging the browser wheel and runs notebooks and
executable examples natively. Both the browser and the checker register the
page as a Python module so factories can resolve by qualified name.

Each SDK job saves JUnit even on test failure. On PRs and pushes to main,
the Linux 3.12 pytest-cov and separate cargo-llvm-cov Cobertura reports go
to Codecov, which also receives JUnit results.
The reporting job alone
requests the OIDC write access Codecov's keyless upload uses. Coverage has
no minimum threshold and neither the instrumented Rust job nor external
uploads gate correctness. The ported/parity suites and benchmarks are separate.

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

The component-function regression walks `component_functions.__all__`. It
compares evaluated annotations, argument order, defaults and docstrings with
`gf.components`, checking that wrappers supply required keyword-only dependencies
rather than comparing those injected arguments to user-facing settings.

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
