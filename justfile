# The open core's task runner. The benchmark lives here;
# everything else is Cargo and uv.

set minimum-version := '1.55.0'
set default-list
set unstable
set lists

# ---------------------------------------------------------------------------
# Setup

# `target` points into `~/.cache/mbx/targets/...`; when `mbx gc` prunes that
# cache directory the symlink is left dangling, and maturin then fails to
# create `target/wheels` with "File exists (os error 17)" (mkdir hits the
# dangling name as EEXIST, then stat follows it nowhere).

# Create or refresh the full root environment: all extras, all dependency groups.
[group('setup')]
[unix]
venv:
    @if [ -L target ] && [ ! -d target ]; then mkdir -p "$(readlink target)"; fi
    uv sync -v --all-extras --all-groups --upgrade --force-reinstall

# Create an ipykernel
ipykernel:
    uv run python -m ipykernel install --user --name `basename ${PWD}`

# Create or refresh the full root environment: all extras, all dependency groups.
[group('setup')]
[script('powershell.exe')]
[windows]
venv:
    $ErrorActionPreference = 'Stop'
    $link = Get-Item -LiteralPath target -Force -ErrorAction SilentlyContinue
    if ($null -ne $link -and $link.LinkType -and -not (Test-Path -LiteralPath target)) {
        $dest = @($link.Target)[0]
        if ($dest -and -not (Test-Path -LiteralPath $dest)) {
            New-Item -ItemType Directory -Force -Path $dest | Out-Null
        }
    }
    uv sync -v --all-extras --all-groups --upgrade --force-reinstall
    exit $LASTEXITCODE

# Fetch the reference layout submodule the Rust tests read.
[group('setup')]
init:
    git submodule update --init --recursive vendor/gdsfactory-test-data

# Sync the root and ported test environments from the working tree.
[group('setup')]
sync-test-envs:
    uv sync --reinstall-package gdsfactory
    uv sync --project ported --reinstall-package gdsfactory --group test

# ---------------------------------------------------------------------------
# Tests

# Run the open core's tests: the Rust workspace and the Python SDK suite.
[arg('args', help='extra arguments passed to pytest')]
[group('test')]
test *args:
    cargo test --workspace
    uv run --reinstall-package gdsfactory pytest {{ quote(args) }}

# Run the Python SDK suite, rebuilding the extension first.
[arg('args', help='extra arguments passed to pytest')]
[group('test')]
python-test *args:
    uv run --reinstall-package gdsfactory pytest {{ quote(args) }}

# Run the deterministic, offline ported gdsfactory suite (`ported/tests/`).
[arg('args', help='extra arguments passed to pytest')]
[env('PYTHONHASHSEED', '0')]
[group('test')]
[working-directory('ported')]
test-ported *args:
    uv run --group test pytest tests --ignore=tests/components/test_upstream_parity.py -p no:randomly {{ quote(args) }}

# Run the deterministic ported suite and rewrite `ported/tests/LEDGER.md`.
[env('PYTHONHASHSEED', '0')]
[group('test')]
[working-directory('ported')]
test-ledger:
    uv run --group test python ../scripts/ledger_tests.py

# Run a crate example: `just example gdsf-project fingerprints demo`.
[arg('args', help='arguments passed to the example')]
[arg('name', pattern='[A-Za-z0-9_-]+', help='example name')]
[arg('crate', pattern='[A-Za-z0-9_-]+', help='crate that defines the example')]
[group('test')]
example crate name *args:
    cargo run -p {{ crate }} --example {{ name }} -- {{ quote(args) }}

# ---------------------------------------------------------------------------
# Benchmark

# Run the benchmark: `just bench --only NAME --repeats 5 --no-ram`.
[arg('args', help='arguments passed to bench.py (--only, --repeats, --no-ram)')]
[group('benchmark')]
[working-directory('bench')]
bench *args:
    uv run python bench.py {{ quote(args) }}

# Compare two benchmark records as markdown.
[arg('old', help='older benchmark record (benchmarks/<commit>.json)')]
[arg('new', help='newer benchmark record')]
[group('benchmark')]
[working-directory('bench')]
bench-compare old new:
    uv run python bench.py compare {{ quote(old) }} {{ quote(new) }}

# Time the cells a prior record timed, without the build pass.
[arg('args', help='extra arguments passed to bench.py')]
[arg('record', help='prior benchmark record to take the cell list from')]
[group('benchmark')]
[working-directory('bench')]
bench-fast record *args:
    uv run python bench.py --cells-from {{ quote(record) }} {{ quote(args) }}

# Run the benchmark's own unit tests.
[group('benchmark')]
[working-directory('bench')]
bench-test:
    uv run python -m unittest discover -s tests

# Export the static historical benchmarks dashboard.
[arg('out', help='output directory')]
[arg('records', help='directory of benchmark records')]
[group('benchmark')]
benchmarks-site records="benchmarks" out="benchmarks-site":
    uv run python scripts/bench_site.py --records {{ quote(records) }} --out {{ quote(out) }}

# Serve an exported benchmarks dashboard on http://127.0.0.1:8083.
[arg('dir', help='exported site directory')]
[arg('port', pattern='[0-9]+', help='port to serve on')]
[group('benchmark')]
benchmarks-site-serve dir="benchmarks-site" port="8083":
    @echo 'Benchmarks: http://127.0.0.1:{{ port }}/'
    uv run python -m http.server {{ port }} --directory {{ quote(dir) }}

# ---------------------------------------------------------------------------
# The guide

# Regenerate the guide's generated pages and check divergences for drift.
[group('docs')]
docs-gen:
    uv run python scripts/gen_migration_docs.py
    uv run python scripts/gen_api_docs.py
    uv run python scripts/gen_notebook_docs.py
    uv run python scripts/divergences.py --check

# Rebuild the vendored CodeMirror bundle for the guide's code blocks.
[group('docs')]
docs-codemirror:
    bash scripts/build-codemirror.sh

# Build the SDK's Pyodide wheel on the current host (provisions emsdk).
[group('docs')]
python-wasm:
    bash scripts/python-wasm.sh

# Stage the newest Pyodide-built wheel into the guide's site for browser execution.
[group('docs')]
[unix]
docs-wheel:
    @ls dist/gdsfactory-*-cp312-abi3-pyemscripten*.whl >/dev/null 2>&1 || just python-wasm
    mkdir -p docs/assets/wasm
    rm -f docs/assets/wasm/*.whl
    cp "$(ls -t dist/gdsfactory-*-cp312-abi3-pyemscripten*.whl | head -1)" docs/assets/wasm/
    uv run python scripts/docs-wheel-manifest.py docs/assets/wasm

# Stage the newest Pyodide-built wheel into the guide's site for browser execution.
[group('docs')]
[script('powershell.exe')]
[windows]
docs-wheel:
    $ErrorActionPreference = 'Stop'
    function Get-PyodideWheel {
        Get-ChildItem -LiteralPath dist -Filter 'gdsfactory-*-cp312-abi3-pyemscripten*.whl' -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
    }
    $wheel = Get-PyodideWheel
    if (-not $wheel) {
        & just python-wasm
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $wheel = Get-PyodideWheel
    }
    if (-not $wheel) { throw 'no Pyodide wheel under dist after just python-wasm' }
    $dest = 'docs/assets/wasm'
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Remove-Item -Path (Join-Path $dest '*.whl') -Force -ErrorAction SilentlyContinue
    Copy-Item -LiteralPath $wheel.FullName -Destination $dest
    & uv run python scripts/docs-wheel-manifest.py $dest
    exit $LASTEXITCODE

# Execute every gdsf block of the guide natively, in page order.
[group('docs')]
docs-exec-check:
    bash scripts/docs-exec-check.sh

# Build the guide site in strict mode, staging the browser wheel first.
[group('docs')]
docs-build: docs-wheel
    uvx --from 'zensical>=0.0.71,<0.2' zensical build --strict

# Serve the guide with live reload. Defaults to port 8765.
[arg('port', pattern='[0-9]+', help='port for the live-reload server')]
[group('docs')]
docs port="8765": docs-wheel
    uvx --from 'zensical>=0.0.71,<0.2' zensical serve --dev-addr 127.0.0.1:{{ port }}

# Validate and execute every SDK notebook in `notebooks/`.
[arg('args', help='arguments passed to check_notebooks.py (--only, --executed-dir)')]
[group('docs')]
notebooks-check *args:
    uv run --no-project --with nbformat --with nbclient python scripts/check_notebooks.py {{ quote(args) }}

# ---------------------------------------------------------------------------
# Parity with gdsfactory: one source per metric

# Create or refresh the pinned gdsfactory9 reference environment in `upstream/.venv`.
[group('parity')]
upstream-venv:
    uv sync --project upstream

# Sync `upstream/.venv` the first time an oracle recipe needs it.
[private]
_upstream-ready:
    @[ -d upstream/.venv ] || uv sync --project upstream

# Build one factory in the gdsfactory9 oracle and print its bundle, for a probe.
[arg('params', help='factory arguments as JSON')]
[arg('factory', help='dotted factory path, e.g. gdsfactory.components.straight')]
[group('parity')]
upstream factory params="{}": _upstream-ready
    uv run python upstream/upstream.py {{ quote(factory) }} {{ quote(params) }}

# Run the randomized parity sweep against pinned gdsfactory9.
[arg('args', help='extra arguments passed to pytest')]
[arg('examples', pattern='[0-9]*', help='number of Hypothesis examples to draw')]
[env('PYTHONHASHSEED', '0')]
[group('parity')]
[working-directory('ported')]
parity examples="" *args: _upstream-ready
    GDSF_PARITY_EXAMPLES={{ examples }} uv run --group test pytest tests/components/test_upstream_parity.py -q -p no:randomly {{ quote(args) }}

# Run the parity sweep restricted to one cell.
[arg('name', help='cell name to sweep')]
[arg('args', help='extra arguments passed to pytest')]
[arg('examples', pattern='[0-9]*', help='number of Hypothesis examples to draw')]
[env('PYTHONHASHSEED', '0')]
[group('parity')]
[working-directory('ported')]
parity-cell name examples="500" *args: _upstream-ready
    GDSF_PARITY_CELLS={{ quote(name) }} GDSF_PARITY_EXAMPLES={{ examples }} uv run --group test pytest tests/components/test_upstream_parity.py -q -p no:randomly {{ quote(args) }}

# Scan every cell in gf.components live into target/triage.json (--json for stdout).
[arg('args', help='arguments passed to triage.py scan (--json, --with-recorded, --parity-log)')]
[group('parity')]
triage-scan *args: _upstream-ready
    uv run python scripts/triage.py scan {{ quote(args) }}

# Launch the local parity triage web app on http://127.0.0.1:8787.
[arg('args', help='arguments passed to triage.py serve (port, --no-live, --with-recorded)')]
[group('parity')]
triage *args: _upstream-ready
    uv run python scripts/triage.py serve {{ quote(args) }}

# Rewrite the per-cell divergence lists and docs page from divergences.toml.
[arg('args', help='arguments passed to divergences.py (--check fails on drift)')]
[group('parity')]
divergences *args:
    uv run python scripts/divergences.py {{ quote(args) }}

# Write mirror.toml: every public name of pinned gdsfactory and its disposition.
[group('parity')]
ledger-mirror: _upstream-ready
    uv run python scripts/ledger_mirror.py

# List the pinned gdsfactory surface (gdsf-mirror).
[group('parity')]
mirror-surface: _upstream-ready
    cargo run -q -p gdsf-mirror -- surface "$(PYTHONPATH=upstream uv run python -c 'import upstream; print(upstream.root())')"

# Check the SDK against the pinned gdsfactory surface (gdsf-mirror).
[group('parity')]
mirror-check: _upstream-ready
    cargo run -q -p gdsf-mirror -- check "$(PYTHONPATH=upstream uv run python -c 'import upstream; print(upstream.root())')" python/gdsfactory

# Write the Parity status page (docs/status.md) from its named sources.
[arg('records', help='directory of benchmark records')]
[group('parity')]
status records="benchmarks":
    uv run python scripts/status.py --records {{ quote(records) }}

# Export the read-only static parity status dashboard (deployed under /status/).
[arg('out', help='output directory')]
[arg('args', help='extra arguments passed to triage.py export')]
[group('parity')]
status-site out="status-site" *args: _upstream-ready
    uv run python scripts/triage.py export --out {{ quote(out) }} {{ quote(args) }}

# Serve an exported parity status dashboard on http://127.0.0.1:8082.
[arg('dir', help='exported status site directory')]
[arg('port', pattern='[0-9]+', help='port to serve on')]
[group('parity')]
status-site-serve dir="status-site" port="8082":
    @echo 'Parity status: http://127.0.0.1:{{ port }}/'
    uv run python -m http.server {{ port }} --directory {{ quote(dir) }}
