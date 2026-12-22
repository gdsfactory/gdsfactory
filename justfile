# The open core's task runner. The benchmark lives here;
# everything else is Cargo and uv.

# Run the open core's own tests (Rust workspace + Python SDK suite).
test *args:
    cargo test --workspace
    uv run --reinstall-package gdsfactory pytest {{args}}

# Run the Python SDK suite, rebuilding the extension first.
python-test *args:
    uv run --reinstall-package gdsfactory pytest {{args}}

# Create or refresh the full root environment: all extras, all dependency
# groups, forced reinstall.
#
# Repairs a dangling mbx `target` symlink first. `target` points into
# `~/.cache/mbx/targets/...`; when `mbx gc` prunes that cache directory the
# symlink is left dangling, and maturin then fails to create `target/wheels`
# with "File exists (os error 17)" (mkdir hits the dangling name as EEXIST,
# then stat follows it nowhere).
venv:
    @if [ -L target ] && [ ! -d target ]; then mkdir -p "$(readlink target)"; fi
    uv sync -v --all-extras --all-groups --upgrade --force-reinstall

# Fetch the reference layout submodule the Rust tests read.
init:
    git submodule update --init --recursive vendor/gdsfactory-test-data

# Create or refresh the pinned gdsfactory9 reference environment: gdsfactory9 alone, in `upstream/.venv`.
upstream-venv:
    uv sync --project upstream

# Build one factory in the gdsfactory9 oracle and print its bundle, for a probe:
# `just upstream gdsfactory.components.straight '{"length": 10}'`.
upstream factory params="{}":
    @test -d upstream/.venv || just upstream-venv
    uv run python upstream/upstream.py {{factory}} '{{params}}'

# Benchmark the SDK's component library against its own history
# (bench/bench.py): build each cell with its default arguments, then time
# import, cold, hit, the whole library, a re-run and composition, with gdsfactory10's
# stores on disk and in RAM. Writes benchmarks/<commit>.json (scratch; CI
# publishes it). ARGS go to the script (--only NAME..., --repeats N, --no-ram).
bench *args:
    bash scripts/bench.sh {{args}}

# Compare two benchmark records (benchmarks/*.json) as markdown.
bench-compare old new:
    cd bench && uv run python bench.py compare {{old}} {{new}}

# The gate's fast mode: time the cells a prior record timed, without the
# build pass, so a pull request's record and its baseline time the same
# workload.
bench-fast record *args:
    cd bench && uv run python bench.py --cells-from {{record}} {{args}}

# The benchmark's own unit tests (bench_gate.py, bench.py's CI labelling).
bench-test:
    cd bench && uv run python -m unittest discover -s tests

# ---------------------------------------------------------------------------
# The guide

# Regenerate the guide's generated pages (migration ledger, API reference,
# and SDK notebooks) and check divergences for drift.
docs-gen:
    uv run python scripts/gen_migration_docs.py
    uv run python scripts/gen_api_docs.py
    uv run python scripts/gen_notebook_docs.py
    uv run python scripts/divergences.py --check

# Rebuild the vendored CodeMirror bundle for the guide's code blocks.
docs-codemirror:
    bash scripts/build-codemirror.sh

# Build the SDK's Pyodide wheel on the current host (provisions emsdk).
python-wasm:
    bash scripts/python-wasm.sh

# Stage the newest Pyodide-built `gdsfactory` wheel into the guide's site, so `gdsf`
# code blocks execute in the browser (docs/javascripts/gdsf-exec.js).
docs-wheel:
    @ls dist/gdsfactory-*-cp312-abi3-pyemscripten*.whl >/dev/null 2>&1 || just python-wasm
    mkdir -p docs/assets/wasm
    rm -f docs/assets/wasm/*.whl
    cp "$(ls -t dist/gdsfactory-*-cp312-abi3-pyemscripten*.whl | head -1)" docs/assets/wasm/
    uv run python scripts/docs-wheel-manifest.py docs/assets/wasm

# Execute every ```gdsf block of the guide natively, in order, exactly as the
# browser runs it (scripts/docs-check-exec.py). Each page gets its own scratch
# store so the pages do not share build state.
docs-exec-check:
    bash scripts/docs-exec-check.sh

# Build the guide (zensical); --strict fails on any warning, so
# a broken link or unknown nav entry stops the build. `docs-wheel` stages the
# executable-blocks wheel first.
docs-build:
    just docs-wheel
    uvx --from 'zensical>=0.0.71,<0.2' zensical build --strict

# Serve the guide with live reload. Defaults to port 8765.
docs port="8765":
    just docs-wheel
    uvx --from 'zensical>=0.0.71,<0.2' zensical serve --dev-addr 127.0.0.1:{{port}}

# ---------------------------------------------------------------------------
# The ported suite

# Run the deterministic, offline ported gdsfactory suite against the SDK,
# single-threaded (excludes gdsfactory9 parity fuzzing — use `just parity`).
test-ported *args:
    cd ported && PYTHONHASHSEED=0 uv run --group test pytest tests --ignore=tests/components/test_upstream_parity.py -p no:randomly {{args}}

# Run a crate example: `just example gdsf-project fingerprints demo`.
example crate name *args:
    cargo run -p {{ crate }} --example {{ name }} -- {{ args }}

# Sync the two pytest environments: the ported suite runs in
# `ported/.venv`, the SDK suite in the root `.venv`, and each project's `gdsfactory`
# is built from the working tree, not uv's cache.
sync-test-envs:
    uv sync --reinstall-package gdsfactory
    uv sync --project ported --reinstall-package gdsfactory --group test

# ---------------------------------------------------------------------------
# Parity with gdsfactory: one source per metric

# Write the "Parity status" page (docs/status.md) from the sources it names:
# mirror.toml, divergences.toml, the divergence pages, ported/tests/LEDGER.md,
# and the benchmark records in `records`. A missing source shows as "not
# recorded".
status records="benchmarks":
    uv run python scripts/status.py --records {{records}}

# Rewrite the per-cell divergence lists in the ported tests and the docs page
# from divergences.toml, the one hand-kept list. `--check` fails on drift.
divergences *args:
    uv run python scripts/divergences.py {{args}}

# Write mirror.toml: every public name of pinned gdsfactory and its disposition
# here.
ledger-mirror:
    @test -d upstream/.venv || just upstream-venv
    uv run python scripts/ledger_mirror.py

# List the pinned gdsfactory surface, or check the SDK against it (gdsf-mirror).
mirror-surface:
    @test -d upstream/.venv || just upstream-venv
    cargo run -q -p gdsf-mirror -- surface "$(PYTHONPATH=upstream uv run python -c 'import upstream; print(upstream.root())')"

mirror-check:
    @test -d upstream/.venv || just upstream-venv
    cargo run -q -p gdsf-mirror -- check "$(PYTHONPATH=upstream uv run python -c 'import upstream; print(upstream.root())')" python/gdsfactory

# Run the deterministic ported suite once and write ported/tests/LEDGER.md.
test-ledger:
    cd ported && PYTHONHASHSEED=0 uv run --group test python ../scripts/ledger_tests.py

# The randomized parity sweep against pinned gdsfactory: Hypothesis draws
# `examples` cells and arguments.
parity examples="" *args:
    @test -d upstream/.venv || just upstream-venv
    cd ported && PYTHONHASHSEED=0 GDSF_PARITY_EXAMPLES={{examples}} uv run --group test pytest tests/components/test_upstream_parity.py -q -p no:randomly {{args}}

# The parity sweep restricted to one cell.
parity-cell name examples="500" *args:
    @test -d upstream/.venv || just upstream-venv
    cd ported && PYTHONHASHSEED=0 GDSF_PARITY_CELLS={{name}} GDSF_PARITY_EXAMPLES={{examples}} uv run --group test pytest tests/components/test_upstream_parity.py -q -p no:randomly {{args}}

# Validate and execute every SDK notebook in notebooks/.
notebooks-check *args:
    uv run --no-project --with nbformat --with nbclient python scripts/check_notebooks.py {{args}}

# Scan every cell in gf.components live (GDS + netlist diffs against committed
# references) into target/triage.json (--json prints to stdout). The parity
# check comes from target/parity.log when present (override with
# --parity-log), the same input CI's /status/ export uses: produce it with
# `just parity 1000 --hypothesis-seed=0 2>&1 | tee target/parity.log`.
# --with-recorded also overlays LEDGER.md failures.
triage-scan *args:
    @test -d upstream/.venv || just upstream-venv
    uv run python scripts/triage.py scan {{args}}

# Launch the local parity triage web app (http://127.0.0.1:8787) showing all
# cells with live GDS/netlist diffs and interactive divergences.toml editing
# (optional port, --with-recorded, or --no-live). The parity column reads
# target/parity.log like triage-scan; the header pill names it.
triage *args:
    @test -d upstream/.venv || just upstream-venv
    uv run python scripts/triage.py serve {{args}}

# Export the read-only static parity status dashboard (deployed under /status/).
# CI passes --parity-log target/parity.log, the default.
status-site out="status-site" *args:
    @test -d upstream/.venv || just upstream-venv
    uv run python scripts/triage.py export --out {{out}} {{args}}

# Serve an exported static parity status dashboard on http://127.0.0.1:8082.
status-site-serve dir="status-site" port="8082":
    @echo 'Parity status: http://127.0.0.1:{{port}}/'
    uv run python -m http.server {{port}} --directory {{dir}}

# Export the static historical Benchmarks dashboard (deployed under /benchmarks/).
benchmarks-site records="benchmarks" out="benchmarks-site":
    uv run python scripts/bench_site.py --records {{records}} --out {{out}}

# Serve an exported static Benchmarks dashboard on http://127.0.0.1:8083.
benchmarks-site-serve dir="benchmarks-site" port="8083":
    @echo 'Benchmarks: http://127.0.0.1:{{port}}/'
    uv run python -m http.server {{port}} --directory {{dir}}
