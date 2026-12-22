# Tooling

- **`justfile`** — multi-line recipe bodies are `scripts/*.sh` invoked as
  `bash scripts/<name>.sh …`, never `#!` shebang recipes: `just` runs a shebang
  recipe through its interpreter directly, and on Windows translates a
  `/`-containing interpreter path with `cygpath`, which is missing in shells
  that do not already expose Git's `usr/bin` (e.g. PowerShell), so such a recipe
  fails before it starts. A plain recipe line runs through the shell instead.
  Windows-only recipes use the `[script('powershell.exe')]` attribute, which
  passes the recipe body to PowerShell directly and does not touch `cygpath`.
- **Rust** — the toolchain pinned by `rust-toolchain.toml`; `cargo fmt`,
  `cargo clippy --workspace --all-targets`.
- **Python** — [uv](https://docs.astral.sh/uv/) manages
  the repository root's environment (committed `uv.lock`); maturin is the PEP
  517 backend that builds the extension ([`gdsf-python.md`](gdsf-python.md)).
- **Type stub** — `scripts/pyi-numpy-types.py` restores the
  NumPy annotations `maturin generate-stubs` cannot see
  ([`gdsf-python.md`](gdsf-python.md), "Type stubs").
- **Examples** — crates carry runnable examples: `cargo run -p <crate>
  --example <name> -- <args>` (for instance `cargo run -p gdsf-types --example
  inspect -- layout.gds`).

## Releases

`.github/workflows/release.yml` validates packaging/native-code pull requests,
matching pushes to `main`, manual runs, and pushed `v*` tags. Only a tag push can publish; manual runs
are validation-only, even when dispatched on a tag.

`scripts/verify_release.py` checks agreement between `pyproject.toml`,
`Cargo.toml`, the root package in `Cargo.lock`, and the literal version in
`python/gdsfactory/_version.py` without importing the extension. Supported
versions are three-part stable releases and `a`/`b`/`rc` prereleases, mapped
to Cargo's `alpha`/`beta`/`rc` spelling. A release tag must exactly equal `v`
plus the Python version, and its commit must be reachable from protected
`main`. Verification runs before builds or release correctness tests.

Tag and manual runs call the reusable correctness workflow on their exact
commit. Pull requests and `main` pushes run that workflow separately. The concurrency
groups keep reusable release calls separate from standalone correctness runs.

Native wheels are built with `maturin --release --locked` for Linux glibc x86_64 and
ARM64, macOS Intel and ARM64, and Windows x86_64. All wheel builds use
Blacksmith. Linux builds run natively on each architecture with Zig targeting
manylinux2014 (glibc 2.17), rather than hiding Cargo inside a container
without the host's mbx shim. Both macOS wheels build on Apple Silicon.
Each native wheel is tested on its target architecture with Python 3.12 and 3.14;
Intel smoke tests run on GitHub's `macos-15-intel`. `BLACKSMITH_MACOS=true`
selects Blacksmith for Apple Silicon smoke tests as well. Pull requests build
and smoke-test only the Linux x86_64 wheel with Python 3.12, and skip the
Pyodide wheel and the six-wheel check; the `verify` job chooses the matrices.
A newer push cancels an older PR or `main` run, never a tag run.
`scripts/smoke_wheel.py` creates a fresh temporary venv outside the checkout,
installs exactly the downloaded wheel and its runtime dependencies, runs
`pip check`, and checks package location, installed/runtime versions, and a
straight component's GDS export. No development dependencies or editable
checkout are installed.

The sixth wheel targets Pyodide (`pyemscripten_2026_0_wasm32`). The release
uses the guide's `scripts/python-wasm.sh` on Blacksmith Linux, independently
of Pages, so a docs deployment failure cannot prevent a release.
`scripts/smoke_wasm.mjs` installs the local wheel with micropip in Pyodide
314.0.7 under Node, checks the platform tag and version, builds a straight
and verifies the GDS header before the artifact is uploaded.

Off pull requests, the release workflow assembles the six wheels and runs
`twine check --strict`. The PyPI and GitHub publishers download the same immutable
artifacts and require all six; neither rebuilds them. No sdist is published.

Publication requires successful verification, correctness, all wheel builds,
and all smoke jobs, followed by approval in the GitHub `pypi` environment.
That environment allows only `v*` tags and requires `flaport`'s approval;
self-approval is allowed so a single maintainer can release. Repository tag
rules restrict `v*` creation to maintainers/admins, with separate no-bypass
rules prohibiting updates and deletion. Do not reuse a release tag; fix a
failed release with a new version or rerun a transiently failed workflow on
the unchanged tag.

The publish job uses PyPI Trusted Publishing through
`pypa/gh-action-pypi-publish`: it requests an OIDC token (`id-token: write`)
and uploads without any stored PyPI credentials. PyPI accepts that token because
the `gdsfactory` project registers this repository, the `release.yml` workflow
and the `pypi` environment as a Trusted Publisher. The protected GitHub `pypi`
environment gates approval independently of this authentication method.

## Release notes and repository maintenance

Release Drafter maintains categorized stable notes on pushes to main and
manual dispatch from main. During prerelease development the target is
the package version without its prerelease suffix, not a bump from the
previous stable major. After a successful tag-only PyPI upload, a separate
job attaches all six wheels to the matching GitHub draft before publishing
it, or creates a release for that exact tag with generated notes and wheels.
A retry may replace partial draft assets but not published ones. Alpha, beta and RC tags are prereleases and leave the stable draft
alone. Normal draft updates never publish.

Dependabot checks the Cargo workspace, the four uv projects and GitHub
Actions monthly with a seven-day cooldown. The gdsfactory9 oracle version
is deliberately pinned and is not upgraded by Dependabot.

## Documentation deployment

API source links, navigation paths and generated-file change lists use
forward slashes even when generated or checked on Windows.

`Bench & Docs` (`.github/workflows/docs.yml`) builds on `main`, `v*` tags,
and manual dispatch. Only pushes and manual runs on `main` deploy to the
production Pages site; deployments share a concurrency group. Other refs
build artifacts but cannot replace the published documentation.

Pages replaces the entire site on each deployment. Every artifact therefore
contains v10 at the root, dashboards under `benchmarks/` and `status/`, and
the v9 archive under `9/`. Navigation uses the `/gdsfactory/` site prefix;
there is no Tests dashboard link.

The `archive-v9` job checks out v9.51.0 at commit
`d3b218d916fe8d8601c46ff49edf9e32bca65cef` in a separate directory. That release
left its own editable `gdsfactory` entry at 9.50.0 in `uv.lock`. The job
corrects only that entry to 9.51.0 in the temporary checkout before the locked
sync. It builds with Python 3.12 and that commit's locked dependencies (all extras except
`full`, matching its original `make install`), setting its
`site_url` to `https://gdsfactory.github.io/gdsfactory/9/` and labelling the
site as archived. Its source revision is recorded in `source-revision.txt`.
The built site is cached by revision and workflow content; a cache miss
rebuilds from source. The cache is not the archive's source of truth, and no
run downloads the previous Pages deployment or relies on a previous run's
expiring artifact. Failure to build or obtain the archive blocks deployment
rather than publishing a v10-only site.

`scripts/assemble_docs.py --site site --legacy-site target/docs-v9` copies
the complete v9 site into `site/9/` after v10 and the dashboards are built.
Literal same-site absolute URLs in the copied UTF-8 HTML, text, Markdown,
JSON, XML, CSS and JavaScript are rebased to `/gdsfactory/9/`, including the
static LLM documentation files. Already archived URLs and external sites
are unchanged. This keeps links inside the archive without editing its source.
It generates redirects for the archived HTML pages, including both directory
and `.html` URLs. Targets are relative, so they retain the site's mount
prefix. JavaScript preserves query strings and fragments; no-JavaScript
fallbacks provide the destination without them. Existing v10 pages win on
URL collisions: the root and `/api/`, for example, remain v10, while an
unused `/api.html` can redirect to `/9/api/`. All v9 pages remain accessible
under `/9/`. The assembler prints the generated redirects and collisions as
JSON for inspection in the build log. It requires both sites' indexes before
modifying output and is intended to run on a fresh v10 build.

To update the archive deliberately, change `DOCS_V9_REVISION` and the archive
label/build configuration together, then rebuild the combined site. Normal
v10 documentation updates do not move the v9 pin.

Rust compilation in the test, release, benchmark and docs workflows uses
Blacksmith runners and the mbx Cargo shim backed by the Actions cache
(`backend: github`, `github-cache-mode: objects`, `isolate-objects-cache: true`),
which Blacksmith serves from its colocated cache with no S3 egress. Each build
family passes a `scope` into `cache-generation` so unrelated targets do not
evict or restore each other's objects. Only protected branch pushes save cache
entries; wheel builds on `main` populate release-profile entries for all six
targets, while PRs, merge groups, tags and manual runs read only. Post-merge
pushes to `main` in the test, docs/benchmark and wheel-validation workflows use
Blacksmith flex scheduling (`;scheduling=flex`). Every CI job runs on
Blacksmith apart from the `x86_64-apple-darwin` wheel smoke test, which needs
GitHub's `macos-15-intel` because Blacksmith's macOS runners are Apple Silicon
only.

Benchmark JSON publication and history sync remain on S3 (`BENCH_S3_PREFIX`):
the `bench` job in `docs.yml` assumes the S3 writer role only on protected
pushes to `main` after the benchmark completes, while `docs.yml`'s `build` job
and `bench-gate.yml` assume the S3 reader role when OIDC is available.
