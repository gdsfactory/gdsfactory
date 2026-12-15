# Tooling

- **`justfile`** — multi-line recipe bodies are `scripts/*.sh` invoked as
  `bash scripts/<name>.sh …`, never `#!` shebang recipes: `just` runs a shebang
  recipe through its interpreter directly, and on Windows translates a
  `/`-containing interpreter path with `cygpath`, which is missing in shells
  that do not already expose Git's `usr/bin` (e.g. PowerShell), so such a recipe
  fails before it starts. A plain recipe line runs through the shell instead.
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

## Documentation deployment

`Bench & Docs` (`.github/workflows/docs.yml`) builds on `main`, `v*` tags,
and manual dispatch. Only pushes and manual runs on `main` deploy to the
production Pages site; deployments share a concurrency group. Other refs
build artifacts but cannot replace the published documentation.

Pages replaces the entire site on each deployment. Every artifact therefore
contains v10 at the root, dashboards under `benchmarks/` and `status/`, and
the v9 archive under `9/`. Navigation uses the `/gdsfactory/` site prefix;
there is no Tests dashboard link.

The `archive-v9` job checks out v9.51.0 at commit
`d3b218d916fe8d8601c46ff49edf9e32bca65cef` in a separate directory. It builds
with Python 3.12 and that commit's locked dependencies (all extras except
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

The S3 cache action exposes `can_publish` only after successfully assuming
the writer role on a protected-branch push. Benchmark uploads additionally
require `main` and a configured benchmark prefix. Manual runs and tags use
the reader role and cannot publish records or overwrite `latest.json`.
