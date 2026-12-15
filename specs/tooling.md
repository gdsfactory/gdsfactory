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
