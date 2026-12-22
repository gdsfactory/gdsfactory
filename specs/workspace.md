# Workspace

The repository root is the **`gdsf-python` crate** (`Cargo.toml`, `src/`,
`python/`) — a plain `cargo build` here builds the SDK and its PyO3 binding —
in a single Cargo workspace (`resolver = "2"`) with twenty-one support crates
under `crates/`, every one a member. The toolchain is pinned by
`rust-toolchain.toml` (1.100.1 with `rustfmt` and `clippy`).

## Crates and dependencies

The crates form a one-way stack: each depends only on crates below it. The
spine is `gdsii → gdsf-types → gdsf-db → gdsf-sdk`, and `gdsf-python` binds
`gdsf-sdk`.

```
gdsii                    —
gdsf-types               gdsii
gdsf-units               —
gdsf-kernel              — (i_overlay, bytemuck)
gdsf-db                  gdsf-types
gdsf-scan                gdsf-types, gdsf-units
gdsf-project             gdsf-types, gdsf-scan
gdsf-migrate             gdsf-project, gdsf-scan
gdsf-mirror              — (ruff parser, walkdir)
gdsf-scene               gdsf-types
gdsf-render              gdsf-scene, gdsf-types (tiny-skia, png)
gdsf-gsch                — (serde, serde_json)
gdsf-picyml              —
gdsf-dschematic          —
gdsf-schematic-adapters  gdsf-types, gdsf-picyml, gdsf-dschematic, gdsf-gsch
gdsf-qr                  —
gdsf-fonts               —
gdsf-netlist             — (serde, indexmap)
gdsf-rdb                 — (serde, roxmltree)
gdsf-materials           — (serde, thiserror) — simulation material structure (no database)
gdsf-sdk                 gdsf-db, gdsf-types, gdsf-scan, gdsf-project, gdsf-scene,
                         gdsf-render, gdsf-schematic-adapters, gdsf-picyml,
                         gdsf-qr, gdsf-fonts, gdsf-units, gdsf-kernel
gdsf-python (root)      gdsf-sdk, gdsf-migrate
```

`gdsf-sdk` is the facade: it re-exports the stack above, so a Rust caller has
the same reach as the Python SDK and `gdsf-python` is a thin binding over it.
`gdsf-kernel` is a leaf: it depends only on `i_overlay` and `bytemuck`, and
`gdsf-sdk` re-exports it.

The crates depend only on each other and on crates.io (and, for tests, on the
vendored test data, [`vendoring.md`](vendoring.md)). Code built on top of
them — applications, simulation runtimes, routers — lives elsewhere and
depends on these crates, never the other way round.

## Licences

The crates are `MIT OR Apache-2.0` (`[workspace.package] license`, with
`license.workspace = true` in each crate; the texts are `LICENSE-MIT` and
`LICENSE-APACHE`). `gdsii` keeps its upstream `MIT`. The Python package
(`pyproject.toml`) is `MIT`.

## Build profiles

- `[profile.test] opt-level = 2` (lifted from `gdsii`).
- `[profile.dev] opt-level = 1`, `debug = "line-tables-only"`: the workspace's
  own crates build fast and keep backtraces.
- `[profile.dev.package."*"] opt-level = 2`, `debug = false`: dependencies are
  optimised and carry no debug info, which is most of a `target`'s size.
