# gdsfactory 10

[gdsfactory](https://github.com/gdsfactory/gdsfactory) is a Python SDK for
chip layout design. Version 10 reimplements its core in Rust: a layout domain
model, a content-addressed store that caches parametric-cell results, and an
SDK exposed through a PyO3 extension. Both the Python distribution and import
name are `gdsfactory`.

This is a prerelease with API differences from v9. See the
[installation guide](docs/guide/getting-started.md) and
[migration guide](docs/migration/index.md) before upgrading.

```python
import gdsfactory as gf


@gf.cell
def straight(length=10.0, width=0.5):
    c = gf.Component()
    c.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
    return c
```

## Crates

- `crates/gdsii` — vendored GDSII parser/writer (git subtree, MIT).
- `crates/gdsf-types` — the storage-independent domain model: cells,
  elements, ports, cross-sections, definitions, circuits, routing spines, tech
  (layer map, layer stack, layer views) and the SVG symbol library.
- `crates/gdsf-db` — the store: LMDB natively, a table host elsewhere.
- `crates/gdsf-sdk` — the session/transaction SDK over the store, and the
  facade re-exporting the stack below.
- the root crate — the `gdsfactory` Python package, a thin binding over
  `gdsf-sdk`.
- `crates/gdsf-scan`, `crates/gdsf-project` — reading Python source and
  scanning a project's cells, cross-sections, models and circuits.
- `crates/gdsf-migrate` — the stage-0 gdsfactory9 migration scaffolder.
- `crates/gdsf-scene`, `crates/gdsf-render` — the portable layout scene and its
  headless PNG renderer (`gf.plot`).
- `crates/gdsf-picyml`, `crates/gdsf-dschematic`, `crates/gdsf-schematic-adapters`
  — gdsfactory9's `.pic.yml` and kfactory's `Schematic` models, and their
  lowering into a circuit.
- `crates/gdsf-qr`, `crates/gdsf-fonts` — QR codes and text as geometry.
- `crates/gdsf-netlist`, `crates/gdsf-rdb` — the LVS comparison netlist and
  KLayout's `lyrdb` report format.
- `crates/gdsf-mirror` — the SDK-tree mirror checker against gdsfactory9 (`mirror.toml`).
- `crates/gdsf-materials` — the structure of simulation materials (permittivity, loss, refractive index with dispersion, and the format a PDK or project declares its own materials in). The builtin database and name resolution live in gsim.

The dependency stack is in [`specs/workspace.md`](specs/workspace.md).

## Benchmark, guide and tests

The SDK's own benchmark, tracked over history, is `bench/`
([`specs/benchmark.md`](specs/benchmark.md)); the SDK's guide is `docs/`
([`specs/`](specs/README.md)); and the ported gdsfactory9 suite is `tests/`,
run with `just test-ported`
([`specs/testing.md`](specs/testing.md)).

## Build and test

Requires [Rust](https://rustup.rs) (pinned by `rust-toolchain.toml`) and, for
the Python package, [uv](https://docs.astral.sh/uv/).

```sh
git submodule update --init vendor/gdsfactory-test-data
cargo build --workspace
cargo test --workspace
uv run --reinstall-package gdsfactory pytest
```

See [`TESTING.md`](TESTING.md) and [`specs/`](specs/README.md).

## Licence

The Rust crates are licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option; `crates/gdsii` is MIT (its own
`LICENSE`). The Python package is MIT. The bundled OCR-A font
(`crates/gdsf-fonts/assets/OCRA.ttf`) is public domain; see `OCRA-LICENSE.txt`
beside it.

## Open items

- `crates/gdsf-fonts/assets/OCRA.ttf` is John Sauter's public-domain OCR-A
  (see `crates/gdsf-fonts/assets/OCRA-LICENSE.txt`). It traces Richard B.
  Wales's METAFONT, whose notice asks that no fee be charged for distributing
  fonts derived from it; confirm that suits a paid distribution before release.
