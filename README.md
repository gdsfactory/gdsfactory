# GDSFactory 10

[![Docs](https://github.com/gdsfactory/gdsfactory/actions/workflows/docs.yml/badge.svg)](https://gdsfactory.github.io/gdsfactory/)
[![Correctness](https://github.com/gdsfactory/gdsfactory/actions/workflows/test.yml/badge.svg)](https://github.com/gdsfactory/gdsfactory/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/gdsfactory)](https://pypi.org/project/gdsfactory/)
[![Downloads](https://static.pepy.tech/badge/gdsfactory)](https://pepy.tech/project/gdsfactory)

GDSFactory is an open-source Python library for designing chips, from
photonics and analog electronics to quantum devices and MEMS. Write Python
functions to generate reusable components, connect their ports, route a
circuit and export a GDSII layout for fabrication. You can test geometry,
settings and netlists alongside the code that generates your design.

## What's changing in version 10?

Version 10 is a **prerelease**. You still `import gdsfactory as gf`, use
`@gf.cell` and build layouts with `gf.components`. A Rust core replaces
KLayout and kfactory, and a project store caches cell results across runs.
PDK configuration and some component APIs have changed. If your code uses
KLayout objects directly, start with the
[**v9 → v10 migration guide**](docs/migration/gdsfactory9-to-gdsfactory10.md)
and the [API compatibility tables](docs/migration/index.md).

To stay on v9, install `gdsfactory>=9,<10` and use the
[v9.51.0 documentation](https://gdsfactory.github.io/gdsfactory/9/).

## Quick start

Use Python 3.12 or newer. Install the Rust-based prerelease explicitly:

```sh
python -m pip install "gdsfactory>=10.0.0rc2,<11"
```

Plain `pip install gdsfactory` can select stable v9 instead. You can also
[build from source](docs/guide/getting-started.md).

For WebAssembly, use Pyodide with the `pyemscripten_2026_0_wasm32` platform
and load `micropip`. Starting with rc3, the release includes a Pyodide wheel:

```python
import micropip

await micropip.install("gdsfactory==10.0.0rc3")
```

This example places a text label next to a square on a separate layer and
writes `hello.gds`:

```python
import gdsfactory as gf


@gf.cell
def hello(message="Hello", size=10):
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, size, size)
    label = c.add_ref(gf.components.text(message, size=size, layer=(2, 0)))
    label.xmin = size + 5
    return c


gf.write_gds([hello()], "hello.gds")
```

To connect ports without moving the components, [plan a route and place it](docs/guide/routing.md).
Start with `spines = gf.plan.manhattan(pairs, properties=mat.properties)`,
then call your materializer: `mat(c, spines)`.

## Process design kits

The built-in generic PDK is a starting point for examples. For a specific
process, check which GDSFactory version the PDK supports before upgrading.
Open-source PDKs in the community include:

| Application | PDKs |
| --- | --- |
| Photonics | [Cornerstone](https://github.com/gdsfactory/cspdk), [SiEPIC EBeam](https://github.com/gdsfactory/ubc), [VTT](https://github.com/gdsfactory/vtt), [Luxtelligence](https://github.com/Luxtelligence/lxt_pdk_gf) |
| Quantum | [Quantum RF](https://github.com/gdsfactory/quantum-rf-pdk) |
| RF, analog and digital | [IHP](https://github.com/gdsfactory/IHP), [GlobalFoundries 180 nm](https://github.com/gdsfactory/gf180mcu), [SkyWater 130 nm](https://github.com/gdsfactory/skywater130) |

For processes requiring an NDA, see the
[foundry PDK catalog](https://gdsfactory.com/pdks/).

## Learn and contribute

See [Contributing](docs/contributing.md) for setup and the [Code of Conduct](docs/code_of_conduct.md) for community guidelines.

- [Documentation](https://gdsfactory.github.io/gdsfactory/) · [Video tutorials](https://www.youtube.com/@gdsfactory/playlists) · [Photonics training](https://gdsfactory.github.io/gdsfactory-photonics-training/)
- [GitHub Discussions](https://github.com/gdsfactory/gdsfactory/discussions) · [Google Group](https://groups.google.com/g/gdsfactory) · [LinkedIn](https://www.linkedin.com/company/gdsfactory)
- [Report a bug](https://github.com/gdsfactory/gdsfactory/issues) or contribute a fix, an example or a documentation improvement. See [Testing](TESTING.md) to get started.

## Crates

- `crates/gdsii` — vendored GDSII parser/writer (git subtree, MIT).
- `crates/gdsf-units` — scalar unit conversions and numeric predicates for
  parameter annotations.
- `crates/gdsf-types` — the storage-independent domain model: cells,
  elements, ports, cross-sections, definitions, circuits, routing spines, tech
  (layer map, layer stack, layer views) and the SVG symbol library.
- `crates/gdsf-kernel` — integer geometry: exact predicates, normalization,
  validation and `i_overlay` Boolean operations.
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

The [guide](docs/) covers the Python API. The [specifications](specs/README.md)
describe the implementation and the [benchmarks](bench/) track performance.

`just test` runs the Rust workspace and the main Python suite in `tests/`,
including the ported v9 layout and netlist regressions. `just test-ported`
runs the remaining compatibility cases in `ported/tests/`, many of which
are intentionally skipped. See [TESTING.md](TESTING.md) for details.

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
