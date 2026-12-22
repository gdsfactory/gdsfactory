# Specifications

Living specifications of what the code in this repository **does today**: one
per crate, plus the workspace-wide ones. A spec is present-tense reality, never
aspirational; it changes in the same commit as the behaviour it describes.

## Workspace

- [`workspace.md`](workspace.md) — the crates, how they depend on each other, and
  the build profiles.
- [`testing.md`](testing.md) — the test suites and how to run them.
- [`tooling.md`](tooling.md) — the toolchain and the per-crate tools.
- [`benchmark.md`](benchmark.md) — the SDK's own benchmark, tracked over history.
- [`parity.md`](parity.md) — parity tracking: one source per metric, the
  randomized sweep, the status page and the comparison notebooks.
- [`vendoring.md`](vendoring.md) — the vendored upstream code and test data.
- [`windows-fixes-audit.md`](windows-fixes-audit.md) — the native Windows
  investigation ledger: confirmed checks, fixed issues and open leads.

## Crates

- [`gdsf-types.md`](gdsf-types.md) — the storage-independent domain model.
- [`gdsf-kernel.md`](gdsf-kernel.md) — the integer geometry kernel.
- [`gdsf-kernel-klayout-audit.md`](gdsf-kernel-klayout-audit.md) — mapping of every KLayout 0.30 `Region` public name to its kernel coverage.
- [`gdsf-db.md`](gdsf-db.md) — the store.
- [`gdsf-sdk.md`](gdsf-sdk.md) — the session/transaction SDK over the store, and the facade.
- [`gdsf-scan.md`](gdsf-scan.md) — reading Python source.
- [`gdsf-project.md`](gdsf-project.md) — scanning a Python project.
- [`gdsf-python.md`](gdsf-python.md) — the root crate: the `gdsfactory` Python package (`gdsfactory` import root).
- [`gdsf-migrate.md`](gdsf-migrate.md) — the gdsfactory migration scaffolder.
- [`gdsf-mirror.md`](gdsf-mirror.md) — the SDK-tree mirror checker against gdsfactory9.
- [`gdsf-scene.md`](gdsf-scene.md) — the portable layout scene.
- [`gdsf-render.md`](gdsf-render.md) — headless PNG rendering (`gf.plot`).
- [`gdsf-schematic-adapters.md`](gdsf-schematic-adapters.md) — `.pic.yml` / `DSchematic` ↔ `CircuitFile`.
- [`gdsf-gsch.md`](gdsf-gsch.md) — the legacy Mosaic/Livewire `.gsch` model.
- [`gdsf-picyml.md`](gdsf-picyml.md) — gdsfactory's `.pic.yml` netlist model.
- [`gdsf-dschematic.md`](gdsf-dschematic.md) — kfactory's `Schematic`/`DSchematic` model.
- [`gdsf-qr.md`](gdsf-qr.md) — QR codes as geometry.
- [`gdsf-fonts.md`](gdsf-fonts.md) — text as geometry.
- [`gdsf-netlist.md`](gdsf-netlist.md) — the LVS comparison netlist.
- [`gdsf-rdb.md`](gdsf-rdb.md) — the `lyrdb` report database.

`gdsii` (the vendored GDSII parser/writer) is described in
[`vendoring.md`](vendoring.md).
