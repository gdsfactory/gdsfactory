# Windows fixes audit

Work in progress on `windows-fixes`; this ledger records native Windows
investigation, not a claim of complete platform coverage.

## Initial checkpoint

- Started 2026-12-18 on a clean checkout at the consumer's pinned revision.
- Created `windows-fixes`; changes remain on this branch with a draft PR.
- Native tools available: Cargo 1.100.1, Python 3.12.14, uv and just.

## Confirmed checks

- Native `cargo test --manifest-path vendor/gdsfactory/Cargo.toml -p gdsf-project`
  passes 78 tests (26 lib, 1 fingerprint, 7 libraries, 25 scan, 7 sources, 8
  symbols, 4 technology).
- Native `cargo test -p gdsf-scan` passes (30 library + integration).
- Native `cargo test -p gdsf-sdk --lib` passes 78 tests after the UTF-8
  project-interpreter change; earlier full SDK runs covered lib, concurrency,
  invariants and sdk suites.
- Native `cargo test -p gdsf-db --lib` passes 19 tests (1 Windows-ignored).
- Native Python `tests/test_gdsf.py` passes 159 tests with an isolated worker
  store; `tests/components` passes 1263 tests (94 skipped, 51 xfailed);
  `tests/technology` passes 9; `tests/read` passes 35 excluding the optional
  `skimage` test; `tests/routing` + `tests/labels` pass 177; path/context/
  dependency/export tests pass 123; multi-library/schematic/serialization
  tests pass 23; pack/release/tech/technology-graph tests pass 211 (with 58
  subtests).

## Fixed issues
- Open-core tooling scripts (`scripts/status.py`, `scripts/pyi-numpy-types.py`, `bench/bench_gate.py`) now specify UTF-8 when reading/writing JSON, TOML, Markdown and generated stubs, avoiding Windows cp1252 decode failures; `py_compile` and bench unit tests (14) pass on Windows.

- The Python SDK's text file I/O (technology source/materials/layer views,
  `from_yaml`, `schematic`, `difftest`, CSV/table writers, Gerber/STL/SVG
  exports, `pack`, and port helpers) now explicitly uses UTF-8 instead of the
  Windows locale code page (cp1252), preventing Unicode decode/encode failures
  on non-ASCII paths or data. `py_compile` passes on every changed file.
- `gdsf-types::conventions::module_parts` now refuses Windows-invalid
  qualified-name segments (reserved device names, invalid characters, trailing
  spaces/dots) everywhere, so circuit/module creation cannot accept a name only
  to fail writing its file on Windows. Native regression test added.
- `gdsf-project::symbols` now validates saved SVG basenames against Windows
  rules on every host: reserved device stems (`CON`, `NUL`, `COM1`, ...),
  invalid characters and trailing dots/spaces are refused before any files are
  written or decorators touched. Native regression test added.
- Editable-distribution discovery now maps PEP 610 `file://` URLs to local
  paths on every host, including percent-encoded Windows drive URLs
  (`file:///C:/...`) and UNC shares (`file://server/share/...`) instead of
  treating a UNC host as a relative directory. Native unit test passes.

- `gdsf-sdk`'s `project_python` now sets `PYTHONUTF8=1` and
  `PYTHONIOENCODING=utf-8` on the child, so Windows piped Python output does not
  fall back to cp1252 (which corrupted `µm` and could raise on `→`). A native
  regression checks the child environment.
- Python project refresh and gdsfactory/library frame classification now compare
  paths using host case rules (`os.path.normcase`), so a Windows project root or
  module path spelled with different drive/folder case still refreshes stale
  modules, ignores `site-packages`/`sys.prefix` dependencies and recognizes
  gdsfactory frames. `_prepare_project` also avoids duplicate case-variant
  `sys.path` entries and `compact` refuses a destination inside the store
  regardless of case, and closure live-run lookups match case-variant paths.
  Native `test_gdsf.py -k windows_path_case` passes; the full
  `test_gdsf.py` suite passes 159 tests with an isolated worker store.

- Python project resolution, `sys.path` insertion, `compact` destination
  checks, frame/dependency containment, ignored-directory matching and closure
  live-run lookup now use host case rules on Windows via `os.path.normcase`;
  lower-case roots refresh changed modules and find loaded closure code.
  Native `tests/test_gdsf.py -k windows_path_case` passes, as does the full
  `test_gdsf.py` suite with an isolated worker store.
- `gdsf-migrate`'s stage-0 gate now starts its project Python hidden on
  Windows with `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`, avoiding console
  flashes and cp1252 failures in JSON/traceback output; a native regression
  checks the child environment.
- `gdsf-sdk::python::project_python` sets `PYTHONUTF8=1` and
  `PYTHONIOENCODING=utf-8`, so Windows piped Python output is UTF-8 rather than
  cp1252; the native unit regression checks the child environment.

## Next leads

- Exercise `.pth`-based editable installs and Python setup with the current
  extension.
- Exercise Python setup and store-backed SDK flows with a rebuilt extension
  when Rust changes affect the SDK.
- Keep regression evidence and environmental blockers separate.
- Visual/UI caption work (#1223) and the closed Python test environment remain
  outside this branch's verified scope.
