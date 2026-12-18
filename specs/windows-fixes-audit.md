# Windows fixes audit

Work in progress on `windows-fixes`; this ledger records native Windows
investigation, not a claim of complete platform coverage.

## Initial checkpoint

- Started 2026-12-18 on a clean checkout at the consumer's pinned revision.
- Created `windows-fixes`; changes remain on this branch with a draft PR.
- Native tools available: Cargo 1.100.1, Python 3.12.14, uv and just.

## Confirmed checks

- Native `cargo test -p gdsf-project` passes on Windows (25 library and 7 + 7 +
  4 integration tests).
- Native `cargo test -p gdsf-scan` passes on Windows (30 library and 1 + 2
  integration tests).

## Fixed issues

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

## Next leads

- Exercise `.pth`-based editable installs and Python setup with the current
  extension.
- Exercise Python setup and store-backed SDK flows with a rebuilt extension
  when Rust changes affect the SDK.
- Keep regression evidence and environmental blockers separate.
