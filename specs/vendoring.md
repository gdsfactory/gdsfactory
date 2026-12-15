# Vendoring

## `crates/gdsii` — git subtree

- Upstream: <https://github.com/micahkepe/gdsii>, MIT (its `LICENSE` is kept).
- Mechanism: `git subtree`, imported with `--squash` from tag `v0.3.0`
  (upstream commit `342a4da`); the files are ordinary tracked files.
- Local modification: `[profile.test] opt-level = 2` was removed from
  `crates/gdsii/Cargo.toml`; the workspace root declares it.
- What it provides: a zero-copy, streaming parser (`GdsParser`, an iterator of
  `GdsEvent`s), a writer (`GdsWriter`, `write_all`), the low-level `RecordIter`,
  and the record and real-number types. It builds no in-memory document tree;
  `gdsf-types` does.
- Updating:

  ```sh
  git subtree pull --prefix=crates/gdsii https://github.com/micahkepe/gdsii <ref> --squash
  ```

## `vendor/gdsfactory-test-data` — git submodule

- Upstream: <https://github.com/gdsfactory/gdsfactory-test-data>, pinned at
  commit `3f66cc1`.
- Only `gds/` is used: the reference layouts the GDS-reading tests compare
  against. Upstream's `sp/` holds filenames that differ only by case, which a
  case-insensitive filesystem (macOS) cannot check out cleanly, so a sparse
  checkout is recommended:

  ```sh
  git submodule update --init vendor/gdsfactory-test-data
  git -C vendor/gdsfactory-test-data sparse-checkout set gds
  ```
