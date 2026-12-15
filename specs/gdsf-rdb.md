# `gdsf-rdb` crate

Path: `crates/gdsf-rdb`. A library (`gdsf_rdb`).

A UI-free, dependency-light model of **KLayout's report database** (the
`lyrdb` XML format) and its writer, plus item filters. It was forked out of an
LVS engine so any report producer can use it.
It is **wasm-safe** (`serde` + `roxmltree`) and reimplements the format; it
contains no KLayout code.

## Types

- `ReportDatabase { description, original_file, generator, top_cell, tags,
  categories, cells, items }` — the database; `new` (generator
  `gdsfactory`), `with_generator`, `with_top_cell`, `add_category`,
  `add_cell`, `add_item`, `to_lyrdb`.
- `Tag`, `Category` (nestable via `with_subcategory`).
- `Cell { name, variant }`.
- `Item { category, cell, values, tags, multiplicity, visited, comment }` — an
  error/warning, with builder helpers (`with_text`, `with_box`, `with_polygon`,
  `with_point`, `with_edge`, `with_comment`, `with_tag`).
- `Value` — `Text`, `Box { x1, y1, x2, y2 }`, `Polygon(Vec<(f64, f64)>)`,
  `Edge { x1, y1, x2, y2 }` or `Point { x, y }`, each rendered to its lyrdb
  string.

## Reading

`from_lyrdb(xml) -> Result<ReportDatabase, String>` is the inverse of
`to_lyrdb`: it parses an `.lyrdb` document (a remote DRC service's export) into the
database. `roxmltree` does the XML; unknown elements are ignored and a value
the writer does not produce is dropped. `Value` derives `PartialEq` so a
round-trip can be asserted.

## Filters

`include_from_rdb(xml, paths)`, `exclude_from_rdb(xml, paths)` and
`filter_rdb(xml, predicate)` return a new lyrdb XML with the `<items>` filtered
by category path. Paths match with dot-boundary prefix semantics, so
`"LVS.net"` matches `"LVS.net.missing_in_layout"` but not `"LVS.network"`.

## Reuse

The LVS engine renders its result into a `ReportDatabase`; a host reads the
items for its panel and markers and can write `.lyrdb` for KLayout. The crate
is also the natural home for a future DRC engine's report and for Python.
