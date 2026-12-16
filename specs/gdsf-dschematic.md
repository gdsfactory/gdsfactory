# `gdsf-dschematic` crate

Path: `crates/gdsf-dschematic`. A UI-free, storage-free library.

A pure serde model of **kfactory's `Schematic`/`DSchematic`** — the authoring
schema gdsfactory's `sanitize_pic_yml` lifts `.pic.yml` into. It is a leaf: it
depends on `indexmap`, `serde` and `serde_json` only, and the adapter crate
([`gdsf-schematic-adapters`](gdsf-schematic-adapters.md)) lowers it into a
`CircuitFile`. Runtime-only fields are kept opaque so a document round-trips.

## API

- `Schematic { name, instances, placements, nets, routes, ports, pins,
  constraints, unit, info, extra }` — a schematic. `pins` and `constraints`
  are opaque `gdsf_types::Setting` values (gdsfactory10 has no counterpart); unknown keys are
  kept in `extra`.
- `Instance { component, settings, array, kcl, is_virtual }`.
- `Array::Regular { columns, column_pitch, rows, row_pitch } |
  Array::Grid { na, nb, pitch_a, pitch_b }`.
- `Placement { x, y, dx, dy, orientation, anchor, mirror }`, where `x`/`y` are
  an `XSource`/`YSource` (`Coord` | `Port` | `Anchor`) and `orientation` is an
  `Orientation` (`Degrees` | `Port`); `anchor` is a `FixedAnchor` (bbox) or
  `PortAnchor`. `rotation` is accepted as an alias for `orientation`.
- `Net::Route { route, net } | Net::Virtual { kind, net } | Net::Connection
  { net }`; a `NetMember` is an array port, an instance port, or a named
  schematic port.
- `Route { routing_strategy, settings }`.
- `Port::Explicit(PortPlacement) | Port::Array(PortArrayRef) | Port::Ref(PortRef)`.
- `Unit::Dbu | Unit::Um`.

## Tests

Unit tests read a representative document (instances, a regular array, a
port-referencing placement with an anchor, the three net kinds, both port
forms) and check that unknown top-level keys are preserved.

`tests/dschematic.rs` parses the 37 files under `tests/fixtures/`, each a real
`DSchematic.from_pic_yml(...).model_dump()` dump of a demo `.pic.yml` document
that kfactory can convert, so the model is checked against what kfactory
actually emits.

Settings and opaque document fields use `gdsf_types::Setting`, the shared plain
serde data model, without raw JSON values or format-specific conversion code.
