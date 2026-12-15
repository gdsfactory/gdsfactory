# `gdsf-picyml` crate

Path: `crates/gdsf-picyml`. A UI-free, storage-free library.

A pure Rust model of **gdsfactory's `Netlist`** — the `.pic.yml` format — so
gdsfactory10 can read the corpus of hand-written netlists. It is a leaf: it depends on
`indexmap`, `serde`, `serde_json` and `serde_yaml` (the folder loader parses
YAML) only, and the adapter crate
([`gdsf-schematic-adapters`](gdsf-schematic-adapters.md)) lowers it into a
`CircuitFile`.

## API

- `Netlist { instances, connections, routes, nets, ports, placements, _extra }`
  — the document. Unknown top-level keys (`name`, `pdk`, `info`, `settings`, …)
  are kept in `_extra`; the model does not drop them. `connections` and
  `ports` are `IndexMap<InstancePort, InstancePort>`; `placements` is
  `IndexMap<String, IndexMap<String, Setting>>` (its keys are left
  untyped, as the format is loose); `routes` is `IndexMap<String, Bundle>`.
  An **instance's settings a factory does not take are dropped with a
  `GdsfDivergenceWarning`** — gdsfactory hands every setting to the factory and
  takes the `TypeError`; gdsfactory10's ported samples carry settings it has not
  modelled (`allow_min_radius_violation`, `npoints`), and a silent drop would
  hide them.
- `RecursiveNetlist` — a name-keyed `IndexMap<String, Netlist>`, the hierarchical
  form.
- `load_recursive(dir) -> (RecursiveNetlist, Vec<LoadFailure>)` — loads every
  `*.pic.yml` in a directory, keyed by the file's stem (the name without
  `.pic.yml`), mirroring gdsfactory's folder loader. It is **total** like the
  project scan: a document it cannot read or parse is reported in the failures,
  not an error.
- `Instance { component: ComponentSpec, settings, array, is_virtual }` — a
  component, its settings, an optional `Array`, and the `virtual` flag.
- `ComponentSpec::Named | Nested { component, settings }` — a factory name or a
  nested `{component, settings}` spec (`add_fiber_array`, `pack_doe`), with a
  custom `Deserialize`/`Serialize`.
- A placement's `mirror` is gdsfactory's three-state spelling: a bool; a
  **number**, which it ignores and reflects about the instance's own vertical
  line (`dmirror_x(x=ref.x)`) — carried as a relative placement, since only the
  composition knows the placed line; or a port name, which gdsfactory10 reports rather
  than carries (the rest of that placement still applies).
- `Bundle { links, routing_strategy, settings }` — a named route; a `Net
  { p1, p2 }`; an `Array { columns, rows, column_pitch, row_pitch }`.
- `InstancePort { instance, port }` — displays as `instance,port` and parses
  from it.

## Tests

- Unit tests round-trip an `InstancePort`, a netlist and a bundle link.
- `tests/corpus.rs` reads every `tests/fixtures/circuits/*.pic.yml` (a copy
  of the demo's gdsfactory circuits): the three
  Jinja-templated documents are out of scope, `mzi_ubcpdk.pic.yml` is
  genuinely malformed YAML, and the other 49 parse.
  It also loads the folder recursively: 49 netlists keyed by stem and 4
  reported failures.
- `tests/fixtures/qualification/` holds the import qualification's
  representative documents (a known-good circuit, mirrored and rotated
  placements, a named route), kept out of the corpus folder so its counts are
  unchanged; `gdsf-schematic-adapters`' `tests/qualification.rs` lowers them.

Settings, placement fields and extension fields use `gdsf_types::Setting`, a
format-independent serde enum for null, bool, integer, float, string, sequence
and string-keyed map data. Component specs and shorthand instances deserialize
through serde directly. Malformed arrays and virtual flags fail deserialization.
