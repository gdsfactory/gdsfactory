# `gdsf-schematic-adapters` crate

Path: `crates/gdsf-schematic-adapters`. A UI-free, storage-free library.

Adapters from gdsfactory's `.pic.yml` and kfactory's `Schematic`/`DSchematic`
into gdsfactory10's [`CircuitFile`](gdsf-types.md), the one authoring schema,
and the reverse: a `CircuitFile` projects to a flat `.pic.yml` or kfnetlist.
It reads the two foreign models ([`gdsf-picyml`](gdsf-picyml.md),
[`gdsf-dschematic`](gdsf-dschematic.md)) and produces a `CircuitFile` plus a
`Report` of what it could not carry; the projections are derived, flat and total
with an `ExportReport`.

Generated Python imports factories directly under aliases that cannot collide
with instance variables or one another. Package-level re-exports therefore
cannot shadow a factory's module during execution. The application's
`generate_pcell` consumer filters instance parameters to each scanned layout
factory's declared subset before transcription, excluding model-only settings; the source circuit remains unchanged.

Imports persist the netlist and both facets' placements; they fabricate no
wires. Connectivity is the netlist's, and each facet's graph is optional and
may be partial, so an imported net with no route geometry is
valid and reads back as an unwired net. Python export
walks every layout edge, supplies its stored `free` intent explicitly to the
shared Rust-backed Python spine helper for port and junction endpoints, and
passes each junction endpoint's stored cardinal access direction to the same
helper, and unions each polygon net's geometry separately.

## Dependencies

- `gdsf-types` — the `CircuitFile` schema it produces (the schema itself stays
  in `gdsf-types`; the adapter crate does not own it).
- `gdsf-netlist` — the LVS comparison netlist it projects a `CircuitFile` onto
  ([`gdsf-netlist.md`](gdsf-netlist.md)).
- `gdsf-picyml`, `gdsf-dschematic` — the two format models.
- `serde_json`, `serde_yaml`, `serde`, `indexmap`.

## API

Every projection takes the open store's `gdsf_types::Units` and converts a
circuit's database units to microns with `Units::dbu_per_um()`; a project
that recorded no units uses the default 1 nm grid.

- `from_picyml(&gdsf_picyml::Netlist, Option<&dyn Resolver>, Units) -> Conversion`.
- `from_dschematic(&gdsf_dschematic::Schematic, Option<&dyn Resolver>, Units) -> Conversion`.
- `Conversion { circuit: CircuitFile, report: Report }`.
- `picyml_realizations(&Netlist, &dyn Resolver)` and
  `dschematic_realizations(&Schematic, &dyn Resolver)` — the resolved
  definitions and parameters a document places, for a host that realizes and
  publishes them before lowering.
- `Resolver { resolve, anchors, realized }` — the host's knowledge of a
  document's components, injected:
  - `resolve(component) -> Option<String>` maps a written component name to a
    project qualified name (`None` keeps it as a dangling reference);
  - `anchors(definition, params) -> Option<Vec<Anchor>>` supplies the
    **schematic** facet's anchors (a symbol's anchors are enough);
  - `realized(definition, params) -> Option<Vec<Anchor>>` supplies the
    **layout** facet's anchors from a realization; the default has none, so the
    layout stays unplaced unless a host overrides it.
  - `Anchor { port, at: [f64; 2], angle, cross_section }` is local to a
    definition's origin, in database units.
- `Report { unknown_components, arrays, virtual_instances, relative_placements,
  routing_strategies, pins, constraints, skipped_nets, unplaced,
  unknown_instances }` and `Report::is_empty`. A connection naming an
  undeclared instance (resolving array elements `instance<c.r>` via
  `array_base`) is reported in `unknown_instances`, its terminal is dropped,
  and it roots no placement.
- `circuit_to_netlist(&CircuitFile, Units) -> (gdsf_picyml::Netlist, ExportReport)`
  and `to_pic_yml(&CircuitFile, Units) -> Result<(String, ExportReport), _>` — the
  gdsfactory `.pic.yml` projection.
- `kfnetlist::from_circuit(&CircuitFile) -> (kfnetlist::Netlist, ExportReport)`
  and `kfnetlist::to_json(&CircuitFile) -> Result<(String, ExportReport), _>` —
  the kfnetlist structural projection, with its `Netlist`/`Instance`/`Array`/
  `Member`/`Port`/`PortRef` serde model.
- `dschematic::from_circuit(&CircuitFile, Units) -> (gdsf_dschematic::Schematic,
  ExportReport)` and `dschematic::to_yaml(&CircuitFile, Units) -> Result<(String,
  ExportReport), _>` — the kfactory `Schematic` projection.
- `to_python(&CircuitFile, circuit_name, function_name, Units) -> (String,
  ExportReport)` — the **pcell generation** projection:
  a complete `@gf.cell` module that transcribes the circuit's layout facet as
  explicit construction code.
- `ExportReport { routes, open_terminals, unlinked_ports }` — what an export
  could not carry.

## Projecting to the LVS netlist

- `circuit_netlist(&CircuitFile) -> gdsf_netlist::ExtractedNetlist` (and
  `flatten_circuits`, `circuit_to_netlist`, `kfnetlist::from_circuit`,
  `dschematic::from_circuit`, and `to_python`) expand buses and explicit taps
  per wire via `gdsf_types::bus_nets` (and `wires` for interface buses), and
  walk an iterated instance as its copies (`CircuitFile::with_iterated_copies`).
  `circuit_netlist` is the flat
  comparison netlist: physical arrays expand to zero-based `instance<column.row>`
  placements, with pitch transformed by the reference and each one-based
  `port_row_column` linked to its own child. Bare ports select the first
  element. Each instance becomes `name -> component`, each net's
  instance terminals are chained pairwise, and an interface terminal names the
  instance port it lands on. A component name is simplified the way extraction
  simplifies a cell name.
- `circuit_placements(&CircuitFile, Units) -> gdsf_netlist::SchematicPlacements` — the
  instance placements in microns from the **layout** facet (the physical
  placement the layout was composed from), falling back to the schematic facet.
- `circuit_schematic(&CircuitFile, Units) -> gdsf_netlist::Schematic` — the netlist and
  placements, with nothing to expand (a flat run).
- `layout_schematic(&RecordedCircuit, resolve) -> Result<CircuitFile,
  CircuitError>` — the circuit
  with each instance's component rewritten to the layout's store cell name,
  through a `resolve(definition, params, qualified) -> Option<String>` closure.
- `flatten_circuits(&CircuitFile, &BTreeMap<String, CircuitFile>, resolve, Units) -> Schematic`
  — the hierarchy walk: each
  instance whose definition names a circuit in the map is replaced by that
  circuit's instances and nets, prefixed with `~`; its interface ports are
  resolved to the concrete instance ports; placements are composed to global
  microns; and `cells_to_expand` names the child layout cells the engine's
  extraction must expand. Cycles are capped at a depth of 32 and an unknown
  definition stays a leaf.

These are free functions (not `From` impls) because `CircuitFile` and
`ExtractedNetlist` are both foreign to the crate.

## Exporting

Both projections are flat (a placed sub-circuit is one instance, not expanded)
and derived from the `CircuitFile`; geometry only tells which joined ports of a
component touch:

- **`.pic.yml`** — one `Instance` per circuit instance, `component` the
  qualified definition and `settings` its parameters; each named `ModuleNet`
  becomes a chain of `nets` between its instance terminals. An interface
  terminal becomes a `ports` entry, and `placements` in microns
  (`{x, y, rotation, mirror}`) come from the **layout facet**, falling back to
  schematic placements. A net's terminals and
  the nets themselves are **unordered**, so the chain and the `nets`/
  `connections` order are sorted: the same connectivity walked another way
  projects to the same `.pic.yml` (a rebuild does not rewrite a recorded
  export).

  A `connections` entry also moves its key instance on import. A component
  supplies a port geometry test (`circuit_to_netlist_with`): resolved ports
  must touch and face each other. A file alone (`circuit_to_netlist` and
  `to_pic_yml`) has no child port geometry. It emits a connection only as a
  placement fallback when the key instance has no absolute layout placement
  and the net has no layout route edges. A routed net's sorted chain need not
  follow its physical edges, so this exclusion applies to the whole net.
  Route geometry itself is not exported.
- **kfnetlist** — `instances: {name: {kcl, component, settings, array}}`,
  `nets: [[member, …]]`, `ports: [{name}]`; `kcl` is the definition's first
  dotted segment (the package) and `component` the rest, a `Terminal::Port` is
  a `{instance, port}` member and a `Terminal::Interface` is a `{name}` member
  and a port. `array` is always `{na: 1, nb: 1}`.
- **Schematic** — the kfactory `Schematic` in microns (`unit: um`): instances,
  the layout facet as `Placement` coordinate sources, each net a
  `Net::Connection` over its instance terminals, and an interface terminal a
  `Port::Ref`.
- **Total** — a route (a `layout` facet net), an `Open` terminal, and (for
  `.pic.yml`/`Schematic`) an interface terminal on no instance terminal are
  reported, never invented.

## Generating a pcell

`to_python` is the one projection that is **code**, not a flat netlist,
and it is the counterpart of the exports above:

- **instances** — one `component.add_ref(<factory call>, x=…, y=…, angle=…,
  reflection=…, mag=…, name="…")` per instance with a **layout** placement, in
  file order; an instance with no layout placement is skipped and commented
  (the composer skips it).
- **references** — a cell or cross-section parameter becomes a direct call to
  the project factory it names, its module imported at the top of the file; a
  layout route's materializer becomes that factory's `.configure(**params)` — the
  factory's **configured** realization, not the running call. A built-in
  profile becomes `gf.rect((layer, datatype), width)`.
- **ports** — for a placed interface port (`layout: Some`), an
  explicit `component.add_port("name", center=(x, y), orientation=angle, …)`
  with its literal (including grid, tolerances and optional origin),
  factory cross-section or explicit inheritance from its
  partner port, routed to using `component.ports["name"].inward()` and the
  inward `(x, y, (angle + 180) % 360)` spine anchor; for a promoted interface
  port, `component.add_port("name", port=<ref>["port"])`, anchored on the
  instance port its net joins, the same rule `compose_circuit` uses.
- **routes** — one `gf.route(component, gf.Spine(gf.route_spine(<from>, <to>,
  […], free=…), <from end>, <to end>), <config>)` per layout route: the spine's ends are the ports the route joins, and a junction end is
  a virtual port with the net's profile. A straight-through junction uses
  `gf.Port` at the local point and access angle with the distant terminal's
  mirror bit; an unmatched arm uses the profile shorthand. `<config>` is the referenced
  materializer's **configured realization** — `.configure(**params)` on a
  declared `@gf.materializer` function — or is omitted for the
  built-in fallback's profile sweep.
- **Total** — an `Open` terminal, a route end that resolves to no port, and an
  interface port on no instance terminal are reported in the generated header,
  never invented.

`realize_circuit` (JSON → `Component`) is unchanged: it stays the runtime
composition of a circuit as data, used by a host's circuit realization and
`read.from_yaml`.

## Lowering

Both formats become gdsfactory10's one form:

- **Instances** — `component` (a nested spec's head name) resolves through the
  resolver to a project qualified name, else the written name is kept. The
  settings become the instance parameters (plain JSON).
- **Connect-only** — `connections`, `nets` and `routes[].links` (gdsfactory) and
  the connection/virtual/route nets (kfactory) become placement links, and the
  links' connected components become named `ModuleNet`s: two connections that
  share a terminal are **one** net, transitively (so a hub is one net with all
  its terminals). A gdsfactory route link also seeds the layout facet's routing
  graph: its net takes gdsfactory's route name (`<route>-<from>-<to>`) and a
  one-edge graph between the two ports, with no waypoints and the built-in
  materializer. The routing *strategy* and its settings are reported, not run,
  so no route geometry is authored.
- **Interface ports** — an exposed `name: instance,port` becomes a `PortSpec`
  and a net terminal on a net with that instance port; its cross-section is
  inherited from the resolver's anchor, else the built-in layer + width. An
  explicit kfactory port carries its own position and cross-section; the
  interface port joins the net of the instance port it exposes.
- **Total** — a component the resolver does not know, or cannot realize, is a
  dangling definition, never an error. Only a document that does not *parse* is
  an error.

## Placement

An export writes each instance's **layout** placement, as gdsfactory9's netlist
does, so a layout read back from its netlist keeps its geometry. An instance that
was never laid out writes its schematic placement.

Neither format has a schematic placement, so one source seeds two facets:

- an **explicit numeric placement** (`x`/`y`/`dx`/`dy`/`rotation`/`mirror`)
  seeds **both** the schematic and the layout facet. A placement with only a
  `rotation` or only a bool `mirror` applies at the origin, as gdsfactory's
  does; only a placement that asks for nothing is ignored. A port-name
  `mirror` (`mirror: o1`) is an axis gdsfactory10 does not carry: the instance is
  listed in `relative_placements`, and the rest of the placement applies
  unmirrored;
- a **root** — never moved by a connection and without an explicit placement —
  sits at the origin (unanchored islands overlap, as in gdsfactory); links in a
  circle have no root, so one member keeps its own placement, or the origin, and
  the others attach;
- the rest are **attached**: in `A,p: B,q` the key `A` is moved onto `B`, and
  a `connections:` entry overrides `A`'s own placement, of which only the mirror
  stays, while `B` anchors. A `nets:` entry attaches only an instance that
  nothing else places. The links are followed whatever their order. Behind a
  relative placement, which is resolved when the cells are composed, `A` gets a
  relative placement on `B`'s port. The schematic
  leaves a small gap (so the editor draws a wire) from `anchors`; the layout
  **abuts** (gap 0) from `realized`;
- a component the connections cannot attach sits at the origin in a facet
  whose resolver supplied anchors, so a route still has port positions; a
  facet with no anchors leaves it unplaced, and the instance is reported in
  `unplaced`;
- an attach uses the ports' local anchors. Without a realization the layout
  placement stays open and the composer attaches the instance, repeating its pass
  over the nets until nothing changes. It attaches to the first placed instance
  of the net, so the anchors of a net's `connections` lead its terminals and what
  they move comes next. Without schematic anchors the
  schematic placement is absent; without a realization the layout placement is
  absent — geometry is never faked.

A host's resolver fills both: `anchors` from the embedded symbol library, and
`realized` from the store's realization at the instance's parameters.
`convert` realizes and **publishes** any definition the document places that
the store lacks, through the same `gdsf realize` path the editor uses, then
lowers; a definition it cannot realize degrades to an unplaced layout, as does
a definition no resolver knows.

## Arrays

- **An `array:` instance is an array reference.** Both formats' `array:` block
  lowers to one instance whose `Instance.array` records the repetition — an
  `Aref` in the layout, **no wrapper cell**. A
  DSChematic two-pitch-vector (`Grid`) array is reported and left unplaced, since
  it is not orthogonal.
- **`inst<ia.ib>` names one element.** A terminal written against an arrayed
  instance (`sa1<2.0>,o2`) resolves at the point of use — in links, routes and
  the interface — to that element's promoted port (`o2_1_3`). The instance is
  still named once; the index is part of *which port* is meant.
- **The netlist writes gdsfactory's element spelling.** The circuit names an
  element by its port; the exported netlist writes gdsfactory's
  `{instance}<{column}.{row}>,{child port}`, and the reader turns that back into
  the element port name, so an array's round trip is idempotent.

## Not implemented

- **Relative and anchor placements** (`xmin`/`xmax`/`ymin`/`ymax`, `port`,
  instance-port-relative `x`/`y`, kfactory's `PortRef`/`AnchorRef` placements
  and port anchors) are reported, not resolved.
- **Pins and constraints** are counted in the report and dropped.

Writing the resulting `CircuitFile` as a project `.json` file is the caller's.

## Tests

`tests/adapters.rs` covers a connection deriving both facets (schematic gap vs
layout abutment, with a resolver that has both), the schematic-only case (layout
unplaced), a hub joining into one three-terminal net, the reported exclusions,
the store-free path, a `DSchematic` lowering, the 37 kfactory-generated
fixtures, and a smoke lowering of the whole corpus.

`tests/qualification.rs` qualifies the import against the representative
documents in `gdsf-picyml`'s `tests/fixtures/qualification/`: a known-good
circuit, mirrored and rotated placements, and a named route. Each is lowered,
saved with `CircuitFile::to_json` and reopened with `CircuitFile::parse`; the
instances, both facets' placements, the nets, and the route's name and
endpoints hold on both sides, saving again gives the same bytes, and the report
lists exactly what was not carried (the unrun route strategy, the port-name
mirror).

Native circuit owner records carry instance placements and interface-port
presentation. Importers populate those records; exporters read placements from
the instances, preferring layout where a comparison needs physical positions.
An imported parameter that the typed native parameter codec rejects is listed
as `instance.parameter` in `Report.invalid_parameters`; it is omitted rather
than panicking during import.

The draft, resolver APIs and realization helpers carry native `ParamValue`s.
The foreign document models carry `Setting` values; the import boundary decodes
these through the native serde parameter codec and reports malformed references.
Exports build typed settings directly, retaining ordinary dictionaries containing
`kind` without serialization panics. No circuit import/export model or adapter
uses raw JSON values.

## Legacy `.gsch` import

`gsch_format` re-exports the standalone `gdsf-gsch` parser. `from_gsch` lowers
its `Document` directly into `GschConversion { circuit, report }`, independently
of PIC YAML and DSchematic. The caller selects `GschSchema::Livewire` (flat IDs,
including IDs with colons) or `GschSchema::Mosaic(name)` (only that schema's
`name:` entries). A missing Mosaic schema, duplicate instance/interface names,
ambiguous entry aliases, invalid arrays or invalid database units return an
error. Native circuit integrity is checked before returning success, including
expanded interface/instance name overlaps, bus widths and iteration/array
conflicts, so accepted imports can be saved and reopened. The function performs
no file I/O and leaves the document untouched.

Components keep authored names (falling back to keys), typed properties and
regular reference arrays. Legacy array port suffixes map to native zero-based
instance elements. The existing `Resolver` maps model/PDK names, including
subcircuit references. Unknown names remain dangling definitions and are
reported. Child documents are not loaded, realized or flattened. Importing a
multi-schema hierarchy requires one call per schema and host resolution of its
references.

Inline nets, explicit net entries, attached-port bindings and polyline endpoints
form logical nets. Entry keys, authored names and `id`/`_id` aliases address
instances and interface markers. Legacy `variant: ground` port markers become
native `Ground` terminals, sharing one logical ground instead of creating
repeated interface ports; their marker presentation is reported as unsupported.
Overlapping connectivity merges transitively;
net-name aliases are reported, and generated names avoid authored names. Output
order is deterministic. Missing endpoint IDs are reported instead of creating
phantom instances.

Schematic grid coordinates use 60 schematic units per source grid unit,
independent of physical database units, so ordinary legacy symbol spacing stays
visible and fits the editor’s 20-unit snap grid. Rigid affine transforms preserve schematic rotation and
reflection; unsupported scaling/shear/translation or coordinate overflow is
reported. Livewire layout placements use the v2 y-down bbox-centre-to-origin
conversion, including rotation and reflection; absent physical coordinates
leave layout placement unset. Interface cross-sections inherit from an attached
resolved port, preferring realized physical profiles over schematic anchors;
otherwise the missing source is reported and the binding remains inherited.
Text entries with a `text` property become schematic notes. Structural `group`
entries are reported as unsupported and create no instances or connectivity.

This is the initial Rust conversion layer. `GschReport` identifies unresolved
components, invalid parameters/references, unplaced instances, merged net names
and unsupported entries/fields. Geometric Mosaic wires, vias, tapers, polyline
route geometry/materializers, model tables and unsupported marker metadata are
reported. No route strategy runs and no physical footprint or schematic wire is
fabricated. The host owns schema selection, file persistence and diagnostic presentation.
Fixture provenance and the
limits of the acceptance evidence are pinned beside the parser fixtures.
