# `gdsf-types` crate

Path: `crates/gdsf-types`. A library crate.

The storage-independent domain model: cells, elements, ports, connectivity and
geometry, plus the step that turns `gdsii` events into them. No persistence.

## Dependencies

- `gdsii` (workspace path `../gdsii`).
- `thiserror` (for the error type).
- `roxmltree` (for parsing the symbol SVGs).
- `usvg` (normalizing imported SVG transforms, paths and text).
- `include_dir` (to embed the crate's `symbols/` library into the binary).
- `miniz_oxide` (inflating `CBLOCK`-compressed OASIS streams).
- `rayon` (parallel GDS and OASIS reading/encoding, polygon unions and import validation; single-threaded fallback on wasm).

## Modules

- `bbox` — [`Bbox`], an axis-aligned integer box in database units.
- `transform` — [`Transform`], a 2x3 affine placement transform.
- `geometry` — predicates: `bboxes_overlap`, `polygons_overlap`,
  `point_in_polygon`, `port_touch`, and `polygon_outline_error` (checks that
  an authored outline has at least three distinct points; zero-area and
  self-touching outlines remain allowed).
- `stroke` — `Path::stroked_boundaries` / `Path::stroked_bbox`: the boundary
  region a `PATH` covers, by its width and pathtype.
- `contours` — each `Boundary.geometry` owns an exterior and zero or more
  direct interiors in contiguous DBU coordinates with hole offsets. An island
  is a separate boundary. Borrowed contours expose closed grid coordinates
  and optional exact samples. Authored openings must be simple, strictly
  contained and disjoint; an envelope index narrows the intersection tests.
  Low-level file libraries retain their original walks. SDK admission resolves
  non-simple walks independently with non-zero fill, not by nesting siblings.
  For a retraced walk, repeated vertices close cycles. The importer removes
  opposite bridge edges and collinear landings, accepting an owner only if
  its openings validate and its directed boundary matches the walk. This
  avoids quantizing wide, already integral coordinates in an overlay.
  More general intersections still go through non-zero overlay. If the
  overlay returns nothing, a closed grid walk is omitted only when all
  directed edges cancel exactly; zero signed area alone is insufficient.
  Above 2048 elements, import checks run in ordered Rayon chunks. Only changed
  elements need resolutions, so untouched cells skip rebuilding. The first
  error in file order leaves the cell unchanged. Up to 16 edges, exact integer
  orientations use i64 for spans up to 10^9 DBU on both axes and i128 otherwise.
  Axis-aligned rectangles bypass the intersection checks; other quads do not.
- `boolean` — `combine_polygons`, `union_polygons`, `buffer_polygons` and
  `fix_width_polygons` retain ownership. For each merged orthogonal island,
  `fix_width_polygons` opens by a square spanning W grid pixels (W−1 between
  outer pixel centers). Two fixed-point overlays subtract, then add the
  bands swept by that square along the respective boundaries. Coincident
  edges cancel exactly regardless of the layout span. Islands with sloped
  edges keep two snapped buffer passes at half the requested width. Holes
  stay holes in both cases. The point-list interface includes `Layer`, `Ring`, `Op`,
  `combine`, `union_rings`, `buffer` and `merge_elements`, pure geometry over
  `Boundary`/`Element` with no `Component` (so `gdsf-scene` can use it without
  the SDK). `gdsf-sdk::boolean` adds the component API on top and re-exports
  this. Both grid interfaces feed integer paths
  directly to i_overlay. Each i32 DBU has 30 fractional working bits in
  i64, independent of layer extent. The balanced non-zero union fold and
  final overlay share that scale; grid winding uses i128. Computed cuts
  round once to the nearest DBU, exact halves toward the lower coordinate
  on either axis, including below zero. At a working-grid half, a lazy
  edge index lets us check the original segments with i128 determinants
  to distinguish a near miss from a tie. If distinct intersections have
  coalesced and disagree, the working vertex keeps the lower tie. This
  is not exact rational overlay. Grid operations omit snapped outlines
  with fewer than three vertices; a collapsed shell never promotes a hole.
  On native targets, independent layers with at least 128 shapes in total
  and balanced union folds of at least 64 shapes can run in parallel.
  Grid unions of three or more rectangles with normalized winding use one
  non-zero overlay. Replacements stay at each layer's first merged element.
  Authored coordinates, fractional unions before placement and miter
  offsets retain their own rounding. Unrounded
  unions and outlines use the floating interface with an i64 working grid.
  Authored contours are checked before snapping, not normalized by union:
  adaptive orientation detects crossings and backtracking, and holes
  must be strictly inside the shell and mutually disjoint. Spatial indexes
  bound the candidate searches for long rings and perforated plates.
  `combine` normalizes each operand with the same non-zero fill as
  `union_rings`. A single input on either side is normalized in the final
  overlay itself, without a separate pass over its holes. A twice-wound interior is solid;
  a hole traced in the opposite direction remains empty.
  Cuts are computed on a finer grid and each vertex is rounded to a DBU on its
  own, which can move a nearly collinear vertex across a neighbouring edge or
  reverse a thin contour's winding. Rounding restores counter-clockwise
  exterior and clockwise hole orientation whenever a contour's signed area is
  non-zero, so downstream edge consumers keep material on the left. Each shape
  tracks only the vertices that rounding moved within it: when an incident edge
  doubles back or meets another edge of the same shape, that shape is overlaid
  once more on whole DBUs with non-zero fill (resolving holes independently and
  subtracting them from the shell so a reversed-winding hole stays a gap and a
  hole crossing out of the shell opens a notch rather than creating an island).
  A complete retrace — an empty overlay whose directed edges cancel everywhere
  off its boundary — is dropped immediately, while a shape with zero signed
  area that still encloses material (such as a bow tie) keeps its material as
  simple outlines. Unrelated shapes and shapes whose moved edges have no
  contact skip the extra overlay; crossings between two different shapes are
  left to the reader.
  Overlay and offset operate on polygons with interiors. The
  `boolean::projection` module converts results to single point lists for
  the ring APIs, GDS BOUNDARY and OASIS POLYGON, not for storage. A plain exterior keeps its order; holes
  are bridged, with triangulation as a fallback. A bridge is traversed twice
  and is not a physical edge. The grid path rounds before choosing bridges;
  a non-integral hit on a sloped edge uses a visible vertex rather than
  bending the edge. File and component walks check directed edge
  multiplicities on the grid. Subdivisions, internal seams and retraced
  bridges cancel, but an equal-area displacement is still an error. The exact path retains
  fractional coordinates.
  `boolean::sized` is a separate grid sizing operation over polygons with
  interiors. It merges its operand like the other polygon operations, clips
  extended tangents at a multiple of the absolute distance (modes 0–5: 0,
  √2−1, 1, √2+1, 10, 100), snaps to database units and resolves
  self-crossings by positive winding within each polygon before combining
  results, so a hole is sized as a contour of its own owner. Otherwise an
  inverted miter could cut an unrelated island. The existing `buffer` uses
  a limited miter and is independent of these modes.
  For a rectangle perforated by disjoint rectangular holes, a vertical
  sweep finds each hole's nearest bridge to the left and an explicit stack
  emits the same bridged contour in O(h log h) time for h holes. This applies
  to both grid and exact coordinates. Other contours and ambiguous contacts
  use the general bridge search.
  `boolean::fix_spacing` merges its polygons into contours with real
  interiors and indexes their edges with an R-tree. It
  fills mutually facing spans strictly less than the minimum distance
  apart, using the common projection for overlapping parallel edges and
  the convex hull of nearby spans otherwise. The latter extends the
  contact by one DBU in distance to allow for snapping. It checks the
  snapped result again and returns an error on a stall or iteration limit,
  rather than returning an unresolved result. Input without a violation
  is returned unchanged.
- `select` — `select_polygons` normalizes source and mask independently on
  the working grid. R-trees narrow the candidates for spatial predicates;
  bounding boxes alone do not determine contact. Point-connected source
  pieces form one island. `Relation::Interacting` and `Overlapping` require
  any part to touch or share area, respectively; `Inside` requires every
  part to be covered. Inversion applies once to the island. Only the
  source supplies output contours, holes and final rounding evidence.
- `ports` — [`port_to_meta`] / [`port_from_meta`] / [`port_from_meta_in`],
  [`ForeignProfiles`] and [`PORTS_PREFIX`]: a port as its `kfactory:ports:<n>`
  metadata entry, a foreign port's layer and width from gdsfactory's
  `kfactory:cross_section:` / `kfactory:layer_enclosure:` entries.
- `model` — the domain types.
- `info` — [`Info`] / [`InfoValue`]: a cell's canonical JSON-like metadata.
- `meta` — [`MetaValue`], [`parse_property`] / [`serialize_property`]: KLayout's
  `$$$CONTEXT_INFO$$$` metadata grammar.
- `definition` — the component-definition model: contract, realization,
  provenance, content addressing, and the `Provider` trait.
- `artifact` — the store's model of factories and their results:
  `FactoryRecord`, `Revisions`, `Artifact`, `Payload`, `call_key`,
  `flatten_inputs` (see *Factories and artifacts* below).
- `check` — a stored check result: `CheckRecord`,
  `CheckKind`, `CheckStatus`, `CheckReport`, `SubmissionRef`.
- `process` — a project's process: `ProcessKind`
  (layer map, stack, views, constants, materials, material library, routing strategies and policy) and
  `ContextRecord` (a flavor name bound to the fingerprint of each structure it
  resolves from).
- `tech` — a project's tech: `LayerMap` (a name's only
  definition)
  and gdsfactory's field-for-field `LayerStack`/`LayerLevel` and
  `LayerViews`/`LayerView`;
  these were the former gdsf-layerstack/gdsf-layerprops crates.
- `schematic` — the geometry-free `Module` / instances / nets projection.
- `circuit` — [`CircuitFile`]: the plain-JSON on-disk form of a `Module`.
- `cross_section` — [`CrossSection`] and [`extrude`]: a transverse profile
  swept along a path.
- `simplify` — [`simplify`]: Ramer–Douglas–Peucker on an `f64` polyline.
- `symbols` — [`SymbolLibrary`] and `parse_svg`: SVG-backed symbols (a drawing
  plus its ports) embedded from the crate's `symbols/`.
- `schematic_layout` — `symbol_for` / `orthogonal_route` /
  `schematic_from_layout`: UI-agnostic symbol layout, wire geometry and the
  schematic seeded from a layout, and `routing` — the route model and the
  polygon materializer.
- `ingest` — [`ingest`], GDSII bytes to [`Library`]; `assemble`/`LibraryHeader`,
  the cell-assembly step shared with the OASIS reader.
- `export` — [`to_gds`], a [`Library`] back to GDSII bytes.
- `fracture` — [`fracture`] / [`fracture_for_gds`]: splits a ring with more
  points than a GDS `XY` record holds into rings that each fit.
- `oasis` — [`to_oasis`] / [`from_oasis`], a [`Library`] to and from OASIS
  (SEMI P39) bytes.
- `error` — [`IngestError`].

## Model

- `Library` owns an arena of `Cell`s addressed by `CellId` (a stable index,
  independent of names and offsets). It carries the library name, version,
  timestamps, units, and the optional reflibs/fonts/attrtable/generations
  records. `Library::from_cells` assembles one from decoded cells with resolved
  targets, used by the store.
- `Cell` has an id, name, timestamps, an ordered `Vec<Element>`, ports, an
  `info` map, and a bounding box that includes its references. `Cell::layers`
  and `Cell::uses_layer` report the `(layer, datatype)` keys of its boundaries
  and paths. `info` is a [`BTreeMap`] of `String` to [`InfoValue`] (null, bool,
  int, finite float with `-0.0` as `0.0`, string, list or map), so maps are
  ordered and a value hashes and compares stably; it is part of the cell's
  content (a cell's content address includes it). Ingested and realized cells
  start with an empty `info`.
- `Element` has one variant per GDS element kind: `Boundary`, `Path`, `Sref`,
  `Aref`, `Text`, `Node`, `Box`. Each mirrors the GDSII fields exactly
  (elflags, plex, layer/type numbers, pathtype, width, extensions,
  presentation, strans) and carries `Property`s. Nothing is dropped on the way
  in. A `Boundary` may also carry `exact`, the unrounded points its `xy` was
  rounded from (issue #29); `exact_points()` returns them only while they
  still round to `xy`.
- A `PATH` is geometry by its **stroked** width, not its centreline: the
  shared `Path::stroked_boundaries` derives the boundary region from the width
  and the GDS pathtype (0/`None` flush, 1 round, 2 square, 4 custom extensions,
  interior vertices with a clamped miter join), and `Path::stroked_bbox` gives
  its bounds without building the polygons. A path with fewer than two distinct
  points or a non-positive width has no area and strokes to nothing. Every
  geometry consumer — booleans, Python `area`/`polygons`, bounding boxes and
  LVS — routes through this one helper; the `Path` element itself is kept in
  storage, so export, render and `paths()` are unchanged.
- Coordinates are flat `i32` runs in database units, as in the source.
- `Units` (the GDS `UNITS` record: `db_in_user`, `db_in_meters`; default 1 nm)
  owns the conversion between the Python boundary's microns and database units:
  `dbu_per_um()` (1000 on the default grid, rounded to an integer when it is one
  up to floating-point noise), `um_to_dbu(um)` — snapping to the nearest unit,
  ties away from zero, and refusing a length that is not finite or does not fit
  in `i32` with a `UnitError` (`NotFinite` / `OutOfRange`) — and `dbu_to_um(dbu)`,
  its inverse on the grid. Exact positions may accompany the snapped coordinates.
- `Strans` holds reflection/abs flags plus magnification and angle.
- `Port` models a realized terminal. A `Port` carries its geometry (position,
  angle and mirror) and its immutable **physical profile**; it has no
  width/layer/direction and no connectivity field of its own. Its heading is
  normalized into `[0, 360)` on addition and when metadata is encoded or
  decoded. Its `domain` ([`PortDomain`]: `Optical`, `Electrical` or
  `Unspecified`) defaults from the cross-section's and may be overridden per
  port, and its `info` map holds port metadata, gdsfactory's non-domain
  `port_type` under `info["port_type"]`.
  `PortDomain::compatible` treats `Unspecified` as compatible with either.
  Its optional `exact` position in DBU survives storage and native files.
  A `Profile` shares a validated transverse value (ordered signed bands,
  increasing designated core indices, radius, default domain and per-band
  tolerances). The first designated core supplies width and layer. Neither
  the semantic label nor optional origin changes those numbers. Mirroring
  changes the frame, not the bands.
  `ingest` populates ports from a cell's `kfactory:ports:<n>` metadata entries
  (see *Ports and connectivity*).

## Tech

`tech` holds a project's process *declarations* as canonical Rust types; they were the
former gdsf-layerstack/gdsf-layerprops crates, and they sit in `gdsf-types` so the
store can hold them typed and `gdsf-python` can expose them through PyO3 (the
`gf.technology` modules are their re-export).

- `LayerMap` — `name -> (layer, datatype)`, in declaration order. The map owns
the names; everything else references them.
- `LayerStack` / `LayerLevel` — gdsfactory's schema, field for field. `LayerSpec` is
`Pair([l, d])`, `Int(l)` or a `Name`; `LogicalLayer`/`DerivedLayer`/`BroadLayer`
and `Operation` carry a level's `layer`; `Bias` is `f64` or `[f64; 2]`.
`LayerLevel::output_key()` is the layer the extruded result is drawn on,
`base_keys()` every concrete layer the expression reads,
`default_for(keys, thickness)` a stack for a layout with no input. `from_json`/
`to_json` are `serde_json` over the compact, resolved form; an unmodelled field
is kept in `LayerLevel::extra`.
- `LayerViews` / `LayerView` — gdsfactory's schema. A view carries `layer`, the
fill/frame colours and brightnesses, `hatch_pattern`, `line_style`, `width`,
visibility and nested `group_members`; `Hatch` is the KLayout vocabulary;
`color_rgb` reads a colour (`#rrggbb`, `#rgb`, `r,g,b` or a CSS name).
Unmodelled fields are kept in `LayerView::extra`.

## Ports and connectivity

GDSII has no port concept, so a port is carried in KLayout's
[`$$$CONTEXT_INFO$$$`](#context-metadata) structure as a `kfactory:ports:<n>`
entry — the convention gdsfactory uses. An entry has a `name`, one transform,
a `cross_section`, and a `port_type` unless the type is `unspecified`.
`trans` uses integer database units for quarter turns. `dcplx_trans` uses
microns and supports fractional angles. For a reflection, the angle in
the file names the mirror axis, half the port heading. Missing, malformed
or competing transforms make an invalid port. A nil alternative is allowed.

The standard transform determines the heading and reflection even if an
older XS1 entry still carries `gdsf:angle` and `gdsf:mirror`. An external
editor can change the transform without knowing about those fields.
Only a heading that loses precision when halved needs `gdsf:angle`, and
it must still agree with the stored axis. An off-grid center additionally
uses `gdsf:exact` in DBU and must round to the transform's position.

The foreign `cross_section` text identifies a file-local projection. Centered
even-width single bands have rectangle declarations. Other apertures have
a native-only identifier rather than a misleading rectangle.
The authoritative `info["gdsf:xs"]` is `1:` and unpadded base64url of XS1:
postcard (domain byte, ordered (i16 layer, i16 datatype, i32 low, i32 high)
bands, u32 core indices, u64 radius, (u32 index, u64 tolerance) entries).
Domain tags are 0 unspecified, 1 optical, 2 electrical. Counts are bounded
before allocation (1024 bands; 32 KiB payload). Decoding requires canonical
bytes and full consumption. A corrupt native field never falls back to a
foreign declaration. The optional semantic label (`gdsf:xs_name`) and
origin (`gdsf:origin`, qualified name plus `$` and 16 lowercase hex digits)
are not recipes. A layout declaration can recover a rectangle but cannot
recover minimum radius, auxiliary bands or origin from a name or settings.
The reader restores custom labels in `info` from the top-level `port_type`.
The writer includes `gdsf:domain` when the type does not imply the port's
physical domain, e.g. an optical port of type `test`. GDS and OASIS carry
JSON-like user metadata in the same map. Native writers nest user keys
beginning with `gdsf:` under `gdsf:info` to avoid collisions. In foreign
entries those names alone carry no pose or domain semantics. The reader
keeps supported fields even if another field contains a transform or
other unsupported value.
Context strings escape quotes, backslashes and control characters; non-ASCII
UTF-8 bytes use KLayout's octal escapes. Connectivity is not carried here: gdsfactory10 records it as
schematic terminals.
`ingest` reads the entry back. A foreign entry with none of gdsfactory10's keys still
imports: gdsfactory writes its `cross_section` as the key of a layout-level
`kfactory:cross_section:<name>` entry (a map with the `width` in database
units and a `layer_enclosure` name), and that `kfactory:layer_enclosure:<name>`
entry's `main_layer` is the layer. The layer and width define the value. Missing declarations
are an error, not a zero-width default. Explicit geometry-only ingestion
discards all context.

Pre-XS1 files that used a factory leaf name, a qualified reference with
parameters and a separate angle still require an independent declaration.
For those entries an integer transform can recover the original heading
and reflection when the rounded heading matches. A complex displacement
in that representation is ambiguous between DBU and microns and is
rejected. Reading a file never executes a referenced factory.
[`ForeignProfiles`] collects those entries from the layout-level context lines
(the GDS context structure's non-`SREF` elements, an OASIS file's
`KLAYOUT_CONTEXT`). `port_to_meta` / `port_from_meta` (`port_from_meta_in`,
with the profiles) are the encoding.

### Context metadata

GDSII has no property on a *structure*, so KLayout carries layout and
per-structure metadata in a magic structure named `$$$CONTEXT_INFO$$$`: one
`SREF` per structure, each with `META('<key>')=<value>` properties, and a
`BOUNDARY` for layout-level entries. `ingest` reads it and drops the magic
cell: a `kfactory:info` entry becomes the named cell's `info`, and
`kfactory:ports:<n>` entries become its ports (see *Ports and connectivity*).
Of the layout-level entries only `kfactory:cross_section:<name>` and
`kfactory:layer_enclosure:<name>` are read, to name a foreign port's profile.
A `kfactory:settings` entry is written (see the writer, below) but not read
back: a `Cell` carries no settings and the store keeps none.
The `meta` module parses the value grammar — a `'text'`,
`#<int>` / `#l<int>` / `##<float>`, `nil`/`true`/`false`, a `{'k'=>v, …}` map,
`(…)` list, `[trans:r<angle> <x>,<y>]`, `[layer:<name> (<l>/<d>)]` and an
unnamed `[layer:<l>/<d>]` — with
[`parse_property`] and [`serialize_property`] inverses over [`MetaValue`], and
keeps an unnamed value verbatim ([`MetaValue::Raw`]).

## Definitions and registry

`definition` and `registry` implement the component-definition model,
Rust-first and in memory.

- A `DefinitionMeta` is a definition's registry entry: an id (a stable hash of
  the name), a name, an optional `symbol` (the bundled SVG symbol it
  references, if any), a `DefinitionKind` (`Primitive`, `Abstract`,
  `Composite`, `CrossSection`, `Materializer`), a typed parameter schema (`ParamSpec`), a `CodeHash`, an
  optional `source` (`SourceLocation`: a project-root-relative file and the
  `@cell` line, recorded by the Python SDK), and `deterministic` / `opaque`
  flags. `DefinitionMeta`, its schema and the contract are serde-serializable so
  the store can persist them (see [`gdsf-db`](gdsf-db.md)).
- The **contract** is `params -> Interface`: logical `PortSpec`s (a name, a
  `PortBinding`, terminal attributes and an optional placement). Explicit
  bindings use the same `CrossSectionSpec` as nested circuit parameters:
  `kind: cross_section` (definition and parameters) or `kind: literal`
  (owning dbu_m, ordered bands, core_bands, radius_min, domain, simplify,
  optional label and origin). Only a terminal can instead inherit
  from a connected instance. Optional terminal domain and mirror override
  defaults independently; info carries legacy classifications. A physical port never inherits lazily.
  The interface also carries **pins**: named groups of its port names,
  a declaration that those ports are one connection point. A pin has no
  geometry and no cross-section of its own; it is a name over existing ports.
- The **realization** is `params -> Realization`: drawn `Element`s, realized
  `Port` anchors linked to the interface by name, and an optional `ModuleBody`.
  The realized interface must match the contract.
- A `Provider` supplies definitions and executes contracts and realizations.
  Rust providers run in process; `code_hash` is a build identity.
  Physical comparisons use the realized core bands without a provider.
- `Params` is canonical (defaults applied, sorted by name) so keys are stable;
  `Params::resolve` validates against the schema, coercing numbers so one value
  has one spelling: an `Int` for a `Float` parameter becomes a `Float`, and an
  integral `Float` (magnitude below 9e15) for an `Int` parameter becomes an
  `Int`, so `10` and `10.0` name the same call. `Params::iter` and
  `Params::summary` expose them for display, and `ParamValue::summary` a single
  value.
- A parameter value is `ParamValue::{Int, Float, Str, Bool}` or a **definition
  reference**: `ParamValue::CrossSection(Reference)` / `ParamValue::Cell(Reference)`,
  where `Reference { definition, params }` names a definition bound at
  parameters.
  `ParamValue::Sequence` is a tuple and `ParamValue::Map(BTreeMap<String, ParamValue>)`
  a **mapping**:
  a `BTreeMap` so the encoding is deterministic, and string keys so it mirrors the
  `Params` it nests in. `ParamType::Map` accepts mappings; `ParamType::Sequence`
  accepts ordered sequences, so neither silently accepts the other.
  `ParamValue::None`
  is the **unset** value: `ParamType::accepts`
  takes it for every type, it has its own canonical byte tag, and `Params::resolve`
  reads a `Some(ParamValue::None)` schema default as *optional, defaults to none*
  while `None` is a *required* parameter — so `None` and `0.0` are different
  calls and a gdsfactory `None` default round-trips. A `None` value is written
  to and read from KLayout metadata as `nil`. The
  matching `ParamType::CrossSection` / `ParamType::Cell` accept a reference of
  their kind **or a `Str`**: the type is a *spec* — a resolved reference, or a
  name the cell resolves in its body (`get_cross_section`/`get_component`) — so a
  lazy string default and an existing `.json` circuit resolve against an
  annotated schema, while `Params::resolve` still rejects a cell reference where
  a cross-section is wanted. The reverse holds too: a parameter whose typed
  default is a **lazy string** infers `Str`, and a `Str`-typed spec accepts a
  `CrossSection`/`Cell` reference, so a circuit that spells the same parameter
  as a resolved reference still resolves against the unannotated schema. An
  **unannotated parameter whose default is `None`** is unconstrained
  (`ParamType::Any`): the signature declares no type and the default declares
  none either, so the parameter accepts any value — a cross-section reference
  included — rather than being mistyped `float` from the `None` and rejecting
  the reference. `ParamType::Layer` is a **layer spec**: it
  accepts a `Str` (a layer-map name) or a `Sequence` (a `(layer, datatype)`
  pair), and rejects a float, a bool or a bare `Int` — gdsfactory's KLayout
  layer index, which gdsfactory10 does not have; it
  is the last variant, so a stored `ParamSpec.ty` of an older type still
  decodes. A reference is symbolic — it carries no key — but its
  nested `params` fold into `Params::canonical_bytes`, so a changed bound value
  moves the content key (the encoding starts with the parameter count, a
  little-endian `u32`, so a nested set is prefix-free); `Reference::summary` renders `name(params)` and
`parse_reference` reads that form back (with `parse_scalar` typing one scalar),
so a reference can be edited as text and re-parsed; `parse_reference_with` also
names a **positional** argument from a list of parameter names
(`components.strip(400)` -> `width=400`), which a reference needs because its
parameters are keyed by name.
  `CircuitParam` (in `circuit`) is the serde wrapper for a `ParamValue` in
  circuit JSON: a scalar is plain JSON, a reference is
  `{"kind": "cross_section"|"cell", "definition": …, "params": …}`. A circuit file
  uses the same typed serde encoding for an instance's parameters and, through
  adapters on `CircuitFile`, for a port's cross-section and a route's materializer
  references — so a circuit file never shows the derived `{"Int": …}` form,
  which only the binary store keeps. A JSON array is a
  `ParamValue::Sequence`.
- A parameter may also be an **ordered sequence of parameter values**, `ParamValue::Sequence(Vec<ParamValue>)`
  with `ParamType::Sequence`.
  It is hashable and comparable, so it keys and canonicalizes like any other
  value; the canonical encoding writes a `u32` length then each element.
- `Provenance` is `serde`-serializable; the store derives one from each artifact
  (`Artifact::provenance`) for its realization views.
- **`conventions`** owns the project's naming rules, so no caller re-derives
  them:
  `module_parts(name)` (validation — a separator, `..`, a leading dot, an
  empty segment, or a segment Windows cannot create as a file name is an
  error), `file_for(root, name, extension)` (a qualified
  name's file, dots as directories), `qualified_name(root, path)` (the inverse),
  `module_name(root, path)` (the Python-module rule: a leading `src/` dropped,
  `__init__.py` naming the package), and `leaf(name)` / `module(name)`.
- `cell_name(definition, key)` and `parse_cell_name(name)` encode and decode the
  store's `<qualified-name>$<key:016x>` cell name in one place — and decide the
  unkeyed case (**key 0** is the bare name, an imported GDS cell, with no key
  suffix); the store uses
  them so no other code depends on that convention.

## Factories and artifacts

`artifact` is the store's model of what a project declares and what its
declarations produce. A
`DefinitionMeta` is one immutable **revision** of a factory, keyed by its
`CodeHash` fingerprint.

- `FactoryRecord { id, name, kind, latest }` — a factory's row; `latest` is the
  fingerprint of the most recently registered revision, a browsing hint.
- `Revisions` — `BTreeMap<DefinitionId, CodeHash>`, the fingerprints a caller
  resolves against.
- `Payload` — `Cell` (the geometry is the store's `<factory>$<id>` cell),
  `CrossSection(CrossSection)` or `Materializer(Materializer)`.
- `Artifact { factory, revision, context, params, consumed, inputs, files, extra, bindings, payload, circuit }` —
  a factory's immutable result. `context` is the `ContextId` it was built in, the
  process the call took implicitly. `extra` holds revisions used without
  a result artifact, including unresolved references and failed factory
  calls (sorted; also part of `inputs`).
  `bindings` is the sorted, deduplicated set of short name resolutions
  made here or by consumed artifacts. Each short `NameBinding` hashes the factory
  kind (including an optional model engine), requested name and result:
  empty for absence, one qualified winner or sorted tied candidates.
  A scoped profile binding hashes the PDK package prefix, requested name
  and sorted matching declarations (empty for preset fallback, one for
  success, several for ambiguity).
  A dotted lookup hashes the full name and whether it resolved.
  Both `id()` and `provenance()` include these keys as well as the extra
  revision keys. A selection can affect the result without the factory
  ever being called.
  `circuit` is the `RecordedCircuit` a cell recorded, recomputed with the
  rebuild and ignored by `id()`, so a store
  read projects it without re-running the factory; `None` for a non-cell payload
  or a cell that recorded nothing actionable.
  `id()` is `content_key(factory, revision, context, params, consumed)` (the order of
  `consumed` does not move it), with each `extra` revision appended to the
  consumed keys as `content_key(factory, fingerprint, ContextId(0), &Params::new(), &[])`, so
  two results differing only there do not share an id. Each direct or
  transitive `FileInput` in the sorted, deduplicated `files` also contributes
  a dependency key over the path and optional BLAKE2b-64 content digest.
  `provenance().cell_key()` includes the same dependencies. `call_key()` is
  the call it answers; `valid_for(&revisions)` holds only without name bindings or external
  files (a revision map cannot validate them) and when every recorded revision is
  the fingerprint `revisions` names (a factory it does not name makes it
  invalid); `provenance()` is it as a `Provenance`.
- `CheckRecord { checked, kind, input_hash, status, tool_version, report, tags,
  remote, created_at }`, `CheckKind` (`Connectivity`/`Lvs`/`Drc`), `CheckStatus`
  (`Passed`/`Failed`/`Error`), `CheckReport { format, bytes }` and
  `SubmissionRef { id, sub_id }` — a stored, **rewritable** check result linked
  to the artifact it checked. `input_hash`
  is an opaque fingerprint compared for equality; `report` is the checker's own
  opaque, versioned blob; `tags` maps a problem index to its tag names; `remote`
  is the authoritative external submission (DRC), `None` for a local check.
- `RecordedCircuit { module, names }` — the circuit a cell recorded, stored with
  its artifact: the `Module` (interface, instances, nets, facets) and each
  instance's `DefinitionId` to qualified name.
  `CircuitFile::from_recorded(&recorded)` renders it as the on-disk circuit,
  returning `Err(CircuitError::UnknownDefinition(_))` if a definition cannot be
  named or `Err(CircuitError::Parse(_))` if its bus nets are invalid.
- `call_key(factory, context, params)` — `content_key` with `CodeHash(0)` and no
  dependencies, so every revision's result for a call shares it; the `context`
  is what keeps two processes' calls apart.
- `flatten_inputs(own, consumed)` — an artifact's inputs: its own revision plus
  every consumed artifact's inputs, sorted and deduplicated.

## Schematic projection

`schematic` holds the geometry-free side of the model. A `Module` has an
`Interface` and a `ModuleBody` of `Instance`s (name, definition, params,
optional `Placement`) and `ModuleNet`s. A `ModuleNet` is named and
instance-scoped: its `Terminal`s are `Interface(name)`,
`Port { instance, port }`, `Open` (explicit no-connect), `Ground` (explicit
electrical ground), `Global(name)` (cross-hierarchy global net), or `Tap { bus, slice }` (an explicit tap onto a slice of a wider
bus net). `is_ground_name` and `canonical_global_terminal` convert ground names
(`0`, `gnd`, `ground`, ASCII case-insensitive) into `Terminal::Ground` at
construction; `global_of` and `is_grounded` inspect a net's reference
terminals. `ModuleBuilder` assembles a module incrementally (`port`, `place`,
`place_at`, `net`, `connect`).

**Buses and explicit taps** (`bus` module).
A name with an index range, `base[A:B]`, is a bus — on an interface port, a
terminal's port or interface name, or a net name; a single index `d[3]` is a
scalar wire. `BusRange::parse` reads one and `wires()` lists its wires in the
declared order (`d[15:0]` is MSB first, `d[0:15]` LSB first); `name_width`
computes a name's width in O(1), `wires(name)` returns a bus's wires or the
name itself, and `addressed_port` resolves a bus, sub-range or single-wire name
to its declared bus port. `BusSlice` represents an explicit index slice (`7:4`
or `3`), serialized as its compact string spelling. `check_net_widths(net)`
enforces uniform width across a net's terminals and bus-named net (`Open` and
`Ground` fit any width). `check_bus_nets(nets)` additionally checks that every
`Terminal::Tap` targets an existing net with an in-bounds slice, that tap
references are acyclic (a DAG), and that no two unrelated nets collide on the
same blasted wire name. `next_tap_slice(nets, bus, width)` suggests the next
unused contiguous slice in the bus's own direction. `bus_nets(nets)` expands
buses and explicit taps into scalar per-wire nets by union-find: wires pair by
position (`a[0:7]` to `b[7:0]` joins `a[0]` to `b[7]`), explicit `Tap` edges
join into the tapped bus's canonical wire net, and shared physical scalar ports
join, while unrelated nets never short by name alone. `Module::bus_blast()`
applies `bus_nets` and expands interface ports (one `PortSpec` per wire) and
pins, omitting schematic drawings. `routing_graph::rename_net` rewrites explicit
`Tap` references, ripper anchors, schematic/layout label offsets, per-wire
layout graphs and `layout.route_groups` members atomically; `set_tap_slice`
retargets a tap slice and updates its ripper anchor while invalidating old wire
layout routes.

**Iterated instances and bus pins**. An instance named with an
index range (`inv[15:0]`) is **iterated**: `is_iterated` tells, and
`instance_copies(name)` lists its copies (`inv[15]` … `inv[0]`, or the name
itself for a scalar). A port of an iterated instance is `N · w` wide
(`terminal_width`) and also fits a `w`-wide net (`iterated_port_widths` gives
both): `check_net_widths` takes the fixed width from the net name and every
other terminal, then accepts an iterated port at its fanout or broadcast width
(alone, iterated ports take their fanout), and `bus_nets` expands it in place —
**fanout** gives copy `k` the net's wires `k·w … k·w + w − 1` in declared order,
**broadcast** joins every copy's port to the same wires. `Module::bus_blast()`
also replaces each iterated instance by its copies (same definition,
parameters and placements), and `CircuitFile::with_iterated_copies()` does the
same for a circuit file's instances. `CircuitFile::parse` refuses an iterated
instance that is also an array and any instance whose copies overlap another
instance's (`inv[2]` beside `inv[3:0]`). A pin named with an index range whose
member count is its width is a **bus pin** (`is_bus_pin`);
`bus_pin_members(pins, name)` returns the member ports a range, sub-range or
single wire of it addresses (`o[2]` of `o[1:4]` over `o1 … o4` is `o2`).

## Contracts and circuits

`circuit::CircuitFile` is the plain-JSON on-disk form of a `Module`, identified
by `"gdsf": "circuit"`. Each `CircuitInstance` owns its name, qualified
`definition`, typed `params`, array, virtual flag, absolute `layout` placement,
`relative` physical-placement instructions, layout text offsets, and optional
`schematic` presentation (placement, pinning, headline and text offsets).
Native circuit documents require `"schema_version": 1`, including the
circuit inside a testbench. This first explicit document version is independent
of the cache format. Missing and unknown versions are rejected before
repair: review old bindings before adding the header, replacing implicit
inheritance placeholders with explicit inheritance rather than guessing
intent from a width.
An inherited binding may name a source (`instance`, `port`) on its own net.
This preserves the terminal explicitly exposed by a netlist even if other
members of the same net have different apertures. Without a source,
inheritance requires agreement.
Each `CircuitPort` owns its name, factory, literal or inherited binding, optional explicit
layout placement (`LayoutPortPlacement { position, angle }`;
`None` keeps it as a promoted alias), layout label offset and optional schematic
placement and label offset. Instance and interface-port presentation therefore
have no separate maps joined by owner name.

`pins` groups interface ports; `nets` defines logical connectivity. The
circuit-wide `schematic` holds notes, net wiring, schematic net flags
(`flags: BTreeMap<String, Vec<NetFlag>>`, where `NetFlag { anchor:
FlagAnchor::Port(Terminal) | FlagAnchor::Point([i32; 2]), angle }`) and remaining drawing offsets; `CircuitFile::parse` enforces global-net
invariants (unique, non-empty, non-ground name matching `net.name`) and flag
integrity, while `parse_repairing` drops orphan or stale flag entries.
`layout` holds routing graphs, route groups and remaining layout offsets.
Schematic graphs are keyed by written net name and layout graphs are keyed by
per-wire net name (`bus_nets`); both use
`NetGraph { junctions, edges, materializer, rippers }`, where `rippers:
Vec<TapAnchor>` stores schematic ripper positions for `Terminal::Tap`
endpoints (omitted in JSON when empty and refused in layout graphs).
Each `GraphEdge { from, to, waypoints, free, from_direction, to_direction }`
joins `Endpoint::Port(Terminal)` or `Endpoint::Junction(id)`. Junction positions
and interior waypoints are `[i32; 2]`. Schematic graphs have no materializer;
layout graphs require one. Junction endpoints reserve unique outward cardinal
directions; port endpoints have no reservation.

All schematic information defaults when absent. The serialize-only wrapper
`NoSchematic(&file)` omits circuit, instance and interface-port schematic fields
and symbol artwork while retaining connectivity and physical data. Its `Serialize`
implementation sets a private thread-local flag, serializes the inner value and
restores the previous flag before returning success or an error. Nested wrappers
preserve the enclosing flag. It does not install an unwind guard.

The schema is format-independent serde data. Its types and serialization
adapters work with serde serializers/deserializers; JSON is the project's
current file format, not a requirement of the data model. The same circuit,
including nested parameters and routing graphs, round-trips through YAML with
serde_yaml's recursive singleton-map enum adapter. Schema fields, serialization
adapters and parameter codecs contain no raw JSON values. `CircuitParam` and typed serde adapters encode scalars, sequences,
maps and tagged cell/cross-section references directly. Malformed parameters,
wrong reference kinds and malformed provenance fail deserialization; parameters
are never silently dropped during conversion to a module. A dictionary containing
`kind` is encoded as `{"kind":"map","entries":{…}}`, so even a dictionary shaped
exactly like a reference remains a dictionary on round-trip. Ordinary dictionaries
with an unrelated `kind` value also deserialize as dictionaries. Malformed
`cell`, `cross_section` and escaped-map records are rejected. Unknown fields in the new circuit record types are
rejected, including the former placement maps; there is no compatibility reader.

`CircuitFile::to_module(name)` derives definition IDs from qualified names.
`CircuitFile::from_module(module, name_of)` resolves IDs back to names.
Both representations keep instance placements, relative placement instructions
and both facets' label offsets on the instance; interface-port label offsets
live on the port. Conversion copies those owner fields directly, without
redistributing or assembling name-keyed presentation maps. `NoSchematic` also
works on the shared `Module` representation.

`CircuitFile::declares_circuit` reports whether a text claims to be a circuit:
it looks for a `"gdsf"` field whose string value is the marker **in the text**,
not through the JSON parser, so it answers for a file that does not parse —
which is the case it exists for. A caller can tell a broken circuit from a JSON
file that is not one.
`CircuitFile::parse` and `is_circuit` reject JSON
without the marker, and `CircuitFile::load(path)` reads and parses a file
(`CircuitError::Io` when it cannot be read). `CircuitFile::parse` and `CircuitFile::parse_repairing` both refuse logical
integrity errors: duplicate instance, net or interface-port names; overlapping
interface bus wires; pins or terminals naming an undeclared interface port or
instance (an array element `instance<c.r>` resolves to its base instance via
`array_base`); bus width mismatches; invalid or cyclic taps; and unrelated
wire-name collisions.

`CircuitFile::validate` checks an in-memory circuit with the same marker, name,
bus, presentation and wiring integrity rules as `CircuitFile::parse`. Importers
can reject invalid native circuits without serializing and reparsing them.

`CircuitFile::parse_repairing` heals stale circuit-wide
presentation — orphan facet graphs, stale net/note text offsets, and vanished
`layout.route_groups` members (dropping emptied groups) — reporting each as
`CircuitRepair { facet, what, key }`, while strict `parse` refuses them and
`from_module` validates bus nets and drops stale presentation before returning.
Every other graph integrity error stays a hard error. Schematic graphs may be
absent or partial: connectivity is defined by `nets`. Reading never generates
wires or writes a file. Undeclared terminals, virtual instances,
open and ground markers have no drawable anchor. Layout graphs may remain
absent or partial. Old `wires`/`routes` fields and inline materializer configs
are rejected; references use the canonical form. Editing commands author
schematic connections; loading and importing do not fabricate wiring.
A circuit may also carry
`derived_from: Option<Reference>` — the factory and concrete parameters it was
projected from, or the hand-authored circuit a parameterless cell realizes; it is
metadata, omitted when absent and folded nowhere by `to_module`. JSON is read
and written with serde and serde_json's serialization/deserialization APIs.
`interface_from_ports(ports)` reads a realized cell's
geometric `Port`s back into an `Interface` (each port's cross-section; no
placement — a symbol supplies the anchor).

The in-memory `Module` keeps schematic and physical placements side by side
on each `Instance`; `Module.layout` contains only net routing, route groups and
circuit-wide physical label offsets. `FacetTextOffsets` has separate `nets` and
`notes` maps keyed by target name, with no JSON-encoded composite keys.
`TextOffsets` separates an instance's own
labels from child-port labels. Renaming or deleting an instance carries or
removes its presentation automatically. The editor and SDK read and edit those
owner fields directly. Shared types normally serialize all fields for postcard
storage, with the omission flag set only by `NoSchematic`. `Mirror` retains its
boolean/numeric JSON spelling and uses a tagged binary representation so relative
placement instructions round-trip through the store.

`layout_shapes(module, drawing, route_drawing)` realizes the layout facet: every
placed instance's drawing (given per definition and params) under its layout
transform, plus each graph as its shared materializer draws it — an
unplaced instance contributes nothing. The `routing` module carries the route
model (026):
`NetGraph` and `GraphEdge` in `routing_graph`, `Materializer` (`name` the
qualified factory or the built-in's reserved name, `params` its arguments;
`properties` is the explicit, resolved JSON property map in declared units,
including geometric lengths in microns. No parameter name implies a property.
`domain`/`handles_junctions` record the declared routing domain and junction
capability for selection before placement),
`route_spine(from, from_angle, to, to_angle, waypoints)` — the ports, the
waypoints between, and the ports' outward directions fixing the first and last
segment: a diagonal step at either end (a port that has moved
off-axis) takes an L in that port's own direction, so a manhattan route stays
manhattan — a **single** diagonal step between two ports on the same axis facing
opposite ways bends at **both** ends (a Z), so neither port is met across its
direction
— while a route with a diagonal **between** its waypoints was authored
free and is left as it is — and the **polygon materializer**
`materialize_polygons(points, profile)` — a profile swept along the spine
(`extrude`) to per-band shapes, the start of the route-to-GDS path.

`profile_width(profile)` is the widest core band of a cross-section (its own
width if it names none). A route planner's request vocabulary (ports, keep-out boxes, clearances, plan
options) is not part of this crate.

`NetGraph::spine` resolves both endpoint kinds through `edge_spine`, using the
edge's stored `free` flag. Non-free edges use Manhattan endpoint
repair: ports supply directions and junction endpoints retain their reserved
signed cardinal approaches. Free edges retain their authored interior geometry;
junction endpoints receive local cardinal repair when necessary. Port-to-port
free edges still support literal bare diagonals. Non-free edges cannot contain diagonal interior segments.
Import and manual creation infer intent once; an explicit free gesture or a
waypoint edit introducing a diagonal stores `free: true`. Rendering never
reinfers it. The older standalone `route_spine`/`endpoint_spine` helpers retain
their waypoint heuristic for callers without a stored graph.
`graph_segments` reports rendered indices, coordinates, axes and draggability;
`slid_edge` applies the same checked edit for preview and commit. Splitting an
edge on cardinal approaches preserves its rendered path and reserves both
local directions at the new junction. `NetGraph::through_terminals` follows
opposite reserved arms to find the terminal behind each edge end regardless
of the order or direction of the intervening edges. An unmatched arm or a
cycle with no terminal has no source. `Port::into_inward` turns an outward
interface port by 180° and complements its mirror bit for an asymmetric
profile so the aperture stays on the same physical side.
Tapping an existing junction reuses it;
a diagonal tap is refused until cardinal approaches are authored. Invalid tap
coordinates or indices are rejected without mutation. `validate_geometry`
checks actual post-repair spines for reserved signed directions, self-intersection,
overlap and contacts away from explicit shared endpoints. `migrate_access_directions`
is an explicit, non-mutating legacy conversion: it infers only distinct cardinal
approaches, validates the result and reports ambiguous geometry for repair. Graph
merges rename colliding junction IDs; net merging and renaming update both
facet maps, flags, text offsets, and global terminals together (refusing to
merge two different globals). `plant_net_flag`, `remove_net_flag`,
`relabel_net_flag` (KiCad/Virtuoso per-flag detach semantics),
`make_net_global`, `point_on_spine`, `slide_flags_on_segment`,
and `unused_net_name` manage flags and globals atomically. `unwire_edge`
removes a schematic edge and `remove_net_flag` removes a flag; all flags on a
net count as one connected group. A layout route keeps the net alive: the net and the route stay, a port stays iff a remaining schematic edge,
a port flag, or the route still draws it, and the net is not split; a schematic
edit never touches the route. With no route, the cut partitions its
logical net by the remaining connected components, retaining complete stored
wire graphs and disconnecting singleton ports. It collapses affected degree-two
junctions by joining their rendered spines without changing the path or outer
reservations. A redundant-edge removal preserves the drawing. Failed cuts
leave the module unchanged. Crossings alone never establish connectivity.

Contracts can be evaluated before every parameter is chosen:
`Params::resolve_lenient` applies defaults without requiring parameters that
have none (coercing numbers the same way), for evaluating a contract; the
strict `Params::resolve` validates a realization.

## Cross-sections

A [`CrossSection`] is a pure transverse profile:
an ordered list of [`Band`]s — a layer pair `(layer, datatype)` and `min`/`max`
signed database-unit bounds
— a `core_bands` group (sorted indices into the list, default `(0,)`) naming the
bands whose default port carries the profile, and the minimum bend
`radius_min` the profile supports, the `domain` ([`PortDomain`], default `Unspecified`) its ports
default to, and `simplify`, per-band simplification tolerances
`(band, tolerance)` in database units (gdsfactory's `cladding_simplify` and
`Section.simplify`). The tolerances are the one piece of extrusion policy a
profile carries: an inline reference to the profile round-trips them as a
`simplify` parameter, so a profile with any is never the compact rect form. A
band's order is canonical and `core_bands` is non-empty and in range. There is
one type (no symmetric/asymmetric split); auxiliary bands (cladding, slab) are
just bands outside the core group. `core_band_keys()` is the
core group's `(layer, datatype, width)` bands in database units — the one rule
two ports' profiles must agree on to be **realized** as one route — and
`core_layers()` is that same core group projected onto identity, its
`(layer, datatype)` pairs as an order-independent, deduplicated set. The two
are one source: identity (same medium, width-free) gates a schematic **link**,
realization (layer and width) keeps a route strict. Independently,
`a.requires_opposite_mirrors(b)` tells a caller whether facing ports must
have opposite effective mirror bits: only identical asymmetric apertures
(bands and core indices, independent of labels and bend rules) require it.
This permits checking known handedness before a placement exists. The free
`unify_route_profile(profiles, lenient)` is the one place a route's endpoints
collapse to a single sweep: it returns the shared profile when they are
identical and, when `lenient` is set (the built-in `gdsf.builtin.polygons`
materializer), reconciles endpoints that are the same cross-section apart from
their core-band extents at the **narrowest** core; otherwise it is `None`.

The free [`extrude`]`(path, cross_section, ports, extra_ports, simplify)` sweeps a profile
along a polyline of database-unit points: one or more boundary polygons per
band (a mitered offset of the path between `min` and `max`, on the band's own
`(layer, datatype)`). `ports` names the core group's port at each end (`(start, end)`, or
`None` to omit); each `extra_ports` entry `(band, start, end)` adds a port on
that band at each end, offset to the band's centre and naming the built-in rect
of its layer pair and width; each `simplify` entry `(band, tolerance)` simplifies
that band's offset polylines (Douglas-Peucker, database units) before rounding, and a band the caller names no tolerance for takes the
profile's own `simplify`. The core group carries the physical profile at each
end, not a longitudinal recipe. Band insets move the polygon face and its
terminal together. The edges are offset from `exact` before rounding when the
caller has it (the Python binding passes its input points), and are rounded
once: between vertices a few DBU apart the rounded path turns by many degrees,
and an edge offset along it folds over itself. An empty or wrong-length `exact`
is ignored, for edges and inset spines alike. The end faces are square to the
path's headings (`angles`) when the caller has them, so they lie on the ports,
and to the first and last segment of the unrounded path otherwise. A trimmed
inset end keeps the segment heading. A path that ends where it starts is swept
up to that point; its closing corner is mitered like any other. The two ports
retain their respective headings, including for auxiliary band offsets. Closure
uses the unrounded endpoints within 1e-6 DBU, not just their snapped positions.
A closed path with only two distinct grid vertices is swept as one open strip
with its own segment heading and insets. A closed loop needs its sampled band
offsets to match at the first and last sample; otherwise the extrusion is empty.
Long snapped outlines are checked for self-contact by sweeping edge boxes
along the longer axis and testing candidate pairs with integer orientations.
If too many boxes overlap along that axis, the check switches to the spatial
index rather than scanning all pairs.

Where a segment quad folds over itself (opposite edges cross strictly or the
quad inverts to negative area) or the rounded outline crosses itself — because
the path turns tighter than an edge is far from it or a later part of the path
passes over an earlier one — the band is written as the union of the quads its
segments sweep instead of one crossing walk. For a band straddling the path,
a corner turning by more than about 26 degrees (direction cosine below 0.9)
ends each strip square to its leg. A separate join fills the outside of the
turn up to the miter. This keeps the inside miter from cutting across a short
leg. Smaller turns keep the shared face of the sampled curve.
Each crossed (bow-tie) quad is
split at its scaled crossing point into two positively wound triangles before
unioning so opposite lobes reinforce even when their signed areas cancel, and
any contour pinched or self-touching after snapping to database units is
resolved on the integer grid. A remaining contact, such as a hole touching
its shell, is decomposed into validated triangles with the same coverage.
If this cannot be certified, `try_extrude` returns an error and the infallible
`extrude` returns an empty sweep, never a partial set of bands. When
`keep_exact` is set, unfolded band outlines and port centres retain their
unrounded coordinates when off grid.
Samples belong to the input path, not its deduplicated grid vertices.
Each pair of sampled edges has one value per original point. Runs that
snap together keep the first sample, except at the final face which
retains the last. Core ports carry all bands with their retained end
samples substituted, even for a direct sampled sweep. Unchanged values
keep their origin; a changed face is a derived profile with no factory
claim. Auxiliary ports use their own endpoint samples for
both centre and width. A missing band or a sample count mismatch yields
an empty extrusion instead of substituting a constant width.

A cross-section is *declared by a factory*: the factory is a schema-only
definition of kind `DefinitionKind::CrossSection` (its `params` are the
signature), and a [`CrossSectionRealization`] pairs the factory call's `params`
with the [`CrossSection`] they produced, content-addressed like a pcell's cell.

## Symbols

`symbols` is UI-agnostic. A [`Symbol`] is a drawing plus its ports, parsed from
one SVG with `parse_svg` (or looked up in [`SymbolLibrary::embedded`], built
from the crate's `symbols/*.svg` files (`crates/gdsf-types/symbols/`) embedded with `include_dir`; a build script
watches that directory so adding or renaming a symbol rebuilds the crate).
The library currently holds the 164 glyphs embedded from `crates/gdsf-types/symbols/`
(`design/svg/` keeps the forty-one it was authored from). The SVG
`viewBox` gives `size`, and the parsed symbol is **y-up** (the GDS/world
convention):
`parse_svg` mirrors each point and anchor about the height and negates each port
angle, so the y-down SVG source never leaks into the world. Ports are SVG `<line>`
elements under `class="port"`: the first endpoint is the anchor and the
direction to the second is the outward `angle` (snapped to a quarter turn),
keyed by `data-name`. A symbol is a **drawing plus anchors**, nothing more: it
says *where* a port is drawn, not what it is, so it carries no
domain/width/direction. The authoritative port
set and its cross-sections come from the definition's contract (its
realization), with `anchor_interface` copying the anchor positions onto a
contract's ports. Drawing elements (`path`, `line`, `rect`, `circle`, `polygon`,
`polyline`) are flattened to closed or open polylines ([`Shape`]);
`class="port"` elements are not part of the drawing. A port must have a
non-empty `data-name` and names must be unique within a symbol; a degenerate
arc (coincident endpoints) is omitted, and a zero-radius arc degrades to a
straight line. Because the drawing and the ports share one file and coordinate
system, they cannot drift.

## Schematic layout

`schematic_layout` is UI-agnostic and in the y-up world frame (origin
bottom-left, y up): `symbol_for(interface)` returns a box with port anchors and
an empty
drawing — the fallback for a component with no SVG symbol. Each port's
`placement` fixes it exactly (`position`/`angle`), pins it to an edge
(`side`/`at`), or, when absent, falls back to inputs left / outputs right /
bottom edge (y = 0, angle 270); the box grows to contain every exact position. A symbol-backed
component instead resolves its ports and drawing from the library.
`anchor_interface(&mut interface, symbol)` copies a symbol's anchor positions
onto a contract's ports without changing which ports exist. There is **no**
`interface_from_symbol`: a symbol is not a contract source. It also
returns `orthogonal_route(a, b)`: a straight or Z-shaped route between two
anchors. `schematic_from_layout(placements)` seeds schematic placements from
layout ones (database units): each distinct layout `x` (within 1 µm) becomes a
column and each distinct `y` a row, 200 and 160 schematic units apart, so
left/right and above/below order is kept but nanometre distances are not. The
grid is then compacted, rows first and columns second: neighbouring rows share
one when no column holds an instance in both and their vertical gap is no
larger than the smallest horizontal gap between their instances (columns the
same, transposed), so a staircase folds into one row and a jittered stack into
one column. Instances on one layout spot stack into extra rows, and rotation
carries over.

## Ingest

`gdsf_types::ingest(bytes) -> Result<Library, IngestError>`:

1. Streams `gdsii::parser::GdsParser` once, building cells and elements and
   attaching `Property` events to the preceding element.
2. Builds a name → `CellId` map, then resolves `Sref`/`Aref` names to ids,
   which handles forward references (a cell referenced before it is defined).
3. Marks cells that nothing references as `Library::tops`.
4. Computes each cell's bounding box bottom-up, memoizing each cell's subtree
   box and mapping it through a reference's placement transform. The result
   contains every transformed point: a GDSII placement rotates by a multiple of
   90 degrees, so a child's box maps to a box and the result is exact (any other
   angle makes it conservative); fractional extremes are rounded outward. For an
   `Aref`, the four child box corners are
   transformed once and translated by the per-axis extremes of the row and
   column offsets before rounding, independent of array size. `compute_bboxes`
   is public, so a caller that builds a cell outside this path — the SDK's
   composed circuit — computes its box the same way instead of leaving it empty.

Errors: `Parse` (invalid GDSII), `DuplicateCell`, `UnknownReference`, and
`Cycle` (GDSII forbids reference cycles).

Steps 2–4 are the shared `assemble(header, metadata, cells)`, used by the
OASIS reader too; `ingest` builds the header and the per-cell metadata from the
stream.

### Placement convention

A reference maps a child point `p` to `origin + A * p`, where
`A = Rot(angle) * ReflectX * mag` — reflection about x is applied before
rotation, matching GDSII and gdstk. For an `Aref`, each grid cell adds an offset
in the parent frame: the column step is `(P1 - P0) / columns` and the row step
is `(P2 - P0) / rows`, so the placement for `(c, r)` is
`P0 + c*column_step + r*row_step + A * p`. `abs_mag`/`abs_angle` are stored but
do not affect the local transform.

## Export

`gdsf_types::to_gds(library) -> Result<Vec<u8>, GdsWriteError>` is the inverse
of ingest. It maps the model onto `gdsii::parser::GdsEvent`s and serializes
them with `gdsii::writer::GdsWriter`:

- The library header (version, timestamps, name, units, `reflibs`/`fonts`/
  `attrtable`/`generations`), one structure per cell in order, and each element
  followed by its `Property` events, so properties land inside the right
  `ENDEL`.
- Magnification and angle are re-encoded as GDS eight-byte reals; a value that
  is not representable is a `GdsWriteError::Float`. A boundary whose exterior
  has fewer than four XY points (a closed triangle has four) is a
  `GdsWriteError`; OASIS likewise requires at least three vertices for a
  boundary and never writes a shorter polygon.
- A boundary with more points than `GdsWriteOptions::max_points` (by default
  `gdsii::PORTABLE_XY_POINTS_PER_RECORD`, 4094 with the closing point: a
  32756-byte record, under the `0x7FFF` a reader that treats the length as a
  signed 16-bit value takes; configurable from 4 up to the format limit
  `gdsii::MAX_XY_POINTS_PER_RECORD`, 8190) is
  **fractured**: written as several boundaries that each fit, each with the
  original's layer, datatype, flags and properties. `fracture` cuts the ring
  along a vertical or horizontal line through a vertex (the median or a
  quartile coordinate, on whichever axis leaves the smaller larger side), clips
  each side to its half-plane, and cuts a side that is still too large again.
  On rings without adjacent duplicates, strict vertex counts rule out cuts
  that cannot improve the best split. A lone vertex on a side does not count
  because clipping can discard that side.
  An edge crossing the line is split at one point both sides share, rounded
  once to the database grid. The writer checks the directed edge multiplicity
  of the pieces against the original. If rounding changed the boundary or a
  piece is still too large, it tries a triangulation using existing vertices
  and refuses an uncertified result. Paths
  are not fractured. The `gdsii` writer's `with_multi_xy` (one boundary over
  several `XY` records) stays an opt-in of that crate; `to_gds` does not use
  it.
- Ports are not separate records: a cell's ports are written as
  `kfactory:ports:<n>` entries in the `$$$CONTEXT_INFO$$$` structure (see
  *Ports and connectivity*), the encoding gdsfactory uses, and read back by
  `ingest`.
- `to_gds_with_options(library, options)` writes a `$$$CONTEXT_INFO$$$`
  structure when `GdsWriteOptions::metadata` is set (what `to_gds` defaults to):
  one `SREF` per cell with `info`, ports or supplied settings, carrying a
  `META('kfactory:info')=…` entry, its `META('kfactory:ports:<n>')=…` entries,
  and — for a cell named in `GdsWriteOptions::settings` — a
  `META('kfactory:settings')=…` entry, so a GDS round-trip carries the metadata
  and gdsfactory/KLayout can read it. Each entry on that reference gets a
  distinct property attribute, numbered from zero: KLayout keeps only the
  last value for a repeated attribute. More than 32,768 entries on a single
  cell is an export error. `settings` are empty by default: the store
  keeps none, so the caller that has them (the Python `write_gds`, from the
  component's frozen `settings`) supplies them. `metadata:
  false` writes a geometry-only file.
- `to_gds_with_options` also carries the export **naming**: with
  `GdsWriteOptions::parameterized_names` (the default) it renames every cell
  whose name parses as `<factory>$<key>` and whose `settings` are supplied to
  `<project>.<leaf>_<P><value>…` — `project` from `GdsWriteOptions::project`,
  the parameters in `GdsWriteOptions::param_order` (signature) order, each as
  the uppercase first letter of every `_`-word plus gdsfactory's `clean_value`
  — rewriting the `SREF`/`AREF` names and the `settings` keys with it. Two
  parameterized cells sharing a base — or sharing it with a cell that keeps its
  name — all get a zero-indexed suffix and none keeps the bare name: a
  **generated** base takes `_<i>` inside the cap (a `$` would leave the set and
  the length the name promises), while a cell that keeps its own name takes
  the literal `$<i>`, with an explicit `max_name_length` folding both into the
  cap. Cells without settings and `$$$CONTEXT_INFO$$$` keep their names. The built-in
  `gdsf.builtin.import_cell(source, name)` uses the original structure name
  as its base, without a project prefix or source hash. Its collisions use
  the same export-only suffix rule.
  Suffix allocation reserves every requested base first, so a literal
  `track$0` cannot be shadowed by indexing two other `track` structures.
  `on_name_collision=NameCollision::Error` instead rejects a collision
  before serialization.
- A generated (parameterized) name is a **structure name**: `parameterized_name`
  encodes its definition leaf and every value with gdsfactory's `clean_name`
  map — a minus reads `m`, a dot `p`, `@`, `#`, `%`, `*`, `/`, `,`, `:` and
  whitespace `_`, and other punctuation is dropped — and drops a trailing
  `@<16 hex>` code fingerprint from the leaf. It is capped at
  `DEFAULT_NAME_LENGTH` (32, the GDSII structure-name limit) unless
  `GdsWriteOptions::max_name_length` says otherwise, keeping a prefix plus an
  underscore and eight hex digits of the whole name's FNV-1a hash when it does
  not fit. Two calls that share a prefix therefore do not collide. The project
  prefix keeps its separating dot (KLayout's `library.cell` spelling) while the
  whole name fits the cap, and is dropped when it would leave no room for the
  name itself — so an export with a project writes a name that is **not** inside
  `[A-Za-z0-9_]`; `project_prefix=False` or `max_name_length` (which maps the
  dot to `_`) gives one that is. An imported cell
  (`gdsf.builtin.import_cell`) keeps its original name.
- Without `max_name_length`, every structure name is also reduced to the OASIS
  n-string set: printable ASCII without spaces. Whitespace, control characters
  and non-ASCII characters become `_` (an empty name becomes `_`), in kept
  names and in any project prefix alike, so standard GDSII/OASIS software reads
  the resulting GDS and OASIS names when it converts between the formats. Other
  printable punctuation such as `.`, `$`, `@`, `-` and parentheses is kept.
- An optional `max_name_length` (at least 10) limits **every layout structure**
  name, plain cells and raw identities included. It replaces the n-string pass
  with the stricter set: a minus becomes `m`, other non-ASCII-alphanumeric
  characters become underscores. Overlong names keep a prefix plus an
  underscore and eight hex digits of the cleaned name's FNV-1a hash.
  Collisions are resolved after either pass, using `$<i>` for a kept name
  without a limit and `_<i>` inside the cap for a generated name or when a
  limit is set, in internal-name order. The KLayout metadata structure has a
  fixed protocol name; `metadata=false` omits it.
- The `@<16 hex>` code fingerprint a fingerprinted callback's definition
  carries stays out of the structure name, and needs no metadata entry of its
  own: it is part of the **parameter** the name spells, so the frozen
  `settings` (`kfactory:settings`) already carry it, and the store key
  (`<factory>$<key>`) keeps the definition.
- When the library has at least 4096 elements, `to_gds_with_options` splits
  cells into chunks of at most 1024 elements and encodes the chunks on Rayon's
  work-stealing pool. The first chunk writes the structure header, the last
  writes `ENDSTR`. The writer flushes pending `ENDEL` after properties,
  batches fixed records and ordinary boundary headers, and concatenates
  chunks in bounded waves in file order after
  the serial header and context structure. Smaller libraries and one-thread
  pools use the serial loop; both paths produce byte-identical output.

Ingest → export → ingest is identity for the model, except that a fractured
boundary reads back as its pieces: `tests/export.rs` asserts the two libraries
are equal for a handful of test files and that the first record is a
`HEADER`, and that a 20 000-point disk writes as pieces of at most 4094 points
covering its area. `export.rs`'s `record_tests` asserts that no record of a
6304-vertex boundary or 900-hole plate exceeds `0x7FFF`, and that
`GdsWriteOptions::max_points` controls fracturing and rejects out-of-range
values.

## OASIS

`gdsf_types::to_oasis(library) -> Result<Vec<u8>, OasisWriteError>` and
`from_oasis(bytes) -> Result<Library, OasisReadError>` are the OASIS (SEMI P39)
counterparts of export and ingest, over the same [`Library`].

- The writer emits plain OASIS 1.0: every record states all of its fields (no
  modal state), and no name tables, `CBLOCK` compression or validation
  checksums are written. Boundaries and boxes become `RECTANGLE`s or
  `POLYGON`s, paths `PATH`s, texts `TEXT`s, references and arrays `PLACEMENT`s
  with a lattice or vector repetition, element properties `S_GDS_PROPERTY`
  standard properties, and a cell's `info`, ports and settings `KLAYOUT_CONTEXT`
  properties carrying the same `META('…')=…` lines the GDS writer puts in
  `$$$CONTEXT_INFO$$$`. What OASIS cannot express — a `NODE`, a round-ended
  path, an odd or absolute width, an absolute magnification or rotation, a
  negative number, a non-integral array step, or a `TEXT` string with a byte
  outside printable ASCII `0x20`..`0x7e` (an OASIS a-string) — is an
  `OasisWriteError`, never a silent drop or a label that standard GDSII/OASIS
  software refuses. Property values, including `KLAYOUT_CONTEXT` metadata, are
  written as b-strings and may carry non-ASCII text.
  `to_oasis_with_options(library, options)` applies the same
  `GdsWriteOptions` naming and metadata switch as `to_gds_with_options`.
  Multi-cell libraries with at least 4096 elements encode cells on Rayon's
  pool into per-cell buffers and concatenate them in file order; smaller
  libraries, single-cell libraries, and wasm use the serial loop. Both paths
  produce byte-identical output.
- The reader accepts the full OASIS 1.0 record set a foreign writer emits: name
  tables with implicit and explicit numbers and forward references, modal
  variables, relative coordinates, every point-list and repetition type,
  `CBLOCK` deflate (via `miniz_oxide`) and `END` table offsets. It maps what
  GDS lacks as KLayout reads it: rectangles, polygons, trapezoids and compact
  trapezoids become boundaries; circles become single-point round-ended paths
  of the diameter; paths map flush/half-width/explicit extensions onto GDS path
  types; only a lattice (or placement) repetition becomes an array reference,
  others expand to one element per position; `S_GDS_PROPERTY` becomes element
  properties and `KLAYOUT_CONTEXT` a cell's `info` and ports. The library name
  is `LIB` and its version 600. Polygon and path point lists are appended to
  one per-cell arena and referenced by spans, so a modal point list is reused
  without copying it. A cell's metadata is attached by the shared
  `assemble_with_references` step. After parsing, multi-cell OASIS libraries
  with at least 4096 elements convert remaining cells to model elements on
  Rayon's pool in file order; smaller libraries and wasm use the serial loop.
  For non-wasm callers on multiple threads with at least 64 KiB of input,
  completed cells that do not reference name tables or carry properties are
  handed to Rayon for conversion as soon as the next cell starts, overlapping
  parsing with conversion; any cell that references name tables or carries
  properties stops the handoff and the remaining cells convert in file order
  after parsing.
- On native multi-threaded builds, `ingest` / `ingest_with_metadata` streams
  GDS streams of at least 64 KiB, dispatching each completed structure range
  to Rayon's pool while scanning continues. Simple boundary/path structures
  are decoded from raw records with strict record-length validation while
  accumulating leaf bounding boxes in the same pass, falling back to the
  event parser for any other structure or malformed input. Five-point
  contours stay inline in `Contours` without heap allocation. Reference-free
  libraries skip the reference scan and reuse accumulated leaf bounding boxes.

## Example: `inspect`

Run with `cargo run -p gdsf-types --example inspect -- [file]`. Builds a small layout with
`gdsii::writer::GdsWriter` and parses it back, or reads a given file, printing a
summary of each event. It uses the `gdsii` API directly and does not exercise
the domain model.

## Example: `normalize_circuit`

Run with `cargo run -p gdsf-types --example normalize_circuit -- <file>...`. Loads
each circuit file and writes it back in the current canonical JSON form — the regeneration
step after a JSON-format change.

## Tests

`tests/ingest.rs`:

- Ingests all 382 `.gds` files under `vendor/gdsfactory-test-data/gds` with zero
  errors.
- Checks cell names, element counts, tops, and bounding boxes against
  independently-produced ground truth (computed with KLayout's `klayout.db`,
  not this crate) for `bend_euler.gds`, `array.gds` (array reference), and
  `mzi.gds` (rotated references).

`tests/definitions.rs`:

- A parameter-dependent contract (an N-way splitter) yields the expected ports.
- Content addressing: the same definition and parameters share one cell;
  different parameters differ; a changed `CodeHash` changes the key.
- Non-deterministic definitions are never cached.
- A realizer whose ports do not match the contract is rejected.
- Invalid parameters (missing, unknown, wrong type) are rejected.
- `Provenance` records the definition, params and code hash.
- `ModuleBuilder` records instances and nets.

`tests/domain.rs` covers the geometry predicates and port extraction.

`stroke`'s unit tests cover each pathtype (0, `None`, 1, 2, 4) and the custom
extensions, a multi-segment mitered join and a diagonal, comparing the stroked
region with a hand-built boundary by boolean XOR; degenerate paths (fewer than
two distinct points, or a non-positive width) stroke to nothing.

`tests/units.rs`: the default grid is 1 nm; every grid value round-trips;
off-grid values snap (ties away from zero); a 5 nm grid follows its units; a
non-finite or out-of-range length is refused.

`tests/schematic.rs`:

- `symbol_for` places placement-less ports along the bottom edge;
  `orthogonal_route` is straight or Z-shaped.
- `schematic_from_layout` keeps column/row order, never puts two instances
  on one spot, folds a staircase into one row and a jittered stack into one
  column.
- `anchor_interface` leaves a port's cross-section alone and only copies the
  anchor's placement.

`tests/export.rs`:

- `ingest → to_gds → ingest` yields an equal `Library` for several test files.
- The exported bytes begin with a `HEADER` record.

`tests/oasis.rs`:

- `ingest → to_oasis → from_oasis` yields an equal `Library` (names, units,
  tops, elements, per-cell `info`/`ports`, bounding boxes) for several test
  files.
- KLayout-written OASIS files (default and strict mode) read as their GDS
  sources.
- Hand-encoded records KLayout's writer never emits (all compact trapezoid
  types, trapezoids in both orientations, a circle, every point-list and
  repetition type, relative coordinates) read as KLayout reads them, against a
  `shapes.json` ground truth.
- Unrepresentable elements (an odd-width or `NODE` element) are
  `OasisWriteError`s; a truncated stream and non-OASIS bytes are errors.

`artifact`'s unit tests: an artifact's id does not depend on the order of
`consumed` but moves with its revision and with an `extra` input, while its call
key does not; an artifact
is valid only when every input is the caller's revision (an unknown factory or
a changed child invalidates it); inputs flatten sorted and deduplicated.

## Not implemented

- Composite realization: laying out a `ModuleBody` (placing instances, routing
  nets), and routes as definitions.
- Deriving a schematic from a realized layout (the layout-driven projection).
- Linking a `Cell`'s geometric ports back to a logical `PortSpec` `Interface`
  as a group (the ports carry the semantics, but there is no stored `Interface`
  to compare against).
- The Python provider (subprocess, uv venv).
- Cross-hierarchy connectivity (instance-scoped `ModuleNet`s exist in the
  schematic model but are not tied to realized geometry).

## Editable symbols

`symbol_edit::import_svg` normalizes external SVG artwork before flattening to
`Shape` (`import_svg_with_font` takes the font `<text>` renders in). `to_svg`
writes drawing and anchors in one SVG using the existing y-down file/y-up world
convention. `GRID_STEP` is the five-unit symbol snap grid and `snap_to_grid`
rounds a position onto it. The editor's working draft (undo history, drawing
gestures, text labels, port placement) is host state, not part of this crate.

`Provider::schematic_symbol` optionally supplies project-authored appearance,
separately from `Provider::layout`.

A `SymbolPort`'s `name` is the port's only identity; it is the stable name that
joins interfaces, routing and connections, so the symbol never diverges from
the layout's port names. A port is stored as an SVG `<line data-name>` and
recovered on parse. Every bundled preset places its port anchors on the
five-unit snap grid, with the lead meeting the anchor. `SymbolPort.position` and
`PortPlacement.position` use integer coordinates (`[i32; 2]`); generated and
imported anchors round to that grid. Each bundled drawing primitive also
declares its own unfilled black stroke and width, so external SVG editors
display line art even when importing without root presentation.

`SymbolLibrary::presets()` reads each symbol's root: a `data-category` makes it a
gallery row and `data-label` names it, sorted by label. `data-category` must be
one of `PRESET_CATEGORIES` (Photonics, Quantum, RF, MEMS, Analog); a symbol with
no `data-category` is resolvable but never shown. `names()` lists every symbol. A
symbol is looked up only by its own name; an old name a project still references
is served by a copy of the canonical SVG under that name, not by an alias table.

Every curated preset has at least one pin, and its anchors
meet the drawing. Fiber array exposes six terminals, Optical switch and Tunable
Coupler four each, and Waveguide loop array twelve (one at each end of its six
independent paths). Modulator has two optical anchors and one electrical control
anchor; Electrode pair uses the two upper contacts. Bent taper anchors sit at the
wide input and narrow output. Spiral, Circular spiral and Serpentine delay each
have one continuous, non-crossing path between their two terminal anchors.

The Quantum gallery includes the Quantum RF artwork for Josephson
junction, SQUID, transmon, fluxonium, quarter-wave and half-wave resonators,
and capacitive and inductive couplers, with editable port anchors. Provenance
is recorded in `crates/gdsf-types/symbols/SOURCES.md`.

`symbol_edit::layout_ports` uniformly fits physical drawing/port bounds into the
symbol canvas, centers unused space and preserves y-up orientation. Degenerate
or single-port layouts remain finite and centered.

Saved SVGs include `data-angle` in the SVG's y-down frame so noncardinal angles
round-trip through parsing and the y-up flip. Legacy stubs without this
attribute keep their existing cardinal-vector parsing behavior.

`CircuitFile.symbol` is optional source metadata for the circuit as a component:
a bundled symbol name or package-relative SVG path. Older files omit it. It
round-trips with the circuit declaration; conversion to the logical `Module`
excludes it. A host retains these declarations separately when saving edited
modules, so symbol references survive ordinary Save.

`symbol_placement` carries the port domains (`PortDomain`) a bundled symbol's
anchors declare (`preset_domains`, `svg_domains`); domain annotations are bundled
SVG presentation metadata and never change serialized port schemas.

`Shape::filled` marks solid contours; adjacent filled contours export as one
compound path so glyph counters remain open. `to_svg` declares unfilled black strokes on line art and anchor primitives,
and explicit solid compound paths for text,
so exported and saved symbols do not rely on root styling in external editors.

Instance text positions are saved with the instance: `schematic.text_offsets`
for schematic labels and `layout_text_offsets` for physical labels. Their `labels`
and `ports` maps separate component captions from child-port captions. Interface
ports own their label offsets; circuit-wide net/note offsets remain in the facet.
The shared `Module` keeps the same ownership. Offsets are in the active facet's
world units (positive y up); missing entries use automatic placement. Component
text follows its component; net text follows its route anchor. `move_text` commits
one undoable offset and `reset_text_position` restores automatic placement.
