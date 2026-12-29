# `gdsf-sdk` crate

A session with no explicit context uses the store’s selected process for native lookups. Explicit builds supply their own context; the selected pointer is not a mutable input to an ongoing build.

Path: `crates/gdsf-sdk`. A library crate. `python::project_python` starts the
project interpreter in the project root with UTF-8 mode (`PYTHONUTF8=1` and
`PYTHONIOENCODING=utf-8`), so piped Windows Python output is UTF-8 rather than
the locale code page.

The user-facing SDK: an ergonomic, session-style API over the store so callers
never touch the substrate.

## Dependencies

The open **facade**:
it depends on the whole open stack so a Rust caller has the same reach as the
Python SDK, and `gdsf-python` binds it alone.

- `gdsf-db`, `gdsf-types` — the store and the model.
- `gdsf-scan`, `gdsf-project` — Python-source scanning and project scanning.
- `gdsf-scene`, `gdsf-render` — the retained layout scene and headless PNG.
- `gdsf-schematic-adapters`, `gdsf-picyml` — `.pic.yml` / kfnetlist lowering.
- `gdsf-units` — scalar unit conversion and annotation predicates.
- `gdsf-kernel` — the integer geometry kernel.
- `gdsf-qr`, `gdsf-fonts` and `thiserror`.

It re-exports `gdsf_db`, `gdsf_types`, `gdsf_scan`, `gdsf_project`, `gdsf_scene`,
`gdsf_render`, `gdsf_schematic_adapters`, `gdsf_picyml`, `gdsf_units`, `gdsf_qr`,
`gdsf_fonts` and `gdsf_kernel`, plus `Element`, `ElementKind`, `Port`,
`SpatialIndex`, and `StoredCell`.

## API

- `Project::open(path)` — opens (creating if needed) a project backed by the
  store; refuses a store written by an incompatible format
  ([`SdkError::Db`] wrapping `DbError::UnsupportedFormat`). On native targets
  this is an LMDB environment; on wasm it is the table host `gdsf-db`
  resolves for `path`.
- `Project::open_memory()` — a project over a fresh in-process table host; no
  file is touched.
- `Project::revision()` — how many write transactions have committed changes
  to the store, in any process (`gdsf-db`'s revision).
- `Project::reset()` — empties the store in place and forgets the current
  revisions, so every later build re-runs; an environment change cannot be
  seen by a factory's fingerprint, so its stored results are invalid. The
  store stays open, so other processes' handles keep working.
- `Project::open_or_regenerate(path)` — as `open`, but a format mismatch is not
  an error: the store is cleared and recreated (it is a derived cache) — the
  directory on disk, or the registered table host on the web — a
  warning is printed, and the returned `bool` reports that it happened.
- `Project::session()` — a `Session` on a consistent snapshot;
  `Project::session_with(current)` is one resolving against the given
  `Arc<Current>` instead of the project's (for a caller holding an older
  revision of a factory).
- `Project::transaction()` — a `Transaction` (one writer at a time).
- `Project::import_gds(bytes)` —
  ingests GDSII or OASIS (dispatched on the `%SEMI-OASIS` magic bytes) and stores
  every cell (replacing existing ones), recording the library name, version
  and units; returns the number of cells stored. A file
  whose units differ from the store's (recorded, else the default 1 nm grid)
  is refused with `SdkError::UnitsMismatch` once the store holds any cell,
  since every stored coordinate would be read at the file's scale.
- `Project::export_gds()` — serializes the whole stored library back to a GDSII
  byte stream (via `gdsf_types::to_gds_with_options`), with parameterized cell
  names and no project prefix; the caller writes it to a file.
- `Project::export_gds_named(project)` — as `export_gds`, prefixing each
  parameterized cell name with `project` (`[project].name`). `Session`'s
  `gds_write_options(library, project)` gathers the settings and signature
  order the naming needs, and `Session::export_cell_gds_named(cell, project)`
  is the one-cell form.
- `Session::export_cell_oasis_named(cell, project)` — a single stored cell and
  its referenced closure as OASIS, sharing the closure selection and metadata
  naming of `export_cell_gds_named`. Custom layout export uses these two methods
  rather than serializing unrelated cells.
- `Project::export_oasis()` / `export_oasis_named(project)` — the same library
  as an OASIS byte stream (via `gdsf_types::to_oasis_with_options`), with the
  same parameterized naming and settings.
- `Project::set_current(current)` / `current()` — the `Current` revisions every
  later session resolves against;
  `update_current(change)` changes them in place, copying them only while an
  earlier session still holds them (the Python binding inserts each
  declaration this way).
  `Current { revisions, fallback_to_latest, schemas }` (`schemas`: declarations
  the caller holds, consulted before the store's revision rows when a
  fingerprint matches, so a declaration not yet written still canonicalizes
  its calls; `revisions` and `schemas` are shared behind `Arc`, so cloning
  `Current` for a per-call session copies handles and a mutation copies through
  `Arc::make_mut` only while another holder exists): `Current::declared(revisions)` is
  exactly what a Python process declared (a factory it does not name resolves
  to no revision, so an artifact with that input is not current);
  `Current::over_latest(revisions)` is what a scan saw, over every other
  factory's latest registered revision; the default names nothing and falls
  back, so "current" is "latest".
- `Project::compact_to(destination)` — writes a compacted copy of the store to
  a new directory (LMDB reuses freed pages but never shrinks its file); it
  refuses a destination that already holds a store (its own path included);
  an in-memory store cannot compact.
- `Project::register(&[meta])` — registers factory revisions in **one**
  transaction, reading first so an unchanged declaration takes no write lock;
  writes only a new revision or a moved `latest` pointer, and returns how many
  changed.
- `Project::publish(&build)` — publishes a `Build` in **one** write transaction,
  returning how many artifacts were new; an empty build opens no transaction.
- `Project::cleanup(keep)` → `Cleanup { artifacts, cells, revisions }` — removes what
  no retained root reaches: the roots are every artifact current for the
  factories' **latest** revisions plus `keep`, and everything they consumed is
  kept, transitively. Unreachable artifacts go with their cells and their
  candidacy; revisions that are neither latest nor named by a kept artifact go
  too. Imported cells are not artifacts and stay, and every stored cell that is
  neither an artifact's cell nor content-addressed keeps what it places: its
  `<name>$<key>` targets, and those of the content-addressed cells it places
  (transitively), are roots too. A content-addressed plain cell (a route cell:
  named `<name>@<16 hex>` and holding content that hashes to it,
  `is_content_addressed_cell`) is not a root: it stays while a kept artifact's
  cell or a root cell places it (through other content-addressed cells), and is
  removed otherwise (`cells` counts those); a user's cell that only has the
  name's shape is a plain cell. It decides inside the write transaction that
  deletes, so no commit lands between what it keeps and what it removes. It
  also takes the store's lock file (`<store>/gdsf.lock`) exclusively and
  returns `SdkError::Busy` while any build holds it, so no build that looked up
  what it removes has its publish refused.
  `Project::build_lock()` → `BuildLock` takes a build's shared lock (waiting
  while a cleanup runs; released on drop); a store with no directory (in
  memory, the web) has no lock, and neither does a store directory this
  process cannot write (its builds can only be hits); an existing lock file
  it cannot write is opened read-only, which still locks. Soundness does not
  depend on the lock: cleanup decides in its transaction, and `publish`
  re-checks in its own.
- `Session`: `names`, `cell_count`, `version`, `cell`, `require_cell`,
  `library`, `units`, `overlapping(region)`, `cells_using_layer(layer,
  datatype)`, `parents_of(child)`; the factory reads `definitions` /
  `definition(id)` (each factory's **latest** revision), `factory(id)`, `factories`,
  `revision(factory, fingerprint)`, `revisions(factory)`, `latest_revisions`;
  resolution against the session's `current()`: `fingerprint(factory)` (the
  `Current`'s fingerprint, else the latest when it falls back),
  `current_revision(factory)`, `canonical_params(factory, params)` (resolved
  against the current revision's schema, so omitted defaults name the same
  call; each reference parameter's own parameters are canonicalized against
  its factory's current schema too, recursively, so `strip(width=1)` and
  `strip(width=1.0)` name one call; `stage` canonicalizes the same way),
  `is_current(artifact)`, `artifact(id)`, `artifacts()`,
  `stale_staged(build)` (the staged artifacts that could no longer be
published: one whose consumed artifacts or placed cells neither the store nor
a still-publishable staged artifact holds; reads only), `resolve(factory,
params)`, `unknown_inputs(factory, params)` (the stored
  declarations of the input revisions of a call's candidates that have no
  current fingerprint here, each once, so a caller can observe them from
  their source files), `lookup(build, factory, params)`,
  `stage(build, meta, params, output, consumed)`; the kind views
  `cross_section(definition, params)`,
  `cross_sections(definition)`, `materializer(name)`, `materializers()`; the
  realization views `realization(definition, key)`, `realizations(definition)`,
  `realized_interface(definition, params)`, `realized_cell(definition,
  params)`, `realized_at(definition, key)`, `current_key(definition, params)`;
  `verify()`; and `module_port(module, terminal)` (a terminal's port placed
  by its instance's layout transform: position and outward angle, reflected
  about the x axis, then rotated),
  `compose_layout(module, name)`, `compose_layout_with(module, name, component_routes)`,
  `export_layout(module, name)`, `export_layout_with(module, name, component_routes)`.
  Layout composition walks every edge of each net's stored graph, including
  junction-to-junction edges. Net ports must share one resolved cross-section,
  except that a net whose materializer is the built-in `gdsf.builtin.polygons`
  rejects conflicting known effective port domains in both preview and composition,
  and reconciles a same-medium **width-only** change at the narrowest core
  (`gdsf_types::unify_route_profile`). A **declared**
  materializer validates its own ends at realization,
  so a net whose ports differ is not refused: its profile is the strict match,
  else the narrowest core, else the first port's, and serves only the
  junction ends and the fallback sweep. Junctions require a materializer that
  declares `handles_junctions`. Composition validates cardinal
  reservations and the actual shared spines, rejecting overlaps and early joins
  before materialization. Per-net polygon union removes
  overlap at joins. Component materializations are keyed by `net:edge`.
  `route_materialization_request(module, net)` resolves an independent net's
  spines, unified profile, each edge's `ends` (`[from, to]`: an endpoint
  port's own cross-section, or the unified profile at a junction), endpoint
  frames (pose including exact point and reflection, and effective domain),
  materializer config, units and consumed revisions. A host hands a declared
  materializer each edge's `ends` as its spine's `start`/`end`, so it can place
  a transition. Stored and directly composed polygon sweeps orient each
  asymmetric spine from the starting frame or the opposite of the ending
  frame. Equal bits on two facing terminals are incompatible. Through a
  junction, the opposite reserved arm supplies the remote terminal's hand
  at the local position and angle, even on a junction-to-junction edge.
  Perpendicular taps do not set the trunk's hand. An asymmetric run with
  no reachable through terminal is ambiguous. The built-in sweep also
  rejects a T whose tap ends at the centreline short of a band entirely
  on the vacant side. Symmetric profiles retain their given point order.
  `route_materialization(request)` reads its current internal cell artifact;
  missing referenced cells or consumed artifacts make it a miss.
  `Project::store_route_materialization(request, elements)` stores polygon
  sweeps/unions or the bend/straight placements produced by the materializer.
  Composition reuses a current result by copying its elements into the host,
  preserving flat bend/straight placement. A host records those copied
  artifacts as dependencies with `realize_recorded_with_consumed`.
  Recorded cell circuits carry the netlist and both facets' placements with
  the artifact, but no fabricated geometry: connectivity is the netlist's and a
  facet's graph is presentation. Opening a cached circuit
  does not rerun its factory.

- `Transaction`: `insert_cell` (fail if exists), `save_cell` (overwrite),
  `update_cell(name, edit)` (load, mutate, save with a version check),
  `delete_cell`, `set_units`, `commit`, `abort`; `register(meta)` (writes the
  revision if new and the factory row if new or its `latest` names another
  revision; returns whether it wrote), `put_definition(meta)` (=`register`),
  `definition(id)` (the latest revision, read inside the transaction),
  `publish(&build)`,
  `realize(definition, code_hash, params, cell)`,
  `realize_recorded(definition, code_hash, params, cell, recorded)`,
  `forget_artifact(id)`, `forget_realization(definition, key)`,
  `forget(definition, params)`, `forget_definition(id)`. `commit` **aborts**
  instead when the transaction wrote nothing, so a no-op adds no revision.

### `Component`: building a cell

`gdsf_sdk::Component` (`src/component.rs`) is the cell builder every authoring
front end uses; the Python
extension's `Component` is a thin binding over it. Everything is in database
units.

- **Composition:** `compose_layout`/`compose_layout_with` expand buses and
  explicit taps via `Module::bus_blast()` (one physical port, connection and
  route per wire; `route_materialization_request` looks up wire nets via
  `bus_nets`), and expand an iterated instance into its copies.
  `instance_port` resolves a per-wire name of a child's **bus pin** (`o[2]` of
  `o[1:4]`) to the member port at that position. They place every instance
  the layout facet gives a placement, and (a connection places its instance)
  derive a placement for an instance the facet omits from its net's
  already-placed partner, in net order; an instance neither reaches is left
  unplaced. The composed cell carries the module's interface ports: a **placed**
  interface port (`spec.layout = Some(LayoutPortPlacement { position, angle })`) lands at its explicit position and outward orientation (and
  `module_port` resolves it as a route endpoint facing the opposite inward
  direction `(angle + 180°) % 360`, complementing the mirror bit for an
  asymmetric profile after inheritance and overrides). Inheritance uses
  the source's effective mirror, including its layout reflection. The exported port
  retains its outward angle and mirror bit. Sources must agree on the value,
  label, handedness and effective domain; different origins and disagreeing
  info entries are dropped. Explicit factory bindings resolve to a realized
  cross-section, literals require a matching grid. Terminal overrides apply
  after resolution. Legacy type is metadata, not a physical routing constraint.
  Missing and conflicting inherited values are routing errors. An unplaced
  (promoted) interface port is the first instance port on its net, placed where
  that instance landed, with the interface name and cross-section; an unplaced interface port on no net, or whose instance is unplaced,
  is omitted.
- **Identity:** `new(name)`; `name()` (the gdsfactory name, `<leaf>_<params>`,
  when `display_name` is set, else the raw name; a display name is a structure
  name, encoded and capped at `gdsf_types::export::DEFAULT_NAME_LENGTH`,
  see `Session::display_name`), `factory_name()` (the
  qualified factory), `function_name()` (its leaf, `None` for an anonymous
  cell), `display_name()`/`set_display_name`;
  `set_name`/`set_key` (the backend's setters: `name` is the identity half of
  the cell name); `key` (the artifact id, 0 before it has one); `cell_name()`
  (`name$<key>`, from `gdsf-types`' `cell_name`); `reference`/`set_reference`
  (the definition reference it was realized from); `revision`/`set_revision`
  (the fingerprint of the factory revision that made it).
- **Shapes:** `add_rectangle(layer, from, to)` (a closed five-point boundary);
  `add_polygon(layer, points)` (closed when it has at least three points);
  `add_path(layer, width, points)`. A layer is a `(layer, datatype)` pair.
- **Ports:** a component has `Port`s only. `add_port(name, position, angle,
  cross_section)` adds one; `extrude(path, cross_section, endpoint_profiles, ports,
  extra_ports, simplify)` sweeps a profile with `gdsf_types::try_extrude`, adding its
  geometry and core ports with their physical endpoint values. If a nonzero
  band inset prevents the sweep, it returns `ComponentError::InvalidInset`
  before changing the component. A fold that cannot be resolved on the grid
  likewise returns `ComponentError::InvalidSweep` without mutation.
  `extrude_with_precision` can keep unsnapped outlines and port centres.
  `ports()`, `port(name)`,
  and `port_specs()`, the definition interface derived from the ports (name and
  cross-section). A port carries `mirror`: the **start** port
  of an extrusion of a profile that is not symmetric about its core is `true`,
  every other port `false`. A placed port transforms the exact point before
  rounding and composes handedness by XOR with the reference reflection,
  including circuit promotions and array elements. Initial handedness
  follows `CrossSection::is_asymmetric` (gdsfactory's own
  predicate). `Placement::of_port` carries the bit. `connect_instance` uses
  both port mirrors to check the proposed join, not to choose a reflection.
  `set_port_mirror(name, mirror)` is how an owner sets it
  (`set_port_type`'s analogue; a port is a read-only view).

- **Bounds:** `bbox()` is the union of the component's own shapes (a
  boundary's and box's points, a path's **stroked** bounds, a text's origin)
  and each instance's child bounds, placed. A component
  from `from_cell` that has not been changed since returns the cell's stored
  bounds, without its children.
- **Instances:** `add_ref(child, origin, angle, reflection, mag) -> InstanceId`
  appends an `Sref` to `child.cell_name()`, records the child's key in
  `dependency_keys()`, and keeps a summary of the child (cell name, ports,
  `bbox()`) and its `Placement`. `add_ref_array(child, origin, angle,
  reflection, mag, columns, rows, column_pitch, row_pitch)` places an array as
  one `Aref` with pitches along the reference's own axes. `from_cell` keeps
  an imported array as one instance with its name and both step vectors. It
  exchanges rows and columns when the file steps exactly along the opposite
  axes. A slant, even one DBU at a corner, survives in placements, ports and
  `to_cell`. The scalar pitches in `instance_array` and the recorded circuit
  are only the local column x and row y components; they cannot encode skew.
  `instance_bbox` and `instance_ports` span every element, and `flatten`
  expands the array. Reads: `instance_placement`, `instance_ports` (the
  child's ports placed), `instance_port(name)`, `instance_bbox`. On an array,
  `instance_port` also resolves an element port `<port>_<row>_<col>`
  (1-based) to the child's port shifted by that element's
  offset, named by the element; `connect_instance` with such a name moves
  the array until that element meets the target and records the element name
  in the connect, so the terminal is the schematic's `inst<ia.ib>,port`.
  `remembered_child(name)` shares the parent's in-memory hierarchy and
  grid so the child can still resolve its own descendants.
  `reference_component(id)` returns a **new** component holding only that
  reference (its element, placement, parent grid and remembered children),
  which is what `Instance.to_component` flattens. `copy_from(&source)` copies
  every live placed reference (preserving exact placement, magnification,
  off-grid `exact`, array extents and explicit instance names), all non-reference
  elements (boundaries, paths, labels), remembered children, imports,
  dependencies and internal connect intents from `source` into `self`,
  returning `(source_id, copied_id)` pairs in placement order. `remove_instance(id)`, and
  `absorb`, **tombstone** the reference: its `Placed` slot stays (marked
  `removed`) so every later `Instance` handle keeps its index, and
the tombstone's reads raise `NoInstance`, with `instances()`, bounds and labels
  skipping it.
- **Off grid** (issue #29) is **derived,
  never set**. Each live reference carries an `exact` flag:
  `add_ref_exact(child, placement)` sets it (Python's `add_ref_off_grid`),
  and `connect_instance` sets it when the port it joins is exact.
  `is_off_grid()` is true when an exact reference's placement is not on grid
  (`has_exact_placements()`) or when any port is exact.
  `has_off_grid_placements()` reads whether any live reference's placement is
  not on grid (not Manhattan, i.e. not a multiple of 90 degrees with an
  integer magnification, or an off-grid origin), and
  `has_settled_off_grid_placements()` whether a reference that is not exact
  is, so a plain reference turned off the quarter turns does not make its
  holder off grid: it is baked when the cell returns. `Placement::settled()` snaps a
  Manhattan placement's origin to the grid and leaves any other placement's
  origin unrounded (`cleaned()`, which only removes float noise within 1e-6
  dbu). `add_ref_placed(child, placement) -> InstanceId` keeps the placement
  as given. The transform operations settle the composed placement when the
  previous one was on grid and the reference is not exact, and keep it clean
  otherwise, and
  `connect_instance` joins an exact port exactly and settles otherwise, so a
  Manhattan move snaps as gdsfactory's does while a rotation by an arbitrary
  angle, and every joint after it, is exact in double precision.
  A reference's bounds are its child's turned box, except an exact reference
  off the quarter turns, which is bounded by its child's convex hull placed
  (`Child::hull`, from `Component::hull()` or the stored cell's own shapes),
  so a reference that stays live measures what its baked geometry would.
  `instance_ports` and `instance_port` place ports with `Placement::port`.
- **Exact shapes and ports.** `add_polygon_exact` stores the rounded Boundary
  and, when any point is off grid (more than 1e-6 dbu from an integer, so
  micron-to-dbu float noise is not off grid; `is_on_grid`), keeps the exact
  `f64` points in `Boundary::exact`. `add_port_exact` sets `Port::exact` only
  when the position is off grid. `Boundary::exact_points()` returns the exact
  points only while they still round to `xy`, so a boundary edited after the
  fact falls back to its rounded points. `Placement::port` keeps a placed
  port exact when it lands off grid, whatever the source port; an on-grid
  port is rounded as before. Both are part of the stored cell and its content
  address (`gdsf-db.md`).
- **Round once.** `flatten_to_grid(keep_exact, resolve)` bakes the whole
  subtree of each reference whose placement is not on grid, skipping exact
  references when `keep_exact` is set (`flatten_reference_with(id, 0)`); a
  reference on grid stays a reference, since placing an integer cell on grid
  rounds nothing. Before applying an off-grid placement, `bake_cell` unions
  each multi-boundary layer of the referenced subtree in exact coordinates
  (`gdsf_types::boolean::merge_elements_exact`) so internal abutting
  T-junctions (such as a taper meeting a wider MMI body) share vertices on one
  outline rather than splitting into sub-dbu cracks when rotated vertices round
  independently; separate sibling references in the parent stay unmerged. Every
  Boundary is then placed from its exact points when they are valid, else from
  `xy`, and rounded once, in the parent's frame. A
  placed boundary that still lands off grid keeps its exact points, and the
  ports keep their exact positions, so a parent that places the result off
  grid in turn also rounds it once. A `@cell` return and staging bake only the
  references that are not exact (`keep_exact`), so explicitly exact references
  (`add_ref_off_grid` or `connect` to an exact port) stay live in the stored
  cell with their exact origin on the `Sref`: cache hits
  return the same instances, off-grid state and recorded circuit as fresh
  builds. `write_gds` and the SDK's GDS/OASIS export paths flatten every
  off-grid placement or array step, exact Srefs included (GDS cannot hold an
  off-grid transform without double-rounding, and OASIS rejects an array corner
  that is not a whole number of steps), baking both root components and any
  referenced child cells that carry one. Staging drops the
  exact points of a component that was not off grid
  (`drop_exact_unless_off_grid`), so an on-grid cell stores nothing extra.
  Limits: only geometry that reaches `add_polygon_exact` keeps exact points
  (`extrude` takes an integer path), and a child that is on grid but whose
  geometry is not (e.g. an odd width at a non-Manhattan angle) is not
  detected as off grid.
- **Instance names:** every reference has a name.
  `set_instance_name(id, Some(name))` sets an explicit one and writes it as the
  reference's `PROPATTR 0` (GDS `Property { attr: 0 }`, the id gdsfactory uses);
  `set_instance_name(id, None)` clears it. `instance_explicit_name(id)` reads
  the explicit name alone (`None` when unset). `instance_name(id)` reads the explicit name, or
  the derived `<definition leaf>_<x>_<y>[_A<angle>][_M]` (kfactory's rule) when
  none was set — the base is the placed child's definition leaf, not its
  content-addressed realized cell name — an unnamed reference carries no
  property, so a file stays clean and the name is recomputed on read. `instances()` gives every `(name, InstanceId)` in
  placement order and `instance(name)` resolves one by name. `to_cell` writes
  the property, and `ingest` keeps element properties, so names survive a GDS
  round-trip. A component read back from the store (`Component::from_cell`)
  reconstructs its instances from the stored `Sref`/`Aref` elements — names,
  placements, arrays and dependency keys — so `instances()`/`instance(name)`
  work on it; the child's ports and bounds need the store, so
  `Component::resolve_instances(load)` fills them (and `Session::component(name)`
  does both), while a name alone never needs the store. Each distinct child
  is loaded once per resolution. Python lookup hits share stored leaf hulls
  per store and `Session::snapshot_revision()`. Staged cells and parents
  with potentially unresolved children bypass that cache. A component holds
  only its own slot, which it drops on mutation or rekeying.
- **Transform operations** (`move_instance`, `rotate_instance`, …) follow
  gdsfactory's instance (kfactory's `DInstance` in the pinned
  `v9.51.0`), quirks included, and each composes a transform on the left,
  in the parent's frame, then snaps the origin to the grid, as gdsfactory's
  integer displacement does:
  - `move_instance(id, origin, destination)` (by `origin`, or `origin` onto
    `destination`);
  - `rotate_instance(id, angle, center)` (about the parent's origin, or
    `center`);
  - `mirror_instance(id, p1, p2)`: across the line through `p1` and `p2`, plus
    kfactory's displacement from the reference's bounds (`kfactory_mirror`),
    so it is not a pure reflection away from the line;
  - `mirror_x_instance(id, x)` and `mirror_y_instance(id, y)`: pure reflections
    across the vertical line at `x` and the horizontal line at `y`;
  - `connect_instance(id, port, other, options)`: the reference's port
    `port` onto the port `other`, facing it. Alignment uses positions and
    headings, not port mirrors. The instance keeps its existing reflection
    XORed with `options.mirror`; joining a port never implicitly flips a
    device. For identical asymmetric apertures (same bands and core indices),
    facing ports must have opposite mirror bits after placement. Otherwise
    `ComponentError::HandednessMismatch` suggests the opposite toggle and
    leaves the instance unchanged. Unless `ConnectOptions` allows it, ports whose core
    group's widths or layers differ are refused (`ComponentError::Mismatch`);
    incompatible domains require the independent type override. No name
    or artifact lookup is needed. The core group's `(layer, datatype, width)` bands come from
    `CrossSection::core_band_keys()`, the one compatibility rule route
    realization also uses; the
    schematic's **link** asks the weaker node identity, the core's `(layer,
    datatype)` set.

  - `set_instance_bound(id, bound, value)`: gdsfactory's bound setters
    (`ref.xmin = value`): moves the reference so that side (`Bound::Xmin`,
    `Xmax`, `Ymin`, `Ymax`) of its placed bounds, or its centre (`Bound::X`,
    `Y`: the bounds' midpoint, gdsfactory's `x` and `y`), is at `value`.

  Errors are `ComponentError`: `NoInstance`, `NoPort` (with the ports the
  child has), `Mismatch`.
- **`add_ports(ports, prefix, suffix)`**, gdsfactory's: a copy of each port,
  renamed `prefix + name + suffix`; and **`clear_ports()`**, gdsfactory's
  `component.ports.clear()`, which removes them all. A cleared port's links
  go with it: the recorded connects that named it as an interface port are
  taken out, so a port that reuses its name does not inherit them. gdsfactory
  links a port to a reference's port by where the two are, so a port added
  again (`add_port`, `add_ports`, `add_bus_ports`) where a cleared one was,
  facing the same way, takes that port's links under its own name, whatever
  it is called; a port added anywhere else has none. Connects between two
  references are kept. Of two linked ports, an interface-to-interface route
  is relinked only on the end that is added again. A second `clear_ports` that
  clears no linked port keeps what the first one offered.
- **Circuit recording**: a composite
  records the circuit it builds, so the schematic is not inferred from
  geometry. `add_ref` already carries the child's `reference()`, which is the
  instance's definition and parameters. `record_connect(id, port, remote)`
  records an abutted connection (`ConnectKind::Abutted`) that joins a
  reference's port to a `Remote` — `Interface(name)` for the enclosing
  component's own port, `Instance(id, port)` for another reference's, `Unknown`
  otherwise — `record_interface_link(name, id, port)` records the
  `add_port(port=ref[…])` side of the same net, and
  `record_route_connect(first, remote)` records two terminals joined by a route
  (`ConnectKind::Routed`), capturing both ends' positions at route time so
  distant routed ports are not flagged as stale unless a later move shifts
  either end away from where the route met it. Intent is available only inside
  `connect`, `add_port` and routing, so it is recorded there. `module(name)`
  derives the `Module` —
  `interface_from_ports` plus the pins `add_pin(name, ports)` recorded
  (a port already on another pin is a `ComponentError::PinPortReused`; a pin
  named with an index range must group exactly its width,
  `ComponentError::BusPinWidth`; `add_bus_ports(name, ports)`
  copies ports as `name[0]` … `name[N-1]` and declares the bus pin
  `name[N-1:0]` over them, refusing an empty list with `ComponentError::EmptyBus`),
  one `Instance` per placement (its layout placement as drawn, its schematic
  placement from `schematic_from_layout`, so an extracted circuit's symbols sit
  on the schematic grid rather than nanometres apart), and the connects closed
  **transitively** into named `ModuleNet`s — plus a `CircuitReport` of what a
  circuit cannot carry (own shapes, arrays, `mag != 1`, unresolved children,
  stale nets, unknown targets). `circuit(name)` is the same as a `CircuitFile`
  with `derived_from` set from the component's own `reference()`, and
  `realization()` is the `Realization` (geometry, ports, body and dependencies)
  a provider hands the registry. A recorded net whose ends a later move
  separated is kept and reported, never dropped. `adopt_circuit(module, names)`
  sets the recorded circuit explicitly, for a component built by composing a
  `CircuitFile`: its
  projection is then that circuit's instances and nets, not the geometry it
  drew. `recorded_circuit()` is the storable form of that projection
  (`RecordedCircuit`: the `Module` plus the definition-name map), and
  `adopt_recorded` restores it on a store read. `Session::stage`
  takes it with the cell as `Output::Realized(cell, recorded_circuit)`, so the
  artifact carries the circuit and a loaded realization projects it without a
  re-run; `Output::Cell` is the same without a circuit (a route cell, a raw
  cell).
- **`Placement`** (`src/placement.rs`) is the transform: reflect about the x
  axis, turn `angle` degrees, scale by `mag`, translate by an unrounded
  `origin` in database units. It provides `compose`, `inverse`, `apply`, and
  ports and bounds placed. Quarter turns are exact. A placed port retains
  an off-grid position in `Port::exact` and its angle lies in `[0, 360)`.
  Magnification scales each signed band edge in the port frame and rounds
  it once, half away from zero. Reflection changes the frame. Core indices,
  layers, domain, selection label, minimum radius and simplification rules
  stay unchanged. A changed aperture drops its producer origin. This applies
  to array elements and inherited circuit profiles as well. `try_port`
  reports invalid scales and unrepresentable profiles as `InvalidPortScale`.
  Placed
  bounds are the box of the four placed corners, each rounded to the grid,
  as KLayout rounds a transformed shape's vertices. `strans()` is `None` for
  a plain translation.
- **Metadata:** `info()` / `info_mut()` / `set_info(info)` — the component's
  derived metadata as an `Info` map, written into the stored cell and read back
  with it (so a consumer can read a child's info); `copy_child_info(&child)`
  copies a child's keys into this component (gdsfactory's helper). `settings`
  is not stored here: the binding views it from the artifact's canonical
  parameters.
- **Reads:** `element_count()`, `dependency_keys()`, `units()`.
- **Detaching:** `detached_copy()` clears the realization key, factory
  reference and revision, retaining the displayed name and the source
  artifact as a dependency. Placing an anonymous intermediate passes
  its dependencies to the parent. Extracting layers and editing children
  through copies likewise retain the inputs that supplied the geometry.
  For a stored layout recording whose named instances match its placements,
  detaching restores child references and links from the closed nets, so
  edits are not hidden behind the stored circuit. Closed nets do not retain
  pairwise route history: links track the positions at detachment. An
  independent schematic with no such layout correspondence stays adopted.
- **Storage:** `to_cell()` gives the stored `Cell`: elements in the order they
  were added, each placed reference written with its final transform (origin
  on the grid), the ports, and `bbox()`. `from_cell(cell)` gives a component
  back, with the name and key parsed from `name$<key>`, or the whole name and
  key 0 for any other name, and the stored bounds. A component carries the
  **store grid** its database units are on — `Units::default()` until
  `set_units` is called, which `Session::component` does from the store's
  recorded units: `circuit`
  converts its array pitches to microns with `units.dbu_per_um()`, so a
  non-default grid projects correctly rather than assuming 1000 per µm.

### Booleans

Every op reads a component's geometry as its `Boundary` elements **plus its
stroked `Path` elements**, so a `PATH`
counts the same region KLayout's region engine reports.
`gdsf_sdk::boolean::difference(a, b, layer1, layer2, layer)` subtracts `b`'s
boundaries from `a`'s, per layer, using `gdsf-types::boolean`; `union(component, layer)`
unions every boundary per layer into merged regions, and `Component::merge`
does the same in place. `difference`'s `layer1`/`layer2`
select the operands' layers (`None` = all of `a`'s layers, or `b`'s same
layer) and its `layer` is the result's layer (`None` = the operand's own).
`combine_components` evaluates an explicit left layer exactly once, even
when empty, against the specified right layer or the matching one. With
only a right selector, it applies that operand once to each left layer;
if there are none, union and XOR retain the right layer. With no selectors,
union and XOR include the layers present only on the right.

`select_components` reads the same per-layer contours and pairs each source
layer with the specified mask layer or its own counterpart. Only source
islands can be selected. An absent mask matches nothing, so inversion
keeps that entire source layer. The output layer can be remapped after
selection. This operation delegates to `gdsf_types::select::select_polygons`,
not to a Boolean operator.

The `layer` argument to `union` selects a single pair to merge, copying the others, and
`None` merges every layer. A merge touches only a layer with two or more
boundaries, so a lone boundary keeps its exact bytes and place. Every boolean
**operation** reads an operand as a region: an operand with more than one
boundary is first unioned to its non-zero region, so `and`/`xor`/`not` do not
let two overlapping boundaries in one operand cancel each other. A union uses
the **non-zero** fill rule, not an even-odd one, which would
cancel an overlap, and folds the boundaries in a **balanced tree** of pairwise
unions rather than one overlay over the whole set: a foundry layer can hold
hundreds of overlapping, self-intersecting boundaries, and the single overlay
blows up in memory while the fold does not. A polygon is one boundary, including its
interior contours. An island in an opening is a separate polygon. Overlays,
offsets, glyphs, fill and comparison consume these contours directly.
When a fractional owner settles, its rounded openings are unioned and
subtracted from its own rounded exterior. A collapsed opening disappears,
a shared edge becomes a notch, and a split creates siblings with the same
metadata. Later placement handles follow their new element indices.
A grid query performs this operation on a temporary view; it does not
destroy the exact samples needed by a subsequent placement.
`Component::elements()` reads a
component's own shapes (no references), which is what an operand must be.

The component operations use `Contours` in database units. `polygons_on`
collects local boundaries and stroked paths. `combine_polygons` unions each
operand before applying the operation and settles outlines whose rounded
vertices cross or double back (dropping complete retracings while keeping
zero-signed-area material and holes); `combine_unsettled` skips that extra
overlay, for `fix_spacing` and its write-back where a gap below one database
unit must not become material. `buffer_polygons` offsets
material with miter joins, shrinking holes as exteriors grow. The legacy
`Ring` functions project to single walks on demand. The buffer is also a component op over a layer:
`boolean::buffer_layers(component, layers, outward, inward, replace)` rebakes
(grown by `outward` then by `inward`, `replace` dropping the layer's old
elements),
which `outward == -inward` makes the morphological **closing**, and
`boolean::clip(component, min, max)` intersects every layer with a box.
`Component::clip_with(min, max, resolve)` does the same through the placements,
and `Session::clip` is its store-aware form. Clipping a reconstructed component
loads missing child bounds before classifying its references. An empty child
with known bounds needs no lookup. Only a reference across an edge is
opened, and what it holds outside the box is never placed: the copies of an array
that meet the box become references of their own. If a nested cell cannot be
read, clipping preserves the original references and geometry for a retry.

`Component::replace_region` replaces only a layer's boundaries and paths
with supplied polygons (`Contours`, holes included). Unlike removing the entire layer before rebaking,
this leaves text on the same layer intact, as well as all references.
Removing or merging shapes can shift the indices of later references. Each
placement keeps its own reference after the edit. The copy returned by
`extract` contains only the requested shapes and has no live placements.

`gdsf_sdk::fill` is the **pattern generator**:
`fill::region(component, layers) -> Vec<Contours>` builds a region from
`FillLayer { layer, keepout }` sources (each layer's boundaries buffered by its
keepout, unioned), and `fill::fill(target, region, fill_cell, column_pitch,
row_pitch) -> usize` places `fill_cell` as references anchored at `target`'s
lower-left bbox corner, one `Aref` per maximal row run, wherever the cell's bounding
box lies wholly inside `region`. The placement test is a **sweep over the
region's boundary** — a row's valid x's are the region's cross-section at the
box's mid-height, minus the x-intervals its crossing edges forbid, shifted by the
box's width — so a fill is `O(rows × boundary edges)` however many cells it
places, not a boolean per candidate. It sweeps exterior and interior edges
without synthetic bridge segments. It only **adds** references to `target`: it
never removes a layer and never edits a child, so the region may be read
recursively through a flattened copy. That copy holds only the layers the
region reads (`flatten_layers_with`, below), so unrelated layers are neither
baked nor merged.

### Text

`gdsf_sdk::text::text_freetype(font_bytes, text, size, justify, layer, units)`
renders `text` at `size` microns with `gdsf-fonts` and returns a `Component` on
`layer`. Each
glyph's flattened polygons are split by winding, the largest contour's winding
is kept and the other is subtracted with `boolean::difference` (gdsfactory's
`_get_glyph` hole cutting),
and then each line is aligned per `Justify` **on the database-unit rings** —
`Left` sets a line's maximum x to 0, `Right` its minimum, `Center` centers it —
because gdsfactory justifies the already-quantized glyph components.

### Flatten

`Component::flatten_with(resolve, merge)` recursively bakes each live
reference and drops the references, keeping the component's `dependencies`.
It skips tombstones before looking up elements because another reference
can now occupy a removed reference's element index.
An array reference bakes one copy per step. Its step vectors are measured after
its own rotation and mirror, so they move the copy that is already turned.
`resolve` returns the cell a reference's `sname` names. `merge` unions the
baked boundaries per layer, so a flattened cell is the region
a GDS reader sees; the default is `merge = false`, which keeps the separate
pieces.
An instance's **derived name** is `<child>_<x>_<y>`, plus the angle and a mirror
suffix, where `<child>` is the placed child's settings-bearing name when the
placement has one (`Component::display_name`, carried as `Child::display_name`)
and the reference's leaf otherwise. The settings matter: two children of one
factory with different parameters at the same place would otherwise derive the
same name, and a netlist's instance map silently keeps only one
(the internal deferred-decisions log entry 19).

`Component::flatten_layers_with(resolve, merge, layers)` is the same bake
restricted to a set of `(layer, datatype)` pairs: only boundaries and paths on
them are kept, and a referenced cell with none of them anywhere below it is
resolved once and skipped, so it is never baked however large its arrays. Each
kept cell is resolved once and reused for every reference and array copy.
Filtered and full flattens use the same placements, including the transformed
steps of nested arrays, and merge per layer, so a reader of the selected layers
sees the same region. `Session::flatten_layers` is
its store-aware form. `Component.fill` and the single-layer region reads of the
Python extension use it.

`Session::flatten(build, component, merge)` is the store-aware form, resolving
from the running build first, then the store. `Component::flatten_reference_with(id, levels,
resolve)` fractionally flattens **one** reference: `levels = 0`
bakes its whole subtree into this component's elements; `levels = k > 0`
promotes its sub-instances up `k` levels (composed transforms) and re-parents
them as this component's own references, so `levels = 1` is "replace the
reference with its child's contents"; every other reference stays live and its
handle stable, and the reference's own slot is tombstoned. A promoted reference
keeps the child's ports, bounds and labels and adds its key to `dependencies`;
an array is baked whole. `Session::flatten_reference(build, component, id,
levels)` is the store-aware form. `Component::layer_op_recursive`
(and `Session::layer_op_recursive`) applies an operation to the component and to
every placed child, the children through **copies**: a child is
resolved like a flatten's, copied once per distinct child, and the reference's
`sname` **and** its recorded child are re-pointed at the copy. Flattening also drops the dropped
children's recorded connectivity: a connect whose instance is no longer placed
closes into no net, so a flattened cell's netlist records the ports and nets it
still has an instance for — none, when every child was baked, as gdsfactory's
`get_netlist` does. `Component::flatten_to_grid(keep_exact, resolve)`
and `Session::flatten_to_grid(build, component, keep_exact)` bake only the
references placed off grid (exact ones too unless `keep_exact`), without unioning the boundaries, so no reference is left at
an off-grid placement
(issue #29).
Boundary/path/box/node points
are placed by the composed transform and snap to the grid, a path's width
scales by the magnification, a text's origin moves (its string is kept); an
`Aref` is expanded into one placement per element.
`Session::stage` adds the component's `dependency_keys()` to the consumed set
alongside the placed-reference walk, so a flattened cell's children stay
inputs.

### Factories, revisions and artifacts

A factory (a cell, cross-section or materializer factory, or a circuit) has
immutable **revisions**, one per code fingerprint; registering a new
fingerprint adds a revision and moves the factory's `latest` pointer, and
deletes nothing. Each result is
an immutable **artifact** (`gdsf_types::Artifact`) whose id is the content key
of its provenance — factory, revision, canonical params and `consumed` — and
which records its flattened `inputs`, every `(factory, fingerprint)` it depends
on. Every artifact
of a call is a **candidate** under its call key.

**Resolution**:
`resolve(factory, params)` canonicalizes the params and returns the first
candidate, newest first, whose recorded inputs are all the session's current
fingerprints. It writes nothing. `lookup(build, …)` asks the build's staged
artifacts first (newest first), then the store, and returns a `Hit { id, artifact, cell }`; a
cell artifact whose cell is missing is no hit. So a new revision leaves old
artifacts in place but unserved, a revert serves them again, and a changed
child invalidates every consumer whose inputs name it.

`stage_with_inputs` also flattens the short factory name choices in
`StageInputs.bindings` with those of consumed artifacts. When the host supplies
`Current.factory_scope`, staged and stored candidates must still select every
recorded target. `FactoryScope` combines live and stored declarations by
qualified name. Cells, profiles, materializers and host models (optionally
filtered by engine) use one selector: the longest shared dotted prefix with
the current build origin, otherwise a unique project match, then a unique
SDK match. A tie at the closest prefix remains ambiguous. A single-module
project can name its module in pyproject even without a package directory.
Replay uses today's build origin, not the origin that produced the candidate.
An explicit PDK prefix instead restricts
the candidates to that package and its submodules: one match wins, multiple
matches are ambiguous. No match leaves the name bare for preset fallback.
Replay compares the sorted matches within that same prefix, including
an empty list or a caught ambiguity, not declarations from unrelated PDKs. A changed choice
or newly ambiguous cell is a miss. A caught failed cell selection is
reusable only while it still fails with exactly the same candidate list.
A dotted lookup also rechecks the presence of the exact declaration,
independently of any subsequent leaf selection. A session without the host namespace checks
revisions and file inputs but does not infer which Python modules are live.

**Staging**:
`stage(build, meta, params, output, consumed)` builds the artifact for what the
revision `meta` produced (`Output::Cell`, `CrossSection` or `Materializer`) and
adds it to the `Build`, returning its id; a cell is renamed `<factory>$<id>`.
### File-local structures

The reader fingerprints and parses one buffer and verifies the physical
grid before passing the library and fingerprint to
`Component::from_imported_library`. The built-in
`gdsf.builtin.import_cell(source, name)` identifies each structure by the
BLAKE2b-64 fingerprint of that buffer (prefixed `geometry:` for reads
without metadata) and its original name. Its decoder
revision is present even in a strict declared session, its context is zero
and it consumes the structures it places. Both references and arrays use
the resulting `factory$key` names, so combining two files never resolves
a child by an unqualified name from a different file.

Read views share the source hierarchy in memory. The editable root can
be placed as the original artifact only while its cell value is unchanged;
a post-processed root follows ordinary anonymous addressing. Reading does
not publish. `stage_imports` stages all structures in the file, children
first, with their consumer. The consumer tracks the path and fingerprint;
the imported artifacts themselves have no path input, so identical files
at different paths can share them. This is separate from bulk `Project::import_gds`, which
writes plain cells to the project.

### Staging a build

A `Build` (`new`, `is_empty`, `staged`, `get(id)`, `without(ids)` — the build
less some staged artifacts) is one top-level call's
unpublished output, children first, as `Staged { id, artifact, cell }` rows; it
is dropped when the build ends, never a cache of store state.
Every id in the caller's `consumed` (its nested calls' results) must be in the
build or the store, else `SdkError::ForeignReference`. To it the store adds
what it sees in the result: each placed `Sref`/`Aref` target that is an
artifact (staged or stored) — looking **through** a placed stored cell that is
not an artifact (a route or imported cell), recursively, to the artifacts it
places — and the artifacts that live reference parameters resolve to.
The caller records consumption of live profiles at construction, including
when only a port is added. A frozen profile, its label and its origin neither
execute a recipe nor retain an artifact. This includes typed cell and cross-section references
nested in sequence and map values: measuring a supplied part can affect the
result even if the body neither calls its factory nor places the part.
Any placed target that is neither a known artifact
whose cell is held under that name (staged or stored) nor a stored cell — artifact-named (`<name>$<key>`, built against another store) or
plain-named — is `ForeignReference`, so a result never publishes a dangling
reference. A reference that
resolves to no artifact (other than a built-in profile) adds its factory's
current revision to the artifact's `extra` (sorted, deduplicated) instead.
`inputs` is the revision itself plus `extra` plus every consumed artifact's
inputs, sorted and deduplicated.

`Session::stage_with_inputs` accepts `StageInputs { consumed, files, revisions, bindings }`.
Revisions consumed without an artifact (e.g. when catching a factory error)
also enter `extra`. `stage` supplies no direct file reads or extra revisions. Both flatten the file dependencies
of all consumed artifacts, including hits already stored. A parent can
therefore validate its inputs without re-entering its children. The resolver
checks each file against its recorded content digest on staged and stored
lookups, not by size or modification time. Changed, missing or unreadable
files, non-regular files and failed reads invalidate that candidate. The
requested path is re-opened (relative to the working directory for relative
paths), so replacing a symlink does not pin its original target. The content
that restores an earlier candidate can make it current again.

An artifact with file inputs also depends on the built-in layout decoder's
revision. A factory can measure an imported port without ever placing the
cell, so changing how the same bytes are decoded can change its result.
File-backed candidates without the current decoder revision miss the cache.
File inputs include callback sources and do not record their kind, so
callback-only consumers also rebuild once when the decoder changes.

`Transaction::publish` first checks, for each staged artifact in order, that
everything it consumed and every cell it places is held in the transaction
(earlier staged artifacts included), and that the artifacts its cell reaches
through plain cells, derived again in the transaction, are all ones it
consumed — a plain cell replaced since staging may place another — and refuses
the whole build with `ForeignReference` otherwise (a cleanup may also have run
since it was staged). It
then makes each staged
revision exist (creating a missing factory row without moving an existing
`latest`), then writes each artifact the store does not already hold, with its
cell, and appends it to its call's candidates; an artifact already held is not
rewritten, but becomes its call's newest candidate (`add_candidate` moves it to
the end).

`Transaction::realize(definition, code_hash, params, cell)` stages one cell
artifact against the project's `Current` (a transaction takes it when it
opens, as a session does) and publishes it in the transaction, returning the id the cell is named for (`DefinitionNotFound` when
that revision is not stored); it is for a caller that produced one cell, such
as a host composing a circuit. `realize_recorded(…)` is the same but also
stores the circuit the cell recorded — a host's
circuit composition uses it, so a store read projects the circuit rather than
the Python build's `Output::Realized` being the only path that records one. The
removals are explicit, never a side effect
of building: `forget_artifact(id)` drops one artifact, its cell and its
candidacy; `forget_realization(definition, key)` is that for an artifact of
`definition`; `forget(definition, params)` drops every candidate of the call,
whatever revision made it; `forget_definition(id)` drops the factory, its
revisions, and every artifact whose factory is it or whose `inputs` name it
(so nothing left consumes what went), with their cells, and every
content-addressed plain cell (`is_content_addressed_cell`, a route cell) that
placed one of them or such a cell (to a fixpoint), returning how many
artifacts went. `content_address(cell)` hashes physical content (ignoring
name, timestamps, bounding box, resolved targets, port info and provenance;
`-0.0` as `0.0`). `content_addressed_name(cell)` uses the same normalization
but includes port metadata, as does `same_content`: an anonymous argument
must not acquire another caller's history or classification. Its spelling
is `<name>@<16 hex of the FNV-1a hash>`; `is_content_addressed(name)` checks only the shape. `insert_cell` and
`save_cell` refuse any `<name>$<key>` cell name (`SdkError::ReservedCellName`),
and `delete_cell` refuses one an artifact names, so an artifact's cell is
written and removed only with its artifact. `save_cell`, `update_cell` and
`delete_cell` also refuse to replace or remove an existing plain cell that a
published artifact's cell places, directly or through other plain cells (found
by walking the parents index up;
`SdkError::PlacedCell`), since a result is immutable and so is what it places;
writing the same content again (compared as the store encodes it, which groups
elements by kind; name, timestamps, bounding box and resolved reference
targets ignored, `-0.0` angles and magnifications read as `0.0`) is no replacement and writes nothing. `Project::import_gds` applies
the same rule to every cell it imports, and refuses (`ReservedCellName`) a
cell named like an artifact's (`<name>$<16 hex>`) unless the store holds that
artifact and the imported cell is its cell unchanged. `Transaction::ensure_revision(meta)` writes a
revision (and a missing factory row) without moving an existing `latest`.

Geometry lookups use `lookup_layout(definition, params)` to project an
instance's combined layout/model settings onto the cell factory's current
schema before resolving its stored artifact. `realized_cell` and
`realized_interface` use this same path, so simulation-only settings do not
hide geometry or prevent circuit composition. Generic `lookup` continues to
resolve the complete supplied call.

The definition accessors return a `DefinitionMeta` **schema**; the port
contract is not stored (it is `params -> Interface`). The
realization views speak in `Provenance` (factory, params, revision, consumed),
derived from artifacts with `Artifact::provenance`: `realization` is the cell
to pcell link, `realizations` the pcell to cells index, listing every artifact
of the factory, current or not. `realized_cell(definition,
params)` and `realized_interface(definition, params)` go through `lookup_layout`, so
they return only a **current** artifact's cell (or the contract read back from
its ports with `interface_from_ports`, with its pins restored from the
artifact's recorded circuit) — how a host draws a component's
geometry and gets its ports for the schematic. `current_key`
is the id `resolve` finds, and `realized_at(definition, key)` whether the store
holds an artifact of `definition` at `key` (a cell named for the key is not
evidence). `cross_section`, `cross_sections` and `materializer`/`materializers`
read the **current** profiles and configs (a materializer at empty params, per
factory of kind `Materializer`); `resolve_cross_section` answers the
built-in `gdsf.builtin.rect` profile itself. `verify()` reads the whole store
and reports its invariant violations; a host's `store` query carries them, and
the `verify_store` example prints them for a store path.

### Check records

An LVS, DRC or connectivity result is a **rewritable** `gdsf_types::CheckRecord`
in the store's `checks` table, keyed by the artifact it checked, the check kind
and its opaque input fingerprint. A `Session` reads
one with `check(checked, kind, hash)`, all of them with `checks()`, and one
artifact's with `checks_for(checked)`; a `Transaction` reads the same and
writes with `put_check(record)`, `delete_check(checked, kind, hash)`. A record
is never a root: `forget_artifact` and `cleanup` drop a record whose checked
artifact they remove.

### Reading `verify`'s report

Artifacts are immutable and validity is decided per caller, so the invariants
are **structural**: every row another row names exists, and every artifact is
filed where its provenance says.

- `ArtifactWithoutFactory` / `ArtifactWithoutRevision` — an artifact names a
  factory, or a revision of it, the store does not hold.
- `MisfiledArtifact` — an artifact filed under a key that is not its id.
- `ArtifactWithoutCell` — a cell artifact whose `<factory>$<id>` cell is gone.
- `DanglingConsumed` — an artifact consumed one the store does not hold (left
  by `forget_artifact` of a child).
- `IncompleteInputs` — an artifact's inputs miss its own revision or an input
  of something it consumed, so validation would accept it too often.
- `StrayCandidate` — a call lists a candidate the store does not hold, or one
  that answers a different call.
- `UnlistedArtifact` — an artifact no call lists: no lookup can find it.
- `CellWithoutArtifact` — a `<factory>$<key>` cell with no artifact: an orphan.
- `DanglingReference` — a cell whose `Sref`/`Aref` names a cell the store does
  not hold. Nothing else notices: `Library` leaves the target unset and draws
  on, so a composed cell whose child was removed renders incomplete in silence.

`verify` walks the artifact table and the call index **directly**. Because
artifact rows are written only by `publish` and removed only with their cells
and candidacy, a violation is evidence of a raw store write or of an explicit
removal that left a consumer behind.

Creation never makes one. `place` records a child either as a declared/stored
artifact or as a remembered in-memory child, so its `sname` always resolves;
the GDSII and OASIS readers resolve every reference and refuse an undefined
name (`IngestError::UnknownReference`); and a build refuses an unheld consumed
id or placed target at `stage`/`publish`, so a component read from a layout or
produced by a build never carries a dangling reference.
A store can hold one only through an explicit removal or a raw write, and every
operation that must resolve a reference — `flatten`, `flatten_reference`,
`layer_op_recursive`, `flatten_to_grid`, `absorb`, `boolean` — raises
`ForeignReference` rather than falling back to the operand's own polygons. A
**missing** child is never rebuilt: a reference names a cell, not a
re-declarable factory.

`compose_layout(module, name)` builds a cell from a module's layout facet — each
placed instance a reference to its realized child under the layout transform,
each route a boundary per segment — and `export_layout` writes the store's cells
plus that composed top cell as GDS, so the physical facet realizes to GDS. The
composed cell carries its own bounding box, computed from its children's stored
boxes and its route polygons the way ingest computes a cell's box, so a viewer
can cull placements by it.
`compose_layout_with(module, name, component_routes)` is the same, but a net
named in `component_routes` (the route's materialized cell) becomes a reference
to that cell instead of swept polygons. A placed instance with no current
artifact (`realized_cell` finds none) is `SdkError::Unrealized` rather than a
silent omission, so a compose can never return a cell with an instance
missing.

`update_cell` is the recommended mutation path: it loads the cell and its
version, applies the closure, and saves with `ReplaceIfVersion`, so a concurrent
edit is refused (and surfaced as an error) rather than silently overwritten.

`SdkError` wraps the store, ingest and export errors and adds `NotFound`,
`Unrealized`, `DefinitionNotFound`, `ReservedCellName`, `ForeignReference`
(a result places or consumes a cell or artifact neither its build nor the store
holds), `PlacedCell` (a plain cell a published result places was to be
replaced) and `UnitsMismatch` (an import in other units than a non-empty
store's).

A store is a **derived cache**: it can be rebuilt from the project source. Pre-
1.0 there are no migrations, so opening an incompatible store regenerates it
rather than migrating it.

## Comparing components (`compare`)

`compare::xor_metrics(a, b, db_in_user) -> XorMetrics` measures how far two
(already flattened) components are apart: the XOR, union and intersection
areas in µm² (each its own boolean — `combine_components` with `Op::Xor`,
`Op::Or` and `Op::And` — so a component's own overlapping boundaries are not
double-counted), the IOU (intersection over union, `1` for two empty
components), the XOR polygon count, and a per-`(layer, datatype)`
`LayerMetric` breakdown, areas by the shoelace formula (a `Path` by its stroked
boundaries). Python reaches it as `gdsfactory.difftest.xor_metrics`.

## Code fingerprints (`code`)

The process's code fingerprints, process-wide like the
Python SDK's declarations, over `gdsf-scan`:

- `module_fingerprint(file, import_root) -> Fingerprint` — `Of(u64)`,
  `NotAModule` (outside its root, or in a hidden or ignored directory under
  it) or `NeedsImportRoot` (no `pyproject.toml` roots the file and
  `import_root` is `None`). A cached fingerprint is returned while its
  `DiskClosure` is current (every file's stamp, every watched directory's
  time); otherwise it is computed against the nearest `pyproject.toml`
  (`gdsf_scan::fingerprint::pyproject_root`), else `import_root`, through a
  process-wide `ScanCache`.
- `closure_digests(file)` — the closure's files as last fingerprinted,
  absolute, with their digests.
- `pyproject_root(file)`, and `forget()`, which drops every fingerprint and
  cached file.

## Tests

`src/component.rs` unit tests cover the builder:
- a rectangle is a closed boundary;
- a polygon closes only from three points;
- a port is also its spec;
- a reference names its child, records its key, and has a transform only
  when one is given;
- a stored cell round-trips through `to_cell`/`from_cell`;
- a name without a key is kept whole.

They also pin the reference operations to gdsfactory's numbers, for the same
child placed the same way (transform, origin, bounds and placed ports):
- move then rotate;
- rotate about a center, with the origin snapped;
- `mirror` with kfactory's displacement, about the y axis, the x axis and a
  far line;
- `mirror_x` and `mirror_y`;
- `connect` keeping the mirror, replacing a moved transform, and with
  `mirror=True`;
- `connect` at 30°, snapped to the grid.

Further tests:
- `connect`'s profile checks: a width mismatch, allowing it, an unknown
  profile, a missing port;
- bounds over shapes and placed children are stored and read back;
- the bound setters and `add_ports`.

`src/placement.rs` tests quarter-turn exactness, composition and inversion,
and a reflected port turning the other way.

`tests/sdk.rs` — the end-to-end flow: import a real GDS file, read it back
(individual cells and the whole library), load-modify-commit a cell and observe
the version bump and the edit, get `NotFound` for a missing cell, use the
spatial index-backed `overlapping` query, and export a project to GDS and
re-import it; definitions, artifacts (what one consumed and its inputs), a
realized interface, cross-sections, composed layouts and component routes
round-trip. The crate-level doc example compiles.

`tests/invariants.rs` — the store model: a consistent store verifies clean;
omitted defaults name the same call; each `Invariant` is found when a raw write
or a forget produces it; a new revision keeps the old artifact and a revert
hits it again; a changed child invalidates its consumers; a declared caller
does not trust a factory it did not declare; a hit and a republish write
nothing (the revision is unchanged); rebuilding an artifact makes it its
call's newest candidate; cleanup keeps what current artifacts reach, including
what a plain (route) cell places, which is also consumed through it, and what
a root cell's routes place; a result placing an unknown artifact or an unstored
plain cell is refused, and a plain cell a result places cannot be replaced; forgetting a
factory takes what was built from it; an artifact's cell cannot be written or
deleted by name; random
operation sequences leave the store consistent.

## Example: `export`

`cargo run -p gdsf-sdk --example export --` builds a one-rectangle cell with
`insert_cell`, commits it, and writes `export_gds()` to a `.gds` file in the
temp directory. It is the path for authoring new geometry, as the SDK cannot
construct a `Library` directly.

## Not implemented

- Higher-level conveniences (construction/pcell helpers) beyond the store
  operations above.

Component-materialization overrides cannot replace a graph or an edge when the
graph has junctions: those graphs use their polygon materializer for every edge
and union the resulting geometry. Available port profiles are validated before
applying overrides to junction-free routes.
