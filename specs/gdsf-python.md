# `gdsf-python` crate and Python package

Path: the repository root (`Cargo.toml`, `src/`, `python/`). A `cdylib` PyO3 extension (`gf._gdsf`) plus a
Python package (`python/gdsfactory`). This is the Python authoring SDK from

## Dependencies

- `gdsf-sdk` — the model (`gdsf_types`) and the store; the extension uses only
  the SDK's re-exports.
- `pyo3` `0.28` with `extension-module` and `abi3-py312`, so one wheel works
  across CPython 3.12+. A `stubs` feature turns on `pyo3/experimental-inspect`
  for stub generation only; it is off in normal
  builds.
- `numpy` `0.28` provides typed NumPy array interchange through PyO3. The
  Python package depends on NumPy 1.26 or newer.

`build.rs` passes `-Wl,-undefined,dynamic_lookup` on macOS, because an
`extension-module` does not link libpython and the C-API symbols are resolved
when the interpreter loads the dylib. `maturin` also sets this; plain
`cargo build` needs it.

## Layout

- `src/lib.rs` — the extension: `Component`, `CrossSection`, `Session`,
  `extrude`, `rect`, `simplify`, `read_gds`, `write_gds`, `content_key`.
  `src/current.rs` holds what the extension owns for the process (the current
  session, the factory registry, the context provider, the calling cell's
  module, layer and name resolution) and `src/views.rs` the gdsfactory-shaped
  values it returns (see *The
  extension is a one-way layer* below). The
  module is
  registered with the declarative `#[pymodule] mod _gdsf` form, so PyO3 records
  its members for type-stub generation.
- `python/gdsfactory/__init__.py` — the ergonomic layer: `cell`, `xsection`,
  `materializer`, `open_store`, and re-exports. It also
  mirrors gdsfactory's
  `__init__`: every public name of `gdsfactory/__init__.py` is bound here,
  re-exported from its mirror module, so `gf.Component`, `gf.CONF`,
  `gf.Pdk`, `gf.kf`, … sit where gdsfactory's do. The only
  exceptions are `components`, `component_functions`, `containers` and the
  `c = components` alias: they are not re-exported at the root, but their
  modules are mirrored and checked like any other tree, and the library lives in
  the SDK.
  `gf.components` re-exports **lazily** (PEP 562): importing it
  binds no category, and `gf.c.<name>` (or `gf.components.<name>`) imports only
  the category that declares it. A literal `__all__` names every export and the
  subpackage names, and `__dir__` lists them, so enumeration
  (`get_cells([gf.components])`, a project scan, `gdsf-mirror surface`) still
  sees the whole library; a bare built-in name resolved by
  `get_component(<name>)` imports the categories through the existing
  `_resolve_cell_name` `pkgutil` fallback. The indirection is only at the
  umbrella: a category `__init__.py` and a leaf module re-export eagerly, so a
  leaf that re-exports a name implemented in a sibling category
  (`components/analog/inductors.py` for `spiral_inductor`, say) imports that
  category when the leaf is imported.
  Each `gf.component_functions` implementation carries a gdsfactory-shaped
  docstring — the pinned gdsfactory's summary, an `Args:` block over the
  implementation's **own** signature, and its diagrams — with gdsf's own prose
  kept under a `Notes:` section, and each thin `gf.components` wrapper
  (`return cf.<name>(...)`) copies it verbatim, so `help()`, `__doc__` and an
  editor's hover document both layers; the sub-cells a body builds are
  **parameters** — a keyword-only, default-less spec (a name or a callable)
  resolved with `gf.get_cell(part)(…)`, passed by the wrapper (its own parameter
  of that name, else the literal name), so a body's child is a factory reference
  rather than a content address;
  they are generated from the implementations by a script in the development
  repository, which also checks them for staleness.
- `coupler_adiabatic` measures input, coupling and output separations
  edge to edge. Its two tapers span `length2`; the zero-length straight
  sets their gap without adding to the total `length1 + length2 + length3`.
- `python/gdsfactory/_version.py` — `__version__`, the SDK version, re-exported by
  `__init__.py` as `gf.__version__`; it lives in its own module so a version
  bump rewrites one small file.
- `python/gdsfactory/_model.py` — model declarations: the `@gf.model` marker, the
  process registry, `models()` and `lookup()`.
- `python/gdsfactory/_gdsf.pyi` — the extension's **type stub**, generated from the
  Rust signatures and committed;
  `python/gdsfactory/py.typed` marks the package typed for type checkers.
- `pyproject.toml` — the uv/maturin project: the `gdsfactory` distribution (the
  same name as the import package), `maturin` build backend,
  `module-name = "gdsfactory._gdsf"`, `python-source = "python"`, the runtime
  dependency `numpy`, a `dev` group with `pytest` and `maturin`, and a
  committed `uv.lock`. Its
  `version` is `10.0.0rc2` (`10.0.0-rc.2` in `Cargo.toml`); it is MIT-licensed
  (`license = "MIT"`) with the `Development Status :: 2 - Pre-Alpha`
  classifier, it is published as **wheels only** (no sdist), and its `readme`
  is the package's own file below.
- `README.md` — the package's minimal PyPI page (install, a one-line example,
  and the MIT, experimental notice), distinct from the repository root README; it is
  the `readme` maturin embeds in the metadata and is not a version file.
- `tests/test_gdsf.py` — the end-to-end test (pytest and plain-script).

## Behaviour

With `GDSF_CELL_PROGRESS=1` at import, each successful `@cell` call writes
one record to file descriptor 2: ASCII RS, `gdsf-cell:built:` (body ran) or
`gdsf-cell:hit:` (lookup succeeded), the number of enclosing factory frames,
`:`, the leaf name (at most 100 characters,
no line breaks), and LF. `Component.fill` brackets its work with the same
RS/LF framing around `gdsf-cell:fill:start` and `gdsf-cell:fill:end` (or
`gdsf-cell:fill:failed` when it raises). This stream
does not change publication, stdout or error handling.

### Units

Every length crossing the Python boundary is in **microns**: coordinates and
points, widths, a cross-section's band extents and radius, port positions,
reference origins, routing points and a routing config's radius, in and out. Python
floats and ints are accepted. Angles are degrees, magnification is unitless and
a layer is a `(layer, datatype)` pair. The Rust model is `i32` database units;
the extension converts once at the boundary with `gdsf-types`' `Units::um_to_dbu`
/ `dbu_to_um`, on the project's grid: `[tool.gdsfactory.units] dbu` in the
project's `pyproject.toml` (microns per database unit, default 1 nm), recorded
into the open store and read back from it. A store
that recorded units is authoritative, and a declaration that differs is an
error; a store with none records the declared grid, and the process before any
store is open uses the declaration (else the 1 nm default). A length snaps to
the nearest database unit,
ties away from zero, so it reads back on the grid. A length that is not finite,
or does not fit in `i32` units, is a `ValueError` naming the argument (`width:
inf µm is not a finite length`). `snap(value)` is that same rounding, exposed
for Python code that computes lengths (the routing materializer snaps every
computed length and position with it). The reference token of a built-in
profile is the one place lengths stay database units: it is an identity, not a
coordinate (see `rect` below).

Point geometry crossing into Rust (`add_polygon`, `add_path`, `extrude` and
`simplify`) is NumPy array-like: an `(N, 2)` array of any numeric dtype or an
ordinary nested Python sequence. The boundary converts it to `float64` and
rejects another shape. `add_polygon` **closes** the ring itself, so a caller
hands it an open contour: passing one whose last point already repeats the
first leaves a duplicated vertex — a zero-length edge that perturbs a boolean
XOR against gdsfactory's geometry (the text renderer's glyphs, whose `GLYPH`
contours are stored closed, did). Point geometry produced by Rust is an `(N, 2)` NumPy
`float64` array (`simplify`), as are public routing spines; bundle routers
return a list of such arrays.

### Component port and rounding conventions

These match gdsfactory; a component that departs from them is a bug the parity
sweep reports.

- A port's orientation is rounded to 8 decimal places and wrapped into
  `[0, 360)` when a sweep adds one (`_geometry.port_orientation`), so a full
  turn that floating point left a sliver short reads as `0`, as kfactory
  stores one.
- A swept path draws nothing where it has no extent: `_geometry.sweep` offsets
  the **distinct** points (a joined path's junction can repeat a point by a
  float ULP), and skips a band whose shoelace area is zero. A two-point bend
  whose euler returns duplicate points is the case that matters — it keeps its
  ports and draws no polygon, rather than a zero-area sliver.
- A component's ports iterate in the order they were **added**, so a cell that
  renames ports keeps upstream's order rather than the renaming's.
  `straight_array` names its ports clockwise (the port
  orientation convention)
  but adds them straight by straight, because `route_fiber_array` pairs its
  fanned-out fibers with the routed component's ports in exactly that order —
  re-adding clockwise renumbers `grating_coupler_tree`'s grating ports away
  from gdsfactory's.
- An electrical port on a layered stack spans the plate perpendicular to its
  side (`size[1]` for an east or west port, `size[0]` for north or south) and is
  centred on its own layer's plate, so an offset stack's ports do not all sit
  on the origin (`via_stack`/`via_stack_with_offset`, `_add_layer_ports`).
- A rectangular band is built from its half-extents
  (`CrossSection("rect", [(layer, -w/2, w/2)])`), not by snapping `w` and
  halving it, so a taper port and the waveguide it joins round to the same
  width.
- A bend validates its radius against the profile's `radius_min` — raising the
  gdsfactory `ValueError` when it is smaller, unless
  `allow_min_radius_violation=True`. The bend
  family (`bend_circular*`, `bend_circular_heater`, `bend_euler*`,
  `bend_modified_hermite*`, `bend_s`, `bend_topic*`) carries the flag.
- `compass` snaps its `size` and `taper` a given `width2` to the 2x grid
  (`snap_to_grid2x`), as gdsfactory's do, so a half-dbu size or width lands on
  an even edge.
- `rectangle(port_type=…)` stamps the compass ports' type (a string profile
  reaches `compass`, not a post-hoc set), adds the ports only when `port_type`
  is truthy, and creates the `pad` pin only for an electrical rectangle, as
  gdsfactory's does. `port_type` defaults to `"electrical"`, so a bare
  `rectangle()` has electrical ports `e1`–`e4` and a `pad` pin, and
  `rectangle(port_type=None)` has no ports and no pin.
- A stacked cell emits a port only for the layers its plate/`zip` loop actually
  visited: a short `layer_offsets` (fewer entries than `layers`) truncates the
  drawn layers, and the unvisited ones get no ports — upstream adds ports inside
  that same loop (`via_stack`, `_add_layer_ports`).
- A stack's `vias` entries are via cell specs, each resolved with
  `gf.get_cell(via)`: a PDK's own via name (`via12`) or
  the cell function itself fills the stack, with no private table of allowed via
  names (`via_stack`, `via_stack_with_offset`).

### `Component` (Rust)

A builder of drawn geometry and ports: a thin binding over
`gdsf_sdk::Component` (see `gdsf-sdk.md`), which holds the elements, ports and
references and does the building. The binding
converts microns to database units and back, and holds no geometry logic:

- `add_rectangle(layer, x0, y0, x1, y1)`, `add_polygon(points, layer)`,
  `add_path(layer, width, points)` — `layer` is a `(layer, datatype)` pair and
  coordinates and width are **microns**. `add_polygon` takes the points first,
  as gdsfactory does.
- `add_label(layer, x, y, text)` — a GDS text element at `(x, y)` microns on
  `layer`, a `(layer, datatype)` pair. gdsfactory's labels helper writes these;
  gdsf has no label *reader* yet.
- `layers()` / `polygons(layer)` / `area(layer)` — the `(layer, datatype)` pairs
  the component's own boundaries **and paths** sit on, the boundary vertices on
  one of them (microns), and the total area in µm² of the **merged** region per
  layer (a shape drawn twice counts once, overlapping shapes their union, as
  gdsfactory's `Region.merge`). A `PATH` contributes its stroked region, not
  its centreline; `paths()` still
  exposes the bare centreline. `flatten()` first to include referenced
  geometry; these back `gf.functions.get_layers`/`get_polygons`.
- `extract(layers)`, `remove_layers(layers, recursive=False)`,
  `remap_layers(mapping, recursive=False)`, `copy_layers(mapping,
  recursive=False)` — gdsfactory's layer ops, over the component's own
  boundaries; a layer is a pair or a PDK name. `recursive` reaches into the
  placed children; because a child is a shared, immutable store realization, the op
  applies to the component and then to each child through a **copy** — one copy
  per distinct child — and only this component's references move, so a cell
  another component also places is untouched where gdsfactory's edit is global.
  `extract` flattens first (its `recursive` is inherent).
- `offset(layer, distance, flatten=False, corner_mode=2)` and
  `over_under(layer, distance=0.001, remove_old_layer=True, corner_mode=2)` —
  gdsfactory's **region** ops: a
  `distance` is microns, `offset` grows (or shrinks, negative) the layer's
  regions and rebakes them to one region set, and `over_under` is the
  morphological closing (grow, then shrink) that welds a sub-`2·distance` gap
  and drops a sub-`distance` feature. The joins are `geo`'s rounded ones;
  gdsfactory's `corner_mode` is not honored and **warns** when a caller asks for
  a corner other than the default, and the polygon set differs from
  gdsfactory's KLayout region by slivers. `fix_width(layer, min_width)` and
  `fix_spacing(layer, min_space)` repair narrow features and gaps with the same
  `geo` buffer — a morphological opening and closing — and `trim(left, bottom,
  right, top, flatten=False)` clips **every** layer to the box.
  `fill(fill_cell, fill_layers, exclude_layers, ...)` tiles `fill_cell` as
  **references** over the region the `(layer, keepout)` pairs define, minus the
  excludes: the
  region is read through a flattened **copy** (the placed children count and no
  referenced cell is touched), the grid is anchored at the component's
  lower-left corner with a step of the cell's bbox plus `x_space`/`y_space` (a
  cell is placed only where its bbox fits wholly inside the region), and a run
  of positions becomes one array reference. `fill_regions`/`exclude_regions`
  (a KLayout `Region`) are refused when non-empty, and
  `n_threads`/`tile_size`/`tile_border`/`multi` are accepted and not honored.
- A layer is a 2-tuple, wherever the SDK takes one (these methods,
  a `CrossSection`'s bands, `rect`) or returns one (`bands()`). gdsfactory's
  **bare layer number** is accepted as `(number, 0)`, so a gdsfactory caller
  runs unchanged.
- `add_port(name=None, *, center=None, orientation=None, cross_section=None,
  layer=None, width=None, port=None, port_type=None, keep_mirror=None,
  mirror=None, domain=None, info=None)` —
  records a `Port` and **returns it**.
  It names the profile the factory reference `cross_section` carries, or the
  built-in layer + width profile from its core band when it is anonymous. `center`
  is `(x, y)` microns and `orientation` is degrees. With `port=` (a `Port`,
  e.g. a child reference's), it copies that port's position, orientation and
  profile, and a given `center`/`orientation`/`cross_section`/`layer`/`width`
  overrides the copy; without `port=`, `center` and `orientation` and a profile
  are required (a `TypeError` names what is missing). The port's **domain**
  (`optical`, `electrical` or `unspecified`) is its cross-section's `domain`
  unless `domain=` or `port_type=` sets it. `port_type` is
  gdsfactory's string: `optical`/`electrical` set the domain, any other value
  is also kept in the port's `info["port_type"]` (`vertical_*` and
  `edge_coupler` are optical, `placement` unspecified). `info=` is the port's
  own metadata dict, outside the content address. `keep_mirror` is accepted for
  gdsfactory compatibility but not carried. A `Port` reads back `domain`,
  `info` and `port_type` (the `info` type, else the domain name), and
  `Component.set_port_type`/`set_port_domain`/`set_port_info` change them,
  since a port is a read-only view. gdsf's positional `x`, `y`, `angle` and
  `cross_section` remain accepted as a convenience.
- `add_pin(name, ports)` — declares a pin: a named group of the component's own
  port names that are one connection point.
  It is a name over existing ports, with no geometry; it is recorded in the
  component's interface, so every placement inherits it. A port may be on **at
  most one** pin: naming a port already on another raises a `ValueError`. A pin
  named with an index range (`o[1:4]`) is a **bus pin** over its members in
  order, and must name exactly that many ports.
- `add_bus_ports(name, ports)` — gdsf's bus ports: a copy of
  each port named `name[0]` … `name[N-1]` in the order given, plus the bus pin
  `name[N-1:0]` over them, so a schematic wires them as one bus; returns the new
  names and raises a `ValueError` for an empty list.
- `create_pin(name, ports, pin_type=None)` — gdsfactory's form: it registers the
  pin over `ports` (objects or names) and returns a `Pin` with `name`, `ports`
  and `pin_type`, which `gf.routing.resolve_pins` resolves.
- `ports` — a `Ports`: by name (`ports["o1"]`, a `KeyError` listing the
  names otherwise), by index (`ports[0]`, `ports[-1]`), by array element
  (`ref.ports["o2", ia, ib]`, kfactory's spelling: column `ia` and row `ib`,
  0-based, on an array reference; an `IndexError` out of range and a
  `KeyError` on a plain reference), iterable in order,
  `"o1" in ports`, `len(ports)`, `names()`. A `Port` is read-only: `name`,
  `x`, `y`, `center` (microns), `angle` and gdsfactory's `orientation`,
  `width` (the core band's width, derived from the profile, since a port has
  none of its own), `layer` (the core
  band's `(layer, datatype)` pair, or `None` when the profile cannot be
  resolved), `cross_section`
  (the kind-tagged reference) and `cross_section_name` (its `gdsf-types`
  summary, `name(params)`). A `Port` can also be **constructed detached** —
  `Port(name=…, center=…, orientation=…, width=…, layer=…)` or with
  `cross_section=…` — to hand to a router; it is **immutable** (no setters;
  `moved()`/`flipped()` return new ports) and carries no component and no net,
  unlike `add_port(port=ref["o2"])`.
  There is no `port_specs()`; the contract is derived from the ports.
- `bbox` — `((xmin, ymin), (xmax, ymax))` in microns, zeros when there is no
  geometry; `xmin`, `ymin`, `xmax`, `ymax`, `xsize`, `ysize`, and the centre
  `center`, `x`, `y`
  (`gdsf_sdk::Component::bbox`; a cell from the store has its stored bounds).
- `add_ref(child, x=0, y=0, angle=0, reflection=False, mag=1, columns=1,
  rows=1, column_pitch=0.0, row_pitch=0.0, name=None)` places a child
  with its origin at `(x, y)` microns, records the child's key as a
  dependency, and **returns an `Instance`**. `component << child` is
  `add_ref(child)`. A child with **no factory reference** (a bare in-memory
  component) warns with a `GdsfDivergenceWarning` at the placement — however
  deep in the hierarchy — because the netlist can only name it by content
  address and a consumer cannot rebuild it;
  a factory-built child is silent. The reference names such a child by its
  content address (`<name>@<16 hex>`), and `write_gds` writes the child's
  structure under that same name, so the written file reads back (issue
  #139). With `columns`/`rows` beyond one it is an **array
  reference** repeated at the pitches; the reference's `ports` and
  `bbox` then span every element, and `flatten` expands it. Pass `name` to name
  the instance, or assign `ref.name`; a name is
  written as the reference's GDS `PROPATTR 0`, and `ref.explicit_name` reads it
  (`None` when `ref.name` is derived). One element of an array is
  `ref.ports[name, ia, ib]`; `ref.connect` from or to that element port moves
  the whole array and records the net on the element, which the circuit and
  `get_netlist` write as `ref<ia.ib>,port` (the schematic's element port
  `<port>_<row>_<col>`, 1-based). `component.insts` is a mapping of
  instance name to `Instance` that iterates its `Instance`s (gdsfactory's
  behaviour), so `for instance in component.insts` yields instances while
  `component.insts[name]`, `.keys()` and `len()` key by name;
  `ref in component.insts` also accepts an `Instance`, true when it is a live
  reference of this component, and `Instance` equality is by parent and handle;
  `component.instance(name)` resolves one or `None`. An instance's `cell`
  resolves the referenced component from the current session by its child cell
  name (gdsfactory's `Instance.cell`), with the `settings` its artifact recorded
  (`Artifact.params`; none when it has no artifact), else the parent's in-memory
  child, else the factory the name names; A component read back from
  the store or a `.gds` file exposes its instances too: their names come from
  the stored properties, and their child `ports`/`bbox` are resolved from the
  store (or the file's own cells). An `Instance`
  reads `name` (the explicit name, or the derived one when none was set),
  `ports` (a `Ports`, placed), `bbox` and `xmin` … `ysize`, `origin`
  (microns), `angle` and `mirrored`, and `to_component(levels=0)` (this
  reference as a new flat component, the parent untouched). It moves like
  gdsfactory's instance,
  each operation returning the reference so they chain:
  - `move(origin, destination=None)`;
  - `rotate(angle, center=None)`;
  - `mirror(p1=(0, 1), p2=(0, 0))`, with kfactory's displacement;
  - `mirror_x(x=0)` and `mirror_y(y=0)`;
  - `movex(origin, destination=None)` and `movey(...)`;
  - the bound setters `xmin = …`, `xmax`, `ymin` and `ymax`, and the centre
    setters `x = …`, `y` and `center = (x, y)` (the bounds' midpoint);
  - `connect(port, other, other_port_name=None, *, mirror=False,
    allow_width_mismatch=False, allow_layer_mismatch=False,
    allow_type_mismatch=False)`. `port` is a name or one of the reference's
    ports; `other` is a `Port`, or a reference with `other_port_name`.

  `ref["o1"]` and `ref[0]` are `ref.ports[...]`. `Component.add_ports(ports,
  prefix="", suffix="")` copies ports (a `Ports` or any iterable of `Port`s),
  renamed `prefix + name + suffix`, and `Component.clear_ports()` removes every
  port (gdsfactory's `component.ports.clear()`). The links of the cleared
  ports go with them, and a port added again where a cleared one was (by
  `add_port`, including `add_port(port=…)`, or `add_ports`), facing the same
  way, takes that port's links under its new name, as gdsfactory links ports
  by where they are. A port reusing a cleared name elsewhere has no link.

  `add_ref` decides from the kind of transform (issue #29):
  a Manhattan reference (a multiple of 90 degrees, integer magnification)
  has its origin snapped to the grid, and a reference rotated by any other
  angle keeps its origin unrounded while the cell builds, as do the
  move/rotate/mirror operations on it, and is baked to the grid when the
  `@cell` returns. `add_ref_off_grid(child, x, y, angle=0, reflection=False,
  mag=1)` places a child **exactly**, at an unrounded transform even when it
  is Manhattan, e.g. a straight continuing an all-angle route at an off-grid
  point; `connect` to an exact port does the same. An exact reference stays
  live when the `@cell` returns and through the store (persisted as an exact
  origin on the stored `Sref`), so a cache hit returns the same
  instances, exact placements, and recorded netlist as a fresh build.
  `component.off_grid` is derived, never set: it reads
  true when an exact reference sits off grid or when a port is off grid. An
  off-grid reference reads its exact, unrounded port centres. `add_polygon`
  and `add_port` always keep exact points for whatever lands off grid (see
  "Exact shapes and ports" in `gdsf-sdk.md`).
  `component.has_off_grid_placements` reads whether any reference is placed
  off grid, and `component.has_settled_off_grid_placements` whether one that
  is not exact is; an off-grid port alone counts for neither.
  `component.flatten_to_grid(keep_exact=False)` bakes the references placed
  off grid (the exact ones too, unless `keep_exact`): their shapes are
  rounded once, in this component's frame, from their exact points, and on-grid references stay references. `write_gds` (and OASIS
  export) bakes every off-grid reference on root components and on any
  referenced stored child cell, so none is written hierarchically and rounded
  again on read-back.

  `gf.ComponentAllAngle` is `Component` and `@gf.vcell` is a `@gf.cell`: there
  is no virtual flag. The built-in `*_all_angle` bends and
  `straight_all_angle` sweep their polygons point by point through
  `add_polygon`, so they keep exact shapes and ports, and a parent that places
  them off grid rounds them once (issue #29).

  The semantics are `gdsf_sdk::Component`'s (see `gdsf-sdk.md`). Lengths are
  microns, converted unrounded, so the builder rounds once. A builder error is
  a `KeyError` for a missing port and a `ValueError` otherwise.
- **`connect`'s profiles.** `connect` compares ports through profiles. A
  built-in profile is read from its reference. A cross-section given its
  reference in this process is remembered by it, which covers profiles staged
  in an unpublished build. Anything else is resolved in the extension's current
  session, against the active build's process (the context provider's id) and
  unpublished artifacts. A cached cell's named
  profiles remain available in a cold process without running their factories;
  the usual width, layer and type checks still apply.
- `name`, `factory_name`, `function_name`, `key`, `cell_name()` (`name$<key>`;
  the format is `gdsf-types`' `conventions::cell_name`, exposed to Python — the
  SDK does not hand-roll it), `element_count()`,
  `dependency_keys()`, `port_cross_sections()`. `name` is the **gdsfactory
  name** (`<leaf>_<params>`, the parameterized
  spelling with no project prefix or key), `factory_name` is the qualified factory, `function_name` its
  leaf (or `None` for an anonymous cell) and `cell_name()` the store identity;
  the three mean the same in the SDK. A stored
  realization's `name` is read-only — an anonymous copy
  (`Component.copy_anonymous()`) is the namable route.
- `get_circuit()` — the circuit the component built, as a dict in the
  `CircuitFile` shape. `add_ref`
  records an instance from the child's reference; both reference ports and
  component interface ports carry their origin (preserved through
  `Ports.filter()` and `Pin.ports`), so `ref.connect("o2", c.ports["o1"])`,
  `c.add_port("o1", port=ref["o2"])`, and routing between ports all record the
  circuit's nets. Every router (`gdsf.route`, `route_single`,
  `route_single_electrical`, `route_bundle`, `route_bundle_electrical`,
  `route_bundle_from_waypoints`, `route_bundle_all_angle`, `route_single_sbend`,
  `route_bundle_sbend`, `route_dubins`, `route_quad`, `route_sharp`,
  `route_astar`, `route_fiber_array`, and the `add_*` wrappers over them)
  records its routed connectivity via `Component.record_route_connect(port1,
  port2)`: routes that place intermediate cells (straights, bends, sbends,
  tapers, extruded route cells) record the chain through those cells to both
  routed ports, and polygon-only routes record a direct routed connection
  between the two ports; a route materialized through `gf.route` records the
  links its materializer's passes make, each route through
  its own cells, so a crossing joins each route through the axis on it; bare
  coordinate tuples and ports from other components
  are ignored without adding `unknown_targets`. `write_circuit(file)`
  writes the same JSON, and `circuit_report()` names what a circuit cannot
  carry (`own_shapes`, `arrays`, `scaled`, `unresolved`, `stale_nets`,
  `unknown_targets`). A `connect` or route followed by a move keeps the net and
  warns at construction (`stale_circuit_nets()`, a plain `warnings.warn`);
  connectivity is never taken from coincident geometry. A `@cell(schematic="circuits/mzi.json")`
  marks a cell as realizing that schematic circuit file (accepting a `str` or
  `os.PathLike`). The stored realization records this declaration, and a fresh
  or store-loaded component reports it as the circuit's `derived_from`.
- `info` — the component's derived metadata, as a live dict-like `Info` view,
  not a dict: `__getitem__`/`__setitem__`/`__delitem__`/`__contains__`/`__len__`/
  `__iter__`, `get`, `keys`, `values`, `items`, `update`, `copy`, `clear`. Reads
  and writes go to the component; a nested map or list is itself a live view, so
  `c.info["a"]["b"] = 1` sticks. A value is a null, bool, number, string, list
  or dict of those; anything else is a `TypeError`, and a non-finite float is a
  `ValueError`.
- `settings` — a frozen, read-only mapping of the canonical parameters that
  created the component: `__getitem__`/`__contains__`/`__len__`/`__iter__`,
  `get`, `keys`, `values`, `items`, `copy`. It is written by the `@cell`
  wrapper from the call; a hand-built or imported cell's is empty. Writing
  raises `TypeError`. `write_gds` writes them into the
  `$$$CONTEXT_INFO$$$` structure as `kfactory:settings`.
- `copy_child_info(child)` — gdsfactory's helper: copies `child`'s `info` keys
  into this component.

### Booleans (Python)

`gf.boolean(a, b, operation="not", layer=None, layer1=None, layer2=None)`
differences two operands' own boundaries on the given layers, over
`gdsf-sdk`'s boolean module. Only `operation="not"` is
accepted (another is a `ValueError`); a layer is a `(layer, datatype)` pair;
`layer1`/`layer2` select the operands' layers and `layer` the result's. An
operand is a `Component` or an `Instance` — an instance resolves through
`Instance.to_component(levels=0)` to its transformed flat geometry, as
gdsfactory's does — and an
operand that places references is **flattened first** (from the running build
and the store, or its remembered cells), so a component with children no
longer silently contributes nothing; a reference that cannot be resolved is an
**error**, not a silent drop.

`gf.merge(component, layer=None)` unions a component's own boundaries into
merged regions per layer; `layer` merges one pair and
copies the rest, `None` merges every layer. It returns a new flat component of
boundaries, like `boolean`.

### Path (Python)

`gf.path.Path` is a polyline with `points` (an `(N, 2)` float64 array),
`start_angle`, `end_angle`, `append`, `length()` and `copy()` — gdsf's stand-in
for gdsfactory's kfactory `UMGeometricObject`. `straight` and
`arc` build it; `arc`'s default point count uses a fixed bend resolution
(`DEFAULT_BEND_POINTS_DISTANCE`) where gdsfactory reads the active PDK.
`Path.extrude(cross_section)` and the module-level `extrude(p, cross_section)`
re-model onto gdsf's Rust `extrude` and return a component (the layer/width/
function/inset arguments are not honored). The rest of `gf.path` (`euler`,
`smooth`, `transition`, `topic`, …) is still a stub.

### Port selection (Python)

`gf.port.select_ports(ports, prefix=None, suffix=None, orientation=None,
width=None, names=None, clockwise=True, sort_ports=False, layer=None,
layers_excluded=None, port_type=None)` filters a sequence of ports, as
gdsfactory's `select_ports`: each given criterion narrows the
list — `prefix`/`suffix` and `names` by name, `orientation` by
`numpy.isclose`, `width` exactly, `port_type` by the port's `port_type` (its
legacy type, else its domain), and `layer`/`layers_excluded` by
the port's GDS layer (each warns `GdsfDeprecationWarning`) — and
`sort_ports`/`clockwise` orders the result through
`sort_ports_clockwise`/`sort_ports_counter_clockwise`. It returns a Python list.
`select_ports_list`/`get_ports_list` take the same criteria and forward them.

`select_ports_optical`, `select_ports_electrical` and `select_ports_placement`
are gdsfactory's `partial(select_ports, port_type=...)` for `"optical"`,
`"electrical"` and `"placement"`; a `cross_section` name narrows them further.

`gf.port.flipped(port)` and `move_copy(port, x, y)` **derive a new view** — a
gdsf port is read-only.

The port renamers follow gdsfactory's: a naming `function` (by default
`_rename_ports_clockwise` or `_rename_ports_facing_side`) numbers the selected
ports, and every other `select_ports` criterion is forwarded to the selector.

- `rename_ports_by_orientation(component, layers_excluded, select_ports,
  function, prefix)` and `auto_rename_ports(component, function,
  select_ports_optical, select_ports_electrical, select_ports_placement,
  prefix, prefix_optical, prefix_electrical, prefix_placement, port_type)`
  **return a renamed copy**, since a port is read-only; the copy keeps every
  port in its original order and unselected ports keep their names. A `None`
  selector skips its group; a `port_type` renames only that type with
  `prefix`. `auto_rename_ports_counter_clockwise` and
  `auto_rename_ports_orientation` are partials over `function`.
- `auto_rename_ports` counts an `unspecified` port as optical by default, a
  divergence from gdsfactory (where every port has a declared type); passing
  `select_ports_optical=select_ports_optical` restores gdsfactory's selection.
- `map_ports_to_orientation_cw`/`_ccw` and `map_ports_layer_to_orientation`
  return a `{renamed: original}` mapping; the layer variant prefixes each name
  with `"{layer}_{datatype}_"` and numbers each layer on its own.
  `auto_rename_ports_layer_orientation` renames a copy with that mapping.
  gdsfactory 9.51 carries its direction counters across layers there, so its
  names differ; gdsf numbers per layer, as `map_ports_layer_to_orientation`.

`core_port`/`port_array` (needing `with_width`) and `read_port_markers` remain
out of scope, each with its primitive named in the ledger.

### QR (`gf.qr_matrix`)

`gf.qr_matrix(data)` is the QR module matrix for `data` as a two-dimensional
NumPy boolean array, `True` dark, including the 4-module quiet-zone border, matching Python
`qrcode`'s `QRCode().get_matrix()` on its defaults. It is the matrix; a
cell places a pixel per `True` module (the demo's `qrcode` does).

### Text (Python)

`gf.text_freetype(text="a", size=10.0, justify="left", layer=None)` renders
`text` with the bundled public-domain OCR-A (`gdsf-fonts`' `OCR_A`) through `gdsf-sdk`'s text module and returns a
`Component`, cutting glyph holes and aligning `justify`
(`"left"`/`"center"`/`"right"`). `size` is microns and
`layer` a `(layer, datatype)` pair (default `(1, 0)`), unlike gdsfactory's
`layer="WG"`; the demo's `text_freetype` cell resolves the name.

### Flatten (`Component.flatten`)

`component.flatten(merge=False)` bakes every referenced child's geometry into
the component and drops the references, recursively. With `merge` the
baked boundaries are also unioned per layer, so the flattened cell is the
region a GDS reader sees; the default keeps the separate
pieces. It resolves each child by its stored cell name from the running build,
then the store, so it needs an open store, and a reference that cannot be
resolved is an error (never a silent drop). The component's own ports are
kept; a reference's ports are not promoted. The component still records every
child it ever referenced (`dependency_keys`), so `stage` consumes them: a
changed child invalidates the flattened parent even though it is no longer
placed.

`component.absorb(reference, levels=0)` bakes **one** reference and drops it,
leaving sibling references live: `levels=0` bakes its whole subtree, and
`levels=k>0` promotes its sub-instances up `k` levels, so `levels=1` replaces
the reference with its child's contents. A sibling
`Instance` handle stays valid (`ref in component.insts`), because a removed
reference is tombstoned rather than renumbered. `Instance.to_component(levels=0)`
is the parent-untouched form: this reference as a new flat component, with the
same `levels`.

`component.flatten_to_grid()` bakes the references placed off grid so no
reference is left at an off-grid placement (issue #29); on-grid references stay
references. Within each off-grid reference's subtree, abutting boundaries on a
layer are unioned in exact coordinates before the off-grid transform is applied
so internal T-junctions do not split into sub-dbu cracks under rotation, while
separate sibling references in the parent stay unmerged. A `@cell` return and
staging bake only the off-grid references that are not exact
(`flatten_to_grid(keep_exact=True)`) and keep the exact ones live in the store; `write_gds` and OASIS export bake the rest, so no off-grid
reference is written to GDS/OASIS.

### `CrossSection` (Rust)

A transverse profile:
`CrossSection(name, bands, core_bands=(0,), radius_min=0, *, simplify=None)`, where `bands` is a list
of `((layer, datatype), min, max)` tuples — a layer pair and bounds in microns —
`core_bands` the sorted indices into it that carry the default port, and
`radius_min` — the smallest bend radius the profile supports — microns too. `simplify` is a list of `(band, tolerance)` pairs in microns
that every extrusion of the profile applies to a band it names no tolerance
for; a band index out of range raises `ValueError`, and a zero tolerance is
dropped.
`name` (settable), `bands()`, `core_bands`, `radius_min` (microns, on
the grid), `simplify`, and `port_reference()` — the kind-tagged reference a port on the
profile names: its factory reference, or the built-in from its main core band.
The free `extrude(component, cross_section, points, ports=("o1", "o2"),
extra_ports={…}, simplify={…})` pyfunction sweeps a profile along a polyline of
micron points, adding one polygon per band; `cross_section` is any
`CrossSectionSpec` — a name, a factory, a profile, gdsfactory's dict spec or the
boundary-form reference dict of a realized cell — and is resolved through
`get_cross_section` before the Rust binding (which takes a `CrossSection`) sees
it; `ports` names the core group's port
at each end, each `extra_ports` entry `band: (start, end)` a port on that band (a
built-in rect), and each `simplify` entry `band: tolerance` simplifies that
band's offset polylines (microns) before rounding, the profile's own `simplify` filling in for a band it omits.
`simplify(points, tolerance)` is the Ramer–Douglas–Peucker simplification of a
polyline of micron points, endpoints kept.
`builtin_cross_section(reference)` rebuilds the profile a `gdsf.builtin.rect`
reference names (through `gdsf-types`' `builtin_profile`), which is how the
package resolves one.

The constructor also accepts **gdsfactory 9's arguments**:
`CrossSection(sections=…)` reduces each gdsfactory-9 `Section` (or a `(layer,
min, max)` band) to a band through `cross_section.utils._legacy_bands`, so the 9
spelling reads on the class itself. `radius`, `components_along_path` and
`Section.width_function`/`offset_function` are accepted and ignored with a
`GdsfDivergenceWarning` — a **materializer** owns them — as are
`Section.hidden` and `Section.skip_transition` (no gdsf equivalent) and
`bbox_layers`/`bbox_offsets` (an alternative: the bbox rectangle is sized from
the finished cell, so it is `add_padding(c, layers=, default=)` on the cell). `Section.port_names`/
`port_types` and `insets` steer to `extrude()` with a
`GdsfDeprecationWarning`, and `Section.name` is the band index.
`Section.simplify` also steers to `extrude()` on the constructor, while
`cross_section(...)` keeps it on the profile as that band's tolerance, beside
`cladding_simplify` (one tolerance per cladding layer, a float broadcast) and
a `simplify={band: tolerance}` mapping for any other band.
`cross_section(...)` warns for `bbox_layers`/`bbox_offsets` like the
constructor does. The presets forward `cladding_simplify`; `rib` defaults it
to 50 nm and `rib2` simplifies its slab at 50 nm, as gdsfactory's do.
gdsfactory 9's profile-level `port_names` is an alternative
(`extrude(ports=)`), as are the heater's `insets` and the pn `slab_inset`
(`extrude(insets=)`: an inset is measured from the path's ends, an extrusion
property), and `main_section_name` is removed: a profile is a band
stack with band 0 as its core. `gf.Section` and
`gf.ComponentAlongPath` are real carriers, re-exported at `gf.cross_section` and
the top level; `cross_section(...)` forwards its legacy arguments into the same
reduction, so the translation exists once.

### `Session` (Rust)

An open `.gdsf` store. The factories a process declares are **process-wide**
(`DECLARED`, by factory id): opening a `Session(path)` registers every declared
factory in that store (`Project::register`, writing only what is new) and sets
its `Current` to exactly the declared revisions (`Current::declared`), so a
stored artifact with an input this process did not declare is not current.

- `declare(name, kind, code_hash, params, source=None, symbol=None)` — `kind`
  is `"cell"`, `"xsection"` or `"materializer"`; `source` an optional `(file,
  line)`, `symbol` an optional embedded-symbol name. It adds the revision to
  the declared set and inserts it into `Current` in place
  (`Project::update_current`) rather than
  rebuilding it from every declaration; the body is not run. A revision the
  store already holds as the factory's latest writes nothing; otherwise the
  registration is **pending** and written with the session's next publish, in
  the same transaction.
- `unknown_inputs(name, params)` → `[(factory, fingerprint, source file)]`,
  the input revisions of the call's stored candidates this process neither
  declared nor observed; `observe(name, fingerprint)` holds such a revision
  current without declaring it (process-wide `OBSERVED`, under the declared
  revisions in `Current`).
- `enter()` / `exit(publish=True)` (the outermost `enter` takes the store's
  shared build lock, released once the build has published; a
  declaration-time build left for a later publish does not keep it, so an
  idle process never blocks cleanup — the publish re-check covers it) — nest into and out of the **calling
  thread's** build (each thread has its own nesting and staged artifacts; the
  package's consumed-frame stack is thread-local too); leaving the
  outermost level publishes everything staged under it, with the pending
  registrations, in **one** write transaction. With `publish=False` the
  outermost level keeps what it staged for the next publish.
- `flush()` — write the pending registrations and every idle thread's staged
  leftovers now, the registrations in one transaction with the first build
  (none when there is nothing); a no-op when the calling
  thread is inside a build. A thread's leftovers otherwise ride along with its
  next build's single transaction: when that build starts (`enter`, holding
  the build lock; not for a declaration's own build, `enter(publish=False)`,
  which publishes nothing) the leftovers are checked without writing
  (`Session::stale_staged`), and any a cleanup made stale — with any leftover
  built on them — are dropped (`Build::without`) before the body runs, so the
  body rebuilds what it needs. `flush` drops stale leftovers the same way. A publish that fails
  keeps the pending registrations for the next one. The store views below (`definition`, `verify`, `artifact`,
  `realization_count`, `cross_sections`, `materializers`) flush first, so a
  process reads its own pending writes.
- `lookup(name, code_hash, params)` → `Component | None` (its `key` set to the
  artifact id), `lookup_cross_section(name, code_hash, params)` →
  `(CrossSection, id) | None`, `lookup_materializer(name, code_hash, params)` →
  `(config, id) | None` — the build's staged artifacts first, then the store;
  nothing is written.
- `stage(name, code_hash, params, component, consumed)`,
  `stage_cross_section(name, code_hash, params, cross_section, consumed)`,
  `stage_materializer(name, code_hash, params, config, consumed)` — stage a declared
  factory's result in the current build and return its artifact id; `consumed`
  is the ids its nested calls returned. Outside a build the result is published
  at once. Staging a revision this process never declared is a `ValueError`; a
  result that places or consumes a cell or artifact neither the build nor the
  store holds raises the SDK's `ForeignReference` error (e.g. a module whose default
  arguments call factories was imported before `gf.open_store`).
- `code_hash` is the calling wrapper's own revision. The binding keeps every
  revision the process declared (process-wide `REVISIONS`, by factory and
  fingerprint), and a lookup or stage resolves against `Current` with that
  factory's revision (and schema) overridden by `code_hash`
  (`Project::session_with`), so two closures made by one function — two
  revisions of one factory — are both usable at once. `Current` carries the
  declared schemas, so a declaration not yet written still canonicalizes its
  calls. A wrapper from before a reload of its module is refused in Python
  (below), never resolved here.
- `compact_to(destination)` writes a compacted copy of the store
  (`Project::compact_to`), after flushing what is pending.
- `cleanup(keep=[])` (after flushing what this process has pending) →
  `(artifacts, cells, revisions)` removed
  (`Project::cleanup`; `cells` are content-addressed route cells nothing kept
  places; it raises while any build holds the store's lock).
- `artifact(key)` → `(factory name, revision, consumed ids, inputs)`, the
  inputs as `(factory name, fingerprint)` pairs, or `None`.
- `store(component, content_addressed=False)` writes a cell and returns the
  name written; with `content_addressed=True` the cell is named
  `<name>@<content address>` (the SDK's `content_addressed_name`), so it is
  never replaced and cleanup can verify it (when
  a cell of that name already exists nothing is written);
  replacing a plain cell a published result places is refused (the SDK's
  `PlacedCell` error, through `save_cell`); `load_component(name)` reads one back (a cell staged in the running build
  first, then the store, as `write_gds` resolves referenced cells too);
  `definition(name)` reads a factory's latest revision; `verify()` returns one
  line per `Invariant`; `realization_count(name)` counts a factory's artifacts,
  current or not; `cross_sections(name)` lists a factory's **current** profiles
  as `(params summary, bands, radius, core_bands)`, bands and radius in microns; `materializers()` lists the current materializer configs as
  `(name, config)`.
- `compose_circuit(root, name, context=0)` and `compose_circuit_with(root, name,
  component_routes=None, context=0)` compose the circuit file at
  `<root>/<name>.json` in the build context the caller passes — the **placing
  project's**, `_context.compose_context(root)`, which `realize_circuit` and
  `read.from_yaml` pass — as a
  parameter-less pcell:
  an enclosing build's context when there is one, else the project at `root`.
  A circuit composed from a project's build, from `realize_circuit`, or from a
  `.pic.yml` compose resolves its non-FQN instance names in that project, and the
  compose resolves against the build's **staged** cells as well as the store, so
  a netlist read inside a cell build finds the instances it just realized; the
  composed component records the file's circuit (`get_circuit()` reproduces it),
  and a net named in `component_routes` places that route instead of sweeping
  it. Each instance's child ports are resolved through the read view the layout
  was composed in, because LMDB refuses a second read transaction on one thread
  (`MDB_BAD_RSLOT`) and a nested store read would leave every instance's ports
  empty.

The port contract is not stored per definition; a realized cell's ports carry
it. Opening an
incompatible store regenerates it with a warning rather than raising.

### The extension is a one-way layer

The extension (`gdsfactory._gdsf`) imports nothing from `gdsfactory` (`test_one_way.py`
fails on any `import("gdsfactory…")` in `src/`). It calls Python only through a
callable it was handed — a factory wrapper, the context provider, or gdsfactory
9's `CrossSection(...)` reduction (`_gdsf.set_legacy_cross_section`, registered by
`cross_section.utils`) — and,
for a stored reference to a factory this process has not declared, by importing
the module the reference's qualified name names (the reference is data).

- **The current session is the extension's.** `_gdsf.set_current_session(session,
  project_root=None)` makes a `Session` current and its grid the process grid;
  `_gdsf.current_session()` returns it. `open_store` and the lazy `_store()` set
  it; the package keeps no session of its own. A `Session` constructed directly
  is not current and does not move the grid. `Session.path` is the store
  directory it was opened at.
- **The factory registry is the extension's.** The decorators register each
  wrapper with `_gdsf.register_factory(kind, name, wrapper)` (`cell`,
  `xsection`, `materializer`); `_gdsf.factory(name, kind=None)` and
  `_gdsf.factory_names(kind=None)` read it. `_gdsf.resolve_cell_name(name,
  process=False)` resolves a short cell name through the store (preferring the
  calling cell's package, then the open project's, then the SDK library); with
  `process=True` it also counts this process's unpublished declarations, and
  `gf._resolve_cell_name` imports `gdsfactory.components` (and its subpackages)
  between the two, the one step that stays Python. `_gdsf.resolve_cross_section_name`,
  `_gdsf.resolve_cross_section(reference)` and `_gdsf.rehydrate(value)` (`gf._rehydrate`)
  are the extension's. The calling cell's module is `_gdsf.set_cell_module` /
  `_gdsf.cell_module`, set by the `@cell` wrapper around its body.
- **The context id comes through one provider.** `gdsfactory._context`, which
  the package imports, registers `context_id` with `_gdsf.set_context_provider`;
  the extension calls it for profile and layer resolution (zero, gdsf's generic
  process, when there is none or when it is already running on the thread).
- **Layer names resolve in the extension**: through the stored record of the
  current context's layer map, else gdsf's generic map, which
  `gpdk.layer_map` registers with `_gdsf.set_generic_layers`. `_gdsf.get_layer`
  and `_gdsf.get_layer_name` expose it; every `Layer` argument resolves there.
- **The values it returns are its own**: `kcl` (`_gdsf.kcl()`, a `KCLayout`:
  the grid, read-only, and `metadata_for`), `Bounds`, `SizeInfo`, `Trans` and
  `Vector` are `#[pyclass]`es; a port's `layer` (`LayerTuple`), a profile's
  sections (`Section`) and a component's `layers` (`LayerList`, callable) are
  real `tuple`/`list` subclasses the extension builds once, so `isinstance`,
  JSON and NumPy treat them as sequences.
- **`GdsfDivergenceWarning` and `MigrationError` are the extension's**;
  `_migration` and `_removed` re-export them.
- **What needs the package is attached from Python** in front of the
  extension's method: `Component.add_port` and `Component.fill` normalize a name
  or gdsfactory's dict spec (`get_cross_section` / `get_component`) before the
  extension sees it, which takes a `CrossSection`/`Component`, a factory or a
  stored kind-tagged reference; `Component.to_dict` cleans `info` with
  `clean_value_json`; `Component.to_3d` is `export.to_3d`.

`Session.revision()` (and the free function `gf.revision()`) is the store's
revision: how many write transactions have committed changes to it, in any
process; tests use it to show that a hit writes nothing. `open_store` reuses
an already-open store for the same path, and flushes the store it leaves. It
also fixes the project root as the nearest `pyproject.toml` at or above the
store, so a store a host keeps a level deeper (`.gdsf/store`) resolves the
project rather than `.gdsf`. The package also flushes the open store at interpreter exit (`atexit`),
so a process that only declares records its factories once. A switch to another
store also re-runs there every declaration-time build (below), kept by factory
name in `_declaration_builds` once it has succeeded (a cross-section or
materializer local to a function is not kept); one that fails there is reported as a warning and
skipped, never aborting the switch.

Each module file a factory is declared from is recorded with its fingerprint
(`_declared_files`). `_refresh_project(root)` forgets from `sys.modules` every project module under
`root`, with its bytecode cache (`importlib.util.cache_from_source`), when any
declaring file under it is gone or its fingerprint moved — never `gdsf`,
`__main__`, a file under a hidden or ignored directory, or an installed
package (`site-packages`/`dist-packages`, or under `sys.prefix` /
`sys.base_prefix` unless that prefix contains the project); a namespace
package (no file) goes when all its directories are in the project. The next
import loads them as they are. On a store switch, a declaration-time build
made before its module was forgotten (by declaration counter) is skipped. The
commands call it before opening the store, so no forgotten code is replayed
there. A
wrapper declared before its module was forgotten, and not imported again, is
refused like a pre-reload one (`_purged` keeps the declaration counter at the
purge); `gdsf realize`, `gdsf
materialize-routes` and `gdsf declare` call it before opening the store, so a
long-lived interpreter (Pyodide) runs the edited code.

A module's fingerprint is computed once per process — by `gdsf-sdk`'s `code`
module, which keeps it with the `(mtime, size)` of every file in its closure,
the blake2b-64 of each file's content, and the modification time of each
directory where its imports probed for a module and found none (the directory
itself, or its nearest existing ancestor); `_fingerprint` asks it
(`_gdsf.module_fingerprint`) and it is recomputed when one of those files or
directories changes (a new package shadowing a module moves its directory), so
`importlib.reload` after an edit sees the edit, and touching a file without
changing it recomputes the same value. Non-project installed files
(`site-packages`/`dist-packages`, standard library, where `_project_file` is
false) fingerprint within their own top-level package and skip
per-call closure snapshots in `_declare_code`, while still catching explicit
`importlib.reload` (`_refuse_if_reloaded`) and in-place code swaps
(`_code_changes`). Observed revisions
are kept with their source path (`_observed`) and re-checked before each
lookup: one whose file's fingerprint moved is replaced by the new one, or
withdrawn (observed as fingerprint 0) when the file is gone. It is
code state, not store state.
`@xsection` and `@materializer` fingerprint their module the same way (an
`@xsection` wrapper, like a `@cell` one, carries its `code_hash`), and
`tests/test_gdsf.py` checks the scanner's golden fixture against the same
values.

`gf.build()` is a context manager that wraps any number of top-level factory
calls in one build: everything they stage is published in a single write
transaction when the block ends, also when it raises. The demo's `scripts/build.py`
builds its library inside one. A **top-level import of a project module is such
a build too**: the import hook opens it and
publishes when the import returns, so the factory calls a module makes at
import time (its default arguments) commit once, and the results are visible
to other processes as soon as the import returns. A `.pic.yml` read inside a
build realizes its instances on an idle thread, whose own build publishes
immediately, because the composition that follows reads the store and the
enclosing build has not published yet.

A declaration realizes **nothing** at import:
`@gf.xsection` and `@gf.materializer`, like `@gf.cell`, register the
factory and its parameter schema and stage no default. The eager default (and
the import-time deferral that ordered it) went because nothing needs the value at
import — a port resolves its **own** reference parameters, and a Python call
realizes what it asks for — while building cells at import is what let a bare
cross-section name resolve before the project's cross-section module loaded.
`_require_defaults` stays: the declared-default call is what an on-demand
realization uses. A realization is created by a call, through the same build
path a `@cell` call uses, so importing a project builds no cells and stages no
profiles.

### `@xsection` (Python)

The decorator wraps a **factory**: a function that may take parameters (at least
`width`) and returns a `CrossSection`. At decoration
it declares the factory (kind `xsection`) without running it; a call returns the
profile **artifact** at the call's parameters, through the same build path as a
`@cell` call (below): a hit is served from the store, a miss runs the body, sets
the profile's `name` to the qualified name (`module.function`, overridable with
`name=`) and stages it. The qualified name is the store and registry key and
the profile's `reference["definition"]`. The stale-wrapper refusal and argument
canonicalization are the same as a `@cell` call's, and the body is called with
the bound, canonical arguments. Every parameter must have a default
(`_require_defaults`), so the factory is callable with no arguments — the
on-demand realization a host uses — but the decorator itself stages nothing.

There is **one** `xsection` decorator, `gdsfactory._xsection.xsection`:
`gf.xsection`, `gf.cross_section.xsection` and
`gf.cross_section.utils.xsection` are the same object, as in gdsfactory, and it
is the only `@mirrors("gdsfactory.cross_section.utils.xsection")`. gdsfactory's
`xs_container` and `xs_default_mapping` are removed (the store is the registry).
The library presets (`gf.cross_section.strip`, `rib`, `metal3`, the heaters,
the p-n junctions) are `@xsection` factories like a project's, keyed by their
qualified name (`gdsfactory.cross_section.presets.strip`), but a preset's
profile is named as gdsfactory names it: `gf.cross_section.strip().name` is
`strip`, or the call's own `name=` argument. They are the library's only preset
set: `gdsfactory.component_functions.xsections` re-exports them (its `strip` is
`gf.cross_section.strip`), so `get_cross_section("strip", cladding_layers=…)`
takes gdsfactory's full signature whichever module is imported first. That
module adds only the gdsf presets gdsfactory has no counterpart for (`cpw`,
`pn_with_contacts`). On a function already wrapped by
`@mirrors`, the decorator puts the store wrapper inside and re-applies the
`@mirrors` keyword screen outside, so a gdsfactory argument gdsf does not carry
is warned about and dropped before the call binds to the declared schema; the
outer wrapper is the one registered. A factory in a `gdsfactory.*` module
decorated while no store is open (the presets, imported with `gdsfactory`
itself) is declared by its first call rather than at import: opening the
default store then would resolve the project's library mid-import.

`gf.cross_section.cross_sections` is gdsfactory's registry of decorated
profile factories as a **read-only view**, not a dict: it reads the
extension's factory registry (`_gdsf.factory_names("xsection")`), so every
`@xsection` factory imported in the process is in it and nothing else writes
to it. Keys are qualified names; a leaf
(`cross_sections["strip"]`) is accepted. A leaf several factories share
resolves as gdsfactory's last-write-wins dict does for a project: the one
factory outside `gdsfactory.*` first, then the one `gdsfactory.cross_section`
preset; otherwise it is a `KeyError` naming the matches. `is_cross_section` recognizes a factory by its
`cross_section_name`. The generic PDK's `cross_sections` is the presets under
`gdsfactory.cross_section` by leaf name, plus gdsfactory's `metal_routing`
alias of `metal3`.

    @gf.xsection
    def strip(width=500):
        return gf.CrossSection("strip", [(1, -width // 2, width // 2)])

    component = gf.Component("wg")
    gf.extrude(component, strip(width=300), [(0, 0), (1000, 0)])

### `@cell` (Python)

The decorator wraps a function whose keyword parameters are the pcell
parameters. It is used as `@gf.cell` or `@gf.cell(symbol="mmi1x2")`;
`symbol` names an SVG in the embedded symbol library, which the schematic
editor draws and anchors the realized ports to; `schematic` is the path
(`str` or `os.PathLike`) to the hand-authored schematic circuit file this cell
realizes. `tags` are
descriptive labels recorded on the definition — `gf.factories_by_tag(tag)`
selects the cells carrying one. After the off-grid flatten, every **explicitly named** reference
(`Instance.explicit_name` is not `None`: a `name=` given to `add_ref`, or a
name set later) gets an instance label, a divergence from gdsfactory, which
labels only `from_yaml`'s instances: `add_instance_label` writes the name at
the reference's centre on `LABEL_INSTANCE`. A reference with a derived name
(`<leaf>_<x>_<y>`) gets none, a label whose text is already on that layer is
not repeated, and a component `from_yaml` already labelled is skipped, so its
`label_instance_function` decides. The labels are ordinary text elements, so
they are in the stored cell and its content key. gdsfactory's post-build
arguments run in gdsfactory's order on the component the body returns, after
the off-grid flatten and the instance labels and before the store stages it, so the stored artifact is the processed component: `check_ports`
(default `True`) raises `ValueError` on duplicate port names; each
`post_process` function is called on the component; `ports` (a
`PortsDefinition`, port names by side `right`/`top`/`left`/`bottom`, a port's
side its orientation rounded to a multiple of 90°) is checked against the
returned ports, by side with `check_ports` and by name without, raising
`ValueError` on a mismatch; `info` is merged into the component's `info`. The
decorator's arguments are in the module's fingerprint, so changing them
rebuilds the cell like a change to the body. `set_settings=False` leaves
`component.settings` empty; the store still keys the artifact by every
parameter. `lvs_equivalent_ports` and `schematic_function` are recorded on
the wrapper (`wrapper.lvs_equivalent_ports`, `wrapper.schematic_function`,
`wrapper.schematic_driven()`, `wrapper.get_schematic(*args, **kwargs)`), where
gdsfactory keeps them on its factory. `register_factory=False` defers the
store declaration from import to the first call. `vcell` and `schematic_cell`
forward their decorator arguments to `cell`. Every other gdsfactory `cell`
argument is accepted and dropped by the `@mirrors` wrapper,
with a `GdsfDivergenceWarning`: the kfactory mechanics (`set_name`, `cache`,
`drop_params`, `overwrite_existing`, `layout_cache`, `debug_names`,
`with_module_name`) are subsumed by gdsf's store, and `snap_ports` and
`add_port_layers` are removed: gdsf keeps exact port centres (a cell's ports
are stored off grid as given) and snaps them to the database grid when GDS is
written, and gdsf has no netlist layer mapping, so port markers are drawn with
`add_pins` or grouped with `create_pin`. The wrapper
carries no `is_gf_cell`/`is_gf_vcell` flag: `gf.get_factories.is_cell` (and so
`get_cells`) recognizes a cell by its `cell_name` in the process's factory
registry (`_gdsf.factory`), and `vcell` is `cell` with a
`GdsfDivergenceWarning` to use `cell`:

1. At **decoration**, i.e. when the module is imported, it reads the
   signature, computes the `code_hash` — the defining **module's fingerprint**:
   the module and the project modules it imports by name, transitively, hashed
   exactly as the project scanner does (`_fingerprint`
   of the decorated function's own file, through `functools.wraps` layers
   (`inspect.unwrap`), with the root the nearest `pyproject.toml` (unless the
   file is in a hidden or ignored directory under it, such as the project's
   own `.venv`), else the directory the file is imported from (`_fingerprint_root_of` and `_import_root`: the file's
   path minus its loaded module's dotted name, remembered per file, else the
   deepest `sys.path` entry above it, else its own directory); `import a.b.c`
   without `as` also names `a` and `a.b`; a byte-order mark is ignored, and a
   dotted name resolves to `a/b/__init__.py` before
   `a/b.py`, under the root, `src/` and each directory between the root and
   the importing file, with or without a `pyproject.toml`; every
   base that resolves a name counts, so the closure includes each match. The
   SDK computes it with the scanner's own code (`_gdsf.module_fingerprint` →
   `gdsf_sdk::code::module_fingerprint` → `gdsf_scan::fingerprint`) and keeps it, process-wide,
   while its closure is current; the root rule for the nearest
   `pyproject.toml` is the SDK's (`_gdsf.pyproject_root`), and only a file no
   `pyproject.toml` roots makes `_fingerprint` pass the directory it is
   imported from (`_import_root`). `_gdsf.closure_digests` gives the
   closure's files with their digests for the checks below, and
   `_forget_fingerprints` (`_gdsf.forget_fingerprints`) forgets them all — but
   only when what this process ran is those files
   (`_declare_code`): the function's module was loaded from that file, the
   function's code object is one that module loaded (`_loaded_code`, the
   nested code objects of each hooked, frame-checked or compared module, by
   qualified name and first line; a buffer executed into the module's
   namespace by an IDE's run cell is not), the
   module and every loaded module of the closure ran exactly the
   fingerprinted bytes, and so did each module the function captures (a
   file outside the project's own sources, in an installed package, is taken
   as it is on disk). Any other factory — a notebook, `exec`, a sourceless
   `.pyc`, an IDE running an unsaved buffer under the file's name, a module
   edited before it was loaded here — gets a revision of its own declaration
   in this process, the blake2b-64 of a random per-process nonce and the
   declaration counter, so it is rebuilt here and its results are never
   served to another process or declaration;
   a function defined inside another (`<locals>` in its qualname) or a lambda
   folds in `code <qualname>:<digest>`, the digest of its code object's
   bytecode, names, variable names, free variables and constants (nested code
   objects likewise, frozensets sorted; `_code_text`);
   a closure folds in each captured value that fingerprints deterministically
   (`_closure_text`) — the decorated function's own closure, through
   `functools.wraps` layers, so a decorator's configuration adds nothing:
   blake2b-64 of the base fingerprint then `name=text\0`
   per such value, the text a gdsf factory as `factory <name> <code_hash>`,
   `None`/`bool`/`int`/`float`/`str`/`bytes` by `repr`, tuples and sorted
   frozensets of those (a list or set, which could change, is refused), a captured module as `module <name> <fp>` and a
   module-level function, class or builtin as `callable <module>.<qualname>
   <fp>`, `<fp>` its module file's fingerprint or `0` (`_file_fingerprint`);
   any other captured value, or a cell not yet assigned, is a
   `TypeError` at decoration) — builds the parameter schema and
   **declares** the factory (`Session.declare(name, "cell", …)`) without running
   the body, so a cell that is defined but never called is registered; with `register_factory=False` the declaration waits for
   the first call.
   Each parameter's type is taken from its annotation, else its default's type,
   else `Float`; a parameter with **no annotation and a `None` default** is
   unconstrained (`any`, `ParamType::Any`), so it accepts any value — a
   cross-section reference included — rather than being mistyped `float` from
   the `None`.
   Bounds are not inferable from a signature and are left unset.
   A default that **carries a definition reference** — a `CrossSection` or a
   `Component` returned by a decorated factory — is typed `cross_section`/`cell`
   and its default is the reference. A
   `gf.cross_section.CrossSectionSpec` (or `gf.Component`) **annotation**
   declares the same type even when the default is a lazy string the cell
   resolves in its body (`_ANNOTATIONS` maps the spec to `cross_section`/
   `cell`), so `cross_section: gf.cross_section.CrossSectionSpec = "strip"` —
   the union gdsfactory's own signature uses, a reference or a name — is a
   cross-section parameter the editor renders as one. A `gf.typings.LayerSpec` annotation (or `LayerSpec | None`, or
   either inside `Annotated[...]`) declares a `layer` parameter
   (`ParamType::Layer`) whatever its default — a layer name or a
   `(layer, datatype)` pair; a bare int is gdsfactory's KLayout layer index
   and is not a layer — so the editor can offer the layer map's names; a plain `str` annotation stays `str`. So
   `def straight(length=10.0, xs=strip(width=0.5))` declares `xs` as a
   cross-section parameter; a call may pass another profile. The decorator also
   records the pcell's **source location** — the decorated function's own file
   (`_source_file`, through `functools.wraps` layers) relative to the project
   root (the nearest `pyproject.toml` above the file, falling back to the
   store's directory) and the 1-based line of the `@cell` decorator, read from
   the function's code object (`co_firstlineno`, `_source_line`) — so a
   scanner can match it by location.
2. A call first refuses a **stale wrapper**:
   each wrapper carries a declaration counter (`_gdsf_generation`), and if its
   module's global under the function's name (through `__wrapped__` layers)
   is a *later* wrapper of the same factory — the module was reloaded — the
   call raises `RuntimeError` naming the reloaded function, without a lookup
   or a publish. Each wrapper also records its module's import spec at
   declaration (`_gdsf_spec`); a call where `sys.modules[module].__spec__` is
   no longer that spec (the module was reloaded) is refused the same way, for
   a factory made inside a function too. Above all, each wrapper records its
   code state at declaration (`_gdsf_code`: its function's code object, and a
   snapshot of each file its code depends on — its own module's file, each
   module it captures and, declared without a verified file, each module its
   code reads from its globals (`_global_values`) — holding the file's
   fingerprint and, per file of its closure, the fingerprinted hash and what
   the modules loaded from it ran), and every call checks it
   (`_code_changes`): the code object must be the same object (an autoreload
   that swaps it is refused), each fingerprint must be the recorded one (an
   edit since the declaration, loaded or not, is refused), and each module
   now loaded from a closure file must have run what it ran at the
   declaration, or the fingerprinted bytes if everything did then (a lazy
   import); a module no longer loaded changes nothing. A refusal is a
   `RuntimeError` asking to reload or restart.
   What a module ran (`_executed`, per path and module name: a blake2b-64 of
   the bytes, or `_FOREIGN` when it is not, or cannot be shown to be, the
   file) is recorded three ways. An import hook replaces
   `SourceFileLoader.get_code` for `.py` files outside the interpreter's own
   libraries and installed packages (`_project_file`): CPython loads the
   module as usual, its `.pyc` included, and the hook records the hash of the
   source bytes. It also replaces `SourceFileLoader.exec_module` for those
   files: the outermost project-module import on a thread opens a build
   (`Session.enter`) and publishes it when the import returns
   (`Session.exit`), an import a body makes while a build runs joins that
   build, and a failing import still publishes what completed. A module whose
   `<module>` frame is on the stack when gdsf is
   imported or a factory declared (`_verify_frames`) is recorded by comparing
   that frame's code with a compile of the file (`compile(..., dont_inherit=
   True)`, equal for scripts, `-m`, imports, `.pyc` and `-O`); a module
   pytest's assertion rewriter loaded is taken as its file. A module loaded
   wholly before gdsf (`_record_loaded`) is recorded as its file when the
   file is older than the process (`_process_started_ns`, a lower bound:
   Windows' `GetProcessTimes` creation time, Linux's `/proc/self/stat` and
   `/proc/uptime` less 50 ms, else `ps -o lstart=` to the second), the process
   is not a `multiprocessing`
   child started by fork (`_forked_child`), and every function and class it
   defines equals the compile's by qualified name and first line
   (`_same_definitions`); otherwise as `_FOREIGN`.
   It then binds the arguments and applies the defaults (rehydrating a
   reference parameter that arrives as a dict) and canonicalizes them
   (`_canonical_arguments`): an int for a float-typed parameter becomes a
   float, an integral float for an int-typed one an int, an int outside 64
   bits is an `OverflowError`, and the body is called with these values. A
   default that is a **factory call** — gdsfactory's `component=coupler()`,
   which Python would otherwise evaluate once, when the module is imported — is
   written as a **lazy spec** (`component="coupler"`, or a dict when it carries
   settings) and resolved by the body with the getter, before the parameters are
   recorded; the wrapper
   still resolves a `gf._Default(coupler)` a caller writes: a component
   built at import time has no definition reference, so its content address
   would be computed from whatever the store happened to hold then, and the
   same call would address a different artifact in another run. An
   argument made by a factory (it carries a `reference` and the `revision`
   that made it) whose factory this process now declares at another revision
   is refused (`_refuse_stale_arguments`): the store would resolve its
   reference at the declared revision while the body used the object.
   `Component.revision` and `CrossSection.revision` are set by the wrapper
   that returned them (0 for one built by hand). It then resolves inside a build
   (`_build`): `Session.enter()`, then `Session.lookup(name, code_hash, params)` — the
   staged or stored artifact whose recorded inputs are all revisions this
   process declared or observed. When
   nothing resolves, it fingerprints the source file of each input revision it
   does not know (`unknown_inputs`, relative to the factory's project root),
   observes those that match (`observe`) and looks up once more, so a child
   whose module the body imports lazily does not make every new process
   rebuild. A hit
   returns the stored cell under its `name$<key>` name without calling the body
   and **writes nothing**. Every call resolves through the store: the SDK keeps
   no in-process cache of cells or of calls, since another process may change
   the store (decision 5).
3. On a miss it pushes a **consumed-frame**, calls the body to obtain a
   `Component`, and stages it with the frame's ids (`Session.stage`); the
   store adds the cells it places (`add_ref`) and the profiles its ports and
   reference parameters resolve to, and keys the artifact by all of it. Every factory
   result — hit or miss — appends its key to the enclosing frame, so a parent
   records what its body consumed — including a module-level call a lazy
   import makes inside the body (the body may read its result); only
   declaration-time builds run with their own frame stack. `Session.exit()` publishes at the outermost
   call, also when the body raised: what completed is published.

So the same arguments reuse the stored cell, and a code change to the cell or to
anything it consumed makes the stored artifact not current, so the next call
rebuilds it; the old artifact stays in the store.

`definition(name)` returns the factory's latest stored revision as
`(code_hash, [(param, type)], (file, line))`.

### Definition references (Python)

A `CrossSection` returned by a `@gf.xsection` factory and a `Component`
returned by a `@gf.cell` pcell carry a **`reference`** — the kind-tagged
`{"kind": "cross_section"|"cell", "definition": …, "params": …}` naming the
definition and the parameters it was realized at — the canonical JSON form. A parameter value
that is such an object is passed to Rust as that reference (via `ParamInput`),
so it is stored as a `ParamValue::CrossSection`/`Cell` in the schema default and
the artifact's params, folding its nested params into the artifact id. The
kind-tagged form is also what `param_to_json`/`param_from_json` use, so a
reference round-trips through a circuit file and `gdsf realize`.
`Component.reference` and `CrossSection.reference` expose the reference.
`extrude(component, cross_section, points, ports, extra_ports, simplify)` sets
the profile reference on the core group's ports (and their `PortSpec`s), so the
profile travels with the port; an `extra_ports` band's port names its own
built-in rect, and a `simplify` band's offset polylines are Douglas-Peucker
simplified.
`Component.add_port(...)` takes the profile a hand-placed port sits on (the
built-in from its main core band when the profile is anonymous);
`Component.port_cross_sections()` returns them. `rect(layer, width)` is the
built-in one-band profile: a `width`-wide (microns) waveguide on the
`(layer, datatype)` pair `layer`, naming the reserved reference
`gdsf.builtin.rect(datatype=…, layer=…, width=…)`, so a port using it matches a
label-imported port on that layer pair and width. The reference's `width` is in
**database units** — `rect((1, 0), 0.5)` names `width=500` on the 1 nm grid —
because a reference is an identity that keys a content hash and that
`builtin_profile` rebuilds from, not a coordinate.

### Resolving a factory by name (Python)

`gf.get_component(component, *args, **kwargs)` returns a cell factory's
`Component`: `component` is a callable (a `@gf.cell` function, called with the
arguments) or a name. A name **with a dot** is a fully qualified
`module.qualname`; a name **without one** is a short name resolved against the
store's cell factories, and must be unique — none is a `ValueError`, several is
a `ValueError` naming the candidates. Only factories resolve (an imported cell
does not), a store must be open, and the definition's module is imported the
way `gdsf realize` imports it. A dotted name resolves in full, and a name that
does not resolve — a `gdsfactory.`-namespaced one, say — falls back to its leaf,
which is all gdsfactory keeps of a dotted path. Resolution does not consult the
PDK — a
deliberate divergence (recorded as known divergences); the PDK exists for layers,
cross-sections and settings; its `.activate()` only warns that it does nothing
(see *The PDK* below).

`component` may also be gdsfactory's dict `ComponentSpec`:
`{"component": "straight", "settings": {"length": 5}}` — the name under
`component` (or `function`) with the spec's own settings **nested** under
`settings`, gdsfactory's shape, so a sibling key is a `ValueError` (`Invalid
setting …`). `kwargs` override the spec's settings and an explicit `settings=`
argument overrides both; the spec is never written back into. A spec that names
neither `component` nor `function` is a `ValueError`.
`component` may also be gdsf's own serialized reference
`{"kind": "cell", "definition": …, "params": {…}}` — the shape a cell setting
or a circuit records: the
definition is resolved at the recorded parameters, which `kwargs` and
`settings=` override in turn. An anonymous, content-addressed cell is its
parameters, so an override, or non-empty recorded params, is a `ValueError`
rather than a silent drop. There is one `get_component`:
`gf.pdk.get_component` is `gf.get_component`, and `gf.pdk.Pdk.get_component`
delegates to it, so every spelling accepts the reference and passes a
`Component` through unchanged.
`gf.get_cell(spec)` takes the same shape but reads only `function` for the
name — a `component` key resolves to nothing, as gdsfactory's does — and returns
the factory with those settings bound (`functools.partial`), not a `Component`.

`gf.definitions()` returns the store's definitions as `(name, kind)`: kind is
`cell`, `circuit`, `xsection`, `materializer` or `abstract`.

### Checking a layout against its symbol (Python)

`gf.validate_layout_vs_symbol_port_order(component, symbol=None)` raises a
`ValueError` when a layout's ports do not sit on the same edges, in the same
clockwise order, as the anchors of the symbol it declares. `component` is a
realized `Component` or a `@cell` factory; the symbol is the factory's declared
`symbol=` name, the realized component's declaration, or an explicit `symbol`.
A path-valued `symbol=` (`symbols/foo.svg`) names project-authored artwork
beside the definition's top-level package, as a host reads it;
the wrapper reads that SVG and the validator checks its anchors, so a PDK's own
symbols are checked by the same rule as the bundled ones. The port-name sets must match exactly, including heater and other
electrical contacts: missing and extra symbol anchors are errors. Disjoint
nonempty interfaces fail; two portless interfaces match. There is no partial
matching mode. The check is
the one a PDK's own test suite runs over its cells: layout is authored geometry
and symbol art is drawn by hand, so nothing else keeps the two numbering schemes
in step. `tests/test_symbol_port_order.py` discovers every exported
`gf.components` cell declaring a symbol and checks its default realization,
without an allowlist or expected failures. Variants reuse a glyph only when
its meaning and named port geometry agree; otherwise they declare a dedicated
bundled SVG. Array glyphs depict the default count, not arbitrary parameter
combinations. Closed ring cores, grating loopbacks and `text` have portless
glyphs because their default layouts expose no ports. Contacted/heated variants
have dedicated full-interface glyphs, including all four heater anchors on
`ring-double-pn`.

`python scripts/preview_symbols.py [crates/gdsf-types/symbols/*.svg ...]` writes a standalone
review page to `scratch/symbol-port-review.html` with toggleable port names,
anchor dots and outward stubs, plus the built-in cells declaring each glyph.
Each drawing can be enlarged for inspecting dense contact labels.
With no paths it previews the whole bundle; `--output` chooses the HTML path.

### The PDK (Python)

`gf.pdk` is a gdsf-native process design kit. A `Pdk` holds a `LayerMap`
(`gf.technology.layer_map`, a dict-backed `name -> (layer, datatype)` map),
cross-sections, a layer stack and views, constants, materials and routing
strategies. Its `.activate()` is a warning no-op, and **gdsf has no active PDK**:
a `Pdk` is a value a project holds, nothing resolves *through* one, and there is
no registry and no `_set_active_pdk`. `get_active_pdk()`
survives as the **legacy view** of the current build's context, and
`gf.gpdk.PDK` is the generic `@cache`d instance, resolved lazily by the
module's `__getattr__` (as gdsfactory's), so `isinstance(gf.gpdk.PDK, Pdk)`
holds. The generic stack includes the pn doping levels `n`, `p`, `np`, `pp`,
`npp` and `ppp` on GDS layers 20-25, the same thickness and height as the
waveguide silicon, with a mesh order above the core so the core still wins an
overlap.

#### The build's context

A build resolves names in **one context**, and it is a **process**, not just a
project: a PDK project may
ship several flavors (cspdk's `si220`, `si500`, …), each its own process with
its own layer map, so the context is the **nearest module declaring a
`*LayerMap*(...)` in the declaring module's package ancestry** —
`cspdk.si220.cells.mzi` resolves in `cspdk.si220`, not in whichever flavor's map
is shallowest project-wide. The project is found by walking up from the
declaring module's file to the nearest `pyproject.toml`, falling back to gdsf's
own project (the repository root); gdsf's own project is the nearest
`pyproject.toml` above the `gdsf` package **within its install environment**, so
a `gdsfactory` wheel installed into a project's own `.venv` is not mistaken for that
project. A module whose ancestry declares no map
falls back to the project's shallowest, then to gdsf's generic process. The
context is a `contextvars.ContextVar` (`gf._context`), entered once by the
outermost `@cell`/`@xsection` wrapper of a build and never reassigned inside it,
so a library cell called from a foundry project builds *that* project's layers
and profiles — and is **staged and keyed in that project's process**, not its
founding module's, so `context = context_id()` after `enter` (a nested cell does
not re-key itself). A **circuit compose** is a build too — a
circuit is a parameter-less pcell — so it enters the **placing** project's
context, never the circuit file's own; with no
build it uses the project at the composed file's root, and a compose resolves
against the build's **staged** cells as well as the store, so a
netlist read inside a cell build finds the instances it just realized. Nothing is
registered: a project's layer map is a `LayerMap` (or a
plain `LAYERS` mapping) in one of the modules of its package — read from the
modules the process imported, else the **nearest module of its flavor that
declares a `*LayerMap*` — a call, or upstream's class body** — found by
`gdsf-scan` (`_gdsf.declaration_module`)
and imported alone, so no filename is special and a package need not import its
own map — and its cells and cross-sections are its declarations in the store,
filtered by its package. What kind of port a profile makes is not a PDK map:
it is the cross-section's own `domain` (`gf.CrossSection(..., domain=)`,
`cross_section(..., domain=)`), so a project profile like QPDK's `cpw` declares
`optical` while the generic `cpw` is `electrical` (issue 434).
The generic PDK's `metal_routing`, `metal1`-`metal3`, `heater_metal`, `cpw`,
`gs` and `gsg` are electrical and its other profiles optical. Both
`gf.CrossSection(...)` and `cross_section(...)` derive `domain` from
`port_type`, `port_types`, or a primary `Section.port_types` when `domain=` is
omitted; if none is supplied, both default to `unspecified` and emit a warning
(passing `domain="unspecified"` explicitly is silent). The default bend of a route
(`get_default_bend`) reads the cross-section's domain: an electrical one takes
`wire_corner`.
`gf._context.context_id()` is the id of the stored
`Context` — a content hash of the process binding — handed to the store as
the **implicit argument** of every `lookup`/`stage`, so the artifact's
`content_key`/`call_key` carries it and a call in
one process is not served in another. `_context.declare_context` also writes
the process to each store the process builds in, as content-addressed entries
(the layer map, stack and views — the flavor's own declarations where it has
them — plus the generic constants, materials and routing strategies) and a
`Context` binding, so a host can render the tech from the store. The process is encoded once per process; a binding the store already
holds is not written again, and a new one is written with the next publish, in
the build's own transaction (no commit of its own). Until then it reads as held:
its layer map resolves names at once, and `Session.contexts`/`Session.process`
include it. A
value JSON cannot hold is **canonicalized** for the fingerprint — a callable by
`module.qualname`, a `set` as a sorted list, bytes as hex — so a process hashes
the same in every build (a plain `repr` of a material's function carried its
address, which made every build a new context).

A project with no layer map of its own (the repository's comparison workspace, a
script's directory) gets gdsf's generic PDK. gdsf's own layer map is the union of
the generic PDK's (`gf.gpdk.layer_map.LAYER`) and the component library's
(`gf.component_functions.layers.LAYERS`, which its 84 files resolve layers in).

#### A project's tech

A project declares its tech in Python too: `LAYER`,
`LAYER_STACK` and `LAYER_VIEWS` in one of its package's modules, found by the
same structural rule — the shallowest module declaring a call named for the kind
or a class whose base names it (`_gdsf.declaration_module`) — so no filename is
special. The map is the only
place a layer's **name** is defined; a view's colours and a stack level's height
**reference** it. The data model
is gdsfactory's:
`LayerStack.from_json`/`to_dict`/`to_json` and
`LayerViews.from_json`/`to_dict`/`to_json` read and write the interchange — a
`from_json` takes JSON text or a path — so a project may keep a
`layer_stack.json`/`layer_properties.json` without anything else changing, and
`to_yaml`/`from_yaml` speak KLayout's capitalised spelling of the same body. The
`LayerViews` **constructor** also takes a path (a `str` or `os.PathLike`) and
detects the format from it — YAML, JSON or KLayout `.lyp` — so gdsfactory 9's
`LayerViews(path)` works unchanged, with no `from_yaml`/`from_lyp` rewrite. The
canonical model is **`gdsf_types::tech`**, exposed through PyO3
(`gf._gdsf.LayerMap`/`LayerStack`/`LayerViews`/`LayerLevel`/`LogicalLayer`/
`DerivedLayer`/`HatchPattern`/`LineStyle`/`Material`); the `gf.technology`
modules re-export it.
`LayerMap` is a Python facade over that value: a metaclass turns upstream's
class body (`class LAYER(LayerMap): WG = (1, 0)`) into the Rust map it stands
for, named for the class and carrying the body's pairs in declaration order, so
both that spelling and `LAYER = LayerMap("intel", WG=(1, 0))` yield the same
value.

`technology/source.py` is the one place a value becomes Python: `literal`
renders a structure as the call that builds it (a field at its default left out,
a colour as its hex string, a small call on one line), and `write` rewrites the
binding that holds it — only the value, so the rest of the file is untouched —
adding the imports it needs after the module's last import, **in the module's own
terms** (a class it already imports under an alias is written under that alias)
and reporting the file, the binding, the source it replaced and the names that
declaration leaned on. A `LayerStack.from_json(_HERE / …)` becomes the literals it held, and that is
the loss the caller reports. `LayerMap`,
`LayerStack.to_source` and `LayerViews.to_source` render themselves through it,
and a host reads and writes its tech through it. A level renders every field
it holds — the typed fields, `z_to_bias` and `bias`, and the `extra` map
(`name`, `info`, …) — so the `LayerLevel(...)` it writes reads back to the same
`to_dict`, and a level that carries no `name` gains none. `binding_line` reports the
line a module binds a name at — an assignment or a class declaration — and
`origin_of` resolves the module a file re-exports a structure from, so a reader
is pointed at the declaration rather than at a shim. A class-form declaration is
a binding too: an edit replaces the whole class statement with the value form
and reports the class it replaced.

`gf.pdk.get_layer`/`get_layer_tuple` return a `(layer, datatype)` pair from a
name resolved in the build's context, a pair, or a bare int (`(int, 0)`;
gdsfactory's int is a klayout index gdsf does not have); `get_layer_info` returns
a `LayerInfo(layer, datatype, name)`, the stand-in for gdsfactory's
`kdb.LayerInfo`; `get_layer_name` is the reverse.
`gf.component_functions.layers.get_layer` is the same context resolution, so a
library cell draws the calling project's numbers rather than a frozen generic map.

`get_cross_section` takes a `CrossSectionSpec`: a name, a factory, a profile,
gdsfactory's dict spec `{"cross_section": "strip", "settings": {"width": 2}}` —
the name is required and the settings are nested, and `function` is **not** an
alias here, as gdsfactory's — or gdsf's own serialized reference
`{"kind": "cross_section", "definition": …, "params": {…}}`, the shape a cell
setting or a port records. A name resolves to the PDK's **own** factories first
— a project's declared ones, a view over the store, or the generic
PDK's `cross_sections` dict — then to gdsf's generic library, so `strip_cband` is
cspdk's profile and `strip` the library's. A profile replaces its `width` and
nothing else (`Only width can be replaced on a profile; use a factory for other
settings.`); anything else is
`get_cross_section expects a CrossSectionSpec`. `get_layer_stack`,
`get_layer_views`,
`get_material_index`, `get_constant` and `get_routing_strategies` read the
context's PDK view. `get_component`/`get_cell` still resolve through the store,
not the PDK (see [Resolving a factory by name](#resolving-a-factory-by-name-python)).
The generic layer map is gdsfactory's GPDK map
(`gf.gpdk.layer_map.LAYER`).

`gf.cross_section` carries the profile surface: `cross_section()` builds a
`CrossSection` from a width and `(layer, datatype)` bands (layer names resolve
through the PDK), `with_width`/`get_port_cross_section`/`section_cross_section`
re-derive one, and `xsection` is `gf.xsection`, the store-declaring decorator
(see [`@xsection`](#xsection-python)). The presets
(`strip`, `rib`, `slot`, `nitride`, `metal*`, `gs`/`gsg`, the heaters and the
p-n junctions) build on them; `Transition`/`TransitionAsymmetric` are the
cross-section transition models the `path.transition*` helpers return.

`gf.technology` holds the process kit's data model: a `LayerMap`, the layer
stack (`AbstractLayer`/`LogicalLayer`/`DerivedLayer`, `LayerLevel`,
`LayerStack`), layer views (`LayerView`, `LayerViews`, `HatchPattern`,
`LineStyle`), process steps (`ProcessStep` and its subclasses) and variations
(`NormalVariation`, `UniformVariation`, `AsymmetricVariation`), and a project's
material constants (`MaterialLibrary`, `LibraryMaterial`). gdsfactory's
pydantic models are re-modeled as dataclasses (gdsf does not depend on
pydantic). The layer boolean/sizing declarations are ported; the
KLayout-dependent parts (`.lyp`/`.lyt` reading, `KLayoutTechnology`, shape
extraction) and the PyYAML representers stay in review (the mirror's only
dependency is numpy).

`gf.technology.materials` is gdsf's own, with no gdsfactory counterpart. A `MaterialLibrary` is a name-keyed dict of `LibraryMaterial`
entries, each a real index `n` and extinction `k` at a `wavelength` (µm), a
`thermal_conductivity` (W/(m·K)), an optional static `dielectric_constant` and
electrical `conductivity` (S/m), `aliases` and a source `note`. A project binds
one, conventionally `MATERIALS` in its `tech.py`, to override or extend the
builtin material table; an entry replaces the builtin entry it names
outright. `get(name)` finds an entry by name or alias, case-insensitively;
`to_dict`/`from_dict` are the entry map and `to_json`/`from_json` the
`{"materials": {...}}` file form (an unknown field or a malformed entry is a
`ValueError`), and `source.write` renders it as the call that builds it.

### Sequence parameters (Python)

A `@gf.cell` parameter may be a **tuple** of scalars: a `(0.2, 0.3)` default
makes it a `sequence` parameter, passed to Rust as `ParamInput::Sequence` and
stored as `ParamValue::Sequence`. A call must pass a tuple; a
`list`, `set`, `dict`, numpy array or anything else is a `TypeError` (a
parameter must be hashable and comparable). Elements follow the same
canonicalization as scalar parameters (an `int` for a `float` element becomes
that `float`), and a sequence parameter is read-only in the UI.

### Unset (`None`) parameters (Python)

A `@gf.cell` parameter may default to `None`, meaning "derive it" (gdsfactory's
`bezier(start_angle=None, end_angle=None)`), and a call may pass `None`
explicitly. `None` reaches Rust as `ParamInput::None` and is stored as the
first-class `ParamValue::None`, accepted by every parameter type. The wrapper applies
defaults and records every bound argument, so omitting the argument and passing
`None` are the same call, with `None` recorded — and that call is **distinct**
from the same call at `0.0`. `_param_specs` sends a `has_default` flag beside
the value, so a `None` default (optional) is not read as a parameter with no
default (required); the body still receives `None`, since the wrapper only
records the value, it does not strip it. A **mapping** argument records as a
mapping (a `ParamValue::Map`, string keys) — not as the sequence
of its keys a dict would iterate to — while a `**kwargs` bag records as a
**sequence of its values**, so a cell is never keyed by the caller's keyword
names.

An instance's **ports are per parameter set**: the circuit editor resolves them
with `contract(definition, instance.params)` and the store answers from the
realized cell, so nothing caches a definition's port count. An array is one
placement whose interface has one port per element, named by the element.
A port promoted off an **array reference** (`array()`, `pad_array`) is named by
its element (`o1_1_1`): `Port.moved` keeps the reference it came from, and
`add_port(port=)` records the interface link under that name, so the netlist
keeps one entry per element rather than one per repeated child port. The
exported netlist writes gdsfactory's spelling of that element
(`{instance}<{column}.{row}>,{port}`), and the reader turns it back.
A `.pic.yml` terminal's port part may be an **inclusive, directional range** —
`o1-3` is `o1, o2, o3`, `o3-1` is `o3, o2, o1` — which resolves into a bundle of
pairs, each with its own route key named by its two ports.

### Routing (Python)

`@gf.materializer` declares a **routing materializer**: the decorated function **is**
the implementation, shaped `(c, spines, **config)`, and its parameters with
defaults are the config. **Calling it runs
the body** into the component and is the **checked** face: every spine placed,
or `UnplacedError`. `.place(component, spines, **config)` is the **partial**
face, returning the leftover work-list so it composes; `.place_all(...)` is the
checked one. `.configure(**config)` is the factory/staging face — it stages the
config at those parameters and returns a `ConfiguredMaterializer` (`.config()`,
`.reference`, `.revision`, and the same `.place`/`.place_all`), without running
the body. The spine passes (`chain`, `place`/`place_all`, the
bend/S-bend/taper/straight/crossing passes, and the polygon `extrude`/taper)
live in `gf._materializers`, so a project's materializer calls them;
`gf.Polygons` and `gf.BendsAndStraights` no longer exist; a pass returns
its leftover work-list, and `place` and `chain` both read a `None` return as
no leftovers. A pass declines geometry it cannot place — a span that is not
straight, a corner whose legs are too short for the bend — by returning it as
a leftover instead of raising; only the checked `place_all` reports what no
pass could place. A placement pass **never mirrors** the cells it places:
handedness is carried by the cell the pass asks for, not by a transform — the
bend pass takes the signed turn (a right turn gets the bend built for it,
`bend_euler(angle=-90)`), the S-bend pass the signed offset, and the crossing
pass a centred, mirror-symmetric cell — so an asymmetric profile's off-core
bands stay on one side. A **spine** is `gf.Spine(points, start, end)`: an
`(N, 2)` polyline in microns and the two **ports** it joins, and nothing else —
a placed cell's port, an interface port, or a free `gf.Port` (`port.is_free`, a
port no cell owns: a junction, a cut a pass makes without placing a cell, or an
end whose profile is all that is known). A span's profile is
`spine.start.cross_section`; a cross-section given as an end is shorthand for a
free `gf.Port` at that endpoint facing along the end leg, and a one-point
polyline is a spine of no length. Construction raises `ValueError` when an
end's centre is more than 2 nm from its endpoint; it does not check direction.
`spine.uniform` is whether the two ends' cross-sections are equal,
`spine.length` the polyline's length. A pass's leftovers end at the ports of
the cells it placed (the bend pass hands on the pieces between one boundary
port and the next, keeping collinear vertices); a cut without a cell is one
free `gf.Port` both pieces share (a bare `gf.Port` preserves exact off-grid
coordinates and encodes anonymous profiles inline as
`gdsf.builtin.cross_section`). A pass records the joins it makes with
`gf._materializers.link(c, a, b)`: a placed cell's entry port to its span's
start and its exit port to the span's end, a polygon sweep's two ends to each
other, and a piece of zero length's two ends directly. Two owned ports are
recorded at once (`Component.record_route_connect`); a link through a free
`gf.Port` waits until it reaches an owned port on both sides and then joins
those two. The S-bend pass accepts a cell whose ports carry either of
the spine's two profiles, leaving a profile change on either side to a later
pass. The built-in bends-and-straights materializer links its chain in spine
order. The route driver runs the materializer's `.place` (the same canonical
config a direct call binds) over the route's spines, then requires it
complete. Points and `radius` are
microns, and every length and position a materializer computes is snapped to
the grid with `snap`, so floating-point noise never becomes a different cache
key; the stored config holds the radius in database units and
`Session.materializers()` returns it in microns. `gf.materialize_routes(routes)` is the batch entry point: it imports the
modules the specs name, then materializes every route inside one
`gf.build()` and stores each content-addressed, returning, per route, the
`(cell, (x, y, angle, mirror))` placements of the cells it places. When a
declared materializer also draws shapes on the route itself (an electrical
materializer that sweeps metal polygons rather than placing cells), those
shapes are stored as one content-addressed cell, published with the build and
placed first at the origin, so the route never comes back empty; a built-in
`polygons` kind returns no placements, since the composer sweeps its spine
itself. The route driver runs a route's materializer checked. `gf.route_spine(from_, to, waypoints=(), *, free=None, from_direction=None, to_direction=None)`
delegates spine construction to the same Rust endpoint helper used by the
editor and SDK, converting public micron coordinates to/from integer dbu.
A three-item endpoint tuple may use `None` for a standalone unconstrained
endpoint. Stored junctions supply cardinal `from_direction` / `to_direction`
strings, preserving their reserved approach even with free interiors. `free=True` preserves literal diagonals, including edges
without interior waypoints; `free=False` repairs Manhattan endpoint legs.
Omitting `free` retains the public helper's waypoint heuristic. Graph exports
always supply the stored flag and junction access reservations. The materializer still lives in the Python draft;
shared spine geometry lives in Rust.
`gf.route(component, spines, materializer=None)` materializes
a `gf.Spine` or a list of them, running the materializer **once** over all of
them, checked (`UnplacedError` otherwise), so a pass that reads across spines
(`place_crossings`) sees every route. `materializer` is `None` (the built-in
sweep of each spine's own profile, which links its two ends), a serializable
config dict, a configured or declared materializer (run through its `.place`),
or any `(c, spines) -> leftovers` callable such as a `chain` of passes; anything
else, or a `spines` argument that is not spines, is a `TypeError`. A spine of no
length is not materialized: its two ends are linked. When the materializer
records no links at all (one that calls `gf.extrude` or `add_ref` itself), the
driver records each route from geometry instead: coincident ports among the
placed cells and the spine's ends, each spine taking the placed cells whose
ports lie on it (within 0.01 µm). A spine is planned separately, e.g.
`gf.Spine(gf.route_spine(p1, p2, waypoints), p1, p2)`. It returns `component`.
`gf.routing` is a
submodule of separate files, under gdsfactory's names: `_trans`,
`_smart` (internal helpers), `route_manhattan`, `route_single`, `route_bundle`,
`route_loopback`, `route_quad`, `route_ports_to_side`, `fanout2x2`,
`route_fiber_array`, `add_fiber_array`, `add_fiber_single` — each mirroring
gdsfactory's router of that name, and each implemented one carrying
`@gf._migration.mirrors`. It
carries gdsfactory's routers as convenience calls
over a spine and a materializer. `route_manhattan(port1, port2, radius,
start_straight=0, end_straight=0)` is kfactory's `place_manhattan` backbone in
microns; `route_single(component, port1, port2, bend=…, straight=…,
cross_section=…, radius=…, start_straight_length=…, end_straight_length=…,
waypoints=…, steps=…, auto_taper=True)` derives that backbone and materializes
it as a port-ended `gf.Spine` through `gf.route`, and returns that spine as a
`Route`. `steps` (dicts of `x`, `y`, `dx`, `dy`, exclusive with `waypoints`)
are lowered to the polyline's interior, as `route_bundle`'s are. With
`auto_taper` and a `cross_section`, a port whose width differs from the route's
takes a taper (`add_auto_tapers`) once the route's bend checks pass, and the
route runs from the taper's far port (an end of caller `waypoints` on that port
moves with it); `route_bundle`, `route_astar` and `route_fiber_array`, which
plan their own spines, call it with `auto_taper=False`. The `Route` is a
`gf.Spine` subclass carrying the placed `instances`, `n_bend90`, and
gdsfactory's `backbone`/`start_port`/`end_port` names for `points`/`start`/`end`.
Its `length` is the spine's, in microns; `route_length` is the length
gdsfactory's route reports (kfactory's area/width length in database units for
a manhattan route, microns for `route_dubins` and `route_bundle_all_angle`).
Every router that places routes — `route_single_electrical`, `route_bundle`,
`route_bundle_electrical`, `route_astar`, `route_dubins`,
`route_bundle_all_angle`, `route_ports_to_side`/`_x`/`_y` and `route_south` —
returns its routes as `Route`s (an end the polyline does not reach — caller
waypoints that stop short of a port — becomes a
virtual port with the port's profile, so the route is not recorded as joining
it; a
`None`/name `bend`/`straight` resolves to the project's `bend_euler`/`straight`, and
`waypoints` is the polyline itself, as gdsfactory's is); `bend` also accepts a
2-tuple `(left_bend, right_bend)` of specs or built components (inferred
`radius` falls back to a built bend's `settings["radius"]` before
`cross_section.radius`), and for an asymmetric cross-section with a single bend
factory accepting `angle` a right-turn bend with `angle=-90` is derived
automatically so off-center conductors stay continuous without mirroring; a `bend` that accepts
`with_arc_floorplan` is pinned to `True`, so a route's `radius` is the
**floorplan radius** its bend occupies and the spine router reserves the same
circular footprint; before placing anything, `route_single` — and so `route_bundle`, which
materializes each pair through it — checks the route's `radius` against its
cross-section's `radius_min` and raises gdsfactory's `ValueError` when it is
smaller, unless the bend is bound with `allow_min_radius_violation=True` or
declares no radius (a `wire_corner`, `radius=None`). The check runs in the router, not only in the bend's body, because a
cached bend returns without running its body; the sample bend the router builds to check its port type is built at the
route's `radius`, so it is the bend the route places;
`route_single_electrical`, `route_bundle`, `route_bundle_electrical` and
`route_loopback` are the same over their own backbones; the electrical and
fiber-array routers use kfactory's bbox-aware `route_smart` (`route_smart` in
`_smart.py`) so a bundle leaves and enters its ports' boxes as gdsfactory's
does, while the optical `route_single` uses `place_manhattan`. A `.pic.yml`
bundle resolves its `routing_strategy` through the caller's
`routing_strategies` map first, then the PDK's routing strategies, then
`gf.routing`, and when the bundle names no `cross_section` the
staging ports take the endpoint ports' profile, as gdsfactory routes with
theirs. `route_bundle`'s
and `route_bundle_electrical`'s defaults are gdsfactory's `route_bundle` ones —
`separation=3.0`, `sort_ports=False` — not `get_min_spacing`'s
(`separation=5.0`, `sort_ports=True`); the bundle's lane pitch is what makes its
straight lengths match, so a `.pic.yml` bundle that names no `separation` gets
gdsfactory's geometry. `route_bundle(config=…)` plans every spine first, then
materializes the whole bundle through one `gf.route` call over its port-ended
spines (collinear interior points dropped, as `route_single` does), so the
materializer receives the bundle as one work-list; each returned route's
`instances` are the cells whose ports lie on its own spine. Without `config`
each pair goes through `route_single`. A
`cross_section`, or a `layer`/`width`, gives the metal polygon (a `width` or
`route_width` given with a `cross_section` overrides its width, as gdsfactory's
`get_cross_section(cross_section, width=route_width)`), and a route adds
no ports; `route_quad` is a
quadrilateral polygon (gdsfactory's `manhattan_target_step` changes nothing
there, so it is removed and warned about); `route_south` auto-tapers its ports
to `cross_section` by default, as gdsfactory's, and the tapered ends keep the
original ports' names; when `select_ports` is omitted it picks `optical` and
`unspecified` ports (consistent with `auto_rename_ports`), so components with
anonymous-profile ports such as `nxn` route without an explicit selector; `fanout2x2` places four `bend_s` S-bends; and
`route_ports_to_side` fans every port to one side in gdsfactory's order, each a
`route_bundle` pair, and returns those `Route`s plus an `(N, 3)` NumPy `float64`
array of new `(x, y, angle)` port anchors; it and `route_ports_to_x`/`_y`
forward `waypoints`, `steps`, `start_angles`, `end_angles`, `layer_label`,
`show_waypoints` and `layer_marker` to each port's `route_bundle` call, as
gdsfactory forwards its `**kwargs`, so `steps` start from each port's own
centre; `route_fiber_array`/`add_fiber_array` place a south row of
grating couplers and route the optical ports to them through one sorted
`route_bundle` call (with an optional loopback), as gdsfactory's
`routing/route_fiber_array.py` does: `force_manhattan` shifts a grating row
that sits closer to a port than a bend pair fits, `route_width` routes in the
cross-section at that width, bends included (gdsfactory keeps its bends at the
port width), auto-tapered at the ports, a `grating_indices`
that does not fill a line raises `ValueError`, and `waypoints`, `steps`,
`start_angles`, `end_angles`, `layer_label`, `show_waypoints` and
`layer_marker` go to the `route_bundle` call; `add_fiber_single` places a
grating coupler at each side (with loopback), as gdsfactory's does; and
`add_fiber_array`/`add_fiber_single` take every other `route_fiber_array`
argument explicitly and forward it (to both passes for `add_fiber_single`), as
gdsfactory forwards its `**kwargs`, and raise `ValueError` when the selected
ports are empty.
`add_pads_bot`/`add_pads_top` place a pad row and route to it through
`route_fiber_array`; a pad that exposes a **pin** instead of a `pad_port_name`
port routes through the pin's port facing the component and the one facing the
fiber. They take every `route_fiber_array` argument they
forward explicitly, as gdsfactory forwards its `**kwargs` (`start_angles`,
`end_angles`, `layer_label`, `show_waypoints` and `layer_marker` included);
`allow_width_mismatch` stays in their signature for gdsfactory's positional
order but is refused as `route_fiber_array` refuses it, and is not forwarded.
`add_electrical_pads_top_dc` routes the selected ports, turned to face 90, to a
`pad_array` above the component through one `route_bundle_electrical` call,
and takes every argument of that call explicitly (`route_width`,
`separation`, `sort_ports`, the straight lengths, `auto_taper`/`taper`,
`bboxes`, `waypoints`, `steps`, the angles, `layer_label`, `show_waypoints`
and `layer_marker`), as gdsfactory forwards its `**kwargs`.
None places
geometry itself except `fanout2x2` and the fiber arrays (placements, not routes).
`route_bundle` with `waypoints` and more than one pair gives each pair its own
lane parallel to the waypoint corridor, centred on it at a pitch of the port
width plus `separation`; as kfactory, the start ports fan in to the lanes as
one sorted `route_smart` bundle, arriving along the first leg at its first
corner, and the end ports fan out from them as another, leaving along the last
leg from its last corner, so neither fan crosses itself; with `sort_ports` the
end ports take the lanes in their own sorted order (re-matching the pairs, as
`route_smart` does), without it each follows its pair's start port; the routes
come back in the start ports' order (a single pair follows the waypoints
literally; a port or `(x, y, angle)` end whose leg to its nearest waypoint
would run diagonally joins it through `route_manhattan` instead, arriving
along the waypoints' first leg and leaving along their last, so the join has
room for its bends and never doubles back; a lone waypoint is crossed along the
axis of its larger offset from the start port). Waypoints that double back on
themselves raise `ValueError` rather than being dropped as collinear. An `(x, y, angle)` end works with
`waypoints` and `steps` like a port. `route_bundle_electrical` takes the same corridor (its lane
pitch is the wire width plus `separation`) and forwards `bboxes` to
`route_smart` like `route_bundle`; both accept a bbox as a `Bounds`,
`((x0, y0), (x1, y1))` or `(x0, y0, x1, y1)` in µm. Both lower gdsfactory's
`steps` (dicts of `x`, `y`, `dx`, `dy`, starting from the first start port's
centre; a single step widens to two corners, as gdsfactory's) to `waypoints`,
refusing both at once; `start_angles`/`end_angles` (one angle, or one per
port) replace the ports' exit directions in the plan; `layer_label` labels
each route with its length in µm to three decimals, as gdsfactory's text,
at the centre of its first placed instance (an electrical route places none,
so its label sits at the route's start, where gdsfactory's sits on its
first wire segment); and `layer_marker` places a 10 µm
square at each waypoint once the routes are placed. `show_waypoints` needs
an explicit `layer_marker`, since there is no global marker layer. `route_bundle_all_angle` re-models kfactory's all-angle bundle: with
a `backbone`, the routes run in lanes offset from it at a pitch of the port width
plus `separation` (a float or one value per gap), the first lane leftmost, each
port joined to its lane end with one bend where the rays cross ahead of both and
two otherwise; with no backbone, it derives one when all start ports share an
orientation and all end ports share one (a corner where the two directions cross
ahead of both bundles, or a straight trunk when they face each other), and falls
back to joining each pair on its own when no trunk fits. Every route reaches its
port travelling along the port's axis, and the cells are placed exactly off-grid
with `bend_ports`/`straight_ports` honoured. `route_bundle_sbend` defaults
`enforce_port_ordering=False` (gdsfactory's is True), so with `sort_ports` both
lists sort along the axis across the ports and the S-bends pair in order without
crossing, whatever order the ports arrive in. The built-in
`gdsf.builtin.polygons` sweeps the route's own profile along the points with
`extrude`; the SDK fallback `gdsf.builtin.bends_and_straights` decomposes an
axis-aligned polyline into straight runs and quarter-turn bends (taking an
optional `bend_right` — or deriving `angle=-90` for an asymmetric cross-section
when `bend` accepts `angle` — so left and right turns place handed bends
without mirroring, carrying the start port's mirror on an asymmetric route, and
mirroring a single bend on a right turn otherwise), placing the named pcells by
qualified name. Both are deterministic
and append to the component they are given, like `extrude`. A route whose two
ends name different cross-sections carries a `transition`: the SDK fallback
places it at the **midpoint of a straight spine** (a straight run on each side)
and refuses a profile change on a cornered spine; a declared materializer (the
demo's `smooth`, say) may handle a cornered one. `@gf.materializer` **declares** a materializer factory (kind
`materializer`) under the qualified name, with the same parameter machinery as
`@gf.xsection`: the decorated function is a `(c, spines, **config)`
implementation (the function **is** the implementation);
it may take arguments (`radius`, `bend`,
`straight`, `cross_section`, …) and a call is a **realization** staged per
`(name, params, code_hash, context)` and carrying `reference`/`revision`. The
decorator itself stages **nothing**; a
realization is created by a call, so the project's routing options are its own
data, a host that runs no Python routes from the declaration and realizes
on demand, and the scanner finds the declaration.
The scan carries `domain` and `handles_junctions` as declaration metadata
(`gdsf-scan::MaterializerDef::{domain, handles_junctions}`), as written, so
selection needs no realization. A materializer that declares a `domain`
(`"optical"`/`"electrical"`) is offered only for a net whose port domain
matches it; one that declares none applies to every net, and a net whose
domain is unspecified is offered every materializer. `applies_to` is
**retired**: passing it to the decorator is a `TypeError`. A
declared `handles_junctions` overrides the realized materializer's own
capability, and both cross into every realization's `Materializer`.
`Session.materializers()` reads the default realizations. `gdsf
materialize-routes <root> <store> <routes-json>` (see *Command line*) materializes
a batch of routes into content-addressed stored cells and prints each route's
placements as JSON — a host's component-route path.

### Netlist and GDS import (Python)

`gdsfactory.get_netlist.get_netlist(cell, *,
on_dangling_port="warn", instance_namer=None, component_namer=None,
serialization_max_digits=3, component_names="fqn")` returns the recorded
circuit's netlist (the `.pic.yml` projection) shaped as gdsfactory's. The
nets are the connects recorded at build; gdsfactory's `port_matcher` is
dropped with a `GdsfDivergenceWarning`, since there is no positional port
matching to customize. `on_multi_connect` is dropped the same way: a port joined
to several others is a legitimate shared net (electrical nets join many ports),
and shorts are LVS's to catch. Over those nets:

- an instance port in no net and not among the exported `ports` is dangling,
  reported as `Unconnected ports: [...]`. A pair that only abuts without a
  connect is dangling, where gdsfactory matches it into a net;
- `"error"` raises `ValueError`, `"warn"` issues a `UserWarning`, `"ignore"`
  does nothing.

`instance_namer` (for example `SmartNamer(function_namer)` or `CountedNamer`,
named as gdsfactory's: `straight`, `straight2`, ...) renames the instances in
`instances`, `placements`, `connections`, `nets` and `ports`; `None` keeps
gdsf's names. `component_namer` (for example `function_namer`, the leaf)
renames each instance's `component`; `None` keeps the fully qualified name
(a leaf is lossy). Both `None` defaults are deliberate
divergences (see the *Netlists keep gdsf's names and exact floats* divergence
page). `component_names` (`"fqn"` or `"leaf"`) is gdsf's own switch for the same
field. The result always has `nets`, and is passed through `clean_value_json`
with `serialization_max_digits`, so whole floats are integers. The default,
`None`, rounds no digits and only cleans float noise: each float keeps 12
significant digits (`serialization.NOISE_SIGNIFICANT_DIGITS`), so
`0.30000000000000004` is `0.3` and `1.23456` stays `1.23456`. An integer
rounds to that many decimals, as gdsfactory's (whose default is 3). The
`serialization` helpers (`clean_value_json`, `clean_dict`,
`clean_value_partial`, `complex_encoder`) keep gdsfactory's default of 3 and
take `None` with the same meaning.

`get_netlist_recursive(cell, *, ..., netlist_namer=None, ...)` takes the same
keywords plus `netlist_namer`, which keys each cell's netlist (`None`: the
cell's gdsf name); only cells with instances are reported and each is shaped
as `get_netlist`'s. `Component.get_netlist(recursive=False, *,
component_names="fqn", **kwargs)` routes to these two; `recursive=True` with a
`component_names` other than `"fqn"` is a `ValueError`.

`gdsfactory.read.import_gds(gdspath, cellname=None, post_process=None,
rename_duplicated_cells=False, skip_new_cells=False)` reads one cell. Without
`cellname`, a file with more than one top cell (a cell no other cell
references) raises gdsfactory's `GDS file has multiple top cells` `ValueError`.
`import_gds_multiple_top_cells(gdspath, cellnames=None, post_process=None,
...)` returns `{name: Component}` for the top cells only; a requested name that
is not a top cell raises gdsfactory's `Unknown cellnames requested` `ValueError`.
Both run each `post_process` callable on every returned component.
`rename_duplicated_cells` and `skip_new_cells` select KLayout's conflict
resolution against cells already in the target layout; gdsf reads each file on
its own, so they are dropped with a `GdsfDivergenceWarning`.

### Layout utilities (Python)

`gf.grid(components, spacing, shape, align_x, align_y, rotation, mirror,
flex)` places as kfactory's `grid`/`flexgrid` that gdsfactory 9.51 calls: each
child is rotated and mirrored, then aligned (`origin`, `xmin`, `x`, `xmax`,
`ymin`, `y`, `ymax`) in a cell of the widest/tallest child, or, with `flex`,
of its own column's width and row's height. A `shape` too small for the
children raises gdsfactory's `ValueError`. `grid_with_text` adds one
`text(label)` per `(text_offsets, text_anchors)` pair per child, its anchor on
the child's bounding box; `labels` must match the children in number.

`gf.pack` labels each child with `text(f"{text_prefix}{n}")` the same way, and
`csvpath` keeps a `name,x,y,w,h` row per placed child (gdsfactory's units)
whose saved rows override the packer's slot. A child larger than `max_size`
raises `ValueError`. gdsf does not write `info['text_label']`, as a child is an
immutable store cell.

`gdsfactory.gpdk.simulation_settings.si`, `sio2` and `sin(wav, wavelengths,
refractive_index)` interpolate the index over the given table (the gpdk table
by default) and raise gdsfactory's `ValueError` outside its range.

`add_settings_label(component, reference, with_yaml_format=False)` writes the
reference cell's settings as `settings={json}`, or as YAML with
`with_yaml_format`, at the reference's centre. `add_electrical_pins` picks the
pin and label layers from the maps keyed by port layer when given, else the
defaults; `pin_type` is dropped with a `GdsfDivergenceWarning`, as the stored
pin record is `(name, ports)` and nothing reads a DC/RF tag.

`remove_shapes_near_exclusion(component, target_layer, exclusion_layer,
margin, remove_entire_shapes=True, flatten=True)` returns a copy with the
target-layer shapes near the exclusion layer removed. The halo is the
exclusion polygons (from the flattened hierarchy) grown by `margin`. With
`remove_entire_shapes` the merged target shapes that overlap the halo are
dropped whole; otherwise the halo is cut out of them. Without `flatten`, the
shapes of child cells are kept. `get_polygons` drops `smooth` with a
`GdsfDivergenceWarning`: there is no smoothing primitive.

`gf.path.extrude` and `extrude_transition` drop `all_angle`: there is one
`Component` type, which holds all-angle geometry. `extrude` drops
`register_cross_section`, which gdsfactory 9.51 does not read either.

`from_yaml` and `cell_from_yaml` give each composed instance its netlist name
and then call `label_instance_function(component=, instance_name=,
reference=)` for each; `None` is `add_instance_label`, which writes the name at
the reference's centre on `LABEL_INSTANCE` ((1, 0) when the active PDK has no
such layer), and a callable that draws nothing disables the labels. A
`.pic.yml` connection's array indices (`src_ia`/`src_ib`/`dst_ia`/`dst_ib` of
`make_connection`) pick the element ports `ports[name, ia, ib]`, so the
connection moves the source array or instance until that element meets the
destination.

`add_ports_from_markers_center`, `add_ports_from_markers_inside` (`center` with
`inside=True`) and `add_ports_from_boxes` run gdsfactory 9.51's algorithm on
the pin-layer markers of the flattened hierarchy. A marker flush (within
`tol`) with exactly one component boundary faces out of it; otherwise a
rectangle faces out of its long side (its short side with
`ports_on_short_side`) on the side of `(xcenter, ycenter)` it sits on (the
component centre when either is unset or 0), and a square takes the first
flush boundary (east, west, north, south), else east or west by its right
edge. The port sits at the marker's centre, or with `inside` on its outer edge
(`add_ports_from_boxes`' `use_opposite_side`: its inner edge). The width is the
facing side less `pin_extra_width`, snapped to 2 nm; the center readers
subtract `pin_extra_width` twice, as 9.51 does. `min_pin_area_um2`,
`max_pin_area_um2` and `skip_square_ports` drop markers (printing the
min-area and square skips with `debug`). Ports are named
`<port_name_prefix><n>` (`o` for optical, `e` otherwise, an empty prefix
included), numbered over every marker, de-duplicated by position, added
clockwise with `port_type`, and a name already present, or an
existing port at the same position and orientation, raises gdsfactory's
`ValueError`. `auto_rename_ports` then renames every port of the component
clockwise, as `auto_rename_ports` names them; `add_ports_from_boxes` renames
them even when no marker is found, and the center readers warn and return
when the pin layer is empty. `add_ports_from_boxes` reads every axis-aligned
rectangle on the pin layer, as gdsf has no separate box shape.

`auto_detect_port_layer` keeps the port layer when one of its merged polygon
edges passes within 1 nm of the port; otherwise it takes, among the other
layers (not the pin layer) with an edge there of the port's width (within
0.1 µm), the one whose polygon at the port is smallest, ties going to the
first in the active PDK's layer order.

`add_ports_from_markers_square` adds a port at the centre of each square pin
marker whose area lies strictly between `min_pin_area_um2` and
`max_pin_area_um2`, facing `orientation`, named from `port_names` or
`<prefix><n>` over every marker, with the side less `pin_extra_width` twice
(snapped to 2 nm) as its width. `port_type` picks the prefix and the port is
optical. gdsfactory 9.51's own function raises `AttributeError` before adding
a port; gdsf runs the body its code describes.

### Models and native analysis

The open package records `@gf.model`, `models()` and `_model.lookup()` metadata.
Bare declarations default to the `circulox` engine identifier. Numerical
execution of a model is not part of this package: a separate runtime reads the
registry. No Python numerical engine is installed.

### Command line

This package ships no `gdsf` console script and no Typer app;
the command line is a separate distribution. The operations a script needs are
the Python functions below.

### SDK operations

Four operations a caller can run without the command line are plain Python
functions, so a core-only SDK user scripts them, and a command line wraps the
same calls:

- `realize(root, store, definition, params)` — put `root` on `sys.path`,
  refresh the project, open the store and call the factory named by
  `module.qualname` with `params` inside one `gf.build()`, so the whole
  realize is one write. Returns the cell name for a `@cell`, a cross-section
  factory's qualified name, or a materializer's definition. Raises
  `ValueError` when `definition` has no module path and `AttributeError` when
  the module lacks the attribute.
- `cleanup(store, keep=None)` — `open_store` then `Session.cleanup`, returning
  `(artifacts, cells, revisions)`; raises `RuntimeError` while a build holds
  the store's lock.
- `compact(store, destination)` — validate both paths, `open_store`,
  `Session.compact_to`, and return `(store KiB, destination KiB)`. Raises
  `ValueError` when the source is not a store, the destination exists, or the
  copy would land inside the store.
- `materialize_routes(routes)` (below) — the batch route materializer.

### Display

`gf.show(component, *, target="gdsf", layer_stack=None, wait=False,
connectivity=None, lyrdb=None, l2n=None, technology=None, keep_position=True,
set_technology=True, file_format="gds")` and `Component.show(...)` (the same
keywords) show a component. `target`
selects where: `"gdsf"` (default) shows a **store-backed** component in a running
host application on the same store when one answers on the published channel, and otherwise
launches a standalone viewer binary (`$GDSF_VIEWER`, or `gdsf-viewer` beside
the package or on `PATH`) on a temporary layout; `"klayout"`
delegates to `gf.klayout_sync(keep_position=..., lyrdb=..., l2n=...,
technology=..., file_format=...)`, passing `technology` only when
`set_technology`; `"matplotlib"` renders the
headless PNG and shows it in a matplotlib window, importing matplotlib lazily
(it is never a gdsf dependency). `lyrdb`, `l2n`, `technology` and a
non-default `file_format` apply to the `"klayout"` target only; another target
ignores them with a `GdsfDivergenceWarning`. gdsfactory's `markers`,
`save_options`, `library_save_options` and `use_libraries` are KLayout objects
and KCLayout libraries gdsf does not have, and are dropped with a
`GdsfDivergenceWarning`.

`gf.klayout_sync(component, *, keep_position=True, lyrdb=None, l2n=None,
technology=None, file_format="gds")` writes a component to
`gdsf-klive-<pid>.<file_format>` in the temporary directory (a path is sent as
is) and sends gdsfactory's Klive message, one JSON line, to `127.0.0.1:8082`: `gds` and
`keep_position`, plus `lyrdb` and `l2n` as absolute paths of existing files (a
missing file is `ValueError("<path> is not a File")`) and `technology` when
given. `file_format` is `"gds"` or `"oas"`; the `"gds"` default is a
deliberate divergence (gdsf's GDS writer is its reference stream), where
gdsfactory's default is `"oas"`.
It returns the layout path. The Rust side is `gdsf_sdk::klayout_sync::
klayout_sync_with(path, keep_position, extra)`, which merges a JSON object of
extra keys into the message; the extension's `klayout_sync(path,
keep_position, extra=None)` takes that object as a JSON string. A `.gds` path and a hand-built, unstored
component always take the standalone viewer. A component is stored when the
store it was realized into (its `store_path`) holds its key, so a `gf.c.*`
component in a project, realized into the `gdsfactory` library's store while
the current store is the project's, still reaches the running host.

`gf.plot(component, ...)` and `Component.plot()` render in-process with
`gdsf-render`. With `show=False` (or
`out=`), they return the PNG as `bytes`; otherwise they return a rich `_Png`
carrying `_repr_png_`/`_repr_html_`, so a notebook cell ending in `c.plot()`
shows the picture through the ordinary rich-output protocol, and a plain REPL
prints `<PNG widthxheight>`. There is no eager `IPython.display` call. The rich
`_Png`'s bundle (`_repr_mimebundle_`) also carries
`application/vnd.gdsf.layout+json`: the drawn layout's GDS bytes (base64) and
the render options, which the gdsf notebook pane draws with a layer selector; a
layout over 4 MiB rides as the picture only, and other front ends ignore the
type. A `Component` is its own picture: its `_repr_mimebundle_` is the bundle
`plot(component)` gives, so a notebook cell ending in a bare `c` shows the
layout, and a render that fails falls back to the plain `repr`. The layout is drawn flat: `plot` takes `layer_views` and a
`layer_stack` (defaulting to the active PDK's), which sets only the
`mesh_order` draw priority and rides in the render options, but no `three_d`; the extruded 3D view is not part of this package.

`gdsfactory.difftest` adds `classify(ref_file, run_file)` (the sliver-tolerant
`identical`/`diverged`/`different` verdict) and `xor_metrics(a, b)`, a dict of
the XOR, union and intersection areas (µm²), the IOU, the XOR polygon count and
a per-layer breakdown, from `gdsf-sdk`'s `compare::xor_metrics` through
`_gdsf.component_xor_metrics`.

`gdsfactory.difftest.xor(old, new)` returns `xor_empty` when the two have the
same flattened geometry and the `{test_name}_difftest` comparison cell
otherwise. With `ignore_cell_name_differences=False` it also compares the names
of every cell in both hierarchies, so a renamed cell gives the comparison cell
even when the geometry matches; `None` means `True`, gdsfactory's default.
`ignore_sliver_differences`, `ignore_label_differences` and `sliver_tolerance`
are accepted and do not change the result, as in gdsfactory, where they feed only
its printed verdict; a negative `sliver_tolerance` raises `ValueError`.

`gdsfactory.difftest.diff(ref_file, run_file, ...)` is truthy when the files are
not equivalent by gdsfactory's rules: a non-sliver XOR, a layer only one file
has, a sliver unless `ignore_sliver_differences`, a label only one file has
unless `ignore_label_differences`, and a cell name only one file has when
`ignore_cell_name_differences=False` (the names are the GDS structure names).
A sliver is an XOR region that vanishes when shrunk by `sliver_tolerance`
database units. `None` for an `ignore_*` flag is gdsfactory's default: slivers
and labels count, cell names do not. `difftest(component, test_name, dirpath,
...)` writes the run as `get_name_short(clean_name(test_name))` (without a
name, `<function_name>_<name>`, or `None_<name>` for a component with no
factory); a missing reference is created from the run and fails with
`AssertionError`; a byte-identical run passes; otherwise `diff` decides, with
`ignore_sliver_differences` and `sliver_tolerance` passed on. `show` opens no
viewer.

A host publishes its loopback port, with its pid, as `app.json` (mode
`0600`) in the project's `.gdsf` store directory, native only; a `"gdsf"` show
reads it from the store the SDK has open and falls back when the file is
missing, stale or unreachable. Before `open_store` the SDK's store is the
**project's own `.gdsf`** — the nearest `pyproject.toml` at or above the current
directory — so a script run inside a project reaches a host on that project
without opening the store explicitly; outside any project it is a temporary
store, which no host is looking at. A component reaches the host by its store
cell name (`<factory>$<key>`); a hand-built or unstored component and a `.gds`
path cannot be named in the store and take the standalone viewer.

## Type stubs

The extension ships a PEP 561 type stub, `python/gdsfactory/_gdsf.pyi`, generated
from the Rust signatures, and a `python/gdsfactory/py.typed` marker. Both are
copied into every wheel next to `_gdsf.abi3.so` (native and Pyodide), so
`Component`, `Instance`, `CrossSection`, `Port`, `Ports`, `Session`,
`Info`, `Settings` and the free functions are typed in an editor or under a
type checker.

The stub is produced by maturin's PyO3 introspection: `maturin generate-stubs`
reads the `.pyo3i0` section that `pyo3/experimental-inspect` (the crate's
`stubs` feature) emits, and writes `python/gdsfactory/_gdsf.pyi`. It is **committed**;
the code and the stub change together. Because PyO3's introspection cannot see
through the `numpy` crate's array types, `scripts/pyi-numpy-types.py` restores
those annotations (`numpy.typing.ArrayLike`, `NDArray`) after generation.

From the repository root:

```sh
# regenerate python/gdsfactory/_gdsf.pyi from the Rust code
uv run maturin generate-stubs --out python --features stubs
uv run python scripts/pyi-numpy-types.py
# a stale stub then shows up as a diff
git diff --exit-code -- python/gdsfactory/_gdsf.pyi
```

A few signatures carry `_typeshed.Incomplete`: the recursive parameter-value
union, the kind-tagged definition reference, and values written by hand-written
`FromPyObject`/`IntoPyObject`. The NumPy array arguments and returns are also
`Incomplete` as generated, and `scripts/pyi-numpy-types.py` rewrites them to
`numpy.typing` types. A layer is typed `tuple[int, int]`.

## Running

The Python side is managed by **uv**, which builds the extension through
**maturin** — the declared PEP 517 backend — into a project venv
(`.venv`), with a committed `uv.lock`. There is no separate
`cargo build`/copy step. From the repository root:

```sh
uv run --reinstall-package gdsfactory pytest   # rebuild the extension, then test
uv run python <script>
maturin build --release                  # a distributable wheel
```

`--reinstall-package gdsfactory` is needed because uv caches the built extension and
otherwise would not pick up Rust changes. A project that depends on `gdsfactory` by
path as an **editable** install (`[tool.uv.sources]`, `editable = true`) sees
edits under `python/gdsfactory/` without a reinstall; only a Rust change needs a
rebuild.

`build.rs` still passes the macOS `-undefined dynamic_lookup` linker flag,
because `cargo build --workspace` builds the cdylib without maturin; maturin
sets the flag itself.

## Releasing

The SDK version is `gf.__version__` in `python/gdsfactory/_version.py`, mirrored
in `pyproject.toml` and, in SemVer form (`10.0.0-rc.2`), in `Cargo.toml`. The package is MIT-licensed; its PyPI
page is the minimal `README.md`.

`.github/workflows/release.yml` publishes it. A `v*` tag that names the
`pyproject.toml` version (`v10.0.0rc2`) builds one abi3 wheel per platform
with maturin (x86_64 and aarch64 manylinux Linux, x86_64 and aarch64 macOS,
x86_64 Windows) and uploads them to PyPI with `twine`, authenticated by the
`PYPI_USERNAME` / `PYPI_PASSWORD` repository secrets. Any other tag fails
before building. A pull request that edits the workflow builds the wheels
without publishing.

## Pyodide / web build

The extension also builds for the browser as a **Pyodide wheel**: `gdsfactory-<version>-cp312-abi3-pyemscripten_2026_0_wasm32.whl`, with a
harness at `web/index.html` that loads Pyodide 314.0.7,
installs the wheel with `micropip`, and builds a component in the page.

The toolchain is pinned by Pyodide: Emscripten **5.0.3** on `PATH`, the wheel
ABI `pyemscripten_2026_0`, and Rust **1.97.0** with the
`wasm32-unknown-emscripten` target and `rust-src`, built with
`RUSTC_BOOTSTRAP=1` because maturin's Pyodide target passes the nightly
`-Z emscripten-wasm-eh`. The frontend is `pyodide-cli==0.5.0` with
`pyodide-build==0.39.1` under Python 3.14; on Windows, maturin 1.15.0 directly
with target `wasm32-unknown-emscripten`,
`MATURIN_PYEMSCRIPTEN_PLATFORM_VERSION=2026_0` and Rust link flags
`-sSIDE_MODULE=2` / `-sWASM_BIGINT`.

On wasm the extension links `gdsf-db` without LMDB, so
`open_store` uses a table host. When the module is
imported under Pyodide where `globalThis.gdsfTables` exists, it registers it as
the host for every store path: on a web host that is the page's Python worker, and
the object is the worker's working set of the page's tables, seeded from the
page and returned to it when the run succeeds; in the standalone harness page it
is the page's own tables. Elsewhere (the Python-only harness) a store is a
fresh in-memory one. Pyodide
never exits, so `gdsf realize` and `gdsf materialize-routes` flush pending
declarations before they print their result.

## Stubs (`gf._stub`)

The SDK is being given gdsfactory's file structure, each mirrored module
defining gdsfactory's names gdsf's way. A name with no
implementation yet is an explicit **stub**, so the gap is a queryable decision
queue rather than a silent `None`:

- `stub` marks a function or a class. On a function it wraps with
  `functools.wraps` (the signature survives) and the call raises `StubError`;
  on a class it mutates and returns the same class, installs a raising
  `__init__`, and registers it as a virtual subclass of `Stub`, so
  `issubclass(mine, Stub)` holds and a real subclass with its own `__init__`
  still works. Bare (`@stub`) and called
  (`@stub(reason="needs: pdk")`) forms are both accepted.
- A stub carries a free-string `reason` tag and optional `outcome`/`diverges`
  notes; they reach `StubError`'s message and `registry()`.
- `stub_value(name)` marks a module-level value (a global, a logger): reading
  a member or calling it raises, not only instantiating.
- `registry()` returns every declared stub, keyed by qualified name.
- `StubError` subclasses `NotImplementedError`.

`gf._removed` records the names gdsf deliberately dropped. `MigrationError`
subclasses `ImportError` — deliberately not `AttributeError`, which the import
machinery converts to a generic `ImportError` and would swallow — and a module
with removals exposes a PEP 562 `__getattr__` that consults `module_getattr`.
`gf.config` is the first user: gdsf has no global config, so `gf.PATH` and the
rest of `gf.config`'s path surface raise a `MigrationError` rather than a stub. `gf.CONF` is the one exception: a permissive
compatibility namespace that stores what gdsfactory code sets and hands it back,
warning once per name, while gdsf itself never reads it. A name never set reads
back as `None` without raising, so `getattr(gf.CONF, name, default)` returns
`None`, not `default`, and the read warning says so — after the rename gdsf
*is* the `gdsfactory` package, so an existing PDK's
`from gdsfactory.config import CONF` must import. gdsfactory's CLI,
KLayout installers and script watcher are removed the same way — gdsf has its
own command line and its app owns the
watcher — registered in
`gdsf/install.py` and `gdsf/watch.py`. The command line itself is a separate
distribution, so this package has no `cli` module. The refused
namespace stubs `gf.kf` and `gf.kdb` raise a `MigrationError` for every name
except the **simple klayout value types** `gf.kdb` provides as a compatibility
tier:
`Box`/`DBox`, `Trans`/`DTrans`, `Point`/`DPoint` and `Polygon`/`DPolygon`
return the plain values gdsf's APIs take (a tuple, or a list of points;
`Trans`/`DTrans` are the extension `Trans`), while the engine types (`Region`,
`Layout`, `Path`, …) still raise. The refused kfactory class stubs keep
gdsfactory's identities: `gf.Pin`, `gf.DPin`, `gf.kf.DPin` and
`gdsfactory.typings.Pin` are one object (kfactory's `DPin`), and `gf.kf.Pin`
(kfactory's integer `Pin`) is a separate one;
`gf.kcl` is the `KCLayout` stand-in object (not a module), carrying the
project's grid — `dbu`, `to_dbu`, `to_um`, the same object `Component.kcl` is —
as a read-only view of `[tool.gdsfactory.units] dbu`, and
`metadata_for(name)`, which extracts
the `tags` a kfactory provider carries onto the definition and warns, once per
provider, with the gdsf spelling (`@gf.cell(tags=...)`, `@gf.model(cells=...)`,
a native anchored symbol, ports from the layout) for every other field;
assigning `gf.kcl.dbu` (or `Pdk.dbu`) raises and names the `pyproject.toml` key.
The
mirrored tree is scaffolded: each gdsfactory module has a `gdsf` module that
re-exports the name from `_gdsf` where one exists and marks the rest `@stub`. The subpackage `__init__.py` files re-export from their siblings. The root `__init__.py`
re-exports gdsfactory's surface (above). Every `__init__.py` is re-exports only
(enforced by `test_init_reexports.py`): `cell` lives in `_cell.py`, where
gdsfactory defines it, and the gdsf-only machinery in one-concern private
modules that import downward only — `_fingerprints` (the import hook),
`_session` (the store), `_params`, `_resolve`, `_xsection`, `_materializer`,
`_routes`, `_realize`, `_write`, `_show`, `_circuit` and `_component` (the
methods attached to `Component`); the generic PDK is `gpdk/_generic.py`.

## Argument divergence (`gf._migration`)

A callable that mirrors a gdsfactory one and is actually implemented carries
`@mirrors(<gdsfactory path>, alternative=…, pending=…, removed=…, review=…, type_divergence=…, adds=…)`.
No gdsf Python
callable takes a `**kwargs` pass-through, so its
own signature is the set of keywords it accepts; decorating a callable that
takes `**kwargs` raises `TypeError`. Any keyword it does not
accept is reported with `GdsfDivergenceWarning` (a `UserWarning`) — naming the
gdsfactory callable and the argument, plus `` try `<x>` instead `` when
`alternative` maps it to a gdsfactory10 alternative and `` not implemented by gdsfactory10 yet ``
when `pending` names it, `` gdsfactory10 has not decided whether to carry it `` (plus
its optional recommendation & reason when `review` is a mapping) when
`review` names it, and the reason when `removed` maps it — and is not passed
on; positional mismatches
stay a plain `TypeError`. An argument declared in `removed` also emits
`GdsfDivergenceWarning` whenever explicitly passed (by keyword or positionally)
even if the parameter is still kept in the local signature for compatibility.
`type_divergence` maps a parameter name (or `"return"`) whose type annotation
diverges from upstream gdsfactory's to a short note for review (accepted without
runtime warning). `adds` names the gdsf parameters gdsfactory does not
have; together the keys classify every parameter, and `gdsf-mirror`'s check
fails on one with no disposition (see `specs/gdsf-mirror.md`). `gf._migration`
also exports frozen `typing.Annotated` markers (`MirrorCategory`, `MirrorAdded`,
`MirrorPending`, `MirrorRemoved`, `MirrorAlternative`, `MirrorReview`,
`MirrorTypeDivergence`) so mirrored signatures carry each parameter's category
inline alongside Google-style docstrings. The keys are the
mirror ledger's words.

## Not implemented

- Declared ports overriding derived ones, and a ports-only contract evaluation.
- The `ruff` / `ty` source-closure resolver and the environment hash: the code
  hash is the decorated function's source.
- The simulation surface's remaining edges: a model's ports bound to a circuit
  terminal by a name other than the model's own (a per-binding **port mapping**)
  is deferred, and
  Multimode, a result's caching in the store, and Touchstone/CSV export from the
  app are open. `gdsf-scan` discovers `@gf.model` declarations, a host shows
  the Models section and runs the Simulate action; v1 binds models from
  the process's declarations or the `models` argument.

The model marker accepts optional `source="voltage"`, `"current"` or
`"optical_field"` and records it in `ModelDecl.source`. Other values reject.
This is placed-source discovery metadata; it does not replace validation of the
immutable descriptor or execute a numerical callback.

## Multi-library session pool and context store routing

Implemented:

- **Default store path:** Inside a project root, the default store lives at
  `<project>/.gdsf/stores/<default_library>/` rather than `<project>/.gdsf/`.
  It is resolved on first use, not at import (`import gdsfactory` picks no
  store, and a script that calls `open_store` never resolves one). The default
  library is the `pyproject.toml` default (`[tool.gdsfactory].default_library`),
  else the library of the
  project's own package — its layer-map declaration, or the tech it imports —
  else `gdsfactory`.
- **The SDK never scans the project.** Store routing reads only the module
  being built, its package, and the packages it imports; the full project and
  `.venv` discovery (`gdsf_project::open`) is the host's. The one exception is
  CLI `realize` without `--library`, which validates the target's context
  against the full discovery (`project_resolve_context`); a host always passes
  `--library`.
- **Session pool & strict resolution:** The extension maintains a pool of open
  `Session`s keyed by store path (`open_pooled_session`, `flush_all_sessions`),
  alongside library discovery and strict context-resolution helpers
  (`project_libraries`, `project_library_hint`, `package_imports`,
  `library_store_dir`, `project_store_library_for_module`,
  `project_resolve_context`).
- **Automatic context routing:** Outermost `@cell`, `@xsection`,
  `@materializer`, and circuit calls enter the calling module's owning
  tech-owning library and route to `<project>/.gdsf/stores/<library-id>/`. A
  module whose package declares a layer map builds in that library (including
  installed `.venv` PDKs). A module of a tech-inheriting package builds in the
  tech-owning library its package statically imports (`package_imports`, which
  leaves out the package's own tech-owning subdirectories): exactly one wins;
  several pick the `pyproject.toml` default or fail with a `ValueError` naming
  them; none builds in the `pyproject.toml` default, else `gdsfactory`. Nested
  calls inherit both context and store so every store remains self-contained.
  CLI `realize` calls without `--library` or a `pyproject.toml` default fail
  strictly on an ambiguous target with `ValueError` listing the candidate
  libraries and actionable guidance.
- **Explicit override:** `with gf.build(library="<id>"):` pins both build
  context and target store for the block; `gf.open_store(path)` continues to
  pin an explicit store path.
- **Component origin store:** `Component.store_path` records the store that
  created the component so `flatten`, `boolean`, and `gdsf.show` resolve child
  references in the originating store; `gdsf.show` sends `{library, realization}`
  over the show channel.

Factory dictionary parameters declare `ParamType::Map`, independently of ordered
sequences. A dictionary with a `kind` key is encoded with the same explicit map
envelope as circuit parameters, so literal data cannot become a reference.
Recorded `.reference` parameters are already encoded and are preserved directly.
Realization and reference-resolution entrypoints decode serialized arguments;
structured and unconstrained arguments passed to a factory wrapper remain literal
Python data.
