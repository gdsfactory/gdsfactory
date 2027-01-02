# `gdsf-python` crate and Python package

Path: the repository root (`Cargo.toml`, `src/`, `python/`). A `cdylib` PyO3 extension (`gf._gdsf`) plus a
Python package (`python/gdsfactory`). This is the Python authoring SDK from

## Dependencies

- `gdsf-sdk` — the model (`gdsf_types`), the store and the integer geometry
  kernel (`gdsf_kernel`); the extension uses only the SDK's re-exports.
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
  `src/kernel.rs` binds the integer geometry kernel as the `_gdsf.kernel`
  submodule (`Contour`, `Polygon`, `Bbox`, `Region`, `RegionBuilder`, the
  `BooleanRule`/`FillRule`/`Orientation`/`PointLocation` enums, `orient2d`,
  the four Boolean functions and `COORD_MIN`/`COORD_MAX`), passing points as
  `(x, y)` integer pairs with no unit conversion. `Region` exposes KLayout's
  raw/merged views, selectors/filters, extents/holes/hulls, translation,
  snapping, sizing (`size`, `sized`, `size_inside`, `size_outside` and their
  `sized_*` forms), `Trans`/`ICplxTrans` transforms, `scale_and_snap`,
  `minkowski_sum`, `rasterize`, `corners`/`with_angle`, corner rounding and
  smoothing, convex/trapezoid decomposition, `delaunay`, `break_polygons`,
  `drc_hull`, `strange_polygon_check`, wrap-count `merged(min_wc)`, the DRC
  flags and the full `Edge`/`Edges`/`EdgePair`/`EdgePairs` DRC surface, plus
  operators (`+`, `|`, `&`, `-`, `^` and in-place forms).
  `src/current.rs` holds what the extension owns for the process (the current
  session, the factory registry, the context provider,
  layer and name resolution) and `src/views.rs` the gdsfactory-shaped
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
  `gf.Technology`, `gf.kf`, … sit where gdsfactory's do. The only
  exceptions are `components`, `component_functions`, `containers` and the
  `c = components` alias: they are not re-exported at the root, but their
  modules are mirrored and checked like any other tree, and the library lives in
  the SDK.
  `gf.components` re-exports **lazily** (PEP 562): importing it
  binds no category, and `gf.c.<name>` (or `gf.components.<name>`) imports only
  the category that declares it. Its `__all__` unpacks the same export and
  category tables used by `__getattr__` and `__dir__`, so enumeration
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
  implementation's **own** signature, and its diagrams — with gdsfactory10's own prose
  kept under a `Notes:` section, and each thin `gf.components` wrapper
  (`return cf.<name>(...)`) copies it verbatim, so `help()`, `__doc__` and an
  editor's hover document both layers; the sub-cells a body builds are
  **parameters** — a keyword-only, normally default-less spec (a name or a callable)
  resolved with `gf.get_cell(part)(…)`, passed by the wrapper (its own parameter
  of that name, a literal name for late binding, or the SDK callable for
  a fixed implementation), so a body's child is a factory reference
  rather than a content address;
  they are generated from the implementations by a script in the development
  repository, which also checks them for staleness.
- `mzi` supplies `length` and `cross_section` to the horizontal arm factories
  when their signatures accept those keywords. For `length_x=None` or
  a nonpositive length the top arm sets the horizontal span. A fixed-length
  arm that misses the required span by more than one grid unit raises
  `ValueError` because the arms would miss the combiner.
- `coupler_adiabatic` measures input, coupling and output separations
  edge to edge. Its two tapers span `length2`; the zero-length straight
  sets their gap without adding to the total `length1 + length2 + length3`.
- `spiral_double` fits the straight run before each semicircle to the core
  outlines of its two central U-bends. Half-turns share tangent directions
  and are offset along the normal by `separation` in a dedicated
  `_spiral_double_arm` helper. The end ports follow the final tangent for
  fractional turns and preserve the default port pitch. The arm cache uses
  the measured span and straight length, so bends with the same fit can
  share it. `_spiral_archimedean` and `path.spiral_archimedean` keep their
  radial construction.
- The root, `read` and technology modules exclude removed names such as
  `Region` and `KLayoutTechnology` from `__all__`. Direct access still gives
  the migration error. Layer maps generated by `lyp_to_dataclass`
  import `Layer` and `LayerMap` from `gdsfactory.technology.layer_map`.
- `python/gdsfactory/_version.py` — `__version__`, the SDK version, re-exported by
  `__init__.py` as `gf.__version__`; it lives in its own module so a version
  bump rewrites one small file.
- `python/gdsfactory/_model.py` — model declarations: the `@gf.model` marker, the
  process registry, `models()` and `lookup()`.
- `python/gdsfactory/_gdsf/__init__.pyi` and `kernel.pyi` — the extension's
  **type stub** package, generated from the Rust signatures and committed;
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
reference origins and routing points, in and out. Materializer properties
retain their declared units until interpreted by a consumer. Python
floats and ints are accepted. Angles are degrees, magnification is unitless and
a layer is a `(layer, datatype)` pair. The Rust model is `i32` database units;
the extension converts once at the boundary with `gdsf-types`' `Units::um_to_dbu`
/ `dbu_to_um`, on the receiving component's technology grid. A build selects
the grid before opening a destination. The default is 0.001 µm per database unit;
a different DBU requires a fresh derived store. Incompatible operands cannot
share raw coordinates. A length snaps to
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
contours are stored closed, did). The outline is validated before it is
stored: fewer than three distinct points raises `ValueError` naming the layer.
Point geometry produced by Rust is an `(N, 2)` NumPy
`float64` array (`simplify`), as are public routing spines; bundle routers
return a list of such arrays.

### Component port and rounding conventions

These match gdsfactory; a component that departs from them is a bug the parity
sweep reports.

- A port's orientation is wrapped into `[0, 360)` whenever a port is added or
  constructed (`Component.add_port`, `Port(...)`) and when metadata is read or
  written, so `-90` reads as `270` and `450` as `90`. A sweep also rounds it to
  8 decimal places (`_geometry.port_orientation`), so a full turn that floating
  point left a sliver short reads as `0`, as kfactory stores one.
- In `cdsem_straight` and `cdsem_coupler`, `positions` sets each structure's
  `ymin` in µm. Zero is a coordinate, not a missing value. A `None` entry
  repeats the previous position (initially zero); omitting the sequence uses
  the regular `spacing` pitch.
- `cdsem_straight`, `cdsem_straight_density`, `cdsem_bend180`, `cdsem_coupler`
  and `verniers` round automatic width and gap labels to the nearest whole
  nanometre. Truncation would print `329` for a 330 nm width computed as
  `0.3 + 3 * 0.01` µm. This affects the label, not the specified dimensions.
- `resistance_meander` draws one connected wire of `num_squares` squares. It
  uses fewer rows when they would be shorter than a square, snaps the row
  length to the 2 nm grid, and rejects fewer than 3 squares.
- `straight_heater_meander` and `straight_heater_meander_doped` draw the heater
  from the west to the east end of the first row, tapers included; gdsfactory9
  draws it `taper_length` too far east when the rows are tapered.
- `straight_heater_metal_simple` and `straight_heater_metal_undercut` record
  `info["resistance"]` as `ohms_per_square * length / width` of the heater drawn
  along the waveguide, without the tapers or via stacks. The width is that of
  the heater band in `cross_section_waveguide_heater`, and the undercut sections
  add their own squares at the width in `cross_section_heater_undercut`.
  gdsfactory9 multiplies by the `cross_section_heater` width, which only the
  tapers and ports use. With `ohms_per_square` unset it is `None` and `0`
  respectively.
- A swept path draws nothing where it has no extent: `_geometry.sweep` offsets
  the **distinct** points (a joined path's junction can repeat a point by a
  float ULP), and skips a band whose shoelace area is zero. A two-point bend
  whose euler returns duplicate points is the case that matters — it keeps its
  ports and draws no polygon, rather than a zero-area sliver.
- A component's ports iterate in the order they were **added**, so a cell that
  renames ports keeps gdsfactory9's order rather than the renaming's.
  `straight_array` names its ports clockwise (the port
  orientation convention)
  but adds them straight by straight. The fiber array preserves this
  iteration order while matching each name to its actual grating.
  `nxn` exposes west, east, north and south in
  construction order and `mmi` exposes the supplied input and output
  positions in order, independently of their clockwise names. The MZI
  and its lattice promote child ports in insertion order, including
  heater contacts. Crossings start on the east arm, `coupler_straight`
  exposes the lower output first, `coupler90` exposes the straight before
  the bend, and `ring_single` exposes its east bus terminal first.
- An electrical port on a layered stack spans the plate perpendicular to its
  side (`size[1]` for an east or west port, `size[0]` for north or south) and is
  centred on its own layer's plate, so an offset stack's ports do not all sit
  on the origin (`via_stack`/`via_stack_with_offset`, `_add_layer_ports`).
- The first designated core supplies the body layer and port spacing of
  `nxn`. A `route_sharp` width transition
  with no explicit layer or profile uses the input port's layer.
  Leading cladding bands do not take the core's place. The broadband
  coupler and varying-width sweep shape the primary core and still draw
  every other band. PN ring slab simplification skips designated cores,
  not the first band.
- For a width change, `extend_ports` with automatic tapering uses
  `add_auto_tapers` on the selected extension entrance's profile, including
  the process layer taper. Unless mismatches are explicitly allowed, a
  transition which does not reach the entrance width is an error.
- A rectangular band is built from its half-extents
  (`CrossSection("rect", [(layer, -w/2, w/2)])`), not by snapping `w` and
  halving it, so a taper port and the waveguide it joins round to the same
  width.
- Euler and circular bends default to 10 µm. An explicit `radius=None`
  raises a named `ValueError`: a profile supplies a minimum, not a preferred
  radius. For `route_single` and `route_bundle`, `None` asks the planner to
  use a pre-built bend's radius if present, otherwise 10 µm or the supplied
  profile's minimum, whichever is larger. Explicit radii are not enlarged.
- A bend validates its radius against the profile's `radius_min` — raising the
  gdsfactory `ValueError` when it is smaller, unless
  `allow_min_radius_violation=True`. The bend
  family (`bend_circular*`, `bend_circular_heater`, `bend_euler*`,
  `bend_modified_hermite*`, `bend_s`, `bend_topic*`) carries the flag. A
  `width` override without `layer` keeps the resolved profile's `radius_min`,
  auxiliary bands, domain and simplification.
  A sweep offsets its ends facing the path's heading, and `bend_s` takes the
  headings from its Bezier control points, so a negative x `size` mirrors the
  polygon and ports without self-intersection.
- `bend_modified_hermite` and `bend_modified_hermite_all_angle` take a
  common `width`. An explicit `width1` or `width2` wins at its own end.
  Omitted wall tangents scale the 15 µm quarter-turn design by the radius
  and the tangent of a quarter of the angle. Between 90° and 180° they
  blend into the cubic whose midpoint lies at that wall's mean radius,
  so successive U-bends keep their spacing. Automatic turns above 180°
  use two equal cubics to avoid the singularity at 360°. Explicit
  tangents retain the single cubic. The S-bend and 180° convenience
  factories still pass their historical values explicitly.
- `spiral_racetrack_fixed_length` starts its length search at the shortest
  sampled inner S-bend that meets the S-bend profile's `radius_min`. The
  length probes and the final spiral use that profile and validate the bends.
- For the built-in all-angle Euler and TOPIC bends, `coupler_bend`
  offsets the inner quarter turn by the gap plus half of each core width.
  It clips at half the coverage angle measured along the tangent, then
  attaches `bend_output` at the bus's exact exit. Both guides need one
  centred, unsimplified core on its own layer, a positive gap and coverage
  in (0, 180] degrees. The gap check compares corresponding vertices and
  the clipped end against the inner edge on the database grid. A closed
  gap or a deviation over two grid units raises an error.
  The circular construction keeps its concentric arcs. Any other bend
  attaches `bend_output` at the exit of the bend that was built, keeping
  the analytic arc endpoint when that exit lies within two database units of
  it. The component function defaults the new bus factory to its name so
  existing direct calls to `coupler_bend` still work.
- `compass` snaps its `size` to the 2x grid. The linear `taper` snaps
  both scalar widths to that grid, but a recorded input width is already
  physical. Taper layer and width selection uses the first designated
  core, including automatic width transitions. The linear taper draws
  from both port profiles in band order. The primary and other bands
  spanning the spine resize by the same number of project grid steps;
  side bands stay fixed. Positive offsets are right of the spine, and
  an asymmetric input is mirrored, just as for a straight. A layer
  override changes only the primary. Both faces retain core indices,
  radius, domain and simplification; only an unchanged profile keeps
  its factory origin. The electrical wrapper and other built-in taper
  dependencies use the SDK callable.
- `path.transition_adiabatic` and `taper_adiabatic` integrate the inverse
  width equation from the narrow to the wide end and sample both endpoints.
  `max_length` bounds the unscaled curve and a shorter limit raises
  `ValueError`. An explicit taper length scales the full curve along x.
  Equal widths need a positive explicit length to draw a straight segment.
- A transition label selects a factory, not a physical profile. Both
  automatic helpers pass the target stack to the resolved SDK width
  taper, whether named or supplied directly, and check the source width
  and far profile before placement (including widths rounded by the 2x grid).
  `auto_taper_to_cross_section` calls custom transitions with just the
  widths, including a project factory named `taper`.
- `rectangle(port_type=…)` stamps the compass ports' type (a string profile
  reaches `compass`, not a post-hoc set), adds the ports only when `port_type`
  is truthy, and creates the `pad` pin only for an electrical rectangle, as
  gdsfactory's does. `port_type` defaults to `"electrical"`, so a bare
  `rectangle()` has electrical ports `e1`–`e4` and a `pad` pin, and
  `rectangle(port_type=None)` has no ports and no pin.
- A stacked cell emits a port only for the layers its plate/`zip` loop actually
  visited: a short `layer_offsets` (fewer entries than `layers`) truncates the
  drawn layers, and the unvisited ones get no ports — gdsfactory9 adds ports inside
  that same loop (`via_stack`, `_add_layer_ports`).
- A stack's `vias` entries are via cell specs, each resolved with
  `gf.get_cell(via)`: a PDK's own via name (`via12`) or
  the cell function itself fills the stack, with no private table of allowed via
  names (`via_stack`, `via_stack_with_offset`).
- `delay_snake_sbend` draws a waveguide of `length`, S-bend and turns included.
  gdsfactory9 draws it two S-bend lengths longer. The default `length` is 300 um,
  because the default S-bend and turns alone take 143 um.
- A via array has as many rows and columns as fit inside the via's enclosure. A
  size that holds a whole number of pitches keeps its last row and column,
  whatever the float error of the division (`_fit_count`).
- `seal_ring_segmented` spaces rows and neighbouring segments by the built
  segment dimensions, not the requested size: a via stack can grow to fit
  its vias. Each row counts from its own staggered start. Consecutive
  segments have `spacing_segment` between them. A segment can abut a
  corner box, as the outer vertical rows do, but cannot extend into it.
- `via_stack` and `via_stack_corner45` accept one via entry per gap or
  one per layer. Omitting the final `None` leaves the top plate unchanged.
  Other via counts and mismatched layer offset counts still warn.
- `rectangles(layers=…)` draws one rectangle per layer, each grown on every
  side by its own `offsets` entry. `offsets=None` gives zero offsets for every
  layer, and a different count raises `ValueError`; gdsfactory9 zipped the two
  lists and drew only the first two layers.

### `Component` (Rust)

A builder of drawn geometry and ports: a thin binding over
`gdsf_sdk::Component` (see `gdsf-sdk.md`), which holds the elements, ports and
references and does the building. The binding
converts microns to database units and back, and holds no geometry logic:

- `add_rectangle(layer, x0, y0, x1, y1)`, `add_polygon(points, layer)`,
  `add_path(layer, width, points)` — `layer` is a `(layer, datatype)` pair and
  untagged coordinates and width are **microns**, even for integer inputs.
  `add_rectangle(layer, box)` accepts an intact `kdb.Box` (DBU) or
  `kdb.DBox` (µm). `add_polygon` accepts either positional order and
  the original `points=`, `layer=` keywords. A `kdb.Polygon` or sequence of
  `kdb.Point` uses DBU; `DPolygon` and `DPoint` use µm. Mixing DBU and
  micron points raises before drawing. The adapter converts DBU on the
  project grid before unpacking or array coercion loses the unit tags.
  Polygon coordinates and area are read back on that same grid.
  `add_path`, `Path` construction and append use the same typed point rule;
  path widths are still microns. For individual points (port centers, label
  positions, instance moves, centers, pivots and mirror lines, and path
  moves), `kdb.Point` converts to microns on that grid. The Rust `UmPoint`
  extractor calls the point's `_gdsf_point_um` before tuple extraction,
  without importing the Python package. Plain pairs, including integer
  pairs, are microns.
  DBU geometry is a builder input, not a stored sequence parameter:
  construct it inside the factory. The sequence encoder refuses DBU
  values rather than aliasing an identical tuple of micron coordinates.
- `add_label(layer, x, y, text)` — a GDS text element at `(x, y)` microns on
  `layer`, a `(layer, datatype)` pair. gdsfactory's labels helper writes these;
  gdsfactory10 has no label *reader* yet.
- `layers()` / `polygons(layer)` / `area(layer)` — the `(layer, datatype)` pairs
  the component's own boundaries **and paths** sit on, the boundary vertices on
  one of them (microns), and the total area in µm² of the **merged** region per
  layer (a shape drawn twice counts once, overlapping shapes their union, as
  gdsfactory's `Region.merge`). A `PATH` contributes its stroked region, not
  its centreline; `paths()` still
  exposes the bare centreline. `flatten()` first to include referenced
  geometry; these back `gf.functions.get_layers`/`get_polygons`.
- `extract(layers)`, `remove_layers(layers, recursive=True)`,
  `remap_layers(mapping, recursive=False)`, `copy_layers(mapping,
  recursive=False)` — gdsfactory's layer ops, over the component's own
  boundaries; a layer is a pair or a PDK name. `recursive` reaches into the
  placed children; because a child is a shared, immutable store realization, the op
  applies to the component and then to each changed child through a **copy** —
  one copy per distinct child in each component, propagated up to the root — and
  only this component's references move, so a cell
  another component also places is untouched where gdsfactory's edit is global.
  A child the operation leaves unchanged keeps its reference.
  `extract` flattens first (its `recursive` is inherent).
- `fix_width` uses an inclusive snapped minimum on orthogonal islands.
  An exactly legal track survives, even at odd widths. Sloped islands
  keep two snapped half-width passes. Negative and nonfinite inputs fail
  before mutation, zero is a no-op, and labels are retained.
- `offset(layer, distance, flatten=False, corner_mode=2)` and
  `over_under(layer, distance=0.001, remove_old_layer=True, corner_mode=2)` —
  gdsfactory's **region** ops: a
  `distance` is microns, `offset` grows (or shrinks, negative) the layer's
  regions and rebakes them to one region set, and `over_under` is the
  morphological closing (grow, then shrink) that can weld gaps up to twice
  the distance. Both honor grid corner modes 0 through 5, from bevel to
  long miter; default 2 keeps right angles square and clips acute tips.
  Both preserve labels. Intersections and grid snapping may differ from
  gdsfactory's KLayout region by slivers. `fix_width(layer, min_width)` and
  `fix_spacing(layer, min_space, size_bias=0.0, smooth_factor=0.05,
  recursive=True)` repair narrow features and gaps.
  The minimum is a length in microns. `trim(left, bottom,
  right, top, flatten=False)` clips **every** layer to the box.
  `fill(fill_cell, fill_layers, exclude_layers, ...)` tiles `fill_cell` as
  **references** over the region the `(layer, keepout)` pairs define, minus the
  excludes. The region is read through a flattened **copy** of the boundaries
  and paths on just the fill and exclude layers. Placed children count, no
  referenced cell is touched, and a cell with none of those layers below it is
  resolved once and skipped. The grid stays anchored at the lower-left corner
  of the **original component's** bbox, not the filtered copy's, with a step of
  the fill cell's bbox plus `x_space`/`y_space`. A cell is placed only where
  its bbox fits wholly inside the region, and a run of positions becomes one
  array reference. `fill_regions`/`exclude_regions`
  (a KLayout `Region`) are refused when non-empty, and
  `n_threads`/`tile_size`/`tile_border`/`multi` are accepted and not honored.
- `fix_spacing` fills only opposing edge spans closer than the grid-rounded
  minimum. It checks the snapped result and fails before mutation if the
  minimum is invalid or the repair stalls. A local no-op leaves the source
  elements intact. It reads through the placements by default, as gdsfactory9
  did, and writes **only what the repair adds** to the component's own layer:
  a placed child, and every later user of it, is untouched, and no child
  geometry is copied into the parent. `recursive=False` reads the component's
  own shapes only, so a gap inside a placed child stays open.
  What the repair adds is read back the way the next reader sees it before the
  write is kept, and added again if it still shows the gap. The read-back
  flattens only that layer without merging and unions with `combine_unsettled`,
  so a gap narrower than one database unit is not settled into material before
  the repair checks it: taking a patch out
  of the read region and unioning it onto the cell's own shapes rounds it to
  the grid twice, and a patch thinner than those rounds cancels against the
  material it joins instead of filling it. The edges of such a patch are grown
  one database unit into that material, so a patch that snaps to no area is
  widened too, and clipped back to the repair of what was just read. Each round
  snaps again and can leave a new sliver, so there are as many rounds as passes
  in the repair. A write that still shows the gap after sixteen rounds is an
  error, not a successful call on a layout that violates the rule.
  `size_bias` and `smooth_factor` are gdsfactory9's knobs: both are accepted
  and validated, and neither changes the result. They shaped a repair built
  from violation edges; this one fills the span between the facing pair
  exactly, so a bias of the fix region has nothing to resize, and every pass
  is already snapped to the database grid, which is as far as gdsfactory9's
  one-database-unit smoothing reached. It is a geometric repair, not a foundry
  rule deck.
- A layer is a 2-tuple, wherever the SDK takes one (these methods,
  a `CrossSection`'s bands, `rect`) or returns one (`bands()`). gdsfactory's
  **bare layer number** is accepted as `(number, 0)`, so a gdsfactory caller
  runs unchanged.
- `add_port(name=None, *, center=None, orientation=None, cross_section=None,
  layer=None, width=None, port=None, port_type=None, keep_mirror=None,
  mirror=None, domain=None, info=None)` —
  records a `Port` and **returns it**.
  It freezes the supplied profile, preserving every band. Width or layer
  overrides on a copied port edit its sole designated core, preserve auxiliary
  bands and clear origin on change. Multiple cores require a replacement
  profile. `center`
  is `(x, y)` microns and `orientation` is degrees. With `port=` (a `Port`,
  e.g. a child reference's), it copies that port's position, orientation and
  profile, and a given `center`/`orientation`/`cross_section`/`layer`/`width`
  overrides the copy; without `port=`, `center` and `orientation` and a profile
  are required (a `TypeError` names what is missing). The port's **domain**
  (`optical`, `electrical` or `unspecified`) is its cross-section's `domain`
  unless `domain=` or `port_type=` sets it. `port_type` is
  gdsfactory's string: a domain name sets the domain; any other value
  is kept in the port's `info["port_type"]` (`vertical_*` and
  `edge_coupler` imply optical, `placement` unspecified). On both
  `Component.add_port` and `Port`, an explicit `domain=` wins over inference
  without dropping a custom `port_type=` supplied in the same call. Changing
  the domain later clears a stale type. `info=` is the port's own metadata
  dict, outside the content address. `set_port_info` replaces that dict,
  including any custom type. `keep_mirror=True` retains the copied port’s
  mirror bit unless `mirror=` explicitly overrides it. A `Port` reads back `domain`,
  `info` and `port_type` (the `info` type, else the domain name), and
  `Component.set_port_type`/`set_port_domain`/`set_port_info` change them,
  since a port is a read-only view. `Port.info` is a JSON-serializable
  snapshot. Mutating the snapshot, including nested maps and lists, raises
  a `TypeError` directing the caller to `Component.set_port_info(name, info)`
  rather than silently discarding a write to a copy. `copy.deepcopy(port.info)`
  gives a mutable tree for preparing that replacement.
  gdsfactory10's positional `x`, `y`, `angle` and
  `cross_section` remain accepted as a convenience.
- `gf.c.extend_ports` extends each selected port on its own profile by default,
  preserving its domain override, metadata and mirror bit at the new endpoint.
  Unselected ports retain their mirror too, so a later extension of an
  asymmetric profile keeps its bands on the same side. An explicit extension
  or cross-section supplies its own far port. `port_type=None` selects all
  ports when no names are specified. Explicit names select ports, not an
  output order: each source terminal appears once in source order even
  when selected out of sequence or more than once. Unlike gdsfactory9,
  `extend_ports` does not promote additional extension terminals. Any
  non-`None` `extension_port_names`, even an empty list, raises
  `gf.MigrationError`. Place the extension with `connect` and expose contacts
  with `add_port` so the parent controls their names and order.
- `add_pin(name, ports)` — declares a pin: a named group of the component's own
  port names that are one connection point.
  It is a name over existing ports, with no geometry; it is recorded in the
  component's interface, so every placement inherits it. A port may be on **at
  most one** pin: naming a port already on another raises a `ValueError`. A pin
  named with an index range (`o[1:4]`) is a **bus pin** over its members in
  order, and must name exactly that many ports.
- `add_bus_ports(name, ports)` — gdsfactory10's bus ports: a copy of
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
  band's `(layer, datatype)` pair), `cross_section` (a detached immutable
  value), `cross_section_name` (a semantic label or inline summary), and
  `cross_section_origin` (an optional inspection token). A `Port` can also be **constructed detached** —
  `Port(name=…, center=…, orientation=…, width=…, layer=…)` or with
  `cross_section=…` — to hand to a router; it is **immutable** (no setters;
  `moved()`/`flipped()` return new ports) and carries no component and no net,
  unlike `add_port(port=ref["o2"])`. `Port(port=p)` inherits the source
  center (including off-grid coordinates), heading and mirror. A supplied
  center or orientation overrides just that part, including an explicit
  zero. Without a source the defaults are the origin and zero degrees.
  `p.moved(dx, dy)` preserves a live off-grid center across translations;
  it does not snap each displacement to the project grid.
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
  reads `name` (the explicit name, or the derived one when none was set: a
  negative coordinate in that derived name reads `m`, so the name is a Python
  identifier),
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
    `mirror=True` toggles the moving instance's existing reflection; neither
    port implicitly reflects it. For the same asymmetric bands and core
    indices the facing ports must have opposite mirror flags after placement.
    Otherwise `connect` raises `ValueError` before moving or recording a link
    and suggests the other `mirror=` value. For fresh asymmetric straights,
    `o2` to `o1` needs no toggle; `o1` to `o1` needs `mirror=True`.

  `ref["o1"]` and `ref[0]` are `ref.ports[...]`. `Component.add_ports(ports,
  prefix="", suffix="")` copies ports (a `Ports` or any iterable of `Port`s),
  renamed `prefix + name + suffix`, and `Component.clear_ports()` removes every
  port (gdsfactory's `component.ports.clear()`). The links of the cleared
  ports go with them, and a port added again where a cleared one was (by
  `add_port`, including `add_port(port=…)`, or `add_ports`), facing the same
  way, takes that port's links under its new name, as gdsfactory links ports
  by where they are. A port reusing a cleared name elsewhere has no link.

  `ref.ports` and indexed array ports expose the magnified aperture.
  A straight built from `ref["o2"].cross_section` therefore uses the placed
  widths and offsets. The child retains its own profile. A changed aperture
  has no `cross_section_origin`. An invalid magnification or a scaled band
  outside the grid's representable range raises `ValueError` on port access.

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
  `add_polygon(points, layer, *, holes=())` accepts a sequence of openings.
  All contours share one unit convention (typed DBU or ordinary microns).
  Invalid openings fail before mutation. `polygon_contours(layer, *, exact=False)`
  returns local polygon and stroked path snapshots with immutable closed
  `exterior` and `holes` in microns. Exact reads use unrounded samples where
  retained. Legacy point-list queries project openings into walks on request.
  Extraction, clipping, derived layers and comparisons carry the contours.
  The array exporter masks openings per polygon. 3D extrusion passes holes
  to the mesh builder; ASCII STL triangulates caps and generates side walls
  from the original contours, not from a cap's internal edges.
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
  `straight_all_angle` delegate through `component_functions._geometry.sweep`
  to native `extrude(..., keep_exact=True)`, so they share its fold-resolving
  sweep while keeping exact shapes and ports, and a parent that places them off
  grid rounds them once (issue #29). Physical bend-radius enforcement
  (`validate_radius` / `allow_min_radius_violation`) stays distinct from
  resolving a wide auxiliary band that folds on a tight turn.

  The semantics are `gdsf_sdk::Component`'s (see `gdsf-sdk.md`). Lengths are
  microns, converted unrounded, so the builder rounds once. A builder error is
  a `KeyError` for a missing port and a `ValueError` otherwise.
- **Physical profiles.** Connections compare realized ordered core bands
  and effective domains. No Python registry, active PDK or producer is
  required. `session.profile_origin(port)` checks the named artifact ID,
  factory, grid, payload kind and physical value locally, returning the
  recorded call, revision and context or `None` when unavailable. A mismatch
  is an error. This is not authentication or a request to execute code.
  A new factory output supplies its own identity; physical edits drop the
  old one. A detached port profile is not a live factory argument.
  `xs.freeze()` explicitly detaches a live result without discarding
  its optional history. `xs.to_literal()` produces the JSON form accepted
  by profile consumers; an incompatible grid is rejected. Factory arguments
  remain live unless explicitly frozen. Equal physical values with different
  origins can have different build keys: cache hits must restore the caller's
  metadata rather than whichever profile was passed first. A canonical
  port type contradicting an explicit domain is rejected.
- `Component.write` preserves available origins in ports and settings with
  metadata enabled. It supports `strict_foreign=True` to reject native-only port projections and
  `with_metadata=False` to omit metadata altogether. Geometry-only
  `Component.read(..., with_metadata=False)` warns about the discarded
  ports, settings and info.
- `name`, `factory_name`, `function_name`, `key`, `cell_name()` (`name$<key>`;
  the format is `gdsf-types`' `conventions::cell_name`, exposed to Python — the
  SDK does not hand-roll it), `element_count()`,
  `dependency_keys()`, `port_cross_sections()`. `name` is the **gdsfactory
  name** (`<leaf>_<params>`, the parameterized
  spelling with no project prefix or key), `factory_name` is the qualified factory, `function_name` its
  leaf (or `None` for an anonymous cell) and `cell_name()` the store identity;
  the three mean the same in the SDK. A realization is read-only once
  keyed, whether just built, returned from cache or read from the store.
  Writes through instances, instance collections and live info views
  check their owner at mutation time too. Use `copy()`, `dup()` or
  `copy_anonymous()` to edit a detached value. These preserve the layout,
  hierarchy, ports and info but not the key, factory reference, revision
  or settings. The original remains a dependency. Mutable Python `routes`
  reports belong to the builder, not the stored artifact; a published
  component and its copies expose an empty report on both misses and hits.
  Returning another
  factory's result from a cell detaches it before naming or post-processing.
  `route_fiber_array` leaves its caller's builder editable; the two-pass
  pad and fiber helpers realize the completed intermediate row as a cell
  with the row's content-addressed component as its parameter.
- `get_circuit()` — the circuit the component built, as a dict in the
  `CircuitFile` shape. `add_ref`
  records an instance from the child's reference; both reference ports and
  component interface ports carry their origin (preserved through
  `Ports.filter()` and `Pin.ports`), so `ref.connect("o2", c.ports["o1"])`,
  `c.add_port("o1", port=ref["o2"])`, and routing between ports all record the
  circuit's nets. Every router (`gdsfactory.route`, `route_single`,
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
  `__iter__`, `get`, `keys`, `values`, `items`, `update`, `copy`, `clear`
  (`get`'s default is `None`, also on `settings`, as with `dict`). Reads
  and writes go to the component (a write to a keyed component raises
  `ValueError`; edit a `copy()`); lists read as plain copies and a nested
  map is itself a live view, so
  `c.info["a"]["b"] = 1` sticks. A value is a null, bool, number, string, list
  or dict of those; anything else is a `TypeError`, and a non-finite float is a
  `ValueError`.
- `settings` — a frozen, read-only mapping of the canonical parameters that
  created the component: `__getitem__`/`__contains__`/`__len__`/`__iter__`,
  `get`, `keys`, `values`, `items`, `copy`. It is written by the `@cell`
  wrapper from the call; a hand-built or imported cell's is empty. Writing
  raises `TypeError`. `write_gds` writes them into the
  `$$$CONTEXT_INFO$$$` structure as `kfactory:settings`.
- `Component.write`, `Component.write_oas`, `gf.write_gds` and `gf.write_oas`
  accept `max_name_length` (default `None`), `on_name_collision` (default
  `"suffix"`, or `"error"`) and `with_metadata` (default `True`).
  `Component.write_gds` keeps gdsfactory9's spelling too: it maps
  `save_options.write_context_info=False` to `with_metadata=False` and
  `save_options.gds2_max_cellname_length` (other than KLayout's 32000 default)
  to `max_name_length`, accepting a value of at least 10 and ignoring a
  smaller one with a `GdsfDivergenceWarning`. It accepts `max_name_length`
  directly, and warns with `GdsfDivergenceWarning` when `exclude_layers`,
  `no_empty_cells` or `deduplicate_cell_names=False` is passed because those
  are not implemented.
  For
  example, `c.write("mask.gds", max_name_length=64, with_metadata=False)`
  writes geometry without the reserved metadata structure and restricts
  structure names to at most 64 ASCII letters, digits or underscores,
  hashing overlong names. A **generated** name — the `<project>.<leaf>_<P><value>…`
  of a realization — is a structure name either way: encoded (`m` for a
  minus, `p` for a dot) and capped at 32 characters, the GDSII structure-name
  limit, unless `max_name_length` asks for another budget (at least 10). A
  cell that keeps its own name keeps its characters except whitespace, control
  and non-ASCII characters, which become `_` so the name is an OASIS n-string;
  collisions after that pass get a suffix (`$<i>`, or `_i` with a limit).
  `project_prefix` (default true) keeps KLayout's `library.cell` dot, which is
  inside the n-string set but outside `[A-Za-z0-9_]`; `project_prefix=False`,
  or an explicit `max_name_length`, writes a name inside it. `max_name_length`
  shapes the file only: the component's `.name` keeps the default cap.
- File readers return editable roots named as in the file. `import_gds`
  selects a unique top from the same parse that established uniqueness,
  without reopening the path. An unchanged
  imported structure placed in a composition is a built-in
  `gdsf.builtin.import_cell` instance with `source` and `name` settings.
  Its `name` is for display; `cell_name()` and the composition's
  `called_cells()` use the internal identity, including on cache hits.
  Default GDS/OASIS exports restore the original names where unambiguous.
- `copy_child_info(child)` — gdsfactory's helper: copies `child`'s `info` keys
  into this component.

### Booleans (Python)

`gf.boolean(a, b, operation="not", layer=None, layer1=None, layer2=None)`
combines two operands using `not`, `and`, `or` or `xor` over `gdsf-sdk`.
A layer is a `(layer, datatype)` pair.
`layer1`/`layer2` select the operands' layers and `layer` the result's. An
operand is a `Component` or an `Instance` — an instance resolves through
`Instance.to_component(levels=0)` to its transformed flat geometry, as
gdsfactory's does — and an
operand that places references is **flattened first** (from the running build
and the store, or its remembered cells), so a component with children no
longer silently contributes nothing; a reference that cannot be resolved is an
**error**, not a silent drop.

`gdsfactory.boolean.get_ref_shapes(ref, layer_index)` reads the placed
geometry, including every array member and nested placement, without
changing the parent. Each polygon is a float64 array of points in microns.
Importing this helper leaves the package-level `gf.boolean` callable.

`gf.merge(component, layer=None)` unions a component's own boundaries into
merged regions per layer; `layer` merges one pair and
copies the rest, `None` merges every layer. It returns a new flat component of
boundaries, like `boolean`.

`layer1` selects a left layer and `layer2` its right counterpart (the
same layer by default); this pair contributes once even when the layer
numbers differ. Without `layer1` the operation runs per left layer,
including unmatched right layers for unfiltered union and XOR.
`layer` remaps the result; otherwise a pair uses its left layer.

### Whole-island selection (Python)

`gf.select(a, b, relation="overlapping", layer=None, layer1=None,
layer2=None, invert=False)` returns a flat `Component` of whole merged
islands from `a`. Operands are resolved and flattened as for `gf.boolean`, so a
reference that cannot be resolved is an error. It reads placed geometry and pairs layers like `gf.boolean`
but never clips an island to the mask or outputs a mask-only layer.
`overlapping` requires shared area, `interacting` includes edge and point
contact, and `inside` requires full coverage, including equality. Corner
contacts join source pieces into one island. `invert=True` reverses the
decision for the whole island. Unknown relations (including `not_` prefixes)
raise `ValueError`; selection names are not Boolean operations.

### Path (Python)

`gf.path.Path` is a polyline with `points` (an `(N, 2)` float64 array),
`start_angle`, `end_angle`, `append`, `length()`, `copy()` and `plot()` (a
matplotlib line plot of the points, importing matplotlib lazily) —
gdsfactory10's stand-in
for gdsfactory9's kfactory `UMGeometricObject`. Equality compares the exact
points and both endpoint angles; hashing uses the rounded points, so distinct
paths can have the same hash. Do not mutate a path while using it as a key.
`straight` and
`arc` build it; `arc`'s default point count uses a fixed bend resolution
(`DEFAULT_BEND_POINTS_DISTANCE`) where gdsfactory reads the active PDK.
`Path.extrude(cross_section)` and the module-level `extrude(p, cross_section)`
re-model onto gdsfactory10's Rust `extrude` and return a component (the layer/width/
function/inset arguments are not honored). `gf.path.euler` mirrors both the points and the
exit tangent for a negative turn, so appended segments and extruded ports
follow the same heading. Its clothoid and circular parts get at least two points
each, so a bend drawn with few points still turns through the whole angle and
can have more points than `npoints` asks for. An explicit `npoints` of 1 or 2
draws a straight line.

`Path.offset(offset)` moves the path to the right of travel, in place. It
miters each vertex, so the segments stay parallel, and moves the two ends
square to `start_angle` and `end_angle`. A 180-degree turn has no finite miter,
so its vertex stays in place. A callable `offset(t)` takes `t` as the fraction
of the path's length, and turns the end angles by its slope at each end.
`centerpoint_offset_curve` does the same for given points, with the end
segments' headings when no end angles are given.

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
gdsfactory10 port is read-only.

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
  names differ; gdsfactory10 numbers per layer, as `map_ports_layer_to_orientation`.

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

`trim` clips local geometry on every layer. Text is kept exactly when
its origin is in the closed box. With `flatten=True` the hierarchy is
baked first, so clipping uses placed coordinates without modifying
children. Otherwise placements survive.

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
reference is tombstoned rather than renumbered. A later `flatten` or
`boolean` uses the baked shapes once and visits only live references.
`Instance.to_component(levels=0)`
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

`core` returns the first designated band (the one supplying `layer` and
`width`), `cores` all designated bands, and `auxiliary_bands` all remaining
bands, including cladding. The two lists preserve profile order and select
by index, not layer or tuple equality. Both use the same micron tuples as
`bands()`, including on a port's frozen `cross_section`.

`name` (settable), `bands()`, `core_bands`, `radius_min` (microns, on
the grid), `simplify`, and `port_reference()` — the kind-tagged reference a port on the
profile names: its factory reference, or the built-in from its main core band.
The free `extrude(component, cross_section, points, ports=("o1", "o2"),
extra_ports={…}, simplify={…}, angles=None, exact=None, keep_exact=False)`
pyfunction sweeps a profile along a polyline of micron points, adding one or
more valid polygons per band (resolving folded or self-crossing bands into
simple contours); `exact` defaults to the unrounded input points, and
`keep_exact=True` retains off-grid exact coordinates on unfolded outlines and
ports for all-angle placement; `cross_section` is any
`CrossSectionSpec` — a name, a factory, a profile, gdsfactory's dict spec or the
boundary-form reference dict of a realized cell — and is resolved through
`get_cross_section` before the Rust binding (which takes a `CrossSection`) sees
it; `ports` names the core group's port
at each end, each `extra_ports` entry `band: (start, end)` a port on that band (a
built-in rect), and each `simplify` entry `band: tolerance` simplifies that
band's offset polylines (microns) before rounding, the profile's own `simplify` filling in for a band it omits.

Scalar widths (`rect`, `strip`, port construction, width overrides and
width-function samples) snap directly to the nearest even number of
project DBU, ties up. Offsets snap to whole DBU. On a 1 nm grid 500.6 nm
becomes 500 nm and 501 nm becomes 502 nm. A width override about a
half-grid midpoint uses the lower grid line. An inferred `route_sharp`
requests centred widths. Explicit band bounds and edge samples instead
snap each edge to one DBU; imported profiles and copied ports keep their
actual apertures. Extrusion does not resize them. Thus a manual component
such as `nxn` and a straight built from its port agree even for odd spans.

Path width and offset functions are sampled by fractional distance along
the input polyline. The low-level `band_offsets` maps a band to two edge
sequences in microns; an invalid index or a length other than the input
point count raises `ValueError` before drawing. Consecutive points that
snap together do not turn a varying band into a constant one. The
native sweep derives each port profile from those same end samples for
both direct calls and Path functions; Python does not synthesize a second
description of the faces.
`simplify(points, tolerance)` is the Ramer–Douglas–Peucker simplification of a
polyline of micron points, endpoints kept.
`builtin_cross_section(reference)` rebuilds the profile a `gdsf.builtin.rect`
reference names (through `gdsf-types`' `builtin_profile`), which is how the
package resolves one.

The constructor also accepts **gdsfactory 9's arguments**:
`CrossSection(sections=…)` reduces each gdsfactory9 `Section` (or a `(layer,
min, max)` band) to a band through `cross_section.utils._legacy_bands`, so the 9
spelling reads on the class itself. `radius`, `components_along_path` and
`Section.width_function`/`offset_function` are accepted and ignored with a
`GdsfDivergenceWarning` — a **materializer** owns them — as are
`Section.hidden` and `Section.skip_transition` (no gdsfactory10 equivalent) and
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
(`extrude(insets={band: (start, end)})`: distances in µm trim that
band's geometry and ports from the ends of the path; negative distances
extend the end segments. A constant band can be inset independently
of a taper in a different band. An inset that exhausts the path, targets a
missing band or acts on sampled edges raises `ValueError` before drawing), and `main_section_name` is removed: a profile is a band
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
- `unknown_inputs(name, params, context=0)` → `[(factory, fingerprint, source file)]`,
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
  calls. The binding builds a call's session from a cheap clone of `Current`
  (its `revisions` and `schemas` maps are shared behind `Arc`). A wrapper
  from before a reload of its module is refused in Python
  (below), never resolved here.
- `close()` releases the store and its mapped files; methods that need the
  store raise `RuntimeError` afterwards. `temporary_kcl` calls it before removing
  its directory, so the store's files are not still mapped on Windows.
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
  process=False)` searches stored factories; with `process=True` it searches
  the union of stored factories and live declarations, deduplicated by full
  name. For a short name `gf._resolve_cell_name` loads its lazy SDK export
  first, then asks for the union even on a store hit. The extension uses
  this same registered resolver for short cell references in serialized
  settings without importing the Python package. A successful short
  lookup records the factory kind, requested name and winner in the build frame.
  A failed short lookup records the absence or ambiguity observed by
  the caller, not an intermediate miss before loading lazy categories:
  a factory can catch the exception and cache a fallback. A dotted
  lookup records whether the exact name exists: if it becomes available,
  a cached leaf fallback is no longer valid, even if the leaf winner
  has not changed.
  A short cross-section lookup records the selected declaration, or
  absence when it falls back to the library. A factory cache lookup
  checks these choices transitively against the open
  project, stored declarations and live wrapper names, without executing
  the selected factory. Importing a closer declaration can therefore
  invalidate a parent even when the previous provider has not changed.
  `_gdsf.resolve_cross_section_name`,
  `_gdsf.resolve_cross_section(reference)` and `_gdsf.rehydrate(value)` (`gf._rehydrate`)
  are the extension's.
- **One build namespace.** Short cell, profile, materializer and model names
  follow the explicit build library or the outermost wrapper's selected
  technology library. For the generic store the outermost module distinguishes
  projects sharing the generic process. Outside a build the same calling-frame
  fallback as process selection applies. Nested calls, lazy defaults, forwarded
  arguments and implementation bodies do not change the namespace. Model
  engine filters narrow the candidates before ranking; a missing or ambiguous
  model returns `None`. An explicit package prefix
  (`gf.pdk.cross_section_factory(name, prefix=...)`) stays scoped to that
  package and its submodules. Use a callable for
  a fixed dependency, as the SDK pad does for its compass. Frozen profile
  labels are data, not names to resolve.
- **The context id comes through one provider.** `gdsfactory._context`, which
  the package imports, registers `context_id` and the build namespace with `_gdsf.set_context_provider`;
  the extension calls it for profile and layer resolution (zero, gdsfactory10's generic
  process, when there is none or when it is already running on the thread).
- **Layer names resolve in the extension**: through the stored record of the
  current context's layer map, else gdsfactory10's generic map, which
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
- **`export.to_svg` takes its colours from the layer views**: `layer_views`, or
  else the technology's. A level is filled with the `fill_color` of the view of
  its layer, grey without one, and left out if the view is not visible.
- **`export.to_3d` reads the layer views in the same way**: a level takes the
  `fill_color` at half opacity, grey without a hex one, and is left out if the
  view is not visible. A `background` level is always drawn.
- **`Component.to_blackbox(layer="FLOORPLAN")`** returns a new, unrealized
  component named `blackbox`: one rectangle on `layer` over the bounding box,
  with the ports (cross-section, domain, handedness and `info` included) and the
  pins of the original. Child cells, labels, nets, settings and `info` stay
  behind, and a component without area is a `ValueError`. It is
  `component_functions.blackbox`. The cell `components.blackbox` draws the same
  outline, but like every cell it records its arguments, so its name and the
  metadata of a written file still describe the component it outlines.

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
declaring file under it is gone or its fingerprint moved — never `gdsfactory`,
`__main__`, a file under a hidden or ignored directory, or an installed
package (`site-packages`/`dist-packages`, or under `sys.prefix` /
`sys.base_prefix` unless that prefix contains the project); a namespace
package (no file) goes when all its directories are in the project. Path
containment and library/project frame checks normalize separators and case on
Windows, so a root or frame path spelled in another case still refreshes,
classifies and finds the live modules of its closure correctly. The next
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
module adds only the gdsfactory10 presets gdsfactory9 has no counterpart for (`cpw`,
`pn_with_contacts`). On a function already wrapped by
`@mirrors`, the decorator puts the store wrapper inside and re-applies the
`@mirrors` keyword screen outside, so a gdsfactory9 argument gdsfactory10 does not carry
is warned about and dropped before the call binds to the declared schema; the
outer wrapper is the one registered. A factory in a `gdsfactory.*` module
decorated while no store is open (the presets, imported with `gdsfactory`
itself) is declared by its first call rather than at import: opening the
default store then would resolve the project's library mid-import.

For `straight`, `wire_straight` and `straight_all_angle`, a width override
on a named profile (string or a mapping with `cross_section` and `settings`)
goes to the factory when it declares `width`, so it can recompute cladding
and other dependent bands. A realized value, a bound factory reference or
a profile without a width parameter instead keeps its auxiliary bands and
changes only the core width. The all-angle variant keeps the requested
profile and treats its default zero width as no override.

Built-in cells that vary the guide width internally draw every band of the
profile at each width (`tapers._helpers.at_width`), so a rib keeps its slab
and a nitride cell draws no silicon. A width-aware factory receives its
bound settings whether passed as a callable or as its recorded result.
Unlike a straight's explicit width override, these cells resize a literal
profile like a linear taper: bands spanning the spine follow the core width
change and side bands stay fixed.
That covers `cdsem_straight`, `coupler_bent`, `coupler_bent_half`,
`coupler_straight_asymmetric`, `coupler_full`, `dbr`, `dbr_cell`, `dbr_tapered`,
`mmi_90degree_hybrid`, `mzit`, `terminator`, `terminator_spiral`,
`polarization_splitter_rotator` (and its bend) and the doped meander heater's
straights. In `mzit`, both couplers use the core width `w0` so they meet the
tapers at the same width on the selected cross-section.
`taper_from_csv` follows the CSV core width and moves a band that
its factory ties to the core width with it, as the linear `taper` does. For
the built-in `"strip"` only, it snaps each sample directly rather than building
a profile per row. A PDK override of the same name still runs its factory. The
ports of `coupler_straight_asymmetric`, `dbr_cell` and `taper_from_csv` use
the same profiles as their drawn faces, including single offset cores. The
west-facing port mirrors an asymmetric profile, not the cross-section itself.
Die frames, grating couplers, `taper_sc_nc` and the doped
heaters keep the layers they are built for. `coupler90` and `coupler90circular`
default `cross_section_bend` to `None`, meaning the bend uses `cross_section`,
unlike gdsfactory9's `"strip"` default, and passing a separate bend profile
still works.

`gf.cross_section.cross_sections` is gdsfactory's registry of decorated
profile factories as a **read-only view**, not a dict: it reads the
extension's factory registry (`_gdsf.factory_names("xsection")`), so every
`@xsection` factory imported in the process is in it and nothing else writes
to it. Keys are qualified names; a leaf
(`cross_sections["strip"]`) is accepted. A short key follows build selection; a missing or ambiguous
key raises a `KeyError`. `is_cross_section` recognizes a factory by its
`cross_section_name`. The generic PDK's `cross_sections` is the presets under
`gdsfactory.cross_section` by leaf name, plus gdsfactory's `metal_routing`
alias of `metal3`.

    @gf.xsection
    def strip(width=500):
        return gf.CrossSection("strip", [(1, -width // 2, width // 2)])

    component = gf.Component("wg")
    gf.extrude(component, strip(width=300), [(0, 0), (1000, 0)])

### Derived defaults (Python)

`gf.expr("width + gap")` is an overridable default for a numeric parameter
of `@gf.cell`, `@gf.xsection`, `@gf.materializer` (configuration only) or
`@gf.validate`. The public signature retains the formula. The decorator
compiles [arithmetic expressions](gdsf-units.md#arithmetic-expressions)
and orders their dependencies once. Names refer to parameters, including
later parameters; `pi` means π unless it names a parameter. Unknown names
and cycles fail at decoration. Defaults with all inputs available are
evaluated and checked then. A required input defers evaluation until binding.

On a call, omitted expressions use the actual arguments, including upstream
overrides. An explicit value bypasses its own formula but not validation.
The body, cache lookup and factory schema use concrete numbers (the schema
records the default realization, not a formula). Equal resolved arguments
therefore share a cache key. The scanner and store do not evaluate formulas.
The numerical engine uses finite f64 arithmetic. Integer targets require
integral results within ±2**53. Expressions require concrete Python scalar
inputs, not arrays or tracers. Differing declared units in a dependency chain
are rejected; there is no conversion or dimensional analysis. Predicates
still use a dot for the current value, not named parameters.

### Scalar, container and array validation (Python)

`@gf.cell`, `@gf.xsection` and `@gf.materializer` check scalar parameters
and annotated elements of stored sequences and maps automatically. `@gf.validate` opts ordinary functions into the same checks.
For example, `Annotated[float, "um", "0 < . <= 10"]` declares a finite input in
micrometres, and `Annotated[int, ">= 2", "% 2 == 0"]` requires an even count
of at least two. Each string is either a unit or a predicate, in any order.
A unit alone is checked for validity at decoration but adds no runtime
checks. Without predicates or expression defaults, `@gf.validate` returns
the original function.
Each parameter's string metadata is parsed once by
[`gdsf-units`](gdsf-units.md); unknown units, invalid predicates, conflicting
units and invalid defaults fail at decoration. Non-string metadata does not contribute
constraints. The straight's length declares micrometres without imposing a
minimum or maximum; zero-length straights remain legal. Normal assignment aliases and
Python `type` aliases compose. As with normal Python type introspection,
postponed annotations must be resolvable when decorating trusted Python code;
the predicate strings themselves are never Python expressions.

The decorator uses the function signature to bind arguments. Variadics are
not supported. For scalar `int` and `float` parameters, a float parameter
also accepts integers, but neither accepts booleans. Integers outside
±2**53 are rejected rather than rounded by the floating-point engine.
Type mismatches raise `TypeError`; invalid values raise `ValueError` naming
the parameter before the function runs. Values already use the declared unit:
validation does not rescale or coerce values, or check returns.

The decorator compiles checks recursively through `list`, `tuple`, `Sequence`,
`dict` and `Mapping`. With `Width = Annotated[float, "um", "> 0"]`,
`list[Width]` and `Annotated[list[float], "um", "> 0"]` check the same values.
Outer constraints combine with inner ones at each leaf. Mappings check values,
not keys. Errors name the path, e.g. `widths['output'][1]`. A fixed tuple
with constrained fields checks its length and validates each constrained
position independently. `tuple[Width, ...]` checks any number of widths.
Branches with no predicates require no traversal. Empty variable-length
containers pass. Text and byte strings are not numeric sequences, and checks
do not consume arbitrary iterators. Defaults are rechecked on use because
containers may mutate. Validation does not copy or convert the containers.

For ordinary functions, `@gf.validate` also accepts real NumPy scalars,
`np.ndarray`, `numpy.typing.NDArray[T]` and scalar-or-array unions such as
`Annotated[float | np.ndarray, "um", "> 0"]`. A typed array requires its
declared element type. The dot means one element: every predicate must hold
for every element. Empty arrays pass; zero-dimensional arrays have one
element. The Rust binding returns the first failing flat index in logical
row-major order, which Python reports as a multidimensional index. A
validation view may convert to aligned native float64, but the function
receives the original object. Integer precision limits apply elementwise.
Masked arrays, complex, boolean, object and wider-than-64-bit dtypes are not
supported. Array defaults are checked again when used because they can mutate.
There is no shape checking or implicit conversion of arbitrary array-like objects.

`@gf.validate` accepts concrete JAX arrays only with an explicit `jax.Array`
annotation (including unions). JAX is optional and is never imported by the
validator. Value checks use a NumPy host view or copy and can synchronize the
device. The original JAX object is passed through. Integer precision limits
are unchanged; non-native floating formats such as bfloat16 are widened for
the check. Unit-only metadata does not cause device transfers.

Under JAX transformations, the validator checks real tracer dtypes and
requires rank zero for scalar annotations. It skips value predicates **per
tracer** without staging callbacks; concrete arguments are still checked.
With `@jax.jit` outside `@gf.validate`, dynamic inputs therefore receive no
value checks in compiled execution. Reversing the decorators validates
concrete arguments before each ordinary call into the compiled function,
including cache hits. Neither ordering forces a tracer to become concrete.

Factory validation does not extend the store's parameter types. NumPy and
JAX array checks, including arrays nested in containers, are for ordinary
functions only.
Factories reuse their bound arguments and check them before numeric
canonicalization and cache lookup. This prevents a cache hit from bypassing
a constraint. Materializers check configuration parameters only, both when
configuring and placing, not the component or spines. `@gf.model` is registration-only:
it does not wrap numerical execution, which can involve arrays and tracers
that cannot be converted to concrete Python scalars.

### `@cell` (Python)

The decorator wraps a function whose keyword parameters are the pcell
parameters. It is used as `@gf.cell` or `@gf.cell(symbol="mmi1x2")`;
`symbol` names an SVG in the embedded symbol library, which the schematic
editor draws and anchors the realized ports to; `schematic` is the path
(`str` or `os.PathLike`) to the hand-authored schematic circuit file this cell
realizes. The wrapper and stored circuit use `/` for path separators even
on Windows so the reference is portable. `tags` are
descriptive labels recorded on the definition — `gf.factories_by_tag(tag)`
selects the cells carrying one. After the off-grid flatten, every **explicitly named** reference
(`Instance.explicit_name` is not `None`: a `name=` given to `add_ref`, or a
name set later) gets an instance label, a divergence from gdsfactory, which
labels only `from_yaml`'s instances: `add_instance_label` writes the name at
the reference's centre on `LABEL_INSTANCE`. A reference with a derived name
(`<leaf>_<x>_<y>`, a negative coordinate written `m`) gets none, a label whose text is already on that layer is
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
`with_module_name`) are subsumed by gdsfactory10's store, and `snap_ports` and
`add_port_layers` are removed: gdsfactory10 keeps exact port centres (a cell's ports
are stored off grid as given) and snaps them to the database grid when GDS is
written, and gdsfactory10 has no netlist layer mapping, so port markers are drawn with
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
   per such value, the text a gdsfactory10 factory as `factory <name> <code_hash>`,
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
   store's directory). Across Windows drives or UNC shares the package's
   import root supplies the relative path instead. The 1-based line of
   the `@cell` decorator is read from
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
   `<module>` frame is on the stack when gdsfactory10 is
   imported or a factory declared (`_verify_frames`) is recorded by comparing
   that frame's code with a compile of the file (`compile(..., dont_inherit=
   True)`, equal for scripts, `-m`, imports, `.pyc` and `-O`); a module
   pytest's assertion rewriter loaded is taken as its file. A module loaded
   wholly before gdsfactory10 (`_record_loaded`) is recorded as its file when the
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
   The check descends through lists, tuples and dictionary values before
   lookup. A literal dictionary is not itself a factory reference, even
   when one of its keys is `kind`.
   `Component.revision` and `CrossSection.revision` are set by the wrapper
   that returned them (0 for one built by hand). A matching revision is
   not enough for a retained argument: a dependency of the factory can
   change while the factory itself stays the same. Before lookup the
   wrapper checks the original artifact (`Component.key` or the profile's
   internal `_artifact_key`) against the session's current inputs. A stale
   staged or stored result raises `RuntimeError` rather than pairing old
   geometry with a current reference. This additional check requires the
   artifact to be present in the active store or build; a foreign value
   still gets the direct revision check.
   It then resolves inside a build
   (`_build`): `Session.enter()`, then `Session.lookup(name, code_hash, params)` — the
   staged or stored artifact whose recorded inputs are all revisions this
   process declared or observed. When
   nothing resolves, it checks unknown inputs in the same process context
   as the lookup. For a file-backed dependency it follows the qualified
   module name through loaded packages and the current Python search path
   without executing the module. The stored source path is relative to
   the dependency's project, not necessarily the caller's: an old file
   under the caller must not validate a replacement library. It observes
   matching fingerprints (`observe`) and looks up once more. A changed
   source or search-path resolution invalidates the observation. An
   unresolved module (for example an unloaded namespace package) is a
   miss, not a reason to trust the stored revision. A hit
   returns the stored cell under its `name$<key>` name without calling the body
   and **writes nothing**. Every call resolves through the store: the SDK keeps
   no in-process cache of cells or of calls, since another process may change
   the store (decision 5).
3. On a miss it pushes a **consumed-frame**, calls the body to obtain a
   `Component`, and stages it with the frame's ids (`Session.stage`); the
   store adds the cells it places (`add_ref`) and live reference arguments.
   A live cross-section used only to add a port or extrude also records its
   exact artifact in that frame. Frozen inputs key on the inline descriptor. Every factory
   result — hit or miss — appends its key to the enclosing frame, so a parent
   records what its body consumed — including a module-level call a lazy
   import makes inside the body (the body may read its result); only
   declaration-time builds run with their own frame stack. If a nested
   body raises, its frame forwards its consumed keys and the failed
   factory's revision to the enclosing frame. A caller that catches the
   error and builds a fallback therefore depends on both, including when
   the failed body read only cached results. There is no artifact for the
   failure itself. `Session.exit()` publishes at the outermost
   call, also when the body raised: what completed is published.

So the same arguments reuse the stored cell, and a code change to the cell or to
anything it consumed makes the stored artifact not current, so the next call
rebuilds it; the old artifact stays in the store.

Layout reads through `Component.read`, `import_gds`, `import_oas` and
the multiple-top reader inside a factory record the path and a fingerprint
of the exact bytes parsed. The per-thread build frames also retain reads
when a child raises and its caller catches the error. Staged and stored
parents validate transitive file inputs even if they used only a measurement
of the imported layout. A failed read never authorizes reuse of a fallback.
This does not intercept arbitrary Python I/O or track reads outside a build.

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
A `CrossSection` has read-only `name`, `reference` and `revision`. Publishing
a factory call produces a distinct profile with that identity, even if
its body returns a previously realized argument. Rebinding the original
would let distinct widths claim the same call key.
`extrude(component, cross_section, points, ports, extra_ports, simplify)` sets
the actual end profiles after sampling, including designated cores.
An auxiliary port carries its own band at its inset face. A longitudinal
callback is never part of a port value. `Component.port_cross_sections()`
returns ordered inline descriptors, not invocations of the original recipe. `rect(layer, width)` is the
built-in one-band profile: a `width`-wide (microns) waveguide on the
`(layer, datatype)` pair `layer`, naming the reserved reference
`gdsf.builtin.rect(datatype=…, layer=…, width=…)`, so a port using it matches a
label-imported port on that layer pair and width. The reference's `width` is in
**database units** — `rect((1, 0), 0.5)` names `width=500` on the 1 nm grid —
because a reference is an identity that keys a content hash and that
`builtin_profile` rebuilds from, not a coordinate.

An undecorated callback argument is **not invoked** while forming a call key.
Only a declared cell or profile factory (including the public factory
corresponding to a library implementation) is probed for a built reference.
Module-level functions (including decorators exported under the same name)
use their qualified names and bound keywords. A Python callback's source
module fingerprint participates when available, including project imports
that the factory's own module doesn't see. A loaded module inconsistent
with those files requires a reload. For project callbacks, the encoder also
passes the scanner's source and import digests to the build frame as file
inputs. A reader with only the saved arguments cannot recompute the Python
callback's identity: it revalidates those bytes instead, including for
parent artifacts. This applies to cells, profiles and materializer configs.
For a local function, lambda
or non-exported closure, that name includes a digest of its code,
defaults and captured values using the factory closure rules. A capture
that cannot be fingerprinted, or a bound instance method with an unkeyed
receiver, is refused. Bind partial arguments by keyword: positional bindings,
including `None`, are rejected rather than omitted. A callback identifier
distinguishes calls; it is not a recipe for reconstructing a Python closure
from a circuit file.

### Resolving a factory by name (Python)

`gf.get_component(component, *args, **kwargs)` returns a cell factory's
`Component`: `component` is a callable (a `@gf.cell` function, called with the
arguments) or a name. A name **with a dot** is a fully qualified
`module.qualname`; a name **without one** is a short name resolved against the
store's and interpreter's cell factories. A unique closest match by dotted
prefix to the build namespace wins. With no shared prefix, try a unique match in the open project,
then a unique SDK library match. No match or a remaining ambiguity raises
`ValueError`. Only factories resolve (an imported cell
does not), a store must be open, and the definition's module is imported the
way `gdsf realize` imports it. A dotted name resolves in full, and a name that
does not resolve — a `gdsfactory.`-namespaced one, say — falls back to its leaf,
which is all gdsfactory keeps of a dotted path. Resolution follows the build
namespace (see *One build namespace*), not a process-global registry:
gdsfactory's `Pdk` is removed (see *Technology (Python)*).

`component` may also be gdsfactory's dict `ComponentSpec`:
`{"component": "straight", "settings": {"length": 5}}` — the name under
`component` (or `function`) with the spec's own settings **nested** under
`settings`, gdsfactory's shape, so a sibling key is a `ValueError` (`Invalid
setting …`). `kwargs` override the spec's settings and an explicit `settings=`
argument overrides both; the spec is never written back into. A spec that names
neither `component` nor `function` is a `ValueError`.
`component` may also be gdsfactory10's own serialized reference
`{"kind": "cell", "definition": …, "params": {…}}` — the shape a cell setting
or a circuit records: the
definition is resolved at the recorded parameters, which `kwargs` and
`settings=` override in turn. An anonymous, content-addressed cell is its
parameters, so an override, or non-empty recorded params, is a `ValueError`
rather than a silent drop. There is one `get_component`:
`gf.get_component` accepts the reference and passes a `Component` through unchanged.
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
have dedicated full-interface glyphs. The default `ring-double-pn` has four
heater anchors and four PN junction anchors. `ring_double_pn` centres each
junction stack on the midpoint of its M1 arc. At the default radius, a
stack centred on the end of the inner track would short a heater terminal.
The outer tracks carry `sig_left` and `sig_right`, the inner ones `gnd_left`
and `gnd_right`. Each north-facing contact is pinned. `pn_vias=None` leaves
the tracks bare. Each stack must land on one M1 track. Overlapping contact
footprints, a footprint over the ring waveguide and a heater touching
a PN track on M1 are rejected.

`python scripts/preview_symbols.py [crates/gdsf-types/symbols/*.svg ...]` writes a standalone
review page to `scratch/symbol-port-review.html` with toggleable port names,
anchor dots and outward stubs, plus the built-in cells declaring each glyph.
Each drawing can be enlarged for inspecting dense contact labels.
With no paths it previews the whole bundle; `--output` chooses the HTML path.

### Technology (Python)

A kit supplies Python factories and immutable process data. A module-level
`TECH` binds a `gf.Technology`; a layer map is just one input. The value
snapshots its layer map, optional stack and views, material data, constants,
connectivity and policy. It has no registry or activation method. `copy`
creates a distinct value and no store is needed to inspect it. The removed
`Pdk`, `get_active_pdk` and `get_generic_pdk` imports raise `MigrationError`
with the replacement; none is a compatibility alias.

#### The build's context

The outermost call selects once, before evaluating defaults or probing the
cache. Nested calls inherit the selection, including when the caller deliberately
re-hosts a factory via `gf.build(tech=...)`. Symbolic layers use this process;
explicit pairs remain physical. Circuit composition can read staged cells.
`gf.get_technology()` reads the current selection; `gf.Component(tech=...)`
also binds a standalone receiver before its first coordinate conversion.
Stored components recover the artifact's recorded process, not today's selection.
Symbolic layer filters and edits resolve against the receiver even outside its
build. Concurrent build threads share pooled handles but keep their own store
selection and grid. Outside a project, non-generic builds use temporary
per-owner stores; leaving the build restores the default even after an error.

What kind of port a profile makes is not a technology map:
it is the cross-section's own `domain` (`gf.CrossSection(..., domain=)`,
`cross_section(..., domain=)`), so a project profile like QPDK's `cpw` declares
`optical` while the generic `cpw` is `electrical` (issue 434).
The generic PDK's `metal_routing`, `metal1`-`metal3`, `heater_metal`, `cpw`,
`gs` and `gsg` are electrical and its other profiles optical. Both
`gf.CrossSection(...)` and `cross_section(...)` derive `domain` from
`port_type`, `port_types`, or a primary `Section.port_types` when `domain=` is
omitted; if none is supplied, both default to `unspecified` and emit a warning
(passing `domain="unspecified"` explicitly is silent). The default bend of a route
(`get_default_bend`) selects `wire_corner` for single-band electrical
profiles and `wire_corner_sections` for multiband electrical profiles.
An explicit `wire_corner` draws a square on the first designated core.
For a multiband input its ports carry just that centred band with the original
domain, minimum radius and core simplification tolerance. A single-band
input retains its factory binding. Wire corners resolve the default
`metal_routing` by name in the build's process only when needed. A complete layer/width pair
needs no default; partial overrides, wire corners and taper helpers read
the first designated core, not necessarily band zero. Straight metal
heaters also take profile names as defaults and only resolve the undercut
profile for an undercut heater. The via stack is a separate cell spec.
`gf._context.context_id()` is the id of the stored
`Context` — a content hash of the process binding — handed to the store as
the **implicit argument** of every `lookup`/`stage`, so the artifact's
`content_key`/`call_key` carries it and a call in
one process is not served in another. The session declares a content-addressed
record for the owning library with individual fingerprints for layers, stack,
views, materials, material library, constants, routing strategies and policy.
Entries are visible while staged and published with the build. The identity
covers the full binding; equal structures share storage across revisions.
Policy keys encode native layer values as physical pairs. Layer-level bias
and z-dependent bias use the same floating-point fields on construction and
reload so integer inputs do not change the process fingerprint on reopen.

#### A project's tech

The selected declaration supplies the data. The map is the only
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
`LayerMap` is a Python facade over that value: a metaclass turns gdsfactory9's
class body (`class LAYER(LayerMap): WG = (1, 0)`) into the Rust map it stands
for, named for the class and carrying the body's pairs in declaration order, so
both that spelling and `LAYER = LayerMap("intel", WG=(1, 0))` yield the same
value. Copying or pickling a named layer preserves its name, layer number and datatype.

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
gdsfactory9's int is a klayout index gdsfactory10 does not have); `get_layer_info` returns
a `LayerInfo(layer, datatype, name)`, the stand-in for gdsfactory's
`kdb.LayerInfo`; `get_layer_name` is the reverse.
`gf.component_functions.layers.get_layer` is the same context resolution, so a
library cell draws the calling project's numbers rather than a frozen generic map.

`get_cross_section` takes a `CrossSectionSpec`: a name, a factory, a profile,
gdsfactory's dict spec `{"cross_section": "strip", "settings": {"width": 2}}` —
the name is required and the settings are nested, and `function` is **not** an
alias here, as gdsfactory9's — or gdsfactory10's own serialized reference
`{"kind": "cross_section", "definition": …, "params": {…}}`, the shape a cell
setting or a port records. A bare name resolves within the build's factory
scope, with a generic fallback; ambiguity raises with candidates. Cached
parents recheck the scoped choice. A dotted name selects a module directly.
Missing bare names fall back to gdsfactory10's generic library, so `strip_cband` is
cspdk's profile and `strip` the library's. A profile replaces its `width` and
nothing else (`Only width can be replaced on a profile; use a factory for other
settings.`); anything else is
`get_cross_section expects a CrossSectionSpec`. `get_layer_stack`,
`get_layer_views`,
`get_material_index`, `get_constant` and `get_routing_strategies` read the
context's technology. `get_component`/`get_cell` still resolve through the store,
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
pydantic models are re-modeled as dataclasses (gdsfactory10 does not depend on
pydantic). The layer boolean/sizing declarations are ported; the
KLayout-dependent parts (`.lyp`/`.lyt` reading, `KLayoutTechnology`, shape
extraction) and the PyYAML representers stay in review (the mirror's only
dependency is numpy).

`gf.technology.materials` is gdsfactory10's own, with no gdsfactory counterpart. A `MaterialLibrary` is a name-keyed dict of `LibraryMaterial`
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
stored as `ParamValue::Sequence`. Calls accept tuples or lists; the factory
canonicalizes a list to a tuple before lookup. Sets, dicts and NumPy arrays
are not valid sequence arguments. Elements follow the same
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
of its keys a dict would iterate to.

`@cell`, `@xsection` and `@materializer` reject `*args` and unannotated
`**kwargs` at declaration. Some library wrappers expose annotated `**kwargs`
in their public signatures. Those factories still accept their explicit
parameters, but binding rejects extra keywords before cache lookup and never
passes an empty bag as a named argument. Variadic arguments are not in the
store schema: allowing a body to consume them would let distinct requests
share one realization. Use explicit parameters or a named mapping instead.

An instance's **ports are per parameter set**: the circuit editor resolves them
with `contract(definition, instance.params)` and the store answers from the
realized cell, so nothing caches a definition's port count. An array is one
placement whose interface has one port per element, named by the element.
The host realization entry point includes the project root and its existing
`src/` directory on the import path before technology resolution. A source
checkout does not need an editable install to select its local process.

A pad array promotes the actual element port rather than translating the
first pad's port: a translation changes position, not circuit identity.
A port promoted off an **array reference** (`array()`, `pad_array`) is linked by
its element (`o1_1_1`): `Port.moved` keeps the reference it came from, and
`add_port(port=)` records the interface link under the origin port's own name,
so an element view (`ports[name, ia, ib]`) or `array(add_ports=True)` names its
element whatever the new port is called (`tap_0`, or the child's `o1`), and the
netlist keeps one entry per element rather than one per repeated child port. A
bare child port (`ports["o1"]`) is the array's `(1, 1)` element and records as
`{instance},o1`, as a plain reference does. The
exported netlist writes gdsfactory's spelling of an element
(`{instance}<{column}.{row}>,{port}`), and the reader turns it back.
An instance namer changes only the base name of an array endpoint. The
dangling port check counts each element separately and accepts a bare port
as another spelling of the first element.
A `.pic.yml` terminal's port part may be an **inclusive, directional range** —
`o1-3` is `o1, o2, o3`, `o3-1` is `o3, o2, o1` — which resolves into a bundle of
pairs, each with its own route key named by its two ports.

### Routing (Python)

The normal workflow is `spines = gf.plan.manhattan(pairs, bend=10)` (or
optionally `properties=mat.properties`) followed by `routes = mat(c, spines)`.
Planning is independent of materializers; a PDK can supply `mat` directly.
`gf.route` is an adapter for callers that also accept raw passes, serialized
configs or the built-in polygon sweep.

`@gf.materializer` declares a **routing materializer**: the decorated function **is**
the implementation, shaped `(c, spines, **config)`, and its parameters with
defaults are the config. **Calling it runs
the body** into the component and is the **checked** face: every spine placed,
returning `list[gf.Route]` in input order, or raising `gf.UnplacedError`.
`.place(component, spines, **config)` is the **partial** face, returning the
leftover work-list so it composes; `.place_all(...)` is the checked one.
`.configure(**config)` is the factory/staging face — it stages the
config at those parameters and returns a `ConfiguredMaterializer` (`.config()`,
`.reference`, `.revision`, and the same `.place`/`.place_all`), without running
the body. Both the declaration and a configured materializer accept the
same calls and further `.configure(**config)` overrides. Each new configuration
retains explicitly supplied arguments, not the evaluated defaults: changing
`width` recomputes `pitch=gf.expr("width + gap")` unless the caller supplied
`pitch`. A placement override changes that call only.

`@gf.materializer` exposes conventional planning keywords (`domain`,
`handles_junctions`, `bend`, `width`, `spacing`, `bend_model`, `sbend`) in
its signature while keeping `**properties` open for arbitrary PDK and
custom-planner metadata (`name=` is reserved for the factory identity). The
declaration exposes `.properties` at default arguments; each configuration
exposes the corresponding resolved map. Reading either does not run the
placement body. Use JSON values (tuples become arrays) and explicit `gf.expr` leaves nested anywhere in them. A string is
always literal. Expressions use the same arithmetic, unit checks and
configuration arguments as derived defaults, not the component, spines, other
properties or future geometry.
For example, `@gf.materializer(domain="optical", bend=(gf.expr("r"),
gf.expr("r + lead")))` with `r=10` and `lead=3` advertises
`{"domain": "optical", "bend": [10, 13]}`. `bend` accepts a scalar,
`(entry, exit)`, or handed `{"left": ..., "right": ...}` footprints.
A planner may understand only some of a materializer's properties; they do
not forbid placing a tighter hand-drawn spine. Only `domain` and
`handles_junctions` also have dedicated static declaration fields so hosts
can select a materializer before realizing it.

The public pass library lives in **`gf.materialize`** (re-exporting
`UnplacedError`, `bends_and_straights`, `chain`, `link`, `measure_bend`,
`place`, `place_all`, `place_bends`, `place_bends_at_corners`,
`place_crossings`, `place_extrude`, `place_sbends`, `place_straights`,
`place_taper_polygon`, `place_tapers`, `plot_spines`, `require_placed`,
`run_atomic`; backed by `_materializers`). Top-level `gf` also exports
`gf.materialize`, `gf.UnplacedError` and `gf.Route`. `gf.materialize.measure_bend(cell)`
measures a 90° bend cell's `(entry, exit)` footprint in µm from its ports.
`gf.Polygons` and `gf.BendsAndStraights` no longer exist; a pass returns
its leftover work-list, and `place` and `chain` both read a `None` return as
no leftovers. A pass declines geometry it cannot place — a span that is not
straight, a corner whose legs are too short for the bend — by returning it as
a leftover instead of raising; only the checked `place_all` reports what no
pass could place. `place_straights` and `place_tapers` align placed cells by
their `in_port` center and heading (rather than assuming local origin `(0, 0)`).
Each uniform asymmetric spine takes its handedness from
the starting port, independently of other spines in the work-list. A mirrored
start reflects straights and asks for the opposite signed bend or S-bend
offset before reflection. Transition passes (`place_tapers` and
`place_taper_polygon`) also respect asymmetric reflection across mirrored
starts and propagate mirror state across polygon taper cuts. A missing bend
hand leaves that corner unplaced.
Polygon passes reverse only the sweep samples, keeping named ports at their
requested ends. Two placed terminals requiring opposite sides are incompatible.
Symmetric profiles do not constrain reflection. `gf.Port(mirror=...)` sets the
hand of a free port. `port.inward()` returns the same owned terminal facing
into the circuit with the asymmetric mirror bit complemented, without
changing the exported port. A host can supply `frames` (two `{angle, mirror}`
objects or nulls for unconstrained ends) alongside `from` and `to` in
`materialize_routes`. Through-junction frames carry the remote terminal's
hand at the junction's own angle.

A failed search has a distinct, frozen result:
`gf.ErrorSpine(start, end, message)`. It carries the original ports and no
points. Partial placement (including individual passes and `chain`) sends
all valid paths together to the implementation, appending the unchanged
failures in their original order to the returned leftovers. A failures-only
batch never calls the body. Checked calls, `.place_all` and `gf.route` report
all failed pair indices and messages in `gf.UnplacedError` before drawing or
linking anything, even for a batch containing coincident ports.

A **spine** is `gf.Spine(points, start, end)`: an
`(N, 2)` polyline in microns and the two **ports** it joins, and nothing else —
a placed cell's port, an interface port, or a free `gf.Port` (`port.is_free`, a
port no cell owns: a junction, a cut a pass makes without placing a cell, or an
end whose profile is all that is known). A span's profile is
`spine.start.cross_section`; a cross-section given as an end is shorthand for a
free `gf.Port` at that endpoint facing along the end leg, and a one-point
polyline is a spine of no length. Construction raises `ValueError` when an
end's centre is more than 2 nm from its endpoint; it does not check direction.
That check runs once, so a spine keeps a read-only copy of its points: a write
to the array it was built from does not reach it, and a write to
`spine.points` raises `ValueError`. A changed spine is a new one,
`dataclasses.replace(spine, points=edited_copy)`, which is checked again and
keeps whether the spine was built from a profile: a spine of raw points whose
ends became synthetic ports stays profile-less, so a smaller bend is still
legal on it.
`spine.uniform` is whether the two ends' cross-sections are equal,
`spine.length` the polyline's length. A pass's leftovers end at the ports of
the cells it placed (the bend pass hands on the pieces between one boundary
port and the next, keeping collinear vertices); a cut without a cell is one
free `gf.Port` both pieces share (a bare `gf.Port` preserves exact off-grid
coordinates and encodes anonymous profiles inline as
`gdsf.builtin.cross_section`). A pass records the joins it makes with
`gf.materialize.link(c, a, b)`: a placed cell's entry port to its span's
start and its exit port to the span's end, a polygon sweep's two ends to each
other, and a piece of zero length's two ends directly. Two owned ports are
recorded at once (`Component.record_route_connect`); a link through a free
`gf.Port` waits until it reaches an owned port on both sides and then joins
those two. The S-bend pass accepts a cell whose ports carry either of
the spine's two profiles, leaving a profile change on either side to a later
pass. The built-in bends-and-straights materializer links its chain in spine
order. The route driver runs the materializer's `.place` (the same canonical
config a direct call binds) over the route's spines, then requires it
complete. A route is placed **atomically**: the driver and `place_all` run the
materializer over a scratch component and copy its work into the caller's only
when every spine was placed, so a component that cannot route keeps none of it
— not the part that was placed before the failure, and nothing at all when the
materializer raises part-way. `run_atomic` is that step; `place` stays the
partial, in-place primitive. The copy runs in Rust (`Component._copy_from`),
copying every live instance with exact transform fidelity (position, angle,
mirror, magnification, off-grid `exact`, array extents and explicit instance
name) plus all polygons, paths, labels and internal connect intents in one
pass. Explicit `link()` calls recorded on the scratch component are remapped
onto the copied instance ports (`Component._port_origin`) and replayed onto
the target component; geometric port-proximity matching (`_record_routes`)
runs only as a fallback when a materializer recorded no links itself.
Port access, route attribution and link resolution are checked on scratch
before copying. A scaled aperture outside the layout grid rejects the batch,
including coincident joins, without adding any geometry.
Both `place_all` (`mat(c, spines)`) and `gf.route` treat coincident-port
spines shorter than 0.0005 µm as direct joins (recorded only once the rest of
the batch succeeds) and return `list[gf.Route]` in input order, where each
`gf.Route` exposes `.spine`, `.instances`, `.n_bend90`, `.length` (sharp
polyline µm), `.physical_length` (placed path length in µm, or `None` when
unknown), and `.route_length`. The passes track each input occurrence through
splits, even when the same spine appears twice. A crossing belongs to both
routes and contributes the traversed arm span, not a bend. A custom reference
outside the passes is attributed geometrically in a batch only when at least
two of its ports lie on the spine. Ambiguous matches for the same port set
are omitted and make the affected lengths unknown. Physical length adds the swept centerline
lengths of polygon runs and tapers to cell `info["length"]` values scaled by
`Instance.magnification`. An array, an unmeasured cell or an untracked polygon-only
route has no known length; a direct join contributes zero. Points and `radius` are
microns, and every length and position a materializer computes is snapped to
the grid with `snap`, so floating-point noise never becomes a different cache
key. A materializer's `properties` map passes through the store and
`Session.materializers()` in declared units. The binding does not infer
planning data from `radius`, `width`, `route_spacing` or any other parameter. `gf.materialize_routes(routes)` is the batch entry point: it imports the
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
them, checked (`gf.UnplacedError` otherwise), so a pass that reads across spines
(`place_crossings`) sees every route. `materializer` is `None` (the built-in
sweep of each spine's own profile, which links its two ends), a serializable
config dict, a configured or declared materializer (run through its `.place`),
or any `(c, spines) -> leftovers` callable such as a `chain` of passes; anything
else, or a `spines` argument that is not spines, is a `TypeError` (a placed
`Route` included: the error names its `.spine`, the way to place the same
polyline again). The passes, `chain` and `place` refuse it the same way. A spine of no
length is not materialized: its two ends are linked. When the materializer
records no links at all (one that calls `gf.extrude` or `add_ref` itself), the
driver records each route from geometry instead: coincident ports among the
placed cells and the spine's ends, each spine taking the placed cells whose
ports lie on it (within 0.01 µm). A spine is planned separately, e.g.
`gf.Spine(gf.route_spine(p1, p2, waypoints), p1, p2)`. It returns `list[gf.Route]`.

`gf.routing` exposes **planners** that compute paths without placing geometry.
The Manhattan, loopback, sharp shape, A* and Dubins algorithms live in
private planning modules below the placement adapters. They need neither
factories nor a destination component. The directional Manhattan kernel
checks port headings, intersections and ordered bend footprints on the
project grid. Its equal-arm scalar backbone remains the implementation of
`route_manhattan`. The shared A* and Dubins searches distinguish infeasible
connections from invalid settings; the gdsfactory9 adapters retain their own
error and result contracts.

The public planning namespace is **`gf.plan`**. Pass an ordered sequence of
`(start, end)` ports and explicit geometric kwargs (`bend`, `separation`,
`width`, `radius`, `start_straight`, `end_straight`, `sbend_max_offset`,
`waypoints`), plus optional `properties=mat.properties` defaults (explicit
kwargs always take precedence). A planner returns a list of
`Spine | ErrorSpine` in the same order with the original port objects,
including when the search runs backwards. Only the explicit, pure
`gf.plan.sort_ports(pairs)` independently sorts the two banks to make new
connections. Configuration and programming errors raise. An infeasible
connection remains in its own slot for inspection or retry.

- `manhattan` accepts `bend` as a scalar, ordered `(entry, exit)`, or handed
  `((l_in, l_out), (r_in, r_out))` / `{"left": ..., "right": ...}` (falling
  back to `properties["bend"]`, else zero). `start_straight` and
  `end_straight` add clear leads. `sbend_max_offset` (or `properties["sbend"]`)
  permits a centered two-turn Z-step for opposing parallel ports whose lateral
  offset is below that threshold. `loopback` and `manhattan_shape` take `bend`
  and use the larger arm for scalar search.
- `bundle` plans lanes together with `bend`, `separation`, `width`,
  `start_straight`, `end_straight`, `bboxes` and optional axis-aligned
  corridor `waypoints`. `separation` and declared `spacing` are minimum centre
  pitches (3 µm if neither is supplied). The run width is `width`,
  `properties["width"]`, or the widest involved port. Bank boxes extend
  both fans, including with waypoints; they are not general obstacles.
  Corridor vertices and pitch are in integer grid steps. An odd total
  span shifts the lane group half a grid step right of the guide rather
  than rounding individual lanes and changing their pitch.
- `astar` searches a supplied boolean occupancy grid, independently per pair,
  with explicit `bend` (or `properties["bend"]`). Each blocked cell forbids
  the centerline; the caller includes clearance. It checks the final port
  connections as well as the grid path.
- `dubins` uses an explicit solver `radius` or the radius of a circular
  `bend_model` property, never inferring curvature from a footprint.
- `spine` joins ports through authored waypoints. `straight`, `L`, `U`,
  `J`, `C`, `Z` and `V` construct the named shapes. They do not resolve a
  materializer or change an authored shape to accommodate a cell.

Each planner reads only its own property conventions. Missing optional keys
fall back silently. Incompatible shapes warn once per batch and fall back;
invalid supported lengths raise. Each bend arm may be zero, but width,
pitch and model radius must be positive on the active grid.

The earlier `gf.routing.plan` namespace remains for compatibility. Each `plan_*` returns a
`gf.Spine` (or a list of `Spine`s) ready for `gf.route`. `plan_spine` wraps
`route_spine`; `plan_manhattan` and `plan_loopback` wrap the `route_*`
backbones; `plan_straight`, `plan_L`, `plan_U`, `plan_J`, `plan_C`, `plan_Z`,
`plan_V` and `plan_manhattan_shape` wrap the `path_*` helpers; `plan_astar`
wraps `route_astar_waypoints` and connects its grid waypoints to the ports;
`plan_dubins` wraps `dubins_path`, turning each arc into tangent-line corners
(split at quarter turns) for an all-angle bend materializer at the same radius;
`plan_bundle` returns one `Spine` per route from `route_bundle`'s planner.
The underlying legacy helpers remain public where they are: `route_spine` (also
`gf.route_spine`), `route_manhattan` and `route_loopback` return point arrays
in microns; `path_straight`, `path_L`, `path_U`, `path_J`, `path_C`, `path_Z`,
`path_V` and `path_manhattan` return a `Path` whose `.points` can be passed to
`gf.Spine`; `route_astar_waypoints` returns grid waypoints; `dubins_path`
returns segment instructions rather than vertices. These are re-exports of the
same functions available in the individual modules.

`gf.routing` is a submodule of separate files, under gdsfactory's names: `_trans`,
`_smart` (internal helpers), `route_manhattan`, `route_single`, `route_bundle`,
`route_loopback`, `route_quad`, `route_ports_to_side`, `fanout2x2`,
`route_fiber_array`, `add_fiber_array`, `add_fiber_single` — each mirroring
gdsfactory's router of that name, and each implemented one carrying
`@gf._migration.mirrors`. It
carries gdsfactory's routers as convenience calls
over a spine and a materializer. `route_manhattan(port1, port2, radius,
start_straight=0, end_straight=0)` is kfactory's `place_manhattan` backbone in
microns, which goes around collinear ports that face away from each other when
the radius is not zero;
`route_single(component, port1, port2, bend=…, straight=…,
cross_section=…, radius=…, start_straight_length=…, end_straight_length=…,
waypoints=…, steps=…, auto_taper=True)` derives that backbone and materializes
it as a port-ended `gf.Spine` through `gf.route`, and returns that spine as a
`Route`. `steps` (dicts of `x`, `y`, `dx`, `dy`, exclusive with `waypoints`)
are lowered to the polyline's interior, as `route_bundle`'s are. Both routers
take omitted straight and bend factories from the SDK, not a project cell
that happens to share the name. Explicit factory names still use ordinary
name resolution. With
`auto_taper` and a `cross_section`, a port whose width differs from the route's
takes a taper (`add_auto_tapers`) once the route's bend checks pass, and the
route runs from the taper's far port (an end of caller `waypoints` on that port
moves with it). `route_bundle`, `route_bundle_from_waypoints` and
`route_ports_to_side`/`_x`/`_y` have the same `auto_taper=True`: with a
`cross_section`, the bundle is planned between the far ends of the tapers its
ports need, and each returned route starts and ends there, so its `length` and
`instances` leave the tapers out. Without a `cross_section` they place no taper.
Two ports that face each other without room for their tapers raise `ValueError`,
and a route that does not fit leaves no taper behind. `route_astar` plans its
own spines and places no tapers, and `route_fiber_array` places its own before
it calls `route_bundle`. The `Route` holds
the `gf.Spine` it covers (`route.spine`) rather than being one, so a placed
route is not mistaken for work still to place. It carries the placed
`instances` and `n_bend90`, forwards the spine's `points`, `start`, `end`,
`uniform` and `to_dict()`, and has gdsfactory's
`backbone`/`start_port`/`end_port` names for `points`/`start`/`end`.
Its `length` is the spine's, in microns; `route_length` is the length
gdsfactory's route reports (kfactory's area/width length in database units for
a manhattan route, microns for `route_dubins` and `route_bundle_all_angle`).
The edge-coupler loopbacks use the SDK Euler bend and straight factories;
the loop mirror also uses the SDK straight. Routing and parameter encoding
map an undecorated SDK implementation to its public cell wrapper. Only a
bare user callable needs decorating: registering a second SDK cell during
routing would change subsequent short-name lookups.
The rectangular wire routers `route_single_electrical` and
`route_bundle_electrical` take the profile layer and width from its first
designated core, not a leading auxiliary band. Explicit single-wire layer
and width and bundle width overrides take precedence. `route_single_electrical`
without a `cross_section` reads a missing layer or width from `metal_routing`,
and reads a `None` straight length as zero. They extrude without ports so
existing component terminals, links and mirrors stay in place.

A route on a non-electrical profile that touches a port but leaves it more than
0.001 radians away from the direction the port faces raises `ValueError` before
anything is placed, in `route_single`, `route_bundle` and
`gf.routing.plan.plan_bundle`, for `waypoints`, `steps` or a taper that takes
up the whole first leg. `start_angles` skips the check at the start port and
`end_angles` at the end port. Electrical routes are not checked.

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
`radius` uses a built bend's declared radius before the shared default), and for an asymmetric cross-section with a single bend
factory accepting `angle` a right-turn bend with `angle=-90` is derived
automatically. For uniform asymmetric runs `route_single` and `route_bundle`
use the start mirror for every piece, choosing the opposite bend before
reflection. They reject incompatible placed ends and a missing bend hand
rather than silently breaking an offset band. A `bend` that accepts
`with_arc_floorplan` is pinned to `True`, so a bend built from a radius is an
arc-floorplan bend. A bend is otherwise a black box: the router reads its two
ports and nothing else - where each port is and which way it points - so the
cell may be an arc, a squared corner with no curve at all, an imported cell, or a
cell whose ports do not sit on its own centreline. From the two ports it derives
the distance from each port to the crossing of the two port lines: how much of
that leg the bend consumes. For a circular arc that distance is `R·tan(angle/2)`,
the geometric tangent length, which is why the radius looked like the quantity to
plan with, while `wire_corner` consumes half its width and has no tangent to
anything. `radius` is therefore a construction argument: when the route places
its own bend, it is forwarded to the bend factory and enters no computation, so a
fixed cell that takes none plans with its own ports whatever radius the caller
passes (with an opaque `config` there is no bend cell to measure, so the route's
`radius` is the plan). A built bend (a
`Component`, not a factory) is placed as built: the materializer takes that cell
itself, so a caller may hand in a bend built at a different radius than the
route's without it being rebuilt. The built-in routers pass live factories
and their bound keywords to the planner rather than encoding and resolving
references as a serialized config does. A bend factory is still built at the
route's `radius`. A bundle measures both hands once per distinct start
domain and profile, checking compatibility with each domain; the choice of hand
and reflection remains per spine. The cell that is placed is the one that
was measured, so the plan and the geometry agree by
construction, a bend whose ports reach past the requested radius is not refused,
and a cell may draw **beyond** its ports - the enclosure a joint needs - without
moving anything the router computes. Before placement, both routers check the route's `radius` against its
cross-section's `radius_min` and raises gdsfactory's `ValueError` when it is
smaller, unless the bend is bound with `allow_min_radius_violation=True` or
declares no radius (a `wire_corner`, `radius=None`). The check runs in the router, not only in the bend's body, because a
cached bend returns without running its body. The built-in Manhattan
materializer expects perpendicular cardinal ports, each ahead of the crossing of
their lines. The two distances may differ, as for a cell with a taper built into
one end. Automatic single routing first tries direct, L, Z and U paths
for asymmetric footprints. The first leg pays the incoming arm, the final
leg pays the outgoing arm and shared legs pay the previous exit plus the
next entry. Equality fits without a zero-length straight. Reflection changes
the selected hand, not travel order. Reverse search exchanges hands and arm
order. The scalar fallback and joint bundle search reserve the longest
arm. Strict placement reports the leg, actual exit and entry charges and
signed remainder when transformed ports overlap. Partial passes instead
leave the unfitted corner for another pass. Placement
aligns that crossing with the spine corner and trims each adjacent straight by
its own port's distance, independent of the cell origin. Geometry enters a route in one other place and
only there: a route that must avoid something is a separate pass, and
`routing/obstacles.py` turns a component into obstacle boxes and a grid from the
**placed** cells - a bend's real bounding box or polygons, not the leg its ports
reserve - which only a geometry-aware router (`route_astar`) reads. The routers
that place bends and straights import none of it.
The built-in uses the same bend planner as `place_bends_at_corners` and
`place_bends`. The routers and `bends_and_straights` choose the larger of
10 µm and the profile minimum unless a radius is specified. An explicit
route profile takes precedence over the start port's profile; otherwise a
bundle reserves the largest default across its starts for the shared
floorplan. Direct materialization chooses per spine. Synthetic ports on
bare, unprofiled points do not impose a strip minimum on custom bends.
The common planner checks each selected bend's declared radius, including
a distinct right turn, against that profile. A sharp `wire_corner` has no
radius even if given the ignored argument; `allow_min_radius_violation`
opts out. An undersized bend leaves the whole spine for a later pass in
the standalone APIs and raises before any lane is placed in the built-in.
The planner checks that the transformed exit faces along the outgoing
leg and bounds each remaining run by the actual transformed ports. If a
bend overruns a leg or overlaps its neighbour, the two standalone passes
return the untouched spine; the terminal built-in raises before placement.
On a single-profile spine the materializer aligns each straight by its
ordered input port, not its local origin. Its two opposing cardinal ports
must span the requested run on the grid. A single terminal is invalid; only
a portless polygon run assumes local endpoints (0, 0) and (length, 0).
The builtin pass plans all runs and corners before adding any of them.
`route_single` measures auto-tapers off the destination, then attaches those
same cells and records the real joins only after the builtin plan succeeds.
This does not roll back arbitrary user materializers.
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
the same builtin plan as `route_single` validates all lanes together before
placing any. A
`cross_section`, or a `layer`/`width`, gives the metal polygon (a `width` or
`route_width` given with a `cross_section` overrides its width, as gdsfactory's
`get_cross_section(cross_section, width=route_width)`), and a route adds
no ports; `route_quad` is a
quadrilateral polygon (gdsfactory's `manhattan_target_step` changes nothing
there, so it is removed and warned about) and skips a quad whose corners
collapse to a line, while still recording the connection; `route_south`
auto-tapers its ports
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
`route_bundle` call (with an optional loopback). Each fiber port takes the
name of the device port its route reaches. The routed names retain the
selected device order after exclusions. Sorting can reorder either end of
the bundle, so gdsfactory10 matches the actual route endpoints after any
tapers and uses their indices to recover the original ports. A fiber
route without a unique grating match raises `ValueError`. This corrects
gdsfactory9's list-order pairing in optical arrays, including
`grating_coupler_tree`. On the default tree, the symbol and layout both
label the south row `o4, o3, o2, o1, o8, o7, o6, o5` from left to right.
Electrical pad rows use the same endpoint matching. The router takes the
placed device instance so the routes and the unselected ports link to its
terminals in the parent circuit. Explicit `bboxes` and the device bounds
used by `avoid_component_bbox` are in microns and snap to the active
project grid before lane planning.
Built-in component cells import `gdsfactory.routing` as
`import gdsfactory.routing as routing` so their factory fingerprints include
the routing submodules whose symbols they call.
`force_manhattan` shifts a grating row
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
`add_edge_couplers` is gdsfactory10's own container, the facet counterpart of
`add_fiber_array`: it centres the component on the origin between a west and an
east facet `width` apart and routes each selected port (the optical ones by
default) to an edge coupler on the facet it faces, with the coupler's facet
port on the facet line; west couplers are mirrored. The couplers of a facet are
`pitch` apart in the order of the ports, centred on the middle of them, and the
row moves by the least that leaves each port straight or two bends from its
coupler. With `facet` ("west" or "east") every port goes to that facet: those
facing another way are led over or under the component, and keep `separation`
from its corners although a bend cuts them. It plans all lanes of a facet
before it places them, `separation` apart and from the bounding boxes of the
component and the couplers. Beside the component, lanes run as close together as
its ports until their first bend. Each facet port takes the name of its device port
and the ports not selected are exported unchanged. It raises `ValueError` when
a port or the coupler is not as wide as the cross-section, when a port faces
neither facet and no `facet` is given, and when the component, routes and
couplers do not fit in `width`, naming the width that does. Passing
`materializer=` (mutually exclusive with `bend`/`straight`) places all planned
spines in one `gf.route(c, spines, materializer)` batch call and reads the bend
leg reserve from `radius`, else `materializer.properties["bend"]`, else the
cross-section radius.
`add_fiber_array_group` is gdsfactory10's own container for several components
on one fiber array. It places them in a `row` or a bottom-to-top `column`,
`spacing` apart including the lanes around them, and routes each selected port
(the optical ones by default) to its own grating south of the group. The
gratings are `pitch` apart, in the order of the components, centred on the
middle of the lanes; the row of gratings moves by the least that leaves each
lane straight or two bends from its grating. Lanes leave a component on one
side, southward in a row and eastward in a column: ports facing another way are
led around it, clear of the corners that their bends cut. All lanes are planned
before anything is routed, so none cross, and they keep `separation` from each
other and from the bounding boxes of the components and gratings; beside a
component they run as close together as its ports until their first bend. Port
`p` of component `i` becomes the fiber port `{i}_{p}`, and the ports not
selected are exported under the same prefix. The loopback takes one more
grating at each end, `loopback1` and `loopback2`. It raises `ValueError` when a
component has no port to route, when a port or the grating is not as wide as
the cross-section, and when the pitch is too small, naming the one that fits.
Passing `materializer=` (mutually exclusive with `bend`/`straight`) places all
planned spines including the loopback in one `gf.route(c, spines, materializer)`
batch call and reads the bend leg reserve from `radius`, else
`materializer.properties["bend"]`, else the cross-section radius.
`add_pads_bot`/`add_pads_top` place a pad row and route to it through
`route_fiber_array`; a pad that exposes a **pin** instead of a `pad_port_name`
port routes through the pin's port facing the component and the one facing the
fiber. `add_pads_top` selects ports on the original device, reflects its
instance for the south-facing router, then reflects the completed row.
The pads end up above the device and the device retains its orientation;
passing south-facing ports emits a `GdsfDivergenceWarning`.
When `auto_taper=True`, electrical pad rows measure the clear gap between
the closest route endpoints after auto-tapering and reserve at least twice
the sum of route width and separation so nearly aligned contacts have room
for a dogleg, attaching pad tapers at the final row position;
`auto_taper=False` keeps the unadjusted row spacing.
They take every `route_fiber_array` argument they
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
when `bend` accepts `angle` — so asymmetric runs keep one reflection
throughout, while symmetric runs may reflect a single bend on a right turn),
placing the named pcells by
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

`Component.get_netlist()` and `write_netlist()` keep routed pairs in `nets`
without using `connections` to move separated ports together. They check
whether placed ports touch and face one another, assuming contact if a port
cannot be resolved. `gf.read_circuit(name)` projects a file without child port
geometry. Its `get_netlist()` and `write_netlist()` preserve absolute layout
placements even for pairs that actually abut: a `connections` entry is only a
fallback for a key instance without a layout placement on a net without
layout route edges. Neither path infers new nets from placement.

`instance_namer` (for example `SmartNamer(function_namer)` or `CountedNamer`,
named as gdsfactory's: `straight`, `straight2`, ...) renames the instances in
`instances`, `placements`, `connections`, `nets` and `ports`; `None` keeps
gdsfactory10's names. `component_namer` (for example `function_namer`, the leaf)
renames each instance's `component`; `None` keeps the fully qualified name
(a leaf is lossy). Both `None` defaults are deliberate
divergences (see the *Netlists keep gdsfactory10's names and exact floats* divergence
page). `component_names` (`"fqn"` or `"leaf"`) is gdsfactory10's own switch for the same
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
cell's gdsfactory10 name); only cells with instances are reported and each is shaped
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

The component readers (`gf.read_gds`, `Component.read` and the import
helpers) reject GDS and OASIS files with a different physical database
unit before exposing any component or running post-processing. Coordinates
are integers on the active project grid; the readers neither change that
grid nor rescale foreign coordinates. Use a project with matching
`Technology.dbu` or rescale the file before importing it.
The GDS user-unit display convention does not change the physical grid.

`rename_duplicated_cells` and `skip_new_cells` select KLayout's conflict
resolution against cells already in the target layout; gdsfactory10 reads each file on
its own, so they are dropped with a `GdsfDivergenceWarning`.

### Layout utilities (Python)

`labels.write_test_manifest` writes one CSV row per `kfnetlist` instance.
The bounding box centre and the JSON `ports` map use the parent layout's
micron coordinates. Each entry carries the placed port's centre, width
in microns, orientation in degrees, type and cross-section name. An array
uses one-based `name_row_column` keys to distinguish repeated port names.
A row without a reference has blank coordinates and an empty port map.

`labels.find_labels` and `labels.write_labels` read a layout file's labels
through the whole hierarchy: a label inside a referenced cell gives one row per
placement (every array element included), at its micron position in the top
cell. A file with several top cells gives the labels of each. The angle is
always 0.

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
whose saved rows override the packer's slot. The number in `name` counts over
all bins; gdsfactory9 restarts it in each bin, so there a repeated component can
take a slot from an earlier bin and overlap its neighbours. A child larger than
`max_size` raises `ValueError`. gdsfactory10 does not write
`info['text_label']`, as a child is an immutable store cell.

`gdsfactory.gpdk.simulation_settings.si`, `sio2` and `sin(wav, wavelengths,
refractive_index)` interpolate the index over the given table (the gpdk table
by default) and raise gdsfactory's `ValueError` outside its range.

`add_settings_label(component, reference, with_yaml_format=False)` writes the
reference cell's settings as `settings={json}`, or as YAML with
`with_yaml_format`, at the reference's centre. `add_electrical_pins` picks the
pin and label layers from the maps keyed by port layer when given, else the
defaults; `pin_type` is dropped with a `GdsfDivergenceWarning`, as the stored
pin record is `(name, ports)` and nothing reads a DC/RF tag.

`get_point_inside(component_or_instance, layer)` returns a float64 point in
microns strictly inside the requested layer, including stroked paths and
placed geometry. An instance read includes only that placement, in its
parent's frame. A layer-filtered flatten skips unrelated subtrees and reads
exact contours with their own holes, without a layer-wide union or any
change to the source.

The point is the mean of the distinct vertices of the largest positive-area
horizontal trapezoid across the polygons, excluding holes. The sweep splits
self-crossing walks at intersections and uses nonzero winding. It interpolates
in microns rather than using the kernel's integer trapezoid decomposition:
rounding a crossing to DBU can close a narrow interior or put the point on
an edge. Coincident crossings allow for roundoff in both coordinates so a
rotated line does not acquire area. A layer without positive area raises
`ValueError`.

`remove_shapes_near_exclusion(component, target_layer, exclusion_layer,
margin, remove_entire_shapes=True, flatten=True)` returns a copy with the
target-layer shapes near the exclusion layer removed. The halo is the
exclusion polygons (from the flattened hierarchy) grown by `margin`. With
`remove_entire_shapes` the merged target shapes that overlap the halo are
dropped whole; otherwise the halo is cut out of them. Without `flatten`, the
shapes of child cells are kept. `get_polygons` drops `smooth` with a
`GdsfDivergenceWarning`: there is no smoothing primitive.

Path and component transitions pair all cores in profile order. Only
auxiliary bands pair by layer and occurrence. Unmatched bands are skipped;
a spare core never consumes a same-layer auxiliary. Default path port
names count input cores first, then auxiliaries, reserving the numbers
of skipped bands. Explicit port maps and section pairs use the original
band indices. `taper_cross_section` preserves all cores and remaps their
indices when excluding layers. The doped meander measures loopbacks
using the profile's scalar layer and width.

A component transition keeps its endpoint profiles on the path spine.
A path transition instead places a port on each selected strip. For
a core whose sampled span matches the endpoint, its whole profile moves
into the port frame. All bands translate together, and the selected core
trades places with the first designated core (including simplification
tolerances) so scalar layer and width name that strip. The port origin
for an odd multiband core uses the lower middle grid line: translating
by half a DBU would move the other edges off grid. An isolated strip
keeps its measured midpoint. Auxiliary ports and changed sampled spans
report just the measured strip. Both APIs mirror an asymmetric input
according to the profile at that port, so a straight connected by its
start continues the bands on the same side.

A strip without a partner, and each core of a pair on two layers, follows
`unpaired` in both APIs: `"tip"` sweeps it to or from a tip `tip_width` wide
around its own centre, `"drop"` leaves it out, `"error"` raises, and None (the
default) leaves it out with a warning that names the layers. With `"tip"`, a core
whose partner is on another layer first pairs with a leftover band on its own
layer, so silicon that goes on as an auxiliary band under nitride is not pinched.
A tip has no port. The two cores share the port names of their pair, and output
strips that start from a tip are numbered after the input bands. In explicit
`section_pairs` a None is a tip, and unlisted bands are skipped without a warning.

`gf.path.extrude` and `extrude_transition` drop `all_angle`: there is one
`Component` type, which holds all-angle geometry. `extrude` drops
`register_cross_section`, which gdsfactory 9.51 does not read either. On a
closed path (endpoints within 1e-6 DBU) `gf.path.extrude` raises `ValueError` unless `width_function` and
`offset_function` give the same band offsets at the first and last sample.

`from_yaml` and `cell_from_yaml` give each composed instance its netlist name
and then call `label_instance_function(component=, instance_name=,
reference=)` for each; `None` is `add_instance_label`, which writes the name at
the reference's centre on `LABEL_INSTANCE` ((1, 0) when the active PDK has no
such layer), and a callable that draws nothing disables the labels. A
`.pic.yml` connection's array indices (`src_ia`/`src_ib`/`dst_ia`/`dst_ib` of
`make_connection`) pick the element ports `ports[name, ia, ib]`, so the
connection moves the source array or instance until that element meets the
destination.

`add_pin_path` writes a directed, width-bearing path from inside to outside,
not just its rectangular footprint. Polygon queries still see its stroke.
`add_ports_from_siepic_pins` reconstructs the midpoint, width and heading
of each path, including diagonal directions, using the requested port type.
A matching same-name port already present from metadata retains its profile;
a conflicting marker or directionless path raises `ValueError`.

`add_pin_rectangle` centers its marker on the port; `add_pin_rectangle_inside`
puts the outer edge at the port and extends the full pin length inwards.
Both walk the rectangle perimeter in the port's local frame before rotation,
so the boundary never crosses itself.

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
rectangle on the pin layer, as gdsfactory10 has no separate box shape.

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
a port; gdsfactory10 runs the body its code describes.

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
(it is never a gdsfactory10 dependency). `lyrdb`, `l2n`, `technology` and a
non-default `file_format` apply to the `"klayout"` target only; another target
ignores them with a `GdsfDivergenceWarning`. gdsfactory's `markers`,
`save_options`, `library_save_options` and `use_libraries` are KLayout objects
and KCLayout libraries gdsfactory10 does not have, and are dropped with a
`GdsfDivergenceWarning`.

`gf.klayout_sync(component, *, keep_position=True, lyrdb=None, l2n=None,
technology=None, file_format="gds")` writes a component to
`gdsf-klive-<pid>.<file_format>` in the temporary directory (a path is sent as
is) and sends gdsfactory's Klive message, one JSON line, to `127.0.0.1:8082`: `gds` and
`keep_position`, plus `lyrdb` and `l2n` as absolute paths of existing files (a
missing file is `ValueError("<path> is not a File")`) and `technology` when
given. `file_format` is `"gds"` or `"oas"`; the `"gds"` default is a
deliberate divergence (gdsfactory10's GDS writer is its reference stream), where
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
`gdsf-render` directly from the native hierarchy. Each component library
resolves single and array references by name in its own cell arena and
recomputes subtree bounds, never using store IDs as indices. File input resolves bridged
walks before rendering; only the additional notebook layout payload needs
GDS serialization of a component. With `show=False` (or
`out=`), they return the PNG as `bytes`; otherwise they return a rich `_Png`
carrying `_repr_png_`/`_repr_html_`, so a notebook cell ending in `c.plot()`
shows the picture through the ordinary rich-output protocol, and a plain REPL
prints `<PNG widthxheight>`. There is no eager `IPython.display` call. The rich
`_Png`'s bundle (`_repr_mimebundle_`) also carries
`application/vnd.gdsf.layout+json`: the drawn layout's GDS bytes (base64) and
the render options, which the gdsfactory10 notebook pane draws with a layer selector; a
layout over 4 MiB rides as the picture only, and other front ends ignore the
type. A `Component` is its own picture: its `_repr_mimebundle_` is the bundle
`plot(component)` gives, so a notebook cell ending in a bare `c` shows the
layout, and a render that fails falls back to the plain `repr`. The layout is drawn flat: `plot` takes `layer_views` and a
`layer_stack` (both defaulting to the active PDK's); the stack sets only the
`mesh_order` draw priority, and both ride in the render options, but no `three_d`; the extruded 3D view is not part of this package.
A drawn layer that the technology's layer map names but no view styles gets a
bare view under the map's name (the first name, where the map aliases a
layer), so every named layer reaches the render options by name.
Each plot selects the technology once. Resolving named and derived stack
layers reuses that selection without repeating source discovery.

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

The extension ships a PEP 561 type stub package,
`python/gdsfactory/_gdsf/__init__.pyi` (with `kernel.pyi` for the `_gdsf.kernel`
submodule), generated from the Rust signatures, and a
`python/gdsfactory/py.typed` marker. Both are
copied into every wheel next to `_gdsf.abi3.so` (native and Pyodide), so
`Component`, `Instance`, `CrossSection`, `Port`, `Ports`, `Session`,
`Info`, `Settings` and the free functions are typed in an editor or under a
type checker.

The stub is produced by maturin's PyO3 introspection: `maturin generate-stubs`
reads the `.pyo3i0` section that `pyo3/experimental-inspect` (the crate's
`stubs` feature) emits, and writes the `python/gdsfactory/_gdsf/` stub
package. It is **committed**;
the code and the stub change together. Because PyO3's introspection cannot see
through the `numpy` crate's array types, `scripts/pyi-numpy-types.py` restores
those annotations (`numpy.typing.ArrayLike`, `NDArray`) after generation.
The same step reads the methods and properties installed by `_component.py`
from its syntax tree, adding signatures that PyO3 cannot see, and supplies the
missing getter type (`Never`) for the write-only `display_name` setter. The
Rust layer extractor advertises all four input forms: pair, integer, name and
`LayerValue`.

Public Python modules declare `__all__`. These lists describe wildcard exports,
not every import used internally. Migration-only modules export nothing;
explicit lookups still explain removed names. The export regression imports
each public module and resolves every listed name.

The `cell` and `xsection` decorator overloads use parameter specifications
to carry the factory's arguments and protocols to describe the metadata
attached by the decorator. A directly imported factory therefore retains its
signature. The lazy `gf.c` lookup exposes a common cell protocol for dynamically
named factories, not per-name argument lists. Categories and non-cell helpers
have explicit type-only imports so they do not force eager runtime imports.

From the repository root:

```sh
# regenerate python/gdsfactory/_gdsf/ from the Rust code
uv run maturin generate-stubs --out python --features stubs
uv run python scripts/pyi-numpy-types.py
# a stale stub then shows up as a diff
git diff --exit-code -- python/gdsfactory/_gdsf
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
with maturin (x86_64 and aarch64 manylinux Linux, aarch64 macOS,
x86_64 Windows) and uploads them to PyPI with `pypa/gh-action-pypi-publish`,
authenticated by OIDC through the `gdsfactory` project's PyPI Trusted Publisher
registration for this workflow and the `pypi` environment. Any other tag fails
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
defining gdsfactory9's names gdsfactory10's way. A name with no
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

`gf._removed` records the names gdsfactory10 deliberately dropped. `MigrationError`
subclasses `ImportError` — deliberately not `AttributeError`, which the import
machinery converts to a generic `ImportError` and would swallow — and a module
with removals exposes a PEP 562 `__getattr__` that consults `module_getattr`.
`gf.config` is the first user: gdsfactory10 has no global config, so `gf.PATH` and the
rest of `gf.config`'s path surface raise a `MigrationError` rather than a stub. `gf.CONF` is the one exception: a permissive
compatibility namespace that stores what gdsfactory code sets and hands it back,
warning once per name, while gdsfactory10 itself never reads it. A name never set reads
back as `None` without raising, so `getattr(gf.CONF, name, default)` returns
`None`, not `default`, and the read warning says so — after the rename gdsfactory10
*is* the `gdsfactory` package, so an existing PDK's
`from gdsfactory.config import CONF` must import. gdsfactory's CLI,
KLayout installers and script watcher are removed the same way — gdsfactory10 has its
own command line and its app owns the
watcher — registered in
`gdsf/install.py` and `gdsf/watch.py`. The command line itself is a separate
distribution, so this package has no `cli` module. The refused
namespace stubs `gf.kf` and `gf.kdb` raise a `MigrationError` for every name
except the **simple klayout value types** `gf.kdb` provides as a compatibility
tier:
`Box`/`DBox`, `Trans`/`DTrans`, `Point`/`DPoint` and `Polygon`/`DPolygon`
return lightweight values, while the engine types (`Region`, `Layout`, `Path`,
…) still raise. Geometry is tuple- or list-compatible; boxes order their
corners. `Trans` and `DTrans` are distinct from native `Instance.dtrans`.
Their `angle` counts counterclockwise quarter turns modulo four, `rot`
includes the mirror bit, and `disp` stores integer DBU or floating-point
microns respectively. Two positional numbers select translation for
`Trans` unless the second is a boolean. For `DTrans` two integers select
rotation and reflection, and doubles select translation. Explicit `x=` and
`y=` always translate. Applying a simple transform to a matching point
or to `Path` mirrors about x, rotates, then translates. Path tangents
follow the same linear transform. Native placement angles remain degrees
and native displacements remain microns.

The refused kfactory class stubs keep
gdsfactory's identities: `gf.Pin`, `gf.DPin`, `gf.kf.DPin` and
`gdsfactory.typings.Pin` are one object (kfactory's `DPin`), and `gf.kf.Pin`
(kfactory's integer `Pin`) is a separate one;
`gf.kcl` provides read-only `dbu`, `to_dbu` and `to_um` for the build.
`Component.kcl` stays bound to the component's own grid. The facade also has
`metadata_for(name)`, which extracts
the `tags` a kfactory provider carries onto the definition and warns, once per
provider, with the gdsfactory10 spelling (`@gf.cell(tags=...)`, `@gf.model(cells=...)`,
a native anchored symbol, ports from the layout) for every other field;
assigning `gf.kcl.dbu` raises and points to `Technology.dbu`.
The
mirrored tree is scaffolded: each gdsfactory module has a `gdsfactory` module that
re-exports the name from `_gdsf` where one exists and marks the rest `@stub`. The subpackage `__init__.py` files re-export from their siblings. The root `__init__.py`
re-exports gdsfactory's surface (above). Every `__init__.py` is re-exports only
(enforced by `test_init_reexports.py`): `cell` lives in `_cell.py`, where
gdsfactory defines it, and the gdsfactory10-only machinery in one-concern private
modules that import downward only — `_fingerprints` (the import hook),
`_session` (the store), `_params`, `_resolve`, `_xsection`, `_materializer`,
`_routes`, `_realize`, `_write`, `_show`, `_circuit` and `_component` (the
methods attached to `Component`); the generic technology is `gpdk/tech.py`.

## Argument divergence (`gf._migration`)

A callable that mirrors a gdsfactory one and is actually implemented carries
`@mirrors(<gdsfactory path>, alternative=…, pending=…, removed=…, review=…, type_divergence=…, adds=…)`.
No gdsfactory10 Python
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
diverges from gdsfactory9's to a short note for review (accepted without
runtime warning). `adds` names the gdsfactory10 parameters gdsfactory does not
have; together the keys classify every parameter, and `gdsf-mirror`'s check
fails on one with no disposition (see `specs/gdsf-mirror.md`). `gf._migration`
also exports frozen `typing.Annotated` markers (`MirrorCategory`, `MirrorAdded`,
`MirrorPending`, `MirrorRemoved`, `MirrorAlternative`, `MirrorReview`,
`MirrorTypeDivergence`) so mirrored signatures carry each parameter's category
inline alongside Google-style docstrings. The keys are the
mirror ledger's words. The ledger reads inline `MirrorRemoved` arguments
on component wrappers and implementations that reject them directly rather
than using the `@mirrors` keyword filter.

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

Static selection uses the same graph as project discovery. A package's
`tech.py` takes priority if it binds `TECH`; otherwise immediate modules
including the initializer participate. A direct re-export retains the original
owner. Nearest declarations terminate traversal. Without one, follow reachable
imports transitively, deduplicate owners, report competing paths and use
`gdsfactory` only if none is reachable. Only the selected module is imported
for its value. Before its first import the finder caches are invalidated so
an already imported package can acquire a new declaration within one
directory timestamp tick. Errors are not retried or treated as fallback signals.

- Store paths are `<project>/.gdsf/stores/<owner>/`. Factory decorators
  register metadata without opening a store. Sessions are pooled by path.
- `gf.build(library=...)` resolves an explicit owner. A CLI destination
  or `gf.open_store(path)` pins a location, not a process. Nested builds
  publish into one store so references remain self-contained.
- **Component origin store:** `Component.store_path` records the store that
  created the component so `flatten`, `boolean`, `select` and `gdsfactory.show` resolve child
  references in the originating store. After an explicit store switch, a
  hierarchy read reopens the recorded store for that operation only, checks
  its grid and leaves the active destination and factory registrations alone.
  `gdsfactory.show` sends `{library, realization}`
  over the show channel.

A string parameter must be valid UTF-8. If conversion fails, the binding rejects the string before trying to read it as a sequence.

Factory dictionary parameters declare `ParamType::Map`, independently of ordered
sequences. A dictionary with a `kind` key is encoded with the same explicit map
envelope as circuit parameters, so literal data cannot become a reference.
Recorded `.reference` parameters are already encoded and are preserved directly.
Realization and reference-resolution entrypoints decode serialized arguments;
structured and unconstrained arguments passed to a factory wrapper remain literal
Python data. In particular, a nested `xs.to_literal()` dictionary and a frozen
`xs` have distinct keys: the body can distinguish their types. Only a profile
consumer or an explicit decoding step interprets the dictionary as a profile.

The kernel `Bbox` binding exposes KLayout Box-compatible `left`, `bottom`, `right`, `top`, `p1`, `p2`, `to_s`, `str`, and `repr` behavior in addition to `min`/`max`, plus `enlarged(dx[, dy])` and `center()`. `enlarged` clamps to the kernel's `COORD_MIN..=COORD_MAX` contract.

Python `Region.swap()` returns self after mutating both regions. Python `Region(...)` accepts a `Polygon`, `Contour`, `Bbox`, `Region` or polygon sequence; a copied `Region` keeps its raw/merged state, and empty or zero-area `Bbox` inputs (`width == 0` or `height == 0`) contribute no polygon (matching KLayout). Python `Region.to_s()`/`str()`/`repr()` serialize raw polygons using KLayout canonical contour orientation (outer clockwise, holes counter-clockwise, starting at the lowest-y/leftmost vertex).

Python `Polygon.to_s()`/`str()`/`repr()` use KLayout canonical contour text (outer clockwise, holes counter-clockwise, lowest-y/leftmost start). Python `Polygon` also has `bbox()`, `inside(point)`, `moved(dx, dy)` and `is_box()`. `inside(point)` includes outer and hole boundaries and excludes strict hole interiors (matching KLayout's `Polygon.inside`, equivalent to `contains(point)`). `moved(dx, dy)` delegates to `gdsf-kernel`'s checked translation and raises `ValueError` if any translated vertex overflows or leaves `COORD_MIN..=COORD_MAX`, rather than wrapping.

Python `Edge` exposes thin wrappers for `gdsf-kernel`'s `intersects(other)`, `overlap(other)`, `intersection_point(other)` and range-checked `moved(dx, dy)`. `overlap` is a kernel convenience (not present on KLayout's `Edge`) returning the canonical collinear overlap edge or `None`. `intersection_point` returns the exact shared point on touches, KLayout's endpoint choice on collinear overlaps (minimum x/y for axis-aligned overlaps, `other` endpoints on `self` then `self` endpoints on `other` for diagonal overlaps), and the nearest integer with half-way ties rounded down on crossings. Deliberate differences from KLayout: incidence is exact (`orient2d == 0`), so a zero-length edge only intersects a sloped segment when its point lies mathematically on that segment (KLayout accepts points within a grid tolerance); interior crossings use exact 256-bit widened integer arithmetic across `COORD_MIN..=COORD_MAX` rather than floating-point division; and `moved(dx, dy)` rejects out-of-range translations with `ValueError` rather than wrapping.
