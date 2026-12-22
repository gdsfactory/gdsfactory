# KLayout `Region` API audit

The table maps every public name in KLayout 0.30.14's `klayout.db.Region` (216 names from the public Python API) to its implementation in `gdsf-kernel` / `gdsfactory._gdsf.kernel`. Coverage labels:
- **covered** — implemented and checked against the public KLayout Python API and/or Rust tests.
- **constant** — enum/constant exposed on `Region` and accepted by the corresponding methods.
- **partial** — implemented with a named remaining difference (to improve).
- **blocked** — exposed but raises `NotImplementedError` because it requires a non-kernel model (layout/cell, netlist, compound-operation node).

The reproducible public-API differential harness is `bench/kernel_region_oracle.py` (never reads KLayout source); current result: 0 unexpected mismatches across randomized rectangle booleans/selectors, Bbox `left`/`bottom`/`right`/`top`/`p1`/`p2` accessors, fractional-magnification/orthogonal-rotation ICplxTrans rounding, mutating `insert`/`clear`/`assign`/progress/property no-op/`not_with` return-object identity, deprecated `size()` count overload, deep/shallow copy of `Region`, vector overloads (`move`/`moved`/`size`/`sized`/`size_inside`/`rasterize` accepting tuples/lists or x/y objects), zero-size no-op, one-axis Minkowski/erosion fixtures, and incremental size ceiling-step fixtures, Delaunay raw-mode/refinement fixtures, smoothing curve fixtures, DRC fixtures (including zero-distance, positional property_constraint options, and two-layer/single-layer opposite and rectangle filters), rounded corners, matrices, invalid self-intersecting polygons, per-contour hole perimeter rounding, split/andnot list returns, overlapping count-range filtering and default corner/edge-touch merge coherence including hole-bearing components, with 25 known-partial sharp-corner/small-radius sizing differences tracked separately. The benchmark harness is `bench/kernel_region_bench.py`; `bench/` scripts are run manually in an environment with KLayout installed.

| Operation | Status | Evidence / note |
| --- | --- | --- |
| `All` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `AlwaysIncludeZeroDistance` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Concave` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Convex` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `DifferentPropertiesConstraint` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `DifferentPropertiesConstraintDrop` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Euclidian` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `FourSidesAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `IgnoreProperties` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `IncludeZeroDistanceWhenCollinearAndTouching` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `IncludeZeroDistanceWhenOverlapping` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `IncludeZeroDistanceWhenTouching` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NeverIncludeZeroDistance` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NoOppositeFilter` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NoPropertyConstraint` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NoRectFilter` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotConcave` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotConvex` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotOpposite` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotStep` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotStepIn` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `NotStepOut` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `OneSideAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `OnlyOpposite` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `OppositeFilter` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Projection` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `RectFilter` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `SamePropertiesConstraint` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `SamePropertiesConstraintDrop` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Square` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `Step` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `StepIn` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `StepOut` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `ThreeSidesAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `TwoConnectedSidesAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `TwoOppositeSidesAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `TwoSidesAllowed` | constant | Exposed as a `Region` class attribute backed by the corresponding kernel enum. |
| `and_` | covered | Alias of intersection. |
| `and_with` | covered | In-place intersection alias. |
| `andnot` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `area` | covered | Verified against KLayout including integer floor rounding on fractional areas and rectangle-restricted overloads. |
| `assign` | covered | Replaces contents with a copy. |
| `base_verbosity` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `bbox` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `begin_merged_shapes_rec` | covered | Returns flat `RecursiveShapeIterator` over merged polygons plus identity `ICplxTrans` (flat kernel has no hierarchy). |
| `begin_shapes_rec` | covered | Returns flat `RecursiveShapeIterator` over raw polygons plus identity `ICplxTrans` (flat kernel has no hierarchy). |
| `break_` | partial | Same as `break_polygons`: horizontal-first vertex-aligned good-location cuts match L/U/box/triangle/hexagon vertex-count fixtures and 117/120 randomized L-shape splits; fine area-ratio decomposition and rare split-axis ties can differ (to improve). |
| `break_polygons` | partial | Vertex-aligned good-location cuts prefer horizontal splits like KLayout and match L/U/box/triangle/hexagon vertex-count fixtures including `U vc=6` and hexagon `vc=3`, as well as 117/120 randomized L-shape splits; fine area-ratio decomposition and rare split-axis tie cases can differ (to improve). |
| `clear` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `complex_op` | blocked | Needs `CompoundRegionOperationNode`; raises `NotImplementedError`. |
| `corners` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `corners_dots` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `corners_edge_pairs` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `count` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `covering` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `create` | partial | Lifecycle no-op. |
| `data_id` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `decompose_convex` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `decompose_convex_to_region` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `decompose_trapezoids` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `decompose_trapezoids_to_region` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `delaunay` | partial | Basic constrained Lawson triangulation returns raw mode; `(max_area, min_b)` midpoint-longest-edge refinement matches KLayout triangle counts/area exactly on triangle/box fixtures including `(100,1)`, `(1000,1)` and `(500,1.2)`; acute/non-orthogonal Chew refinement can still differ in triangle counts (to improve). |
| `destroy` | partial | Lifecycle no-op. |
| `destroyed` | partial | Always false. |
| `disable_progress` | partial | No-op. |
| `drc_hull` | partial | Projection edge-strip hulls match KLayout exactly on L/triangle/diamond fixtures; Square tangent-extended strips match orthogonal and large-radius fixtures but differ slightly at small acute corners; Euclidean uses mode-1 offset with convex-only rounded corners (matches L fixtures exactly) and retains small acute/sharp corner approximation differences. |
| `dup` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `each` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `each_merged` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `edges` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `enable_progress` | partial | No-op. |
| `enable_properties` | partial | No property map in the kernel; no-op. |
| `enclosed_check` | partial | Euclidean verified including zero-distance and two-layer opposite/rect filters; remaining metric/negative caveats as `space_check`; randomized box-pair shielded sweep matches 83/96 inside/overlap checks after midpoint/shielding refinements. |
| `enclosing_check` | partial | Euclidean verified including zero-distance and two-layer opposite/rect filters; remaining metric/negative caveats as `space_check`; randomized box-pair shielded sweep matches 83/96 inside/overlap checks after midpoint/shielding refinements. |
| `extent_refs` | partial | Returns an empty Region (hidden DRC helper; flat kernel has no hierarchy). |
| `extent_refs_edges` | partial | Returns an empty Edges collection (hidden DRC helper). |
| `extents` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `fill` | blocked | Needs a Layout/Cell; raises `NotImplementedError`. |
| `fill_multi` | blocked | Needs a Layout/Cell; raises `NotImplementedError`. |
| `filter` | partial | Accepts a Python callable `(Polygon)->bool` rather than KLayout C++ filter objects. |
| `filter_properties` | partial | No property map in the kernel; no-op. |
| `filtered` | partial | Accepts a Python callable `(Polygon)->bool` rather than KLayout C++ filter objects. |
| `flatten` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `grid_check` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `has_valid_polygons` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `hier_count` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `holes` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `hulls` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `in_` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `in_and_out` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `insert` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `insert_into` | blocked | Needs a Layout/Cell; raises `NotImplementedError`. |
| `inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `inside_check` | partial | Euclidean verified including zero-distance and two-layer opposite/rect filters; remaining metric/negative caveats as `space_check`; randomized box-pair shielded sweep matches 83/96 inside/overlap checks after midpoint/shielding refinements. |
| `interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `is_box` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `is_const_object` | partial | Always false. |
| `is_deep` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `is_empty` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `is_merged` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `isolated_check` | partial | Euclidean/zero-distance/filter and negative fixtures verified; metric wedge/clipped negative caveats as `space_check`. |
| `join` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `join_properties_on_merge` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `join_with` | covered | In-place join alias. |
| `map_properties` | partial | No property map in the kernel; no-op. |
| `members_of` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `merge` | covered | Default joins corner/edge-point touching components into one self-touching contour preserving holes; the `min_coherence` property and `(min_coherence, min_wc, join)` option arguments produce separate components when true, matching KLayout. |
| `merged` | covered | `min_wc`, invalid-polygon NonZero resolution, corner/edge-point touch joining with holes, and `min_coherence` property/per-call options verified against KLayout. |
| `merged_semantics` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `min_coherence` | covered | Oracle differential verified to split kissing corners when true and join when false. |
| `minkowski_sum` | partial | Per-source swept pieces are merged while separate source components remain unmerged like KLayout; convex-source fast path; box/L/triangle edge/trace/polygon fixtures match KLayout counts, areas, and point sets. |
| `minkowsky_sum` | partial | Deprecated alias of `minkowski_sum`; inherits acute-triangle approximation caveat. |
| `move` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `moved` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `nets` | blocked | Needs a LayoutToNetlist database; raises `NotImplementedError`. |
| `new` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `non_rectangles` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `non_rectilinear` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `non_squares` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_` | covered | Alias of difference. |
| `not_covering` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_in` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_members_of` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_outside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `not_with` | covered | In-place difference alias. |
| `notch_check` | partial | Euclidean/zero-distance/filter and negative fixtures verified; metric wedge/clipped negative caveats as `space_check`. |
| `or_` | covered | Alias of union. |
| `or_with` | covered | In-place union alias. |
| `outside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `overlap_check` | partial | Facing-width semantics, Euclidean & Square nested/partial/adjacent/shielded box fixtures and nested triangle shielding (d=10..60) and identical-polygon shielding verified; closest-point midpoint/boundary containment shielding handles nested, identical, and 94/96 randomized overlapping box-pair checks; one overlapping-union shielded configuration, Projection thresholds, and large-distance shielded/partially-shifted containment cases remain partial. |
| `overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `peel` | partial | Flat kernel has no child cells; returns a copy. |
| `perimeter` | covered | Verified against KLayout including per-polygon nearest-integer rounding and rectangle-restricted overloads. |
| `process` | partial | Accepts a Python callable returning Polygon/None rather than KLayout C++ processor objects. |
| `processed` | partial | Accepts a Python callable returning Polygon/Edge/EdgePair/None rather than KLayout C++ processor objects. |
| `pull_inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `pull_interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `pull_overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `rasterize` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `rectangles` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `rectilinear` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `remove_properties` | partial | No property map in the kernel; no-op. |
| `round_corners` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `rounded_corners` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `scale_and_snap` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `scaled_and_snapped` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_covering` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_not_covering` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_not_inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_not_interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_not_outside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_not_overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_outside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `select_overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `separation_check` | partial | Euclidean/negative markers, all zero-distance modes and two-layer opposite/rect filters verified; remaining metric/clipped negative caveats as `space_check`. |
| `size` | partial | Normalized anisotropic offsets, exact offset-line intersections, one-axis positive Minkowski growth / negative shifted-line erosion, and DBU-lattice raw contours; box/L/trap/para/triangle axis fixtures match KLayout. Sharp self-intersecting and concave reflex contours can differ slightly (to improve). |
| `size_inside` | partial | Stepped sizing + intersection with ceiling-rounded per-step targets matches KLayout mode-0/2 step fixtures; complex concave incremental clipping remains to improve. |
| `size_outside` | partial | Stepped sizing + difference with ceiling-rounded per-step targets and zero-step no-op matches KLayout on boxes and 239/240 randomized L-shape step fixtures; one concave mode-0 corner rounding case remains approximate. |
| `sized` | partial | Same as `size` (to improve). |
| `sized_inside` | partial | Same as `size_inside` (ceiling-rounded step targets verified). |
| `sized_outside` | partial | Same as `size_outside` (ceiling-rounded step targets verified). |
| `smooth` | partial | Canonical clockwise scan with span checks matches KLayout on dense curved contours (d=1..20) and 165/176 randomized valid fixtures; some symmetric/extreme-tolerance contours still choose different equivalent vertices (to improve). |
| `smoothed` | partial | Same as `smooth`; curve d=1..20 fixtures verified against KLayout, residual symmetric/extreme-tolerance differences (to improve). |
| `snap` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `snapped` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `space_check` | partial | Euclidean/Projection/Square verified; two-layer and single-layer opposite/rect filter fixtures verified (single-layer emits KLayout-style pseudo edge markers); negative clipped-edge output partial (to improve). |
| `split_covering` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_filter` | partial | Accepts a Python callable `(Polygon)->bool`. |
| `split_inside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_interacting` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_outside` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_overlapping` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_rectangles` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_rectilinear` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_squares` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_area` | covered | Uses KLayout floored integer polygon area equality; verified with `with_area`. |
| `split_with_area_ratio` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_bbox_aspect_ratio` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_bbox_height` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_bbox_max` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_bbox_min` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_bbox_width` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_holes` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_perimeter` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `split_with_relative_height` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `squares` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `strange_polygon_check` | covered | Valid polygons return empty; self-intersecting bowtie/touching/collinear/spike fixtures match KLayout (Negative-winding strange lobes). |
| `strict_handling` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `swap` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `texts` | partial | Returns an empty Region (Texts are not modelled in the kernel). |
| `texts_dots` | partial | Returns empty (Texts are not modelled in the kernel). |
| `to_s` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `transform` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `transform_icplx` | covered | Deprecated alias of `transform` with ICplxTrans. |
| `transformed` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `transformed_icplx` | covered | Deprecated alias of `transformed` with ICplxTrans. |
| `width_check` | partial | Euclidean/Projection/Square verified; negative pseudo-pair output matches KLayout on box/two/notch fixtures (clipped partial); filter caveats as `space_check`. |
| `with_angle` | covered | Exact-angle and `[amin, amax)` range markers verified against KLayout on L-shape and square fixtures. |
| `with_area` | covered | Uses KLayout floored integer polygon area equality and half-open ranges; verified on integer and fractional-area polygons. |
| `with_area_ratio` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_bbox_aspect_ratio` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_bbox_height` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_bbox_max` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_bbox_min` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_bbox_width` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_holes` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_perimeter` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `with_relative_height` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `write` | covered | Flat GDSII debug writer on layer 0/0 in one top cell as documented; holes are decomposed before writing and KLayout read-back preserves the region area. |
| `xor` | covered | Oracle differential verified in local KLayout/public-API harness and/or Rust unit tests. |
| `xor_with` | covered | In-place XOR alias. |

## Known remaining gaps (to improve)

- `size`/`sized_xy`: exact KLayout edge/shift model and corner cutoff fixtures are implemented; randomized sharp-polygon differential still sees small (median ~50 DBU², <1% area) differences where the raw integer offset contour self-intersects and the overlay resolves tiny loops differently. Anisotropic bevel-cap rounding is also approximate on sharp corners (to improve).
- `smooth` vertex selection matches dense curved fixtures (d=1..20) and most randomized contours; a minority of symmetric/extreme-tolerance contours still differ from KLayout's equivalent simplification while respecting deviation `d` (to improve).
- `overlap_check` shielding uses closest-point segment midpoints and now matches nested triangle/box fixtures; large-distance nested triangle shielding and Projection thresholds remain partial.
- `break_polygons` horizontal-first good-location cuts match KLayout on 117/120 randomized L-shape splits, L/U/box/triangle and hexagon vertex-count fixtures; fine area-ratio decompositions and rare split-axis ties can use different pieces (to improve).
- `drc_hull` Euclidean corner approximation and small-radius Square acute-corner rounding differ slightly from KLayout; Projection strip hulls match the tested fixtures exactly.
- `minkowski_sum` convex-source fast path and per-source merging match KLayout geometry on tested box/L/triangle edge/trace/polygon fixtures; extreme acute-pen simplifications remain to be broader-fuzzed.
- DRC option matrix: KLayout positional option order including `property_constraint`, two-layer and single-layer `opposite_filter`/`rect_filter`, `zero_distance_mode` touching/overlapping/collinear/coincident edges, and single-/two-layer negative pseudo markers on box fixtures are verified; clipped negative edges, overlap shielded containment/identical cases, and Square-metric wedge clipping remain partial; projection/extent helpers for hierarchy remain.
- `merge`/`merged` default corner-point joining now coalesces vertex and vertex-on-edge touching components into a single self-touching polygon (verified by oracle corner/edge-touch fixtures and random XOR cases); hole-bearing components preserve their holes when joined; `min_coherence=True` produces separate components like KLayout. The Python bindings follow KLayout's integer-rounded per-contour `area`/`perimeter`/`Edge.length`/`EdgePair.distance` semantics while the Rust kernel keeps exact `f64` metrics.
- `write` matches the documented flat layer 0/0 debug format; holes are decomposed into convex boundaries before writing.
- The blocked layout/netlist/fill/compound APIs above (`complex_op`, `fill`, `fill_multi`, `insert_into`, `nets`) require external Layout/Cell/CompoundOperation models and raise `NotImplementedError`; flat `begin_shapes_rec`/`begin_merged_shapes_rec` iteration is implemented.

## Benchmark snapshot (local oracle venv, 2026-12-19)

Command: `/tmp/gdsf-oracle/venv/bin/python bench/kernel_region_bench.py` on 500 random boxes (100 for the smaller checks), median of repeated runs:

| Operation | KLayout | gdsf-kernel | Ratio |
| --- | ---: | ---: | ---: |
| construct 500 boxes | 0.80 ms | 0.19 ms | 0.24x |
| merge 500 raw boxes | 0.09 ms | 0.61 ms | 6.95x (clone/validity-bound; join preallocated) |
| area merged 500 | 0.01 ms | 0.11 ms | 7.55x |
| union 500+500 | 2.52 ms | 1.53 ms | 0.61x |
| intersection 500+500 | 2.39 ms | 1.12 ms | 0.47x |
| difference 500+500 | 2.47 ms | 1.21 ms | 0.49x |
| xor 500+500 | 2.79 ms | 1.49 ms | 0.53x |
| sized +20 500 | 0.75 ms | 0.64 ms | 0.86x |
| rounded_corners n16 | 0.43 ms | 0.41 ms | 0.96x |
| width_check 500 d=10 | 0.12 ms | 0.31 ms | 2.67x (small absolute) |
| space_check 500 d=10 | 3.01 ms | 3.08 ms | 1.02x |
| inside 100 boxes | 0.53 ms | 0.32 ms | 0.61x |
| rasterize 100x100 | 0.48 ms | 0.24 ms | 0.49x |
| minkowski edge 100 | 0.16 ms | 0.16 ms | 0.98x |

The single-overlay merge, cached metrics, spatial edge filtering and fast polygon predicates are the committed optimizations from `b1c8f31e4` onward. `Region::merged` reuses the lazy merged-components cache, `merge_polygons` validates each raw polygon once and preallocates its vertex-contact table, and repeated merge calls remain clone-bound (further improvement could share polygon buffers behind `Arc`). Convex Minkowski sources use a direct convex-hull fast path, keeping the box+edge benchmark near parity while merging per source component. The merge benchmark forces `count()`/`area()` so KLayout's lazy result does not inflate the gap; KLayout also reuses internal merged data between repeated calls.
