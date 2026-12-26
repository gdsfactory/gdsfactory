# `gdsf-kernel` crate

Path: `crates/gdsf-kernel`. Library name `gdsf_kernel`.

An integer geometry kernel: planar value types, exact predicates, contour
normalization, polygon validation, area/perimeter/bounds, point-in-polygon,
segment relations, `i_overlay`-backed Boolean operations, and planar regions.
It is a
standalone leaf crate: no workspace crate depends on it, and its dependencies
are `i_overlay` (9.3), `bytemuck` and `earcutr` (0.4, for triangulation). Geometry values and operations live in
`gdsf_kernel::geometry`; regions are a top-level `gdsf_kernel::region` module.
`gdsf-sdk` re-exports the crate, and `gdsf-python` binds it as `_gdsf.kernel`.

## Coordinate scalar and width feature

`geometry::Scalar` is `i32` by default and `i64` when the `64bit` Cargo feature
is enabled. This is the only public scalar alias: there are no `Wide` or `Area`
aliases, and widening for exact arithmetic is private. Cargo features are
additive and unified, so enabling `64bit` for one consumer changes `Scalar` for
the whole build; one build has exactly one width.

The shared arithmetic contract is `COORD_MIN..=COORD_MAX`, where
`COORD_MIN = Scalar::MIN / 2` and `COORD_MAX = Scalar::MAX / 2` (i32 build:
`-1_073_741_824..=1_073_741_823`; i64 build:
`-4_611_686_018_427_387_904..=4_611_686_018_427_387_903`). Inside the contract
a coordinate difference and the sum or difference of two products fit the next
integer width; `Orientation::orient2d` and the `Edge` segment methods use that
widened type and are exact. `Polygon::validate` rejects coordinates outside the
contract. All other
operations expect contract-compatible coordinates.

## Value types

- `Vec2` is both the point and the vector type and is a transparent wrapper
  around i_overlay's `IntPoint<Scalar>` whose `x` and `y` fields are available
  through `Deref`. It has `new`, `from_array`, `to_array`, `dot`, `cross` (both
  `i128`), `length` (`f64`), `checked_moved`, `is_collinear` and
  `point_on_segment`, plus `Add`, `Sub`, `Neg`, `Mul<Scalar>` and assign
  variants, and the `[Scalar; 2]`/tuple conversions. `checked_moved(dx, dy)`
  returns `None` when either shifted coordinate overflows `Scalar` or leaves
  `COORD_MIN..=COORD_MAX`.
- `Bbox { min, max }` is an inclusive axis-aligned box. `Bbox::EMPTY` is a box
  with inverted bounds. Inversion on either axis makes a box empty: it
  overlaps nothing and including a point resets both corners to that point.
  `is_empty`, `from_points`, `include`, `union`, `contains`,
  `overlaps`, `width`, `height`, `enlarged` and `center` cover construction
  and queries. `enlarged(dx, dy)` moves each side out by its distance, leaves
  an empty box empty, makes a box that shrinks past its opposite side empty,
  and clamps coordinates to the arithmetic contract. `center` rounds each
  coordinate down (`min + (max - min) / 2`) and returns the origin when empty.
  Its `Default` is `EMPTY`.
- `Edge { start, end }` is directed; it has `new`, `reversed`, `bounding_box`,
  `length`, `moved`, `segments_relation`, `intersects`, `overlap` and
  `intersection_point`. `moved(dx, dy)` returns `None` if either shifted
  endpoint overflows `Scalar` or leaves `COORD_MIN..=COORD_MAX`.
- `Contour(pub Vec<Vec2>)` is a boundary cycle. The closing edge from the last
  vertex to the first is implicit. It has `new`, `from_points`, `points`,
  `points_mut`, `len`, `is_empty`, `iter`, `edges`, `signed_area2`, `area`,
  `perimeter`, `bounding_box`, `orientation`, `moved` and `normalized`.
- `Polygon { outer, holes }` is one outer contour plus a list of hole contours
  (not a multipolygon). It has `new`, `contours` (outer then holes),
  `signed_area2`, `area`, `perimeter`, `bounding_box`, `normalized`, `validate`,
  `is_valid`, `point_in_polygon`, `contains`, `is_box` and `moved`. `is_box` is
  true for a single axis-aligned rectangle without holes after normalization.
  `moved(dx, dy)` translates the outer contour and every hole and returns `None`
  if any shifted vertex overflows `Scalar` or leaves `COORD_MIN..=COORD_MAX`.

`Contour::signed_area2` is the exact shoelace sum (twice the signed area) in
`i128`: counter-clockwise positive, clockwise negative. The sum uses wrapping
`i128` addition so partial sums cannot overflow on valid inputs. `area` is the
unsigned area as `f64`; `perimeter` is the Euclidean boundary length as `f64`;
`bounding_box` includes every vertex. `Polygon` subtracts hole magnitudes
regardless of stored hole winding and follows the outer contour's sign; its
perimeter adds the holes' perimeters.

## Predicates and segment relations

`Orientation::orient2d(a, b, c) -> Orientation` returns `Clockwise`, `Collinear`,
or `CounterClockwise` from the sign of the cross product. The accompanying
predicates are `Vec2::is_collinear(self, b, c)` and
`Vec2::point_on_segment(self, edge)`. There is no incircle predicate.

`Edge::segments_relation(self, other) -> SegmentRelation` is exact for contract
coordinates and returns:

- `Disjoint` — no shared point;
- `Touch(Vec2)` — one shared point (common endpoint or T-junction; the point is
  a segment endpoint);
- `Cross` — one point interior to both segments (the point is not returned
  because it need not be integral);
- `Overlap(Edge)` — a collinear positive-length interval, endpoints in
  increasing lexicographic order.

A zero-length edge is treated as a point and is `Touch` when that point is on
the other segment.

`Edge::intersects(other)` returns `segments_relation(other) != Disjoint`, and
`Edge::overlap(other)` returns the canonical collinear overlap edge when
`segments_relation` is `Overlap`. `Edge::intersection_point(other)` returns
`None` for `Disjoint`, the exact point for `Touch`, and for `Overlap` returns
the minimum-x (horizontal) or minimum-y (vertical) overlap endpoint or, for
non-axis-aligned overlaps, checks `other`'s endpoints on `self` then `self`'s
endpoints on `other`. For `Cross`, the interior intersection is computed in
exact 256-bit numerator / 128-bit denominator integer arithmetic across the
full `COORD_MIN..=COORD_MAX` contract and rounded to the nearest integer with
half-way ties rounded down (toward negative infinity). Because incidence is
exact (`orient2d == 0`), a zero-length edge only intersects a sloped segment
when its point lies mathematically on that segment, rather than using an
approximate distance tolerance.

## Normalization and validation

`Contour::normalized() -> Option<Contour>` removes a repeated closing point,
consecutive duplicate vertices and collinear interior vertices, makes the ring
counter-clockwise, rotates it to start at its lexicographically smallest
vertex (smallest x, then y), and returns `None` when fewer than three vertices
or zero area remain. `Polygon::normalized() -> Option<Polygon>` does the same
for the outer contour (CCW) and every hole (CW), returning `None` if any
contour collapses. Both return new values.

`Polygon::validate(&self) -> Result<(), ValidationError>` checks, after that same
cleanup: coordinates are in the contract; each contour is non-degenerate; no
contour self-intersects or has adjacent overlap; every hole is strictly inside
the outer contour and does not intersect it; holes are disjoint and not
nested. Orientation is not an error. Repeated and collinear vertices are
tolerated. `ValidationError` is `CoordinateOutOfRange`, `DegenerateContour`,
`SelfIntersection`, `HoleNotInsideOuter`, `HoleIntersectsOuter`,
`HolesIntersect`, or `HoleInsideHole`, and implements `Display` and
`std::error::Error`. `Polygon::is_valid(&self) -> bool` is the predicate form.

Validation does not compare every pair of edges or holes. Candidate pairs of
edges (within a ring, and between a hole and the outer contour or another
hole) and of holes come from a packed bounding-box tree (`geometry::index`),
so the pair search costs O((E + H) log (E + H) + K), where K counts pairs of
overlapping boxes. Each hole also scans the outer contour once for point
location, and a nesting check scans a ring's edges. Pairs whose boxes are
disjoint cannot touch or nest, so the
set of errors and the first one reported are the same as in a pairwise check.
Rings shorter than 32 edges are still compared pairwise.

## Point location

`Polygon::point_in_polygon(&self, Vec2) -> PointLocation` returns `Inside`,
`Outside`, or `Boundary`. A point inside a hole is `Outside`; a point on a
hole or outer boundary is `Boundary`, and boundary wins. The ring test is an
exact winding-number walk. `Polygon::contains(&self, Vec2) -> bool` is true for
`Inside` and `Boundary`.

## Boolean operations

`geometry::boolean` is the raw polygon Boolean API and wraps `i_overlay` 9.3.
It exposes `BooleanRule` (`Union`, `Intersection`, `Difference`, `Xor`),
`FillRule` (`EvenOdd`, `NonZero` default, `Positive`, `Negative`),
`boolean(subject, clip, rule, fill_rule) -> Vec<Polygon>`, and the convenience
functions `union`, `intersection`, `difference` and `xor`. These items are not
re-exported from the geometry root. The conversions to and from i_overlay's
`IntShape` are private.

`Vec2` is `#[repr(transparent)]` around `IntPoint<Scalar>` and implements
`bytemuck::TransparentWrapper`. The overlay borrows point slices and converts
each returned point buffer separately with `Vec2::wrap_vec`, without assuming
that vectors of different element types have identical layouts. Before the
engine call, every polygon is normalized so outers are CCW and holes CW.
Callers must pass valid polygons (see `Polygon::validate`): the Boolean
operations do not revalidate inputs. Output shapes are normalized
before return and extracted with i_overlay's OGC-valid mode so that its output
does not contain self-touching contours. A result may still have a hole vertex
touching its outer contour or another hole; `Region` admits that contact.
The engine rounds off-grid intersections to integer coordinates. Successive
Boolean operations can therefore differ from resolving all inputs at once.

## Regions

`gdsf_kernel::region::Region` stores raw polygons and caches their merged
envelope lazily. It mirrors KLayout's two views: `each()` returns the stored
raw polygons (a raw `insert` appends without validating or merging), while
queries and geometry operations use the merged components when
`merged_semantics` is enabled (the default) and the raw polygons when it is
disabled. `bounding_box()` is the exception: it always unions the inserted raw
polygons and does not merge. `components()` always returns the merged
components, whose contours are simple and normalized with pairwise-disjoint
interiors. `merge()` replaces the stored polygons with the merged form;
`merged()` returns a merged copy. A single raw invalid polygon is not treated
as already merged; `merge()` and `merged()` resolve it.
The resolved region's component order follows the overlay output and is not a
stability guarantee; callers that need an order should impose one themselves.

`Region::from_walks(&[Contour], FillRule) -> Result<Region, ValidationError>` is
the boundary-walk constructor. All walks are resolved together under the
requested fill rule using their stored winding, so overlapping walks,
self-intersections and holes written by winding are accepted. Walks with fewer
than three vertices contribute no area. Coordinates outside the arithmetic
contract are rejected. The fill rule is not stored.

`Region::new(Vec<Polygon>) -> Result<Region, ValidationError>`
validates and normalizes the inputs, then unions them under non-zero fill.
Polygons may overlap or share an edge. If any outer or hole edge is diagonal,
a single overlay avoids insertion-order-dependent rounding of intermediate
intersections. For axis-aligned inputs all crossings are integral, so the
union uses a balanced fold to limit peak memory on dense layouts.

`Region` exposes `empty`, `from_raw`, `insert`, `clear`, `components`,
`into_polygons`, `each`, `each_merged`, `len`/`count`, `is_empty`,
`is_merged`, `merged_semantics`/`set_merged_semantics`, `merge`, `merged`,
`iter`, `signed_area2`, `area`, `area_in`, `perimeter`, `bounding_box`,
`point_in_region` and `contains`. `bounding_box` is the raw box over the
inserted polygons and does not merge. Point classification is boundary-first across
all components. It implements `AsRef<[Polygon]>`, `IntoIterator`, `TryFrom` for
a polygon or polygon vector, `Default`, `Clone` and `Debug`.

Flat region operations live in `region::ops`: `extents`/`extents_by`,
`holes`/`hulls`, appearance filters (`rectangles`/`non_rectangles`,
`rectilinear`/`non_rectilinear`, `squares`/`non_squares` and their `split_`
forms; `with_area` uses KLayout's floored integer polygon area, while `with_perimeter` uses nearest-integer perimeter), property filters (`with_area`, `with_perimeter`, `with_bbox_width`,
`with_bbox_height`, `with_bbox_min`, `with_bbox_max`, `with_area_ratio`,
`with_bbox_aspect_ratio`, `with_relative_height`, `with_holes` and each
`_range` and `split_` form), polygon selectors (`inside`, `outside`,
`overlapping`, `interacting`, `covering`, `members_of`, `in_`, their `not_`
and `pull_` forms, count-range variants and `split_` pairs), in-place
`select_` forms (in-place selection keeps the caller's `merged_semantics` and
other region state flags), translation (`move_by`/`moved_by`), grid snapping
(`snap_grid`/`snapped_to_grid`), discrete transform (`transform_trans`), and
join/boolean in-place aliases (`join`, `join_with`, `and_with`, `or_with`,
`not_with`, `xor_with`). Relations use exact overlay area for interior overlap
and exact segment predicates for boundary contact.

`interacting`, `not_interacting`, `overlapping`, `not_overlapping`, `covering`,
`not_covering`, `inside`, `not_inside`, `outside`, `not_outside`, their
count-range forms and their `split_` forms decide each pair of polygons through
`region::shape`. For overlap and interaction, the shared box of the two
polygons is the window: only vertices, edges and holes whose boxes meet it are
probed, edges of large polygons through a box tree, and holes outside it are
dropped before the overlay area test. Geometry outside the window cannot change
the answer, so the result is the same as testing the whole polygons. Candidate
edges and holes are probed only near the window; point location still scans
the outer ring. Containment rejects a query with a vertex outside the
candidate, an edge crossing its boundary, or a candidate boundary vertex
strictly inside the query. When the boundaries touch, the query minus the
candidate must have no material: a polygon matching a hole is not inside.
Conversely, a polygon inscribed in a solid can overlap it even when all
vertices touch the boundary. The polygons of the other region are indexed
by their boxes once per call, so each
polygon is tested only against indexed boxes that meet its own. The result
keeps the order of the polygons of the receiving region, whether or not merged
semantics are on.

`gdsf_kernel::region::RegionBuilder` is the editable accumulator.
`insert(Polygon)` and `extend` are infallible and do not validate, merge or
normalize. `build()` passes the accumulated polygons to `Region::new`.
The builder also implements `Extend<Polygon>` and `FromIterator<Polygon>`
and has `new`, `with_capacity`, `len` and `is_empty`.

`Region::boolean(&Region, BooleanRule) -> Region` applies an overlay to two
resolved regions. Because both operands are already resolved areas, the
operation borrows their contours directly and uses the non-zero fill rule.
`union`, `intersection`, `difference` and `xor` are the four convenience methods;
every result is normalized.

`region::edges` provides KLayout's directed edge view (`Region::edges` with
`EdgeMode` convex/concave/step filters), `Edges`, `EdgePair` and `EdgePairs`,
and the flat DRC checks `width_check`, `space_check`, `isolated_check`,
`notch_check`, `separation_check`, `inside_check`, `enclosed_check`,
`enclosing_check`, `overlap_check` and `grid_check`. Checks support the
`whole_edges`, `metrics`, `ignore_angle`, `min_projection`, `max_projection`,
`shielded` and `negative` options in `CheckOptions`. Euclidean, Square
(L-infinity) and Projection metrics are implemented with metric clipping. The two-layer
`opposite_filter` and `rect_filter` classify the first-region rectangular
figure sides and opposing edge directions (verified against KLayout on
separation/inside fixtures); in single-layer space checks the same filters are
applied per violating edge and surviving edges are emitted as pseudo pairs,
matching KLayout's public output. Square-metric wedge clipping remains
limited (to improve). All four `zero_distance_mode`
behaviours (touching, never, overlapping, collinear-and-touching) are
verified for shared-edge, corner-touch and coincident inside/enclosing
fixtures. Single-layer negative mode emits pseudo pairs for non-violating
edges (isolated returns empty when there is no violation), matching KLayout on
box/two/notch fixtures; two-layer separation negative markers match on
disjoint/nested/identical fixtures, while clipped negative edges remain
partial. Shielding uses a midpoint material test, which matches KLayout
except for rare midpoint-on-boundary arrangements (to improve).

`region::finish` adds `rounded_corners`/`round_corners` (KLayout's
circumscribed tangent-line corner approximation, including the per-corner
point count `round(n * angle / 360)` and the minimum of two points) and
`smooth`/`smoothed` (vertex simplification with deviation tolerance `d` and
`keep_hv`; contours are canonicalized clockwise from the lowest-y/leftmost
vertex and scanned in KLayout's order with span checks so original vertices
stay within `d`, stopping at three vertices; dense convex contours match
KLayout exactly while some symmetric or extreme-tolerance contours still pick
different equivalent vertices — to improve). `region::advanced` adds `decompose_convex_to_region` (merged convex
pieces from an `earcutr` triangulation), `decompose_trapezoids_to_region`
(horizontal slabs), `delaunay` (Lawson edge-flipped triangulation in raw mode,
plus `(max_area, min_b)` refinement by longest-edge midpoint bisection
matching KLayout on orthogonal fixtures; non-orthogonal Chew refinement
triangle counts remain approximate — to improve),
`break_polygons`/`break_` (axis cuts through vertex coordinates; orthogonal
L/U/box/triangle fixtures match KLayout piece counts, while convex multipoint
and fine area-ratio decompositions can use different piece counts), `drc_hull`
(Projection edge strips and Square tangent-extended strips unioned with the
original region; Euclidean uses sized+rounded corners and keeps small corner
approximation differences), `strange_polygon_check` (valid polygons return
empty; self-intersecting bowtie/figure-eight/spike fixtures match KLayout),
corner queries
(`corners`, `corners_dots`, `corners_edge_pairs`, `with_angle`) and
`merged_with(min_wc)` for wrap-count merging. Region flags `min_coherence`,
`strict_handling`, `join_properties_on_merge` and `base_verbosity` are stored;
The default merge joins corner-touching and vertex-on-edge components into one
self-touching contour (the touch point repeated), matching KLayout's public
behaviour, and preserves holes when hole-bearing components are joined. With
`min_coherence` enabled (property or per-call `merge(True, min_wc)` argument),
kissing corners remain separate polygons instead.

Joining splices the members of a touching group into the first one, repeating
passes in member order until a pass splices nothing. A member is retried only
after a member with an overlapping box was spliced, since it cannot touch the
joined contour otherwise. The members' boxes are indexed once per group; each
spliced member queries the tree for its box-overlapping neighbours and marks
them dirty. The joined contours are the same as with the retry-all loop.
Dense groups where many boxes overlap, or groups that splice one member per
pass, can still take quadratic time.

`region/ops` also provides `transform_trans` (KLayout `Trans` mirror/rotate/
translate order), `transformed_cplx` (`ICplxTrans` magnification/mirror/
rotation/displacement with DBU rounding), `transformed_matrix2`/`transformed_matrix3`
(`IMatrix2d`/`IMatrix3d` integer affine/homogeneous transforms), `scaled_and_snapped`,
`is_box`, `swap`, `perimeter_in` and the `area_in` rectangle restriction.
`region::minkowski` adds `minkowski_edge`, `minkowski_polygon`,
`minkowski_box` and `minkowski_trace` (an open polyline; the sum distributes
over its segments), triangulating polygons with `earcutr` and returning the
raw convex sums. `region::raster` adds `rasterize` and
`rasterize_with_distance`, delivering an `ny x nx` coverage map of raw
polygons (row 0 at the bottom).

`region::sizing` adds KLayout's `size`/`sized` and `size_xy`/`sized_xy`
(six corner cutoff modes 0..5), plus the incremental
`size_inside`/`sized_inside` and `size_outside`/`sized_outside` variants.
Raw invalid (self-intersecting) polygons are preserved by `each()` and
resolved with NonZero winding fill on merge, matching KLayout's non-empty
merged area. Each one is resolved on its own before the union, so its
direction never cancels a neighbour. `strange_polygon_check` reports the
negatively wound (relative to the stored contour) self-intersection lobes.

Anisotropic sizing is performed in coordinates normalized by `(|dx|, |dy|)`
and scaled back, which gives KLayout's edge shift vector; offset lines are
intersected with exact perpendicular normals, raw contour vertices are snapped
to the integer DBU lattice before the per-owner positive fill, and reflex
corners carry a raw self-overlap loop through the overlay. Corner cutoff modes
0..5 match KLayout on boxes, L-shapes and the standard 45-degree trap/para
fixtures. Very sharp contours where the raw offset contour self-intersects can
still differ by a few DBU around the self-overlap cleanup (to improve).

The Python bindings follow KLayout's integer-valued geometry API for
`area`, `perimeter`, `Edge.length`, `EdgePair.distance` and `Shape.area`:
polygon/region areas floor the exact half-integer area (summed per effective
polygon), perimeters are rounded to nearest integer per polygon, and
lengths/distances are rounded to nearest integer; the Rust kernel keeps exact
`f64` metrics.

The Python `Region` class exposes KLayout's class constants (`Region.All`,
`Region.Euclidian`, `Region.NoOppositeFilter`, property constraints, etc.)
backed by the kernel enums, the alias/lifecycle methods (`and_`/`or_`/`not_`,
`and_with`/`or_with`/`not_with`/`xor_with`/`join_with`, `andnot`,
`minkowsky_sum`, `transform_icplx`), `__getitem__`/`__iter__`, callable
`filter`/`filtered`/`process`/`processed`/`split_filter`, flat `peel`, GDSII debug `write` (flat layer 0/0, holes decomposed to convex boundaries), flat `Shape` /
`RecursiveShapeIterator` objects returned by `begin_shapes_rec` and
`begin_merged_shapes_rec`, and explicit `NotImplementedError` stubs for
layout/netlist operations (`complex_op`, `fill`, `fill_multi`, `insert_into`,
`nets`). Every public KLayout 0.30 `Region`
name is mapped in [`gdsf-kernel-klayout-audit.md`](gdsf-kernel-klayout-audit.md),
which also records the remaining partial items and the local benchmark
snapshot.

## Tests

Each geometry module carries its own `#[cfg(test)] mod tests` unit tests. They
cover exact orientation at the contract limits, every segment relation,
normalization, validation failures, measures (including holes and a
contract-sized rectangle), point location, zero-copy conversion round-trips,
all four Boolean rules, holes with unnormalized winding, region invariants,
winding-based fills, point-touching components, region queries, the builder,
and every Region Boolean operation.
Run both widths with `cargo test -p gdsf-kernel` and `cargo test -p gdsf-kernel
--features 64bit`.

The Python DRC bindings accept KLayout's positional option order, including `property_constraint` (accepted as a no-op until properties are modelled) before `zero_distance_mode`.

The Python binding accepts KLayout-style vector arguments as `(x, y)` tuples/lists or objects with `x`/`y` attributes on `move`, `moved`, `size`, `sized`, `size_inside`/`sized_inside`, `size_outside`/`sized_outside`, and `rasterize`.

Python bindings implement `__copy__` and `__deepcopy__` for `Region` so `copy.copy`/`copy.deepcopy` return independent regions.

The Python `Region.size()` overload with no arguments returns the deprecated raw polygon count (matching KLayout), while `size(...)` performs in-place sizing and returns the same region instance.

The merged-component contact join preallocates its vertex-contact map for the component vertex count to reduce merge overhead.

Incremental `size_inside`/`sized_inside`/`size_outside`/`sized_outside` distribute the total offset across steps with ceiling-rounded intermediate targets, matching KLayout mode-0 corner quantization.

A zero sizing delta (`size(0)`, `sized(0)`, `sized((0,0))`) is a no-op, including intermediate zero steps in incremental sizing.

One-axis sizing (`sized((0, dy))`/`sized((dx, 0))`) uses a Minkowski sum with the axis segment for positive growth and shifted-line erosion for negative shrinkage, matching KLayout on box/triangle/L fixtures while concave reflex corners remain approximate.

Python mutating `insert()`, `clear()`, `assign()`, `enable_progress()`, `disable_progress()`, `enable_properties()` and `remove_properties()` return the same region instance, while `not_with()` returns a fresh merged copy after modifying the receiver, matching KLayout.

`transformed_cplx` rounds transformed coordinates with natural `f64::round` (no half-epsilon nudge), matching KLayout ICplxTrans behavior for fractional magnification and orthogonal rotations.

`minkowski_sum` merges the swept pieces of each resolved source polygon, leaving separate source components unmerged like KLayout; convex source polygons use a direct pairwise convex-hull fast path.
