# `gdsf-scene` crate

Path: `crates/gdsf-scene`. Library (`gdsf_scene`).

The portable layout geometry, with **no GPUI dependency** so the Python
extension can link it native and under Pyodide. A GUI viewer can depend on it too, so this is the one owner
of the model every painter uses.

Boundary shapes keep their interior contours in `Shape.holes`, transformed
in the same frame as the exterior. Stipple clips against all contours.
The file loader resolves each boundary walk before building shapes, so
retraced bridges cannot become visible outlines or selectable edges.

## Modules

- `scene` — the retained `Scene` and its loader:
  `load`/`flatten`/`flatten_roots`, `Scene`, `Shape`/`ShapeKind`, `Layer`,
  `ScenePort`, `Stipple`, `Rgb`, `DEFAULT_DB_IN_USER`. Applying layer
  views preserves dictionary keys (including nested groups) as display names
  when a view omits an explicit name, so panels and connectivity aliases see
  the same layer names.
  `Scene::display_shapes` walks only visible cell placements. It culls a
  placement by its stored subtree box, but never culls one whose stored box is
  empty (`Bbox::EMPTY`, an older realization without a computed box): its
  children's own boxes still cull what is off-screen, so its geometry shows.
  For an array of
  small polygon-only leaf cells with screen pitches at most eight pixels, it
  emits a clipped display-only `Coverage` block per layer instead of expanding
  each placement. Coverage paints solid in the layer frame colour, including on
  transparent layers and in outline mode; it is not physical geometry for 3D.
  It computes visible array index intervals before descending, including
  negative and skewed pitches. Exact `shapes` remains available for geometry
  queries, selection, tracing and 3D.
  On Apple Silicon macOS, cells with at least 512 ports materialise ports
  through Accelerate in bounded 512-port stack chunks. Smaller cells, cells
  whose first eight angles are all cardinal, cells with a nonfinite,
  extreme-scale or ill-conditioned transform, and cells with nonfinite port
  angles or angles beyond 1e6 degrees fall back to scalar. Both paths produce
  the same positions, layers and hierarchy, differing only by viewer-only
  roundoff in port angles and widths. Port connection flags use the 1 degree
  opposite-angle boundary, so that roundoff can only flip a flag for a pair
  sitting within roundoff of that boundary.
- `stipple` — the fill-pattern geometry:
  `segments`/`segments_fitted`/`spacing_for`.
Extruding a scene into 3D prisms is not part of this crate. A
`Scene` still
carries its `LayerStack` (`layer_stack`/`set_layer_stack`), which is open tech
data.

## Dependencies

- `gdsf-types` — `LayerView`/`LayerViews`/`Hatch`, the layer look, the
  `LayerStack`, plus ingest, library, elements and transforms.
- `serde_json` — a `LayerView`'s colour fields.
