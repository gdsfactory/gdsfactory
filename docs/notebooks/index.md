# SDK notebooks

*Generated from [`notebooks/`](https://github.com/gdsfactory/gdsfactory/tree/main/notebooks) by `scripts/gen_notebook_docs.py` (`just docs-gen`); do not edit by hand.*

**17 interactive notebooks** (192 executable cells) covering tutorials, spine-materializer routing, cross-sections, dummy fill, off-grid geometry, and parameter validation. Every notebook runs directly in your browser against the real `gdsfactory10` SDK compiled to WebAssembly, and is checked natively by `just notebooks-check` and `just docs-exec-check`.

!!! tip "Running locally"

    The source `.ipynb` files live in [`notebooks/`](https://github.com/gdsfactory/gdsfactory/tree/main/notebooks) with outputs cleared in git. Run them locally in Jupyter or validate every notebook with `just notebooks-check`.

## Tutorials & Walkthroughs

Hands-on introductions to declaring cells, references, routing, rendering, and GDS I/O.

<div class="grid cards" markdown>

-   **[Getting started](getting-started.md)**

    ---

    Declare cells, inspect caching, extrude cross-sections, use `gf.components`, render layouts, and write GDS.

-   **[Compose and route](compose-and-route.md)**

    ---

    Compose hierarchies with references and ports, route waveguides, add pins/padding, run booleans, and inspect netlists.

-   **[gdsfactory10 quickstart](quickstart.md)**

    ---

    End-to-end walkthrough of cells, references, routing, pins/padding, booleans, rendering, and GDS I/O.

</div>

## Routing & Spine Materializers

Spine planners and `@gf.materializer` passes, from single-instance placers to Manhattan, non-Manhattan, asymmetric, and electrical sweeps.

<div class="grid cards" markdown>

-   **[Planners and materializers](planners-and-materializers.md)**

    ---

    Plan spines with `gf.routing.plan`, then materialize them with built-in materializers or custom passes and `@gf.materializer`.

-   **[Routing: materializers versus `route_bundle*`](routing-materializers-vs-route-bundle.md)**

    ---

    Compare the one-call `route_bundle*` routers with spine planners plus `@gf.materializer` passes.

-   **[Routing: the single-instance placers](routing_tour.md)**

    ---

    Single-instance spine materializer passes: bends, tapers, straights, crossings, non-Manhattan turns, and handed cells.

-   **[Manhattan routing](manhattan.md)**

    ---

    Compose spine materializer passes over a catalogue of Manhattan spines (`spine_catalogue.json`).

-   **[Non-Manhattan materialization](nonmanhattan.md)**

    ---

    All-angle bends, tapers, S-bends, and off-grid non-Manhattan materialization.

-   **[Asymmetric cross-sections and routing](asymmetric_routing.md)**

    ---

    Asymmetric cross-sections and keeping off-centre bands continuous through turns.

-   **[Why does a stripe jump when I draw backwards?](asymmetric_routing_eli5.md)**

    ---

    Use the starting port to keep the stripe connected when drawing a straight or placing a bend backwards.

-   **[What does `mirror=True` mean in `connect()`?](asymmetric_connect.md)**

    ---

    Compare port flags, the explicit mirror argument and the actual placement for every pair of straight ends.

-   **[Single-layer electrical routing: polygons on spines](electrical.md)**

    ---

    Single-layer electrical polygon sweeps and bounded slope tapers on spines.

</div>

## Geometry & Layout Topics

Focused deep-dives into band-based cross-sections, tiled dummy fill, and off-grid geometry.

<div class="grid cards" markdown>

-   **[Cross-sections](cross_sections.md)**

    ---

    Band profiles, extrusion, layer-stack cross-section plots, and transitions.

-   **[Dummy fill: tiling a shared cell over a region](dummy_fill.md)**

    ---

    Tile a shared fill cell over a region with keep-outs, spacing, and array references.

-   **[Off-grid references, ports and cells](offgrid.md)**

    ---

    Off-grid references, ports, and `flatten_to_grid` behaviour.

-   **[All-angle layout without cracks: a tutorial](all_angle.md)**

    ---

    Tutorial: `add_ref`, `add_ref_off_grid`, `add_port` and `connect` on and off the grid, when references bake across three levels, and an all-angle bundle measured crack-free.

</div>

## Advanced Topics

Concepts that build on the rest: parameter validation with derived defaults, units and predicates.

<div class="grid cards" markdown>

-   **[Validate scalars, containers and arrays](validate.md)**

    ---

    Derive defaults and check factory parameters, nested containers, NumPy sweeps and optional JAX inputs.

</div>
