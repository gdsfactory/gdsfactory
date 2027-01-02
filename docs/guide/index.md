# The GDSFactory guide

This guide is a port of the [gdsfactory9](https://gdsfactory.github.io/gdsfactory/9/)
tutorials to **gdsfactory10**. It keeps the shape of the gdsfactory9 tutorials — build a component,
place references, route with paths, declare a PDK — but every example is
written against the `gdsfactory10` API and, where you see a code block with a **Run**
button, actually executed in your browser by the real SDK compiled to
WebAssembly.

That is the whole point: gdsfactory10 has no geometry engine written in Python. The
`Component`, the store, the router and the renderer are Rust, exposed to Python
through PyO3. The same extension that runs natively is compiled to
`wasm32-unknown-emscripten`, loaded with Pyodide, and driven by the code on
these pages — no server and no KLayout.

!!! note "Try it"

    The first page that runs a block pays for booting Python and installing the
    wheel (a few seconds). The interpreter is then shared by every block on
    the page, so state carries from one to the next, exactly like a notebook.

## Fundamentals

<div class="grid cards" markdown>

-   **[Getting started](getting-started.md)**

    ---

    Install gdsfactory10, build a first cell, and learn the project/store model.

-   **[Component basics](geometry.md)**

    ---

    Polygons, references, ports, connections, booleans and labels.

-   **[References and placement](references.md)**

    ---

    Build cells out of cells with `@cell`, inspect the hierarchy, and move
    references relative to each other.

-   **[Component hierarchy](component-hierarchy.md)**

    ---

    Compose larger cells from named specs and read the hierarchy back.

-   **[Cells, naming and caching](cells.md)**

    ---

    How `@cell` names a recipe from its arguments and stores its result.

</div>

## Geometry and components

<div class="grid cards" markdown>

-   **[Paths and cross-sections](paths.md)**

    ---

    Draw waveguides with `Path` and extrude a `CrossSection` along them.

-   **[Built-in components](components.md)**

    ---

    The `gf.components.*` shapes and how to list and inspect them.

-   **[Booleans and offsets](component-geometry.md)**

    ---

    Boolean, offset and outline operations on a component's polygons.

-   **[Corner modes and repair](corner-mode.md)**

    ---

    How an offset meets a corner, and the named `fix_width`/`fix_spacing`
    repairs.

-   **[Grid snapping](grid.md)**

    ---

    Snap geometry to a grid and keep it snapping.

</div>

## Routing

<div class="grid cards" markdown>

-   **[Plan and place a route](routing.md)**

    ---

    Start with two ports. Plan a path with `gf.plan`, inspect it and call
    `mat(c, spines)` to place it.

-   **[Choose a planner](routing-planners.md)**

    ---

    Compare lanes, obstacles, loops, waypoints and arbitrary angles.
    Retry only the connections that failed.

-   **[Write a materializer](routing-materializers.md)**

    ---

    Combine bends, tapers, straights and crossings. Declare planning
    properties and see why a tight corner fits or fails.

-   **[Electrical routing](routing-electrical.md)**

    ---

    Sweep traces, set a minimum pitch and taper between different widths.

-   **[Fiber arrays and edge couplers](routing-fanout.md)**

    ---

    Wrap devices with `add_edge_couplers` and group test structures onto one
    shared fiber array with `add_fiber_array_group`.

</div>

Maintaining a gdsfactory9 design? See the legacy [one-call routers](routing-legacy.md)
and [electrical and pad routers](routing-electrical-legacy.md).

## Composition and mask assembly

<div class="grid cards" markdown>

-   **[Packing and grids](packing.md)**

    ---

    Pack a list of cells into one rectangle with `pack` and `grid`.

-   **[YAML components](yaml-components.md)**

    ---

    Describe a cell's instances, connections and routes in YAML and build it.

-   **[Netlists and schematics](schematic.md)**

    ---

    Read a component's netlist, compose from it, and draw its graph.

-   **[Mask assembly](mask.md)**

    ---

    Assemble a reticle from a list of cells with pack, grid, YAML and wafer
    tiling, then write it to GDS.

</div>

## PDKs, layers and models

<div class="grid cards" markdown>

-   **[PDKs](pdk.md)**

    ---

    Declare the process once and share factories between technologies.

-   **[Importing a PDK](pdk-import.md)**

    ---

    Bring a foundry's artwork in with `import_gds`/`import_oas` and register it
    as ordinary factories.

-   **[Layer stack and 3D](layer-stack.md)**

    ---

    Give each layer a height and a material, and extrude the layout into 3D.

</div>

## Export and practices

<div class="grid cards" markdown>

-   **[PCB and Gerber export](pcb-gerber.md)**

    ---

    Draw a board and export it as a Gerber X2 package.

-   **[Configuration and stores](config.md)**

    ---

    What gdsfactory10 replaced gdsfactory9's global config and paths with: the project,
    the store, and a PDK's constants.

-   **[Best practices](best-practices.md)**

    ---

    Naming, grid discipline, ports over coordinates, and writing for the
    store.

</div>

## Where gdsfactory10 differs

The guide sticks to what runs; the [migration guide](../migration/index.md)
records the exact disposition of every gdsfactory9 name — what is fully ported,
what behaves differently, and what is gone. Read it when you port an existing
project rather than learning from scratch.
