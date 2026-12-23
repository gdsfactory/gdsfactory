# SDK notebooks

Standalone Jupyter notebooks demonstrating and exploring the `gdsfactory10` Python SDK
(`import gdsfactory as gf`). Every notebook runs against the SDK alone — no
gdsfactory9 oracle or external project package required.

Execution counts and outputs are cleared in git; rerun the cells in Jupyter to
see plots and measurements.

## Notebooks

| Notebook | Topic |
| --- | --- |
| [Getting started](getting-started.ipynb) | Tutorial: declaring cells, caching, cross-sections, `gf.components`, rendering and GDS I/O |
| [Compose and route](compose-and-route.ipynb) | Tutorial: references and ports, routing, pins/padding, booleans, geometry inspection and netlists |
| [Quickstart](quickstart.ipynb) | End-to-end walkthrough of cells, references, routing, pins/padding, booleans, rendering and GDS I/O |
| [Cross-sections](cross_sections.ipynb) | Band profiles, extrusion, layer-stack cross-section plots and transitions |
| [Dummy fill](dummy_fill.ipynb) | Tiling a shared fill cell over a region with keep-outs, spacing and array references |
| [Planners and materializers](planners-and-materializers.ipynb) | Plan `gf.Spine`s with `gf.routing.plan`, then materialize them with built-in materializers, custom passes, and `@gf.materializer` |
| [Routing: materializers versus `route_bundle*`](routing-materializers-vs-route-bundle.ipynb) | The old one-call routers next to spine planners plus `@gf.materializer` passes: what each style can express, how the old routers fail, and how to mix planners and materializers |
| [Routing tour](routing_tour.ipynb) | Single-instance spine materializer passes: bends, tapers, straights, crossings, non-Manhattan turns and handed cells |
| [Manhattan routing](manhattan.ipynb) | Composing spine passes over a catalogue of Manhattan spines (`spine_catalogue.json`) |
| [Non-Manhattan routing](nonmanhattan.ipynb) | All-angle bends, tapers, S-bends and off-grid non-Manhattan materialization |
| [Asymmetric routing](asymmetric_routing.ipynb) | Asymmetric cross-sections and keeping off-centre bands continuous through turns |
| [Why does a stripe jump when I draw backwards?](asymmetric_routing_eli5.ipynb) | Use the starting port to keep the stripe connected when drawing a straight or placing a bend backwards |
| [What does `mirror=True` mean in `connect()`?](asymmetric_connect.ipynb) | Compare port flags, the explicit mirror argument and the actual placement for every pair of straight ends |
| [Electrical routing](electrical.ipynb) | Single-layer electrical polygon sweeps and bounded slope tapers on spines |
| [Off-grid](offgrid.ipynb) | Off-grid references, ports and `flatten_to_grid` behaviour |
| [All-angle layout](all_angle.ipynb) | Tutorial: the four calls that keep all-angle geometry exact, when references bake across grandparent, parent and child, and an all-angle bundle measured crack-free |
| [Validate scalars, containers and arrays](validate.ipynb) | Derived defaults, units and predicates on factories, nested containers, NumPy sweeps and optional JAX inputs |

## Two ways to join asymmetric pieces

The blue core can look connected even when the orange stripe breaks. These
plots compare the same examples before and after the handedness fix.

| [Route from the top pad](asymmetric_routing_eli5.ipynb) | [Connect `o2` to `o1`](asymmetric_connect.ipynb) |
| --- | --- |
| ![The reversed route now meets both orange stripes](../docs/assets/asymmetric-routing.png) | ![The straight now joins without an unwanted flip](../docs/assets/asymmetric-connect.png) |
| The router reflects all new pieces for a mirrored start. | `connect()` preserves the moving piece's reflection unless you ask to flip it. |

## Check all notebooks

From the repository root:

```sh
just notebooks-check
```

`scripts/check_notebooks.py` validates structure, clean outputs, syntax and
local links, then executes every notebook in an isolated temporary directory
with a disposable `.gdsf` store using the SDK's own environment. Use
`--only 'routing*'` to execute a subset, or `--executed-dir /tmp/gdsf-nbs` to
save executed copies without modifying the source notebooks.
