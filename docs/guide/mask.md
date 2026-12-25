# Mask assembly

A **mask** (or reticle) is the layout that goes to the foundry: many cells —
devices, test structures, alignment marks — arranged on one die. Assembling it
is a layout problem in its own right, independent of any single device. gdsfactory10
gives you the same building blocks the device pages use, applied at the mask
scale.

A cell carries test metadata in its `info` dictionary. That metadata is what the
test engineer reads back from the finished chip, so it travels with the layout
rather than living in a separate spreadsheet. And because every gdsfactory10 component
is cached in the project store, a mask built from a list of cells is just
another cached component: you can re-arrange the list and rebuild cheaply.

This page assembles a mask four ways — **pack** (compact), **grid** (regular),
**YAML** (declarative) and **wafer tiling** — then writes it to GDS and reads its
test points back out. The blocks run in your browser: each is executed by CPython
in WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to
bottom.

## A design-of-experiments sweep

Start with a list of cells — here resistor test structures of three widths —
each tagged with the metadata a test tool needs. The library cell is
read-only, so copy it before adding metadata and cache the tagged version
as its own cell:

```gdsf
import gdsfactory as gf


@gf.cell
def resistance_sheet(width: float) -> gf.Component:
    c = gf.components.resistance_sheet(width=width).copy()
    c.info.update({"doe": "resistance_sweep", "measurement": "iv", "ports_electrical": 2})
    return c


sweep = [resistance_sheet(width=width) for width in [1, 10, 50]]
len(sweep)
```

`gf.pack` arranges a list of components as tightly as it can, spilling into a
new cluster when the mask would grow past `max_size`. It returns **a list** of
components — usually one — so index it:

```gdsf
mask = gf.pack(sweep)[0]
mask.name = "resistance_sweep"
mask.plot()
```

The metadata is attached to each cell and is readable from the component:

```gdsf
sweep[1].info
```

`pack` can also fabricate physical labels above each element — DRC-clean text
anchored on an edge, so a human can tell the dies apart under a microscope:

```gdsf
mask_labeled = gf.pack(
    sweep,
    text=gf.components.text_rectangular,
    text_anchors=("cw",),
    text_prefix="R",
)[0]
mask_labeled.name = "resistance_sweep_labeled"
mask_labeled.plot()
```

## A regular grid

When you want a fixed pitch instead of a compact packing, `gf.grid` lays the
same list out on a regular grid. `shape=(rows, columns)` wraps the row, and
`align_x`/`align_y` choose which edge of each cell is pinned to the grid point:

```gdsf
g = gf.grid(sweep, spacing=(20, 20), shape=(1, len(sweep)), align_y="ymin")
g.plot()
```

## Packing routed devices

The same list can hold devices that already carry their own test routing. Here
each spiral is wrapped in a pair of grating couplers by
`gf.routing.add_fiber_array`, then the three are packed:

```gdsf
spirals = [gf.routing.add_fiber_array(gf.components.spiral(length=length)) for length in [100, 200, 300]]
spiral_mask = gf.pack(spirals)[0]
spiral_mask.name = "spiral_sweep"
spiral_mask.plot()
```

## A mask in YAML

A mask whose placement is a recipe rather than a Python loop can be written as
YAML and built with `gf.read.from_yaml`. You list the instances and their
placements; a placement can be given in absolute coordinates or relative to
another instance:

```gdsf
yaml_mask = gf.read.from_yaml(
    """
name: yaml_mask

instances:
  pad:
    component: rectangle
    settings:
      size: [30, 10]
  ring:
    component: ring_single
    settings:
      radius: 12

placements:
  ring:
    xmin: pad,east
"""
)
yaml_mask.plot()
```

## Tiling a wafer

For a production mask you tile a single **reticle** across a wafer with
`gf.components.wafer`. The `cols` tuple gives the number of dies in each row
(top to bottom), and `xspacing`/`yspacing` leave the scribe streets between them:

```gdsf
reticle = gf.components.die(size=(2000, 2000), die_name="RETICLE")
wafer = gf.components.wafer(reticle=reticle, cols=(2, 4, 4, 2), xspacing=200, yspacing=200)
wafer.plot()
```

## Writing the mask to GDS

The finished mask writes to GDS (or OASIS) like any component. In the browser
the file lands on Pyodide's in-memory filesystem:

```gdsf
gdspath = yaml_mask.write_gds("yaml_mask.gds")
gdspath
```

## Reading test points back

Test points are also written as GDS labels on a dedicated label layer. A label
of the form `opt-<ports>-<cell>` is the convention test tooling understands;
`gf.labels.write_labels` walks the written GDS and extracts them to a CSV:

```gdsf
yaml_mask.add_label(layer=(66, 0), text="opt-2-ring", position=(40, 5))
gdspath = yaml_mask.write_gds("yaml_mask.gds")
csvpath = gf.labels.write_labels(gdspath, layer_label=(66, 0))
print(open(csvpath).read())
```

## Next

- [On a grid](grid.md) — the database-unit grid every mask coordinate is
  snapped to.
- [Device fanout](routing-legacy.md#wrapping-up-a-device) and [pad routing](routing-electrical-legacy.md#routing-a-device-to-pads) — legacy wrappers for test cells.
- [Cells, naming and caching](cells.md) — how `@cell` gives each mask element a
  stable store entry.
