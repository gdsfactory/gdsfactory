# Dummy fill: tiling a shared cell over a region

*Generated from [`notebooks/dummy_fill.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/dummy_fill.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

**Fill** places a *dummy cell* as references wherever it fits inside a region —
the usual way to meet a foundry's density rules without drawing the dummies by
hand. It is gdsfactory9's `Component.fill`, carried over gdsfactory10's own boolean model
as a **pattern generator**, not region arithmetic.

The shape of the op:

- the **region** is `union(fill_layers · keepout) − union(exclude_layers · keepout)`;
- the **grid** is anchored at the component's lower-left bbox corner, stepping the
  fill cell's bbox plus `x_space`/`y_space` (`row_step`/`col_step` override);
- a cell is placed only where its bbox lies **wholly inside** the region;
- the placements are **references** — one array per maximal row run — so the
  dummy cell stays one shared cell and the parent grows by references only.

Poke at it below; each section is a small experiment.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf

# A fill resolves references, so it needs an open store (a `@cell` fill cell is a
# realization).
_notebook_work = tempfile.TemporaryDirectory(prefix="gdsf-fill-notebook-")
gf.open_store(str(Path(_notebook_work.name) / ".gdsf"))


# The region we will fill: a 40 x 40 µm square on WG (1, 0). It is a `@cell`
# placed as a **child**, so the fill's recursive read is visible.
@gf.cell
def region() -> gf.Component:
    r = gf.Component("region")
    r.add_polygon([(0, 0), (40, 0), (40, 40), (0, 40)], (1, 0))
    return r


@gf.cell
def dummy(size: float = 5.0) -> gf.Component:
    """The fill cell: one 5 x 5 µm square on DUMMY (3, 0)."""
    c = gf.Component("dummy")
    c.add_polygon([(0, 0), (size, 0), (size, size), (0, size)], (3, 0))
    return c
```

## A basic fill

`fill_layers` names the region to fill, here the square with a keepout of 0. At
a 5 µm cell + 2 µm space = **7 µm pitch**, six fit per side: 36 dummies, drawn as
six **array references**.

```gdsf
filled = gf.Component("filled")
filled << region()
filled.fill(
    fill_cell=dummy,
    fill_layers=[((1, 0), 0)],
    x_space=2.0,
    y_space=2.0,
)

print(
    "references placed          :",
    len(filled.insts),
    "(one region + one array per row)",
)
print(
    "parent's own polygons (3,0):",
    len(filled.polygons((3, 0))),
    "  <- every dummy is a reference",
)
print("dummy area                 :", filled.area((3, 0)), "µm²  (36 x 25)")
gf.plot(filled, width=420, height=420)
```

## Keep-outs: `exclude_layers`

`exclude_layers` is subtracted from the fill region, so no dummy overlaps it. The
`(layer, keepout)` keepout grows the exclusion by that distance — here 1 µm around
a block on M2 (2, 0).

```gdsf
carved = gf.Component("carved")
carved << region()
carved.add_polygon([(10, 10), (30, 10), (30, 30), (10, 30)], (2, 0))
carved.fill(
    fill_cell=dummy,
    fill_layers=[((1, 0), 0)],
    exclude_layers=[((2, 0), 1.0)],
    x_space=2.0,
    y_space=2.0,
)

print("dummy area:", carved.area((3, 0)), "µm²  <- fewer than 900")
gf.plot(carved, width=420, height=420)
```

## A keepout on the fill layer itself

A **negative** keepout on `fill_layers` shrinks the region before tiling, so no
dummy comes within that distance of the region's edge.

```gdsf
shrunk = gf.Component("shrunk")
shrunk << region()
shrunk.fill(fill_cell=dummy, fill_layers=[((1, 0), -3.0)], x_space=2.0, y_space=2.0)

print("dummy area:", shrunk.area((3, 0)), "µm²  <- the edge dummies are gone")
gf.plot(shrunk, width=420, height=420)
```

## The step: `x_space` / `y_space`, or `row_step` / `col_step`

`x_space`/`y_space` are the gap between the cells' bounding boxes; a bigger gap
means fewer, sparser dummies. An explicit `row_step`/`col_step` vector overrides
the derived step entirely.

```gdsf
for space in (0.0, 2.0, 4.0):
    c = gf.Component("grid")
    c << region()
    c.fill(fill_cell=dummy, fill_layers=[((1, 0), 0)], x_space=space, y_space=space)
    print(
        f"x_space={space:>3}: {len(c.insts):>2} refs, dummy area {c.area((3, 0)):>6.0f} µm²"
    )

stepped = gf.Component("stepped")
stepped << region()
stepped.fill(
    fill_cell=dummy,
    fill_layers=[((1, 0), 0)],
    row_step=(10.0, 0.0),
    col_step=(0.0, 10.0),
)
print(
    "10 µm step   :",
    len(stepped.insts),
    "refs, dummy area",
    stepped.area((3, 0)),
    "µm²",
)
```

## The fill cell is shared, not baked

A tile is a reference to the one `dummy` cell — the parent holds **no** dummy
polygons of its own — so a filled layout adds instances, not geometry.

```gdsf
print("dummy cell key            :", dummy().key)
print("references in `filled`    :", len(filled.insts))
print("own boundaries on (3, 0)  :", len(filled.polygons((3, 0))))
print("-> the dummies live in one realized cell, drawn once per position")
```

## Things to poke at

- **`fill_regions` / `exclude_regions` are refused.** They need a KLayout
  `Region`, which gdsfactory10 has none of; a non-empty one raises a `ValueError` that
  points at `fill_layers`. Try it.
- **`n_threads`, `tile_size`, `tile_border`, `multi` are ignored.** gdsfactory10 computes
  the whole region in one pass — no tiling, no threads. `multi` picks gdsfactory9's
  second strategy; gdsfactory10 has only the one.
- **Big fills are O(placements) small booleans.** Each candidate is a
  `box − region` difference. Fine for a die; a finely stepped full reticule
  would want interval arithmetic (a later optimization, not a re-model).
- **The grid moves with the bbox.** The anchor is the component's lower-left
  corner; changing that bbox can shift gdsfactory10's grid. This notebook does not
  establish an identical gdsfactory9 anchoring rule.
- **It reads through children, on purpose.** Unlike the region ops
,
  `fill` reads recursively — its premise is the occupied layout — which is safe
  because it only **adds** a reference and never edits a child.
