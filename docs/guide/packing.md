# Packing components

A single component is a building block; a layout is many of them side by side.
gdsfactory10 has two tools for that. `gf.grid` lays components out in a regular grid,
cell by cell, and returns one `Component`. `gf.pack` packs a list of components
into rectangular bins and returns a **list of `Component`s** — one for each
filled bin, which is the difference that trips people up when they first reach
for it.

Both take components (or the factory names that build them) and arrange them by
their bounding boxes. `grid` is for a known, uniform arrangement — a parameter
sweep. `pack` is for irregular shapes whose sizes you do not want to compute by
hand: it tries to fill a rectangle, and you can cap the rectangle's size to get
as many bins as the shapes need.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## A parameter sweep on a grid

`gf.grid` takes a sequence of components and a `spacing`, and places them row
by row. Here a sweep of tapers — every combination of three input widths and
four output widths — is arranged as three rows of four.

```gdsf
import gdsfactory as gf

sweep = []
for width1 in (1, 6, 9):
    for width2 in (1, 2, 4, 8):
        sweep.append(gf.components.taper(length=10, width1=width1, width2=width2, layer=(1, 0)))

g = gf.grid(tuple(sweep), spacing=(1, 1), shape=(3, 4))
g.plot()
```

`spacing` is one number for both axes or an `(x, y)` pair. `shape` is
`(rows, columns)` and `align_x`/`align_y` choose which edge of each cell is
pinned to the grid point — `center` (the default), `xmin`, `xmax`, `ymin`,
`ymax` or `origin`. An uneven spacing makes the rows and columns visible:

```gdsf
g = gf.grid(
    tuple(sweep),
    spacing=(4, 8),
    shape=(3, 4),
    align_x="xmin",
    align_y="ymin",
)
g.plot()
```

## Packing into a bin

`gf.pack` takes a list (or tuple) of components and returns the bins it filled.
`aspect_ratio` is the `(width, height)` shape the packer aims for, and `spacing`
is the minimum gap between neighbouring shapes.

```gdsf
squares = [gf.components.rectangle(size=(i, i), layer=(1, 0)) for i in range(1, 10)]

packed = gf.pack(
    squares,
    spacing=1.25,
    aspect_ratio=(2, 1),
    max_size=(None, None),
    density=1.05,
    sort_by_area=True,
)
bin0 = packed[0]
bin0.plot()
```

`max_size=(None, None)` lets the bin grow as large as it needs, so everything
fits in a single bin. `density` trades packing tightness for computation — values
closer to `1` pack tighter — and `sort_by_area` sorts the shapes before placing
them. The bin's own bounding box tracks the aspect ratio it was asked for:

```gdsf
for ratio in ((1, 1), (2, 1), (1, 2)):
    bins = gf.pack(squares, spacing=1.25, aspect_ratio=ratio, max_size=(None, None), sort_by_area=True)
    print(f"aspect {ratio}: {len(bins)} bin, {bins[0].xsize:.1f} x {bins[0].ysize:.1f} um")
```

## As many bins as it takes

Set `max_size` to cap the bin, and `pack` returns as many bins as the shapes
need. This is the "pack many shapes onto 500 x 500 dies" case — here 120 random
ellipses:

```gdsf
import numpy as np

np.random.seed(1)
blobs = [gf.components.ellipse(radii=tuple(np.random.rand(2) * n + 2), layer=(1, 0)) for n in range(120)]

dies = gf.pack(
    blobs,
    spacing=4,
    aspect_ratio=(1, 1),
    max_size=(500, 500),
    density=1.05,
    sort_by_area=True,
)
len(dies)
```

Each element of `dies` is a `Component` holding its own share of the shapes:

```gdsf
dies[0].plot()
```

Packing is NP-hard, so `pack` slows down as the list grows. For hundreds of
shapes, pre-pack a few dozen at a time and pack the resulting bins again.

## Labelling packed shapes

`gf.pack` accepts a `text` argument, but its shelf packer does not honour it —
packing decides where each shape lands, so a label has to be placed after the
fact. `Component.add_label` annotates geometry without adding anything to the
mask; label each placed shape at its centre to identify it:

```gdsf
labelled = gf.pack(squares, spacing=1.25, aspect_ratio=(2, 1), max_size=(None, None), sort_by_area=True)[0]
for index, reference in enumerate(labelled.insts.values()):
    labelled.add_label(layer=(66, 0), text=f"D{index}", position=reference.center)
labelled.plot()
```

The labels are stored on the component and can be read back:

```gdsf
len(list(labelled.get_labels()))
```

## Next

- [On a grid](grid.md) — database units, snapping and the `gf.grid` helpers.
- [Component basics](geometry.md) — polygons, references, ports and labels.
- [Cells, naming and caching](cells.md) — how a factory becomes a stored cell.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
  differs from gdsfactory9.
