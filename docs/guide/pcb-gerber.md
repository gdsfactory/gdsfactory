# PCB and Gerber layouts

gdsfactory10 can write a `Component`'s geometry out as a **Gerber X2** fabrication
package. This is the same path a gdsfactory9 layout takes to a PCB CAM tool: the
"layers" of the layout become the copper and mechanical images of a board, and
one file per layer plus a Ucamco `.gbrjob` job file lands in an output directory.

gdsfactory10 carries **no board-level model and no Gerber importer**. There is no
component class that knows about stackups, nets or drills — you draw the board
as polygons on layers and map those layers to Gerber file functions at export
time. Drills, solder mask, paste and PCB netlists are outside what
`gf.export.to_gerber` writes; add those through your PCB/CAM workflow.

Watch the **units**. Layout coordinates are in microns, while the Gerber `%MO`
unit is millimetres by default, so `to_gerber` scales microns to millimetres as
it writes (`GerberOptions.layout_unit="um"`, `mode="mm"`). Set
`layout_unit="mm"` only when the component's coordinates are already in
millimetres.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Draw a board

A board is just a component. Named layers like `'M1'` and `'M2'` stand in for
the copper; `'FLOORPLAN'` for the outline. This one is a 40 mm × 25 mm two-layer
RF test coupon — a top-copper trace with two pads, and a ground plane on the
back copper.

```gdsf
import gdsfactory as gf
from gdsfactory.gpdk import LAYER

board = gf.Component("rf_test_coupon")

# Outline: 40 mm by 25 mm. Coordinates are in microns.
board.add_polygon([(0, 0), (40_000, 0), (40_000, 25_000), (0, 25_000)], layer=LAYER.FLOORPLAN)

# Top copper: a 0.5 mm-wide trace and two pads.
board.add_polygon(
    [(5_000, 12_250), (35_000, 12_250), (35_000, 12_750), (5_000, 12_750)],
    layer=LAYER.M1,
)
for x in (3_000, 35_000):
    board.add_polygon(
        [(x, 10_000), (x + 2_000, 10_000), (x + 2_000, 15_000), (x, 15_000)],
        layer=LAYER.M1,
    )

# Bottom copper: a ground plane beneath the trace.
board.add_polygon(
    [(5_000, 5_000), (35_000, 5_000), (35_000, 10_000), (5_000, 10_000)],
    layer=LAYER.M2,
)

board.plot()
```

The two copper layers and the outline are separate entries in `layers()`:

```gdsf
sorted(board.layers())
```

## Write the Gerber package

Map each layout layer to a filename and a Gerber X2 **file function**, so CAM
software can identify the layer's role without relying on its name alone.
`GerberLayer` carries the name, the function list and the polarity;
`GerberOptions` the unit, mode and resolution; `BoardOptions` the `.gbrjob`
extras.

```gdsf
from pathlib import Path

from gdsfactory.export import BoardOptions, GerberLayer, GerberOptions, to_gerber

gerber_dir = Path("build/rf_test_coupon_gerbers")

written = to_gerber(
    component=board,
    dirpath=gerber_dir,
    layermap_to_gerber_layer={
        LAYER.M1: GerberLayer(name="F_Cu", function=["Copper", "L1", "Top"], polarity="Positive"),
        LAYER.M2: GerberLayer(name="B_Cu", function=["Copper", "L2", "Bot"], polarity="Positive"),
        LAYER.FLOORPLAN: GerberLayer(name="Edge_Cuts", function=["Profile", "NP"], polarity="Positive"),
    },
    options=GerberOptions(mode="mm", layout_unit="um", resolution=1e-6),
    board=BoardOptions(n_layers=2),
)

print(*written, sep="\n")
```

Each Gerber image is plain text. Its header names the role, fixes the coordinate
format and declares the unit; the polygons follow. `%FSLAX46Y46*%` is four
integer digits and six decimal digits, matching the `1e-6` resolution, and
`%MOMM*%` says the coordinates are millimetres.

```gdsf
top_copper_text = (gerber_dir / "F_Cu.gbr").read_text()
print("\n".join(top_copper_text.splitlines()[:8]))
```

```gdsf
assert "%MOMM*%" in top_copper_text
assert "%FSLAX46Y46*%" in top_copper_text
```

The top-copper extents are 3,000–37,000 µm across and 10,000–15,000 µm up. The
micron-to-millimetre scale is visible in the coordinates of the first polygon in
the same file:

```gdsf
first_coordinate = next(
    line for line in top_copper_text.splitlines() if line.startswith("X")
)
first_coordinate
```

## The job file

The Ucamco `.gbrjob` file records the board size in millimetres, the copper-layer
count and every image's file function. Keep it next to the images and preserve
their names.

```gdsf
import json

job = json.loads((gerber_dir / "rf_test_coupon.gbrjob").read_text())
job["GeneralSpecs"]
```

```gdsf
[f["Path"] for f in job["FilesAttributes"]]
```

## The other exports

Gerber is one of several writers in `gf.export`. The same board writes to GDS
with `write_gds`, to a pixel grid with `to_np`, to a printable SVG with the
built-in plotter, and to a 3D layer stack with `to_3d` (when the project defines
a layer stack). These are the closest thing gdsfactory10 has to PCB deliverables — it
has no dedicated board format of its own.

```gdsf
board.write_gds("rf_test_coupon.gds")

# 50 um per pixel keeps the whole 40 mm board under a megapixel; the default
# 20 nm per pixel would want a hundred gigapixels for a board this size.
image = gf.export.to_np(board, nm_per_pixel=50_000, layers=[LAYER.M1])
image.shape, image.dtype
```

## Next

- [Component basics](geometry.md) — polygons, layers and the canvas a board is
  drawn on.
- [Layer stacks](layer-stack.md) — how a project describes copper, vias and the
  material stack a Gerber export flattens.
- [PDKs](pdk.md) — where named layers like `'M1'` and `'FLOORPLAN'` come from.
