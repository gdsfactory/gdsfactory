# Getting started

*Generated from [`notebooks/getting-started.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/getting-started.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

Build a straight optical waveguide with two ports, view it in the notebook, and
export it to a GDS file.

Use a Python kernel with **gdsfactory10** installed. Run the cells in order
with **Shift+Enter**, or choose **Run All**. Layout dimensions are in
micrometers (µm) and port angles are in degrees.

## Set up a store

gdsfactory saves built cells in a cache called a *store*. This tutorial opens
a fresh store in a temporary directory, which also holds the GDS export.

```gdsf
from pathlib import Path
from tempfile import mkdtemp

import gdsfactory as gf

tutorial_dir = Path(mkdtemp(prefix="gdsf-getting-started-"))
gf.open_store(str(tutorial_dir / ".gdsf"))
```

## Define the waveguide profile

A cross-section describes what you would see if you cut across the waveguide.
Here it contains one band on GDS layer `(1, 0)` (layer 1, datatype 0). The band
extends half the width to each side of the centerline.

`@gf.xsection` makes the profile a reusable function of `width`. Its `core`
gives the layer and the two edges of the band. Use that same profile for the
rectangle and both ports so their widths match.

```gdsf
@gf.xsection
def waveguide_section(width: float = 0.5) -> gf.CrossSection:
    half_width = width / 2
    return gf.CrossSection("box", [((1, 0), -half_width, half_width)], domain="optical")
```

## Define the waveguide cell

A `Component` holds layout geometry and ports. A **port** marks where another
component can connect and records the position, outward angle, and
cross-section at that point.

`@gf.cell` turns the function below into a cell factory. Calling it builds a
component from the requested length and width. The rectangle runs from
`x = 0` to `x = length`. Port `o1` faces left (180°), and `o2` faces right (0°).

```gdsf
@gf.cell
def waveguide(length: float = 10.0, width: float = 0.5) -> gf.Component:
    profile = waveguide_section(width=width)
    layer, y_min, y_max = profile.core

    component = gf.Component("waveguide")
    component.add_rectangle(layer, 0, y_min, length, y_max)
    component.add_port("o1", 0, 0, 180, profile)
    component.add_port("o2", length, 0, 0, profile)
    return component
```

## Build and view the waveguide

Build an 8 µm waveguide using the default width of 0.5 µm. You should see two
port names, an area of 4 µm², and a long, narrow rectangle.

```gdsf
guide = waveguide(length=8.0)
print("Ports:", guide.ports.names())
print(f"Area: {guide.area():g} µm²")
gf.plot(guide, width=520, height=240)
```

## Reuse a built cell

With the same code and arguments, the factory reuses the cell in the store.
Change the length and you get a separate cell with its own name. Both
comparisons below should print `True`.

```gdsf
same_guide = waveguide(length=8.0)
longer_guide = waveguide(length=12.0)

print("Same cell name:", same_guide.cell_name() == guide.cell_name())
print("Different cell name:", longer_guide.cell_name() != guide.cell_name())
```

## Use a built-in component

`gf.components.straight` builds a straight waveguide for you. Pass
`cross_section="strip"` to use the built-in strip profile. If the component
name comes from configuration, pass that name to `gf.get_component`.

```gdsf
straight = gf.components.straight(length=8.0, cross_section="strip")
bend = gf.get_component("bend_euler")

print("Straight ports:", straight.ports.names())
print("Bend ports:", bend.ports.names())
```

## Export and read back the layout

Write the waveguide to GDSII, a file format for chip layouts. `gf.read_gds`
returns a list of components. This file has one component, and its area
should still be 4 µm².

```gdsf
gds_path = tutorial_dir / "waveguide.gds"
gf.write_gds([guide], str(gds_path))
print(f"GDS file: {gds_path}")

imported_cells = gf.read_gds(str(gds_path))
print(f"Imported area: {imported_cells[0].area():g} µm²")
```

## Next steps

Try passing `width=1.0` when you build `guide` in **Build and view the waveguide**.
Rerun that cell and the export to see how the plot and area change.

Continue with [Compose and route](compose-and-route.md) to place components
and connect their ports.
