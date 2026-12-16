# Getting started

*Generated from [`notebooks/getting-started.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/getting-started.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

This tutorial runs in your project's Python kernel. Read each step, then run
its code cell with **Shift+Enter**, or use **Run all**. Edit the code and run it
again: this notebook is your copy, saved under `tutorials/` in the project.

Every length is in **microns**.

## Setup

The store (`.gdsf/`) is the project's derived cache. A host application opens it for you; a
standalone kernel opens it **before** importing the project library. Declaring a
cell does not run it: `@gf.cell` registers a factory, and a call realizes and
caches it.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf

# Walk up to the project root (the directory with pyproject.toml) and open its store,
# or fall back to a temporary store when running outside a project.
root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists()),
    None,
)
store = (
    (root / ".gdsf")
    if root is not None
    else (Path(tempfile.mkdtemp(prefix="gdsf-")) / ".gdsf")
)
gf.open_store(str(store))
```

## Declare a cell

A `@gf.cell` returns a `Component`: rectangles and polygons on named or
numbered layers, and ports that record their position, orientation and
cross-section.

```gdsf
import gdsfactory as gf


@gf.cell
def waveguide(length: "float" = 10.0, width: "float" = 0.5) -> "gf.Component":
    """A straight waveguide: one rectangle with a port at each end."""
    c = gf.Component("waveguide")
    c.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
    xs = gf.CrossSection("box", [((1, 0), -width / 2, width / 2)])
    c.add_port("o1", 0, 0, 180, xs)  # west, facing back
    c.add_port("o2", length, 0, 0, xs)  # east, facing forward
    return c


wg = waveguide(length=8.0)
print("cell: ", wg.cell_name())
print("ports:", wg.ports.names())
print("bbox: ", wg.bbox())
print("area: ", wg.area())
```

## Calls are cached

A call is looked up in the store by its parameters and the revisions of the code
it reads; a miss runs the body and publishes the result. Repeating a call reads
the stored cell instead of rebuilding it.

```gdsf
again = waveguide(length=8.0)
different = waveguide(length=12.0)
print("same arguments reuse the stored cell:", again.cell_name() == wg.cell_name())
print("a new argument is a new realization:  ", different.cell_name() != wg.cell_name())
```

## Cross-sections

A `CrossSection` describes the layers a port carries; `@gf.xsection` declares
one as a cached factory. The built-in `strip` is the default.

```gdsf
import gdsfactory as gf


@gf.xsection
def my_strip(width: "float" = 0.5) -> "gf.CrossSection":
    return gf.CrossSection("box", [((1, 0), -width / 2, width / 2)])


strip = gf.get_cross_section("strip")
print("built-in 'strip':", strip.name, "width", strip.width, "on layer", strip.layer)
print("a port carries one:", wg["o1"])
```

## The component library

`gf.components` ships a few hundred gdsfactory-compatible factories. Any of
them is also resolvable by name through `gf.get_component`, so a layout can be
built from data (a PDK, a saved netlist) as well as from code.

```gdsf
import gdsfactory.components as gc

print("bend_euler ports:", gc.bend_euler().ports.names())
print("mmi1x2 ports:   ", gc.mmi1x2().ports.names())
by_name = gf.get_component("gf.components.waveguides.straight.straight", length=5)
print("by name:        ", by_name.ports.names(), by_name.bbox())
```

## Render

`gf.plot` draws the layout in-process — no viewer binary, no subprocess — and
shows it inline in a notebook.

```gdsf
gf.plot(wg, width=520, height=360)
```

## Write and read GDS

`write_gds` pulls the referenced hierarchy from the store; `read_gds` reads it
back as components.

```gdsf
out = Path(tempfile.mkdtemp(prefix="gdsf-getting-started-")) / "getting-started.gds"
gf.write_gds([wg], str(out))
print("wrote", out.name, "->", [c.cell_name() for c in gf.read_gds(str(out))])
```

## Next

Open **Help → Tutorial: Compose and route** to build a component from
references and route between ports.
