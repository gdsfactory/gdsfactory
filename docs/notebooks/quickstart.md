# gdsfactory10 quickstart

gdsfactory10 is a Python SDK for chip layouts. You author components in Python; the
geometry lands in one shared Rust model and store, and every length is in
**microns**.

This notebook walks through the pieces you reach for most: declaring cells,
composing them from references and ports, routing, pins and padding, booleans,
inspecting geometry, rendering and writing GDS.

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

## Compose from references

`c.add_ref(child)` places a cell; `instance.connect(port, other)` snaps it by
its ports; `c.add_port(port=...)` re-exports a child's port at the parent.

```gdsf
import gdsfactory as gf


@gf.cell
def make_arm(length: "float" = 5.0, radius: "float" = 5.0) -> "gf.Component":
    c = gf.Component("arm")
    s1 = c.add_ref(gc.straight(length=length))
    bend = c.add_ref(gc.bend_euler(radius=radius))
    bend.connect("o1", s1["o2"])
    s2 = c.add_ref(gc.straight(length=length))
    s2.connect("o1", bend["o2"])
    c.add_port("o1", port=s1["o1"])
    c.add_port("o2", port=s2["o2"])
    return c


arm = make_arm()
print("ports:", arm.ports.names())
print("bbox: ", arm.bbox())
print("area: ", arm.area())
```

## Routing

Plan ordered port pairs with `gf.plan.manhattan`, even for a single connection.
The planner reads `optical_route.properties` to reserve 5 µm on each side of a turn.
Call `optical_route(router, spines)` to place the matching bends and straights.
The call raises if any spine is left unplaced. See [Planners and materializers](planners-and-materializers.md)
for custom cells and failed connections.

```gdsf
from gdsfactory._materializers import bends_and_straights


@gf.materializer(bend=gf.expr("radius"))
def optical_route(c: gf.Component, spines: list[gf.Spine], radius: float = 5.0) -> None:
    bends_and_straights(c, spines, radius=radius)


router = gf.Component("router")
xs = gf.components.straight(length=1).ports["o1"].cross_section
start = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
end = gf.Port(center=(30, 20), orientation=180, cross_section=xs)
spines = gf.plan.manhattan([(start, end)], properties=optical_route.properties)
optical_route(router, spines)
print("elements:", router.element_count())
print("bbox:    ", router.bbox())
```

## Pins and padding

`add_pins` marks each optical port with a pin polygon; `add_padding` surrounds
the device with a keep-out layer.

```gdsf
import gdsfactory.add_pins as pins

padded = gc.straight(length=5).copy()  # Edit a copy, not the stored realization.
pins.add_pins(padded)
gf.add_padding(padded, default=2.0)
print("after pins + padding:", padded.element_count(), "elements")
print("bbox:", padded.bbox())
```

## Booleans

`gf.boolean(a, b, "not" | "and" | "or" | "xor")` operates on the stroked
geometry and returns a new component.

```gdsf
overlap = gf.Component("overlap")
overlap.add_rectangle((1, 0), 3, -1, 6, 1)
cut = gf.boolean(gc.straight(length=10), overlap, "not")
print("straight minus overlap:", cut.area())
```

## Inspect the geometry

`bbox`, `area`, `ports` and `get_polygons` read back the stored model.

```gdsf
print("layers:  ", list(arm.get_polygons()))
print("rectangles on (1, 0):", len(arm.get_polygons(layer=(1, 0))))
print("selected cell:", gf.leaf_of(arm.cell_name()))
```

## Render

`gf.plot` draws the layout in-process — no viewer binary, no subprocess — and
shows it inline in a notebook.

```gdsf
gf.plot(arm, width=520, height=360)
```

## Write and read GDS

`write_gds` pulls the referenced hierarchy from the store; `read_gds` reads it
back as components.

```gdsf
out = Path(tempfile.mkdtemp(prefix="gdsf-quickstart-")) / "quickstart.gds"
gf.write_gds([arm], str(out))
print("wrote", out.name, "->", [c.cell_name() for c in gf.read_gds(str(out))])
```

## Netlist and beyond

`get_netlist` returns the placed instances, the connections between their ports
and the component's own ports. From here the same model feeds the schematic, the
simulation engines and the portable realization store.

```gdsf
netlist = arm.get_netlist()
print("instances:", len(netlist["instances"]))
print("nets:     ", len(netlist["nets"]))
print("ports:    ", sorted(netlist["ports"]))
```

## Next

- Explore `gf.plan`, `gf.cross_section`, `gf.add_pins`,
  `gf.components` and `gf.get_component`.
- Open the project in a host application to see the same cells realized from the
  store.
