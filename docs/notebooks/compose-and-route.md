# Compose and route

This tutorial builds a component from other components: placing references,
connecting them by their ports, routing, and reading back the result. Run
each code cell with **Shift+Enter**, or use **Run all**.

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

## Compose from references

`c.add_ref(child)` places a cell; `instance.connect(port, other)` snaps it by
its ports; `c.add_port(port=...)` re-exports a child's port at the parent.

```gdsf
import gdsfactory as gf
import gdsfactory.components as gc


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
