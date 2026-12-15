# Component hierarchy

A cell factory is an ordinary Python function, and nothing stops one from
calling others. That is how a hierarchy is built: a leaf cell is placed inside a
larger one, which is placed inside a larger one still. Each placement is a
reference, so the leaf's geometry is stored once and drawn wherever the
hierarchy puts it.

The design question is **how** one factory names the cells it places. Passing a
finished `Component` works, but a factory that hardcodes its children cannot be
reused, and one that takes every child *plus* all of the child's settings grows
`N × M` parameters — one knob per subcell per subcell parameter. gdsfactory10's answer is
the `ComponentSpec`: a parameter takes a **name**, a **dict**, or a **callable**,
and the body resolves it with `gf.get_component`.

Because the resolved child is a factory reference, the nesting is recorded in the
store as a recipe, not as copied geometry: the parent's store name keys the whole
build, and its netlist names each child by factory and settings. This page builds
a hierarchy, inspects it, and flattens it.

The blocks run in order in one namespace, so a factory defined in one block is
visible in the next.

## Composing cells into larger cells

A leaf cell places nothing. Give it ports so the cells above it can connect to
it.

```gdsf
import gdsfactory as gf

@gf.cell
def wg(length=10, width=1, layer=(1, 0)):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=layer)
    c.add_port("o1", center=(0, width / 2), width=width, orientation=180, layer=layer)
    c.add_port("o2", center=(length, width / 2), width=width, orientation=0, layer=layer)
    return c

wg().plot()
```

A larger cell calls the leaf factory and places the result with `<<`. The parent
is itself a `@gf.cell`, so it is named and cached like any other.

```gdsf
@gf.cell
def wg_with_bend():
    c = gf.Component()
    s = c << wg(length=8)
    b = c << gf.components.bend_circular(radius=8)
    b.connect("o1", s.ports["o2"], allow_width_mismatch=True)
    return c

wg_with_bend().plot()
```

The parent carries its children by reference — not by copy — and gets its own
name from the decorator.

```gdsf
c = wg_with_bend()
print("display name:", c.name)
print("store name:  ", c.cell_name())
```

## Passing child cells as parameters

`wg_with_bend` always places the same leaf. To make it configurable without
enumerating every child setting, take a `ComponentSpec` and resolve it inside the
body. A `ComponentSpec` is one of three things: the **name** of a factory, a
**dict** naming it with settings, or a **callable**.

```gdsf
from functools import partial
from gdsfactory.typings import ComponentSpec

@gf.cell
def wg_with_bend2(
    waveguide: ComponentSpec = wg,
    bend: ComponentSpec = "bend_circular",
    length: float = 8,
):
    c = gf.Component()
    s = c << gf.get_component(waveguide, length=length)
    b = c << gf.get_component(bend)
    b.connect("o1", s.ports["o2"], allow_width_mismatch=True)
    return c

wg_with_bend2().plot()
```

**1. A string** names a factory in the store. Pass `"bend_euler"` and the body
resolves it — no import, no object.

```gdsf
wg_with_bend2(bend="bend_euler").plot()
```

**2. A dict** names the factory and nests its settings under `settings`.

```gdsf
gf.get_component({"component": "bend_circular", "settings": {"radius": 20}}).name
```

**3. A callable** — `functools.partial` pre-fills a factory's defaults, so you
can define a variant once and pass it around.

```gdsf
sharp = partial(gf.components.bend_circular, radius=30)
gf.get_component(sharp).name
```

## Inspecting the hierarchy

Build two levels: an `arm` that places three leaves, and a `pair` that places two
arms.

```gdsf
@gf.cell
def arm(length=6, bend_radius=6):
    c = gf.Component()
    s1 = c << wg(length=length)
    b = c << gf.components.bend_circular(radius=bend_radius)
    s2 = c << wg(length=length)
    b.connect("o1", s1.ports["o2"], allow_width_mismatch=True)
    s2.connect("o1", b.ports["o2"], allow_width_mismatch=True)
    return c

@gf.cell
def pair(length=6):
    c = gf.Component()
    a = c << arm(length=length)
    b = c << arm(length=length)
    b.movey(20)
    return c

pair().plot()
```

`insts` is the references the cell places, and each reference knows its child.
`called_cells` lists the **distinct** children — here two identical arms are one
cell placed twice, so one entry.

```gdsf
p = pair()
for ref in p.insts:
    print(ref.name, "->", ref.cell.name)
print("references:", len(p.insts))
print("distinct children:", p.child_cells())
print("called cells:", p.called_cells())
```

## How the store represents a nested build

A `@gf.cell` keys its result by the arguments it was called with. `settings`
is that input; `cell_name` is the module-qualified factory plus a hash of the
settings. Change a child parameter and the parent's key changes with it.

```gdsf
print("settings:  ", arm(length=12).settings)
print("cell_name: ", arm(length=12).cell_name())
```

The netlist makes the nesting explicit: each instance is a **factory reference** —
a `component` name and its `settings` — rather than a content address. That is
what lets the hierarchy be stored, read back, and rebuilt.

```gdsf
netlist = pair().get_netlist()
for name, instance in netlist["instances"].items():
    print(name, "->", instance["component"], instance["settings"])
```

## Flattening

`flatten` replaces every reference with the child's polygons in the parent's own
geometry, and drops the references. The parent no longer reuses the children —
its own artwork is now explicit.

```gdsf
flat = gf.Component("flat_pair")
flat << arm(length=6)
flat << arm(length=12)
print("references before:", len(flat.insts), "elements:", flat.element_count())
flat.flatten()
print("references after: ", len(flat.insts), "elements:", flat.element_count())
flat.plot()
```

A cell that still holds references is written to GDS as GDSII instances; a
flattened one is written flat.

```gdsf
pair().write_gds("hierarchy.gds")
```

## Next

- [Hierarchy and references](references.md) — placing, moving and connecting
  references.
- [Cells, naming and caching](cells.md) — how `@cell` derives a name and stores
  its result.
- [Components from YAML](yaml-components.md) — the same hierarchy as a netlist
  you can edit.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
  differs from gdsfactory9.
