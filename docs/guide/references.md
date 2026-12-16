# Hierarchy and references

A `Component` can place other components. Each placement is a **reference**:
gdsfactory9 calls it an instance, and gdsfactory10's class for it is `Instance`. A
reference carries no geometry of its own — it *points* at a child cell and holds
a placement (an origin, an angle, and whether it is mirrored). The child's
polygons are stored once and drawn wherever a reference puts them.

That indirection is the whole point of a layout format like GDSII. A large cell
placed 250 times costs one definition and 250 tiny placements, and editing the
definition updates all of them at once. gdsfactory10 keeps the distinction and lets you
read it back: a component's `insts` are the references it places, and each one
knows the cell it points at.

On this page you build a reusable cell, place references with `add_ref` and the
`<<` operator, move and rotate them independently, and walk the hierarchy. The
blocks run in order and share one namespace, so a component defined in one block
is visible in the next. Cells you place should be named — a plain
`Component()` is anonymous and cannot be written as a child — so the leaf cell
here is a small `@cell` factory.

## A reusable cell

```gdsf
import gdsfactory as gf

@gf.cell
def bowtie():
    c = gf.Component()
    c.add_polygon([(0, 0), (0, 1), (5, 1), (6, 2), (9, 2), (12, 0)], layer=(2, 0))
    return c

bowtie().plot()
```

## Placing references

`add_ref` places a component and returns the reference. `<<` is exactly the same
thing, as an operator.

```gdsf
c = gf.Component("three_refs")
leaf = bowtie()
ref1 = c.add_ref(leaf)
ref2 = c << leaf
ref3 = c << leaf
ref2.rotate(90)
ref3.rotate(180)
c.plot()
```

None of the three references copied a polygon — they all point at the same
`leaf`, so gdsfactory10 stores the geometry once. There are three placements and a
single child cell.

```gdsf
len(c.insts), c.called_cells()
```

Each reference has its own placement. `move`, `rotate` and their relatives
return the reference, so they chain.

```gdsf
m = gf.Component("moved")
r1 = m << gf.components.rectangle(size=(6, 3), layer=(1, 0))
r2 = m << gf.components.rectangle(size=(6, 3), layer=(1, 0))
r1.rotate(30)
r2.move((12, 6))
m.plot()
```

A reference also exposes its bounding-box edges as settable properties, which is
the easiest way to butt one against another.

```gdsf
a = gf.Component("aligned")
g1 = a << gf.components.rectangle(size=(8, 2), layer=(1, 0))
g2 = a << gf.components.rectangle(size=(4, 2), layer=(2, 0))
g2.xmin = g1.xmax + 2
g2.ymax = g1.ymax
a.plot()
```

## Parametric cells with `@cell`

Decorating a function that returns a component with `gf.cell` makes it a
parametric cell: gdsfactory10 names it from its module and arguments and caches the
result in the store.

```gdsf
@gf.cell
def waveguide(length=8, width=1, layer=(1, 0)):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=layer)
    c.add_port("o1", center=(0, width / 2), width=width, orientation=180, layer=layer)
    c.add_port("o2", center=(length, width / 2), width=width, orientation=0, layer=layer)
    return c
```

The name encodes the arguments, so two calls with the same arguments land on the
same cell.

```gdsf
waveguide(length=8).name, waveguide(length=12).name
```

## Inspecting the hierarchy

Build a parent that places two waveguides.

```gdsf
parent = gf.Component("parent")
wg1 = parent << waveguide(length=8)
wg2 = parent << waveguide(length=8)
wg2.movey(5)
parent.plot()
```

`parent.insts` maps the references by name, and `instance` fetches one back.
`called_cells` lists the distinct child cells the parent points at — one cell,
placed twice.

```gdsf
print(len(parent.insts), "references")
for ref in parent.insts:
    print(ref.name, "->", ref.cell.name)
print("wg2 sits at", parent.instance(wg2.name).origin)
parent.called_cells(), parent.child_cells()
```

## Connecting references

`connect` places a reference so one of its ports meets another's — no manual
arithmetic.

```gdsf
chain = gf.Component("chain")
a = chain << waveguide(length=8)
b = chain << gf.components.bend_circular()
b.connect("o1", a.ports["o2"], allow_width_mismatch=True)
chain.plot()
```

A child's ports do not become the parent's automatically; export the ones you
want by copying them with a prefix.

```gdsf
chain.add_ports(a.ports, prefix="in_")
chain.add_ports(b.ports, prefix="out_")
list(chain.ports)
```

## Arrays

A single reference can repeat a child on a grid; pass `columns`, `rows` and the
pitches to `add_ref`.

```gdsf
arr = gf.Component("array")
arr.add_ref(
    gf.components.rectangle(size=(5, 5), layer=(1, 0)),
    columns=3,
    rows=2,
    column_pitch=10,
    row_pitch=10,
)
arr.plot()
```

## Flattening

`flatten` bakes every reference into the component's own polygons and drops the
references. gdsfactory10 keeps the flattened children as dependencies, so a changed
child still rebuilds the parent; only the reuse is gone.

```gdsf
flat = gf.Component("flat")
flat << waveguide(length=8)
flat2 = flat << waveguide(length=8)
flat2.movey(5)
flat.flatten()
print(len(flat.insts), "references after flatten")
flat.plot()
```

Writing the component to GDS keeps its references as GDSII instances; a
flattened component is written out flat.

```gdsf
parent.write_gds("hierarchy.gds")
```

## Next

- [Component basics](geometry.md) — polygons, ports, connections and booleans.
- [Cells, naming and caching](cells.md) — how `@cell` turns a recipe into a
  store entry.
- [The gdsfactory9 migration guide](../migration/index.md) — what changed when
  moving from gdsfactory9.
