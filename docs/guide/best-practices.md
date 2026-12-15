# Best practices

A gdsfactory10 layout is a set of **recipes**: ordinary Python functions that build a
`Component` and declare their inputs as arguments. A handful of habits make
those recipes pleasant to compose and cheap to rebuild — and most of them are
less about style than about the two things GDS cares about: a **name that is
stable across runs** and **geometry that lands on the grid**.

The biggest lever is the project's **store**. A cell built by a decorated
factory is keyed by its inputs and remembered, so a layout is assembled from
shared, cached pieces rather than re-derived. Writing your cells so the store
can recognise them is what makes a design fast to build and safe to merge.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Name every cell

An undecorated `gf.Component()` is anonymous, and its default name is the
literal string `cell`. Two of them cannot coexist in one layout.

```gdsf
import gdsfactory as gf

c = gf.Component()
print("an unnamed component is named", repr(c.name))
```

Naming them by hand is not the fix. Two components can be given the same name,
and the collision only shows when they meet in one file:

```gdsf
a = gf.Component("my_cell")
a << gf.components.straight(length=10)
b = gf.Component("my_cell")
b << gf.components.straight(length=11)

top = gf.Component("top")
top << a
top << b
try:
    top.write_gds("collisions.gds")
except ValueError as error:
    print(error)
```

The fix is to decorate the recipe. `@gf.cell` derives the name from the
function and the arguments it was called with, so every distinct call gets its
own name and no call can silently collide with another:

```gdsf
@gf.cell
def my_cell(length=10):
    c = gf.Component()
    c << gf.components.straight(length=length)
    return c

print(my_cell(length=11).name)
print(my_cell(length=12).name)
```

Decorate **every** function that returns a `Component`. The name is then
automatic and run-independent, which is exactly what lets a cell written today
merge with one written tomorrow.

## Keep geometry on the grid

A GDS coordinate is an integer number of database units; gdsfactory10 snaps every
stored vertex to the 1 nm grid. Work in values that already land on it, and
check them before a layout is written. `gf.snap` exposes the grid as plain
functions:

```gdsf
from gdsfactory import snap

snap.snap_to_grid(1.0004), snap.is_on_grid(1.5)
```

When a value *must* be on the grid, `assert_on_grid` turns a violation into an
error instead of a silently rounded coordinate:

```gdsf
try:
    snap.assert_on_grid(1.0005)
except ValueError as error:
    print(error)
```

A shape meant to be `1.4 nm` wide rounds down to `1 nm`; one meant to be
`1.6 nm` rounds up to `2 nm`. Neither is wrong on its own, but two pieces that
were supposed to meet can end up a nanometre apart. Keeping the intended
dimensions on the grid — and asserting it where it matters — avoids the gap.

## Place with ports, not coordinates

Every component built for reuse should expose its connections as **ports**.
A port is a named anchor with a centre, a width, an orientation and a layer;
placing a neighbour by raw coordinates means recomputing arithmetic that a port
already knows.

This placement is fragile — the second straight is moved by a guessed offset,
and the two no longer share an interface:

```gdsf
c = gf.Component("manual")
wg1 = c << gf.components.straight(length=10)
wg2 = c << gf.components.straight(length=10)
wg2.movex(10.5)
c.plot()
```

`connect` places a reference so one of its ports meets another's, with no manual
arithmetic. Add ports in the first place and the connection is exact:

```gdsf
c = gf.Component("connected")
wg1 = c << gf.components.straight(length=10)
wg2 = c << gf.components.straight(length=10)
wg2.connect("o1", wg1.ports["o2"])
c.plot()
```

Export the ports you want the parent to offer by copying them onto it. A child's
ports do not become the parent's automatically:

```gdsf
c.add_ports(wg1.ports, prefix="in_")
c.add_ports(wg2.ports, prefix="out_")
list(c.ports)
```

## One responsibility per cell

A recipe that tries to express every variation through its own arguments grows
an unreadable signature. Each new knob is another combination to name, document
and test — and the cell ends up knowing things its caller should decide.

Consider a cell that hard-codes the components *and* the parameters of the
thing it builds:

```gdsf
@gf.cell
def mzi_with_bend_overly_complicated(
    mzi_delta_length: float = 10.0,
    mzi_length_y: float = 2.0,
    mzi_length_x: float = 0.1,
    bend_radius: float = 10,
    bend_cross_section="strip",
):
    c = gf.Component()
    mzi1 = c << gf.components.mzi(
        delta_length=mzi_delta_length,
        length_y=mzi_length_y,
        length_x=mzi_length_x,
    )
    bend1 = c << gf.components.bend_euler(
        radius=bend_radius, cross_section=bend_cross_section
    )
    bend1.connect("o1", mzi1.ports["o2"], allow_width_mismatch=True)
    c.add_port("o1", port=mzi1.ports["o1"])
    c.add_port("o2", port=bend1.ports["o2"])
    return c


mzi_with_bend_overly_complicated(bend_radius=100).plot()
```

Better: one responsibility per cell. The cell composes **a** bend onto **an**
MZI; *which* MZI and *which* bend are the caller's choice, so take them as
factory arguments and call them:

```gdsf
from functools import partial


@gf.cell
def mzi_with_bend(mzi=gf.components.mzi, bend=gf.components.bend_euler):
    c = gf.Component()
    mzi1 = c << mzi()
    bend1 = c << bend()
    bend1.connect("o1", mzi1.ports["o2"], allow_width_mismatch=True)
    c.add_port("o1", port=mzi1.ports["o1"])
    c.add_port("o2", port=bend1.ports["o2"])
    return c
```

Now a variation is a *factory* passed in, not a parameter the cell must model.
`functools.partial` pins a factory's defaults to make exactly the variant you
need:

```gdsf
bend_big = partial(gf.components.bend_euler, radius=100)
mzi_with_bend(bend=bend_big).plot()
```

## Let the store cache for you

A decorated cell is content-addressed: two calls with the same arguments land on
the same stored result. Build a cell twice and the body runs **once**.

```gdsf
builds = {"n": 0}


@gf.cell
def wg(length=10):
    builds["n"] += 1
    c = gf.Component()
    c << gf.components.straight(length=length)
    return c


wg()
wg()
wg(length=10)
print("times the body ran:", builds["n"])
```

The store lives in the project directory and outlives the process, so the same
lookup happens on the next run, not just within one:

```gdsf
gf.store_path()
```

That is the payoff: give a recipe a stable name and the store does the memoising,
so a large layout is a graph of shared, already-built cells.

## Next

- [Cells, naming and caching](cells.md) — how `@cell` derives a name and keys
  the store.
- [On a grid](grid.md) — database units, the snap helpers and all-angle cells.
- [Hierarchy and references](references.md) — build cells out of cells.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
  differs from gdsfactory9.
