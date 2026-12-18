# Cells, naming and caching

A `Component` is one layout. A **cell** is the recipe that builds one: an
ordinary Python function that returns a `Component`. In GDS every cell needs a
name that is unique inside the file and **stable across runs** — two copies of
the same geometry must be written once and placed as references, so a file built
today still merges with one built yesterday. Naming those cells by hand is how
collisions happen.

`@gf.cell` turns a factory function into a **parametric cell**. It derives the
name from the function's name and the arguments it was called with, and it
records the result in the project's **store**. Calling the same recipe with the
same arguments is then a lookup rather than a rebuild.

Decorate every function that returns a `Component`: the decorator is what makes
the name automatic and what makes the caching work.

## Without the decorator

An undecorated factory builds a fresh, unnamed component on every call.
`gf.Component()` with no name is literally named `cell`, so two of them
collide as soon as they meet in one file (`ValueError: cell "cell" is defined
more than once`).

```gdsf
import gdsfactory as gf

def mzi_with_bend(radius=10.0):
    c = gf.Component()
    mzi = c << gf.components.mzi()
    bend = c << gf.components.bend_euler(radius=radius)
    bend.connect("o1", mzi.ports["o2"])
    return c

c = mzi_with_bend()
print(f"undecorated cell is named {c.name!r}")
```

## The `@gf.cell` decorator

Decorate the same function and the component arrives with a name built from the
function and its arguments. `@gf.cell` is the shortest form; the bare function
goes in, a cell factory comes back.

```gdsf
@gf.cell
def mzi_with_bend(radius=10.0):
    c = gf.Component()
    mzi = c << gf.components.mzi()
    bend = c << gf.components.bend_euler(radius=radius)
    bend.connect("o1", mzi.ports["o2"])
    return c

mzi_with_bend().name
```

## The name comes from the arguments

Each distinct call gets its own name: the factory's name, then the arguments
that were passed. Change an argument and the name changes with it.

```gdsf
print(mzi_with_bend().name)
print(mzi_with_bend(radius=20).name)
print(mzi_with_bend(radius=5).name)
```

The name is deterministic — the same call always lands on the same name, and
never on a random or run-dependent one. That is what lets a stored layout and a
later rebuild agree.

## The name is a structure name

A name is going into a GDSII structure, so it is written the way a structure
name has to be: letters, digits and underscores, and at most 32 characters. A
setting's punctuation is encoded rather than echoed — a minus reads `m`
(`length=-10` gives `Lm10`), a dot reads `p` (`0.5` gives `0p5`) — and a name
too long for the budget keeps a readable prefix plus eight hex digits of a
digest of the whole name, so two long calls that share a prefix stay distinct.

```gdsf
c = gf.components.die_frame_phix()
print(len(c.name), c.name)
```

The same call twice is still one cell: the digest is a function of the name, so
it is stable across runs. `.name` is capped at 32 characters; a write takes
another budget with `c.write("mask.gds", max_name_length=64)`.

Writing from a **project** adds the project name and a dot (`demo.straight_L10`)
— KLayout's `library.cell` spelling, and outside the plain
`[A-Za-z0-9_]` set a strict dataprep rule wants. `project_prefix=False`, or an
explicit `max_name_length`, writes the strict form.

The store name (next section) is not capped: it names the factory and the
settings exactly, and is what the store, the cache and `parse_cell_name` use.

## Same arguments, same cell

Caching is the other half. A factory that says what it is doing makes it
visible: called twice with the same arguments, the body runs **once**.

```gdsf
@gf.cell
def wg(length=10, width=1):
    print("building a waveguide of length", length)
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=(1, 0))
    return c

a = wg()
b = wg()
print("same name:", a.name == b.name, a.name)
```

Only one `building` line appears. The second call found the cell in the store
and returned it instead of running the body again.

## The store name behind a cell

A cell has two names. `.name` is the readable one derived from the arguments
(`wg_L10_W1`); the **store name** is what keys the result in the project's
store: the module-qualified factory plus a hash of its settings.

```gdsf
print("display name:", a.name)
print("store name:  ", a.cell_name())
```

`gf.parse_cell_name` splits that store name into its factory and key, and
`gf.cell_name` rebuilds it from the two halves.

```gdsf
factory, key = gf.parse_cell_name(a.cell_name())
print("factory:", factory)
print("key:    ", key)
print("rebuilt:", gf.cell_name(factory, key) == a.cell_name())
```

Two calls with the same arguments produce the same store name, which is exactly
why they resolve to the same cell:

```gdsf
wg().cell_name() == wg(length=10).cell_name()
```

The store lives in the project directory and persists between runs, so the
cache is not confined to one process:

```gdsf
gf.store_path()
```

`gf.clear_cache()` drops the in-process caches, but the store remains the
durable one: a cell already written is still a lookup, not a rebuild.

```gdsf
gf.clear_cache()
print(wg(length=10).name)
```

## Renaming

Because a cell is keyed by its arguments, its name is not something you edit —
`a.name = ...` raises. A stored cell's name is read-only. When you need a
different name, take a detached anonymous copy first; its name *is* writable.

```gdsf
copy = a.copy_anonymous()
copy.name = "my_waveguide"
copy.name
```

A top-level component you create yourself is a plain name you choose; it only
becomes argument-keyed when it comes from a `@gf.cell` factory.

```gdsf
top = gf.Component("top")
top << wg()
top.name
```

The read-only rule guards against two different layouts silently sharing one
name, which is the collision the decorator exists to prevent:

```gdsf
try:
    a.name = "another_waveguide"
except ValueError as error:
    print(error)
```

## Settings and info

A stored cell remembers the settings it was built from — `settings` is the input
— and lets a factory record derived properties in `info`, which is not part of
its identity.

```gdsf
@gf.cell
def stub(length=10, width=1):
    c = gf.Component()
    c.info["area"] = length * width
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=(1, 0))
    return c

print(stub(length=8, width=2).settings)
print(dict(stub(length=8, width=2).info))
```

## Next

- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [Hierarchy and references](references.md) — build cells out of cells.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
differs from gdsfactory9.
