# Component basics

A `Component` is an empty canvas: you add polygons, references to other
components, and ports to it. Everything you build is an ordinary Python object,
and every result is cached in the project's store, so building the same cell
twice is a lookup rather than a rebuild.

All dimensions are in **microns**. Layers are `(layer, datatype)` tuples.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Polygons

Add polygons to a component on a layer. The vertices are in microns.

```gdsf
import gdsfactory as gf

c = gf.Component()
c.add_polygon([(-8, -6), (6, 8), (7, 17), (9, 5)], layer=(1, 0))
c.plot()
```

Reads are cheap, so you can inspect what you built:

```gdsf
c.element_count(), c.layers()
```

## References

Reuse geometry by placing **references** to other components. `<<` is the
sibling of `add_ref`. A reference is moved, rotated and mirrored as a unit.

```gdsf
c = gf.Component()

t = gf.components.text("Hello!")
r = gf.components.rectangle(size=(5, 10), layer=(2, 0))

text1 = c.add_ref(t)
text2 = c << t
rect = c << r

text1.movey(25)
text2.move((5, 30))
text2.rotate(45)
rect.movex(-15)
c.plot()
```

Positions can be set relative to another reference — useful for leaving a
precise gap:

```gdsf
c = gf.Component()
wg1 = c << gf.components.rectangle(size=(10, 1), layer=(1, 0))
wg2 = c << gf.components.rectangle(size=(10, 1), layer=(2, 0))
wg3 = c << gf.components.rectangle(size=(10, 1), layer=(3, 0))

wg2.xmin = wg1.xmax + 1
wg3.xmin = wg2.xmax + 1
c.plot()
```

## Ports and connections

A port is a named anchor on a component: a centre, a width, an orientation and
a layer. `connect` places a reference so one of its ports meets another.

```gdsf
@gf.cell
def straight(length=10, width=1, layer=(1, 0)):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=layer)
    c.add_port(name="o1", center=(0, width / 2), width=width, orientation=180, layer=layer)
    c.add_port(name="o2", center=(length, width / 2), width=width, orientation=0, layer=layer)
    return c


c = gf.Component("connected")
wg1 = c << straight(length=6, width=2.5, layer=(1, 0))
wg2 = c << straight(length=6, width=2.5, layer=(2, 0))
wg3 = c << straight(length=15, width=2.5, layer=(3, 0))
wg2.movey(10)
wg2.rotate(10)
wg3.movey(20)
wg3.rotate(15)
c.plot()
```

`connect` takes the port on this reference and the port it should meet.
gdsfactory10 does not require the layers to match (`allow_layer_mismatch=True`).

```gdsf
wg2.connect("o1", wg1.ports["o2"], allow_layer_mismatch=True)
wg3.connect("o1", wg2.ports["o2"], allow_layer_mismatch=True)
c.plot()
```

A component can expose its children's ports as its own:

```gdsf
c.add_port("o1", port=wg1.ports["o1"])
c.add_port("o2", port=wg3.ports["o2"])
c.ports
```

## Boolean shapes

`gf.boolean` subtracts, intersects, unions or XORs two components. gdsfactory10 has
no KLayout `Region`; the boolean is the geometry operation.

```gdsf
c = gf.Component()
outer = c << gf.components.rectangle(size=(10, 10), layer=(2, 0))
inner = c << gf.components.rectangle(size=(6, 6), layer=(2, 0))
inner.move((2, 2))
c.plot()
```

```gdsf
ring = gf.boolean(outer, inner, operation="not", layer=(2, 0))
ring.plot()
```

The Boolean `operation` is one of `not`, `and`, `or` or `xor`.

## Select whole islands

Use `gf.boolean(a, b, "and")` to cut shapes to a mask. Use `gf.select(a, b)`
to keep the **entire** islands that overlap the mask. Both return a new
component in placed coordinates. Selection groups source shapes that touch
on the same layer, even at a single corner, before testing the mask.

- `relation="overlapping"` (default) requires shared area.
- `relation="interacting"` also counts edge or point contact.
- `relation="inside"` requires the whole island to be covered. Coincident
  boundaries count.

Use `invert=True` to keep the islands that fail the test. This does not
subtract the mask or cut the islands.

Here a mask covers half the first pad, touches the second pad along an
edge, and misses the third. Each pad has area 4 µm².

```gdsf
pads = gf.Component()
for x in (0, 4, 8):
    pads.add_rectangle((1, 0), x, 0, x + 2, 2)
mask = gf.Component()
mask.add_rectangle((2, 0), 1, 0, 4, 2)
layers = {"layer1": (1, 0), "layer2": (2, 0)}
clipped = gf.boolean(pads, mask, "and", **layers)
assert clipped.area((1, 0)) == 2
assert gf.select(pads, mask, **layers).area((1, 0)) == 4
picked = gf.select(pads, mask, relation="interacting", **layers)
assert picked.area((1, 0)) == 8
rest = gf.select(pads, mask, relation="interacting", invert=True, **layers)
assert rest.area((1, 0)) == 4
picked.plot()
```

## Labels

Labels annotate a layout without adding geometry on the mask:

```gdsf
c = gf.Component()
r = c << gf.components.rectangle(size=(1, 1))
c.add_label(layer=(10, 0), text="Demo label", position=r.center)
c.plot()
```

## Write a layout

The component writes to GDS (or OASIS) at any point. In the browser the file is
written to Pyodide's in-memory filesystem.

```gdsf
c = gf.components.cross()
c.write_gds("demo.gds")
c.plot()
```

## Next

- [Hierarchy and references](references.md) — build cells out of cells.
- [Cells, naming and caching](cells.md) — how `@cell` turns a recipe into a
  store entry.
- [Paths and cross-sections](paths.md) — route waveguides with a profile.
