# Component geometry

A `Component` is not only a container for references and ports: gdsfactory10 also gives
it a set of operations that transform its polygons. You can subtract one shape
from another, grow or shrink a feature, build an outline, merge overlapping
shapes across layers, and flatten the hierarchy away.

gdsfactory10 performs these operations on the SDK's own polygons, not through KLayout.
There is no `Region` and no `Component.get_region`; the equivalent work is done
by `gf.boolean` and by the component methods on this page, which take and
return components whose layers and polygons you can inspect directly. Distances
are in microns (the boolean's `layer1`/`layer2` select which layers each operand
is read from; the method operations name their layer directly).

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Boolean operations

`gf.boolean(a, b, operation=…)` combines the polygons of two components. The
`operation` is `not` (`a - b`), `and` (`a ∩ b`), `or` (`a ∪ b`) or `xor`; the
result is a new component on `layer`.

```gdsf
import gdsfactory as gf

E = gf.components.ellipse(radii=(10, 5), layer=(1, 0))
R = gf.components.rectangle(size=(15, 5), layer=(2, 0))

c = gf.Component("boolean_shapes")
c << E
c << R
c.plot()
```

Subtract the rectangle from the ellipse, reading each operand from its own layer
and writing the result to layer `(3, 0)`:

```gdsf
cut = gf.boolean(E, R, operation="not", layer1=(1, 0), layer2=(2, 0), layer=(3, 0))
cut.plot()
```

The other three operations differ only in `operation`:

```gdsf
for operation in ("not", "and", "or", "xor"):
    out = gf.boolean(E, R, operation=operation, layer1=(1, 0), layer2=(2, 0), layer=(3, 0))
    polygons = out.get_polygons(by="tuple")[(3, 0)]
    print(f"{operation:>3}: {len(polygons)} polygon(s) on (3, 0)")
```

## Inspecting the result

A component tells you which layers it uses and hands back the polygons, grouped
by layer, so you can measure what an operation produced.

```gdsf
polygons = cut.get_polygons(by="tuple")[(3, 0)]
print("layers:", cut.layers())
print("polygons on (3, 0):", len(polygons), "with", len(polygons[0]), "points")
```

`get_polygons(by="tuple")` returns a `{layer: [polygon, …]}` mapping; each
polygon is a list of `(x, y)` vertices in microns. Passing `layer=…` instead
returns just that layer's list.

## Offset

`Component.offset(layer, distance)` grows a feature (`distance > 0`) or shrinks
it (`distance < 0`) by pulling its boundary out or in. It works on the polygons
of `layer`, absorbing the component's references into a single region set in the
process — a copy keeps the original untouched.

```gdsf
core = gf.components.coupler_ring()
clad = core.copy()
clad.offset(layer=(1, 0), distance=1)

c = gf.Component("offset")
c << core
c << clad
c.plot()
```

## Outline

An **outline** is the difference between a grown copy and the original: the band
the offset swept out. Build it with `offset` and `gf.boolean` (here on the
ellipse `E` from the first block).

```gdsf
grown = E.copy()
grown.offset(layer=(1, 0), distance=1)
outline = gf.boolean(grown, E, operation="not", layer1=(1, 0), layer2=(1, 0), layer=(4, 0))
outline.plot()
```

## Over/under

Growing and then shrinking by the same distance is the morphological **closing**
of a region: `Component.over_under(layer, distance)` welds a gap narrower than
`distance` and drops a feature thinner than it, without moving the surviving
edges.

```gdsf
c = gf.Component("over_under")
c << gf.components.rectangle(size=(10, 1), layer=(1, 0))
strip = c << gf.components.rectangle(size=(10, 1), layer=(1, 0))
strip.movey(1.2)
c.flatten()

print("polygons before:", len(c.get_polygons(by="tuple")[(1, 0)]))
c.over_under(layer=(1, 0), distance=0.1)
print("polygons after:", len(c.get_polygons(by="tuple")[(1, 0)]))
c.plot()
```

## Union across layers

To merge shapes that sit on *different* layers, extract each layer and combine
the pieces with `or`. Here six ellipses, one per layer and each rotated a little
further, are flattened and then unioned into one region.

```gdsf
flower = gf.Component("flower")
for i in range(6):
    petal = flower << gf.components.ellipse(layer=(i + 1, 0))
    petal.rotate(15 * i)
flower.flatten()

union = None
for layer in flower.layers():
    part = flower.extract(layers=[layer])
    union = part if union is None else gf.boolean(union, part, operation="or", layer=(1, 0))

union.plot()
```

## Flatten

Hierarchy keeps repeated geometry cheap through references; `flatten` bakes
every referenced child's polygons into the component and drops the references.
The result is a flat cell with the same shapes and no instances.

```gdsf
c = gf.Component("flatten")
c << gf.components.ellipse(radii=(10, 5), layer=(1, 0))
c << gf.components.rectangle(size=(15, 5), layer=(2, 0))
print("instances before:", len(c.insts))
c.flatten()
print("instances after:", len(c.insts))
```

## Extracting and copying layers

`Component.extract(layers)` returns a copy holding only the named layers — the
gdsfactory10 spelling of a region query, with no `Region` object in between. To move or
duplicate geometry between layers instead, use `remap_layers` and `copy_layers`.

```gdsf
c = gf.Component("extract")
c << gf.components.ellipse(layer=(1, 0))
c << gf.components.triangle(layer=(2, 0))
print("layers:", list(c.get_polygons(by="tuple")))
c.extract(layers=[(1, 0)]).plot()
```

```gdsf
wg = gf.components.straight(length=10)
both = wg.copy()
both.copy_layers(layers_mapping={"WG": (2, 0)})
print("original:", wg.layers(), "copy_layers:", both.layers())
```

## Hiding the geometry

`Component.to_blackbox(layer)` returns an outline to share with someone who
should place and route a device but not see inside it: one rectangle over the
bounding box, with the same ports and pins.

```gdsf
mzi = gf.components.mzi(delta_length=20)
outline = mzi.to_blackbox(layer="FLOORPLAN")
print("same box:", outline.bbox == mzi.bbox)
print("ports:", [port.name for port in outline.ports])
print("child cells:", outline.called_cells(), "settings:", dict(outline.settings))
outline.plot()
```

The ports keep their cross-sections and `info`, so routes connect as they would to
the device. `gf.components.blackbox(component, layer)` draws the same outline as a
cell. A cell records its arguments, and a written file then holds the name and the
parameters of the outlined component, so use the method to keep those private.

## Fixing spacing and width

Two operations repair rule violations without redrawing: `fix_spacing` closes
gaps narrower than `min_space`, and `fix_width` widens features thinner than
`min_width`.

```gdsf
taper = gf.components.taper(width1=10, width2=0.5, length=5)
fixed = taper.copy()
fixed.fix_width(layer=(1, 0), min_width=1)
fixed.plot()
```

```gdsf
ring = gf.components.coupler_ring(cross_section="rib")
fixed = ring.copy()
fixed.fix_spacing(layer=(3, 0), min_space=1)
fixed.plot()
```

## Importing a GDS

`gf.import_gds` reads a cell from a GDSII file back into a component, so an
external layout can take part in the operations above. In the browser the file
lives in Pyodide's in-memory filesystem.

```gdsf
d = gf.components.ellipse()
d.write_gds("myoutput.gds")
d2 = gf.import_gds("myoutput.gds")
d2.plot()
```

## Fill and tiling

`Component.fill` tiles a fill cell as references over the region one layer
defines, minus the keepout another defines — the gdsfactory10 way to even out density
without a KLayout `Region` or tiling processor.

```gdsf
c = gf.Component("fill")
c << gf.components.ellipse(radii=(100, 50), layer=(1, 0))
fill = gf.components.rectangle(size=(1, 1), layer=(3, 0))
c.fill(fill_cell=fill, fill_layers=[("WG", -1)], exclude_layers=[((2, 0), 10)], x_space=1, y_space=1)
c.plot()
```

## Next

- [Component basics](geometry.md) — polygons, references and ports, the canvas
  these operations act on.
- [Hierarchy and references](references.md) — the references `flatten` removes.
- [Paths and cross-sections](paths.md) — the profiles behind shapes such as
  `coupler_ring` and `taper`.
- [Migrating from gdsfactory9](../migration/index.md) — the KLayout `Region` leaf
  is gone; use the boolean and the component methods above.
