# Corner modes

A polygon **offset** grows or shrinks a shape by a fixed distance: a *dilation*
for a positive distance, an *erosion* for a negative one. Every corner of the
original shape has to be met by the offset boundary, and how that meeting happens
is the **corner mode**. The shifted edges can meet at a sharp point or stop
short, with a flat cut joining their ends.

`Component.offset` and `Component.over_under` accept the five named
`gf.typings.CornerMode` values and the additional integer mode 5.
The choice limits how far each edge can extend in its own direction
past the original vertex. It affects outward corners when growing and
reentrant corners when shrinking.

Sizing, closing and named repairs are related but not interchangeable.
Check the final geometry against the applicable design rules.

The blocks below run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## A shape to stress the corners

Start with a deliberately awkward test shape: a ring of narrow triangles that
overlap at sharp angles, so an offset has to resolve many concave and convex
corners at once. The factory is a `@gf.cell`, so it is named and cached, and
every block below places the same realized cell.

```gdsf
import gdsfactory as gf
import numpy as np

@gf.cell
def extreme_shape(layer=(64, 0)):
    c = gf.Component()
    triangle = gf.components.triangle4(x=1, y=12, spacing=0, layer=layer)
    for angle in np.arange(0, 180, 180 / 9):
        t = c << triangle
        t.rotate(angle)
        t.x = 0
        t.y = 0
    c.flatten()
    return c

extreme_shape().plot()
```

## Growing and shrinking a layer

`offset(layer, distance, corner_mode=2)` dilates each region on `layer` by
`distance` microns and **rebakes** the layer to a single merged region set, so
the result is one shape rather than one grown copy per input polygon. A positive
`distance` grows outward:

```gdsf
grown = extreme_shape().copy()
grown.offset(layer=(64, 0), distance=1)

c = gf.Component("dilate")
c << extreme_shape()
c << grown
c.plot()
grown.bbox()
```

A negative `distance` erodes — the offset boundary cuts inward, and thin
features can disappear entirely:

```gdsf
shrunk = extreme_shape().copy()
shrunk.offset(layer=(64, 0), distance=-0.4)

c = gf.Component("erode")
c << extreme_shape()
c << shrunk
c.plot()
shrunk.bbox()
```

## Closing gaps and opening slits

`over_under(layer, distance)` is the morphological **closing**: grow by
`distance`, then shrink by it. The two steps leave the outline roughly where it
was but can weld gaps up to twice the distance. This is not a guarantee
that every gap now satisfies a spacing rule.

```gdsf
closed = extreme_shape().copy()
closed.over_under(layer=(64, 0), distance=0.5)

c = gf.Component("closing")
c << extreme_shape()
c << closed
c.plot()
closed.bbox()
```

Use `fix_width` for narrow features and `fix_spacing` for narrow gaps.
Compare how they affect the test shape, not just the bounding boxes.

```gdsf
narrow = extreme_shape().copy()
narrow.fix_width(layer=(64, 0), min_width=1.0)

wide = extreme_shape().copy()
wide.fix_spacing(layer=(64, 0), min_space=1.0)

narrow.bbox(), wide.bbox()
```

`fix_spacing` fills the facing edge spans strictly closer than the
minimum, then checks the snapped result. It is not a general DRC check.
A repair that cannot converge raises before writing the layer. It reads
through the placements, as gdsfactory9 did, and adds only what the repair
brings to the component's own layer, so a placed child stays untouched.
`size_bias` and `smooth_factor` are gdsfactory9's knobs: a span fill has
nothing to bias, and every pass is already snapped to the grid, so both are
accepted and change nothing.

## Corner modes

`gf.typings.CornerMode` is gdsfactory9's enum, an `IntEnum` whose members name
the five join styles. The integer each member carries is what `offset` and
`over_under` take as `corner_mode`:

```gdsf
from gdsfactory.typings import CornerMode

[(mode.name, int(mode)) for mode in CornerMode]
```

Grow a 4 × 3 µm rectangle by 1 µm. All modes have the same bounding
box, so compare the **areas** to see the cuts:

```gdsf
def grown_area(mode):
    shape = gf.Component()
    shape.add_rectangle((64, 0), 0, 0, 4, 3)
    shape.offset(layer=(64, 0), distance=1, corner_mode=mode)
    return shape.area(layer=(64, 0))

[(mode.name, grown_area(mode)) for mode in CornerMode]
```

The default `square_limit` preserves right angles, giving a 6 × 5 µm
rectangle. `diamond_limit` cuts off four right triangles of area 0.5 µm²
each. `octagon_limit` lies between the two:

```gdsf
assert grown_area(CornerMode.diamond_limit) == 28
assert 28 < grown_area(CornerMode.octagon_limit) < 30
assert grown_area(CornerMode.square_limit) == 30
```

The larger limits matter at sharper tips. Despite its name, `no_limit`
(mode 4) caps each extension at ten times the offset. Integer mode 5
raises that cap to one hundred. See [region sizing and corner modes](../migration/divergences/region-joins.md)
for the complete table and grid-rounding caveats.

## Clipping, and stacking results on layers

`trim(left, bottom, right, top)` clips **every** layer of the component to the
box in microns — a hard boundary rather than a corner join:

```gdsf
clipped = extreme_shape().copy()
clipped.trim(left=-5, bottom=-5, right=5, top=5)

c = gf.Component("clip")
c << extreme_shape()
c << clipped
c.plot()
clipped.bbox()
```

A layer is where a design rule is applied, so keeping the input and each repair
on its own layer lets you overlay and compare them. `remap_layers({source:
target})` moves a result onto another layer; this places the original and both
repairs side by side on layers 0, 1 and 2 of one component:

```gdsf
c = gf.Component("overlay")

c << extreme_shape()
for op, min_value, target in (("fix_spacing", 1.0, (1, 0)), ("fix_width", 1.0, (2, 0))):
    repaired = extreme_shape().copy()
    if op == "fix_spacing":
        repaired.fix_spacing(layer=(64, 0), min_space=min_value)
    else:
        repaired.fix_width(layer=(64, 0), min_width=min_value)
    repaired.remap_layers({(64, 0): target})
    c << repaired

c.plot()
```

## Width thresholds

`fix_width` is a morphological **opening**: erode, then dilate. An
orthogonal track exactly as wide as the grid minimum survives. An opening
of W grid pixels uses a square spanning W−1 between the outer pixel
centers, without snapping between passes. Sloped islands use two snapped
half-width passes, not a general minimum-width DRC check.

## Next

- [Paths and cross-sections](paths.md) — how a profile extrudes into geometry,
  and where offsets meet the lines they follow.
- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [PDKs](pdk.md) — where layers and processes are declared.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's region ops
  differ from gdsfactory9.
