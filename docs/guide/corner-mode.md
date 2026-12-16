# Corner modes

A polygon **offset** grows or shrinks a shape by a fixed distance: a *dilation*
for a positive distance, an *erosion* for a negative one. Every corner of the
original shape has to be met by the offset boundary, and how that meeting happens
is the **corner mode** — it can round the corner, cut it flat, or meet it at an
acute angle. gdsfactory9 exposes the choice as `CornerMode` (`diamond_limit`,
`octagon_limit`, `square_limit`, `acute_limit`, `no_limit`) and a `corner_mode`
argument on `Component.offset` and `Component.over_under`.

gdsfactory10 carries the same enum (`gf.typings.CornerMode`) and accepts the same
argument, so gdsfactory9 code runs. But gdsfactory10's offset is `geo`'s buffer, whose
joins are **rounded**: it does not implement five distinct corner geometries.
Only the default, `square_limit` (`2`), is accepted silently. Asking for any
other mode is **not honored** — gdsfactory10 warns and still offsets with the round
corner.
The mode is a compatibility argument, not a switch.

What the modes were really used for was repairing design rules: a
positive-then-negative offset welds gaps narrower than the minimum spacing, and a
negative-then-positive one removes features narrower than the minimum width.
gdsfactory10 names those two repairs directly as `fix_spacing` and `fix_width` — the same
`geo` buffer, but an explicit contract. This page shows the offset family, the
corner modes gdsfactory10 accepts and does not, and the named repairs.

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
was but weld any gap narrower than `2·distance` and drop any feature narrower
than `distance` — the shape of a minimum-spacing repair.

```gdsf
closed = extreme_shape().copy()
closed.over_under(layer=(64, 0), distance=0.5)

c = gf.Component("closing")
c << extreme_shape()
c << closed
c.plot()
closed.bbox()
```

`fix_spacing(layer, min_space)` and `fix_width(layer, min_width)` are the two
repairs by name, built from the same buffer. `fix_spacing` is the closing above;
`fix_width` is the mirror **opening** — erode, then dilate. An orthogonal
track exactly as wide as the grid minimum survives. An opening of W grid
pixels uses a square spanning W−1 between the outer pixel centers, without
snapping between the passes. Sloped islands use two snapped half-width
passes, not a general minimum-width DRC check. Eroding a
thin arm and growing it back does not restore it, so a large `min_width` sweeps
the arms of the test shape away, while `fix_spacing` keeps the outline:

```gdsf
narrow = extreme_shape().copy()
narrow.fix_width(layer=(64, 0), min_width=1.0)

wide = extreme_shape().copy()
wide.fix_spacing(layer=(64, 0), min_space=1.0)

narrow.bbox(), wide.bbox()
```

## Corner modes

`gf.typings.CornerMode` is gdsfactory9's enum, an `IntEnum` whose members name
the five join styles. The integer each member carries is what `offset` and
`over_under` take as `corner_mode`:

```gdsf
from gdsfactory.typings import CornerMode

[(mode.name, int(mode)) for mode in CornerMode]
```

The default `square_limit` is accepted without complaint. Any other mode warns
that it is not honored, and gdsfactory10 offsets with the round corner regardless:

```gdsf
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    octagon = extreme_shape().copy()
    octagon.offset(layer=(64, 0), distance=1, corner_mode=CornerMode.octagon_limit)

str(caught[0].message)
```

The mode cannot change the geometry, so two offsets that differ only in their
mode produce the same polygon set — gdsfactory10 ignores the choice rather than lying
about it:

```gdsf
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    square = extreme_shape().copy()
    square.offset(layer=(64, 0), distance=1, corner_mode=CornerMode.square_limit)
    diamond = extreme_shape().copy()
    diamond.offset(layer=(64, 0), distance=1, corner_mode=CornerMode.diamond_limit)

square.polygons((64, 0)) == diamond.polygons((64, 0))
```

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

## Next

- [Paths and cross-sections](paths.md) — how a profile extrudes into geometry,
  and where offsets meet the lines they follow.
- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [PDKs](pdk.md) — where layers and processes are declared.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's region ops
  differ from gdsfactory9.
