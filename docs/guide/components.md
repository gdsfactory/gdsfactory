# Built-in components

`gf.components` is a library of ready-made parametric cells — rectangles,
circles, waveguides, bends, text and a few hundred more. Each one is a
`@gf.cell` factory: call it with settings and it returns a named `Component`.
The library mirrors gdsfactory9's, so most of what you know from
`gf.components` is spelled the same way here.

The name of a returned component encodes the arguments it was called with — for
example `rectangle_S4p5_2_L1_0_…`. That name is the key the result is cached
under in the project's store, so asking for the same settings twice is a lookup
rather than a rebuild.

Some factories default their `layer` to a **named layer** such as `'WG'` or
`'MTOP'`; others take a `(layer, datatype)` tuple. You can always pass the tuple
spelling, as the blocks below do.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Listing and inspecting

`gf.get_cells` returns the cell factories a module (or list of modules) exports
as a name-to-factory mapping:

```gdsf
import gdsfactory as gf

cells = gf.get_cells([gf.components])
print(f"{len(cells)} factories are exported from gdsfactory.components")
print(sorted(cells)[:10])
```

The shape factories live in the `gf.components.shapes` subpackage:

```gdsf
shapes = sorted(gf.get_cells([gf.components.shapes]))
print(f"{len(shapes)} shape factories:")
print(shapes)
```

Because a factory is an ordinary Python function, you can read its settings with
`inspect.signature` before you call it:

```gdsf
import inspect

print(inspect.signature(gf.components.rectangle))
```

Calling a factory returns a component you can interrogate: its name, its ports,
its bounding box, the layers it uses and how many polygons it holds.

```gdsf
r = gf.components.rectangle(size=(4.5, 2), layer=(1, 0))
r.name, r.ports, r.bbox
```

## Rectangles

`rectangle` is the simplest building block. `size` is the `(width, height)` in
microns; `centered=True` places the rectangle symmetrically about the origin
instead of growing it from `(0, 0)`.

```gdsf
gf.components.rectangle(size=(4.5, 2), layer=(1, 0)).plot()
```

## Circles and ellipses

`circle` is defined by a radius; `ellipse` by the major and minor radii
`(x, y)`. `angle_resolution` controls how finely the outline is sampled — it is
the number of degrees between consecutive polygon points, so a smaller value is
a smoother curve.

```gdsf
gf.components.circle(radius=10, angle_resolution=2.5, layer=(1, 0)).plot()
```

```gdsf
gf.components.ellipse(radii=(10, 5), angle_resolution=2.5, layer=(1, 0)).plot()
```

## Rings

`ring` draws an annulus. `radius` is the radius at the centre of the ring,
halfway between its inner and outer edge; `width` is the radial thickness. A
`ring` narrower than a full turn — anything but the default `angle=360` — is an
arc rather than a closed loop.

```gdsf
gf.components.ring(radius=5, width=0.5, angle_resolution=2.5, layer=(1, 0)).plot()
```

## Straight waveguides

`straight` places a rectangular waveguide with two optical ports, `o1` and `o2`,
one at each end. It takes a `cross_section` (the default `'strip'` profile),
which supplies the width and layer.

```gdsf
s = gf.components.straight(length=10)
s.ports
```

```gdsf
s = gf.components.straight(length=10)
s.plot()
```

## Bends

`bend_circular` sweeps a waveguide along an arc of constant `radius`. The radius
is again the centre-line radius; `angle` is the turn in degrees.

```gdsf
gf.components.bend_circular(radius=5, angle=90).plot()
```

`bend_euler` is an adiabatic bend: its curvature changes gradually along the
arc, which lowers loss compared with a circular bend. The `radius` is the
effective radius of the equivalent circular arc.

```gdsf
gf.components.bend_euler(radius=5, angle=90).plot()
```

## Text

`text` renders strings in the DEPLOF font — most of the printable ASCII
characters are available. `size` is the nominal glyph height and `justify` is
`"left"`, `"center"` or `"right"`, which positions the lines of a multi-line
string relative to one another.

```gdsf
gf.components.text(
    text="Hello world!\nMultiline text\nLeft-justified",
    size=10,
    justify="left",
    layer=(1, 0),
).plot()
```

## Next

- [Component basics](geometry.md) — polygons, references, ports and the canvas
  every one of these factories builds on.
- [Cells, naming and caching](cells.md) — how `@cell` turns a settings call into
  a store entry and a name like `rectangle_S4p5_2_…`.
- [Paths and cross-sections](paths.md) — define a profile once and sweep it
  through the waveguides and bends above.
