# Paths and cross-sections

A `Path` is a one-dimensional centreline: an ordered list of points in microns,
carrying a start and an end angle. A `CrossSection` is a profile — a set of
strips, each on a layer with a width and an offset — that gives that line width.
Extruding a profile along a path sweeps the strips into a `Component` with
ports at the ends.

This is the waveguides-as-recipes model: the same path extruded with a `strip`
profile is a waveguide, extruded with a metal profile is a wire, and the
geometry follows wherever the line goes. `gdsfactory10` keeps the two ideas separate, so
you can build one path and reuse it with many profiles, or one profile and sweep
it along many paths.

The blocks below run in your browser, sharing one namespace top to bottom. The
component factories (`straight`, `bend_euler`) build on the same primitives you
see here.

## Building a path

The simplest path is a straight segment, and the curved segments are
`arc` (a constant-radius circular bend) and `euler` (a bend whose curvature
eases in and out). `+` concatenates paths end to end, so the next segment starts
where the previous one finished.

```gdsf
import gdsfactory as gf

p1 = gf.path.straight(length=5)
p2 = gf.path.euler(radius=5, angle=45, p=0.5, use_eff=False)
p = p1 + p2

gf.path.extrude(p, gf.cross_section.cross_section(width=0.5)).plot()
```

A `Path` stores its points as a NumPy array, and `length()` is the arc length of
the whole line.

```gdsf
p.points.shape, len(p), round(p.length(), 3)
```

`+=` and `append` extend a path in place, and `append` also accepts a list —
including a list of lists, which repeats a group of segments.

```gdsf
P = gf.Path()
P += gf.path.arc(radius=10, angle=90)
P += gf.path.straight(length=10)
P += gf.path.euler(radius=3, angle=-90)
P += gf.path.straight(length=40)
P += gf.path.arc(radius=8, angle=-45)
P += gf.path.straight(length=10)
P += gf.path.arc(radius=8, angle=45)
P += gf.path.straight(length=10)

gf.path.extrude(P, gf.cross_section.cross_section(width=0.5)).plot()
```

```gdsf
left_turn = gf.path.euler(radius=4, angle=90)
right_turn = gf.path.euler(radius=4, angle=-90)
s_turn = [left_turn, right_turn]

P = gf.Path()
P.append([s_turn, s_turn, s_turn])

gf.path.extrude(P, gf.cross_section.cross_section(width=0.5)).plot()
```

A path is an ordinary object: `copy`, `rotate`, `move` and `mirror` transform
it, and the transform carries to whatever you extrude.

```gdsf
p2 = P.copy().rotate(45)
gf.path.extrude(p2, gf.cross_section.cross_section(width=0.5)).plot()
```

## Cross-sections

A cross-section gives the path a width. The simplest form is a single strip on
one layer; `extrude` puts ports `o1` and `o2` at the ends.

```gdsf
x = gf.cross_section.cross_section(width=1.5, layer=(1, 0))
c = gf.path.extrude(gf.path.straight(length=15), x)
c.ports["o1"], c.ports["o2"]
```

```gdsf
c.plot()
```

A richer profile adds *auxiliary strips* — trenches or a sleeve beside the
core — as `(layer, minimum, maximum)` tuples, absolute transverse bounds in
microns. The core is first; the auxiliary strips follow.

```gdsf
s0 = ((1, 0), -0.5, 0.5)
s1 = ((2, 0), 1.0, 3.0)
s2 = ((2, 0), -3.0, -1.0)
x = gf.cross_section.cross_section(width=None, sections=(s0, s1, s2))

c = gf.path.extrude(gf.path.straight(), x, ports={0: ("in", "out", "optical")})
c.plot()
```

The `ports` mapping selects which strips get ports at the ends. The keys index
`get_sections()`, so you can put a port on an auxiliary strip too.

```gdsf
c = gf.path.extrude(
    gf.path.straight(),
    x,
    ports={0: ("in", "out", "optical"), 2: ("e1", "e2", "electrical")},
)
c.plot()
```

The profile sweeps along any path — here a 90° arc.

```gdsf
gf.path.extrude(gf.path.arc(), x).plot()
```

## Smooth paths between waypoints

`smooth` fits a curve through a list of waypoints, easing with the given bend
function at every corner.

```gdsf
import numpy as np

points = np.array([(20, 10), (40, 10), (20, 40), (50, 40), (50, 20), (70, 20)])
P = gf.path.smooth(points=points, radius=2, bend=gf.path.euler)

gf.path.extrude(P, gf.cross_section.cross_section(width=1.0)).plot()
```

## Varying width and offset

A path can be offset from the line it was built on by passing a function or a
constant to `offset`. The function takes the parameter `t`, running from 0 at
the start of the path to 1 at the end.

```gdsf
def my_offset(t):
    return 2 + np.cos(2 * np.pi * t * 3)


p = gf.path.straight(length=40, npoints=101)
p.offset(offset=my_offset)

gf.path.extrude(p, gf.cross_section.cross_section(width=1.0, layer=(2, 0))).plot()
```

`extrude` can instead vary the profile *along* the path. `width_function`
overrides the width: a callable applies to the core strip, or a
`{section_index: callable}` mapping selects strips from `get_sections()`.

```gdsf
def my_width(t):
    return 3 + np.cos(2 * np.pi * t * 5)


p = gf.path.straight(length=40, npoints=30)
s0 = ((2, 0), -6.75, -5.25)
s1 = ((1, 0), -2.0, 2.0)
x = gf.cross_section.cross_section(width=None, sections=(s0, s1))

gf.path.extrude(p, cross_section=x, width_function={1: my_width}).plot()
```

`offset_function` shifts the core strip sideways along the path the same way.

```gdsf
def my_offset_fun(t):
    return 3 + np.cos(2 * np.pi * t * 3)


p = gf.path.straight(length=40, npoints=30)
x = gf.cross_section.cross_section(width=1.0, layer=(1, 0))

gf.path.extrude(p, cross_section=x, offset_function=my_offset_fun).plot()
```

## Transitioning between cross-sections

`transition` pairs two profiles so that a strip can morph from one to the
other; `width_type` names the easing (`sine`, `linear`, `parabolic`).
`extrude_transition` sweeps the pair along a path.

```gdsf
x1 = gf.cross_section.cross_section(width=None, sections=(((2, 0), -0.6, 0.6),))
x2 = gf.cross_section.cross_section(width=None, sections=(((2, 0), -1.75, 1.75),))

xt = gf.path.transition(cross_section1=x1, cross_section2=x2, width_type="sine")
gf.path.extrude_transition(gf.path.straight(length=15, npoints=100), xt).plot()
```

Strips pair by layer. One that has no partner is left out, with a warning, unless
`unpaired="tip"` tapers it to a `tip_width` at the end it is missing from. That
also connects waveguides on two layers, such as silicon to silicon nitride:

```gdsf
gf.components.taper_cross_section(
    "strip", "nitride", length=20, unpaired="tip", tip_width=0.15
).plot()
```

`tip_width` can also be given by layer, `{"WG": 0.15, "WGN": 0.2}`. To taper some
strips and leave out others, name them in `extrude_transition(section_pairs=)`:
`(1, None)` narrows band 1 of the first profile to a tip, and `(None, 2)` starts
band 2 of the second one from a tip.

## Next

- [Component basics](geometry.md) — the polygons and references a path becomes.
- [Routing](routing.md) — connect ports with bundled routes.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's path and
  cross-section surface differs from gdsfactory9.
