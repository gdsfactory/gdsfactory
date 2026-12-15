# On a grid

GDS does not store coordinates as floating-point microns. A point is a pair of
**integers**, each counted in **database units** (DBU). In gdsfactory10, as in most
foundries, one DBU is **1 nm**: a coordinate is written as the nearest multiple
of `0.001` µm and anything in between is rounded away.

That rounding is the whole reason a layout lives "on a grid". A shape drawn at
`1.4 nm` and one drawn at `1.6 nm` can land on the same vertex after rounding,
and a port that should meet its neighbour exactly can end up with a one-nanometre
gap. gdsfactory10 keeps geometry on the grid by default, and its `snap` helpers let you
check and reason about that in Python before a layout is written.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## Rounding to the grid

Adding a polygon stores it snapped to the 1 nm grid. These two nm-scale
rectangles are meant to be `1.4 nm` and `1.6 nm` wide, but the first rounds down
to `1 nm` and the second rounds up to `2 nm`:

```gdsf
import gdsfactory as gf

nm = 1e-3
c = gf.Component("rounding")
c.add_polygon([(0, 0), (1.4 * nm, 0), (1.4 * nm, 1 * nm), (0, 1 * nm)], layer=(1, 0))
c.add_polygon([(0, 3 * nm), (1.6 * nm, 3 * nm), (1.6 * nm, 4 * nm), (0, 4 * nm)], layer=(1, 0))
c.plot()
```

The stored vertices make the rounding visible:

```gdsf
c.get_polygons()
```

The first rectangle's vertical edge sits at `0.001` µm and the second's at
`0.002` µm — the `1.4` and `1.6` are gone.

## The snap helpers

`gf.snap` exposes the grid as plain functions. `snap_to_grid` rounds a value,
and `is_on_grid` answers whether a value already lands on the grid:

```gdsf
from gdsfactory import snap

snap.snap_to_grid(1.0004), snap.snap_to_grid(1.0006)
```

```gdsf
snap.is_on_grid(1.5), snap.is_on_grid(1.0005)
```

`1.5` is a whole number of nanometres, so it is on the grid; `1.0005` is halfway
between two grid points and is not. When you want a violation to be loud,
`assert_on_grid` raises:

```gdsf
try:
    snap.assert_on_grid(1.0005)
except ValueError as error:
    print(error)
```

`warn_if_not_on_grid` is the milder form: it emits a Python warning instead of
raising, which is what you want for a check that should not halt a build.

```gdsf
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    snap.warn_if_not_on_grid(1.0005)
print(caught[0].message)
```

A `2x` grid is common for the two-nanometre rules many foundries use;
`snap_to_grid2x` and `assert_on_2x_grid` are the same helpers with that factor
baked in:

```gdsf
snap.snap_to_grid2x(1.0005), snap.is_on_grid(1.0005, grid_factor=2)
```

## Laying components out on a grid

`gf.grid` arranges several components in a regular grid, spacing their
bounding boxes. Give it components or factory names and a `spacing`:

```gdsf
g = gf.grid(
    [gf.components.rectangle(size=(2, 3)), gf.components.triangle(), gf.components.circle(radius=2)],
    spacing=(5, 5),
)
g.plot()
```

The shape and the alignment of each cell are configurable. A `shape=(rows,
columns)` wraps the row after the given number of columns; `align_x`/`align_y`
choose which edge of a cell is pinned to the grid point:

```gdsf
g = gf.grid(
    [gf.components.rectangle(size=(2, 2))] * 6,
    spacing=(3, 3),
    shape=(2, 3),
    align_x="xmin",
    align_y="ymin",
)
g.plot()
```

## Off-grid ports and non-Manhattan rotations

gdsfactory10 snaps the *coordinates* it stores, but it does not stop you rotating a
reference by an arbitrary angle. A port then points in a non-Manhattan
direction, and connecting to it can land the second reference off the grid:

```gdsf
c = gf.Component("manhattan")
w1 = c << gf.components.straight(length=4 * nm, width=4 * nm)
w1.rotate(45)
w2 = c << gf.components.straight(length=4 * nm, width=4 * nm)
w2.connect("o1", w1.ports["o2"])
c.plot()
```

gdsfactory10 snaps the second waveguide to the grid, so zoomed in the two
overlap or leave a one-nanometre notch where the rotation met the grid. gdsfactory10
looks at the kind of transform instead: a reference rotated by a
non-Manhattan angle keeps its origin unrounded, and so does anything
connected to its ports, so the same code joins exactly. The connected
reference is exact, so the component reads `off_grid`:

```gdsf
c = gf.Component("off_grid")
w = gf.components.straight(length=4 * nm, width=4 * nm)
w1 = c << w
w1.rotate(30)
w2 = c << w
w2.connect("o1", w1.ports["o2"])
print(c.off_grid)
c.plot()
```

A Manhattan reference still snaps. To place one at an off-grid point on
purpose, such as a straight continuing an all-angle route, use
`add_ref_off_grid(component, x, y)` or `connect` it to an off-grid port.

When a `@cell` returns, a plain reference turned off the quarter turns is
baked to the grid in the cell's frame, rounding once. An exact reference
(`add_ref_off_grid`, or `connect` to an off-grid port) stays live instead, so
the returned cell is still `off_grid` and a parent can join it exactly. When
a parent places it on the grid, the cell's exact references are baked into
the cell itself, rounding once, and the hierarchy stays.

All-angle cells keep their non-Manhattan geometry exact, so two all-angle
Euler bends meet with no notch:

```gdsf
@gf.cell
def snap_bends():
    c = gf.Component()
    bend = gf.components.bend_euler_all_angle(angle=37)
    b1 = c << bend
    b2 = c << bend
    b2.connect("o1", b1.ports["o2"])
    c.add_port("o1", port=b1.ports["o1"])
    c.add_port("o2", port=b2.ports["o2"])
    return c


snap_bends().plot()
```

## Next

- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [Paths and cross-sections](paths.md) — route waveguides with a profile.
- [Routing](routing.md) — connect ports along the grid and around corners.
