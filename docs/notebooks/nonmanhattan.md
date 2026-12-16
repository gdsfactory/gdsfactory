# Non-Manhattan materialization

*Generated from [`notebooks/nonmanhattan.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/nonmanhattan.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

The same work-list paradigm as `manhattan.ipynb`, but the corners are at arbitrary angles and the references are placed **off grid**: `bend(angle)` is an adapter, and every pass writes with `add_ref_off_grid` so a chain of joints rounds once, at the single flatten before staging.

```gdsf
import tempfile
from functools import partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import (
    Spine,
    place_all,
    place_bends,
    place_crossings,
    place_sbends,
    place_straights,
    place_tapers,
    plot_spines,
)

root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists()),
    None,
)
store = (
    (root / ".gdsf")
    if root is not None
    else (Path(tempfile.mkdtemp(prefix="gdsf-")) / ".gdsf")
)
gf.open_store(str(store))
import gdsfactory.component_functions.xsections

xs = gf.get_cross_section("strip")
RADIUS = 5.0
```

## Non-Manhattan spines

A spine is built by walking a heading and turning between runs. `runs` is a list of `(length, turn_degrees)`; the turn happens before the run.

```gdsf
from collections.abc import Sequence

import gdsfactory as gf


def spine_from_turns(
    runs: "Sequence[tuple[float, float]]",
    *,
    start: tuple[float, float] = (0.0, 0.0),
    heading: float = 0.0,
    start_xs: "gf.CrossSection" = xs,
    end_xs: "gf.CrossSection" = xs,
) -> "gf.Spine":
    """Build a Spine from (length, turn_degrees) runs.

    `turn_degrees` is applied to the heading before the run, so the first run's
    turn is normally 0 and each later one is the corner at the previous vertex.
    """
    points = [np.asarray(start, float)]
    h = heading
    for length, turn in runs:
        h += turn
        direction = np.array([np.cos(np.radians(h)), np.sin(np.radians(h))])
        points.append(points[-1] + length * direction)
    return Spine(np.array(points), start_xs, end_xs)


# Spines at deliberately irregular angles -- nothing axis-aligned, nothing a
# multiple of 45.
spine_37 = spine_from_turns([(20.0, 0.0), (15.0, 37.0)])
spine_23 = spine_from_turns([(20.0, 0.0), (15.0, 23.0)])
spine_multi = spine_from_turns([(15.0, 0.0), (12.0, 37.0), (18.0, -23.0)])
print("37:", np.round(spine_37.points, 3).tolist())

# A cross-section transition (0.5 -> 1.0) for the taper pass, and a step whose
# middle leg is short enough that two 37-degree bends would overlap.
x05 = xs
x10 = gf.get_cross_section("strip", width=1.0)
spine_taper = spine_from_turns([(20.0, 0.0), (15.0, 33.0)], start_xs=x05, end_xs=x10)
spine_step = spine_from_turns([(20.0, 0.0), (3.0, 37.0), (20.0, -37.0)])
```

## Adapters and the materializer

The bend adapter is parametric on the turn angle; the straight and taper adapters are the same as the Manhattan notebook. The only extra knob is `off_grid`.

```gdsf
# The *crossing adapter*: the pass asks for the cell for a given crossing
# angle. Only right angles are supported here, so it returns the built-in 90-degree
# crossing; an all-angle crossing would use the angle.

from collections.abc import Callable

import gdsfactory as gf
import gdsfactory.typings as gt


def crossing_cell(angle: float) -> "gf.Component":
    return gf.c.crossing()


# The *bend adapter*: the pass hands it a signed turn and it builds the
# bend for that angle. The placement maths did not change -- it only ever used
# the two port tangents and the corner.
def bend_for(angle: float, cross_section: "gf.CrossSection" = xs) -> "gf.Component":
    return gf.c.bend_euler(angle=angle, radius=RADIUS, cross_section=cross_section)


# The *transition adapter*: the built-in generic cross-section taper.
# The *S-bend adapter*: parametric on the signed lateral offset; its length follows
# from a fixed length-per-offset "aspect".
def s_bend(offset: float, aspect: float = 5.0) -> "gf.Component":
    return gf.c.bend_s(size=(aspect * abs(offset), offset))


def cross_section_taper(
    xs1: "gf.CrossSection",
    xs2: "gf.CrossSection",
    length: float,
) -> "gf.Component":
    return gf.c.taper_cross_section(
        cross_section1=xs1, cross_section2=xs2, length=length
    )


# A width taper is slope-limited, so the adapter derives its length.
def strip_taper(
    xs1: "gf.CrossSection",
    xs2: "gf.CrossSection",
    slope: float,
) -> "gf.Component":
    return cross_section_taper(xs1, xs2, abs(xs2.width - xs1.width) / slope)


prefer_narrower = lambda xs: -xs.width


def place_nonmanhattan(
    c: "gf.Component",
    spine: "gf.Spine | list[gf.Spine]",
    crossing: "Callable[[float], gf.Component]",
    sbend: "Callable[[float], gf.Component]",
    bend: "gt.ComponentFactory",
    transition: "Callable[[gf.CrossSection, gf.CrossSection], gf.Component]",
    straight: "gt.ComponentFactory",
    *,
    max_offset: "float | Callable[[float], float]",
    off_grid: bool = True,
    prefer: "Callable[[gf.CrossSection], float]" = prefer_narrower,
) -> "list[gf.Spine]":
    # Pass 0 -- crossings. The one multi-spine pass, and it runs first: it
    # claims every place two routes cross and raises if one cannot be placed.
    leftover = place_crossings(c, spine, crossing, off_grid=off_grid)
    # Pass 1 -- S-bends. A step two bends of *this* angle cannot make. The
    # bound is a function of the turn angle: a bend needs R*tan(theta/2), so
    # two need 2R*tan(theta/2) of the shared middle leg.
    leftover = place_sbends(
        c, leftover, sbend, max_offset=max_offset, off_grid=off_grid
    )
    # Pass 2 -- bends at any angle, placed off grid.
    leftover = place_bends(c, leftover, bend, off_grid=off_grid)
    # Pass 3 -- cross-section transitions.
    leftover = place_tapers(c, leftover, transition, prefer=prefer, off_grid=off_grid)
    # Pass 4 -- straights, at any angle, off grid.
    return place_straights(c, leftover, straight, off_grid=off_grid)
```

## Run it

```gdsf
materializer = partial(
    place_nonmanhattan,
    crossing=crossing_cell,
    sbend=s_bend,
    bend=bend_for,
    transition=partial(strip_taper, slope=0.1),
    straight=gf.c.straight,
    max_offset=lambda angle: 2 * RADIUS * np.tan(np.radians(angle) / 2),
    off_grid=True,
)

for label, spine in (
    ("37 deg", spine_37),
    ("23 deg", spine_23),
    ("multi", spine_multi),
    ("taper", spine_taper),
    ("s-bend", spine_step),
):
    c = gf.Component(f"nm_{label}")
    place_all(c, materializer, spine)  # strict: raises if anything is left
    print(
        f"{label}: off_grid={c.off_grid} "
        f"instances={[i.cell.function_name for i in c.insts]}"
    )
    plot_spines(spine, c)
```

## Off-grid references and ports

The route was built with `add_ref_off_grid`, so the component is off grid and its placed ports read unrounded. Staging (returning it from a `@cell`) would flatten it to the grid once.

```gdsf
print("off_grid:", spine_multi is not None and c.off_grid)
# The last straight's far port lands off the 1 nm grid.
last = list(c.insts)[-1]
print("last instance origin:", tuple(round(v, 6) for v in last.origin))
print("last instance angle :", round(last.angle, 4))
```

## A backward step is declined

An S-bend is a **forward-only** offset. If the spine's middle leg points back
along the incoming direction — the turn at each corner is more than 90 degrees,
so the spine doubles back — an S-bend would *straighten* it rather than follow
it. `place_sbends` declines such a step, and the route fails honestly instead of
silently taking a different shape.

```gdsf
# The shape from the earlier sketch: a step whose diagonal doubles back
# (turn ~153 degrees, so the middle leg points backward).
spine_back = Spine(
    np.array([[3.0, 28.0], [27.0, 28.0], [16.9, 22.9], [41.5, 22.9]]),
    xs,
    xs,
)

# `place_sbends` alone declines it: nothing placed, the whole spine handed on.
c = gf.Component("backward_step")
left = place_sbends(
    c,
    spine_back,
    s_bend,
    max_offset=lambda angle: 2 * RADIUS * np.tan(np.radians(angle) / 2),
    off_grid=True,
)
print("s-bend declined:", len(list(c.insts)) == 0, "| leftover spans:", len(left))

# The full materializer then hands it to the bend pass, which cannot fit two
# ~153-degree bends either -- an honest failure, not a silent straightening.
try:
    place_all(gf.Component("backward_step_full"), materializer, spine_back)
    print("unexpectedly placed")
except ValueError as e:
    print(f"{type(e).__name__}: {str(e).splitlines()[0]}")
```

## Crossings

Two routes that cross must cross **through** a cell, not just overlap.
`place_crossings` is the one multi-spine pass: it reads the whole work-list,
seats a crossing at every transversal intersection of different routes, and
splits both there. It runs first.

```gdsf
# Two routes crossing at a right angle, both at deliberately odd angles (20 and
# 110 degrees): the crossing pass seats the cell along the 20-degree direction.
cross_a = Spine(np.array([[-11.276, -4.104], [11.276, 4.104]]), xs, xs)  # 20 deg
cross_b = Spine(np.array([[4.104, -11.276], [-4.104, 11.276]]), xs, xs)  # 110 deg

c = gf.Component("crossing_route")
place_all(c, materializer, [cross_a, cross_b])  # a whole work-list, not one spine
print("crossing:", [i.cell.function_name for i in c.insts])

plot_spines([cross_a, cross_b], c)
```

## A crossing that cannot be placed is an error

A crossing is a requirement, not a pattern to decline: without the cell the two
routes would just overlap. So the pass raises — here for a non-right-angle
crossing, which the component library has no cell for.

```gdsf
# A vertical route crossing a 20-degree one (70 degrees apart): no cell, so the
# required crossing cannot be placed and the pass raises rather than leaving an
# overlap.
skew_a = Spine(np.array([[0.0, -12.0], [0.0, 12.0]]), xs, xs)
skew_b = Spine(np.array([[-11.276, -4.104], [11.276, 4.104]]), xs, xs)  # 20 deg
try:
    place_all(gf.Component("skew"), materializer, [skew_a, skew_b])
    print("unexpectedly placed")
except ValueError as e:
    print(f"{type(e).__name__}: {e}")
```
