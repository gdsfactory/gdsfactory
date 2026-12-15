# Manhattan routing

*Generated from [`notebooks/manhattan.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/manhattan.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

<div class="gdsf-files" data-files="spine_catalogue.json" hidden></div>

```gdsf
import json
import tempfile
from functools import cache, partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import (
    Spine,
    place_all,
    place_bends_at_corners,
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
```

```gdsf
@cache
def get_spine_catalogue() -> dict:
    return json.load(open("./spine_catalogue.json"))
```

```gdsf
def get_spine_families() -> list[str]:
    return list(get_spine_catalogue()["families"])
```

```gdsf
from collections.abc import Callable, Iterator

import gdsfactory as gf


def iter_spines(
    *,
    min_length: int = 0,
    max_length: int = 100,
    return_condition: "Callable[[np.ndarray], bool] | None" = None,
) -> Iterator[np.ndarray]:
    def _return_condition(spine: np.ndarray) -> "bool":
        if len(spine) < min_length:
            return False
        if max_length < len(spine):
            return False
        if return_condition is None:
            return True
        return return_condition(spine)

    catalogue = get_spine_catalogue()
    for spine in catalogue["spines"]:
        if _return_condition(spine["points"]):
            yield np.asarray(spine["points"])


@cache
def get_spines(
    *,
    min_length: int = 0,
    max_length: int = 100,
    return_condition: "Callable[[np.ndarray], bool] | None" = None,
) -> list[np.ndarray]:
    return list(
        iter_spines(
            min_length=min_length,
            max_length=max_length,
            return_condition=return_condition,
        )
    )
```

```gdsf
xs = gf.get_cross_section("strip")
```

```gdsf
@cache
def get_spine(
    index: int,
    xs1: gf.CrossSection,
    xs2: gf.CrossSection,
    *,
    min_length: int = 0,
    max_length: int = 100,
) -> "gf.Spine":
    xs1 = gf.get_cross_section(xs1)
    xs2 = gf.get_cross_section(xs2)
    points = get_spines(min_length=min_length, max_length=max_length)[index]
    return Spine(points, xs1, xs2)
```

```gdsf
spine = get_spine(3, "strip", "strip", min_length=4, max_length=4)
spine
```

```gdsf
# The spine visualizer now lives in `gdsfactory._materializers.plot_spines` (shared by both
# notebooks, and it plots every spine rather than one).
```

```gdsf
plot_spines(spine)
```

```gdsf
# A *materializer* is a plain function with the shape
#
#     materialize(component, spines) -> leftover
#
# It places what it can into the component it is handed and returns what it did
# not place. It never raises for not-placing: leftovers are its output, so one
# materializer's leftovers are the next materializer's work-list.
#
# `component` comes first, rather than being created here, so passes can compose
# on one accumulator. The *driver* owns that component -- the real design cell,
# or a scratch candidate it can throw away.


# The *crossing adapter*: the pass asks for the cell for a given crossing
# angle; only right angles are supported here, so it returns the built-in
# 90-degree crossing.


import gdsfactory as gf
import gdsfactory.typings as gt


def crossing_cell(angle: float) -> "gf.Component":
    return gf.c.crossing()


# The *transition adapter*: `place_tapers` does not know how to build a
# transition, only that it is a cell exposing the right two ports. The built-in
# `taper_cross_section` takes the two cross-sections directly -- width
# tapers and rib-strip profiles alike -- and its ports carry them exactly, so
# the adapter is almost the identity and the pass can check the join exactly.
def cross_section_taper(
    xs1: "gf.CrossSection",
    xs2: "gf.CrossSection",
    length: float,
) -> "gf.Component":
    return gf.c.taper_cross_section(
        cross_section1=xs1,
        cross_section2=xs2,
        length=length,
    )


# Tapers are usually slope-limited, not length-limited: a *width* taper's
# length follows from the width change, while a profile taper is given a length
# outright. Either way it is the adapter's business, not the pass's -- the pass
# just measures the returned cell's own length and splits the span with it.
def strip_taper(
    xs1: "gf.CrossSection",
    xs2: "gf.CrossSection",
    slope: float,
) -> "gf.Component":
    length = abs(xs2.width - xs1.width) / slope
    return cross_section_taper(xs1, xs2, length)


# The *S-bend adapter*: `place_sbends` is parametric on the signed offset, and the
# adapter owns the length (here a fixed length-per-offset "aspect"). The pass
# measures that length back off the cell and centers it on the step.
def s_bend(offset: float, aspect: float) -> "gf.Component":
    return gf.c.bend_s(size=(aspect * abs(offset), offset))


# The rule's *preference*: keep the narrower cross-section as the straight, so a
# `strip(0.5) -> strip(1.0)` span becomes `straight(0.5)` followed by the taper
# at the far end. The preference lives in the materializer (the rule), not in
# the pass -- `place_tapers` only knows "keep whichever end sorts higher".
prefer_narrower = lambda xs: -xs.width


def place_manhattan(
    c: "gf.Component",
    spine: "gf.Spine | list[gf.Spine]",
    crossing: "Callable[[float], gf.Component]",
    sbend: "Callable[[float], gf.Component]",
    bend: "gf.Component",
    bend_reflected: "gf.Component | None",
    transition: "Callable[[gf.CrossSection, gf.CrossSection], gf.Component]",
    straight: "gt.ComponentFactory",
    *,
    max_offset: "float | Callable[[float], float]",
    prefer: "Callable[[gf.CrossSection], float]" = prefer_narrower,
) -> "list[gf.Spine]":
    # Pass 0 -- crossings. The one multi-spine pass, and it runs first: it
    # claims every place two routes cross and raises if one cannot be placed.
    leftover = place_crossings(c, spine, crossing)

    # Pass 1 -- S-bends. A *step* (two opposite 90-degree corners whose middle
    # leg is shorter than `max_offset`) gets one S-bend. This runs first so a
    # bend cannot steal one of the two corners, and `max_offset` is the rule's
    # (the pass does not know the bend radius).
    leftover = place_sbends(c, leftover, sbend, max_offset=max_offset)

    # Pass 2 -- bends. Every remaining single 90-degree corner.
    leftover = place_bends_at_corners(c, leftover, bend, bend_reflected)

    # Pass 3 -- transitions. Cross-section changes become a taper plus a
    # straight on the width the preference keeps.
    leftover = place_tapers(c, leftover, transition, prefer=prefer)

    # Pass 4 -- straights. Every uniform span that is left gets `straight`.
    return place_straights(c, leftover, straight)
```

```gdsf
import gdsfactory as gf


def bend_and_straight(
    c: "gf.Component", spines: "gf.Spine | list[gf.Spine]", radius: float = 10.0
) -> "list[gf.Spine]":
    """A bend per 90-degree corner and a straight on every uniform run."""
    batch = [spines] if isinstance(spines, Spine) else list(spines)
    leftover = []
    for spine in batch:
        xs = spine.start.cross_section
        bends = (
            gf.get_component("bend_euler", radius=radius, angle=90.0, cross_section=xs),
            gf.get_component(
                "bend_euler", radius=radius, angle=-90.0, cross_section=xs
            ),
        )
        straight = partial(gf.get_component, "straight", cross_section=xs)
        runs = place_bends_at_corners(c, spine, *bends)
        leftover.extend(place_straights(c, runs, straight))
    return leftover
```

```gdsf
c = gf.Component("route")
# radius 5 fits the middle leg (14): two bends need 2 * radius.
bend_and_straight(c, spine, radius=5.0)
plot_spines(spine, c)
```

```gdsf
# A materializer still has to know *which* S-bend, bend, transition and straight
# to use; bind them with `partial` to get the (component, spines) shape. The
# passes do not know the bend radius, so the rule passes `max_offset` (= 2R).
#
# (`chain(partial(place_sbends, sbend=..., max_offset=10.0),
#         partial(place_bends_at_corners, bend=..., bend_reflected=...),
#         partial(place_tapers, transition=partial(strip_taper, slope=0.1),
#                                   prefer=prefer_narrower),
#         partial(place_straights, straight=...))` builds the same thing by
# composing the passes directly, when you want to reorder or share them.)
materializer = partial(
    place_manhattan,
    crossing=crossing_cell,
    sbend=partial(s_bend, aspect=5.0),
    bend=gf.c.bend_euler(radius=5.0, angle=90.0),
    bend_reflected=gf.c.bend_euler(radius=5.0, angle=-90.0),
    transition=partial(strip_taper, slope=0.1),
    straight=gf.c.straight,
    max_offset=10.0,  # 2 * bend radius
)

# `place_all` is the strict terminal: it runs the materializer and raises if
# anything is left. `place` is the non-strict one, whose leftover you can feed
# to another materializer.
c = gf.Component("route")
place_all(c, materializer, spine)
plot_spines(spine, c)
```

an S-bend step (offset below 2R) is claimed by the first pass:

```gdsf
# A step with a 2 um offset: below 2R (10 um), so two bends would overlap and
# the S-bend pass claims it before the bend pass ever sees the corners.
step = Spine(
    np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 2.0], [60.0, 2.0]]),
    gf.get_cross_section("strip"),
    gf.get_cross_section("strip"),
)
c = gf.Component("step_route")
place_all(c, materializer, step)
plot_spines(step, c)
```

typical error when there is not enough space to place the bends:

```gdsf
# Not enough room for the bend: the pass cannot place it, and `place_all` refuses
# to accept a route with anything left over.
try:
    place_all(
        gf.Component("route"),
        materializer,
        get_spine(0, "strip", "strip", min_length=4, max_length=4),
    )
except ValueError as e:  # UnplacedError is a ValueError, so this catches both
    print(e)
```

a cross-section transition, resolved by the taper pass:

```gdsf
# A `strip(0.5) -> strip(1.0)` span is a cross-section transition: the straight
# pass alone would return it, but the taper pass claims it, so `place_all` is happy.
spine2 = get_spine(
    3,
    gf.get_cross_section("strip", width=0.5),
    gf.get_cross_section("strip", width=1.0),
    min_length=4,
    max_length=4,
)
c = gf.Component("route")
place_all(c, materializer, spine2)
plot_spines(spine2, c)
```

the same passes on a rib-strip route, with a different transition adapter:

```gdsf
# The same materializer, a different transition: a rib-strip route
# (`strip_rib_tip -> rib2`). The generic adapter already takes cross-sections,
# so nothing but the adapter changes -- the passes do not.
rib_materializer = partial(
    place_manhattan,
    crossing=crossing_cell,
    sbend=partial(s_bend, aspect=5.0),
    bend=gf.c.bend_euler(radius=5.0, angle=90.0),
    bend_reflected=gf.c.bend_euler(radius=5.0, angle=-90.0),
    transition=partial(cross_section_taper, length=10.0),
    straight=gf.c.straight,
    max_offset=10.0,
)

spine_rib = Spine(
    np.array([[0.0, 0.0], [40.0, 0.0]]),
    gf.get_cross_section("strip_rib_tip"),
    gf.get_cross_section("rib2"),
)
c = gf.Component("rib_route")
place_all(c, rib_materializer, spine_rib)
plot_spines(spine_rib, c)
```

```gdsf
# A route that fully resolves: `place_all` returns without leftovers.
spine3 = get_spine(0, "strip", "strip", min_length=3, max_length=3)
c = gf.Component("route")
place_all(c, materializer, spine3)
plot_spines(spine3, c)
```

## Crossings

Two routes that cross must cross **through** a cell, not just overlap.
`place_crossings` is the one multi-spine pass: it reads the whole work-list,
seats a crossing at every transversal intersection of different routes, and
splits both there. It runs first.

```gdsf
# One route crossing two others: the pass finds both intersections, places a
# crossing at each, and splits the horizontal route into three spans (the
# short middle one between the two crossings included).
cross_h = Spine(np.array([[-15.0, 0.0], [15.0, 0.0]]), xs, xs)
cross_v1 = Spine(np.array([[-6.0, -8.0], [-6.0, 8.0]]), xs, xs)
cross_v2 = Spine(np.array([[6.0, -8.0], [6.0, 8.0]]), xs, xs)

c = gf.Component("crossing_route")
place_all(c, materializer, [cross_h, cross_v1, cross_v2])  # the whole work-list
print("crossings:", [i.cell.function_name for i in c.insts])

plot_spines([cross_h, cross_v1, cross_v2], c)
```

## A crossing that cannot be placed is an error

A crossing is a requirement, not a pattern to decline: without the cell the two
routes would just overlap. So the pass raises — here for a crossing at a
non-right angle, which the component library has no cell for.

```gdsf
# A vertical route crossing a 45-degree one: no cell for that angle, so the
# required crossing cannot be placed and the pass raises rather than leaving an
# overlap.
skew_a = Spine(np.array([[0.0, -12.0], [0.0, 12.0]]), xs, xs)
skew_b = Spine(np.array([[-12.0, -12.0], [12.0, 12.0]]), xs, xs)
try:
    place_all(gf.Component("skew"), materializer, [skew_a, skew_b])
    print("unexpectedly placed")
except ValueError as e:
    print(f"{type(e).__name__}: {e}")
```
