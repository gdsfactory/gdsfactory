# Routing: the single-instance placers

*Generated from [`notebooks/routing_tour.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/routing_tour.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

A route is a **spine** -- a polyline with a cross-section at each end -- and a
set of **passes** that each place one kind of thing, handing the rest on. This
notebook builds one route pass by pass, composes those passes into a
materializer, then shows crossings, a non-Manhattan spine, and how the passes
keep an asymmetric profile's bands on one side.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import (
    Spine,
    place_bends,
    place_bends_at_corners,
    place_crossings,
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

## Define the spine

A start and an end cross-section (here a width change) and a few corners.

```gdsf
xs_start = gf.get_cross_section("strip", width=0.5)
xs_end = gf.get_cross_section("strip", width=1.0)
spine = Spine(
    np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [60.0, 20.0]]),
    xs_start,
    xs_end,
)
plot_spines(spine)
```

## Placing bends

`place_bends_at_corners` places one realized 90-degree bend per corner and
returns the straight spans it did not place.

```gdsf
bend = gf.get_component("bend_euler", radius=5, cross_section=xs_start)

route = gf.Component("route")
spans = place_bends_at_corners(route, spine, bend)
print(
    "placed:",
    [inst.cell.function_name for inst in route.insts],
    "| spans left:",
    len(spans),
)
plot_spines(spine, route)
```

## Placing tapers

A span whose two ends disagree is a transition. `place_tapers` claims it with a
transition cell built for the width change and hands the uniform spans on.

```gdsf
def transition(
    start: "gf.CrossSection", end: "gf.CrossSection", slope: float = 0.1
) -> "gf.Component":
    return gf.c.taper_cross_section(
        cross_section1=start,
        cross_section2=end,
        length=abs(end.width - start.width) / slope,
    )


spans = place_tapers(route, spans, transition, prefer=lambda xs: -xs.width)
print(
    "placed:",
    [inst.cell.function_name for inst in route.insts],
    "| spans left:",
    len(spans),
)
plot_spines(spine, route)
```

## Placing straights

`place_straights` fills every remaining uniform span. The route is complete
when nothing is left over.

```gdsf
straight = gf.get_cell("gdsfactory.components.waveguides.straight.straight")
spans = place_straights(route, spans, straight)
print(
    "placed:",
    [inst.cell.function_name for inst in route.insts],
    "| spans left:",
    len(spans),
)
gf.plot(route, width=680, height=340)
```

## Putting it all together

The passes compose into a **materializer**: a plain function that takes a spine,
places bends, then tapers, then straights, and returns the leftovers.

```gdsf
import gdsfactory as gf


def manhattan_materializer(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: float = 5.0,
    taper_slope: float = 0.1,
) -> "list[gf.Spine]":
    """Place bends, then tapers, then straights; return whatever is left."""
    leftover = []
    for spine in spines:
        xs = spine.start.cross_section

        def transition(
            start: "gf.CrossSection", end: "gf.CrossSection"
        ) -> "gf.Component":
            return gf.c.taper_cross_section(
                cross_section1=start,
                cross_section2=end,
                length=max(abs(end.width - start.width) / taper_slope, 1.0),
            )

        runs = place_bends_at_corners(
            c, spine, gf.get_component("bend_euler", radius=radius, cross_section=xs)
        )
        runs = place_tapers(c, runs, transition, prefer=lambda xs: -xs.width)
        leftover.extend(place_straights(c, runs, straight))
    return leftover


together = gf.Component("together")
leftover = manhattan_materializer(together, [spine])
print(
    "placed:",
    [inst.cell.function_name for inst in together.insts],
    "| leftover:",
    len(leftover),
)
gf.plot(together, width=680, height=340)
```

## Extra: crossings

`place_crossings` is the one multi-spine pass: it finds where two routes cross
and seats a crossing cell for the angle it is given.

```gdsf
strip = gf.get_cross_section("strip")
horizontal = Spine(np.array([[-15.0, 0.0], [15.0, 0.0]]), strip, strip)
vertical = Spine(np.array([[0.0, -15.0], [0.0, 15.0]]), strip, strip)

crossing = gf.Component("crossing")
spans = place_crossings(crossing, [horizontal, vertical], lambda angle: gf.c.crossing())
print(
    "placed:",
    [inst.cell.function_name for inst in crossing.insts],
    "| spans left:",
    len(spans),
)
plot_spines([horizontal, vertical], crossing)
```

## Extra: a non-Manhattan spine

`place_bends` places a bend at any angle; the straight pass then finishes the
route. Nothing here is a multiple of 45 degrees.

```gdsf
from collections.abc import Sequence


def spine_from_turns(
    runs: "Sequence[tuple[float, float]]",
    start: tuple[float, float] = (0.0, 0.0),
    heading: float = 0.0,
) -> "gf.Spine":
    """A spine from (length, turn_degrees) runs; the turn is applied first."""
    points = [np.asarray(start, float)]
    heading_ = heading
    for length, turn in runs:
        heading_ += turn
        step = np.array([np.cos(np.radians(heading_)), np.sin(np.radians(heading_))])
        points.append(points[-1] + length * step)
    return Spine(np.array(points), strip, strip)


odd = spine_from_turns([(25.0, 0.0), (18.0, 37.0), (22.0, -23.0), (15.0, 12.0)])
route_odd = gf.Component("non_manhattan")
spans = place_bends(
    route_odd,
    odd,
    lambda angle: gf.get_component(
        "bend_euler", radius=5, angle=angle, cross_section=strip
    ),
)
spans = place_straights(route_odd, spans, straight)
print(
    "placed:",
    [inst.cell.function_name for inst in route_odd.insts],
    "| spans left:",
    len(spans),
)
plot_spines(odd, route_odd)
```

## Extra: asymmetric cross-sections

An asymmetric profile has bands off the core. A pass decides a bend's
handedness by the **cell it asks for**, never by mirroring the reference: give
`place_bends_at_corners` one 90-degree bend and it reflects it to fit the other
turn, which moves the band to the other side of the route. Give it both handed
cells -- `bend_euler(angle=-90)` for a right turn -- and it never reflects, so
the band stays put.

```gdsf
import gdsfactory as gf


@gf.xsection
def asym_xs(width: "float" = 0.5, band: "float" = 0.5) -> "gf.CrossSection":
    return gf.CrossSection(
        "asym_xs",
        [((1, 0), -width / 2, width / 2), ((2, 0), width / 2, width / 2 + band)],
    )


asym = asym_xs()
asym_spine = Spine(
    np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [40.0, 20.0]]), asym, asym
)


def merged(component: "gf.Component") -> "dict[tuple[int, int], int]":
    flat = gf.Component("flat")
    flat << component
    flat.flatten(merge=True)
    return {layer: len(polygons) for layer, polygons in flat.get_polygons().items()}


# One cell: the placer reflects it to fit the right turn, so the band steps.
one_cell = gf.Component("one_cell")
placed = place_bends_at_corners(
    one_cell, asym_spine, gf.get_component("bend_euler", radius=5, cross_section=asym)
)
place_straights(one_cell, placed, straight)
print("one cell:    ", merged(one_cell), "  # the band splits")

# Both handed cells: no reflection, the band stays on one side.
both = gf.Component("both")
placed = place_bends_at_corners(
    both,
    asym_spine,
    gf.get_component("bend_euler", radius=5, angle=90, cross_section=asym),
    gf.get_component("bend_euler", radius=5, angle=-90, cross_section=asym),
)
place_straights(both, placed, straight)
print("both handed: ", merged(both), "  # one core, one band -> continuous")
gf.plot(both, width=680, height=360)
```

**Where to go next.** A project's `@gf.materializer` composes these passes into a declared materializer
that places both handed bends, and `asymmetric_routing.ipynb` tells the story
of the backend fix and the handed cells.
