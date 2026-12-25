# Routing: materializers versus `route_bundle*`

Start with **`gf.plan.bundle(pairs, properties=mat.properties)`**, then **`gf.route(c, results, mat)`**. The planner chooses lanes without drawing. The materializer decides which cells or polygons go on those lanes. Below, `plain` advertises its bend allowance and places bends followed by straights.

**Legacy · gdsfactory9** routers such as `route_single` and `route_bundle` still plan and place in one call. We'll compare them with the batch API, then build passes for mixed profiles, short jogs and crossings. See [Planners and materializers](planners-and-materializers.md) for retrying an `ErrorSpine` and measuring unequal bend arms.

1. [Legacy · gdsfactory9: one call](#1-legacy-gdsfactory9-one-call)
2. [Where the knobs run out](#2-where-the-knobs-run-out)
3. [A route is a spine plus a materializer](#3-a-route-is-a-spine-plus-a-materializer)
4. [Passes over a work-list](#4-passes-over-a-work-list)
5. [The three failures, fixed by passes](#5-the-three-failures-fixed-by-passes)
6. [More passes: custom, all-angle, electrical](#6-more-passes-custom-all-angle-electrical)
7. [Declaring a materializer: `@gf.materializer`](#7-declaring-a-materializer-gfmaterializer)
8. [Legacy · gdsfactory9: custom geometry](#8-legacy-gdsfactory9-custom-geometry)
9. [Cheat sheet](#9-cheat-sheet)

For more on individual passes, see [Routing tour](routing_tour.md), [Manhattan routing](manhattan.md) and [Non-Manhattan routing](nonmanhattan.md).

Every `c.plot()` fits its own bounds. Coordinates are in µm. `overlay(c, …)` draws spines in cyan on `(99, 0)` and leftover work in purple on `(204, 0)`. It draws on a *copy* of the component, so the routes themselves never contain these markers.

```gdsf
import tempfile
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import (
    Spine,
    UnplacedError,
    chain,
    place,
    place_all,
    place_bends,
    place_bends_at_corners,
    place_crossings,
    place_extrude,
    place_sbends,
    place_straights,
    place_taper_polygon,
    place_tapers,
)

# A disposable store outside the repository, never a project's `.gdsf`.
_work = tempfile.TemporaryDirectory(prefix="gdsf-routing-notebook-")
gf.open_store(str(Path(_work.name) / ".gdsf"))

# Spine ends are compared with `==`. Take the profiles from cell ports, which
# is what a route actually receives, rather than from `get_cross_section`.
XS = gf.components.straight(length=1).ports["o1"].cross_section  # strip, 0.5 µm
WIDE = gf.components.taper(width1=0.5, width2=2.0).ports["o2"].cross_section  # 2 µm

SPINE = (99, 0)  # overlay: the centreline a planner produced (cyan)
LEFTOVER = (204, 0)  # overlay: work a pass handed back (purple)


def port(
    name: str,
    x: float,
    y: float,
    angle: float,
    xs: gf.CrossSection = XS,
) -> gf.Port:
    """A free-standing port: (x, y) in µm, `angle` the outward direction."""
    return gf.Port(name, center=(x, y), orientation=angle, cross_section=xs)


def overlay(
    c: gf.Component,
    spines: "Sequence[gf.Spine | np.typing.ArrayLike]" = (),
    leftovers: "Sequence[gf.Spine]" = (),
    width: float = 0.3,
) -> "gf.Component":
    """A copy of `c` with spine centrelines and leftover work drawn on marker
    layers. A visual aid only: `c` itself is left untouched."""
    view = c.copy()
    for layer, w, items in ((SPINE, width, spines), (LEFTOVER, 1.0, leftovers)):
        for one in items:
            points = one.points if isinstance(one, Spine) else one
            view.add_path(layer, w, np.asarray(points, dtype=float))
    return view


def stubs(
    name: str,
    dx: float,
    dy: float,
    cross_section2: gf.cross_section.CrossSectionSpec | None = None,
) -> "tuple[gf.Component, gf.Port, gf.Port]":
    """Two 10 µm stubs, the second moved by (dx, dy). Returns (c, start, end)."""
    c = gf.Component(name)
    a = c << gf.components.straight(length=10)
    b = c << gf.components.straight(length=10, cross_section=cross_section2 or "strip")
    b.move((dx, dy))
    return c, a.ports["o2"], b.ports["o1"]


def mirrored(c: gf.Component) -> "int":
    """How many of `c`'s references are mirrored."""
    return sum(1 for inst in c.insts if inst.mirrored)


@gf.materializer(domain="optical", bend=gf.expr("radius"))
def plain(
    c: "gf.Component", spines: "list[gf.Spine]", radius: "float" = 10.0
) -> "list[gf.Spine]":
    """Place a handed bend at each corner, then fill the straight runs."""
    out = []
    for s in spines:
        out += place(
            c,
            chain(
                partial(
                    place_bends_at_corners,
                    bend=gf.components.bend_euler(
                        radius=radius, cross_section=s.start.cross_section
                    ),
                    bend_reflected=gf.components.bend_euler(
                        radius=radius, angle=-90, cross_section=s.start.cross_section
                    ),
                ),
                partial(place_straights, straight=gf.components.straight),
            ),
            [s],
        )
    return out


left = [port(f"L{i}", 0, y, 0) for i, y in enumerate([0, 10, 20, 40, 50, 80])]
right = [port(f"R{i}", 200, (i - 3) * 30 + 140, 180) for i in range(6)]
pairs = list(zip(left, right, strict=True))
mat = plain.configure(radius=10)
results = gf.plan.bundle(pairs, properties=mat.properties, separation=4)
c = gf.Component("planned_lanes")
gf.route(c, results, mat)
print(mat.properties, len(results), "lanes")
c.plot()
```

## 1. Legacy · gdsfactory9: one call

The compatibility routers are supported, not deprecated. `route_single` connects two ports. The result is a `Route` with `.spine`, backbone vertices in `.points` and placed references in `.instances`.

```gdsf
c, p1, p2 = stubs("old_single", 60, 40)
route = gf.routing.route_single(c, p1, p2, cross_section="strip", radius=10)
c.plot()
```

Look at what came back. The **spine** is the polyline. The **instances** are what was placed along it.

```gdsf
print("spine (µm):\n", np.asarray(route))
print("length:", route.length, "µm   90° bends:", route.n_bend90)
for inst in route.instances:
    print(f"  {inst.cell.function_name:<11} mirrored={inst.mirrored}")
```

Overlay the spine on the layout. The bends cut the corners, so the spine is a construction line, not the waveguide.

```gdsf
overlay(c, [route]).plot()
```

`route_bundle` accepts two banks and an edge-to-edge `separation`. In contrast, `gf.plan.bundle` takes pairs and its `separation` is a minimum **center pitch**. The legacy `sort_ports=True` can change who connects to whom. The explicit equivalent is `gf.plan.sort_ports(pairs)` before planning.

```gdsf
c = gf.Component("old_bundle")
routes = gf.routing.route_bundle(c, left, right, cross_section="strip", sort_ports=True)
c.add_ports(left + right)
c.plot()
```

Customization means changing keyword arguments. Here are the same ports with a wider pitch, a 40 µm `start_straight_length` and a tighter radius. Section 8 shows how `config=` changes the placement policy.

```gdsf
c = gf.Component("old_bundle_knobs")
gf.routing.route_bundle(
    c,
    left,
    right,
    cross_section="strip",
    sort_ports=True,
    separation=8.0,
    start_straight_length=40.0,
    radius=5.0,
)
c.plot()
```

`waypoints` gives a bundle a corridor. Each route takes its own lane alongside it.

```gdsf
c = gf.Component("old_bundle_waypoints")
starts = [port(f"a{i}", 0, 10 * i, 0) for i in range(4)]
ends = [port(f"b{i}", 300, 10 * i + 20, 180) for i in range(4)]
corridor = [(60, 15), (60, 150), (220, 150), (220, 35)]
routes = gf.routing.route_bundle(
    c, starts, ends, waypoints=corridor, cross_section="strip", radius=5
)
overlay(c, [corridor], width=0.6).plot()
```

For other geometry you pick a different router: `route_bundle_electrical` (mitered metal polygons, no cells), `route_bundle_sbend` (one S-bend per pair) and `route_bundle_all_angle` (off-Manhattan). Each is a separate function with its own arguments.

```gdsf
c = gf.Component("old_electrical")
pads1 = c << gf.components.pad_array(columns=3, port_orientation=90)
pads2 = c << gf.components.pad_array(columns=3, port_orientation=270)
pads2.move((400, 500))
gf.routing.route_bundle_electrical(
    c,
    [pads1.ports[f"e1{i}"] for i in (1, 2, 3)],
    [pads2.ports[f"e1{i}"] for i in (1, 2, 3)],
    cross_section=gf.cross_section.metal3,
)
print("cells placed by the electrical routes:", len(list(c.insts)) - 2)
c.plot()
```

```gdsf
c = gf.Component("old_sbend")
c1 = c << gf.components.nxn(east=3, ysize=20)
c2 = c << gf.components.nxn(west=3)
c2.move((80, 0))
gf.routing.route_bundle_sbend(
    c,
    list(c1.ports.filter(orientation=0)),
    list(c2.ports.filter(orientation=180)),
    cross_section="strip",
)
c.plot()
```

```gdsf
c = gf.Component("old_all_angle")
w1 = c << gf.components.array(gf.components.straight, rows=3, columns=1, row_pitch=10)
w2 = c << gf.components.array(gf.components.straight, rows=3, columns=1, row_pitch=10)
w2.rotate(-30)
w2.movex(140)
w2.movey(-10)
p1 = list(w1.ports.filter(orientation=0))[::-1]
p2 = list(w2.ports.filter(orientation=150))[::-1]
gf.routing.route_bundle_all_angle(c, p1, p2, separation=3)
c.plot()
```

## 2. Where the knobs run out

Three common requests need more than the default geometry. Section 5 fixes each one with a pass.

**(a) A route that changes width around a corner.** The built-in bends-and-straights materializer handles a profile change only on a straight spine, and `route_single` cannot give it a transition cell:

```gdsf
c, p1, p2 = stubs(
    "limit_width", 80, 40, cross_section2=gf.cross_section.strip(width=2.0)
)
try:
    gf.routing.route_single(c, p1, p2, cross_section="strip")
except ValueError as error:
    print("ValueError:", error)
```

**(b) A small lateral jog.** A 6 µm offset is shorter than two 10 µm bends. The Manhattan planner therefore loops out and back. An S-bend would fit, but `route_single` has no argument for one.

```gdsf
c, p1, p2 = stubs("limit_jog", 60, 6)
route = gf.routing.route_single(c, p1, p2, cross_section="strip", radius=10)
print("spine:", np.asarray(route).tolist())
print("bends:", route.n_bend90)
c.plot()
```

**(c) Routes that must cross.** The bundle router plans lanes together but does not insert a crossing cell. Notice what happens with two swapped pairs:

```gdsf
c = gf.Component("limit_cross")
gf.routing.route_bundle(
    c,
    [port("a", 0, 0, 0), port("b", 0, 20, 0)],
    [port("c", 100, 20, 180), port("d", 100, 0, 180)],
    cross_section="strip",
)
c.plot()
```

## 3. A route is a spine plus a materializer

Compare four plans without placing geometry. `gf.plan.manhattan` reserves the declared turn allowance. `gf.plan.spine` joins the endpoints directly or through waypoints without reserving bends. Its `free=True` option allows diagonal segments. Each planner returns one slot per pair. A successful `gf.Spine` has read-only points; a `gf.ErrorSpine` instead has a message and the two ports to retry.

```gdsf
a, b = port("a", 0, 0, 0), port("b", 100, 50, 180)
connection = [(a, b)]
plans = {
    "manhattan": gf.plan.manhattan(connection, properties=mat.properties),
    "spine": gf.plan.spine(connection),
    "spine + waypoints": gf.plan.spine(
        connection, waypoints=[(30, 0), (30, 80), (70, 80), (70, 50)]
    ),
    "spine, free": gf.plan.spine(connection, waypoints=[(40, 30)], free=True),
}
for name, (result,) in plans.items():
    assert isinstance(result, gf.Spine)
    print(f"{name:<24}", result.points.tolist())
```

Here are the four spines side by side, each shifted 130 µm. These are only polylines; nothing is materialized yet.

```gdsf
overlay(
    gf.Component("planners"),
    [
        s.points + (130 * i, 0)
        for i, (s,) in enumerate(plans.values())
        if isinstance(s, gf.Spine)
    ],
    width=0.8,
).plot()
```

A `gf.Spine(points, start, end)` is the planner's output: a polyline plus the two **ports** it joins. `gf.route(c, spines, materializer=None)` materializes one spine or a list of them. With **no materializer** it uses the built-in fallback: it sweeps the start port's profile along the spine as a polygon. This places no cells and draws sharp corners.

```gdsf
c, p1, p2 = stubs("route_polygons", 60, 40)
gf.route(c, gf.plan.spine([(p1, p2)]))
print("references (just the two stubs):", len(list(c.insts)))
c.plot()
```

**Legacy · gdsfactory9**: pass a suitable polyline as `waypoints=` to `route_single` to place the same path with the built-in `gdsf.builtin.bends_and_straights`. The actual bends still have to fit.

```gdsf
c, p1, p2 = stubs("route_builtin", 60, 40)
(planned,) = gf.plan.spine([(p1, p2)])
assert isinstance(planned, gf.Spine)
route = gf.routing.route_single(
    c, p1, p2, cross_section="strip", radius=10, waypoints=planned.points
)
print("cells:", [inst.cell.function_name for inst in route.instances])
print(
    "mirrored references:",
    mirrored(c),
    "(right turns reuse the left-turn bend, reflected)",
)
overlay(c, [planned]).plot()
```

## 4. Passes over a work-list

A materializer is just a function `(c, spines) -> leftover spines`. A `Spine`'s two ends are **ports**. The start and end can have **different** cross-sections. A uniform span has matching end profiles; a transition needs a pass that can join them. If you pass a cross-section as an end, as here, you get a free `gf.Port` at that endpoint: a port with no cell behind it.

```gdsf
spine = Spine(
    np.array([[0, 0], [50, 0], [50, 40], [100, 40], [100, -30], [150, -30]], float),
    XS,
    XS,
)
print("points:", spine.points.tolist())
print("start: ", spine.start)
print("end:   ", spine.end)
print("profile:", spine.start.cross_section.name, spine.start.cross_section.width, "µm")
```

A **pass** places what it recognises, then hands back the rest. `place_bends_at_corners` claims every 90° corner. Its leftovers are straight spans, drawn here in purple. Each one ends at a placed bend's port:

```gdsf
bend = gf.components.bend_euler(radius=10)
bend_r = gf.components.bend_euler(radius=10, angle=-90)  # the right-turn cell

c = gf.Component("pass_bends")
leftover = place_bends_at_corners(c, spine, bend, bend_r)
for one in leftover:
    print(
        one.points.round(3).tolist(),
        "  ends:",
        one.start.name or "virtual",
        "->",
        one.end.name or "virtual",
    )
overlay(c, [spine], leftover, width=0.1).plot()
```

Give those leftovers to `place_straights`. It claims every straight span with uniform ends. Nothing is left:

```gdsf
leftover = place_straights(c, leftover, gf.components.straight)
print("leftover:", leftover, "  mirrored references:", mirrored(c))
c.plot()
```

Note `mirrored references: 0`. A right turn uses the cell built for a right turn (`bend_euler(angle=-90)`) instead of a reflected left-turn bend. A symmetric strip looks the same either way. For an asymmetric profile it matters: the off-core band has to stay on one side.

```gdsf
import gdsfactory as gf


@gf.xsection
def asymmetric(width: "float" = 0.5, band: "float" = 1.0) -> "gf.CrossSection":
    return gf.CrossSection(
        "asymmetric",
        [((1, 0), -width / 2, width / 2), ((3, 0), width / 2, width / 2 + band)],
        domain="optical",
    )


ASYM = asymmetric()
asym_spine = Spine(
    np.array([[0, 0], [40, 0], [40, 40], [80, 40], [80, 0], [120, 0]], float),
    ASYM,
    ASYM,
)
asym_bend = partial(gf.components.bend_euler, radius=10, cross_section=ASYM)

c = gf.Component("handed")
for dy, right_turn in ((0, asym_bend(angle=-90)), (-70, None)):  # both vs one hand
    s = Spine(asym_spine.points + (0, dy), ASYM, ASYM)
    rest = place_bends_at_corners(c, s, asym_bend(), right_turn)
    unplaced = place_straights(c, rest, gf.components.straight)
    print("both hands" if right_turn else "left only", "leftovers:", len(unplaced))
c.plot()
```

`chain(*passes)` threads the leftovers from one pass into the next and returns one materializer. Bind each pass's cells with `functools.partial`. Running it has two faces:

* `place(c, m, spines)`, the **partial** face, returns the leftovers. Use it to compose.
* `place_all(c, m, spines)`, the **checked** face, raises `UnplacedError` if anything is left over. Checked placement is atomic: it adds no geometry or links on failure. Partial placement instead processes all valid spines together and passes `ErrorSpine`s through unchanged with the leftovers.

```gdsf
bends_then_straights = chain(
    partial(place_bends_at_corners, bend=bend, bend_reflected=bend_r),
    partial(place_straights, straight=gf.components.straight),
)
c = gf.Component("chained")
print("partial face, leftovers:", place(c, bends_then_straights, spine))
c.plot()
```

A bend pass can **decline** corners. A 20 µm bend does not fit a 15 µm jog, so the bend pass returns the whole spine untouched, because none of its corners can be bent. When only *some* corners fit, the pass places those and hands back the stretch around the tight one — a second pass with a smaller radius then claims that stretch alone. The straight pass declines the jog as well, because the spine is not straight. The checked face then names what was left over:

```gdsf
tight = Spine(np.array([[0, 0], [30, 0], [30, 15], [60, 15]], float), XS, XS)
big = chain(
    partial(
        place_bends_at_corners,
        bend=gf.components.bend_euler(radius=20),
        bend_reflected=gf.components.bend_euler(radius=20, angle=-90),
    ),
    partial(place_straights, straight=gf.components.straight),
)
c = gf.Component("declined")
print("partial face:", [s.points.tolist() for s in place(c, big, tight)])
try:
    place_all(c, big, tight)
except UnplacedError as error:
    print("checked face:", error)
```

## 5. The three failures, fixed by passes

### (b) Tight jog → `place_sbends`

`place_sbends` claims a *step*: two opposite corners whose middle leg is shorter than `max_offset` (two bends would overlap). It runs **before** the bend pass, because the bend pass would otherwise take one corner of the pair. The adapter takes a **signed** offset and returns the cell, so again nothing is mirrored.

```gdsf
def sbend(offset: float) -> "gf.Component":
    return gf.components.bend_s(size=(max(4 * abs(offset), 10.0), offset))


smooth = chain(
    partial(place_sbends, sbend=sbend, max_offset=20.0),  # 2 × radius
    partial(place_bends_at_corners, bend=bend, bend_reflected=bend_r),
    partial(place_straights, straight=gf.components.straight),
)
c, p1, p2 = stubs("fix_jog", 60, 6)
jog = gf.plan.spine([(p1, p2)])
place_all(c, smooth, jog)
print("cells:", [inst.cell.function_name for inst in c.insts][2:])
c.plot()
```

The same chain on a spine with a jog *and* ordinary corners. Each pass takes only what it recognises:

```gdsf
mixed = Spine(
    np.array(
        [[0, 0], [30, 0], [30, 6], [80, 6], [80, 60], [120, 60], [120, 52], [170, 52]],
        float,
    ),
    XS,
    XS,
)
c = gf.Component("fix_jog_mixed")
place_all(c, smooth, mixed)
overlay(c, [mixed], width=0.1).plot()
```

### (a) Width change around a corner → `place_tapers`

The spine starts on `XS` (0.5 µm) and ends on `WIDE` (2 µm). The bend pass leaves the last span with mismatched ends, which makes it a *transition*. `place_tapers` claims transitions and `place_straights` claims uniform spans, so together they cover every straight span. The adapter gets the two cross-sections and owns the taper's length. `prefer` keeps the narrow end as straight waveguide.

```gdsf
def taper(start: "gf.CrossSection", end: "gf.CrossSection") -> "gf.Component":
    return gf.components.taper(length=10.0, width1=start.width, width2=end.width)


tapered = chain(
    partial(place_bends_at_corners, bend=bend, bend_reflected=bend_r),
    partial(place_tapers, transition=taper, prefer=lambda xs: -xs.width),
    partial(place_straights, straight=gf.components.straight),
)
c, p1, p2 = stubs("fix_width", 80, 40, cross_section2=gf.cross_section.strip(width=2.0))
widening = gf.plan.manhattan([(p1, p2)], properties={"bend": 10})
assert isinstance(widening[0], gf.Spine) and not widening[0].uniform
gf.route(c, widening, tapered)
print("cells:", [inst.cell.function_name for inst in c.insts][2:])
c.plot()
```

The passes also recorded the route's **netlist** as they placed it. Each join between two cells is one net, so the chain runs from one stub through the straights, bends and taper to the other. Nothing was reconstructed from geometry afterwards.

```gdsf
for net in c.get_circuit()["nets"]:
    print(
        " <-> ".join(
            f"{t['Port']['instance'][:24]}.{t['Port']['port']}"
            for t in net["terminals"]
        )
    )
```

### (c) Crossing routes → `place_crossings`

This is the only pass that reads *across* spines. It finds where two spines intersect, places a centred crossing there, and splits both spines at the crossing's ports. It runs first, because a crossing arm is long. A crossing it cannot place (a non-90° angle, an arm that does not fit) is a **requirement**, so this pass raises instead of declining.

```gdsf
crossed = chain(
    partial(place_crossings, crossing=lambda angle: gf.components.crossing()),
    partial(
        place_bends_at_corners,
        bend=gf.components.bend_euler(radius=5),
        bend_reflected=gf.components.bend_euler(radius=5, angle=-90),
    ),
    partial(place_straights, straight=gf.components.straight),
)
# the swapped pair from (c): a goes up, b dips under and comes back
a = Spine(np.array([[0, 0], [60, 0], [60, 20], [100, 20]], float), XS, XS)
b = Spine(
    np.array([[0, 20], [30, 20], [30, -20], [75, -20], [75, 0], [100, 0]], float),
    XS,
    XS,
)
c = gf.Component("fix_cross")
place_all(c, crossed, [a, b])
print(
    "crossings placed:", sum(inst.cell.function_name == "crossing" for inst in c.insts)
)
overlay(c, [a, b], width=0.1).plot()
```

`gf.route` takes a list of spines and passes all of them to the materializer in one call, so the crossing pass also works through the normal route driver. Each route records its connectivity through its own axis of the crossing.

```gdsf
c = gf.Component("fix_cross_route")
starts = [port("a", 0, 0, 0), port("b", 0, 20, 0)]
ends = [port("c", 100, 20, 180), port("d", 100, 0, 180)]
gf.route(
    c,
    [Spine(a.points, starts[0], ends[0]), Spine(b.points, starts[1], ends[1])],
    crossed,
)
c.plot()
```

Because the pass works on the whole work-list, a full permutation crosses wherever it needs to:

```gdsf
pitch = 30
lanes = []
for i, j in enumerate([3, 2, 1, 0]):  # reverse the order
    x_turn = 40 + 25 * i
    y0, y1 = i * pitch, j * pitch + 15
    lanes.append(
        Spine(np.array([[0, y0], [x_turn, y0], [x_turn, y1], [200, y1]], float), XS, XS)
    )
c = gf.Component("fix_cross_many")
place_all(c, crossed, lanes)
print(
    "crossings placed:", sum(inst.cell.function_name == "crossing" for inst in c.insts)
)
c.plot()
```

## 6. More passes: custom, all-angle, electrical

### A custom pass that places nothing

A pass may only **rewrite** the work-list. This one splits every long uniform straight into narrow→wide, wide, and wide→narrow spans, to lower propagation loss on long runs. It knows nothing about tapers. The existing `place_tapers` and `place_straights` passes claim the pieces.

Each cut is one free `gf.Port`, shared by the pieces on either side. That keeps the netlist continuous: the links the later passes record join up through it.

```gdsf
import gdsfactory as gf


def widen_long_straights(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    *,
    wide: "gf.CrossSection",
    min_length: float = 60.0,
    taper_length: float = 10.0,
) -> "list[gf.Spine]":
    out = []
    for s in spines:
        p = np.asarray(s.points, float)
        length = float(np.hypot(*(p[-1] - p[0])))
        if len(p) != 2 or not s.uniform or length < min_length:
            out.append(s)  # not ours: hand it on untouched
            continue
        d = (p[-1] - p[0]) / length
        a, b = p[0] + d * taper_length, p[-1] - d * taper_length
        heading = float(np.degrees(np.arctan2(d[1], d[0])))
        cut_a = gf.Port(center=tuple(a), orientation=heading, cross_section=wide)
        cut_b = gf.Port(center=tuple(b), orientation=heading, cross_section=wide)
        out += [
            Spine(np.array([p[0], a]), s.start, cut_a),  # a transition
            Spine(np.array([a, b]), cut_a, cut_b),  # a uniform wide run
            Spine(np.array([b, p[-1]]), cut_b, s.end),  # a transition back
        ]
    return out


low_loss = chain(
    partial(place_bends_at_corners, bend=bend, bend_reflected=bend_r),
    partial(widen_long_straights, wide=WIDE),
    partial(place_tapers, transition=taper),
    partial(place_straights, straight=gf.components.straight),
)
long_route = Spine(
    np.array([[0, 0], [150, 0], [150, 40], [180, 40], [180, 150]], float), XS, XS
)
c = gf.Component("widened")
place_all(c, low_loss, long_route)
c.plot()
```

You can watch the work-list change between passes. Run the passes one at a time and print each span with its two end widths:

```gdsf
work = [long_route]
scratch = gf.Component("scratch")
for name, step in [
    ("bends", partial(place_bends_at_corners, bend=bend, bend_reflected=bend_r)),
    ("widen", partial(widen_long_straights, wide=WIDE)),
    ("tapers", partial(place_tapers, transition=taper)),
    ("straights", partial(place_straights, straight=gf.components.straight)),
]:
    work = place(scratch, step, work)
    print(
        f"after {name:<9}",
        [
            (
                round(float(np.hypot(*(s.points[-1] - s.points[0]))), 1),
                s.start.width,
                s.end.width,
            )
            for s in work
        ],
    )
```

### All-angle

`place_bends` is the non-Manhattan bend pass. Its adapter receives the **signed** turn angle and returns a cell for exactly that turn. `off_grid=True` keeps the references unrounded, so a chain of angled joints is rounded once, not once per reference.

```gdsf
any_angle = chain(
    partial(
        place_bends,
        bend=lambda turn: gf.components.bend_euler(radius=10, angle=turn),
        off_grid=True,
    ),
    partial(place_straights, straight=gf.components.straight, off_grid=True),
)
zigzag = Spine(
    np.array([[0, 0], [40, 0], [80, 30], [140, 30], [170, -20], [230, -20]], float),
    XS,
    XS,
)
c = gf.Component("all_angle")
place_all(c, any_angle, zigzag)
overlay(c, [zigzag], width=0.1).plot()
```

### Electrical: polygons, not cells

`place_extrude` sweeps a uniform span as the component's own polygons, the way `route_bundle_electrical` does. `place_taper_polygon` adds a bounded taper whose length comes from the adapter's slope rule. The old electrical router has no taper of this kind.

```gdsf
M10 = gf.get_cross_section("metal_routing")  # 10 µm
M30 = gf.get_cross_section("metal_routing", width=30.0)

metal = chain(
    partial(
        place_taper_polygon, taper=lambda a, b: abs(a.width - b.width) / 0.5, at="start"
    ),  # slope 0.5
    place_extrude,
)
wire = Spine(np.array([[0, 0], [150, 0], [150, 120], [300, 120]], float), M30, M10)
c = gf.Component("metal")
place_all(c, metal, wire)
print(
    "references:",
    len(list(c.insts)),
    "  polygons on (49, 0):",
    len(c.polygons((49, 0))),
)
c.plot()
```

## 7. Declaring a materializer: `@gf.materializer`

Wrap a chain in a function shaped `(c, spines, **config)`. Every configuration parameter needs a default. Decorator properties describe the outer strategy; they aren't inferred from the names of parameters or merged from child passes. Here we declare `bend` but leave `width` open: each route starts on its own profile and may **change** width on the way.

```gdsf
import gdsfactory as gf


@gf.materializer(domain="optical", bend=gf.expr("radius"))
def waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: "float" = 10.0,
    sbend_max_offset: "float" = 0.0,
    widen_to: "float" = 0.0,
    widen_min_length: "float" = 60.0,
    taper_length: "float" = 10.0,
) -> "list[gf.Spine]":
    """Bends and straights, with optional S-bends, width tapers and widening."""
    leftover = []
    for s in spines:
        xs = s.start.cross_section

        def taper(a: "gf.CrossSection", b: "gf.CrossSection") -> "gf.Component":
            return gf.components.taper(
                length=taper_length, width1=a.width, width2=b.width
            )

        passes: list[Callable[[gf.Component, list[gf.Spine]], list[gf.Spine]]] = []
        if sbend_max_offset:
            passes.append(
                partial(
                    place_sbends,
                    max_offset=sbend_max_offset,
                    sbend=lambda dy: gf.components.bend_s(
                        size=(max(4 * abs(dy), 10.0), dy), cross_section=xs
                    ),
                )
            )
        passes.append(
            partial(
                place_bends_at_corners,
                bend=gf.components.bend_euler(radius=radius, cross_section=xs),
                bend_reflected=gf.components.bend_euler(
                    radius=radius, angle=-90, cross_section=xs
                ),
            )
        )
        if widen_to:
            wide = (
                gf.components.taper(width1=xs.width, width2=widen_to)
                .ports["o2"]
                .cross_section
            )
            passes.append(
                partial(
                    widen_long_straights,
                    wide=wide,
                    min_length=widen_min_length,
                    taper_length=taper_length,
                )
            )
        passes += [
            partial(place_tapers, transition=taper, prefer=lambda x: -x.width),
            partial(place_straights, straight=gf.components.straight),
        ]
        leftover += place(c, chain(*passes), [s])
    return leftover


print(waveguide.materializer_name, "| domain:", waveguide.domain)
```

The declaration and its configurations both expose `.properties` without running geometry. `.configure` binds explicit arguments like `functools.partial`; call-time overrides are temporary.

| Call | Face | Returns |
| --- | --- | --- |
| `waveguide(c, spines, **config)` | checked | `c`; raises `UnplacedError` on leftovers |
| `waveguide.place(c, spines, **config)` | partial | the leftovers, so it composes further |
| `waveguide.configure(**config)` | factory | another callable with updated `.properties` |

```gdsf
c = gf.Component("declared_direct")
waveguide(c, [mixed], sbend_max_offset=20.0)
c.plot()
```

```gdsf
print("partial face (no S-bends, so the 6 µm jog is declined):")
for s in waveguide.place(gf.Component("declared_partial"), [mixed]) or []:
    print("  leftover", s.points.tolist())
```

```gdsf
low_loss_wg = waveguide.configure(sbend_max_offset=20.0).configure(widen_to=2.0)
print(low_loss_wg.properties)
print("reference:", low_loss_wg.reference)
print("config:   ", low_loss_wg.config())
```

Give both pairs to `gf.plan.spine` and materialize once. The first offset is only 6 µm: we want to *keep* the jog for the S-bend pass, not force the planner to find space for two quarter turns. The second pair ends at a wider port. The body sees both endpoint profiles, not just a width estimate.

```gdsf
c = gf.Component("new_style_route")
a = c << gf.components.straight(length=10)
b = c << gf.components.straight(length=10)
b.move((250, 6))  # a 6 µm jog over 240 µm
corner = c << gf.components.straight(
    length=10, cross_section=gf.cross_section.strip(width=2.0)
)
corner.rotate(90)
corner.move((330, 120))  # a 2 µm port, facing down

mixed_pairs = [(a.ports["o2"], b.ports["o1"]), (b.ports["o2"], corner.ports["o1"])]
spines = gf.plan.spine(mixed_pairs, properties=low_loss_wg.properties)
gf.route(c, spines, low_loss_wg)
c.plot()
```

An electrical materializer is declared the same way. `domain="electrical"` means it is only offered for electrical nets. Here a 100 µm pad edge connects to a 10 µm wire. The bottom route uses slope 1, the top route slope 0.5, so its taper is twice as long.

```gdsf
import gdsfactory as gf


@gf.materializer(domain="electrical")
def metal_wire(
    c: "gf.Component", spines: "list[gf.Spine]", slope: "float" = 1.0
) -> "list[gf.Spine]":
    """Metal sweep; a width change is a bounded taper at the wide end."""
    return place(
        c,
        chain(
            partial(
                place_taper_polygon,
                taper=lambda a, b: abs(a.width - b.width) / slope,
                prefer=lambda x: -x.width,
            ),
            place_extrude,
        ),
        spines,
    )


c = gf.Component("declared_metal")
for i, slope in enumerate((1.0, 0.5)):
    pad = c << gf.components.pad()
    pad.move((0, 300 * i))
    probe = port(f"w{i}", 450, 300 * i + 150, 180, xs=M10)  # a 10 µm metal port
    wire_mat = metal_wire.configure(slope=slope)
    wires = gf.plan.spine([(pad.ports["e3"], probe)], properties=wire_mat.properties)
    gf.route(c, wires, wire_mat)
print("pad e3 is", pad.ports["e3"].width, "µm wide; the probe port is", M10.width, "µm")
c.plot()
```

## 8. Legacy · gdsfactory9: custom geometry

`route_single` and `route_bundle` take `config=`, a materializer. The router still uses its own planning arguments, not the configured properties, to decide the spines, including lanes, pitch and `sort_ports`, and your materializer decides the geometry. `route_bundle` gives it all the bundle's spines in one call. Here is the same bundle twice: the default materializer at the top, and `low_loss_wg` at the bottom.

```gdsf
c = gf.Component("bundle_two_materializers")
for dy, config in ((0, None), (-250, low_loss_wg)):
    starts = [port(f"s{i}", 0, dy + 10 * i, 0) for i in range(5)]
    ends = [port(f"e{i}", 300, dy + 120 + 10 * i, 180) for i in range(5)]
    gf.routing.route_bundle(
        c, starts, ends, config=config, cross_section="strip", radius=10, separation=10
    )
c.plot()
```

Here **rows** are planners (`gf.plan.manhattan`, `gf.plan.spine`, `gf.plan.spine` with waypoints) and **columns** are materializers (polygon sweep, legacy built-in, configured `waveguide`). The waypoints include a 15 µm jog. The built-in rejects it without leaving a partial route (bottom middle). The declared one places an S-bend there (bottom right).

```gdsf
jog_wg = waveguide.configure(sbend_max_offset=20.0)
c = gf.Component("planner_by_materializer")
for row, plan in enumerate(["manhattan", "spine", "waypoints"]):
    for col, policy in enumerate(["polygons", "builtin", "declared"]):
        ox, oy = 170 * col, -130 * row
        a, b = port("a", ox, oy, 0), port("b", ox + 120, oy + 50, 180)
        connection = [(a, b)]
        if plan == "manhattan":
            (path,) = gf.plan.manhattan(connection, properties=jog_wg.properties)
        elif plan == "spine":
            (path,) = gf.plan.spine(connection)
        else:
            (path,) = gf.plan.spine(
                connection,
                waypoints=[
                    (ox + 40, oy),
                    (ox + 40, oy + 15),
                    (ox + 90, oy + 15),
                    (ox + 90, oy + 50),
                ],
            )
        assert isinstance(path, gf.Spine)
        before = len(list(c.insts))
        try:
            if policy == "polygons":
                gf.route(c, path)
            elif policy == "builtin":
                gf.routing.route_single(
                    c, a, b, cross_section="strip", radius=10, waypoints=path.points
                )
            else:
                gf.route(c, path, jog_wg)
        except ValueError as error:
            assert (plan, policy) == ("waypoints", "builtin")
            assert len(list(c.insts)) == before
            print(f"{plan} × {policy}: ValueError: {error}")
c.plot()
```

Finally compare the default legacy bundle against `gf.plan.bundle` with our opening `plain` materializer. Use matching pitch and bend allowances. On this symmetric strip, reflecting a left bend or using a dedicated right bend should give the same flattened geometry. Check with an XOR:

```gdsf
layouts = {}
for name in ("legacy", "planned"):
    c = gf.Component(f"equivalence_{name}")
    if name == "legacy":
        gf.routing.route_bundle(
            c, left, right, cross_section="strip", radius=10, separation=3.5
        )
    else:
        gf.route(c, results, mat)
    print(f"{name}: {len(list(c.insts))} references, {mirrored(c)} mirrored")
    c.flatten()
    layouts[name] = c
xor = gf.boolean(layouts["legacy"], layouts["planned"], "xor", (1, 0))
print("XOR area on (1, 0):", xor.area((1, 0)), "µm²")
assert xor.area((1, 0)) == 0
layouts["planned"].plot()
```

## 9. Cheat sheet

| You want | Legacy · gdsfactory9 | `gf.plan` and materializers |
| --- | --- | --- |
| One route | `route_single(c, p1, p2, cross_section=…)` | `gf.plan.manhattan([(p1, p2)], properties=mat.properties)` then `gf.route(c, results, mat)` |
| Several routes, one materializer call | `route_bundle(..., config=mat)` | `gf.route(c, [spine1, spine2], mat)` |
| A bundle | `route_bundle(c, ports1, ports2, …)` | `gf.plan.bundle(pairs, properties=mat.properties)` |
| Your own polyline | `route_single(…, waypoints=pts)` | `gf.Spine(pts, p1, p2)`, or `gf.plan.spine(pairs, waypoints=...)` |
| Polygon sweep, no cells | `route_bundle_electrical` | `place_extrude`, or `gf.route` with no config |
| S-bends | `route_bundle_sbend` (whole route) | `place_sbends` (only the steps that need one) |
| Off-Manhattan | `route_bundle_all_angle` | `place_bends` with a signed-turn adapter, `off_grid=True` |
| Width change on a cornered route | default placement can raise `ValueError` | `place_tapers` / `place_taper_polygon` |
| Crossings | no automatic crossing cell | `place_crossings` over the whole work-list |
| A behaviour with no keyword | `config=` where supported | write a pass `(c, spines) -> leftovers` and `chain` it |
| Name it for the store | (the router's name) | `@gf.materializer(domain=…)` + `.configure(**params)` |

Remember:

* **Order matters.** Put the pass for a larger pattern before the pass for a smaller one: crossings, then S-bends, then bends, then tapers and straights.
* **Partial or checked.** Passes return unplaced work. `place_all`, a declared materializer's direct call and `gf.route` require every route to finish.
* **All spines at once.** `gf.route(c, [spines…], mat)` and `route_bundle(config=…)` give the materializer every spine in one call, so cross-route passes such as `place_crossings` work through them.
* **Spine ends are ports.** Leftovers end at the ports of the cells a pass placed, and each pass records the joins it makes, so the netlist comes out of materialization itself. A cut with no cell behind it is one shared free `gf.Port`.
* **Handedness.** Supply both local turns for an asymmetric profile. A mirrored start can reflect the entire run.
