# Planners and materializers

Routing has two independent halves:

1. **Plan** a `gf.Spine`: a polyline plus the two ports it joins.
2. **Materialize** it: place cells or draw polygons along that polyline.

`gf.routing.plan` is the planner namespace: every `plan_*` wraps a legacy
gdsfactory9 helper and returns a `gf.Spine` (or a list of them). A materializer
has the signature `(component, spines) -> leftover spines`; `gf.route` runs one
over all spines in a single checked call. This notebook tours the planners, the
built-in materializers, and custom ones built from passes or declared with
`@gf.materializer`.

```gdsf
import json
import tempfile
from functools import partial
from pathlib import Path

import gdsfactory as gf
from gdsfactory._materializers import (
    UnplacedError,
    chain,
    place,
    place_bends,
    place_bends_at_corners,
    place_straights,
    plot_spines,
)

# A disposable store outside the repository, never a project's `.gdsf`.
_work = tempfile.TemporaryDirectory(prefix="gdsf-planners-notebook-")
gf.open_store(str(Path(_work.name) / ".gdsf"))

# Take the profile from a cell port so its identity matches placed cells.
XS = gf.components.straight(length=1).ports["o1"].cross_section
RADIUS = 10.0


def port(
    name: str, x: float, y: float, angle: float, xs: "gf.CrossSection" = XS
) -> "gf.Port":
    """A free-standing port: (x, y) in µm, `angle` the outward direction."""
    return gf.Port(name, center=(x, y), orientation=angle, cross_section=xs)
```

## 1. Planners return `Spine`s

`gf.routing.plan` collects the planners in one namespace. They all accept two
ports (and their shape-specific options) and return a `gf.Spine`, ready for
`gf.route`. No geometry is placed until a materializer runs.

```gdsf
print("planners:", ", ".join(sorted(gf.routing.plan.__all__)))

a, b = port("a", 0, 0, 0), port("b", 100, 50, 270)
plans = {
    "plan_spine": gf.routing.plan.plan_spine(a, b),
    "plan_spine(waypoints=...)": gf.routing.plan.plan_spine(a, b, [(30, 0), (30, 50)]),
    "plan_manhattan": gf.routing.plan.plan_manhattan(a, b, radius=RADIUS),
    "plan_L": gf.routing.plan.plan_L(a, b),
    "plan_manhattan_shape": gf.routing.plan.plan_manhattan_shape(a, b, RADIUS),
}
for name, spine in plans.items():
    print(f"{name:<28}", spine.points.round(2).tolist())
```

Each result has `.points`, `.start`, `.end`, `.length` and `.uniform`. Shift
the spines apart here only to plot them side by side; nothing is materialized
yet.

```gdsf
gallery = [
    gf.Spine(spine.points + (150 * index, 0), XS, XS)
    for index, spine in enumerate(plans.values())
]
plot_spines(gallery)
```

Shape planners cover the rest of the family: `plan_straight`, `plan_U`,
`plan_J`, `plan_C`, `plan_Z`, `plan_V`, `plan_loopback`, and the automatic
`plan_manhattan_shape`. `plan_bundle` returns one `Spine` per pair, and
`plan_dubins` wraps Dubins arcs as tangent-line corners. `plan_astar` wraps
`route_astar_waypoints` and still takes the grid arguments the legacy helper
needs.

## 2. Built-in materializers

`gf.route(component, spines, materializer)` has two built-in options:

* `materializer=None` uses **`gdsf.builtin.polygons`**: it sweeps the spine's
  profile along the polyline as a polygon, so corners are sharp and no cells
  are placed.
* The serializable config for **`gdsf.builtin.bends_and_straights`** places
  quarter-turn bends and straights along a Manhattan spine. `route_single`
  uses this same built-in internally.

```gdsf
p1, p2 = port("p1", 0, 0, 0), port("p2", 100, 50, 270)
spine = gf.routing.plan.plan_L(p1, p2)

c_polygons = gf.Component("builtin_polygons")
gf.route(c_polygons, spine)
print(
    "polygons:",
    len(list(c_polygons.insts)),
    "cells,",
    c_polygons.area((1, 0)),
    "µm² on (1, 0)",
)

# A serializable materializer config, as a host or store would carry it.
builtin_config = {
    "kind": {
        "function": {
            "name": "gdsf.builtin.bends_and_straights",
            "params": json.dumps({"radius": RADIUS}),
        }
    }
}
c_builtin = gf.Component("builtin_bends_and_straights")
gf.route(c_builtin, spine, builtin_config)
print(
    "bends_and_straights:",
    len(list(c_builtin.insts)),
    "cells:",
    [inst.cell.function_name for inst in c_builtin.insts],
)
plot_spines(spine, c_builtin)
```

A materializer is not a class or a global mode: `gf.route` accepts any callable
`(c, spines) -> leftovers`, any configured `@gf.materializer`, or a config
mapping. That is the seam for a custom geometry policy.

## 3. Custom materializers from passes

The passes in `gdsfactory._materializers` each claim one pattern and return
what they did not place. `chain(*passes)` composes them into a materializer.
Place bends first (they bound the straight runs), then straights.

```gdsf
def bend_for(turn: float, radius: float = RADIUS) -> "gf.Component":
    return gf.components.bend_euler(angle=turn, radius=radius, cross_section=XS)


custom = chain(
    partial(
        place_bends_at_corners,
        bend=bend_for(90.0),
        bend_reflected=bend_for(-90.0),
    ),
    partial(place_straights, straight=gf.components.straight),
)

c_custom = gf.Component("custom_chain")
leftover = place(c_custom, custom, spine)
print("cells:", [inst.cell.function_name for inst in c_custom.insts])
print("leftover:", leftover)
```

`place(c, materializer, spines)` is the **partial** face: it places what it can
and returns leftovers. `place_all(c, materializer, spines)` is the **checked**
face: it raises `UnplacedError` if anything remains. `gf.route` runs the checked
face under a scratch component, so a failed route leaves the component empty.

```gdsf
tight = gf.Spine(
    [[0, 0], [30, 0], [30, 15], [60, 15]],
    XS,
    XS,
)

c_partial = gf.Component("partial_tight")
leftover = place(c_partial, custom, tight)
print("partial leftover:", [s.points.round(1).tolist() for s in leftover])

c_atomic = gf.Component("atomic_tight")
try:
    gf.route(c_atomic, tight, custom)
except UnplacedError as error:
    print("checked face:", str(error).splitlines()[0])
print("cells left in failed component:", len(list(c_atomic.insts)))
```

## 4. Declaring a materializer with `@gf.materializer`

Wrapping the chain in a function shaped `(c, spines, **config)` declares a
materializer in the store. Every config parameter needs a default. The
decorated function has three faces:

| Call | Face | Returns |
| --- | --- | --- |
| `smooth_waveguide(c, spines, **config)` | checked | `c`; raises `UnplacedError` on leftovers |
| `smooth_waveguide.place(c, spines, **config)` | partial | leftover spines |
| `smooth_waveguide.configure(**config)` | factory | configured materializer for `gf.route` / a router |

```gdsf
@gf.materializer(domain="optical")
def smooth_waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: "float" = 10.0,
) -> "list[gf.Spine]":
    """Place a bend at every 90-degree corner, then straights."""
    leftover = []
    for spine in spines:
        xs = spine.start.cross_section
        bend = gf.get_component("bend_euler", radius=radius, cross_section=xs)
        bend_right = gf.get_component(
            "bend_euler", radius=radius, angle=-90, cross_section=xs
        )
        runs = place_bends_at_corners(c, spine, bend, bend_right)
        leftover.extend(place_straights(c, runs, gf.components.straight))
    return leftover


configured = smooth_waveguide.configure(radius=5.0)
c_declared = gf.Component("declared_materializer")
gf.route(c_declared, spine, configured)
print("configured radius=5:", [inst.cell.function_name for inst in c_declared.insts])
print("config:", configured.config())
```

`gf.route` hands every spine in the work-list to the materializer in **one**
call. A bundle is therefore just a list of spines from `plan_bundle`:

```gdsf
left = [port(f"L{i}", 0, y, 0) for i, y in enumerate([0, 20, 40])]
right = [port(f"R{i}", 160, y + 30, 180) for i, y in enumerate([0, 20, 40])]
bundle = gf.routing.plan.plan_bundle(
    left,
    right,
    cross_section=XS,
    radius=RADIUS,
    separation=5,
    sort_ports=True,
)
print("lanes:", len(bundle), "| first spine:", bundle[0].points.round(1).tolist())

c_bundle = gf.Component("plan_bundle")
gf.route(c_bundle, bundle, smooth_waveguide.configure(radius=RADIUS))
print("cells:", len(list(c_bundle.insts)))
c_bundle.plot()
```

## 5. All-angle materializer and `plan_dubins`

`place_bends` places a bend at *any* corner angle: its adapter receives the
signed turn and builds the cell for it. `off_grid=True` keeps fractional
coordinates exact. Combining it with `place_straights` gives an all-angle
materializer, which is what a `plan_dubins` spine needs: each Dubins arc is a
corner at the intersection of its entry and exit tangent lines.

```gdsf
@gf.materializer(domain="optical")
def all_angle_waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: "float" = 10.0,
) -> "list[gf.Spine]":
    """Place circular bends at any angle, then straights, off-grid."""
    leftover = []
    for spine in spines:
        xs = spine.start.cross_section
        runs = place_bends(
            c,
            spine,
            lambda turn: gf.components.bend_circular(
                angle=turn, radius=radius, cross_section=xs
            ),
            off_grid=True,
        )
        leftover.extend(place_straights(c, runs, gf.components.straight, off_grid=True))
    return leftover


d1 = port("d1", 0, 0, 0)
d2 = port("d2", 30, 20, 180)
dubins = gf.routing.plan.plan_dubins(d1, d2, XS, radius=RADIUS)
print("dubins corners:", dubins.points.round(2).tolist())
c_dubins = gf.Component("dubins")
gf.route(c_dubins, dubins, all_angle_waveguide.configure(radius=RADIUS))
print("cells:", [inst.cell.function_name for inst in c_dubins.insts])
plot_spines(dubins, c_dubins)
```

The arc radius is a materializer parameter, not part of the `Spine`, so pass
the same radius to `plan_dubins` and to the all-angle materializer.

## 6. Cheat sheet

| You want | Call |
| --- | --- |
| Automatic spine between ports | `gf.routing.plan.plan_spine(p1, p2, waypoints=...)` |
| A named shape | `plan_L`, `plan_U`, `plan_J`, `plan_C`, `plan_Z`, `plan_V`, `plan_straight`, `plan_manhattan_shape` |
| Manhattan backbone / loopback | `plan_manhattan(p1, p2, radius=...)`, `plan_loopback(...)` |
| Grid-routed A* spine | `plan_astar(port1=..., port2=..., ...)` |
| All-angle Dubins spine | `plan_dubins(p1, p2, radius=...)` |
| A bundle of spines | `plan_bundle(ports1, ports2, radius=..., separation=...)` |
| Sharp polygon sweep, no cells | `gf.route(c, spine)` |
| Built-in bends + straights | `gf.route(c, spine, {"kind": {"function": {"name": "gdsf.builtin.bends_and_straights"}}})` |
| Compose passes | `chain(partial(place_bends_at_corners, ...), partial(place_straights, ...))` |
| Declare and configure | `@gf.materializer(domain="optical")`, then `.configure(radius=...)` |
| Partial vs checked | `place(c, mat, spines)` vs `place_all(...)` / `gf.route(...)` (`UnplacedError`) |
