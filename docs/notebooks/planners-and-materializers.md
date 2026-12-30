# Planners and materializers

Let's route a waveguide in two steps:

1. **Plan** with `spines = gf.plan.manhattan(pairs, bend=10)` (or optionally sync defaults with `properties=mat.properties`). The planner picks a path for each pair of ports without drawing anything.
2. **Place** with `routes = mat(c, spines)`. The materializer turns those paths into geometry in component `c` and returns one `gf.Route` per spine.

We'll start with one bend, then plan a bundle, inspect unfinished work and retry just the pairs that failed. The last examples build unequal-arm and all-angle bends. All distances are in µm.

```gdsf
import json
import tempfile
from functools import partial
from pathlib import Path

import gdsfactory as gf
from gdsfactory.materialize import (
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


def port(
    name: str, x: float, y: float, angle: float, xs: "gf.CrossSection" = XS
) -> "gf.Port":
    """A free-standing port: (x, y) in µm, `angle` the outward direction."""
    return gf.Port(name, center=(x, y), orientation=angle, cross_section=xs)
```

## 1. Declare a waveguide materializer

Read the body from the inside out. For each spine, make a left and a right bend using the starting port's profile. Place the bends first, then fill the runs between them with straights. Each **pass** returns work it couldn't place. The body returns whatever remains after both passes.

`@gf.materializer` makes this function a callable routing recipe. Give each setting a default. The decorator tells planners what to reserve: here `bend` is the distance a quarter turn needs on each leg and `spacing` is the minimum center pitch. `gf.expr("radius")` reads a setting; a plain string like `"optical"` is literal.

```gdsf
@gf.materializer(domain="optical", bend=gf.expr("radius"), spacing=gf.expr("pitch"))
def smooth_waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: float = 10.0,
    gap: float = 2.5,
    pitch: float = gf.expr("gap + 0.5"),
) -> "list[gf.Spine]":
    """Place the 90-degree bends that fit, then straights."""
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


mat = smooth_waveguide
print(mat.properties)
```

Reading `mat.properties` doesn't place anything. With the defaults, each turn needs 10 µm on either side and `pitch` is `gap + 0.5`, or 3 µm. Try `radius=15.0` above and rerun both cells. Watch where the straight ends and the bend starts. Restore the defaults before continuing.

```gdsf
pairs = [(port("a", 0, 0, 0), port("b", 100, 50, 270))]
spines = gf.plan.manhattan(pairs, bend=10)
(spine,) = spines
assert isinstance(spine, gf.Spine)
print("planned points:", spine.points.tolist())

c = gf.Component("first_turn")
routes = mat(c, spines)
print("placed cells:", [inst.cell.function_name for inst in routes[0].instances])
assert routes[0].physical_length is not None
print("physical length:", round(routes[0].physical_length, 2), "µm")
plot_spines(spine, c)
```

## 2. Compare plans without placing

Pass a list even for one connection. Each pair gets a `gf.Spine` (a polyline and its two ports) or a `gf.ErrorSpine` explaining a failed search, in input order. Here only the Manhattan searches use the bend allowance. `spine` and `L` describe geometry without checking bend fit.

```gdsf
plans = {
    "spine": gf.plan.spine(pairs),
    "spine with waypoints": gf.plan.spine(pairs, waypoints=[(30, 0), (30, 50)]),
    "manhattan": gf.plan.manhattan(pairs, bend=10),
    "L": gf.plan.L(pairs),
    "manhattan_shape": gf.plan.manhattan_shape(pairs, bend=10),
}
for name, (result,) in plans.items():
    assert isinstance(result, gf.Spine)
    print(f"{name:<24}", result.points.round(2).tolist())
```

Each successful result has read-only `.points`, `.start`, `.end`, `.length` and `.uniform`. Shift
the spines apart here only to plot them side by side; nothing is materialized
yet.

```gdsf
gallery = [
    gf.Spine(spine.points + (150 * index, 0), XS, XS)
    for index, (spine,) in enumerate(plans.values())
    if isinstance(spine, gf.Spine)
]
plot_spines(gallery)
```

For joint lane planning use `gf.plan.bundle`. For obstacles, `gf.plan.astar` searches a shared `blocked_grid` independently for each pair. Inflate blocked cells for clearance; the grid describes forbidden centerline positions, not the full width of a route.

## 3. Plan lanes together

Use the same `mat` for planning and placement. Here we're free to re-pair the banks, so we call `sort_ports`. **Skip sorting for fixed pairs.** `spacing` and the planner option `separation` both set minimum center pitch. The planner also allows for `width`, defaulting to the widest port involved.

Optional: to reuse different settings, bind them once with `compact = smooth_waveguide.configure(radius=5.0, gap=4.5)`. Then plan with `compact.properties` and place with `compact(c, spines)`. For defaults, just use the declaration.

```gdsf
left = [port(f"L{i}", 0, y, 0) for i, y in enumerate([0, 20, 40])]
right = [port(f"R{i}", 160, y + 30, 180) for i, y in enumerate([0, 20, 40])]
ordered = gf.plan.sort_ports(list(zip(reversed(left), right, strict=True)))
bundle = gf.plan.bundle(ordered, properties=mat.properties)
c_bundle = gf.Component("plan_bundle")
mat(c_bundle, bundle)
print("lanes:", len(bundle), "cells:", len(list(c_bundle.insts)))
c_bundle.plot()
```

## 4. Inspect unfinished work

What if we draw a 15 µm jog by hand? Two 10 µm bends won't fit. Compare these calls on separate components:

- `mat.place(c, spines)` is **partial**. It places what it can in `c` and returns the leftovers for another pass.
- `mat(c, spines)` is **checked** (like `mat.place_all(c, spines)`). It returns `list[gf.Route]` on success. Leftovers raise `gf.UnplacedError` without copying the partial layout into `c`.

Include the first, easy route too, so we can see the difference.

```gdsf
tight = gf.Spine([[0, 80], [30, 80], [30, 95], [60, 95]], XS, XS)
batch = [spine, tight]

c_partial = gf.Component("partial_tight")
leftover = mat.place(c_partial, batch)
assert leftover and list(c_partial.insts)
print("partial leftover:", [s.points.round(1).tolist() for s in leftover])
print("cells kept:", len(list(c_partial.insts)))

c_atomic = gf.Component("atomic_tight")
try:
    mat(c_atomic, batch)
except UnplacedError as error:
    print("checked:", error)
assert not list(c_atomic.insts)
```

## 5. Retry failed pairs, not the whole batch

A planner can fail **before** placement. Try straight lines first: only the second pair is offset. Its `gf.ErrorSpine` carries the ports and a message, not invented points. Invalid settings still raise immediately.

Checked placement reports the failed indices before running the body. Partial placement passes failures through unchanged and works on the valid paths. Use a separate preview so the first success won't be drawn twice.

```gdsf
pairs = [
    (port("a", 0, 0, 0), port("b", 100, 0, 180)),
    (port("c", 0, 30, 0), port("d", 100, 60, 180)),
]
attempt = gf.plan.straight(pairs, properties=mat.properties)
first, failed = attempt
assert isinstance(first, gf.Spine) and isinstance(failed, gf.ErrorSpine)
preview = gf.Component("preview")
remaining = mat.place(preview, attempt)
assert len(remaining) == 1 and remaining[0] is failed
assert len(list(preview.insts)) == 1

retry = gf.Component("retry")
try:
    mat(retry, attempt)
except UnplacedError as error:
    print(error)
assert not list(retry.insts)
```

Replace only the failed slots with Manhattan plans. The first spine stays exactly as it was. Once all slots are ready, place the batch together.

```gdsf
for i, result in enumerate(attempt):
    if isinstance(result, gf.ErrorSpine):
        (attempt[i],) = gf.plan.manhattan(
            [(result.start, result.end)], properties=mat.properties
        )
assert attempt[0] is first
mat(retry, attempt)
retry.plot()
```

## 6. Compose passes directly

If every route uses the same profile, we can bind the cells once with `functools.partial`. `chain` hands each pass's leftovers to the next. This is a bare chain, not a declaration: use `place` to inspect its leftovers.

```gdsf
def bend_for(turn: float, radius: float = 10.0) -> "gf.Component":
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

## 7. A 10/13 µm bend in a 23 µm jog

Build a real quarter turn with 3 µm of straight already on its exit. Measure the distances to the intersection of its port tangents in **travel order**. The bend consumes 10 µm before and 13 µm after each corner. Reflecting the turn on this symmetric strip doesn't swap those arms.

```gdsf
@gf.cell
def lead_out_bend(r: float = 10.0, lead: float = 3.0) -> gf.Component:
    c = gf.Component()
    arc = c << gf.components.bend_circular(radius=r)
    tail = c << gf.components.straight(length=lead)
    tail.connect("o1", arc.ports["o2"])
    c.add_port("o1", port=arc.ports["o1"])
    c.add_port("o2", port=tail.ports["o2"])
    return c


@gf.materializer(domain="optical", bend=(gf.expr("r"), gf.expr("r + lead")))
def lead_out(
    c: gf.Component, spines: list[gf.Spine], r: float = 10.0, lead: float = 3.0
) -> list[gf.Spine]:
    runs = place_bends_at_corners(c, spines, lead_out_bend(r=r, lead=lead))
    return place_straights(c, runs, gf.components.straight)


measured = gf.materialize.measure_bend(lead_out_bend())
print("measured arms:", measured, "declared:", lead_out.properties["bend"])
pair = [(port("in", 20, 0, 0), port("out", 120, 23, 180))]
(path,) = gf.plan.manhattan(pair, bend=measured)
assert isinstance(path, gf.Spine) and len(path.points) == 4 and path.length == 123
exact = gf.Component("exact_contact")
lead_out(exact, [path])
bend_name = lead_out_bend().name
turns = [inst for inst in exact.insts if inst.cell.name == bend_name]
assert len(turns) == 2
assert turns[0].ports["o2"].center == turns[1].ports["o1"].center
print(path.points.tolist(), [inst.cell.function_name for inst in exact.insts])
plot_spines(path, exact)
```

The shared leg needs **13 + 10 = 23 µm**. The bends touch directly; no zero-length straight is inserted. A 22 µm offset needs a different path, while 24 µm leaves 1 µm of straight. Reserving 13 on both sides would require 26 µm. Joint bundle planning still uses the larger arm conservatively. Planning allowances don't change the ports of the cells, nor do they reroute a hand-drawn spine.

## 8. All-angle materializer and `gf.plan.dubins`

`place_bends` places a bend at *any* corner angle: its adapter receives the
signed turn and builds the cell for it. `off_grid=True` keeps fractional
coordinates exact. Combining it with `place_straights` gives an all-angle
materializer, which is what a `gf.plan.dubins` spine needs: each Dubins arc is a
corner at the intersection of its entry and exit tangent lines.

```gdsf
@gf.materializer(
    domain="optical", bend_model={"type": "circular", "radius": gf.expr("radius")}
)
def all_angle_waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: float = 10.0,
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
(dubins,) = gf.plan.dubins([(d1, d2)], properties=all_angle_waveguide.properties)
assert isinstance(dubins, gf.Spine)
print("dubins corners:", dubins.points.round(2).tolist())
c_dubins = gf.Component("dubins")
all_angle_waveguide(c_dubins, [dubins])
print("cells:", [inst.cell.function_name for inst in c_dubins.insts])
plot_spines(dubins, c_dubins)
```

Dubins needs a curvature radius, not a quarter-turn footprint. Declare `bend_model` as above or pass `radius=` explicitly. Use matching circular bends: the spine stores corners, not arcs.

## 9. Optional: compare built-in configurations

Sometimes you have a serialized recipe rather than a callable `mat`. The generic `gf.route` driver accepts a config mapping. Compare the same first turn with two built-ins:

* With no config, `gdsf.builtin.polygons` sweeps the profile around a sharp corner, without cells.
* `gdsf.builtin.bends_and_straights` places quarter turns and straights, as in the Legacy · gdsfactory9 `route_single` router.

```gdsf
c_polygons = gf.Component("builtin_polygons")
gf.route(c_polygons, spine)
print(
    "polygons:",
    len(list(c_polygons.insts)),
    "cells,",
    c_polygons.area((1, 0)),
    "µm² on (1, 0)",
)

# A serializable materializer config, as stored with a route.
builtin_config = {
    "kind": {
        "function": {
            "name": "gdsf.builtin.bends_and_straights",
            "params": json.dumps({"radius": 10.0}),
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

Compare the cell names with the first plot. For a declared recipe there is no dictionary to build: call `mat(c, spines)` directly.

## 10. Cheat sheet

| You want | Call |
| --- | --- |
| Plan independent connections | `gf.plan.manhattan(pairs, bend=10)` |
| Plan lanes together | `gf.plan.bundle(pairs, bend=10, separation=5)` |
| Measure a 90° bend cell | `gf.materialize.measure_bend(cell)` |
| A loop or grid search | `gf.plan.loopback(pairs, bend=10, ...)`, `gf.plan.astar(pairs, blocked_grid=..., bend=10)` |
| A named shape | `gf.plan.straight`, `L`, `U`, `J`, `C`, `Z`, `V`, `manhattan_shape` |
| Waypoints or a complete polyline | `gf.plan.spine(pairs, waypoints=...)` or `gf.Spine(points, a, b)` |
| A circular all-angle path | `gf.plan.dubins(pairs, radius=...)` |
| Place a planned batch | `routes = mat(c, spines)` |
| Custom geometry | `@gf.materializer(...)` with `gf.materialize.*` passes |
| Inspect leftovers in place | `mat.place(c, spines)` |

See [Routing passes and Legacy · gdsfactory9 routers](routing-materializers-vs-route-bundle.md) for mixed profiles, crossings and one-call compatibility examples.
