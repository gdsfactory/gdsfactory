# Planners and materializers

1. **Plan** ordered pairs of ports with `gf.plan`. Each pair gets a `gf.Spine` (a polyline plus its ports) or a `gf.ErrorSpine` explaining a failed search.
2. **Materialize** the batch with `gf.route(c, results, mat)`. The materializer gets all the paths together, so it can place cells or draw polygons across routes.

We'll inspect spines before placement, declare planning properties with `@gf.materializer`, retry failed pairs and fit two unequal-arm bends exactly.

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

## 1. Plan without placing

Pass a list even for a single connection. Results keep the same order, endpoints and travel direction. Here we compare ways to reach the same port. Only the Manhattan searches below use the 10 µm bend allowance; `spine` and `L` describe geometry without checking bend fit.

```gdsf
pairs = [(port("a", 0, 0, 0), port("b", 100, 50, 270))]
allowance = {"bend": RADIUS}
plans = {
    "spine": gf.plan.spine(pairs),
    "spine with waypoints": gf.plan.spine(pairs, waypoints=[(30, 0), (30, 50)]),
    "manhattan": gf.plan.manhattan(pairs, properties=allowance),
    "L": gf.plan.L(pairs),
    "manhattan_shape": gf.plan.manhattan_shape(pairs, properties=allowance),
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

## 2. Built-in materializers

`gf.route(component, spines, materializer)` has two built-in options:

* `materializer=None` uses **`gdsf.builtin.polygons`**: it sweeps the spine's
  profile along the polyline as a polygon, so corners are sharp and no cells
  are placed.
* The serializable config for **`gdsf.builtin.bends_and_straights`** places
  quarter-turn bends and straights along a Manhattan spine. The Legacy · gdsfactory9 `route_single` router uses this built-in.

```gdsf
p1, p2 = port("p1", 0, 0, 0), port("p2", 100, 50, 270)
(spine,) = gf.plan.L([(p1, p2)])
assert isinstance(spine, gf.Spine)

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
face under a scratch component, so a failed route leaves the destination unchanged.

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

## 4. Declare what the planner should reserve

The body receives `(c, spines, **config)` and returns unplaced work. Each configuration parameter needs a default. The **decorator** specifies which facts to publish: neither parameter names nor child passes automatically supply properties. Only `gf.expr(...)` evaluates an expression; plain strings are literals.

| Call on a declaration or configured `mat` | Result |
| --- | --- |
| `mat.properties` | Concrete metadata without running placement |
| `mat.configure(**config)` | A new configured materializer, like binding arguments with `functools.partial` |
| `mat(c, results)` or `mat.place_all(c, results)` | Checked placement; returns `c` |
| `mat.place(c, results)` | In-place partial placement; returns leftovers |

```gdsf
@gf.materializer(domain="optical", bend=gf.expr("radius"), spacing=gf.expr("pitch"))
def smooth_waveguide(
    c: "gf.Component",
    spines: "list[gf.Spine]",
    radius: "float" = 10.0,
    gap: "float" = 2.5,
    pitch: "float" = gf.expr("gap + 0.5"),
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


configured = smooth_waveguide.configure(radius=5.0).configure(gap=4.5)
pinned = configured.configure(pitch=5.0).configure(gap=7.5)
assert configured.properties["spacing"] == pinned.properties["spacing"] == 5.0
assert configured.configure(gap=7.5).properties["spacing"] == 8.0
print("defaults:", smooth_waveguide.properties)
print("configured:", configured.properties)
```

`pitch` follows `gap + 0.5` until explicitly supplied. Even setting it to the current default pins it. Later `.configure` calls preserve explicit arguments; a call-time override only lasts for that call.

Plan and place with the **same** configuration. Here the banks can be re-paired, so we explicitly call `sort_ports`. Omit it for fixed connectivity. `spacing` and the planner option `separation` both set minimum center pitch in µm. The planner also allows for `width`, defaulting to the widest port involved.

```gdsf
left = [port(f"L{i}", 0, y, 0) for i, y in enumerate([0, 20, 40])]
right = [port(f"R{i}", 160, y + 30, 180) for i, y in enumerate([0, 20, 40])]
ordered = gf.plan.sort_ports(list(zip(reversed(left), right, strict=True)))
bundle = gf.plan.bundle(ordered, properties=configured.properties)
c_bundle = gf.Component("plan_bundle")
gf.route(c_bundle, bundle, configured)
print("lanes:", len(bundle), "cells:", len(list(c_bundle.insts)))
c_bundle.plot()
```

## 5. Retry failed pairs, not the whole batch

Try straight lines first. Invalid settings raise immediately, but a failed search can be retried. The second pair is offset: `gf.ErrorSpine` carries its ports and a message, not invented points. A checked call reports the failing indices before placing **anything**. The partial call below uses a separate preview so we don't place the first success twice.

```gdsf
pairs = [
    (port("a", 0, 0, 0), port("b", 100, 0, 180)),
    (port("c", 0, 30, 0), port("d", 100, 60, 180)),
]
attempt = gf.plan.straight(pairs, properties=configured.properties)
first, failed = attempt
assert isinstance(first, gf.Spine) and isinstance(failed, gf.ErrorSpine)
preview = gf.Component("preview")
remaining = configured.place(preview, attempt)
assert len(remaining) == 1 and remaining[0] is failed
assert len(list(preview.insts)) == 1

retry = gf.Component("retry")
try:
    configured(retry, attempt)
except UnplacedError as error:
    print(error)
assert not list(retry.insts)

for i, result in enumerate(attempt):
    if isinstance(result, gf.ErrorSpine):
        (attempt[i],) = gf.plan.manhattan(
            [(result.start, result.end)], properties=configured.properties
        )
assert attempt[0] is first
gf.route(retry, attempt, configured)
retry.plot()
```

## 6. A 10/13 µm bend in a 23 µm jog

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


print(lead_out.properties)
pair = [(port("in", 20, 0, 0), port("out", 120, 23, 180))]
(path,) = gf.plan.manhattan(pair, properties=lead_out.properties)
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

## 7. All-angle materializer and `gf.plan.dubins`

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
circular = all_angle_waveguide.configure(radius=RADIUS)
(dubins,) = gf.plan.dubins([(d1, d2)], properties=circular.properties)
assert isinstance(dubins, gf.Spine)
print("dubins corners:", dubins.points.round(2).tolist())
c_dubins = gf.Component("dubins")
gf.route(c_dubins, dubins, circular)
print("cells:", [inst.cell.function_name for inst in c_dubins.insts])
plot_spines(dubins, c_dubins)
```

Dubins needs a curvature radius, not a quarter-turn footprint. Declare `bend_model` as above or pass `radius=` explicitly. Use matching circular bends: the spine stores corners, not arcs.

## 8. Cheat sheet

| You want | Call |
| --- | --- |
| Plan independent connections | `gf.plan.manhattan(pairs, properties=mat.properties)` |
| Plan lanes together | `gf.plan.bundle(pairs, properties=mat.properties, separation=5)` |
| A loop or grid search | `gf.plan.loopback(pairs, ...)`, `gf.plan.astar(pairs, blocked_grid=..., ...)` |
| A named shape | `gf.plan.straight`, `L`, `U`, `J`, `C`, `Z`, `V`, `manhattan_shape` |
| Waypoints or a complete polyline | `gf.plan.spine(pairs, waypoints=...)` or `gf.Spine(points, a, b)` |
| A circular all-angle path | `gf.plan.dubins(pairs, radius=...)` |
| A sharp polygon sweep | `gf.route(c, results)` |
| Custom geometry | `chain(*passes)` or `@gf.materializer(...)` |
| Partial vs checked placement | `mat.place(c, results)` vs `gf.route(c, results, mat)` |

See [Routing passes and Legacy · gdsfactory9 routers](routing-materializers-vs-route-bundle.md) for mixed profiles, crossings and one-call compatibility examples.
