# Routing

Start with **ordered pairs of ports**. Use `gf.plan.manhattan` for independent
connections or `gf.plan.bundle` to plan lanes together. Inspect the results,
then call `gf.route` once to build the whole batch. This separates the path you
want from the bends, straights and transitions that can actually realize it.

The examples run in your browser with gdsfactory10 and share one Python
namespace from top to bottom. Distances are in µm.

## Plan a batch, then place it

A **spine** is a polyline with a start and an end port. Even for a single pair,
a planner takes a sequence of pairs and returns a list in the same order and
travel direction. It does not add geometry to a component.

```gdsf
import gdsfactory as gf

xs = gf.components.straight(length=1).ports["o1"].cross_section
pairs = [
    (
        gf.Port(center=(0, y), orientation=0, cross_section=xs),
        gf.Port(center=(100, y + offset), orientation=180, cross_section=xs),
    )
    for y, offset in [(0, 0), (30, 40)]
]
results = gf.plan.manhattan(pairs, properties={"bend": 10})
for result in results:
    if isinstance(result, gf.Spine):
        print(result.points.tolist(), result.length)
    else:
        print(result.message)
```

The first connection runs straight. The second needs two turns. The number
`10` reserves 10 µm on **each** side of a quarter turn. Without a `bend`
property the planner reserves no bend space. Rather than repeat the number
when placing cells, declare the allowance on the **materializer** itself:

```gdsf
from gdsfactory._materializers import bends_and_straights

@gf.materializer(domain="optical", bend=gf.expr("r"), spacing=gf.expr("pitch"))
def strip_route(
    c: gf.Component, spines: list[gf.Spine], r: float = 10.0, pitch: float = 3.0
) -> None:
    bends_and_straights(c, spines, radius=r)

mat = strip_route.configure(r=10).configure(pitch=5)
print(strip_route.properties, mat.properties)
lanes = gf.plan.bundle(pairs, properties=mat.properties)
c = gf.Component("planned_bundle")
gf.route(c, lanes, mat)
c.plot()
```

Reading `.properties` does not run the body. Only declared keys count:
parameters named `width` or `radius` imply nothing. Values can be nested
JSON data; strings are literals and `gf.expr(...)` computes a number from
configuration arguments. A planner ignores keys it doesn't use. An unsupported
shape for an optional allowance triggers a warning and the default; a negative
length is an error.

Like `functools.partial`, `.configure()` remembers explicit arguments. A later
override recomputes omitted expression defaults, but explicitly set values
stay pinned until overridden. Call-time overrides affect only that call.
Plan and place with the **same configured materializer**. Both the declaration
and the configured object support `mat(c, lanes)` and `mat.place_all(c, lanes)`
for checked placement. `gf.route` also accepts plain passes and serializable
configs. Without a materializer it sweeps polygons with sharp corners.

`gf.plan.bundle` treats `spacing` and its `separation=` option as minimum
**center pitches** (3 µm if neither is given). The run `width` also sets a
floor; it defaults to the widest involved port. Only call
`pairs = gf.plan.sort_ports(pairs)` if the connections are interchangeable:
it returns new pairs by sorting the two banks independently.

## Retry only failed connections

Try straight lines first. The second pair cannot connect that way, so its
slot holds a frozen `gf.ErrorSpine(start, end, message)` with **no points**.
Keep the first result and replan just the second:

```gdsf
from gdsfactory._materializers import UnplacedError

attempt = gf.plan.straight(pairs, properties=mat.properties)
c = gf.Component("retry")
try:
    gf.route(c, attempt, mat)
except UnplacedError as error:
    print(error)
    assert not list(c.insts)

for i, result in enumerate(attempt):
    if isinstance(result, gf.ErrorSpine):
        (attempt[i],) = gf.plan.manhattan(
            [(result.start, result.end)], properties=mat.properties
        )
gf.route(c, attempt, mat)
c.plot()
```

A failed search is not proof that no path exists. In a joint search a whole
group can fail, with a message at each affected index. Invalid settings and
programming errors still raise. Checked placement reports unresolved pairs
before running the body and commits no new geometry or links if placement
fails. For **partial** work, `mat.place(c, results)` processes valid spines
together in place and returns leftovers plus unchanged errors. Don't place
those successful routes a second time when retrying.

## What fits at a turn?

A 90° cell with a 10 µm entry and a 3 µm extra lead on its exit occupies
`[10, 13]`, measured from the tangent intersection in travel order. The first
leg pays the entry and the last leg pays the exit, in addition to any clear
straight lengths. Between turns the first exit and the next entry add up:
**13 + 10 = 23 µm**, not twice the larger arm.

```gdsf
start = pairs[0][0]
end = gf.Port(center=(100, 23), orientation=180, cross_section=xs)
for bend in ([10, 13], 13):
    (path,) = gf.plan.manhattan([(start, end)], properties={"bend": bend})
    if isinstance(path, gf.Spine):
        print(bend, len(path.points) - 2, "turns; spine length", path.length)
```

The directed allowance gives two turns and a 123 µm spine. The bend ports
meet directly; no zero-length straight is needed. The scalar reserve needs
26 µm between turns and takes a detour. Joint bundle search still uses the
larger arm conservatively. Neither allowance describes curvature or guarantees
placement. For authored spines the actual cell ports determine fit.

Each endpoint owns its **own cross-section**. A 0.5 µm start and a 2 µm end
need a transition, not just a larger `width` allowance. A materializer can
place bends, fit a taper on the remaining run and fill uniform spans with
straights. It can even widen the middle and narrow it again. See
[Planners and materializers](../notebooks/planners-and-materializers.md) for
the 10/13 cell and [Routing passes](../notebooks/routing-materializers-vs-route-bundle.md)
for mixed profiles and crossings.

## Choosing a planner

| `gf.plan` function | Use it for |
| --- | --- |
| `manhattan`, `loopback` | Independent right-angle paths or a loop between parallel ports |
| `bundle` | Joint lanes; `bboxes` extend banks, not general obstacle avoidance |
| `astar` | Independent searches on a boolean `blocked_grid`; inflate obstacles for clearance |
| `spine` | Endpoint connections with optional `waypoints=`, without automatic bend allowances |
| `straight`, `L`, `U`, `J`, `C`, `Z`, `V`, `manhattan_shape` | Named shapes or automatic sharp Manhattan geometry |
| `dubins` | Tangent-line corners for circular all-angle bends; specify `radius=` or a circular `bend_model` |

For a complete polyline, construct `gf.Spine(points, start, end)` directly.
Lower-level helpers such as `gf.route_spine` and `gf.routing.route_manhattan`
return points, not batches. The earlier `gf.routing.plan.plan_*` wrappers
remain available.

## Legacy · gdsfactory9

The following convenience routers remain supported. They plan and place in
one call, preserving their individual arguments and return types. For the
single and bundle examples, compare [planning a batch](#plan-a-batch-then-place-it)
above. Specialized routers such as the all-angle bundle have their own algorithms.

### Connecting two ports

Pass `route_single` the component to route into, the two ports and a
cross-section. Here we set the bend radius to 10 µm.

```gdsf
c = gf.Component("two_ports")
a = c << gf.components.straight(length=10)
b = c << gf.components.straight(length=10)
b.move((60, 40))

route = gf.routing.route_single(
    c, a.ports["o2"], b.ports["o1"], cross_section="strip", radius=10
)
c.plot()
```

The returned `Route` stores the backbone vertices in `route.points` and the
placed bends and straights in `route.instances`. `route.length` measures the
backbone in microns (µm). Where the waveguide curves, the backbone turns
at a right angle. Its three segments add up to 10 + 40 + 40 = 90 µm.

```gdsf
print(f"backbone: {route.length:g} µm")
print(f"vertices (µm): {route.points.tolist()}")
print(f"90 degree bends: {route.n_bend90}")
print(f"elements placed: {len(route.instances)}")
print(f"layer: {route.layer}, route width: {route.width} µm")
```

### Bundles between port groups

`route_bundle` connects two groups of ports. All destination ports must share
one orientation in this example. Pass the cross-section to the ports **and**
to the router so they carry the same complete profile.

```gdsf
xs = gf.get_cross_section("strip", layer=(1, 0))

ys_right = [0, 10, 20, 40, 50, 80]
right_ports = [
    gf.Port(f"R_{i}", center=(0, y), orientation=180, cross_section=xs)
    for i, y in enumerate(ys_right)
]
left_ports = [
    gf.Port(f"L_{i}", center=(-200, (i - 3) * 127.0), orientation=0, cross_section=xs)
    for i in range(6)
]
# The order can be scrambled; sort_ports matches them by position.
left_ports.reverse()

c = gf.Component("river")
routes = gf.routing.route_bundle(
    c,
    left_ports,
    right_ports,
    start_straight_length=50,
    sort_ports=True,
    cross_section="strip",
)
c.add_ports(left_ports)
c.add_ports(right_ports)
c.plot()
```

The same router handles vertical bundles. Here `separation` sets the
edge-to-edge gap between parallel routes and `end_straight_length` sets the
straight run into each destination port.

```gdsf
top_ports = [
    gf.Port(f"top_{i}", center=(x, 0), orientation=270, cross_section=xs)
    for i, x in enumerate([0, 10, 20, 40, 50, 80])
]
bot_ports = [
    gf.Port(f"bot_{i}", center=((i - 3) * 127.0, -300), orientation=90, cross_section=xs)
    for i in range(6)
]

c = gf.Component("vertical")
gf.routing.route_bundle(
    c, top_ports, bot_ports, separation=5.0, end_straight_length=100, cross_section="strip"
)
c.plot()
```

A bundle can also turn a corner. Route each pair of groups into the same
component; `sort_ports` keeps the two bundles aligned.

```gdsf
c = gf.Component("corner")
to_top = [
    gf.Port(f"L_{i}", center=(-100, i * 10), orientation=0, cross_section=xs)
    for i in range(4)
]
from_top = [
    gf.Port(f"T_{i}", center=(i * 10, 0), orientation=90, cross_section=xs)
    for i in range(4)
]
gf.routing.route_bundle(c, to_top, from_top, radius=5, sort_ports=True, cross_section="strip")
c.plot()
```

Finally, a bundle between the ports of two placed components — here two
`mmi2x2` splitters, with the routes crossing over each other.

```gdsf
c = gf.Component("mmi_pair")
c1 = c << gf.components.mmi2x2()
c2 = c << gf.components.mmi2x2()
c2.move((100, 50))

gf.routing.route_bundle(
    c,
    [c1.ports["o4"], c1.ports["o3"]],
    [c2.ports["o1"], c2.ports["o2"]],
    radius=5,
    cross_section="strip",
)
c.plot()
```

### Waypoints

Sometimes the default backbone is not the path you want. `route_single` takes
`waypoints`: the polyline itself, from the start port to the end port. The
materializer drops collinear intermediate points and turns at the rest.

```gdsf
c = gf.Component("waypoints")
a = c << gf.components.straight(length=10)
b = c << gf.components.straight(length=10)
b.move((60, 40))
p1 = a.ports["o2"]
p2 = b.ports["o1"]

gf.routing.route_single(
    c,
    p1,
    p2,
    cross_section="strip",
    radius=10,
    waypoints=[p1.center, (30, p1.center[1]), (30, p2.center[1]), p2.center],
)
c.plot()
```

`route_bundle_from_waypoints` is the same corridor applied to a bundle. It is the
strategy a `.pic.yml` route names when its routes carry `waypoints`. With more
than one route, each one runs in its own lane alongside the corridor, kept
`separation` apart.

```gdsf
c = gf.Component("bundle_waypoints")
a = c << gf.components.straight(length=10)
b = c << gf.components.straight(length=10)
b.move((60, 40))

gf.routing.route_bundle_from_waypoints(
    c,
    [a.ports["o2"]],
    [b.ports["o1"]],
    waypoints=[(10, 0), (30, 0), (30, 40), (60, 40)],
    cross_section="strip",
    radius=10,
)
c.plot()
```

### Electrical routes

For [electrical routing](routing-electrical.md), `route_bundle_electrical`
draws each trace as a single metal polygon. Here it joins two pads on `metal3`.

```gdsf
c = gf.Component("metal")
p1 = c << gf.components.pad()
p2 = c << gf.components.pad()
p2.move((200, 100))

gf.routing.route_bundle_electrical(
    c, [p1.ports["e3"]], [p2.ports["e1"]], cross_section=gf.cross_section.metal3
)
c.plot()
```

### S-bends, all-angle and Dubins

When a Manhattan route has no room to turn in 90 degrees, `route_bundle_sbend`
joins each pair of ports with an S-bend instead. It sorts both port lists across
the ports, so the S-bends pair in order and never cross, whatever order the
ports are given in.

```gdsf
c = gf.Component("sbend")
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

`route_bundle_all_angle` routes between ports that are not on the Manhattan grid,
using all-angle straights and bends. The routes share a trunk, kept `separation`
apart edge to edge, and each one reaches its port along the port's axis.

```gdsf
c = gf.Component("all_angle")
rows = 3
w1 = c << gf.components.array(gf.components.straight, rows=rows, columns=1, row_pitch=10)
w2 = c << gf.components.array(gf.components.straight, rows=rows, columns=1, row_pitch=10)
w2.rotate(-30)
w2.movex(140)
w2.movey(-10)

p1 = list(w1.ports.filter(orientation=0))
p2 = list(w2.ports.filter(orientation=150))
p1.reverse()
p2.reverse()

gf.routing.route_bundle_all_angle(c, p1, p2, separation=3)
c.plot()
```

`route_dubins` finds the shortest single route with minimal bending between two
ports, which is useful when the destination is rotated off-axis.

```gdsf
c = gf.Component("dubins")
wg1 = c << gf.components.straight(length=100, width=3.2)
wg2 = c << gf.components.straight(length=100, width=3.2)
wg2.move((300, 50))
wg2.rotate(45)

gf.routing.route_dubins(
    c,
    port1=wg1.ports["o2"],
    port2=wg2.ports["o1"],
    cross_section=gf.cross_section.strip(width=3.2),
    radius=100,
)
c.plot()
```

### Wrapping up a device

`add_fiber_array` runs a bundle out to the edge of a die and places grating
couplers, so a device is testable as soon as it is built.

```gdsf
c = gf.routing.add_fiber_array(gf.components.straight(length=100))
c.plot()
```

## Next

- [Component basics](geometry.md) — ports, connections and references, the
  anchors every route joins.
- [Paths and cross-sections](paths.md) — the profile a route sweeps along its
  backbone.
- [The migration guide](../migration/index.md) — how every gdsfactory9 routing
  name maps to gdsfactory10's, and what is deliberately different.
