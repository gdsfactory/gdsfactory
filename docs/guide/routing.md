# Routing

Optical ports are directional: a waveguide meeting another at a sharp angle
would reflect light back down the line. Routing therefore joins ports with a
sequence of bends and straights rather than a straight segment, and the router
does the geometry for you.

Use `gf.routing.route_single` for one pair of optical ports and
`gf.routing.route_bundle` for several pairs. Both routers plan a **backbone**
(a polyline) for each pair. By default, they place bends at the corners and
straights along the remaining segments.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.

## Planning a spine without placing geometry

A **planner** computes a `gf.Spine` without adding anything to a component.
For example, use `gf.routing.plan.plan_L` to join two orthogonal ports with one
corner:

```gdsf
import gdsfactory as gf

xs = gf.get_cross_section("strip")
p1 = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
p2 = gf.Port(center=(100, 50), orientation=270, cross_section=xs)
spine = gf.routing.plan.plan_L(p1, p2)
print(spine.points)
```

The corner is at (100, 0) µm. `gf.routing.plan` wraps the legacy helpers and
returns `Spine`s, so the result goes directly into
`gf.route(c, spine, materializer)` to build geometry in component `c`.

| Planner in `gf.routing.plan` | Wraps |
| --- | --- |
| `plan_spine` | `route_spine` (automatic, or with `waypoints=`) |
| `plan_manhattan`, `plan_loopback` | `route_manhattan`, `route_loopback` |
| `plan_straight`, `plan_L`, `plan_U`, `plan_J`, `plan_C`, `plan_Z`, `plan_V`, `plan_manhattan_shape` | the matching `path_*` helper |
| `plan_astar` | `route_astar_waypoints` plus connection to the ports |
| `plan_dubins` | `dubins_path`, with each arc as tangent-line corners for all-angle bends |
| `plan_bundle` | `route_bundle`'s planner (one `Spine` per route) |

The legacy helpers remain available where they are: point-array planners
return points in µm, the `path_*` helpers return a `Path` with `.points`, and
`dubins_path` returns turn and straight segment instructions. Materialize a
Dubins spine with all-angle bends at the same radius, since the arc radius is
not stored on the `Spine`.

The [Planners and materializers](../notebooks/planners-and-materializers.md)
notebook walks through these planners, the built-in polygon and
bends-and-straights materializers, custom pass chains, and `@gf.materializer`.

## Connecting two ports

Pass `route_single` the component to route into, the two ports and a
cross-section. Here we set the bend radius to 10 µm.

```gdsf
import gdsfactory as gf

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

## Bundles between port groups

`route_bundle` routes a group of ports to another group, spacing the routes so
they do not collide — a river, bus or bundle router. All destination ports must
share one orientation. Pass the cross-section to the ports **and** to the router
so they carry the same complete profile.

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

The same router handles vertical bundles; `separation` sets the pitch between
parallel routes and `end_straight_length` a straight run into each destination
port.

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

## Waypoints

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

## Electrical routes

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

## S-bends, all-angle and Dubins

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

## Wrapping up a device

`add_fiber_array` runs a bundle out to the edge of a die and places grating
couplers, so a device is testable as soon as it is built.

```gdsf
c = gf.routing.add_fiber_array(gf.components.straight(length=100))
c.plot()
```

To measure a set of test structures with one alignment, give the whole group
one array with `add_fiber_array_group`. The gratings follow the order of the
components, and port `o1` of the first component becomes `0_o1`.

```gdsf
spirals = [gf.components.spiral(length=length) for length in (50, 100, 150)]
c = gf.routing.add_fiber_array_group(spirals)
c.plot()
```

Long components stack better than they line up:

```gdsf
straights = [gf.components.straight(length=length) for length in (300, 400, 500)]
c = gf.routing.add_fiber_array_group(straights, arrangement="column")
c.plot()
```

## Next

- [Component basics](geometry.md) — ports, connections and references, the
  anchors every route joins.
- [Paths and cross-sections](paths.md) — the profile a route sweeps along its
  backbone.
- [The migration guide](../migration/index.md) — how every gdsfactory9 routing
  name maps to gdsfactory10's, and what is deliberately different.
