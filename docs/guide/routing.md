# Routing: plan a path, then place it

Suppose two waveguides are already on your chip. You want to connect their
ports without moving either one. There are two decisions to make: **where
should the route go**, and **what should we build along it**?

```python
spines = gf.plan.manhattan(pairs, bend=10)
routes = mat(c, spines)
```

The **planner** answers the first question using pure geometry — it needs no
destination component and no materializer. A **materializer** like `mat` is a
function that answers the second. Your PDK can supply that function. We'll
make a small one here so you can run every example without a separate PDK.
Run the blocks in order. Coordinates and lengths are in µm.

## Connect two waveguides

Start with two straight waveguides. Pick the output of the first and the
input of the second. The order matters: we travel **from `a` to `b`**.

```gdsf
import gdsfactory as gf

c = gf.Component("two_waveguides")
left = c << gf.components.straight(length=20)
right = c << gf.components.straight(length=20)
right.move((120, 40))
a, b = left.ports["o2"], right.ports["o1"]
pairs = [(a, b)]
c.plot()
```

Now plan. A **spine** is a line through a sequence of points with a port at
each end. Pass `bend=10` to reserve 10 µm on each side of every 90° turn, and
inspect the proposed corners before placing any cells.

```gdsf
spines = gf.plan.manhattan(pairs, bend=10)
path = spines[0]
assert isinstance(path, gf.Spine)
assert path.start is a and path.end is b
print(path.points.tolist())
print(f"Spine length: {path.length:g} µm")
assert len(list(c.insts)) == 2  # Still just the two original cells.
```

The points include the port centers. The corners are where the straight
legs would meet **before** rounding. `path.length` is the sharp polyline
length, not the physical length through the bends.

Next, declare a materializer for our strip waveguide using the passes in
`gf.materialize`. Declaring the function below does not draw anything;
`bend=10` also advertises the recipe's default corner allowance when you want
to pass `properties=waveguide.properties` later.

```gdsf
@gf.materializer(domain="optical", bend=10)
def waveguide(c, spines):
    gf.materialize.bends_and_straights(c, spines, radius=10)
```

Call the materializer on the planned spines. It places the route into `c` and
returns one `gf.Route` per spine, with its placed `.instances`, `.n_bend90`
and `.physical_length` in µm. This is a **checked** call: if a connection
failed to plan or some of the work is left over, it raises `gf.UnplacedError`
instead of committing a partial route.

```gdsf
routes = waveguide(c, spines)
print(
    f"Placed {len(routes[0].instances)} cells, "
    f"{routes[0].n_bend90} bends, "
    f"physical length {routes[0].physical_length:.2f} µm"
)
c.plot()
```

That's the usual workflow. In a design that already imports `waveguide`, you
can plan directly with explicit geometry (`bend=10`) or sync defaults from
the recipe (`properties=waveguide.properties`), then call `waveguide(c, spines)`.
Use the original ports, not just their coordinates: they carry the
cross-sections and identify what the route connects.

## Choose a path yourself

Suppose the middle leg must be at x = 80 µm. Keep the same materializer and
replace the planner with a spine. Here we're drawing an **alternative** in a
new component, so we use its own instances and ports.

```gdsf
manual = gf.Component("chosen_corners")
source = manual << gf.components.straight(length=20)
target = manual << gf.components.straight(length=20)
target.move((120, 40))
p, q = source.ports["o2"], target.ports["o1"]
chosen = gf.Spine([p.center, (80, 0), (80, 40), q.center], p, q)
waveguide(manual, [chosen])
manual.plot()
```

The materializer doesn't move your corners to make a cell fit. To supply
only *interior* waypoints and let a planner connect the ends, use
[`gf.plan.spine`](routing-planners.md) instead.

## Plan a batch, then place it

A list of pairs works the same way for one connection or twenty. Here we
use free ports to show three lanes without drawing the devices. Each pair
is a connection we actually want. `gf.plan.bundle` plans the lanes together;
`gf.plan.manhattan` would plan each pair independently.

```gdsf
xs = a.cross_section
lanes = [
    (
        gf.Port(center=(0, y), orientation=0, cross_section=xs),
        gf.Port(center=(150, y + 60), orientation=180, cross_section=xs),
    )
    for y in (0, 12, 24)
]
bundle = gf.plan.bundle(lanes, bend=10, separation=5)
bank = gf.Component("three_lanes")
waveguide(bank, bundle)
bank.plot()
```

`separation=5` requests at least 5 µm **center to center**, not a gap
between edges. Results keep their input order and direction, even for
repeated ports. Only use `gf.plan.sort_ports(lanes)` if the connections are
interchangeable: it returns **new pairs** by sorting the two banks
independently.

Give all the paths to the materializer together. A pass that places a
crossing between two routes needs to see both at the same time.

## Retry only failed connections

What if you try a planner that can draw only straight lines? One pair below
lines up; the other doesn't. Every input still has a result. An unsuccessful
search gives a `gf.ErrorSpine` with the original ports and a message, **no
points**. It doesn't discard the successful plan.

```gdsf
straight_end = gf.Port(center=(150, 0), orientation=180, cross_section=xs)
connections = [(lanes[0][0], straight_end), lanes[2]]
attempt = gf.plan.straight(connections)
assert isinstance(attempt[0], gf.Spine)
assert isinstance(attempt[1], gf.ErrorSpine)
print(attempt[1].message)
```

We haven't drawn either route. Replace only the failed slot with a new
plan, then place the complete list **once**.

```gdsf
for i, result in enumerate(attempt):
    if isinstance(result, gf.ErrorSpine):
        (attempt[i],) = gf.plan.manhattan([(result.start, result.end)], bend=10)

retry = gf.Component("retry")
waveguide(retry, attempt)
retry.plot()
```

A joint planner can fail for a group of lanes at once. If their spacing
matters, replan that group together rather than retrying each independently.
Invalid settings and programming errors raise directly. If you *want* to
place what fits and keep the leftovers, learn about
[partial placement](routing-materializers.md#partial-placement).

## Where to go next

- [Choose a planner](routing-planners.md) — bundles, corridors, obstacles, loops, waypoints, all-angle paths and every planner option.
- [Write a materializer](routing-materializers.md) — declare properties, measure bend cells, combine passes and diagnose an incomplete route.
- [Route metal](routing-electrical.md) — sweep a profile, change trace width and plan several wires together.
- [Fiber arrays and edge couplers](routing-fanout.md) — wrap devices with `add_edge_couplers` and `add_fiber_array_group`.
- [Run the notebook](../notebooks/planners-and-materializers.md) — experiment with the same paths and different cells.

Maintaining an existing `gf.routing.route_*` design? The supported
[legacy routers](routing-legacy.md) and [electrical fanout helpers](routing-electrical-legacy.md)
have their own examples and return types.
