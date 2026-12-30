# Routing planners: `gf.plan`

A planner answers **where should the route go?** Planning is pure geometry:
give `gf.plan.*` ordered port pairs and explicit geometric bounds (`bend`,
`separation`, `width`, `radius`), inspect the spines, and then pass them to
any materializer **`mat(c, spines)`** to build them. Planning needs no
destination component and no materializer.

See [Routing](routing.md) for the introduction and
[Routing materializers](routing-materializers.md) for choosing cells and
writing placement passes. The examples here run in order, sharing one Python
namespace. Coordinates and lengths are in **µm**, orientations in **degrees**.

## Plan, inspect, place

Here two waveguides run left to right. One goes straight; the other needs
room for two 10 µm bends. Plan first without importing or declaring any
materializer, then place with one once you're happy with the paths.

```gdsf
import gdsfactory as gf

xs = gf.components.straight(length=1).ports["o1"].cross_section


def port(x, y, angle):
    return gf.Port(center=(x, y), orientation=angle, cross_section=xs)


pairs = [
    (port(0, 0, 0), port(100, 0, 180)),
    (port(0, 30, 0), port(100, 70, 180)),
]
spines = gf.plan.manhattan(pairs, bend=10)
for i, result in enumerate(spines):
    if isinstance(result, gf.Spine):
        print(i, result.points.tolist(), result.length, "µm")
    else:
        print(i, result.message)


@gf.materializer(domain="optical", bend=10, spacing=5)
def mat(c: gf.Component, spines: list[gf.Spine]) -> None:
    gf.materialize.bends_and_straights(c, spines, radius=10)


c = gf.Component("planned_waveguides")
routes = mat(c, spines)
print("physical lengths:", [round(r.physical_length, 2) for r in routes])
c.plot()
```

The sharp spine lengths are **100 and 140 µm**, while `r.physical_length`
reports the shorter physical path through the placed Euler bends. The first
and last vertices are the port centers. For a physical connection, leave the
start along its outward heading and arrive **against** the end's outward
heading. Both routes above travel east at both ends: the start points east
(0°), the destination west (180°).

## Choose a planner

| What you know | Use | What it decides |
| --- | --- | --- |
| Each pair has its own space | [`manhattan`](#manhattan-independent-right-angle-routes) | Right-angle turns, clear leads and optional S-bend steps |
| Routes need parallel lanes or a shared corridor | [`bundle`](#bundle-joint-lanes) | Lanes, pitch and optional waypoint corridor |
| A region must stay clear | [`astar`](#route-around-blocked-cells) | A grid path per pair through open cells |
| Ports point the same way and need a return loop | [`loopback`](#loopback-return-behind-a-bank) | Inside or outside returns and a connecting run |
| You know the corridor for one pair | [`spine`](#spine-supply-interior-waypoints) | How to join the endpoints to your waypoints |
| You know the shape or want a quick sketch | [Named shapes and `manhattan_shape`](#named-shapes-and-automatic-sketches) | Vertices from axes and leg lengths |
| Ports are rotated and the bend is circular | [`dubins`](#dubins-circular-bends-at-arbitrary-angles) | Tangents to the shortest circular-arc and straight path |

Only `bundle` plans lanes together. A batch of independent searches does
**not** keep one result out of another's way. No planner reads existing
geometry from `c` or checks your process design rules.

## Ordered pairs and results

All solver signatures below are in `gf.plan`. After `pairs`, arguments are
keyword-only. The common input and output are:

- `pairs`: a sequence of `(start, end)` **ports**, not two port banks, pin
  names or coordinate tuples. Use `[(a, b)]` for one connection, or
  `list(zip(starts, ends, strict=True))` for two equally sized banks. Instance
  ports such as `ref.ports["o2"]` work just like the free ports above.
- Direct geometric kwargs (`bend`, `separation`, `width`, `radius`,
  `sbend_max_offset`): every planner works standalone without a materializer.
  Explicit kwargs always take precedence over `properties`.
- `properties=None`: an optional mapping of planning defaults, typically
  `mat.properties` when you want to stay in sync with a PDK materializer.
  Reading `mat.properties` never runs placement. The solver ignores unrelated
  keys; it never infers a bend allowance from a factory name or a port's
  cross-section.
- Return value: `list[gf.Spine | gf.ErrorSpine]`, one result **at the same
  index** and in the same travel direction as each input pair. Both kinds
  keep the original `.start` and `.end` port objects. A valid empty batch
  returns `[]`. For one result, unpack with `(result,) = ...`.

A `gf.Spine` owns a read-only floating-point `.points` array of shape
`(N, 2)`, one `(x, y)` per row. `.length` sums the segment lengths. The
profiles belong to the endpoints: `.uniform` compares `start.cross_section`
with `end.cross_section`. Different profiles may need a taper. Reserving a
wider lane doesn't build one.

A frozen `gf.ErrorSpine(start, end, message)` has **no points**. It means
this search failed, not that no route exists. Bad input (for example a
malformed pair, a negative bend allowance or a wrongly shaped grid) and
unexpected exceptions still raise. Don't catch every exception as a missed
connection.

### Retry only failed slots

Use a cheap, restrictive planner first. Here only index 1 needs the more
flexible search. Keep the indices so successes don't move and retries don't
change the wiring.

```gdsf
attempt = gf.plan.straight(pairs)
failed = [i for i, r in enumerate(attempt) if isinstance(r, gf.ErrorSpine)]
assert failed == [1]
for i in failed:
    print(i, attempt[i].message)

retry_pairs = [(attempt[i].start, attempt[i].end) for i in failed]
retries = gf.plan.manhattan(retry_pairs, bend=10)
for i, replacement in zip(failed, retries, strict=True):
    attempt[i] = replacement

assert all(isinstance(r, gf.Spine) for r in attempt)
retry_cell = gf.Component("retried_waveguides")
routes = mat(retry_cell, attempt)
print([round(r.physical_length, 2) for r in routes])
```

`mat(c, results)` is checked placement, like `mat.place_all(c, results)`.
It reports unresolved indices and messages in `gf.UnplacedError` before
running the body, and returns `list[gf.Route]` on success. A failed checked
placement commits no new geometry or links. For partial placement,
`mat.place(c, results)` runs on the valid spines together **in place**,
returning leftovers followed by unchanged errors. That list is not
index-aligned with the input. Retry only outstanding work; don't place the
successful routes again.

For a failed **bundle**, consider replanning the whole affected group. A
retry on a subset knows nothing about the lanes you kept.

## Manhattan: independent right-angle routes

```text
manhattan(pairs, *, bend=None, start_straight=0.0, end_straight=0.0,
          invert=False, sbend_max_offset=None, properties=None)
```

Use this for cardinal ports (0°, 90°, 180°, 270°). `start_straight` and
`end_straight` are minimum **clear** lengths in addition to bend space.
`invert=True` searches from the destination, which can move the turns. It
doesn't swap the returned ports, lead requirements or travel direction.

### How much room does a bend need?

`bend` (or `properties["bend"]`) describes the **footprint of a 90° turn**
measured from the intersection of the tangents:

- A scalar `r` reserves `(r, r)` on both hands.
- A pair `(entry, exit)` reserves incoming and outgoing distances in travel
  order, for either turn direction.
- A handed pair `((l_in, l_out), (r_in, r_out))` or mapping
  `{"left": [l_in, l_out], "right": [r_in, r_out]}` reserves distinct left
  and right turn footprints.
- Omit `bend` to reserve zero, not a default optical radius.
- For an existing 90° bend cell, call `gf.materialize.measure_bend(cell)` to
  read `(entry, exit)` directly off its ports.

| Leg | Minimum length |
| --- | --- |
| Start to first turn | `start_straight + entry` |
| Between turns | Previous `exit` + next `entry` |
| Last turn to end | `exit + end_straight` |
| Straight through, no turns | `start_straight + end_straight` |

Suppose a bend has a 10 µm entry and a 13 µm exit. Two bends can meet
exactly across a 23 µm offset. Reserving 13 µm on both sides would require
26 µm, so the solver has to go around.

```gdsf
tight = [(port(0, 0, 0), port(100, 23, 180))]
for allowance in ((10, 13), 13):
    (path,) = gf.plan.manhattan(
        tight, bend=allowance, start_straight=4, end_straight=6
    )
    assert isinstance(path, gf.Spine), path
    print(allowance, len(path.points) - 2, "turns", path.points.tolist())
```

### Allowing tight S-bend steps

When opposing parallel ports are offset by less than two bend arms, Manhattan
normally detours around the jog. If your materializer runs
`gf.materialize.place_sbends` before bends, pass `sbend_max_offset` (or
advertise `sbend={"max_offset": ...}` on the materializer) to emit a centered
two-turn Z-step instead:

```gdsf
jog = [(port(0, 0, 0), port(80, 6, 180))]
(detour,) = gf.plan.manhattan(jog, bend=10)
(step,) = gf.plan.manhattan(jog, bend=10, sbend_max_offset=20)
print("detour turns:", len(detour.points) - 2, "step turns:", len(step.points) - 2)
```

The directed search can use the exact arms for simple connections. More
complex detours can use the larger arm conservatively. The final check uses
the ordered arms. `manhattan`, `bundle`, `loopback` and `astar` check
cardinal headings, leg fit, reversals and self-intersections on the layout
grid. They don't measure real bend cells unless you pass
`gf.materialize.measure_bend(cell)`.

**Length rules.** Planner length settings such as arms and clear leads are
finite, nonnegative and rounded to the active [layout grid](grid.md).
`width`, `spacing`, `resolution` and explicit radii must remain positive
after rounding. An incompatible optional property such as
`properties={"bend": "10"}` warns once per batch and falls back to the
default. Invalid direct kwargs or recognized numeric values outside their
range raise instead. A signed side step on `C` is intentional.

## Bundle: joint lanes

```text
bundle(pairs, *, bend=None, separation=None, width=None, start_straight=0.0,
       end_straight=0.0, bboxes=(), waypoints=None, properties=None)
sort_ports(pairs)
```

Use `bundle` when independent elbows would overlap. `start_straight` and
`end_straight` work just like in `manhattan`. The joint search reserves the
largest bend arm on **both** sides of each corner. It keeps your connections,
even if that means the lanes cross.

`gf.plan.sort_ports(pairs)` is a separate helper, **not** a `bundle` flag.
It orders the two banks independently by position and orientation and
returns a new list of port pairs, not spines. This can **change which ports
connect**. Use it only when destinations are interchangeable. In this
example the starts are deliberately reversed:

```gdsf
starts = [port(0, y, 0) for y in (20, 0)]
ends = [port(100, y, 180) for y in (30, 50)]
requested = list(zip(starts, ends, strict=True))
ordered = gf.plan.sort_ports(requested)
print("before", [(a.y, b.y) for a, b in requested])
print("after", [(a.y, b.y) for a, b in ordered])

lanes = gf.plan.bundle(
    ordered,
    bend=10,
    separation=7,
    start_straight=4,
    end_straight=6,
    bboxes=[(-5, -10, 18, 35)],
)
assert all(isinstance(lane, gf.Spine) for lane in lanes)
print("vertical runs at x =", [float(lane.points[1, 0]) for lane in lanes])
bank = gf.Component("planned_lanes")
mat(bank, lanes)
bank.plot()
```

### Guided corridor with `waypoints`

Pass an axis-aligned polyline as `waypoints=` to guide the whole bundle
through a shared corridor of parallel lanes at the requested pitch:

```gdsf
guided_lanes = gf.plan.bundle(
    [(port(0, y, 0), port(180, y, 180)) for y in (0, 15, 30)],
    bend=10,
    separation=5,
    waypoints=[(60, 80), (120, 80)],
)
assert all(isinstance(lane, gf.Spine) for lane in guided_lanes)
corridor_cell = gf.Component("guided_bundle")
mat(corridor_cell, guided_lanes)
corridor_cell.plot()
```

The planner snaps waypoints to the layout grid and keeps the full pitch
between adjacent lanes. If the span from the first lane to the last is an
odd number of grid steps, the bundle center sits half a step to the right
of the snapped corridor, looking in the direction of travel.

### Pitch, width and boxes

- `separation` (nonnegative) and `properties["spacing"]` (positive) are
  **minimum center-to-center pitches**, not edge gaps. The larger applies if
  both are given. The default **3 µm** applies only if both are missing.
- `width` (or `properties["width"]`) is one run width for the batch,
  defaulting to the widest involved port at either end. Pitch cannot be less
  than this width. Here `max(7, 0.5) = 7` µm, so the parallel 0.5 µm runs
  have a 6.5 µm edge gap. For a desired edge gap, request the gap **plus**
  the run width.
- `bboxes` is a sequence of boxes in µm, or `None` for no boxes. Each may be
  a `Bounds`, `(x0, y0, x1, y1)` or `((x0, y0), (x1, y1))`. A box touching
  a bank extends that bank: both turns above occur past `x=18`. With
  `waypoints`, the same rule applies as lanes fan into and out of the
  corridor. A box in the middle of the channel **does not** create a
  keep-out. Use `astar` for that.

Overlapping routes can form a joint group. Its **end ports must share one
heading**. A group failure can put the same message in several slots while
distant lanes succeed. Inspect every result, not just the first.

## Route around blocked cells

```text
astar(pairs, *, blocked_grid, bend=None, resolution=1.0,
      x=None, y=None, start_node=None, end_node=None, properties=None)
```

Give A* a map of where the **centerline** may go. Here a wall blocks the
lower part of a 160 × 100 µm region. The grid already includes the desired
clearance. The shaded rectangle below shows the forbidden cells; it is
added for display **after** planning.

```gdsf
import numpy as np

blocked = np.zeros((80, 50), dtype=bool)
blocked[30:45, :22] = True  # x from 60 to 90, y from 0 to 44 µm
across = [(port(5, 15, 0), port(145, 15, 180))]
detour = gf.plan.astar(across, blocked_grid=blocked, bend=10, resolution=2)
assert isinstance(detour[0], gf.Spine), detour[0]
print(detour[0].points.tolist())
wall = gf.Component("planned_detour")
wall.add_polygon([(60, 0), (90, 0), (90, 44), (60, 44)], layer=(2, 0))
mat(wall, detour)
wall.plot()
```

- `blocked_grid` is required: a nonempty 2D NumPy **boolean** array of
  shape `(nx, ny)`. Index `[i, j]` is **x first**, not image row first.
  `True` blocks a cell. Enlarge obstacles yourself for half the trace width,
  required clearance and the swept bend geometry.
- `resolution` is the positive square-cell size. `x` and `y` are optional
  finite 1D NumPy arrays of **lower edges**, shapes `(nx,)` and `(ny,)`,
  spaced by `resolution`. Each defaults to starting at zero. The center of
  cell `(i, j)` is `(x[i] + resolution/2, y[j] + resolution/2)`.
- `start_node` and `end_node` are optional **in-bounds integer index pairs**
  for a **single** connection, not coordinates in µm. By default the solver
  chooses centers nearest the ports offset outward by the entry and exit
  arms respectively. A blocked seed can move to an open node. Explicit
  nodes don't replace the physical endpoints.

The search takes horizontal and vertical steps, preferring fewer turns on
shortest-path ties. It connects the grid path back to the ports and checks
the resulting legs against the blocked cells and bend allowances. Even a
connected grid can fail if those leads don't fit. Each pair sees the same
map; previous routes do not mark new cells. To move the grid origin and
choose the search nodes yourself:

```gdsf
(local,) = gf.plan.astar(
    [(port(0, 0, 0), port(20, 15, 180))],
    blocked_grid=np.zeros((36, 26), dtype=bool),
    bend=2,
    x=np.arange(-5.0, 31),
    y=np.arange(-5.0, 21),
    start_node=(10, 5),
    end_node=(25, 20),
)
assert isinstance(local, gf.Spine) and local.length == 35
print(local.points.tolist())
```

## Loopback: return behind a bank

```text
loopback(pairs, *, bend=None, bend180_radius=None, start_straight=0.0,
         end_straight=0.0, d_loop=200.0, inside=False, properties=None)
```

Use this for two cardinal ports pointing the **same** way, for example a
pair of test ports. Unlike a simple `U`, the path turns back at both ports
and connects behind them. `d_loop` controls the return depth, not total path
length. `inside=False` sends the returns away from each other; `True` folds
them into the space between the ports. Leave room for the turns.

```gdsf
test_ports = [(port(0, 80, 0), port(0, 0, 0))]
loop = gf.plan.loopback(
    test_ports, bend=10, d_loop=60, inside=True,
    start_straight=12, end_straight=12,
)
assert isinstance(loop[0], gf.Spine), loop[0]
print(loop[0].points.tolist())
loop_cell = gf.Component("planned_loopback")
mat(loop_cell, loop)
loop_cell.plot()
```

Here the leads extend 12 µm before the bends, the first corners are at
`x=22`, and the loop reaches `x=-60`. The default return uses two 90° turns
with the larger bend arm (at least one grid step). `bend180_radius` instead
specifies a positive offset for the dedicated 180° return construction. It
doesn't place a 180° cell or bypass heading and leg checks. In particular,
that construction uses the lead itself rather than adding a quarter-turn
allowance, so combining it with a positive `bend` can fail validation.

## Spine: supply interior waypoints

```text
spine(pairs, *, waypoints=(), free=None,
      from_direction=None, to_direction=None, properties=None)
```

Choose this when you know where the route should turn. `waypoints` is one
array-like sequence of **interior** `(x, y)` points, shape `(N, 2)`, shared
by the batch. The planner adds both port centers and simplifies redundant
points. For different corridors, make separate calls. There is no automatic
bend allowance or lane offset.

```gdsf
offset = [pairs[1]]
(guided,) = gf.plan.spine(
    offset, waypoints=[(35, 30), (35, 70)], free=False,
    from_direction="east", to_direction="west",
)
(diagonal,) = gf.plan.spine(offset, free=True)
for path in (guided, diagonal):
    assert isinstance(path, gf.Spine)
    print(path.points.tolist())
```

- `free=False` repairs diagonal **endpoint** legs along Manhattan axes. It
  doesn't rewrite interior diagonals or guarantee that bend cells fit.
- `free=True` keeps literal segments, including a bare diagonal between the
  ports. That diagonal need not follow the port headings.
- `free=None` infers free routing from a diagonal **between consecutive
  interior waypoints**. An empty list doesn't imply a free diagonal.
- `from_direction` and `to_direction` reserve outward endpoint approaches:
  `"north"`, `"east"`, `"south"` or `"west"`. The end direction points
  **back toward the route**. Explicit directions can force repairs even with
  a free interior. Invalid or impossible reserved approaches can raise
  `ValueError`.

If you have the **entire** polyline, skip the solver. Construct a spine with
both endpoints included. The constructor checks the endpoints against the
ports; it doesn't decide whether the materializer can make the turns.

```gdsf
a, b = offset[0]
authored = gf.Spine([a.center, (40, 30), (40, 70), b.center], a, b)
print(authored.length, authored.uniform)
```

## Named shapes and automatic sketches

```text
straight(pairs, *, properties=None)
L(pairs, *, properties=None)
U(pairs, *, length1=200, properties=None)
J(pairs, *, length1=200, length2=200, properties=None)
C(pairs, *, length1=100, left1=100, length2=100, properties=None)
Z(pairs, *, length1=100, length2=100, properties=None)
V(pairs, *, properties=None)
manhattan_shape(pairs, *, bend=None, properties=None)
```

The letters are case-sensitive. These are **geometric constructions**, not
searches for a placeable route. `length1` and `length2` are leg lengths
measured outward from the start and end respectively, **including** any
space a bend will consume. They are not extra clear straights. The named
shapes accept `properties` for batch-calling uniformity but don't resize
the shape from it.

| Shape | When to use it | Construction and pitfalls |
| --- | --- | --- |
| `straight` | Facing ports on one line | End must be ahead on the start axis. The test also accepts parallel, same-heading ports; check the arrival direction. |
| `L` | Perpendicular axes | One corner at their intersection. Check that it lies ahead of both ports. |
| `U` | Parallel axes, same or opposite headings | Go out `length1`, step sideways to the end axis, then follow that axis. Choose `length1` so the last leg approaches correctly. |
| `J` | Perpendicular axes when an L would approach backwards | Project both leads and join their tips with two perpendicular runs. |
| `C` | Parallel ports needing a detour, for example facing away | Project both leads. Step `left1` to the left of the start heading (negative for right), then return to the far lead. |
| `Z` | Arbitrary angles with two fixed leads | Join the lead tips directly. The middle leg may be diagonal. |
| `V` | Nonparallel axes with a common corner | Intersect the two lines. Parallel lines have no unique solution; a near-parallel intersection may be far away or behind a port. |

Try each construction from the same east-facing start. These are alternatives,
not eight routes to place on top of one another.

```gdsf
origin = port(0, 0, 0)
examples = [
    (gf.plan.straight, port(100, 0, 180), {}),
    (gf.plan.L, port(100, 50, 270), {}),
    (gf.plan.U, port(0, 50, 0), {"length1": 40}),
    (gf.plan.J, port(50, 50, 90), {"length1": 25, "length2": 30}),
    (gf.plan.C, port(-50, 0, 180), {"length1": 20, "left1": -40, "length2": 20}),
    (gf.plan.Z, port(100, 50, 180), {"length1": 25, "length2": 25}),
    (gf.plan.V, port(100, 50, 225), {}),
    (gf.plan.manhattan_shape, port(100, 50, 180), {"bend": 10}),
]
for solver, destination, options in examples:
    (path,) = solver([(origin, destination)], **options)
    assert isinstance(path, gf.Spine), path
    print(solver.__name__, path.points.round(3).tolist())
```

`manhattan_shape` picks a sharp `straight`, `L`, `U`, `J` or `C` from the
relative positions of parallel or orthogonal ports. Unlike those individual
constructors it uses the larger `bend` arm, plus a 0.1 µm margin, to choose
and size a shape. Unlike `manhattan`, it works in the start port's frame,
has no clear-lead options and doesn't perform the full Manhattan validation.
Check for short or zero legs, backward approaches and intersections before
placing a sketch.

## Dubins: circular bends at arbitrary angles

```text
dubins(pairs, *, radius=None, properties=None)
```

When an end port is rotated, `Z` connects two leads but says nothing about
curvature. `dubins` instead compares paths made of left and right circular
arcs and straight runs, respecting both headings. Specify a positive physical
`radius` or supply a circular `bend_model` mapping. An explicit `radius`
takes precedence. A `bend` footprint or a top-level property called `radius`
is **not** a curvature model; without either valid source the call raises.

```gdsf
rotated = [(port(0, 0, 0), port(100, 50, 225))]
(circle,) = gf.plan.dubins(rotated, radius=10)
model = {"bend_model": {"type": "circular", "radius": 10}}
(same,) = gf.plan.dubins(rotated, properties=model)
assert isinstance(circle, gf.Spine) and isinstance(same, gf.Spine)
np.testing.assert_allclose(circle.points, same.points)
print(circle.points.round(3).tolist())
```

The points are **intersections of tangent lines**, not samples on the arcs.
Long arcs are split into turns of at most 90°. The shortest path is selected
by arc and straight length, **not** by `circle.length`, which still measures
the sharp polyline. Use a [materializer](routing-materializers.md) that can
place circular bends at those angles and that radius, not the quarter-turn
recipe from the first example.
