# Writing a materializer

A materializer turns a batch of paths into cells or polygons. Plan paths
independently with `gf.plan.*` (or pass `properties=mat.properties` to reuse
a PDK recipe's defaults), then call `routes = mat(c, spines)`. Start with
[one connection](routing.md) if you haven't placed a route yet.

Here we'll build a materializer from two smaller functions in `gf.materialize`.
Run the examples in order. All distances are in µm.

## Start with a straight

A materializer body takes a destination component and a **list** of spines.
Name the first argument `c` or `component` and the second `spines` or `spine`.
Even for one route the body gets a list. It places whatever it understands
and returns the work it couldn't place. Let's give it a straight and an elbow.

```gdsf
import gdsfactory as gf

@gf.materializer(domain="optical")
def runs(c, spines):
    return gf.materialize.place_straights(c, spines, gf.components.straight)

xs = gf.get_cross_section("strip")
line = gf.Spine([(0, 0), (80, 0)], xs, xs)
elbow = gf.Spine([(0, 20), (50, 20), (50, 60)], xs, xs)
example = gf.Component("straight_only")
routes = runs(example, [line])
assert len(routes) == 1 and isinstance(routes[0], gf.Route)
example.plot()
```

Here a cross-section in place of a port creates a free port at that end.
This is useful for sketches. To connect real instances, pass their ports
instead. A `gf.Spine` always exposes `start` and `end` as ports. The profile
at the start is `spine.start.cross_section`; `spine.uniform` tells you whether
the two profiles agree.

## Partial placement

What happens if we give `runs` both shapes? The straight fits. The elbow
still needs a bend. For a **partial** result, call `.place`:

```gdsf
partial = gf.Component("work_in_progress")
left = runs.place(partial, [line, elbow])
assert len(left) == 1
print(left[0].points.tolist())
partial.plot()
```

The straight is **already in** `partial`. Pass only `left` to another pass.
A pass can also split a path: after placing a bend it returns shorter spans
ending at the bend ports. Leftovers are therefore not a list of indices or
necessarily a subset of the original paths.

For a complete route, call the materializer itself. Here is the same input
on a fresh component:

```gdsf
checked = gf.Component("checked")
try:
    runs(checked, [line, elbow])
except gf.UnplacedError as error:
    print(error)
assert not list(checked.insts)
```

The checked call stages the work on a scratch component. If the body raises
or returns leftovers, the partially placed straight isn't copied into
`checked`. When the run completes, the staged references (including off-grid
transforms, arrays, magnification and explicit names), polygons, paths,
labels and explicit `link()` edges are copied over atomically. Write to the
component you receive, not a component captured from the enclosing scope.

## Put the bend first

A corner cell consumes some of both adjacent legs. Place it first, then
let the straight pass measure what's left. Use `.place` **inside** a recipe
so the next pass gets a list, and a normal call **outside** to require a
complete result.

```gdsf
@gf.materializer(domain="optical", bend=gf.expr("radius"))
def strip_route(c, spines, radius: float = 10.0):
    turn = gf.components.bend_euler(radius=radius, cross_section="strip")
    remaining = gf.materialize.place_bends_at_corners(c, spines, turn)
    return runs.place(c, remaining)

placed = strip_route(checked, [line, elbow])
print([(r.n_bend90, round(r.physical_length, 2)) for r in placed])
checked.plot()
```

This recipe is for symmetric strip waveguides. The Euler bend used here
has a 10 µm footprint on either leg. The 50 and 40 µm legs of the elbow
therefore leave straight runs of 40 and 30 µm. Changing the factory can
change that footprint even at the same nominal radius.

### Reading a placed route

Each route keeps its own instances even if two routes touch or repeat the
same path. A crossing belongs to both routes, but each counts only its
through arm. Use the placement passes when writing a custom recipe: for
references added directly to a batch, the fallback can only look for ports
on each spine. If the same port pair matches multiple paths, it omits the
ambiguous instance and reports an unknown length for those routes.

`route.length` measures the sharp polyline. `route.physical_length` adds
the swept polygon spans (including tapers) to the lengths of the placed
cells, accounting for magnification. A direct join has length zero. If
the length is unknown, for example for a cell without `info["length"]` or
an array with no traversal order, it returns `None` instead of estimating
from area. Check for `None` before using custom routes in a length budget.

| Call | Result | When to use it |
| --- | --- | --- |
| `mat(c, spines)` | `list[gf.Route]` | Normal checked placement of one spine or a batch |
| `mat.place(c, spines)` | List of leftovers | A step in a recipe; writes immediately |
| `mat.place_all(c, spines)` | `list[gf.Route]` | Explicit spelling of the checked call |

**Return the leftovers.** An empty list or `None` means the body claims
complete success. Forgetting `return` can silently claim an unfinished
route. Don't return `c` from a materializer body.

In `gf.materialize`, `chain(pass1, pass2)` threads leftovers through plain
passes and stops when the list empties. Use `runs.place`, not `runs`, as a
partial pass. An ordinary Python function that takes `(c, spines)` and
returns leftovers isn't itself a checked materializer: wrap it with
`@gf.materializer` or use `gf.materialize.place_all(c, pass_function, spines)`.

## Tell a planner or host what to reserve

Planning works standalone with direct kwargs like `gf.plan.manhattan(pairs, bend=10)`.
When you want a PDK recipe — or a host editor — to advertise its recommended
defaults without running placement, declare them on `@gf.materializer`.
Properties describe what to **plan for**; they do not build cells or change
how a pass draws. A parameter called `radius` or `width` doesn't declare
anything by itself.

```gdsf
p = gf.Port(center=(0, 0), orientation=0, cross_section=xs)
q = gf.Port(center=(100, 40), orientation=180, cross_section=xs)
print(strip_route.properties)
paths = gf.plan.manhattan([(p, q)], properties=strip_route.properties)
planned = gf.Component("planned_strip")
strip_route(planned, paths)
planned.plot()
```

`@gf.materializer` exposes conventional planning keywords (`domain`,
`handles_junctions`, `bend`, `width`, `spacing`, `bend_model`, `sbend`) in
its signature and also accepts any other keyword as open PDK metadata
(`name=` is reserved for the factory identity). Values can be finite JSON
values, nested lists/dicts with string keys, or `gf.expr(...)` leaves over
the effective configuration parameters (tuples become lists; plain strings
stay strings). Use the same numeric expressions as for
[parameter defaults](../notebooks/validate.md).

```gdsf
@gf.materializer(
    domain="optical",
    bend=gf.expr("r"),
    spacing=gf.expr("pitch"),
    process={"family": "strip", "limits": [0.5, gf.expr("pitch - 0.5")]},
)
def bus_route(c, spines, r: float = 10.0, gap: float = 4.5, pitch: float = gf.expr("gap + 0.5")):
    return strip_route.place(c, spines, radius=r)

assert bus_route.properties["spacing"] == 5.0
print(bus_route.properties["process"])
```

The outer recipe publishes its own properties. Calling `strip_route.place`
doesn't automatically copy its `bend` value onto `bus_route`. Reading
`.properties` doesn't run the body. Realized configurations store concrete
values in the declared units, not Python callables or unevaluated expressions.

| Key | Meaning to a consumer |
| --- | --- |
| `domain` | Static selection hint, for example `"optical"` or `"electrical"` |
| `handles_junctions` | Static boolean declaring support for junctions, not an instruction to insert crossings |
| `bend` | Nonnegative 90° reserve in µm: a scalar, `[entry, exit]`, or `{"left": ..., "right": ...}` in travel order |
| `width` | Positive transverse planning allowance; doesn't replace the port profiles |
| `spacing` | Positive minimum center pitch, not an edge gap |
| `bend_model` | An explicit model such as `{"type": "circular", "radius": 10}` for a consumer that needs curvature, such as `gf.plan.dubins` |
| `sbend` | S-bend step threshold such as `{"max_offset": 20}` allowing tight Z-steps in `gf.plan.manhattan` |
| Other keys | Your own open PDK/planner data. For example `crossing=[12, 12]` or `process={...}` has no effect unless a consumer reads it. |

Planners read only the keys they understand, and direct planner kwargs always
override `properties`. Missing optional keys fall back silently. An
unsupported type or shape for an optional key warns and falls back; an
invalid value of a supported type, such as negative spacing, raises. Missing
required inputs are errors.

**Optional overrides.** Give parameters after `c, spines` defaults. A keyword
on a call affects only that call; it doesn't update a plan you already made.
If a change affects planning, `wide = bus_route.configure(gap=6)` lets you
reuse it: plan with `wide.properties` (or explicit kwargs), then call
`wide(c, paths)`. Omitted defaults like `pitch` recompute; explicit values
stay fixed until overridden.

## What fits at a turn?

Extend the incoming and outgoing port axes to their intersection. The
distances from the incoming port to the intersection and from there to the
outgoing port are the **entry** and **exit**. A 10 µm corner with a 3 µm
straight built into its output has `(10, 13)` arms. That's not a 13 µm
radius. Call `gf.materialize.measure_bend(cell)` to read those arms directly
from any built 90° bend cell rather than duplicating numbers by hand:

```gdsf
bend_cell = gf.components.bend_euler(radius=10, cross_section="strip")
print("measured arms:", gf.materialize.measure_bend(bend_cell))

end = gf.Port(center=(100, 23), orientation=180, cross_section=xs)
for bend in ((10, 13), 13):
    (path,) = gf.plan.manhattan([(p, end)], bend=bend)
    assert isinstance(path, gf.Spine)
    print(bend, len(path.points) - 2, "turns; spine length", path.length)
```

The first leg needs the first entry; the final leg needs the last exit.
Add any requested clear leads. On the shared leg between two turns the
minimum is **previous exit + next entry**. Here that's 13 + 10 = 23 µm.

| Shared leg | What happens on the short two-turn route |
| --- | --- |
| 22 µm | Short by 1 µm. Automatic search can take a detour; an authored path stays put and won't fit. |
| 23 µm | The ports touch. Two bends, no straight between them, 123 µm of spine. |
| 24 µm | One 1 µm straight between the bends. |
| 26 µm | Even a conservative scalar allowance of 13 µm fits. |

A straight path with no turn pays no bend allowance. A reflection changes
hand, not the order of the two arms. Traversing a cell backwards exchanges
entry and exit. A distinct right-hand cell may have different arms — pass
`bend=((l_in, l_out), (r_in, r_out))` or `bend={"left": ..., "right": ...}`
to `gf.plan.manhattan` to reserve each hand independently. Placement checks
the transformed cell ports. The cross-section's minimum radius is a separate
process constraint; a footprint neither guarantees nor waives it.

See the [working unequal-arm cell](../notebooks/planners-and-materializers.md)
and [reversing an asymmetric route](../notebooks/asymmetric_routing_eli5.md).

## Pass reference

The helpers below are in `gf.materialize`. Each takes a component and a
spine or batch first. Choose passes for your process; you don't need all of
them. Order matters because a pass sees only the spans returned by its
predecessors.

The [introductory recipe](routing.md#connect-two-waveguides) instead uses
`gf.materialize.bends_and_straights(c, spines, radius=10)`. This is a
complete quarter-turn recipe: it plans the cell placements, raises if they
don't fit, and returns `None` on success. Omitting `radius` picks the larger
of 10 µm and the profile minimum for each spine. It doesn't change the
planning properties you advertised. Use the individual passes below when you
want to handle an unfitted span another way.

| Pass | What you supply | What it does |
| --- | --- | --- |
| `place_crossings` | `crossing(angle)` | Finds interior transverse intersections between different spines. Places one centered, symmetric crossing, cuts both paths and returns the remaining arms. Run this on the **whole batch** first. Non-right angles and arms that don't fit raise. |
| `place_sbends` | `sbend(signed_offset)`, `max_offset=` | Replaces two opposite turns of at most 90° each with a centered S-bend when the middle leg is shorter than `max_offset`. The cell supplies its length. The threshold can be a number or a function of turn angle. A step without room stays in the work list. |
| `place_bends_at_corners` | A built 90° cell and optionally `bend_reflected` | Trims the two legs to the actual bend ports. Supply the opposite-handed cell when mirroring would flip an asymmetric profile. |
| `place_bends` | `bend(signed_turn_degrees)` | Builds the appropriate corner for each turn. Use for non-Manhattan spines; the signed angle selects the local hand. |
| `place_tapers` | `transition(start_xs, end_xs)` | Fits a transition cell on a straight span, aligned by its input port and respecting asymmetric reflection. A too-long taper isn't compressed. |
| `place_straights` | A factory accepting `length=` and `cross_section=` | Fills straight uniform spans, aligned by `in_port`. Change the keyword names with `length_param` and `cross_section_param`. |
| `place_taper_polygon` | `taper(start_xs, end_xs)` returning a length | Interpolates corresponding band edges over a bounded length, respecting asymmetric reflection. Unlike a cell, a polygon taper can use the whole available span. |
| `place_extrude` | No cell | Sweeps the uniform profile as polygons. Nonuniform spans need a transition pass. |

Cell passes use `in_port="o1"` and `out_port="o2"` by default. Override
both for other pin names. `off_grid=True` preserves unsnapped placement
where needed for all-angle cells. Crossings instead use two through pairs,
`a_ports=("o1", "o3")` and `b_ports=("o4", "o2")`. A crossing is not a
junction: each path continues along its own axis.

For a transition cell, choose `at="start"` (default), `"end"` or `"center"`.
The polygon taper supports the two ends and also defaults to the start. A
`prefer` function overrides `at`: `prefer=lambda xs: -xs.width` keeps more
of the narrow profile. Never assume that matching centers mean matching
widths, layers or off-center bands.

Try [mixed profiles, S-bends and crossings](../notebooks/routing-materializers-vs-route-bundle.md),
[all-angle placement](../notebooks/nonmanhattan.md) or a
[metal taper](routing-electrical.md#change-width-near-a-pad).

## Troubleshooting a batch

To see where the geometry diverges from the plan, pass successful spines to
`gf.materialize.plot_spines(spines, materialized=c)`. It superimposes their
sharp paths and endpoint markers on the layout. Omit `materialized` for a
preview before placement. Filter out `gf.ErrorSpine` first: there is no path
to plot for those entries.

- **A planner returned `gf.ErrorSpine`.** Read its `message`, `start` and `end`.
  A checked call reports all failing input indices before running the body.
  A partial call sends only successful spines to the body and appends the
  original failures, in their relative order, after any geometric leftovers.
  A failure-only batch never calls the body.
- **`gf.UnplacedError` after planning succeeded.** Inspect the spans with
  `mat.place` on a fresh component. Check the shortest leg, the selected hand,
  taper lengths and both endpoint profiles. Don't retry already placed spans.
- **A path has to change.** `spine.points` is read-only. Edit a copy and
  construct `gf.Spine(new_points, spine.start, spine.end)`. The first and
  last points must still meet their ports. A planner does not edit existing
  geometry, and a materializer is not a second path search.
- **A connection looks right but isn't in the netlist.** Use actual port
  objects. The supplied passes link through cell ports and through the free
  ports at cuts. When writing a partial pass that draws polygons itself,
  `gf.materialize.link(c, a, b)` records the join, and checked placement
  replays those explicit links onto the copied instances. Check opposing
  headings and profiles as well as positions; a geometric intersection alone
  isn't a specified connection.

## When the materializer isn't a decorated function

`gf.route(c, spines, materializer=...)` is a generic adapter for code that
also accepts a serialized configuration or a plain chain of passes. With
no materializer it sweeps the port profile. Both `mat(c, spines)` and
`gf.route(c, spines, ...)` treat spines shorter than 0.0005 µm as direct
joins (recorded only after the rest of the batch succeeds) and return
`list[gf.Route]`. For a declared materializer, prefer `mat(c, spines)`. See
the [planner reference](routing-planners.md) for the other half of the
workflow.
