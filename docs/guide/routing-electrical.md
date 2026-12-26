# Electrical routing

A low-speed DC trace can take a sharp turn. Instead of placing bend cells,
let the materializer sweep a metal cross-section along the spine. The planner
still sees an ordered pair of ports. Run these examples in order; lengths
are in µm.

## Draw one trace

Start with two terminals on the same layer. A band specifies its layer and
the offsets of its two edges from the centerline. Here the edges at −5 and
+5 µm give a 10 µm trace. For an existing device use its actual instance
ports instead of constructing new ones.

```gdsf
import gdsfactory as gf

metal = gf.CrossSection("trace", bands=[((49, 0), -5, 5)], domain="electrical")

def terminal(x, y, angle, xs=metal):
    return gf.Port(center=(x, y), orientation=angle, cross_section=xs, port_type="electrical")

@gf.materializer(domain="electrical", spacing=20)
def wire(c, spines):
    return gf.materialize.place_extrude(c, spines)

pairs = [(terminal(0, 0, 0), terminal(150, 50, 180))]
spines = gf.plan.manhattan(pairs, start_straight=30)
c = gf.Component("metal_trace")
routes = wire(c, spines)
print("trace length:", routes[0].physical_length, "µm")
c.plot()
```

`start_straight` asks for a clear lead out of the first terminal. There is no
bend cell here, so we don't reserve space for one. `gf.materialize.place_extrude`
draws polygons for the bands and links the endpoints without inserting
references. The **ports** choose the metal layer and trace width. `spacing=20`
is a default for lane planning, not a change to what this pass draws.

## Plan several traces together

Move the second bank of terminals up by 80 µm. We want each terminal to
keep its partner, even if the planner considers the lanes in another order.

```gdsf
bank = [(terminal(0, y, 0), terminal(180, y + 80, 180)) for y in (0, 25, 50)]
traces = gf.plan.bundle(bank, separation=20)
bus = gf.Component("metal_bus")
wire(bus, traces)
bus.plot()
```

For these uniform traces, a 20 µm center pitch leaves 10 µm between edges
on parallel runs. Check the actual geometry at corners, pads and obstacles.
A pitch is not a design-rule check. Intersecting metal polygons on the same
layer connect physically; the planner doesn't insert a bridge or a via.

## Change width near a pad

A wide terminal and a narrow trace need a transition. The previous
materializer would leave that span unplaced. Add a pass **before** the
uniform sweep. It draws just the taper and returns the part still to cover.

```gdsf
wide = gf.CrossSection("landing", bands=[((49, 0), -15, 15)], domain="electrical")

@gf.materializer(domain="electrical")
def fanout(c, spines):
    runs = gf.materialize.place_taper_polygon(
        c, spines, lambda a, b: 2 * abs(a.width - b.width), at="start"
    )
    return wire.place(c, runs)

pads = [(terminal(0, 0, 0, wide), terminal(160, 0, 180))]
paths = gf.plan.straight(pads)
landing = gf.Component("metal_transition")
fanout(landing, paths)
landing.plot()
```

The width changes by 20 µm, so our rule uses 40 µm for the transition and
leaves 120 µm at the narrow width. `wire.place` is the **partial** form of
`wire`: the outer `fanout` checks the result. Calling `wire(...)` inside
instead would require completion immediately and return placed `gf.Route`
objects rather than the unplaced spans.

The polygon taper interpolates corresponding band edges. If the requested
taper is longer than the path, it uses the whole path. Reject such spans in
your own pass if the slope is a hard process limit. A different layer or
band count needs another rule, for example a via cell placed by
[`place_tapers`](routing-materializers.md#pass-reference).

## When the turn is a cell

For a chamfer, a multiband trace or a foundry-qualified joint, use a corner
cell instead of a sharp sweep. Measure its **ports** with
`gf.materialize.measure_bend(cell)`, not its bounding box.
`wire_corner` draws a square on the first designated core layer;
`wire_corner_sections` carries every band of a symmetric profile. A 2 µm
core with a centered 4 µm overlayer can therefore need a 2 µm arm instead of
1 µm. Pass the measured arms to `gf.plan.manhattan(..., bend=...)` (or
advertise them on the materializer) and supply the electrical port names to
the [bend pass](routing-materializers.md#pass-reference).

For more examples, run the [electrical notebook](../notebooks/electrical.md).
For the one-call pad arrays, quadrilateral traces and fanout wrappers, see
[Legacy · gdsfactory9 electrical routing](routing-electrical-legacy.md).
