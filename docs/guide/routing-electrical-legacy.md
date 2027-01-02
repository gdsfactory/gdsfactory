# Legacy · gdsfactory9 electrical routing

Use this page for existing one-call wire, pad and fanout routers. For a new
trace, see [Electrical routing](routing-electrical.md): plan the port pairs
and call a metal materializer on the resulting spines.

A metal trace carrying a low-speed DC signal can turn a sharp corner.
`gf.routing.route_bundle_electrical` connects one pair of ports or a whole
bundle. It draws each trace as a single metal polygon with mitered corners.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.

## Electrical cross-sections and ports

An electrical cross-section supplies the layer and width of the trace.
Here we use `metal_routing`, which is 10 µm wide on layer `(49, 0)`.

```gdsf
import gdsfactory as gf

xs = gf.get_cross_section("metal_routing")
print(f"width: {xs.width} µm on layer {xs.layer}")

port = gf.Port(
    "e1", center=(0, 0), orientation=0, cross_section=xs, port_type="electrical"
)
print(port)
```

A cross-section can be built inline from a list of bands: each band is a layer, a
start offset and an end offset relative to the centre line.

```gdsf
my_metal = gf.CrossSection("my_metal", bands=[((49, 0), -5, 5)], domain="electrical")
print(f"width: {my_metal.width} µm on layer {my_metal.layer}")
```

## Choosing a wire corner

`wire_corner` draws a square on the first designated core layer. Its ports
describe that square. For a symmetric trace with several bands, use
`wire_corner_sections` to carry them all around the turn. This is the default
for multiband electrical profiles in `route_bundle`.

For example, a 2 µm core with a centred 4 µm overlayer puts the square's
ports 1 µm from the origin. The sectioned corner needs room for the
overlayer, so its ports sit 2 µm from the origin.

## Between two pads

Place two pad arrays facing each other and connect the first port (`e11`)
of each array. The horizontal offset makes the trace turn twice.
`start_straight_length=20` keeps it straight for at least 20 µm as it leaves
the top pad.

```gdsf
c = gf.Component("pad_pair")
pt = c << gf.components.pad_array(port_orientation=270, columns=3)
pb = c << gf.components.pad_array(port_orientation=90, columns=3)
pt.move((70, 200))

routes = gf.routing.route_bundle_electrical(
    c,
    [pt.ports["e11"]],
    [pb.ports["e11"]],
    start_straight_length=20,
    cross_section="metal_routing",
)
c.plot()
```

Each returned `Route` describes the **backbone** of one trace. `route.points`
gives the vertices of this polyline in microns (µm). The distances between
consecutive vertices add up to `route.length`, here 170 µm.

```gdsf
route = routes[0]
print(f"backbone: {route.length:g} µm")
print(f"vertices (µm): {route.points.tolist()}")
```

You can also specify the metal layer and trace width directly.

```gdsf
c = gf.Component("bare_trace")
p1 = c << gf.components.pad()
p2 = c << gf.components.pad()
p2.move((300, 150))

gf.routing.route_bundle_electrical(
    c, [p1.ports["e3"]], [p2.ports["e1"]], layer=(49, 0), width=10
)
c.plot()
```

## Between two groups of pads

Pass the whole group of ports to route them as a bundle. `separation` sets the
edge-to-edge gap between parallel traces; `sort_ports` matches them by position
instead of by the order they were given in.

```gdsf
c = gf.Component("pad_bundle")
pt = c << gf.components.pad_array(port_orientation=270, columns=3, centered_ports=False)
pb = c << gf.components.pad_array(port_orientation=90, columns=3, centered_ports=False)
pt.move((100, 300))

routes = gf.routing.route_bundle_electrical(
    c,
    pb.ports,
    pt.ports,
    start_straight_length=30,
    separation=30,
    cross_section="metal_routing",
)
c.plot()
print(f"{len(routes)} traces")
```

## 45-degree corners

To place individual bends and straights, use the general `route_bundle`
router. Here `bend="wire_corner45"` gives each right-angle turn a 45-degree
chamfer.

```gdsf
c = gf.Component("corner45")
pt = c << gf.components.pad_array(port_orientation=270, columns=1, centered_ports=False)
pb = c << gf.components.pad_array(port_orientation=90, columns=1, centered_ports=False)
pt.move((300, 300))

gf.routing.route_bundle(
    c,
    [pt.ports["e11"]],
    [pb.ports["e11"]],
    bend="wire_corner45",
    cross_section="metal_routing",
)
c.plot()
```

## A quadrilateral trace

`route_quad` joins two ports with a single four-sided metal polygon rather than a
backbone of corners. It takes the layer to draw on and, optionally, the width at
each end.

```gdsf
c = gf.Component("quad")
pt = c << gf.components.pad_array(port_orientation=270, columns=3, centered_ports=False)
pb = c << gf.components.pad_array(port_orientation=90, columns=3, centered_ports=False)
pt.move((100, 200))

gf.routing.route_quad(c, pt.ports["e11"], pb.ports["e11"], layer=(49, 0))
c.plot()
```

## Routing a device to pads

`add_pads_bot` and `add_pads_top` route a component's electrical ports out to a
row of pads below or above it. `port_names` selects the ports and `fanout_length`
controls the fan of transitional traces — with `auto_taper=True`, the row moves
out automatically if the requested fanout leaves too little room between the
ends of the tapers.

```gdsf
c = gf.components.straight_heater_metal(length=110)
cc = gf.routing.add_pads_bot(component=c, port_names=("l_e4", "r_e4"), fanout_length=80)
cc.plot()
```

The top row keeps the device in the same orientation. Choose the two
north-facing contacts so the wires leave towards the pads.

```gdsf
cc = gf.routing.add_pads_top(component=c, port_names=("l_e2", "r_e2"), fanout_length=80)
cc.plot()
```

A pad fanout works just as well on a bare electrical `nxn` with no optical ports
at all.

```gdsf
c = gf.components.nxn(
    xsize=600, ysize=200, west=0, east=0, north=3, wg_width=10, layer="M3", port_type="electrical"
)
cc = gf.routing.add_pads_top(component=c, fanout_length=100)
cc.plot()
```

## Next

- [Legacy optical routers](routing-legacy.md) — single, bundle and device fanout examples.
- [Paths and cross-sections](paths.md) — the profile an electrical trace carries.
- [The migration guide](../migration/index.md) — how gdsfactory9's electrical
  routing names map to gdsfactory10's, and what is deliberately different.
