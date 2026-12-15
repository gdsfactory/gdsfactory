# Electrical routing

A metal trace carrying a low-speed DC signal does not need a smooth bend: it can
turn a sharp corner, which is cheaper to draw and perfectly adequate for the
signal. gdsfactory10 routes electrical ports with the same bundle router it uses for
optical ones, but it joins them with `wire_corner` — a right-angle corner —
instead of a sequence of Euler bends.

The router lives under `gf.routing`. For one pair of ports use
`route_bundle_electrical`; for a group of ports pass the groups and it spaces the
traces so they do not collide. Both take a cross-section that carries the trace's
width and layer, and both attach the placed corners and straights to the
component as ordinary references.

The blocks on this page run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.

## Electrical cross-sections and ports

An electrical cross-section is still a `CrossSection`, but its layer is a metal
and its width is usually coarse. `metal_routing`, the default for electrical
routing, is 10 µm wide on layer `(49, 0)`. A port built with it is an electrical
port.

```gdsf
import gdsfactory as gf

xs = gf.get_cross_section("metal_routing")
print(f"width: {xs.width} um on layer {xs.layer}")

port = gf.Port(
    "e1", center=(0, 0), orientation=0, cross_section=xs, port_type="electrical"
)
print(port)
```

A cross-section can be built inline from a list of bands: each band is a layer, a
start offset and an end offset relative to the centre line.

```gdsf
my_metal = gf.CrossSection("my_metal", bands=[((49, 0), -5, 5)])
print(f"width: {my_metal.width} um on layer {my_metal.layer}")
```

## Between two pads

A pad array exposes an `e11` port at the end of its first column. Place two of
them facing each other and `route_bundle_electrical` joins the ports with a
right-angle corner and a straight. `start_straight_length` runs a straight out of
each port before the turn.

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

The returned routes are the backbones: the polyline each trace followed. A
route's length is reported in database units (nanometres), like every other
distance the SDK measures.

```gdsf
r = routes[0]
print(f"backbone: {r.length:.0f} dbu")
print(f"vertices: {r.points.tolist()}")
```

Instead of a cross-section you can name the layer and width directly; the route
then carries no profile of its own.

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
pitch between parallel traces; `sort_ports` matches them by position instead of
by the order they were given in.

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

The standard corner is a right angle, but the general `route_bundle` router
accepts a `bend`, so passing `wire_corner45` turns each corner in two 45-degree
steps instead. Here the same router joins two pads on `metal_routing`.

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
controls the fan of transitional traces — a longer fanout is more gradual.

```gdsf
c = gf.components.straight_heater_metal(length=110)
cc = gf.routing.add_pads_bot(component=c, port_names=("l_e4", "r_e4"), fanout_length=80)
cc.plot()
```

```gdsf
cc = gf.routing.add_pads_top(component=c, port_names=("l_e4", "r_e4"), fanout_length=80)
cc.plot()
```

A pad fanout works just as well on a bare electrical `nxn` with no optical ports
at all.

```gdsf
c = gf.components.nxn(
    xsize=600, ysize=200, north=0, south=3, wg_width=10, layer="M3", port_type="electrical"
)
cc = gf.routing.add_pads_top(component=c, fanout_length=100)
cc.plot()
```

## Next

- [Routing](routing.md) — the same routers for optical ports, with smooth bends.
- [Paths and cross-sections](paths.md) — the profile an electrical trace carries.
- [The migration guide](../migration/index.md) — how gdsfactory9's electrical
  routing names map to gdsfactory10's, and what is deliberately different.
