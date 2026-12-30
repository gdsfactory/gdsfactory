# Fiber arrays and edge couplers

gdsfactory10 adds two packaging containers that plan every lane before placing
any waveguide, so routes never cross and fail early when the die width or fiber
pitch does not leave enough room:

- `gf.routing.add_edge_couplers` — route a component's optical ports to edge
  couplers on the west and east facets.
- `gf.routing.add_fiber_array_group` — place a group of test components on one
  shared grating-coupler array with a single loopback.

Run the blocks in order. Distances are in µm.

## Edge couplers on chip facets

`add_edge_couplers` centres a component between a west and an east facet
`width` apart and routes each selected optical port to an edge coupler on the
facet it faces, spaced `pitch` apart like a fiber array. Each facet port keeps
the name of the device port it connects to, and unselected ports are exported
unchanged.

```gdsf
import gdsfactory as gf

c = gf.routing.add_edge_couplers(gf.components.mmi2x2(), width=600, pitch=50)
c.plot()
```

Pass `facet="west"` or `facet="east"` to bring every port to one side. Ports
that face another way are led over or under the component while keeping
`separation` clear of its bounding box and corners.

```gdsf
c = gf.routing.add_edge_couplers(
    gf.components.ring_double(), width=600, pitch=50, facet="east"
)
c.plot()
```

If `width` leaves too little room for the component, fan-out lanes and edge
couplers, `add_edge_couplers` raises `ValueError` and names the minimum width
that fits.

## One fiber array for a group of components

To measure a sweep of test structures with a single fiber-array alignment,
place the whole group on one shared array with `add_fiber_array_group`. The
gratings follow the order of the components, share one loopback (`loopback1`
and `loopback2`), and export port `p` of component `i` as `{i}_{p}`.

```gdsf
spirals = [gf.components.spiral(length=length) for length in (50, 100, 150)]
c = gf.routing.add_fiber_array_group(spirals)
c.plot()
```

Long components stack more compactly in a column than side by side in a row:

```gdsf
straights = [gf.components.straight(length=length) for length in (300, 400, 500)]
c = gf.routing.add_fiber_array_group(straights, arrangement="column")
c.plot()
```

Every lane in the group is planned before any route is drawn. If `pitch` is too
small for the gratings and routes, `add_fiber_array_group` raises `ValueError`
and reports the minimum pitch that fits.

## Where to go next

- [Plan and place a route](routing.md) — plan port pairs with `gf.plan` and
  call a materializer directly.
- [Write a materializer](routing-materializers.md) — build custom optical or
  electrical routing recipes with `gf.materialize`.
- [Mask assembly](mask.md) — pack cells and assemble a full reticle.
- For gdsfactory9's single-component `add_fiber_array`, see
  [legacy one-call routers](routing-legacy.md#wrapping-up-a-device).
