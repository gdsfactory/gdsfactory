# Single-layer electrical routing: polygons on spines

*Generated from [`notebooks/electrical.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/electrical.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

The electrical polygon materializer reuses the same work-list spine passes, with the one addition that a pass **places polygons** instead of instances. A uniform run is an `extrude` sweep; a width change is a bounded, fixed-slope **real taper**, not the `gdsf.builtin.polygons` neck-to-narrowest hack.

```gdsf
import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import (
    Spine,
    place_extrude,
    place_taper_polygon,
    plot_spines,
)

# The two profiles an electrical route might join.
x05 = gf.get_cross_section("strip", width=0.5)
x10 = gf.get_cross_section("strip", width=1.0)
```

## Adapters and the materializer

```gdsf
from collections.abc import Callable

# The *taper adapter*: the length of a bounded, fixed-slope taper. The pass
# asks for the length; the adapter owns the slope rule.
from typing import Any

import gdsfactory as gf


def metal_taper(
    xs1: "gf.CrossSection",
    xs2: "gf.CrossSection",
    slope: float = 0.2,
) -> "float":
    return abs(xs2.width - xs1.width) / slope


# Keep the narrower end uniform, as in the optical tapers.
prefer_narrower = lambda xs: -xs.width


def place_electrical(
    c: "gf.Component",
    spine: "gf.Spine | list[gf.Spine]",
    taper: "Callable[[gf.CrossSection, gf.CrossSection], float]",
    *,
    prefer: Any = prefer_narrower,
    at: str = "start",
) -> "list[gf.Spine]":
    # Pass 1 -- a bounded taper where the two ends differ, as a polygon.
    leftover = place_taper_polygon(c, spine, taper, prefer=prefer, at=at)
    # Pass 2 -- sweep the uniform runs as polygons.
    return place_extrude(c, leftover)
```

## A uniform run becomes a polygon, not an instance

```gdsf
wire = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), x05, x05)
c = gf.Component("wire")
place_electrical(c, wire, metal_taper)
print("instances:", len(list(c.insts)), "| polygons:", c.element_count())
plot_spines(wire, c)
```

## A width change is a real taper, not a neck

`(x, width)` at every polygon vertex column: the taper goes 0.5 -> 1.0 over its own length, and the rest is the uniform width it prefers.

```gdsf
from typing import Any

import gdsfactory as gf


def widths(component: "gf.Component") -> "list[tuple[float, float]]":
    out = []
    for polys in component.get_polygons_points().values():
        for poly in polys:
            p = np.asarray(poly, float)
            for x in sorted(set(np.round(p[:, 0], 3))):
                ys = p[np.abs(p[:, 0] - x) < 1e-6][:, 1]
                out.append((float(x), round(float(ys.max() - ys.min()), 3)))
    return sorted(set(out))


taper = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), x05, x10)
c = gf.Component("taper")
place_electrical(c, taper, metal_taper)
print("polygons:", c.element_count(), "| (x, width):", widths(c))
plot_spines(taper, c)
```

## Multi-band and any angle

A multi-band profile sweeps one polygon per band (a signal plus a ground here); a 37-degree route is an ordinary integer polygon with no off-grid discipline at all.

```gdsf
shield = gf.CrossSection("shield", [((1, 0), -0.5, 0.5), ((2, 0), -2.0, 2.0)])
sig = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), shield, shield)
c = gf.Component("shield")
place_electrical(c, sig, metal_taper)
print("multi-band polygons:", c.element_count())

ang = np.radians(37.0)
diag = Spine(np.array([[0.0, 0.0], [20.0 * np.cos(ang), 20.0 * np.sin(ang)]]), x05, x05)
d = gf.Component("diag")
place_electrical(d, diag, metal_taper)
print("diagonal: instances", len(list(d.insts)), "| polygons", d.element_count())
plot_spines(diag, d)
```

## Union is explicit

Two overlapping same-net pieces sweep as two polygons; `gf.merge` unions them into the region a fab tool sees.

```gdsf
a = Spine(np.array([[0.0, 0.0], [20.0, 0.0]]), x05, x05)
b = Spine(np.array([[10.0, 0.0], [30.0, 0.0]]), x05, x05)
c = gf.Component("stitch")
place_electrical(c, [a, b], metal_taper)
print("before merge:", c.element_count())
print("after merge: ", gf.merge(c).element_count())
```
