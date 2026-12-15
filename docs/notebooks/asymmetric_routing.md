# Asymmetric cross-sections and routing

*Generated from [`notebooks/asymmetric_routing.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/asymmetric_routing.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

An asymmetric profile has bands that are not centred on the core. gdsfactory10 models
it as **one** cross-section type with absolute band bounds
, and it now routes:
manual `connect` and the ordinary bend/straight materializer both keep the
cladding on one side through every turn.

```gdsf
import tempfile
from functools import partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import Spine, place_bends_at_corners, place_straights

root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists()),
    None,
)
store = (
    (root / ".gdsf")
    if root is not None
    else (Path(tempfile.mkdtemp(prefix="gdsf-")) / ".gdsf")
)
gf.open_store(str(store))
```

## The profile

Declare it as a `@gf.xsection` factory -- registered, so a port can name it.

```gdsf
import gdsfactory as gf


@gf.xsection
def asym_xs(width: "float" = 0.5, band: "float" = 0.5) -> "gf.CrossSection":
    return gf.CrossSection(
        "asym_xs",
        [((1, 0), -width / 2, width / 2), ((2, 0), width / 2, width / 2 + band)],
    )


xs = asym_xs()
print("bands:      ", xs.bands())
print("asymmetric: ", xs.is_asymmetric())
gf.plot(gf.path.straight(length=20, npoints=2).extrude(xs), width=680, height=150)
```

## A port names its cross-section

A port stores a **reference** to a cross-section factory, not a copy of the
profile. A
registered `@gf.xsection` can be named, so the port reports the full bands; an
ad-hoc `gf.CrossSection` cannot and falls back to the built-in core profile
(`rect`).

```gdsf
registered = gf.components.bend_euler(radius=5, angle=90, cross_section=xs)
print(
    "registered:",
    registered.ports["o1"].cross_section.name,
    registered.ports["o1"].cross_section.bands(),
)

adhoc = gf.CrossSection("adhoc", [((1, 0), -0.25, 0.25), ((2, 0), 0.25, 0.75)])
print(
    "adhoc:     ",
    gf.components.bend_euler(radius=5, angle=90, cross_section=adhoc)
    .ports["o1"]
    .cross_section.bands(),
)
```

## Route it by hand

Build the route forward: place a straight, `connect` the next piece to its end,
and repeat. The connection is kfactory #1101's -- it folds in the **destination**
port's mirror -- so the band stays on one side. Merging the result gives a
single band polygon.

```gdsf
import gdsfactory as gf


def merged(component: "gf.Component") -> "dict[tuple[int, int], int]":
    flat = gf.Component("flat")
    flat << component
    flat.flatten(merge=True)
    return {layer: len(polygons) for layer, polygons in flat.get_polygons().items()}


c = gf.Component("manual")
s1 = c << gf.components.straight(length=10, cross_section=xs)
b1 = c << gf.components.bend_euler(radius=5, angle=90, cross_section=xs)
b1.connect("o1", s1["o2"])
s2 = c << gf.components.straight(length=10, cross_section=xs)
s2.connect("o1", b1["o2"])
b2 = c << gf.components.bend_euler(radius=5, angle=90, cross_section=xs)
b2.connect("o1", s2["o2"])
s3 = c << gf.components.straight(length=10, cross_section=xs)
s3.connect("o1", b2["o2"])

print("merged polygons:", merged(c), "  # one core, one band -> continuous")
gf.plot(c, width=680, height=360)
```

## Or let the materializer place it

The bend pass reflects a single-handed bend to fit a corner, which flips an
off-centre band. Give it both handed cells -- `bend_euler(angle=-90)` for a
right turn -- and it never reflects. `place_bends_at_corners` with both handed bends
does exactly that, so the ordinary composition keeps an S's cladding on one
side.

```gdsf
routed = gf.Component("materialized")
spine = Spine(np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 15.0], [60.0, 15.0]]), xs, xs)
runs = place_bends_at_corners(
    routed,
    spine,
    gf.c.bend_euler(radius=5.0, angle=90.0, cross_section=xs),
    gf.c.bend_euler(radius=5.0, angle=-90.0, cross_section=xs),
)
leftover = place_straights(routed, runs, partial(gf.c.straight, cross_section=xs))
assert not leftover, leftover

print("merged polygons:", merged(routed), "  # one core, one band -> continuous")
gf.plot(routed, width=680, height=320)
```

## What made it work

- **A backend fix.** `connect_instance` dropped the destination port's mirror
  and kept the moving port's; kfactory #1101 does the opposite, and that flip
  was stepping the band at every joint. It now keeps the destination's
.
- **Handed cells, not a mirror.** The bend pass takes the signed turn, so
  passing both handed bends to `place_bends_at_corners` places them directly and the
  generic placer's reflection never flips the band.

**Related:**
