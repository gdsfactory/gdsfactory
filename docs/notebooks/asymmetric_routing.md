# Asymmetric cross-sections and routing

An asymmetric profile has bands that are not centred on the core. We'll use
one such profile in gdsfactory10, first placing each piece with `connect()`
and then routing an S **backwards** between two fixed straights. In both
cases we'll check that the off-centre band stays continuous.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf
from gdsfactory._materializers import place_bends_at_corners, place_straights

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

Declare a reusable `@gf.xsection` factory. The first band is centred on the
core; the second runs along just one edge.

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

## A port carries the profile and a direction

Both a registered factory and an ad-hoc `gf.CrossSection` give the port
its full bands. The two ends of a bend have the same bands but opposite
`mirror` flags: they look out of different ends of the same strip.

```gdsf
adhoc = gf.CrossSection("adhoc", [((1, 0), -0.25, 0.25), ((2, 0), 0.25, 0.75)])
for label, profile in (("registered", xs), ("ad hoc", adhoc)):
    bend = gf.components.bend_euler(radius=5, angle=90, cross_section=profile)
    for name in ("o1", "o2"):
        port = bend[name]
        print(label, name, port.cross_section.bands(), "mirror:", port.mirror)
        assert port.cross_section.bands() == profile.bands()
```

## Route it by hand

Build forward, connecting each fresh `o1` to the previous `o2`. The default
keeps the moving reference's reflection. Here the flags are already opposite,
so no flip is needed. `mirror=True` would toggle the reflection and leave
equal flags. For the same asymmetric profile, `connect()` rejects that join
with a handedness `ValueError` before moving the reference.

```gdsf
import gdsfactory as gf


def merged(component: "gf.Component") -> "dict[tuple[int, int], int]":
    flat = gf.Component("flat")
    flat << component
    flat.flatten(merge=True)
    return {
        layer: len(polygons)
        for layer, polygons in flat.get_polygons(by="tuple").items()
    }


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

counts = merged(c)
print("merged polygons:", counts)
assert counts == {(1, 0): 1, (2, 0): 1}
gf.plot(c, width=680, height=360)
```

## Or let the materializer place it

Route an S from the **right** pad back to the left. Give the spine the placed
ports, not just `xs`. The starting `o1` is mirrored, so the materializer
reflects the new straights **and** bends. Reflection swaps a bend's turn:
for a left turn it picks the right bend before reflecting it, and vice versa.
Supply both signed bends so the pass can make both turns. Call
`route_s(routed, [spine])` to run both passes and check that nothing is left.

```gdsf
@gf.materializer
def route_s(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    runs = place_bends_at_corners(
        c,
        spines,
        gf.c.bend_euler(radius=5.0, angle=90.0, cross_section=xs),
        gf.c.bend_euler(radius=5.0, angle=-90.0, cross_section=xs),
    )
    return place_straights(c, runs, gf.c.straight)


routed = gf.Component("materialized")
pad = gf.c.straight(length=10, cross_section=xs)
left, right = routed << pad, routed << pad
right.move((70, 15))
start, end = right["o1"], left["o2"]
spine = gf.Spine([start.center, (40, 15), (40, 0), end.center], start, end)
route_s(routed, [spine])

pieces = list(routed.insts)[2:]  # Exclude the fixed pads.
print("Start mirror:", start.mirror, "  Reflections:", [r.mirrored for r in pieces])
assert len(pieces) == 5 and all(r.mirrored for r in pieces)
counts = merged(routed)
print("merged polygons:", counts)
assert counts == {(1, 0): 1, (2, 0): 1}
gf.plot(routed, width=680, height=320)
```

## What made it work?

Each join puts the same band on opposite sides **as seen from the two
facing ports**. With [`connect()`](asymmetric_connect.md) you choose
whether to flip a moving piece. With [Solution C](asymmetric_routing_eli5.md)
the materializer reads the starting port and orients the new pieces together.
It leaves both pads and the cross-section alone.
