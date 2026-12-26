# Why does a stripe jump when I draw backwards?

Imagine a toy road with a **blue lane** down the middle and an **orange stripe** on your right. Walk the other way. Your right hand now points to the other side of the road. The paint on the ground hasn't moved!

Let's connect two short pieces of road in gdsfactory10, first with a straight and then with **one corner**. We'll ask for the same road in both directions. The trick is to give the builder the **actual ports on the pads**, not just the paint recipe.

We could build from the other end (A), or make new pieces with the stripe on the other side (B). Instead we'll see **Solution C** at work: keep the requested direction and the original road pieces, but turn the pieces over together when the starting port calls for it.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf
from gdsfactory._materializers import (
    place_bends_at_corners,
    place_extrude,
    place_straights,
)

store = tempfile.TemporaryDirectory()
gf.open_store(str(Path(store.name) / "store"))

blue, orange = (1, 0), (2, 0)
xs = gf.CrossSection("road", [(blue, -0.4, 0.4), (orange, 0.8, 1.6)], domain="optical")
pad = gf.c.straight(length=5, cross_section=xs)
```

A **pad** here is just a short fixed straight. The **spine** is the pencil line along which we draw the missing road. The **cross-section** (`xs`) says where to paint relative to that line.

Here's our ruler. Merge touching shapes on each layer and count the pieces. For these roads we want **one blue, one orange**. The pictures show the actual polygons.

```gdsf
views = gf.technology.LayerViews()
views.add_layer_view("Lane", blue, color="#42b9ff")
views.add_layer_view("Stripe", orange, color="#ffac3d")


def picture(c: gf.Component, *, corner: bool = False, stripes: int = 1) -> bytes:
    c.flatten(merge=True)
    shapes = c.get_polygons_points(by="tuple")
    print(f"Blue: {len(shapes[blue])}    Orange: {len(shapes[orange])}")
    assert len(shapes[blue]) == 1 and len(shapes[orange]) == stripes
    w, h = (360, 360) if corner else (600, 140)
    return gf.plot(c, width=w, height=h, layer_views=views)
```

## 1. Draw a straight in both directions

The pads occupy the first and last 5 µm. Only the middle 12 µm are new. Look **out of each pad into the gap**. The stripe is on your right at the left pad (`False`), but on your left at the right pad (`True`). Neither pad was reflected!

Let's give `gf.Spine` both ports and draw **left → right**. Our first materializer, `paint_road`, sweeps the paint recipe along the line. Calling it checks that it painted the whole gap.

```gdsf
def gap() -> tuple[gf.Component, gf.Port, gf.Port]:
    c = gf.Component()
    left, right = c << pad, c << pad
    right.move((17, 0))
    return c, left["o2"], right["o1"]


@gf.materializer
def paint_road(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    return place_extrude(c, spines)


def straight(backwards: bool) -> gf.Component:
    c, left, right = gap()
    p, q = (right, left) if backwards else (left, right)
    print("Start and end mirrors:", p.mirror, q.mirror)
    paint_road(c, gf.Spine([p.center, q.center], p, q))
    return c


picture(straight(backwards=False))
```

**Draw right → left.** Swap the instructions, not the pads. The starting flag changes. Does the paint move?

```gdsf
picture(straight(backwards=True))
```

**One blue, one orange, both ways.** `paint_road` draws polygons. For a mirrored start it reverses the samples used to paint them, not the start and end of your route.

### What used to go wrong?

Here's the old mistake in miniature. Draw backwards again but give the builder **only the recipe** at both ends. Without the pads' flags it paints on the right as it walks west. That's above the lane, while the pads' stripes are below. Count the **three orange pieces**.

```gdsf
c, left, right = gap()
paint_road(c, gf.Spine([right.center, left.center], xs, xs))  # No pad flags.
picture(c, stripes=3)
```

## 2. Solution C: turn the pieces over together

Move the second pad above the corner. We'll ask to draw **from the top pad down, then left**. That's a right turn (point your finger down the page: your right is now the page's left). In the opposite direction it's a left turn.

```text
                 top pad
                    ↓
                    │
left pad  ←─────────┘
```

This time we'll place **cells** instead of painting polygons. Imagine the pieces are printed on clear plastic. Turn them over and the stripe swaps sides. A left bend also becomes a right bend!

Give the left bend a big radius (10 µm) and the right bend a small one (5 µm). That way we can **see which piece was picked**. Both fit.

```gdsf
def pads() -> tuple[gf.Component, gf.Port, gf.Port]:
    c = gf.Component()
    left, top = c << pad, c << pad
    top.rotate(90)
    top.move((18, 13))
    return c, top["o1"], left["o2"]


left_bend = gf.c.bend_euler(angle=90, radius=10, cross_section=xs)
right_bend = gf.c.bend_euler(angle=-90, radius=5, cross_section=xs)


@gf.materializer
def road_pieces(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    runs = place_bends_at_corners(c, spines, left_bend, right_bend)
    return place_straights(c, runs, gf.c.straight)
```

Which bend should the materializer pick? First look at the two ends of a pad. Do they have different paint recipes?

```gdsf
for name in ("o1", "o2"):
    p = pad[name]
    print(name, "mirror:", p.mirror, "same recipe:", p.cross_section == xs)
```

**The port carries the mirror, not the cross-section.** For this uniform road, read the starting port once. If it's mirrored, reflect **every** route piece, not just one bend. Leave both pads alone.

| Start mirror | Turn we want | Piece to pick | Reflect each piece? |
| --- | --- | --- | --- |
| False | Left | Left | No |
| False | Right | Right | No |
| True | Left | Right | Yes |
| **True** | **Right** | **Left** | **Yes** |

We're in the last row. From the top, walk down and turn right. Take the **original left bend** and reflect it. Its 10 µm radius takes up 10 µm of each 13 µm leg, leaving two 3 µm straights.

Let's call `road_pieces(c, [spine])` with the two **placed ports** on the spine. We won't reverse the points, edit `xs` or flip anything ourselves. We'll inspect what the two passes in `road_pieces` actually placed.

```gdsf
def corner(backwards: bool) -> gf.Component:
    c, top, left = pads()
    start, end = (top, left) if backwards else (left, top)
    spine = gf.Spine([start.center, (18, 0), end.center], start, end)
    road_pieces(c, [spine])

    pieces = list(c.insts)[2:]  # Skip the two pads.
    bend = pieces[0]  # The bend pass runs first.
    print("Start mirror:", start.mirror)
    print("Original bend radius:", bend.cell.settings["radius"], "µm")
    print("Piece reflections:", [ref.mirrored for ref in pieces])
    assert bend.cell.settings["radius"] == 10
    assert len(pieces) == 3 and all(ref.mirrored == start.mirror for ref in pieces)
    return c


picture(corner(backwards=True), corner=True)
```

### Now walk from the left pad to the top

This time we want a left turn and the starting flag is `False`. Look for the **same big left bend**, now with **no reflections**. The paint should be in exactly the same place.

```gdsf
picture(corner(backwards=False), corner=True)
```

## 3. What if just one pad is upside down?

Go back to the straight gap and turn over **only the right pad**. The ports now have equal flags. They look towards each other, so that puts their stripes on opposite sides of the page. No single uniform road can meet both stripes.

Let's catch the `ValueError` and check there's nothing in the gap.

```gdsf
c = gf.Component()
left, right = c << pad, c << pad
right.mirror_y()
right.move((17, 0))
p, q = left["o2"], right["o1"]
print("Facing flags:", p.mirror, q.mirror)
assert p.mirror == q.mirror
try:
    paint_road(c, gf.Spine([p.center, q.center], p, q))
except ValueError as error:
    assert "handedness" in str(error)
    print(error)
else:
    raise AssertionError("The mismatched stripes should have been rejected")
assert c.element_count() == 2  # Still just the two pads.
gf.plot(c, width=600, height=140, layer_views=views)
```

**Give the builder the ports, not just the recipe.** For the same asymmetric profile, the two fixed ports need opposite flags. The start tells the materializer which side to put the stripe on. The end tells it whether the stripe can meet the other pad.

What if you're holding one loose piece instead? With [`connect()`](asymmetric_connect.md) you decide whether to turn it over. The default keeps its current reflection, `mirror=True` toggles it, and a join that would leave equal flags is rejected before the piece moves.
