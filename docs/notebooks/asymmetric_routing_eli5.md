# Why does a stripe jump when I draw backwards?

Imagine a toy road with a **blue lane** down the middle and an **orange stripe** on your right. Walk the other way. Your right hand now points to the other side of the road. The paint on the ground hasn't moved!

That's the puzzle in [#5279](https://github.com/gdsfactory/gdsfactory/pull/5279). We'll connect two short pieces of road, first with a straight and then with **one corner**.

Run top to bottom on gdsfactory10. The first example calls your installed `gf.route` (the bug is on [main at d9e40ab4](https://github.com/gdsfactory/gdsfactory/tree/d9e40ab4c)). The corner examples replay the geometry choices of **A**, **B** and **C** with ordinary cells, so you don't need to switch commits. No router internals or netlist bookkeeping needed.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf
from gdsfactory._materializers import place_bends_at_corners, place_straights

store = tempfile.TemporaryDirectory()
gf.open_store(str(Path(store.name) / "store"))

blue, orange = (1, 0), (2, 0)
xs = gf.CrossSection("road", [(blue, -0.4, 0.4), (orange, 0.8, 1.6)], domain="optical")
pad = gf.c.straight(length=5, cross_section=xs)
```

A **pad** here is just a short fixed straight. The **spine** is the pencil line along which we draw the missing road. The **cross-section** (`xs`) says where to paint relative to that line.

Here's our ruler. Merge touching shapes on each layer and count the pieces. For these roads we want **one blue, one orange**. The pictures show the actual polygons.

```gdsf
views = {
    "layer_views": {
        "Lane": {"layer": blue, "fill_color": "#42b9ff", "frame_color": "#42b9ff"},
        "Stripe": {"layer": orange, "fill_color": "#ffac3d", "frame_color": "#ffac3d"},
    }
}


def picture(c: gf.Component, *, corner: bool = False) -> bytes:
    c.flatten(merge=True)
    shapes = c.get_polygons_points(by="tuple")
    print(f"Blue: {len(shapes[blue])}    Orange: {len(shapes[orange])}")
    w, h = (360, 360) if corner else (600, 140)
    return gf.plot(c, width=w, height=h, layer_views=views)
```

## 1. Can it break without a single bend?

**Draw left → right.** The pads occupy the first and last 5 µm. Only the middle 12 µm are new.

```gdsf
def straight(backwards: bool) -> gf.Component:
    c = gf.Component()
    left, right = c << pad, c << pad
    right.move((17, 0))
    p, q = left["o2"], right["o1"]
    if backwards:
        p, q = q, p  # Swap the instructions, not the pads.
    print("Start port mirror:", p.mirror)
    gf.route(c, gf.Spine([p.center, q.center], p, q))
    return c


picture(straight(backwards=False))
```

**Draw right → left.** Predict where the middle orange stripe will land before running the cell.

```gdsf
picture(straight(backwards=True))
```

On the affected `main`, the count changes from **1, 1** to **1, 3**. The new stripe is above the lane. Both old stripes are below. If you see **1, 1** twice, your installed sweep already handles this case.

Why did `mirror` change? Look **out of each pad into the gap**. The stripe is on your right at the left pad (`False`), but on your left at the right pad (`True`). Neither pad was reflected. The port flag tells us which side to match.

**No bend was involved.** Having both left and right bends solves a different problem: keeping the stripe continuous *inside* the road as it turns.

## 2. Give the builder both bends

Move the second pad above the corner. We'll ask to draw **from the top pad down, then left**. That's a right turn (point your finger down the page: your right is now the page's left). In the opposite direction it's a left turn.

```text
                 top pad
                    ↓
                    │
left pad  ←─────────┘
```

Give the left bend a big radius (10 µm) and the right bend a small one (5 µm). That way we can **see which piece was picked**. Both fit.

```gdsf
def pads() -> tuple[gf.Component, gf.Port, gf.Port]:
    c = gf.Component()
    left, top = c << pad, c << pad
    top.rotate(90)
    top.move((18, 13))
    return c, top["o1"], left["o2"]


def bends(profile: gf.CrossSection) -> tuple[gf.Component, gf.Component]:
    left = gf.c.bend_euler(angle=90, radius=10, cross_section=profile)
    right = gf.c.bend_euler(angle=-90, radius=5, cross_section=profile)
    return left, right


original_pair = bends(xs)


def draw(
    c: gf.Component, spine: gf.Spine, pair: tuple[gf.Component, gf.Component]
) -> bytes:
    runs = place_bends_at_corners(c, spine, *pair)
    bend = list(c.insts)[-1]
    print("Bend radius:", bend.cell.settings["radius"], "µm")
    assert not place_straights(c, runs, gf.c.straight)
    assert not any(ref.mirrored for ref in c.insts)
    return picture(c, corner=True)
```

**Old rule:** follow the points and use the original paint recipe. We pass just the recipe at both ends to reproduce a builder that doesn't look at the pads' `mirror` flags, even on a newer SDK. Trace the orange line through the corner, then check both ends.

```gdsf
c, start, end = pads()
points = [start.center, (18, 0), end.center]
print("Top to left:", points, "  Start mirror:", start.mirror)
draw(c, gf.Spine(points, xs, xs), original_pair)
```

## 3. Solution A: walk the other way, use the same pieces

[178ed537](https://github.com/gdsfactory/gdsfactory/commit/178ed5379) asks: **Which end lets me build with my usual stripe on the right?**

The top port says `mirror=True`, so for placement only, start at the left pad. Walk right, then up. That's a **left** turn. Use the big bend from the original pair. The caller still asked for top → left; A just builds it from the other end.

```gdsf
c, start, end = pads()
placement = points[::-1] if start.mirror else points
print("Build along:", placement)
draw(c, gf.Spine(placement, xs, xs), original_pair)
```

## 4. Solution B: walk the same way, change the paint recipe

[2ae0758a](https://github.com/gdsfactory/gdsfactory/commit/2ae0758a) asks: **Which side should I paint while walking the requested way?**

Still walk down, then left. That's a **right** turn. For this mirrored start, put the stripe on the left instead. The orange interval `0.8 … 1.6` becomes `−1.6 … −0.8`. The centered blue lane stays the same.

This is the idea behind `spine.travel_profile`. We build the pair explicitly for clarity; the PR can rebuild just the selected bend if its factory accepts `cross_section`.

```gdsf
c, start, end = pads()
other_side = gf.CrossSection(
    "road", [(blue, -0.4, 0.4), (orange, -1.6, -0.8)], domain="optical"
)
recipe = other_side if start.mirror else xs
print("Build along:", points)
draw(c, gf.Spine(points, recipe, recipe), bends(recipe))
```

## 5. Solution C: read the starting port, then flip the pieces together

[af2e1691](https://github.com/gdsfactory/gdsfactory/commit/af2e1691f) asks: **What if we keep both the walking direction and the paint recipe?** Imagine the road pieces are printed on clear plastic. Turn them over and the stripe swaps sides. A left bend also becomes a right bend!

First look at a single pad. Its two ports point in opposite directions. Do they really have different paint recipes?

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

We're in the last row. From the top, walk down and turn right. Take the **original left bend** and reflect it. Its 10 µm radius takes up 10 µm of each 13 µm leg, leaving two 3 µm straights. Each piece starts at its local origin and initially heads east, so we can place the next one at the previous one's exit.

```gdsf
c, start, end = pads()
mirror = start.mirror
left_bend, right_bend = original_pair
bend = left_bend if mirror else right_bend  # We want a right turn.
short = gf.c.straight(length=3, cross_section=xs)

tip = start
for piece in (short, bend, short):
    ref = c.add_ref(piece, *tip.center, angle=tip.angle, reflection=mirror)
    tip = ref["o2"]
    print(piece.function_name, "mirrored:", ref.mirrored, "ends at:", tip.center)

assert tip.center == end.center and tip.mirror != end.mirror
picture(c, corner=True)
```

### Does the SDK already do this?

Try the same corner in both directions with the SDK's `bends_and_straights` instead of the default sweep from example 1. Here we let it pick its own cells and inspect what actually landed, excluding the two pads. On the affected `main`, it already uses C: the **same +90° bend** in both directions, but all three pieces are reflected only on the return trip.

```gdsf
from gdsfactory._materializers import bends_and_straights

for backwards in (False, True):
    c, top, left = pads()
    p, q = (top, left) if backwards else (left, top)
    spine = gf.Spine([p.center, (18, 0), q.center], p, q)
    gf.route(c, spine, bends_and_straights)
    pieces = list(c.insts)[2:]
    print("Start mirror:", p.mirror, "→ piece mirrors:", [r.mirrored for r in pieces])
    print("Bend before placement:", pieces[1].cell.settings["angle"], "degrees")
    c.flatten(merge=True)
    print("Orange pieces:", len(c.get_polygons_points(by="tuple")[orange]))
```

## 6. What if the bends come in a box and we can't repaint them?

Look at the input port of each supplied bend. Does its stripe match the recipe the solution needs? A fixed cell can be rotated, but rotating it doesn't change which side its stripe is on **relative to its input**.

```gdsf
print("A and C: original left bend fits?", left_bend["o1"].cross_section == xs)
print("B: original right bend fits?", right_bend["o1"].cross_section == recipe)
```

| Top → left request | Build from | Bend | Orange pieces |
| --- | --- | --- | --- |
| Old rule | Top | Original right, 5 µm | 3 |
| **A** | Left | Original left, 10 µm | 1 |
| **B** | Top | Right with opposite stripe, 5 µm | 1 |
| **C** | Top | Original left, 10 µm, reflected | 1 |

**All three fix the stripe.** A builds from the other end. B needs a right bend with the stripe on the other side; if it can't rebuild the bend and you don't supply that version, it raises an error. C keeps the requested direction and the original cells, provided those cells may be reflected.

The difference is about **placing cells**. For a plain polygon sweep like example 1, all three can reverse the samples. We assumed compatible pads and one uniform profile. A stripe already painted on the wrong side of just one pad needs a different solution.

What if you place the pieces yourself? [Try the same stripe with `connect()`](asymmetric_connect.md). The `mirror=` argument there is not the same as `add_ref(reflection=...)`.
