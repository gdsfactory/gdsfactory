# What does `mirror=True` mean in `connect()`?

Take two identical toy roads. Each has a **blue lane** and an **orange stripe**. Hold one still and move the other until their ends touch. Did the stripes meet too?

No router here. `moving.connect("o1", fixed["o2"])` means **move the first piece** so its `o1` faces the fixed piece's `o2`. We'll try changing just one thing at a time.

This is a diagnostic, not a rule for every release. The observations below are for gdsfactory10 [at d9e40ab4](https://github.com/gdsfactory/gdsfactory/tree/d9e40ab4c). Run the cells to test your installed SDK. The [routing notebook](asymmetric_routing_eli5.md) uses the same road, but you can start here.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf

store = tempfile.TemporaryDirectory()
gf.open_store(str(Path(store.name) / "store"))
blue, orange = (1, 0), (2, 0)
xs = gf.CrossSection("road", [(blue, -0.4, 0.4), (orange, 0.8, 1.6)], domain="optical")
road = gf.c.straight(length=5, cross_section=xs)

for name in ("o1", "o2"):
    p = road[name]
    print(
        name,
        "points at",
        p.angle,
        "degrees, mirror:",
        p.mirror,
        "same recipe:",
        p.cross_section == xs,
    )
```

## Three things with similar names

- `port.mirror` tells you which side the stripe is on **looking out of that end**. Looking west from `o1` and east from `o2` gives opposite answers for the very same stripe.
- `mirror=` is an **instruction** to `connect()`. On this build it toggles the reflection the placement would otherwise use.
- `moving.mirrored` tells you **what actually happened** to the whole piece.

Here's a tiny test bench. Start fresh each time so a previous flip can't affect the next experiment. Count the orange pieces **after** merging shapes that touch. One is good; two means there's a break.

```gdsf
views = {
    "layer_views": {
        "Lane": {"layer": blue, "fill_color": "#42b9ff", "frame_color": "#42b9ff"},
        "Stripe": {"layer": orange, "fill_color": "#ffac3d", "frame_color": "#ffac3d"},
    }
}


def pair() -> tuple[gf.Component, gf.Instance, gf.Instance]:
    c = gf.Component()
    return c, c << road, c << road


def inspect_join(c: gf.Component, moving: gf.Instance) -> bytes:
    print("Moving piece reflected:", moving.mirrored)
    c.flatten(merge=True)
    shapes = c.get_polygons_points(by="tuple")
    print("Blue pieces:", len(shapes[blue]), " Orange pieces:", len(shapes[orange]))
    return gf.plot(c, width=440, height=170, layer_views=views)
```

## 1. Add a piece on the right

Put the moving piece's left end (`o1`) against the fixed piece's right end (`o2`). Both stripes start below the lane. Sliding the new piece to the right is enough.

```gdsf
c, fixed, moving = pair()
moving.connect("o1", fixed["o2"])
inspect_join(c, moving)
```

## 2. Add the same piece on the left

Now use the moving piece's right end (`o2`) and the fixed piece's left end (`o1`). We should only need to slide the piece to the left. **Should swapping the ends break the stripe?**

```gdsf
c, fixed, moving = pair()
moving.connect("o2", fixed["o1"])
inspect_join(c, moving)
```

On the reference build the blue lane joins, but the orange stripe breaks. The fixed `o1` carries a mirror, and this build reflected the moving piece. **Try toggling that decision** with `mirror=True`.

```gdsf
c, fixed, moving = pair()
moving.connect("o2", fixed["o1"], mirror=True)
inspect_join(c, moving)
```

Here `mirror=True` left the moving piece **unreflected**. The two flips canceled.

## 3. Join two left ends

Keep the same fixed `o1`, but attach the moving `o1` this time. Imagine rotating a paper road half a turn: its left end now points right, but the stripe is above the lane. We **do** need a reflection as well as a rotation. Does `connect()` already supply it?

```gdsf
c, fixed, moving = pair()
moving.connect("o1", fixed["o1"])
inspect_join(c, moving)
```

On the reference build it does. Now add the explicit instruction from the original gdsfactory10 rc1 slide. What happens when we toggle a reflection we actually wanted?

```gdsf
c, fixed, moving = pair()
moving.connect("o1", fixed["o1"], mirror=True)
inspect_join(c, moving)
```

## 4. Check every pair instead of memorizing a workaround

For these two fresh roads, **equal port flags before placement mean the moving piece needs a reflection**. Opposite flags mean it doesn't. Why? Once the ports face each other, they look in opposite directions. A continuous stripe must be on one's left and the other's right.

That's a prediction about the **final placement**, not the keyword. Let's compare it with the actual placement and the actual paint. `need` and `got` refer to reflection of the moving piece.

```gdsf
print("moving → fixed  mirror=   need   got    orange pieces")
for src in ("o1", "o2"):
    for dst in ("o1", "o2"):
        for toggle in (False, True):
            c, fixed, moving = pair()
            need = moving[src].mirror == fixed[dst].mirror
            moving.connect(src, fixed[dst], mirror=toggle)
            got = moving.mirrored
            c.flatten(merge=True)
            count = len(c.get_polygons_points(by="tuple")[orange])
            print(
                f"  {src}   →  {dst}     {toggle!s:5}   {need!s:5}  {got!s:5}  {count}"
            )
```

## What changed since the slide?

The rc1 slide described **explicit permission to flip**: leave unlike ends alone, ask for `mirror=True` for `o1` onto `o1`. The [reference implementation of `connect_instance`](https://github.com/gdsfactory/gdsfactory/blob/d9e40ab4c/crates/gdsf-sdk/src/component.rs#L2459-L2479) instead uses the fixed port's mirror for these asymmetric roads, ignores the moving port's own flag, and toggles the result with `mirror=`. That distinction matters even when neither piece has ever been moved.

| Moving → fixed | Final reflection needed | rc1 slide: `mirror=` | Reference build: `mirror=` that joins the stripe |
| --- | --- | --- | --- |
| `o1` → `o2` | No | False | False |
| `o2` → `o1` | No | False | True |
| `o1` → `o1` | Yes | True | False |
| `o2` → `o2` | Yes | Not shown | True |

**Why did Solution C work in the other notebook?** It always placed a fresh piece starting at `o1`. Here we can choose *either* end. Looking only at the fixed port can't distinguish example 2 from example 3. They have the same target but need opposite final reflections.

These results are for identical asymmetric straights starting unreflected. Don't turn the keyword column into a general rule for other SDK versions, already reflected instances, or different profiles. Check the stripe, not just the center line.
