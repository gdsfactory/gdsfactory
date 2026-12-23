# What does `mirror=True` mean in `connect()`?

Take two identical toy roads. Each has a **blue lane** and an **orange stripe**. Hold one still and move the other until their ends touch. Did the stripes meet too?

`moving.connect("o1", fixed["o2"])` moves the first piece so its `o1` faces the fixed piece's `o2`. By default, gdsfactory10 **keeps the moving piece's current reflection**. Ask for `mirror=True` to **toggle** it. If the stripes would miss, the call stops before moving the piece.

Let's try both ends of the same road. The [routing notebook](asymmetric_routing_eli5.md) uses the same paint, but you can start here.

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
- `moving.mirrored` tells you whether the **whole piece** is reflected.
- `mirror=` tells `connect()` whether to **change** that reflection. The fixed port's flag isn't an instruction to flip anything.

When two ports face each other, one's left is the other's right. So for the **same asymmetric profile**, their **final** `port.mirror` flags must be **opposite**. That's the handedness check.

Here's a tiny test bench. Start fresh each time and merge shapes that touch. A good join makes **one blue piece and one orange piece**.

```gdsf
views = gf.technology.LayerViews()
views.add_layer_view("Lane", blue, color="#42b9ff")
views.add_layer_view("Stripe", orange, color="#ffac3d")


def pair() -> tuple[gf.Component, gf.Instance, gf.Instance]:
    c = gf.Component()
    fixed, moving = c << road, c << road
    moving.move((0, 10))
    return c, fixed, moving


def inspect_join(c: gf.Component, moving: gf.Instance) -> bytes:
    print("Moving piece reflected:", moving.mirrored)
    c.flatten(merge=True)
    shapes = c.get_polygons_points(by="tuple")
    print("Blue pieces:", len(shapes[blue]), " Orange pieces:", len(shapes[orange]))
    assert len(shapes[blue]) == len(shapes[orange]) == 1
    return gf.plot(c, width=440, height=170, layer_views=views)
```

## 1. Add a piece on the right

Put the moving piece's left end (`o1`) against the fixed piece's right end (`o2`). Their flags are already opposite. Slide the piece into place without flipping it.

```gdsf
c, fixed, moving = pair()
moving.connect("o1", fixed["o2"])
inspect_join(c, moving)
```

## 2. Add the same piece on the left

Swap ends. The fixed port is now `o1`, with `mirror=True`. Does that make the moving piece flip?

```gdsf
c, fixed, moving = pair()
moving.connect("o2", fixed["o1"])
inspect_join(c, moving)
```

**No.** The flags are still opposite. If we ask for an extra flip, they'd become equal. Let's catch the `ValueError` and check that the moving piece stayed exactly where we left it.

```gdsf
def pose(ref: gf.Instance) -> tuple[tuple[float, float], float, bool]:
    return ref["o1"].center, ref.angle, ref.mirrored


c, fixed, moving = pair()
before = pose(moving)
try:
    moving.connect("o2", fixed["o1"], mirror=True)
except ValueError as error:
    assert "handedness" in str(error)
    print(error)
else:
    raise AssertionError("The extra flip should have been rejected")
assert pose(moving) == before
print("Still at:", pose(moving))
```

## 3. Join two left ends

Keep the same fixed `o1`, but attach the moving `o1` this time. Imagine rotating a paper road half a turn: its left end now points right, but the stripe is above the lane. Both flags are `True`. **Rotation alone can't fix that.**

```gdsf
c, fixed, moving = pair()
before = pose(moving)
try:
    moving.connect("o1", fixed["o1"])
except ValueError as error:
    assert "handedness" in str(error)
    print(error)
else:
    raise AssertionError("Two equal flags should have been rejected")
assert pose(moving) == before
```

Now ask for the flip explicitly. We can retry on the **same** moving piece. Its `o1` flag changes to `False`, opposite the fixed `o1`.

```gdsf
moving.connect("o1", fixed["o1"], mirror=True)
print("Facing flags:", moving["o1"].mirror, fixed["o1"].mirror)
inspect_join(c, moving)
```

## 4. Check all eight cases

Two moving ends × two fixed ends × two instructions. For each fresh pair, predict the moving port's flag **after** the requested toggle. If it matches the fixed flag, expect a rejection, not a broken road. Otherwise count the actual orange pieces.

| Moving → fixed | Default (`mirror=False`) | `mirror=True` |
| --- | --- | --- |
| `o1` → `o1` | Reject | Join reflected |
| `o1` → `o2` | Join unreflected | Reject |
| `o2` → `o1` | Join unreflected | Reject |
| `o2` → `o2` | Reject | Join reflected |

Let's check those predictions against the actual placements.

```gdsf
print("moving → fixed  mirror=  result       reflected  orange pieces")
for src in ("o1", "o2"):
    for dst in ("o1", "o2"):
        for toggle in (False, True):
            c, fixed, moving = pair()
            before = pose(moving)
            final_flag = moving[src].mirror ^ toggle
            compatible = final_flag != fixed[dst].mirror
            row = f"  {src}   →  {dst}     {toggle!s:5}"
            try:
                moving.connect(src, fixed[dst], mirror=toggle)
            except ValueError as error:
                assert "handedness" in str(error) and not compatible
                assert pose(moving) == before
                print(row, "  rejected       —          —")
            else:
                assert compatible and moving[src].mirror == final_flag
                assert moving.mirrored == toggle  # Started unreflected.
                reflected = moving.mirrored
                c.flatten(merge=True)
                count = len(c.get_polygons_points(by="tuple")[orange])
                assert count == 1
                print(row, f"  joined       {reflected!s:5}        {count}")
```

## 5. What if the piece is already flipped?

Turn the moving road over **before** connecting. Now two `o1` ends have opposite flags. The default should keep the reflection. In a second pair, `mirror=True` should turn the piece **back over** to join unlike ends.

```gdsf
for dst, toggle in (("o1", False), ("o2", True)):
    c, fixed, moving = pair()
    moving.mirror_y()
    assert moving.mirrored
    if toggle:
        moving.connect("o1", fixed[dst], mirror=True)
    else:
        moving.connect("o1", fixed[dst])
    print(f"mirror={toggle} → reflected: {moving.mirrored}")
    assert moving.mirrored != toggle
    assert moving["o1"].mirror != fixed[dst].mirror
    c.flatten(merge=True)
    assert len(c.get_polygons_points(by="tuple")[orange]) == 1
```

**Keep or toggle, then check the two facing flags.** Don't memorize a rule about port names. With `connect()` you choose the flip. When you [route between two fixed pads](asymmetric_routing_eli5.md), the materializer reads their ports and orients the new pieces for you.
