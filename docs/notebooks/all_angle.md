# All-angle layout without cracks: a tutorial

*Generated from [`notebooks/all_angle.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/all_angle.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

GDS stores every coordinate as an integer on a 1 nm grid (1 dbu). Turn a waveguide by 30° and most of its vertices land between grid points, so they have to be rounded. Rounding **once** is harmless. Rounding **twice**, first in a child's own frame and again after the parent turns it, moves neighbouring vertices by different amounts, and two shapes that should touch miss each other by a fraction of a nanometre. Those gaps are called cracks.

The whole system exists to make every vertex round exactly once. It fits in a few sentences:

> **Four calls.** `add_ref` and `add_ref_off_grid`, `add_port` with an on-grid or an off-grid point.
>
> **The on-grid versions snap to the grid or bake into the cell. The off-grid versions keep things around with float, exact coordinates.**
>
> **A cell is off grid when it has off-grid ports or off-grid references.**
>
> **One exception: `connect` to an exact port is exact.** Joining a waveguide to an all-angle bend must not round the joint.
>
> **Off-grid references stay off grid at cell return, until the holder cell is placed on grid. Then the baking cascades, on the holder's return.**
>
> There is still an edge case: off-grid geometry without off-grid ports. That one is accepted.

The rest of this notebook takes those sentences one at a time and shows each in a few lines of code. Then it puts three levels of hierarchy together, and closes with an all-angle bundle, measured crack-free.

```gdsf
import itertools
import math
import tempfile
from functools import partial
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory._materializers import Spine, chain, place_bends, place_straights

# A disposable store outside the repository, never a project's `.gdsf`.
_work = tempfile.TemporaryDirectory(prefix="gdsf-all-angle-")
WORK = Path(_work.name)
gf.open_store(str(WORK / ".gdsf"))

OFF = 0.0004  # 0.4 nm: a point between two grid points
```

## 1. `add_ref`: snap or bake

A plain `add_ref` is the on-grid call. What it does depends on the placement it ends up with when the `@cell` returns, because `move`, `rotate` and `connect` can still change it after `add_ref`:

- **Manhattan** (multiples of 90°): the origin snaps to the grid and the child stays a reference.
- **Any other angle**: the child is **baked** into the cell. Its polygons are inlined, transformed exactly and rounded once, in this cell's frame.

```gdsf
@gf.cell
def snapped() -> gf.Component:
    c = gf.Component()
    c.add_ref(gf.components.straight(length=10), OFF, 0)
    return c


@gf.cell
def turned() -> gf.Component:
    c = gf.Component()
    c.add_ref(gf.components.straight(length=10), angle=30)
    return c


s, t = snapped(), turned()
print(
    "Manhattan add_ref:  references",
    len(s.insts),
    "| origin",
    s.insts[0].origin,
    "| off grid",
    s.off_grid,
)
print("30° add_ref:        references", len(t.insts), "| off grid", t.off_grid)
assert len(s.insts) == 1 and s.insts[0].origin == (0.0, 0.0)
assert len(t.insts) == 0 and not t.off_grid
```

The 0.4 nm offset was snapped away, and the turned straight became plain polygons. Neither cell is off grid: everything they hold is already on the grid.

## 2. `add_ref_off_grid`: keep it exact

`add_ref_off_grid` is the off-grid call. The reference stays a **live** reference with a float placement, nothing is rounded, and holding it makes the cell off grid.

```gdsf
@gf.cell
def kept() -> gf.Component:
    c = gf.Component()
    ref = c.add_ref_off_grid(gf.components.straight(length=10), angle=30)
    c.add_port("o1", port=ref.ports["o1"])
    c.add_port("o2", port=ref.ports["o2"])
    return c


k = kept()
print(
    "references", len(k.insts), "| off grid", k.off_grid, "| o2", k.ports["o2"].center
)
assert len(k.insts) == 1 and k.off_grid
```

`o2` sits at (8.660254…, 5.0) µm: the exact end of a 10 µm straight turned by 30°, not a rounded one.

## 3. `add_port`: a port is as exact as its point

A port added at an off-grid point, or re-exported from an exact port, keeps its float position. An off-grid port makes the cell off grid. A port on the grid changes nothing.

All-angle components work this way. `bend_euler_all_angle` is drawn on the grid, but its `o2` port is at the exact end of a 37° arc, so the bend is off grid.

```gdsf
on = gf.Component("port_on_grid")
on.add_port("o1", 1.0, 0.0, 0, "strip")

off = gf.Component("port_off_grid")
off.add_port("o1", OFF, 0.0, 0, "strip")

bend = gf.components.bend_euler_all_angle(angle=37)

print("port at (1, 0):      off grid", on.off_grid)
print("port at (0.0004, 0): off grid", off.off_grid, "| center", off.ports["o1"].center)
print("37° all-angle bend:  off grid", bend.off_grid, "| o2", bend.ports["o2"].center)
assert not on.off_grid and off.off_grid and bend.off_grid
```

## 4. The exception: `connect` to an exact port is exact

Most of the time you place a waveguide with a plain `add_ref` and then `connect` it. If it is connected to an exact port, snapping its origin would open a gap at that joint: a crack. So a reference connected to an exact port becomes exact itself, as if you had used `add_ref_off_grid`. You don't have to remember to.

```gdsf
c = gf.Component("bend_then_straight")
b = c.add_ref(bend)
w = c.add_ref(gf.components.straight(length=5))
w.connect("o1", b.ports["o2"])

print("bend o2    ", b.ports["o2"].center)
print("straight o1", w.ports["o1"].center)
print("off grid   ", c.off_grid)
assert w.ports["o1"].center == b.ports["o2"].center and c.off_grid
```

The two ports coincide to the last bit. Connecting to an **on-grid** port is ordinary: the reference snaps as in section 1.

## 5. When does baking happen? Three levels: G, P, C

Take three cells: a **child** C, a **parent** P that places C, and a **grandparent** G that places P. Every holder runs the same rule when its `@cell` returns:

1. A plain off-grid `add_ref` (section 1) is baked into the holder now, and rounded once.
2. An exact reference (`add_ref_off_grid` or a `connect` to an exact port) stays **live**, and the holder is off grid.
3. When a holder places an off-grid cell **on grid**, that cell's live references are baked, rounding once, into its own stored cell. The holder keeps a plain reference to it, so the hierarchy survives.
4. A holder that places an off-grid cell **exactly** is off grid itself, so the question moves one level up. The baking cascades until a holder places it on grid, or until `write_gds`, because GDS cannot hold an off-grid reference.

`place` below is the only thing that varies. Each level places its child one of four ways:

| Mode | Call | Section |
| --- | --- | --- |
| `grid` | `add_ref` at the origin | 1 |
| `snap` | `add_ref` 0.4 nm off grid, so it snaps | 1 |
| `exact` | `add_ref_off_grid` 0.4 nm off grid | 2 |
| `rot30` | `add_ref` turned by 30°, so it bakes | 1 |

C is either an ordinary straight (`grid`) or a 37° all-angle bend (`exact`). P may **export** C's ports.

```gdsf
MODES = ["grid", "snap", "exact", "rot30"]


def leaf(kind: str) -> gf.Component:
    if kind == "grid":
        return gf.components.straight(length=10)
    return gf.components.bend_euler_all_angle(angle=37)


def place(holder: gf.Component, child: gf.Component, mode: str) -> "gf.Instance":
    if mode == "grid":
        return holder.add_ref(child)
    if mode == "snap":
        return holder.add_ref(child, OFF, 0)
    if mode == "exact":
        return holder.add_ref_off_grid(child, OFF, 0)
    return holder.add_ref(child, angle=30)


@gf.cell
def P(c_kind: str, p_mode: str, export: bool) -> gf.Component:
    c = gf.Component()
    ref = place(c, leaf(c_kind), p_mode)
    if export:
        for port in ref.ports:
            c.add_port(port.name, port=port)
    return c


@gf.cell
def G(
    c_kind: str, p_mode: str, export: bool, g_mode: str, connect: bool
) -> gf.Component:
    c = gf.Component()
    ref = place(c, P(c_kind, p_mode, export), g_mode)
    if connect:
        w = c.add_ref(gf.components.straight(length=5))
        w.connect("o1", list(ref.ports)[-1])
    return c


def refs(c: gf.Component) -> list[str]:
    return [inst.cell.name.split("_")[0] for inst in c.insts]
```

### P: does it keep C, and is it off grid?

Read each row against the rules: P bakes C only for `rot30`. P is off grid when it keeps C exactly, or when it exports an exact port (an all-angle C, or any C after a 30° turn).

```gdsf
print(f"{'C':6} {'P places C':11} {'export':7} {'P keeps C':10} {'P off grid'}")
for c_kind, p_mode, export in itertools.product(
    ["grid", "exact"], MODES, [False, True]
):
    p = P(c_kind, p_mode, export)
    print(f"{c_kind:6} {p_mode:11} {export!s:7} {bool(p.insts)!s:10} {p.off_grid}")
```

### G: what survives as a reference

Now fix P as an off-grid cell (all-angle C, placed exactly, ports exported) and vary only how G places it. `W` is a straight that G connects to one of P's exact ports.

```gdsf
print(
    f"{'G places P':11} {'G refs':8} {'G off grid':11} {'G refs with W':18} {'off grid with W'}"
)
for g_mode in MODES:
    plain = G("exact", "exact", True, g_mode, False)
    with_w = G("exact", "exact", True, g_mode, True)
    print(
        f"{g_mode:11} {str(refs(plain)):8} {plain.off_grid!s:11} {str(refs(with_w)):18} {with_w.off_grid}"
    )
```

- `grid` and `snap`: G keeps a plain reference to P's stored cell (rule 3). G is not off grid, because nothing it holds is exact.
- `exact`: P stays live inside G, and G is off grid (rule 4). The bake moves up to whoever places G.
- `rot30`: G turns P with a plain `add_ref`, so P is baked into G (rule 1).
- With `W`: W connects to an exact port, so it is exact (section 4) and G is off grid in every row.

P is stored once, whoever holds it. A G that places P on grid and a G′ that places it exactly can coexist: G references P's stored cell, and G′ inlines a flat copy of it from the exact points.

### Rounding once, and the edge case

A stored cell that is off grid keeps its exact points, so a holder that later bakes it rounds each vertex once. A cell that is **not** off grid only has its rounded points. A holder that turns it bakes those already-rounded points and rounds them again.

That is the accepted edge case: **off-grid geometry without off-grid ports**. The table compares G's polygons with and without P exporting its ports, which is what makes P off grid, in nm.

```gdsf
def points(c: gf.Component) -> list[tuple[float, float]]:
    return [
        pt
        for polys in c.get_polygons_points().values()
        for poly in polys
        for pt in poly
    ]


def max_gap_nm(a: gf.Component, b: gf.Component) -> float:
    pa, pb = points(a), points(b)
    return 1000 * max(min(math.dist(p, q) for q in pb) for p in pa)


gaps = {}
for c_kind, p_mode, g_mode in itertools.product(
    ["grid", "exact"], MODES, ["exact", "rot30"]
):
    gap = max_gap_nm(
        G(c_kind, p_mode, False, g_mode, False), G(c_kind, p_mode, True, g_mode, False)
    )
    gaps[c_kind, p_mode, g_mode] = gap
    print(f"C {c_kind:6} P places C {p_mode:6} G places P {g_mode:6} -> {gap:.2f} nm")

assert all(gap == 0 for (_, p_mode, _), gap in gaps.items() if p_mode != "rot30")
assert all(gap <= 1.415 for gap in gaps.values())
```

Only the `rot30` rows differ. P turned C with a plain `add_ref`, so C was baked into P at P's return. Without an export, P has no off-grid port and is not off grid, so its exact points are dropped when it is stored. G then turns P and rounds them a second time, by at most √2 ≈ 1.41 nm.

In practice this stays rare. An all-angle component exports its exact ports, so it is off grid and rounds once. Hitting the edge case needs a cell that turns its contents but exposes no off-grid port.

## 6. Putting it together: an all-angle bundle, measured

The layout: three straights on the left, three straights moved to (150, 60 + 10i) and turned by 30° about the origin, joined by one all-angle bundle. It is built twice: with `route_bundle_all_angle`, and with materializers only (`gf.Spine` + `gf.route` + `place_bends` / `place_straights`).

`measure` writes the cell to GDS, reads it back, merges layer (1, 0), and takes the smallest edge-to-edge distance between every pair of merged polygons, in dbu:

- distance **0**: the polygons touch and count as one **region**;
- distance **above 0 and below 5 dbu**: a **crack**.

A clean bundle of three routes is **3 regions and 0 cracks**. Any extra region is a crack splitting a route.

```gdsf
import gdsfactory as gf

LAYER = (1, 0)
CRACK_DBU = 5  # spaces narrower than 5 dbu count as cracks


def _seg_dist(
    points: "np.ndarray", a: "np.ndarray", b: "np.ndarray"
) -> "tuple[float, np.ndarray]":
    # Smallest distance from any of `points` to the segments a[i] -> b[i].
    ab = b - a
    t = ((points[:, None, :] - a[None]) * ab[None]).sum(-1)
    t = np.clip(t / np.maximum((ab * ab).sum(-1), 1e-30)[None], 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((points[:, None, :] - nearest) ** 2).sum(-1))
    i = np.unravel_index(d.argmin(), d.shape)[0]
    return d.min(), points[i]


def _gap(p: "np.ndarray", q: "np.ndarray") -> "tuple[float, np.ndarray]":
    # Edge-to-edge distance between two polygons (dbu) and where it occurs (dbu).
    d1, w1 = _seg_dist(p, q, np.roll(q, -1, 0))
    d2, w2 = _seg_dist(q, p, np.roll(p, -1, 0))
    return (d1, w1) if d1 <= d2 else (d2, w2)


def measure(
    label: str, c: "gf.Component"
) -> tuple[int, list[tuple[float, tuple[float, ...]]]]:
    path = WORK / f"{c.name}.gds"
    c.write_gds(path)
    polys = gf.import_gds(path).get_polygons_points(merge=True, layer=LAYER)
    polys = [np.round(np.asarray(p, dtype=float) * 1000) for p in polys]  # µm -> dbu

    parent = list(range(len(polys)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    cracks = []
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            d, where = _gap(polys[i], polys[j])
            if d == 0:
                parent[root(i)] = root(j)
            elif d < CRACK_DBU:
                cracks.append(
                    (
                        round(float(d), 3),
                        tuple(round(float(v) / 1000, 3) for v in where),
                    )
                )
    regions = len({root(i) for i in range(len(polys))})
    print(
        f"{label}: {regions} regions ({len(polys)} merged polygons), {len(cracks)} cracks"
    )
    for d, where in cracks:
        print(f"    {d} dbu near {where} µm")
    return regions, cracks
```

### With `route_bundle_all_angle`

```gdsf
import gdsfactory as gf
import gdsfactory.typings as gt


def bundle_route(bend: str) -> "gf.Component":
    c = gf.Component(f"bundle_route_{bend}")
    for i in range(3):
        a = c << gf.components.straight(length=10)
        a.move((0, 10 * i))
        b = c << gf.components.straight(length=10)
        b.dmove((150, 60 + 10 * i))
        b.rotate(30)
        c.add_port(f"a{i}", port=a.ports["o2"])
        c.add_port(f"b{i}", port=b.ports["o1"])
    gf.routing.route_bundle_all_angle(
        c,
        [c.ports[f"a{i}"] for i in range(3)],
        [c.ports[f"b{i}"] for i in range(3)],
        bend=bend,
        cross_section="strip",
    )
    return c


bundles = {
    bend: bundle_route(bend)
    for bend in [
        "bend_euler_all_angle",
        "bend_circular_all_angle",
        "bend_topic_all_angle",
    ]
}
bundles["bend_euler_all_angle"]
```

```gdsf
for bend, c in bundles.items():
    regions, cracks = measure(bend, c)
    assert regions == 3 and not cracks, (bend, regions, cracks)
```

### With materializers only

The same six straights, but no `route_bundle_all_angle`. Each route is a hand-written spine: out of the start port, a corner 15 µm along it, a corner 10 µm back from the end port, then the end port. `place_bends` puts an all-angle bend at each corner, sized by the signed turn, and `place_straights` fills the rest with all-angle straights. Both write exact references (`off_grid=True`), so every joint is exact.

```gdsf
import gdsfactory as gf


def ends(name: str) -> "tuple[gf.Component, list[tuple[gf.Port, gf.Port]]]":
    c = gf.Component(name)
    pairs = []
    for i in range(3):
        a = c << gf.components.straight(length=10)
        a.move((0, 10 * i))
        b = c << gf.components.straight(length=10)
        b.dmove((150, 60 + 10 * i))
        b.rotate(30)
        pairs.append((a.ports["o2"], b.ports["o1"]))
    return c, pairs


def spine(
    p1: gf.Port,
    p2: gf.Port,
    out: float = 15.0,
    back: float = 10.0,
) -> "gf.Spine":
    a0, b0 = np.array(p1.center), np.array(p2.center)
    da = np.array(
        [np.cos(np.radians(p1.orientation)), np.sin(np.radians(p1.orientation))]
    )
    db = np.array(
        [np.cos(np.radians(p2.orientation)), np.sin(np.radians(p2.orientation))]
    )
    return Spine(np.array([a0, a0 + out * da, b0 + back * db, b0]), p1, p2)


def materialized(bend: "gt.ComponentFactory") -> "gf.Component":
    c, pairs = ends(f"materialized_{bend.__name__}")
    materializer = chain(
        partial(
            place_bends,
            bend=lambda turn: bend(angle=turn, cross_section="strip"),
            off_grid=True,
        ),
        partial(
            place_straights, straight=gf.components.straight_all_angle, off_grid=True
        ),
    )
    gf.route(c, [spine(p1, p2) for p1, p2 in pairs], materializer)
    return c


routed = {
    bend.__name__: materialized(bend)
    for bend in [
        gf.components.bend_euler_all_angle,
        gf.components.bend_circular_all_angle,
    ]
}
routed["bend_euler_all_angle"]
```

```gdsf
for name, c in routed.items():
    regions, cracks = measure(name, c)
    assert regions == 3 and not cracks, (name, regions, cracks)
```

Both paths are clean for the same reason: references and ports carry exact coordinates, so no router has to do anything special. The materializer path relies on one more detail: with `off_grid=True`, `place_straights` gives each straight its exact span length. A length snapped to 1 nm would leave the far end up to half a dbu short of its port, which is enough to round to a crack.

## Cheat sheet

| You write | Ends up | Holder off grid? |
| --- | --- | --- |
| `add_ref`, Manhattan | origin snapped, stays a reference | no |
| `add_ref`, any other angle | baked at `@cell` return, rounded once | no |
| `add_ref_off_grid` | live reference, exact | yes |
| `ref.connect(...)` to an exact port | live reference, exact | yes |
| `add_port` at an off-grid point, or from an exact port | exact port | yes |
| an off-grid cell placed on grid | its live references are baked into its own stored cell | no |
| an off-grid cell placed exactly | stays live, the holder takes over the question | yes |
| `write_gds` | everything still off grid is baked, rounded once | — |

Every row rounds a vertex at most once, except the edge case: a cell whose geometry is off grid but whose ports are not, turned by its holder (≤ 1.41 nm).
