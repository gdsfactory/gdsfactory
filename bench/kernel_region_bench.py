"""Compare gdsfactory._gdsf.kernel Region operations with public KLayout.

Requires an environment with `klayout` and an editable gdsfactory10 build,
for example the temporary oracle venv described in the kernel work log:
    /tmp/gdsf-oracle/venv/bin/python bench/kernel_region_bench.py
The script never inspects KLayout source; it only exercises the public
Python API as an oracle/benchmark target.
"""

# ruff: noqa: ANN001, ANN201, ANN202
import random
import time

import klayout.db as db
from gdsfactory._gdsf import kernel as K


def make_boxes(n, seed=1):
    rng = random.Random(seed)
    boxes = []
    for _ in range(n):
        x = rng.randint(0, 10000)
        y = rng.randint(0, 10000)
        w = rng.randint(20, 400)
        h = rng.randint(20, 400)
        boxes.append((x, y, x + w, y + h))
    return boxes


def kl_region(boxes):
    r = db.Region()
    for x0, y0, x1, y1 in boxes:
        r.insert(db.Box(x0, y0, x1, y1))
    return r


def my_region(boxes):
    r = K.Region()
    for x0, y0, x1, y1 in boxes:
        r.insert(K.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
    return r


def bench_pair(name, kfn, mfn, reps=3):
    def run(fn):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t) / reps * 1000

    kt = run(kfn)
    mt = run(mfn)
    print(
        f"{name:32s} kl {kt:8.2f} ms   my {mt:8.2f} ms   ratio {mt / kt if kt else 0:5.2f}x"
    )


boxes = make_boxes(500)
boxes2 = [(x + 200, y + 100, x1 + 200, y1 + 100) for x, y, x1, y1 in boxes]
kl1 = kl_region(boxes)
my1 = my_region(boxes)
kl2 = kl_region(boxes2)
my2 = my_region(boxes2)
klm = kl1.merged()
mym = my1.merged()
klm2 = kl2.merged()
mym2 = my2.merged()
print("counts merged", klm.count(), mym.count())

bench_pair("construct 500 boxes", lambda: kl_region(boxes), lambda: my_region(boxes))
bench_pair(
    "merge 500",
    lambda: (kl1.merged().count(), kl1.merged().area()),
    lambda: (my1.merged().count(), my1.merged().area()),
)
bench_pair("area merged 500", lambda: klm.area(), lambda: mym.area(), 5)
bench_pair("bbox merged 500", lambda: klm.bbox(), lambda: mym.bbox(), 5)
bench_pair("union 500+500", lambda: klm | klm2, lambda: mym | mym2)
bench_pair("intersection 500+500", lambda: klm & klm2, lambda: mym & mym2)
bench_pair("difference 500+500", lambda: klm - klm2, lambda: mym - mym2)
bench_pair("xor 500+500", lambda: klm ^ klm2, lambda: mym ^ mym2)
bench_pair("sized +20 500", lambda: klm.sized(20, 2), lambda: mym.sized(20, 2), 2)
bench_pair(
    "rounded_corners n16",
    lambda: klm.rounded_corners(20, 20, 16),
    lambda: mym.rounded_corners(20, 20, 16),
    2,
)
bench_pair("edges 500", lambda: klm.edges(), lambda: mym.edges())
bench_pair(
    "width_check 500 d=10", lambda: klm.width_check(10), lambda: mym.width_check(10), 2
)
bench_pair(
    "space_check 500 d=10", lambda: klm.space_check(10), lambda: mym.space_check(10), 1
)
klx = kl_region(boxes[:100]).merged()
myx = my_region(boxes[:100]).merged()
bench_pair(
    "width_check 100 d=10", lambda: klx.width_check(10), lambda: myx.width_check(10), 2
)
bench_pair(
    "space_check 100 d=10", lambda: klx.space_check(10), lambda: myx.space_check(10), 2
)
bench_pair(
    "inside 100 boxes",
    lambda: klx.inside(klx.moved(10, 10)),
    lambda: myx.inside(myx.moved(10, 10)),
    2,
)
bench_pair(
    "rasterize 100 100x100",
    lambda: klx.rasterize(db.Point(0, 0), db.Vector(100, 100), 100, 100),
    lambda: myx.rasterize((0, 0), (100.0, 100.0), 100, 100),
    2,
)
bench_pair(
    "minkowski edge 100",
    lambda: klx.minkowski_sum(db.Edge(db.Point(0, 0), db.Point(5, 0))),
    lambda: myx.minkowski_sum(K.Edge((0, 0), (5, 0))),
    2,
)
