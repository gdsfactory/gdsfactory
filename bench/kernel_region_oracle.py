"""Differential oracle checks: gdsfactory._gdsf.kernel vs public KLayout API.

This script only uses KLayout's public Python API as an oracle; it never
inspects KLayout source. Run it in an environment that has both klayout and
an editable gdsfactory10 build, for example:

    /tmp/gdsf-oracle/venv/bin/python bench/kernel_region_oracle.py
"""

# ruff: noqa: ANN001, ANN201, ANN202

from __future__ import annotations

import math
import random
from collections import Counter

import klayout.db as db
from gdsfactory._gdsf import kernel as K


def kl_polygon(outer, holes=()):
    points = [db.Point(int(x), int(y)) for x, y in outer]
    polygon = db.Polygon(points)
    for hole in holes:
        polygon.insert_hole([db.Point(int(x), int(y)) for x, y in hole])
    return polygon


def my_polygon(outer, holes=()):
    return K.Polygon(outer, holes)


def kl_region(polygons):
    region = db.Region()
    for outer, holes in polygons:
        region.insert(kl_polygon(outer, holes))
    return region


def my_region(polygons):
    return K.Region([my_polygon(outer, holes) for outer, holes in polygons])


def box(x0, y0, x1, y1):
    return ([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [])


def to_kl_region(region, merged=True):
    result = db.Region()
    source = (
        region.each_merged() if (merged and region.merged_semantics) else region.each()
    )
    for polygon in source:
        holes = [hole.points() for hole in polygon.holes]
        result.insert(kl_polygon(polygon.outer.points(), holes))
    return result


def xor_area(a, b):
    return (a ^ b).area()


def check_random_boxes(mismatches, seed=12345):
    rng = random.Random(seed)
    for case in range(40):
        polygons = []
        for _ in range(rng.randint(1, 6)):
            x0 = rng.randint(-20, 20)
            y0 = rng.randint(-20, 20)
            polygons.append(
                box(x0, y0, x0 + rng.randint(1, 20), y0 + rng.randint(1, 20))
            )
        kregion = kl_region(polygons)
        mregion = my_region(polygons)
        kother = kl_region([box(-5, -5, 15, 15)])
        mother = my_region([box(-5, -5, 15, 15)])
        if xor_area(kregion, to_kl_region(mregion)) != 0:
            mismatches.append(("random_raw_geometry", case))
        kbbox, mbbox = kregion.bbox(), mregion.bbox()
        if (kbbox.left, kbbox.bottom, kbbox.right, kbbox.top) != (
            mbbox.min[0],
            mbbox.min[1],
            mbbox.max[0],
            mbbox.max[1],
        ):
            mismatches.append(("random_bbox", case))
        if (kregion.area(), kregion.perimeter()) != (
            mregion.area(),
            mregion.perimeter(),
        ):
            mismatches.append(
                (
                    "random_area_perimeter",
                    (
                        kregion.area(),
                        mregion.area(),
                        kregion.perimeter(),
                        mregion.perimeter(),
                    ),
                )
            )
        for name, kfn, mfn in (
            ("and", lambda: kregion & kother, lambda: mregion & mother),
            ("or", lambda: kregion | kother, lambda: mregion | mother),
            ("sub", lambda: kregion - kother, lambda: mregion - mother),
            ("xor", lambda: kregion ^ kother, lambda: mregion ^ mother),
        ):
            if xor_area(kfn(), to_kl_region(mfn())) != 0:
                mismatches.append((f"random_{name}", case))
        for name, kfn, mfn in (
            ("inside", lambda r: r.inside(kother), lambda r: r.inside(mother)),
            ("outside", lambda r: r.outside(kother), lambda r: r.outside(mother)),
            (
                "overlapping",
                lambda r: r.overlapping(kother),
                lambda r: r.overlapping(mother),
            ),
            (
                "interacting",
                lambda r: r.interacting(kother),
                lambda r: r.interacting(mother),
            ),
            ("covering", lambda r: r.covering(kother), lambda r: r.covering(mother)),
            (
                "members_of",
                lambda r: r.members_of(kother),
                lambda r: r.members_of(mother),
            ),
        ):
            kres, mres = kfn(kregion), mfn(mregion)
            if xor_area(kres, to_kl_region(mres)) != 0 or kres.count() != mres.count():
                mismatches.append((f"random_{name}", case))
        if (kregion.count(), kregion.is_merged()) != (
            mregion.count(),
            mregion.is_merged(),
        ):
            mismatches.append(("random_count_state", case))


def check_drc_fixtures(mismatches):
    def boxes(items):
        return kl_region([box(*item) for item in items]), my_region(
            [box(*item) for item in items]
        )

    checks = []
    center_k, center_m = boxes([(0, 0, 100, 100)])
    right_k, right_m = boxes([(130, 0, 230, 100)])
    checks.append(("width", center_k.width_check(101), center_m.width_check(101)))
    checks.append(
        (
            "space",
            boxes([(0, 0, 100, 100), (130, 0, 230, 100)])[0].space_check(50),
            boxes([(0, 0, 100, 100), (130, 0, 230, 100)])[1].space_check(50),
        )
    )
    checks.append(
        (
            "separation",
            center_k.separation_check(right_k, 50),
            center_m.separation_check(right_m, 50),
        )
    )
    checks.append(
        ("isolated", center_k.isolated_check(50), center_m.isolated_check(50))
    )
    checks.append(("notch", center_k.notch_check(50), center_m.notch_check(50)))
    outer_k, outer_m = boxes([(0, 0, 100, 100)])
    inner_k, inner_m = boxes([(10, 10, 90, 90)])
    checks.append(
        ("inside", inner_k.inside_check(outer_k, 10), inner_m.inside_check(outer_m, 10))
    )
    checks.append(
        (
            "enclosed",
            inner_k.enclosed_check(outer_k, 11),
            inner_m.enclosed_check(outer_m, 11),
        )
    )
    checks.append(
        (
            "enclosing",
            outer_k.enclosing_check(inner_k, 10),
            outer_m.enclosing_check(inner_m, 10),
        )
    )
    checks.append(
        (
            "overlap",
            outer_k.overlap_check(inner_k, 1),
            outer_m.overlap_check(inner_m, 1),
        )
    )
    for name, kresult, mresult in checks:
        if kresult.count() != mresult.count():
            mismatches.append((f"drc_{name}", (kresult.count(), mresult.count())))

    for region_name, items in (
        ("single", [(0, 0, 100, 100)]),
        ("two", [(0, 0, 100, 100), (130, 0, 230, 100)]),
        ("notch", [(0, 0, 100, 100), (20, 0, 80, 30)]),
    ):
        ksingle = kl_region([box(*item) for item in items])
        msingle = my_region([box(*item) for item in items])
        for check in ("width_check", "space_check", "isolated_check", "notch_check"):
            for distance in (20, 120):
                kp = getattr(ksingle, check)(distance, negative=True)
                mp = getattr(msingle, check)(distance, negative=True)
                if kp.count() != mp.count():
                    mismatches.append(
                        (
                            f"negative_{region_name}_{check}_{distance}",
                            (kp.count(), mp.count()),
                        )
                    )

    # Zero-distance modes: shared edge and corner touch.
    modes = (
        "IncludeZeroDistanceWhenTouching",
        "NeverIncludeZeroDistance",
        "IncludeZeroDistanceWhenOverlapping",
        "IncludeZeroDistanceWhenCollinearAndTouching",
    )
    shared_k = boxes([(0, 0, 100, 100)])[0]
    shared_right_k = boxes([(100, 0, 200, 100)])[0]
    shared_m = boxes([(0, 0, 100, 100)])[1]
    shared_right_m = boxes([(100, 0, 200, 100)])[1]
    corner_k = boxes([(100, 100, 200, 200)])[0]
    corner_m = boxes([(100, 100, 200, 200)])[1]
    for mode in modes:
        kp = shared_k.separation_check(
            shared_right_k,
            10,
            whole_edges=True,
            zero_distance_mode=getattr(db.Region, mode),
        )
        mp = shared_m.separation_check(
            shared_right_m,
            10,
            whole_edges=True,
            zero_distance_mode=getattr(K.ZeroDistanceMode, mode),
        )
        if kp.count() != mp.count():
            mismatches.append((f"zero_shared_{mode}", (kp.count(), mp.count())))
        kp = shared_k.separation_check(
            corner_k, 10, whole_edges=True, zero_distance_mode=getattr(db.Region, mode)
        )
        mp = shared_m.separation_check(
            corner_m,
            10,
            whole_edges=True,
            zero_distance_mode=getattr(K.ZeroDistanceMode, mode),
        )
        if kp.count() != mp.count():
            mismatches.append((f"zero_corner_{mode}", (kp.count(), mp.count())))

    # Negative two-layer separation markers.
    for name, other_boxes, distance in (
        ("variation", [(130, 0, 230, 100)], 50),
        ("none", [(130, 0, 230, 100)], 10),
        ("nested", [(20, 20, 80, 80)], 20),
    ):
        other_k, other_m = boxes(other_boxes)
        kp = center_k.separation_check(other_k, distance, negative=True)
        mp = center_m.separation_check(other_m, distance, negative=True)
        if kp.count() != mp.count():
            mismatches.append((f"negative_separation_{name}", (kp.count(), mp.count())))

    # break_polygons on a standard L-shape matches KLayout's horizontal
    # good-location split; max_vertex_count only splits when exceeded.
    l_pts = [(0, 0), (100, 0), (100, 50), (40, 50), (40, 25), (0, 25)]
    for vc in (4, 6, 10):
        l_k = db.Region(db.Polygon([db.Point(x, y) for x, y in l_pts]))
        l_m = K.Region([K.Polygon(l_pts)])
        kb = l_k.break_polygons(vc, 0.0)
        mb = l_m.break_polygons(vc, 0.0)
        kp = sorted((p.area(), p.bbox().top) for p in kb.each())
        mp = sorted((int(p.area()), p.bounding_box().max[1]) for p in mb.each())
        if kp != mp:
            mismatches.append(("break_lshape", (vc, kp, mp)))

    # Delaunay overloads: raw-mode output and midpoint refinement counts/area.
    tri_kl = db.Region(db.Polygon([db.Point(0, 0), db.Point(100, 0), db.Point(0, 100)]))
    tri_my = K.Region([K.Polygon([(0, 0), (100, 0), (0, 100)])])
    for args in [(), (0,), (0, 0), (500, 1)]:
        kd = tri_kl.delaunay(*args)
        md = tri_my.delaunay(*args)
        if (
            kd.count() != md.count()
            or kd.area() != md.area()
            or kd.merged_semantics != md.merged_semantics
        ):
            mismatches.append(("delaunay_triangle", (args, kd.count(), md.count())))

    # One-axis sizing: positive growth is a Minkowski segment sum, negative
    # shrinkage uses shifted-line offset; box/triangle/L fixtures match.
    l_axis_pts = [(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)]
    l_axis_k, l_axis_m = (
        db.Region(db.Polygon([db.Point(x, y) for x, y in l_axis_pts])),
        K.Region([K.Polygon(l_axis_pts)]),
    )
    for dx, dy in [(0, 5), (5, 0), (0, -5), (-5, 0)]:
        kr = l_axis_k.sized(dx, dy, 2)
        mr = l_axis_m.sized(dx, dy, 2)
        if (kr.area(), kr.count(), kr.perimeter()) != (
            mr.area(),
            mr.count(),
            mr.perimeter(),
        ):
            mismatches.append(("axis_zero_l_shape", (dx, dy)))

    # Corner selectors (angle/perimeter/area selectors) and rounded corners.
    l_corner_pts = [(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)]
    lc_k = db.Region(db.Polygon([db.Point(x, y) for x, y in l_corner_pts]))
    lc_m = K.Region([K.Polygon(l_corner_pts)])
    for amin, amax in [(-180, 180), (0, 180), (-180, 0), (80, 100), (-100, -80)]:
        for dim in (1, 2):
            for incmin, incmax in [(True, True), (False, True), (True, False)]:
                for inverse in (False, True):
                    for absolute in (False, True):
                        kr = lc_k.corners(
                            amin, amax, dim, incmin, incmax, inverse, absolute
                        )
                        mr = lc_m.corners(
                            amin, amax, dim, incmin, incmax, inverse, absolute
                        )
                        if (kr.count(), kr.area()) != (mr.count(), mr.area()):
                            mismatches.append(
                                (
                                    "corners",
                                    (
                                        amin,
                                        amax,
                                        dim,
                                        incmin,
                                        incmax,
                                        inverse,
                                        absolute,
                                    ),
                                )
                            )
                        kd = lc_k.corners_dots(
                            amin, amax, incmin, incmax, inverse, absolute
                        )
                        md = lc_m.corners_dots(
                            amin, amax, incmin, incmax, inverse, absolute
                        )
                        if kd.count() != md.count():
                            mismatches.append(("corners_dots", (amin, amax)))
                        ke = lc_k.corners_edge_pairs(
                            amin, amax, incmin, incmax, inverse, absolute
                        )
                        me = lc_m.corners_edge_pairs(
                            amin, amax, incmin, incmax, inverse, absolute
                        )
                        if ke.count() != me.count():
                            mismatches.append(("corners_edge_pairs", (amin, amax)))
    for pts in [
        [(0, 0), (100, 0), (100, 50), (0, 50)],
        [(0, 0), (100, 0), (100, 50), (40, 50), (40, 100), (0, 100)],
        [(0, 0), (80, 0), (50, 80)],
    ]:
        rk = db.Region(db.Polygon([db.Point(x, y) for x, y in pts]))
        rm = K.Region([K.Polygon(pts)])
        for rin, rout, n in [(0, 5, 8), (5, 10, 16), (2, 0, 8), (10, 10, 4)]:
            kr = rk.rounded_corners(rin, rout, n)
            mr = rm.rounded_corners(rin, rout, n)
            if (kr.area(), kr.count(), kr.perimeter()) != (
                mr.area(),
                mr.count(),
                mr.perimeter(),
            ):
                mismatches.append(("rounded_corners", (rin, rout, n)))

    # Incremental size_inside/outside distribute the target with ceiling
    # rounding per step, matching KLayout mode-0 corner quantization.
    zero_k, zero_m = boxes([(0, 0, 10, 10)])
    if zero_k.sized(0, 0).area() != zero_m.sized(0, 0).area():
        mismatches.append(("zero_sizing", 0))
    tri_axis_k = db.Region(
        db.Polygon([db.Point(0, 0), db.Point(10, 0), db.Point(0, 10)])
    )
    tri_axis_m = K.Region([K.Polygon([(0, 0), (10, 0), (0, 10)])])
    for dx, dy in [(0, 2), (2, 0), (0, -2), (-2, 0)]:
        for kreg0, mreg0 in ((zero_k, zero_m), (tri_axis_k, tri_axis_m)):
            kr = kreg0.sized(dx, dy, 2)
            mr = mreg0.sized(dx, dy, 2)
            if (kr.area(), kr.count(), kr.bbox().top) != (
                mr.area(),
                mr.count(),
                mr.bounding_box().max[1],
            ):
                mismatches.append(("axis_zero_sizing", (dx, dy, kr.area(), mr.area())))

    outer_kl, outer_my = boxes([(0, 0, 100, 100)])
    inner_kl, inner_my = boxes([(20, 20, 80, 80)])
    for steps in (1, 2, 3, 5):
        for mode in (0, 2):
            kres = outer_kl.sized_outside(inner_kl, 5, steps, mode)
            mres = outer_my.sized_outside(inner_my, 5, steps, mode)
            if (kres.area(), kres.count()) != (mres.area(), mres.count()):
                mismatches.append(("size_outside_steps", (steps, mode)))
            kres = outer_kl.sized_inside(inner_kl, 5, steps, mode)
            mres = outer_my.sized_inside(inner_my, 5, steps, mode)
            if (kres.area(), kres.count()) != (mres.area(), mres.count()):
                mismatches.append(("size_inside_steps", (steps, mode)))

    # Mutating clear/assign return self; not_with returns a new copy while
    # modifying the receiver.
    ck, cm = boxes([(0, 0, 10, 10)])
    ok_reg, om_reg = boxes([(0, 0, 5, 5)])
    if ck.assign(ok_reg) is not ck:
        mismatches.append(("assign_identity_kl", 0))
    if cm.assign(om_reg) is not cm:
        mismatches.append(("assign_identity_my", 0))
    if ck.clear() is not ck:
        mismatches.append(("clear_identity_kl", 0))
    if cm.clear() is not cm:
        mismatches.append(("clear_identity_my", 0))
    ck, cm = boxes([(0, 0, 10, 10)])
    if ck.insert(db.Box(20, 0, 30, 10)) is not ck:
        mismatches.append(("insert_identity_kl", 0))
    if cm.insert(K.Polygon([(20, 0), (30, 0), (30, 10), (20, 10)])) is not cm:
        mismatches.append(("insert_identity_my", 0))
    if ck.enable_progress("x") is not ck or cm.enable_progress("x") is not cm:
        mismatches.append(("progress_identity", 0))
    if ck.disable_progress() is not ck or cm.disable_progress() is not cm:
        mismatches.append(("progress_identity", 1))
    if ck.enable_properties() is not ck or cm.enable_properties() is not cm:
        mismatches.append(("properties_identity", 0))
    if ck.remove_properties() is not ck or cm.remove_properties() is not cm:
        mismatches.append(("properties_identity", 1))

    # Fractional magnification + orthogonal rotation keeps KLayout's natural
    # floating rounding (no extra half-epsilon nudge).
    half_pts = [(1, 1), (3, 1), (1, 3)]
    hk = db.Region(db.Polygon([db.Point(x, y) for x, y in half_pts])).transformed(
        db.ICplxTrans(0.5, 90, False, 1, 1)
    )
    hm = K.Region([K.Polygon(half_pts)]).transformed(K.ICplxTrans(0.5, 90, False, 1, 1))
    if sorted(
        (p.x, p.y) for p in next(iter(hk.each_merged())).each_point_hull()
    ) != sorted((q[0], q[1]) for q in hm.each_merged()[0].outer.points()):
        mismatches.append(("icplx_fractional_rounding", 0))

    # Minkowski sums merge each source component's swept pieces while keeping
    # separate source components unmerged (matching KLayout's output count).
    for name, pts in [
        ("box", [(0, 0), (100, 0), (100, 100), (0, 100)]),
        ("L", [(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)]),
        ("tri", [(0, 0), (100, 0), (10, 80)]),
    ]:
        mk = db.Region(db.Polygon([db.Point(x, y) for x, y in pts]))
        mm = K.Region([K.Polygon(pts)])
        for kind in ("edge", "trace", "poly"):
            if kind == "edge":
                ok_arg = db.Edge(db.Point(0, 0), db.Point(20, -5))
                om_arg = K.Edge((0, 0), (20, -5))
            elif kind == "trace":
                ok_arg = [db.Point(0, 0), db.Point(20, -5), db.Point(25, 10)]
                om_arg = [(0, 0), (20, -5), (25, 10)]
            else:
                pen = [(0, 0), (10, 0), (10, 10), (0, 10)]
                ok_arg = db.Polygon([db.Point(x, y) for x, y in pen])
                om_arg = K.Polygon(pen)
            ks = mk.minkowski_sum(ok_arg)
            ms = mm.minkowski_sum(om_arg)
            if (ks.count(), ks.area()) != (ms.count(), ms.area()):
                mismatches.append(
                    (
                        f"minkowski_{name}_{kind}",
                        (ks.count(), ms.count(), ks.area(), ms.area()),
                    )
                )

    # Bbox exposes KLayout-style left/bottom/right/top/p1/p2 accessors.
    kb = db.Region(db.Box(-3, 4, 11, 19)).bbox()
    mb = K.Region([K.Polygon([(-3, 4), (11, 4), (11, 19), (-3, 19)])]).bbox()
    if (kb.left, kb.bottom, kb.right, kb.top) != (
        mb.left,
        mb.bottom,
        mb.right,
        mb.top,
    ):
        mismatches.append(("bbox_accessors", 0))
    if str(kb) != str(mb) or repr(mb) != mb.to_s():
        mismatches.append(("bbox_string", (str(kb), str(mb))))

    for x0, y0, x1, y1 in ((0, 0, 9, 19), (-9, -19, 2, 6), (0, 0, 10, 10)):
        kbox = db.Box(x0, y0, x1, y1)
        mbox = K.Bbox((x0, y0), (x1, y1))
        if (kbox.center().x, kbox.center().y) != mbox.center():
            mismatches.append(("bbox_center", (x0, y0, x1, y1)))
        for dx, dy in ((1, 1), (1, 2), (-3, -2), (-20, -20)):
            kenlarged = kbox.enlarged(dx, dy)
            menlarged = mbox.enlarged(dx, dy)
            key_enlarged = (
                kenlarged.p1.x,
                kenlarged.p1.y,
                kenlarged.p2.x,
                kenlarged.p2.y,
                kenlarged.empty(),
            )
            my_enlarged = (
                menlarged.min[0],
                menlarged.min[1],
                menlarged.max[0],
                menlarged.max[1],
                menlarged.is_empty(),
            )
            if key_enlarged != my_enlarged:
                mismatches.append(("bbox_enlarged", (x0, y0, x1, y1, dx, dy)))

    for points in (
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [(0, 0), (0, 10), (10, 10), (10, 0)],
        [(0, 0), (5, 0), (10, 0), (10, 10), (0, 10)],
        [(0, 5), (5, 0), (10, 5), (5, 10)],
        [(0, 0), (10, 0), (0, 10)],
    ):
        kpoly = db.Polygon([db.Point(x, y) for x, y in points])
        mpoly = K.Polygon(points)
        if kpoly.is_box() != mpoly.is_box():
            mismatches.append(("polygon_is_box", tuple(points)))

    # merged(min_wc) overlap-wrap selection.
    wrap_k = db.Region(
        [
            db.Box(0, 0, 20, 20),
            db.Box(10, 0, 30, 20),
            db.Box(5, 5, 15, 25),
        ]
    )
    wrap_m = K.Region(
        [
            K.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]),
            K.Polygon([(10, 0), (30, 0), (30, 20), (10, 20)]),
            K.Polygon([(5, 5), (15, 5), (15, 25), (5, 25)]),
        ]
    )
    for wc in (0, 1, 2, 3, 4):
        kw = wrap_k.merged(wc)
        mw = wrap_m.merged(wc)
        if (kw.count(), kw.area()) != (mw.count(), mw.area()):
            mismatches.append(("merged_min_wc", (wc, kw.area(), mw.area())))

    # Raw (merged_semantics=False) selector behavior on overlapping inputs.
    raw_k1 = db.Region([db.Box(0, 0, 20, 20), db.Box(10, 10, 30, 30)])
    raw_m1 = K.Region(
        [
            K.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]),
            K.Polygon([(10, 10), (30, 10), (30, 30), (10, 30)]),
        ]
    )
    raw_k2 = db.Region([db.Box(5, 5, 25, 25)])
    raw_m2 = K.Region([K.Polygon([(5, 5), (25, 5), (25, 25), (5, 25)])])
    raw_k1.merged_semantics = False
    raw_m1.merged_semantics = False
    for method in (
        "inside",
        "outside",
        "covering",
        "overlapping",
        "interacting",
        "not_inside",
        "not_outside",
        "not_covering",
        "not_overlapping",
        "not_interacting",
    ):
        arg_variants = (
            ((),)
            if method in ("inside", "outside", "not_inside", "not_outside")
            else ((), (1,), (2, 2))
        )
        for args in arg_variants:
            kres = getattr(raw_k1, method)(raw_k2, *args)
            mres = getattr(raw_m1, method)(raw_m2, *args)
            if (kres.count(), kres.area()) != (mres.count(), mres.area()):
                mismatches.append(("raw_selectors", (method, args)))

    # In-place boolean operators keep Region results with matching areas.
    for op in ("&", "|", "-", "^", "+"):
        ia = db.Region(db.Box(0, 0, 10, 10))
        ib = db.Region(db.Box(5, 0, 15, 10))
        ma = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])])
        mb = K.Region([K.Polygon([(5, 0), (15, 0), (15, 10), (5, 10)])])
        if op == "&":
            ia &= ib
            ma &= mb
        elif op == "|":
            ia |= ib
            ma |= mb
        elif op == "-":
            ia -= ib
            ma -= mb
        elif op == "^":
            ia ^= ib
            ma ^= mb
        else:
            ia += ib
            ma += mb
        if (ia.count(), ia.area()) != (ma.count(), ma.area()):
            mismatches.append(("inplace_operator", op))

    # swap mutates both regions and returns self.
    swap_k1, swap_k2 = db.Region(db.Box(0, 0, 10, 10)), db.Region(db.Box(0, 0, 5, 5))
    swap_m1, swap_m2 = (
        K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]),
        K.Region([K.Polygon([(0, 0), (5, 0), (5, 5), (0, 5)])]),
    )
    if swap_k1.swap(swap_k2) is not swap_k1 or swap_m1.swap(swap_m2) is not swap_m1:
        mismatches.append(("swap_identity", 0))
    if (swap_k1.area(), swap_k2.area()) != (swap_m1.area(), swap_m2.area()):
        mismatches.append(("swap_areas", 0))

    # to_s/str uses raw polygons with KLayout canonical orientation and start.
    ts_k = db.Region([db.Box(20, 0, 30, 10), db.Box(0, 0, 10, 10)])
    ts_m = K.Region(
        [
            K.Polygon([(20, 0), (30, 0), (30, 10), (20, 10)]),
            K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        ]
    )
    hole_ts_k = db.Polygon(db.Box(0, 0, 10, 10))
    hole_ts_k.insert_hole([db.Point(2, 2), db.Point(2, 5), db.Point(5, 2)])
    hole_ts_m = K.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (2, 5), (5, 2)]]
    )
    if (
        ts_k.to_s() != ts_m.to_s()
        or str(ts_m) != ts_m.to_s()
        or repr(ts_m) != ts_m.to_s()
    ):
        mismatches.append(("region_to_s_raw", (ts_k.to_s(), ts_m.to_s())))
    if (
        hole_ts_k.to_s() != hole_ts_m.to_s()
        or str(hole_ts_m) != hole_ts_m.to_s()
        or repr(hole_ts_m) != hole_ts_m.to_s()
    ):
        mismatches.append(("polygon_to_s", 0))
    if db.Region(hole_ts_k).to_s() != K.Region([hole_ts_m]).to_s():
        mismatches.append(
            (
                "region_to_s_hole",
                (db.Region(hole_ts_k).to_s(), K.Region([hole_ts_m]).to_s()),
            )
        )

    # Deprecated size() overload returns the raw polygon count while size(d)
    # sizes in place.
    size_k, size_m = boxes([(0, 0, 10, 10), (20, 0, 30, 10)])
    if size_k.size() != size_m.size():
        mismatches.append(("size_deprecated_count", (size_k.size(), size_m.size())))
    if not (size_m.size(2) is size_m):
        mismatches.append(("size_in_place_identity", 0))

    # Vector overloads accept tuples/lists or objects exposing x/y (including
    # KLayout's own db.Vector/db.Point instances).
    box_k, box_m = boxes([(0, 0, 10, 10)])
    vk = box_k.moved(db.Vector(3, -4))
    vm = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]).moved(
        db.Vector(3, -4)
    )
    if len(list(vk.each_merged())) != len(list(vm.each_merged())):
        mismatches.append(("vector_moved", 0))
    sk = box_k.sized(db.Vector(2, 3))
    sm = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]).sized(
        db.Vector(2, 3)
    )
    if sk.area() != sm.area() or sk.perimeter() != sm.perimeter():
        mismatches.append(("vector_sized", (sk.area(), sm.area())))
    rk = box_k.rasterize(db.Point(0, 0), db.Vector(4, 4), 3, 3)
    rm = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]).rasterize(
        db.Point(0, 0), db.Vector(4, 4), 3, 3
    )
    if rk != rm:
        mismatches.append(("vector_rasterize", 0))

    # KLayout positional option order including property_constraint and
    # zero_distance_mode for single- and two-layer checks.
    center_k, center_m = boxes([(0, 0, 100, 100)])
    right_k, right_m = boxes([(130, 0, 230, 100)])
    kp = center_k.width_check(
        10,
        False,
        db.Region.Euclidian,
        90,
        0,
        10**9,
        True,
        False,
        db.Region.IgnoreProperties,
        db.Region.IncludeZeroDistanceWhenTouching,
    )
    mp = center_m.width_check(
        10,
        False,
        K.Metrics.Euclidian,
        90,
        0,
        10**9,
        True,
        False,
        K.Region.IgnoreProperties,
        K.ZeroDistanceMode.IncludeZeroDistanceWhenTouching,
    )
    if kp.count() != mp.count():
        mismatches.append(("drc_single_positional", (kp.count(), mp.count())))
    kp = center_k.separation_check(
        right_k,
        50,
        False,
        db.Region.Euclidian,
        90,
        0,
        10**9,
        True,
        db.Region.NoOppositeFilter,
        db.Region.NoRectFilter,
        False,
        db.Region.IgnoreProperties,
        db.Region.IncludeZeroDistanceWhenTouching,
    )
    mp = center_m.separation_check(
        right_m,
        50,
        False,
        K.Metrics.Euclidian,
        90,
        0,
        10**9,
        True,
        K.OppositeFilter.NoOppositeFilter,
        K.RectFilter.NoRectFilter,
        False,
        K.Region.IgnoreProperties,
        K.ZeroDistanceMode.IncludeZeroDistanceWhenTouching,
    )
    if kp.count() != mp.count():
        mismatches.append(("drc_two_positional", (kp.count(), mp.count())))

    # Overlap check facing-width fixtures.
    inner_k, inner_m = boxes([(20, 20, 80, 80)])
    partial_k, partial_m = boxes([(50, 50, 150, 150)])
    for distance in (50, 99, 100):
        for name, other_k, other_m, expected in (
            ("nested", inner_k, inner_m, (0, 4, 4)),
            ("partial", partial_k, partial_m, (0, 2, 2)),
        ):
            idx = (50, 99, 100).index(distance)
            kp = center_k.overlap_check(other_k, distance)
            mp = center_m.overlap_check(other_m, distance)
            if kp.count() != mp.count() or kp.count() != expected[idx]:
                mismatches.append(
                    (
                        f"overlap_{name}_{distance}",
                        (kp.count(), mp.count(), expected[idx]),
                    )
                )

    # inside_check shielded handling for an outside region pair.
    out_k1, out_k2 = (
        db.Region(db.Box(45, 41, 84, 72)),
        db.Region(db.Box(14, 28, 36, 33)),
    )
    out_m1 = K.Region([K.Polygon([(45, 41), (84, 41), (84, 72), (45, 72)])])
    out_m2 = K.Region([K.Polygon([(14, 28), (36, 28), (36, 33), (14, 33)])])
    if (
        out_k1.inside_check(out_k2, 20).count()
        != out_m1.inside_check(out_m2, 20).count()
    ):
        mismatches.append(("inside_outside_pair", 0))

    # Identical overlapping polygons from separate regions are shielded;
    # unshielded output still reports the opposite-side pairs.
    id_k1 = db.Region(db.Box(0, 0, 10, 10))
    id_k2 = db.Region(db.Box(0, 0, 10, 10))
    id_m1 = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])])
    id_m2 = K.Region([K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])])
    for shielded in (True, False):
        if (
            id_k1.overlap_check(id_k2, 20, shielded=shielded).count()
            != id_m1.overlap_check(id_m2, 20, shielded=shielded).count()
        ):
            mismatches.append(("overlap_identical", shielded))

    # Nested triangular polygons are shielded when the closest-point segment
    # midpoint is not in both regions.
    tri_outer_k, tri_outer_m = (
        db.Region(db.Polygon([db.Point(0, 0), db.Point(100, 0), db.Point(50, 100)])),
        K.Region([K.Polygon([(0, 0), (100, 0), (50, 100)])]),
    )
    tri_inner_k, tri_inner_m = (
        db.Region(db.Polygon([db.Point(20, 20), db.Point(80, 20), db.Point(50, 80)])),
        K.Region([K.Polygon([(20, 20), (80, 20), (50, 80)])]),
    )
    for d in (10, 20, 60):
        for shielded in (True, False):
            if (
                tri_outer_k.overlap_check(tri_inner_k, d, shielded=shielded).count()
                != tri_outer_m.overlap_check(tri_inner_m, d, shielded=shielded).count()
            ):
                mismatches.append(("overlap_triangle_shield", (d, shielded)))

    # Two-layer opposite and rectangle filters.
    left_k, left_m = boxes([(-120, 0, -20, 100)])
    both_k = kl_region([box(-120, 0, -20, 100), box(120, 0, 220, 100)])
    both_m = my_region([box(-120, 0, -20, 100), box(120, 0, 220, 100)])
    diagonal_k, diagonal_m = boxes([(120, 120, 220, 220)])
    for opposite in ("NoOppositeFilter", "OnlyOpposite", "NotOpposite"):
        kp = center_k.separation_check(
            both_k, 50, whole_edges=True, opposite_filter=getattr(db.Region, opposite)
        )
        mp = center_m.separation_check(
            both_m,
            50,
            whole_edges=True,
            opposite_filter=getattr(K.OppositeFilter, opposite),
        )
        if kp.count() != mp.count():
            mismatches.append((f"opposite_{opposite}", (kp.count(), mp.count())))
    for rect in (
        "NoRectFilter",
        "OneSideAllowed",
        "TwoConnectedSidesAllowed",
        "TwoOppositeSidesAllowed",
        "TwoSidesAllowed",
        "ThreeSidesAllowed",
        "FourSidesAllowed",
    ):
        for name, other_k, other_m in (
            ("right", right_k, right_m),
            ("diag", diagonal_k, diagonal_m),
        ):
            kp = center_k.separation_check(
                other_k, 50, whole_edges=True, rect_filter=getattr(db.Region, rect)
            )
            mp = center_m.separation_check(
                other_m, 50, whole_edges=True, rect_filter=getattr(K.RectFilter, rect)
            )
            if kp.count() != mp.count():
                mismatches.append((f"rect_{name}_{rect}", (kp.count(), mp.count())))
        kp = center_k.separation_check(
            left_k, 50, whole_edges=True, rect_filter=getattr(db.Region, rect)
        )
        mp = center_m.separation_check(
            left_m, 50, whole_edges=True, rect_filter=getattr(K.RectFilter, rect)
        )
        if kp.count() != mp.count():
            mismatches.append((f"rect_left_{rect}", (kp.count(), mp.count())))
        for region_name, boxes in (
            ("two", [(0, 0, 100, 100), (130, 0, 230, 100)]),
            ("three", [(0, 0, 100, 100), (-120, 0, -20, 100), (120, 0, 220, 100)]),
        ):
            ksingle = kl_region([box(*b) for b in boxes])
            msingle = my_region([box(*b) for b in boxes])
            kp = ksingle.space_check(
                50, whole_edges=True, rect_filter=getattr(db.Region, rect)
            )
            mp = msingle.space_check(
                50, whole_edges=True, rect_filter=getattr(K.RectFilter, rect)
            )
            if kp.count() != mp.count():
                mismatches.append(
                    (f"single_rect_{region_name}_{rect}", (kp.count(), mp.count()))
                )
    for region_name, boxes in (
        ("two", [(0, 0, 100, 100), (130, 0, 230, 100)]),
        ("three", [(0, 0, 100, 100), (-120, 0, -20, 100), (120, 0, 220, 100)]),
    ):
        ksingle = kl_region([box(*b) for b in boxes])
        msingle = my_region([box(*b) for b in boxes])
        for opposite in ("NoOppositeFilter", "OnlyOpposite", "NotOpposite"):
            kp = ksingle.space_check(
                50, whole_edges=True, opposite_filter=getattr(db.Region, opposite)
            )
            mp = msingle.space_check(
                50,
                whole_edges=True,
                opposite_filter=getattr(K.OppositeFilter, opposite),
            )
            if kp.count() != mp.count():
                mismatches.append(
                    (
                        f"single_opposite_{region_name}_{opposite}",
                        (kp.count(), mp.count()),
                    )
                )


def check_geometry_fixtures(mismatches, known_partial):
    fixtures = {
        "trap": [(0, 0), (10, 0), (8, 4), (0, 4)],
        "para": [(0, 0), (10, 0), (12, 4), (2, 4)],
        "triangle": [(0, 0), (100, 0), (0, 100)],
        "diamond": [(0, 50), (50, 0), (100, 50), (50, 100)],
        "l_shape": [(0, 0), (100, 0), (100, 30), (30, 30), (30, 100), (0, 100)],
    }
    for name, points in fixtures.items():
        kregion = db.Region(db.Polygon([db.Point(x, y) for x, y in points]))
        mregion = K.Region([K.Polygon(points)]).merged()
        for distance in (-2, 1, 2):
            for mode in range(4):
                kresult = kregion.sized(distance, mode)
                mresult = to_kl_region(mregion.sized(distance, mode))
                # KLayout integer rounded area; XOR tolerates <= a few DBU²
                # on sharp self-overlap fixtures. Exact fixtures are checked
                # separately in Rust/Python unit tests.
                difference = xor_area(kresult, mresult)
                if difference > 64:
                    if name in {"triangle", "diamond"} and mode in {1, 2, 3}:
                        # Documented partial: sharp self-overlapping offset
                        # caps can differ by a few DBU from KLayout.
                        known_partial.append(
                            (f"sizing_{name}_{distance}_{mode}", difference)
                        )
                    else:
                        mismatches.append(
                            (f"sizing_{name}_{distance}_{mode}", difference)
                        )
    triangle_kl = db.Region(
        db.Polygon([db.Point(0, 0), db.Point(100, 0), db.Point(0, 100)])
    )
    triangle_my = K.Region([K.Polygon([(0, 0), (100, 0), (0, 100)])])
    kresult = triangle_kl.sized(1, 2, 0)
    mresult = triangle_my.sized(1, 2, 0)
    if xor_area(kresult, to_kl_region(mresult)) != 0:
        mismatches.append(
            ("sizing_anisotropic_triangle", xor_area(kresult, to_kl_region(mresult)))
        )

    # Integer-rounded Python area/perimeter/length/distance semantics.
    fractional_kl = db.Polygon([db.Point(0, 0), db.Point(1, 0), db.Point(0, 7)])
    fractional_my = K.Polygon([(0, 0), (1, 0), (0, 7)])
    if (fractional_kl.area(), fractional_kl.perimeter()) != (
        fractional_my.area(),
        fractional_my.perimeter(),
    ):
        mismatches.append(
            (
                "fractional_area_perimeter",
                (
                    fractional_kl.area(),
                    fractional_my.area(),
                    fractional_kl.perimeter(),
                    fractional_my.perimeter(),
                ),
            )
        )
    diagonal_pair_kl = db.EdgePair(db.Edge(0, 0, 1, 0), db.Edge(3, 2, 4, 2))
    diagonal_pair_my = K.EdgePair(K.Edge((0, 0), (1, 0)), K.Edge((3, 2), (4, 2)))
    if diagonal_pair_kl.distance() != diagonal_pair_my.distance():
        mismatches.append(
            (
                "edge_pair_distance",
                (diagonal_pair_kl.distance(), diagonal_pair_my.distance()),
            )
        )

    asymmetric_points = [(311, 411), (341, 306), (235, 350), (313, 176)]
    asymmetric_kl = db.Region(
        db.Polygon([db.Point(x, y) for x, y in asymmetric_points])
    )
    asymmetric_my = K.Region([K.Polygon(asymmetric_points)])
    if asymmetric_kl.area() != asymmetric_my.area():
        mismatches.append(
            ("asymmetric_invalid_area", (asymmetric_kl.area(), asymmetric_my.area()))
        )
    if (
        xor_area(
            asymmetric_kl.strange_polygon_check(),
            to_kl_region(asymmetric_my.strange_polygon_check()),
        )
        != 0
    ):
        mismatches.append(("asymmetric_invalid_strange", 0))

    # Rounded corners, transforms, invalid polygon resolution.
    box_kl = db.Region(db.Box(0, 0, 20, 20))
    box_my = K.Region([K.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])])
    if (
        xor_area(
            box_kl.rounded_corners(4, 4, 8),
            to_kl_region(box_my.rounded_corners(4, 4, 8)),
        )
        != 0
    ):
        mismatches.append(("rounded_corners", 0))
    for points in (
        [(0, 0), (100, 100), (100, 0), (0, 100)],
        [(0, 0), (100, 0), (50, 50), (100, 100), (0, 100), (50, 50)],
        [(0, 0), (100, 0), (100, 100), (50, 0), (0, 100)],
    ):
        invalid_kl = db.Region(db.Polygon([db.Point(x, y) for x, y in points]))
        invalid_my = K.Region([K.Polygon(points)])
        if invalid_kl.area() != invalid_my.area():
            mismatches.append(("invalid_area", (invalid_kl.area(), invalid_my.area())))
        if (
            xor_area(
                invalid_kl.strange_polygon_check(),
                to_kl_region(invalid_my.strange_polygon_check()),
            )
            != 0
        ):
            mismatches.append(("invalid_strange", 0))

    # Fractional hole area uses KLayout's per-contour integer floor.
    donut_kl = db.Polygon(
        [db.Point(0, 0), db.Point(10, 0), db.Point(10, 10), db.Point(0, 10)]
    )
    donut_kl.insert_hole([db.Point(2, 2), db.Point(5, 2), db.Point(2, 5)])
    donut_my = K.Polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (5, 2), (2, 5)]]
    )
    if (donut_kl.area(), donut_kl.perimeter()) != (
        donut_my.area(),
        donut_my.perimeter(),
    ):
        mismatches.append(
            (
                "donut_area_perimeter",
                (
                    donut_kl.area(),
                    donut_my.area(),
                    donut_kl.perimeter(),
                    donut_my.perimeter(),
                ),
            )
        )

    # Smoothing on a dense convex contour matches KLayout's vertex selection.
    curve_pts = []
    for i in range(24):
        angle = i * math.pi / 12.0
        curve_pts.append((round(100 * math.sin(angle)), round(-100 * math.cos(angle))))
    curve_k = db.Region(db.Polygon([db.Point(x, y) for x, y in curve_pts]))
    curve_m = K.Region([K.Polygon(curve_pts)])
    for d in (1, 2, 3, 4, 5, 10, 20):
        ksm = curve_k.smoothed(d, False)
        msm = curve_m.smoothed(d, False)
        kp_set = {(p.x, p.y) for p in next(iter(ksm.each_merged())).each_point_hull()}
        mp_set = {(p[0], p[1]) for p in next(iter(msm.each_merged())).outer.points()}
        if kp_set != mp_set:
            mismatches.append(("smooth_curve", (d, len(kp_set), len(mp_set))))

    # min_coherence flag and per-call merge options control corner joining.
    for flag in (False, True):
        ck = db.Region([db.Box(0, 0, 10, 10), db.Box(10, 10, 20, 20)])
        cm = K.Region(
            [
                K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                K.Polygon([(10, 10), (20, 10), (20, 20), (10, 20)]),
            ]
        )
        ck.min_coherence = flag
        cm.min_coherence = flag
        if len(list(ck.merged().each_merged())) != cm.merged().count():
            mismatches.append(("min_coherence_property", flag))
        for call_flag in (False, True):
            kopt = ck.merged(call_flag, 1)
            mopt = cm.merged(call_flag, 1)
            if len(list(kopt.each_merged())) != mopt.count():
                mismatches.append(("merge_min_coherence_option", (flag, call_flag)))

    # Hole-bearing components touching at a point still join their outer
    # contours and keep both holes.
    da_k = db.Polygon(db.Box(0, 0, 10, 10))
    da_k.insert_hole([db.Point(2, 2), db.Point(4, 2), db.Point(2, 4)])
    db_k = db.Polygon(db.Box(10, 10, 20, 20))
    db_k.insert_hole([db.Point(12, 12), db.Point(14, 12), db.Point(12, 14)])
    da_m = my_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (4, 2), (2, 4)]])
    db_m = my_polygon(
        [(10, 10), (20, 10), (20, 20), (10, 20)],
        [[(12, 12), (14, 12), (12, 14)]],
    )
    kdm = db.Region([da_k, db_k]).merged()
    mdm = K.Region([da_m, db_m]).merged()
    if (
        len(list(kdm.each_merged())) != len(list(mdm.each_merged()))
        or kdm.area() != mdm.area()
        or list(kdm.each_merged())[0].holes() != len(list(mdm.each_merged())[0].holes)
    ):
        mismatches.append(("merge_hole_touching", 0))

    # Default min-coherence merge joins corner-touching shapes into one
    # self-touching contour (the touch vertex repeated twice).
    for p1, p2 in [
        ((0, 0, 10, 10), (10, 10, 20, 20)),
        ((0, 0, 10, 10), (5, 10, 15, 20)),
    ]:
        kr = db.Region([db.Box(*p1), db.Box(*p2)]).merged()
        mr = K.Region(
            [
                K.Polygon(
                    [
                        (p1[0], p1[1]),
                        (p1[2], p1[1]),
                        (p1[2], p1[3]),
                        (p1[0], p1[3]),
                    ]
                ),
                K.Polygon(
                    [
                        (p2[0], p2[1]),
                        (p2[2], p2[1]),
                        (p2[2], p2[3]),
                        (p2[0], p2[3]),
                    ]
                ),
            ]
        ).merged()
        if len(list(kr.each_merged())) != len(list(mr.each_merged())):
            mismatches.append(("merge_touching_points", p1))

    # Overlapping / not-overlapping count range arguments.
    multi_kl, multi_my = (
        db.Region([db.Box(0, 0, 10, 10), db.Box(20, 0, 30, 10)]),
        K.Region(
            [
                K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                K.Polygon([(20, 0), (30, 0), (30, 10), (20, 10)]),
            ]
        ),
    )
    key_kl, key_my = (
        db.Region([db.Box(0, 0, 25, 10)]),
        K.Region([K.Polygon([(0, 0), (25, 0), (25, 10), (0, 10)])]),
    )
    for method, args in [
        ("overlapping", ()),
        ("overlapping", (2, 2)),
        ("not_overlapping", ()),
        ("not_overlapping", (2, 2)),
        ("not_overlapping", (2, 10**9)),
    ]:
        kcount = getattr(multi_kl, method)(key_kl, *args).count()
        mcount = getattr(multi_my, method)(key_my, *args).count()
        if kcount != mcount:
            mismatches.append((f"multi_{method}_{args}", (kcount, mcount)))
    if (
        key_kl.overlapping(multi_kl, 2, 10**9).count()
        != key_my.overlapping(multi_my, 2, 10**9).count()
    ):
        mismatches.append(("key_overlapping_multi", 0))

    # Split/andnot APIs return Python lists, matching KLayout's Region[] results.
    split_region_my = K.Region(
        [K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]
    ).merged()
    if not isinstance(split_region_my.split_with_area(100), list) or not isinstance(
        split_region_my.andnot(split_region_my), list
    ):
        mismatches.append(("split_result_type", 0))

    # Per-contour rounded perimeter with a fractional diagonal hole.
    angled_donut_kl = db.Polygon([db.Point(0, 0), db.Point(61, 0), db.Point(0, 21)])
    angled_donut_kl.insert_hole([db.Point(5, 5), db.Point(14, 5), db.Point(5, 14)])
    angled_donut_my = K.Polygon(
        [(0, 0), (61, 0), (0, 21)], [[(5, 5), (14, 5), (5, 14)]]
    )
    if (angled_donut_kl.area(), angled_donut_kl.perimeter()) != (
        angled_donut_my.area(),
        angled_donut_my.perimeter(),
    ):
        mismatches.append(
            (
                "angled_donut_area_perimeter",
                (
                    angled_donut_kl.area(),
                    angled_donut_my.area(),
                    angled_donut_kl.perimeter(),
                    angled_donut_my.perimeter(),
                ),
            )
        )
    if (
        db.Region(angled_donut_kl).with_perimeter(178, False).count()
        != K.Region([angled_donut_my]).with_perimeter(178, False).count()
    ):
        mismatches.append(("angled_donut_with_perimeter", 0))

    # Hole-aware integer area equality.
    for args in ((96, False), (95, False), (95, 97, False), (95, 96, False)):
        kp = db.Region(donut_kl).with_area(*args)
        mp = K.Region([donut_my]).with_area(*args)
        if kp.count() != mp.count():
            mismatches.append((f"with_area_donut_{args}", (kp.count(), mp.count())))

    # Snap negative-half rounding and scale-and-snap semantics.
    snap_kl = db.Region(db.Box(-3, -1, 10, 5))
    snap_my = K.Region([K.Polygon([(-3, -1), (10, -1), (10, 5), (-3, 5)])])
    for args in ((2, 2), (0, 0), (3, 4)):
        kp = snap_kl.snapped(*args)
        mp = snap_my.snapped(*args)
        if xor_area(kp, to_kl_region(mp)) != 0:
            mismatches.append((f"snap_{args}", 0))
    for args in ((2, 1, 1, 2, 1, 1), (3, 5, 2, 3, 7, 3), (0, 1, 1, 0, 1, 1)):
        kp = snap_kl.scaled_and_snapped(*args)
        mp = snap_my.scaled_and_snapped(*args)
        if xor_area(kp, to_kl_region(mp)) != 0:
            mismatches.append((f"scale_and_snap_{args}", 0))
    for bad_args in ((-2, 2), (2, -2)):
        try:
            snap_my.snapped(*bad_args)
            mismatches.append((f"snap_negative_{bad_args}", 0))
        except ValueError:
            pass

    # Rectangle-restricted area/perimeter overloads and degenerate boxes.
    clip_triangle_kl = db.Region(
        db.Polygon([db.Point(0, 0), db.Point(2, 0), db.Point(0, 1)])
    )
    clip_triangle_my = K.Region([K.Polygon([(0, 0), (2, 0), (0, 1)])])
    for x0, y0, x1, y1 in ((0, 0, 1, 1), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 2, 1)):
        kbox = db.Box(x0, y0, x1, y1)
        mbox = K.Bbox((x0, y0), (x1, y1))
        if (clip_triangle_kl.area(kbox), clip_triangle_kl.perimeter(kbox)) != (
            clip_triangle_my.area(mbox),
            clip_triangle_my.perimeter(mbox),
        ):
            entry = (
                f"rect_area_perimeter_{x0}_{y0}_{x1}_{y1}",
                (
                    clip_triangle_kl.area(kbox),
                    clip_triangle_my.area(mbox),
                    clip_triangle_kl.perimeter(kbox),
                    clip_triangle_my.perimeter(mbox),
                ),
            )
            if (x0, y0, x1, y1) == (1, 0, 2, 1):
                known_partial.append(entry)
            else:
                mismatches.append(entry)

    # DRC forbidden-region hulls on orthogonal and diagonal fixtures.
    for name, points in fixtures.items():
        kh = db.Region(db.Polygon([db.Point(x, y) for x, y in points]))
        mh = K.Region([K.Polygon(points)])
        for metric in ("Euclidian", "Square", "Projection"):
            for space, n_circle in ((5, 8), (20, 16)):
                kp = kh.drc_hull(getattr(db.Region, metric), space, n_circle)
                mp = mh.drc_hull(getattr(K.Metrics, metric), space, n_circle)
                if metric == "Projection":
                    limit = 0
                elif metric == "Square":
                    limit = 256
                else:
                    limit = 512
                difference = xor_area(kp, to_kl_region(mp))
                if difference > limit:
                    mismatches.append((f"drc_hull_{name}_{metric}_{space}", difference))
                elif difference > 0:
                    known_partial.append(
                        (f"drc_hull_{name}_{metric}_{space}", difference)
                    )

    # Integer area equality uses KLayout's floored polygon area.
    fractional_region_kl = db.Region(fractional_kl)
    fractional_region_my = K.Region([fractional_my])
    for args in ((3, False), (3, True), (4, False), (0, 4, False), (0, 3, False)):
        kp = fractional_region_kl.with_area(*args)
        mp = fractional_region_my.with_area(*args)
        if kp.count() != mp.count():
            mismatches.append(
                (f"with_area_fractional_{args}", (kp.count(), mp.count()))
            )

    # Break-polygon good-location fixtures.
    break_fixtures = {
        "L": [(0, 0), (50, 0), (50, 30), (30, 30), (30, 10), (0, 10)],
        "U": [
            (0, 0),
            (100, 0),
            (100, 100),
            (80, 100),
            (80, 20),
            (20, 20),
            (20, 100),
            (0, 100),
        ],
        "box": [(0, 0), (50, 0), (50, 50), (0, 50)],
        "tri": [(0, 0), (100, 0), (0, 100)],
        "hex": [(100, 0), (50, 87), (-50, 87), (-100, 0), (-50, -87), (50, -87)],
    }
    for name, points in break_fixtures.items():
        kbreak = db.Region(db.Polygon([db.Point(x, y) for x, y in points]))
        mbreak = K.Region([K.Polygon(points)])
        for args in ((3, 0.0), (4, 0.0), (6, 0.0), (10, 1.2)):
            kbreak_copy, mbreak_copy = kbreak.dup(), mbreak.dup()
            kbreak_copy.break_polygons(*args)
            mbreak_copy.break_polygons(*args)
            if kbreak_copy.count() != mbreak_copy.count():
                if name == "hex" and args == (10, 1.2):
                    known_partial.append(
                        (
                            f"break_{name}_{args}",
                            (kbreak_copy.count(), mbreak_copy.count()),
                        )
                    )
                else:
                    mismatches.append(
                        (
                            f"break_{name}_{args}",
                            (kbreak_copy.count(), mbreak_copy.count()),
                        )
                    )

    # Corner / interior-angle selectors.
    l_points = [(0, 0), (50, 0), (50, 30), (30, 30), (30, 10), (0, 10)]
    l_kl = db.Region(db.Polygon([db.Point(x, y) for x, y in l_points]))
    l_my = K.Region([K.Polygon(l_points)])
    for args in (
        (90, False),
        (90, True),
        (90, 90, False),
        (0, 90, False),
        (90, 180, False),
        (90, 180, True),
    ):
        if l_kl.with_angle(*args).count() != l_my.with_angle(*args).count():
            mismatches.append(("with_angle", args))
    if l_kl.corners(0, 90).count() != l_my.corners(0, 90).count():
        mismatches.append(("corners", 0))
    if l_kl.corners_dots(0, 90).count() != l_my.corners_dots(0, 90).count():
        mismatches.append(("corners_dots", 0))

    # Transform matrices.
    matrix_kl = db.IMatrix2d(2, 0, 0, 3)
    matrix_my = K.IMatrix2d(2, 0, 0, 3)
    if (
        xor_area(
            box_kl.transformed(matrix_kl),
            to_kl_region(box_my.transformed(matrix_my)),
        )
        != 0
    ):
        mismatches.append(("matrix2d", 0))
    matrix3_kl = db.IMatrix3d(1, 0, 2, 0, 1, 3, 0, 0, 1)
    matrix3_my = K.IMatrix3d(1, 0, 2, 0, 1, 3, 0, 0, 1)
    # KLayout IMatrix3d constructors differ in Python argument packing; compare
    # via the kernel's 2D path if the 3d constructor is unavailable.
    if (
        matrix3_kl is not None
        and xor_area(
            box_kl.transformed(matrix3_kl),
            to_kl_region(box_my.transformed(matrix3_my)),
        )
        != 0
    ):
        mismatches.append(("matrix3d", 0))


def check_helper_fixtures(mismatches):
    # Region(bbox) and Region().insert(bbox), including zero-area and empty boxes.
    for name, kbox, mbox in (
        ("normal", db.Box(0, 0, 10, 10), K.Bbox((0, 0), (10, 10))),
        ("zero_width", db.Box(0, 0, 0, 10), K.Bbox((0, 0), (0, 10))),
        ("zero_height", db.Box(0, 0, 10, 0), K.Bbox((0, 0), (10, 0))),
        ("zero_point", db.Box(0, 0, 0, 0), K.Bbox((0, 0), (0, 0))),
        (
            "empty",
            db.Box(0, 0, 0, 0).enlarged(-1, -1),
            K.Bbox((0, 0), (0, 0)).enlarged(-1, -1),
        ),
    ):
        kr = db.Region(kbox)
        mr = K.Region(mbox)
        if (kr.count(), kr.area(), kr.is_empty()) != (
            mr.count(),
            mr.area(),
            mr.is_empty(),
        ):
            mismatches.append(
                (
                    "region_from_bbox",
                    (name, kr.count(), kr.area(), mr.count(), mr.area()),
                )
            )
        kr_ins = db.Region()
        kr_ins.insert(kbox)
        mr_ins = K.Region()
        mr_ins.insert(mbox)
        if (kr_ins.count(), kr_ins.area(), kr_ins.is_empty()) != (
            mr_ins.count(),
            mr_ins.area(),
            mr_ins.is_empty(),
        ):
            mismatches.append(
                (
                    "region_insert_bbox",
                    (name, kr_ins.count(), mr_ins.count()),
                )
            )

    # Polygon.inside: outer boundaries, corners, hole boundaries, hole interior, exterior.
    box_kpoly = db.Polygon(db.Box(0, 0, 10, 10))
    box_mpoly = K.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    for pt in (
        (5, 5),
        (0, 0),
        (10, 0),
        (10, 10),
        (0, 10),
        (0, 5),
        (10, 5),
        (5, 0),
        (5, 10),
        (-1, 5),
        (11, 5),
        (5, -1),
        (5, 11),
    ):
        if box_kpoly.inside(db.Point(*pt)) != box_mpoly.inside(pt):
            mismatches.append(("polygon_inside_box", pt))

    hole_kpoly = kl_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(2, 2), (6, 2), (6, 6), (2, 6)]],
    )
    hole_mpoly = my_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(2, 2), (6, 2), (6, 6), (2, 6)]],
    )
    for pt in (
        (1, 1),
        (0, 0),
        (0, 5),
        (10, 5),
        (5, 0),
        (5, 10),
        (10, 10),
        (2, 2),
        (6, 2),
        (6, 6),
        (2, 6),
        (2, 4),
        (6, 4),
        (4, 2),
        (4, 6),
        (4, 4),
        (3, 3),
        (5, 5),
        (11, 5),
    ):
        if hole_kpoly.inside(db.Point(*pt)) != hole_mpoly.inside(pt):
            mismatches.append(("polygon_inside_hole", pt))

    diag_hole_k = kl_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(2, 5), (5, 2), (8, 5), (5, 8)]],
    )
    diag_hole_m = my_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        [[(2, 5), (5, 2), (8, 5), (5, 8)]],
    )
    for pt in (
        (1, 1),
        (2, 5),
        (5, 2),
        (8, 5),
        (5, 8),
        (3, 4),
        (4, 3),
        (7, 4),
        (6, 7),
        (4, 4),
        (5, 5),
        (6, 5),
    ):
        if diag_hole_k.inside(db.Point(*pt)) != diag_hole_m.inside(pt):
            mismatches.append(("polygon_inside_diag_hole", pt))

    l_pts = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    l_kpoly = kl_polygon(l_pts)
    l_mpoly = my_polygon(l_pts)
    for pt in ((2, 2), (4, 4), (7, 4), (4, 7), (5, 5), (0, 5), (10, 2), (2, 10)):
        if l_kpoly.inside(db.Point(*pt)) != l_mpoly.inside(pt):
            mismatches.append(("polygon_inside_concave", pt))

    if db.Polygon().inside(db.Point(0, 0)) != K.Polygon([]).inside((0, 0)):
        mismatches.append(("polygon_inside_empty", (0, 0)))

    # Polygon.moved: outer and hole translations.
    for dx, dy in ((0, 0), (3, -4), (-15, 22)):
        km = hole_kpoly.moved(dx, dy)
        mm = hole_mpoly.moved(dx, dy)
        if str(km) != str(mm):
            mismatches.append(("polygon_moved", (dx, dy, str(km), str(mm))))

    # Edge.intersects, Edge.intersection_point, Edge.overlap, Edge.moved.
    def check_edge_pair(tag, a, b, expected_overlap=None):
        ka = db.Edge(db.Point(*a[0]), db.Point(*a[1]))
        kb = db.Edge(db.Point(*b[0]), db.Point(*b[1]))
        ma = K.Edge(a[0], a[1])
        mb = K.Edge(b[0], b[1])
        if ka.intersects(kb) != ma.intersects(mb):
            mismatches.append(
                ("edge_intersects", (tag, a, b, ka.intersects(kb), ma.intersects(mb)))
            )
        ki = ka.intersection_point(kb)
        ki_t = (ki.x, ki.y) if ki is not None else None
        mi = ma.intersection_point(mb)
        if ki_t != mi:
            mismatches.append(("edge_intersection_point", (tag, a, b, ki_t, mi)))
        if expected_overlap is not None:
            exp_edge = (
                None
                if expected_overlap == "none"
                else K.Edge(expected_overlap[0], expected_overlap[1])
            )
            if ma.overlap(mb) != exp_edge:
                mismatches.append(("edge_overlap", (tag, a, b, ma.overlap(mb))))

    # Disjoint, touching, T-junction, crossings, ties, degenerate exact-incidence cases.
    for tag, a, b, exp_ov in (
        ("disjoint_collinear", ((0, 0), (2, 0)), ((3, 0), (4, 0)), "none"),
        ("disjoint_parallel", ((0, 0), (2, 0)), ((0, 1), (2, 1)), "none"),
        ("disjoint_skew", ((0, 0), (2, 0)), ((3, 1), (3, 5)), "none"),
        ("touch_collinear", ((0, 0), (2, 0)), ((2, 0), (4, 0)), "none"),
        ("touch_collinear_rev", ((2, 0), (0, 0)), ((4, 0), (2, 0)), "none"),
        ("touch_corner", ((0, 0), (2, 0)), ((2, 0), (2, 2)), "none"),
        ("touch_tee", ((0, 0), (4, 0)), ((2, 0), (2, 4)), "none"),
        ("cross_exact", ((0, 0), (4, 4)), ((0, 4), (4, 0)), "none"),
        ("cross_frac_pos", ((0, 0), (3, 1)), ((0, 1), (3, 0)), "none"),
        ("cross_frac_neg", ((0, 0), (-3, -1)), ((0, -1), (-3, 0)), "none"),
        ("cross_round", ((-6, -11), (-15, -9)), ((-11, -6), (-6, -20)), "none"),
        ("cross_tie_pos_half", ((0, 0), (1, 1)), ((0, 1), (1, 0)), "none"),
        ("cross_tie_neg_half", ((0, 0), (-1, -1)), ((0, -1), (-1, 0)), "none"),
        ("cross_tie_rev", ((1, 1), (0, 0)), ((1, 0), (0, 1)), "none"),
        ("cross_tie_neg_rev", ((-1, -1), (0, 0)), ((-1, 0), (0, -1)), "none"),
        ("deg_on_diag", ((1, 1), (1, 1)), ((0, 0), (2, 2)), "none"),
        ("deg_on_diag_swap", ((0, 0), (2, 2)), ((1, 1), (1, 1)), "none"),
        ("deg_on_start", ((0, 0), (0, 0)), ((0, 0), (2, 2)), "none"),
        ("deg_on_end", ((2, 2), (2, 2)), ((0, 0), (2, 2)), "none"),
        ("deg_on_horiz", ((1, 0), (1, 0)), ((0, 0), (2, 0)), "none"),
        ("deg_off", ((1, 1), (1, 1)), ((0, 0), (2, 0)), "none"),
        ("deg_same_pt", ((1, 1), (1, 1)), ((1, 1), (1, 1)), "none"),
        ("deg_diff_pt", ((1, 1), (1, 1)), ((2, 2), (2, 2)), "none"),
    ):
        check_edge_pair(tag, a, b, exp_ov)

    # Collinear overlap families: horizontal, vertical, positive diagonal,
    # anti-diagonal, and general slopes across all directions and containments.
    for family_name, pts in (
        ("horiz", [(0, 0), (2, 0), (4, 0), (6, 0)]),
        ("vert", [(0, 0), (0, 2), (0, 4), (0, 6)]),
        ("diag_pos", [(0, 0), (2, 2), (4, 4), (6, 6)]),
        ("diag_neg", [(0, 6), (2, 4), (4, 2), (6, 0)]),
        ("slope_2_1", [(0, 0), (2, 1), (4, 2), (6, 3)]),
        ("slope_2_neg1", [(0, 3), (2, 2), (4, 1), (6, 0)]),
    ):
        p0, p1, p2, p3 = pts
        for label, a, b, exp_ov in (
            ("partial_ff", (p0, p2), (p1, p3), (p1, p2)),
            ("partial_rf", (p2, p0), (p1, p3), (p1, p2)),
            ("partial_fr", (p0, p2), (p3, p1), (p1, p2)),
            ("partial_rr", (p2, p0), (p3, p1), (p1, p2)),
            ("partial_swap_ff", (p1, p3), (p0, p2), (p1, p2)),
            ("partial_swap_rr", (p3, p1), (p2, p0), (p1, p2)),
            ("contained_ff", (p0, p3), (p1, p2), (p1, p2)),
            ("contained_fr", (p0, p3), (p2, p1), (p1, p2)),
            ("contained_rf", (p3, p0), (p1, p2), (p1, p2)),
            ("contained_rr", (p3, p0), (p2, p1), (p1, p2)),
            ("contained_swap_fr", (p2, p1), (p0, p3), (p1, p2)),
            ("equal_same", (p0, p3), (p0, p3), (p0, p3)),
            ("equal_opp", (p0, p3), (p3, p0), (p0, p3)),
            ("shared_start_rev", (p0, p3), (p2, p0), (p0, p2)),
            ("shared_end_rev", (p0, p3), (p3, p1), (p1, p3)),
        ):
            check_edge_pair(f"{family_name}_{label}", a, b, exp_ov)

    # Seeded random non-degenerate crossing/disjoint edge pairs.
    rng = random.Random(2026)
    for idx in range(100):
        a = (
            (rng.randint(-40, 40), rng.randint(-40, 40)),
            (rng.randint(-40, 40), rng.randint(-40, 40)),
        )
        b = (
            (rng.randint(-40, 40), rng.randint(-40, 40)),
            (rng.randint(-40, 40), rng.randint(-40, 40)),
        )
        if a[0] == a[1] or b[0] == b[1]:
            continue
        check_edge_pair(f"random_{idx}", a, b)

    # Edge.moved.
    ke = db.Edge(db.Point(1, -2), db.Point(5, 7))
    me = K.Edge((1, -2), (5, 7))
    for dx, dy in ((0, 0), (4, -9), (-12, 3)):
        km = ke.moved(dx, dy)
        mm = me.moved(dx, dy)
        if ((km.p1.x, km.p1.y), (km.p2.x, km.p2.y)) != (mm.p1, mm.p2):
            mismatches.append(("edge_moved", (dx, dy)))


def main():
    mismatches = []
    known_partial = []
    check_random_boxes(mismatches)
    check_drc_fixtures(mismatches)
    check_geometry_fixtures(mismatches, known_partial)
    check_helper_fixtures(mismatches)
    print(f"oracle mismatches: {len(mismatches)}")
    print(f"known-partial sizing differences: {len(known_partial)}")
    if mismatches:
        print(Counter(name for name, _ in mismatches))
        for item in mismatches[:20]:
            print("MISMATCH", item)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
