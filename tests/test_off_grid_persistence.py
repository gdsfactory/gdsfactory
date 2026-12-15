"""Off-grid exact-reference persistence, cache-hit parity, and crack-free GDS export.

Covers what `docs/notebooks/all_angle.md` checks plus cache-hit parity:
- Exact references (`add_ref_off_grid` and `connect` to an exact port) survive
  staging and cache read-back with identical `insts`, `has_off_grid_placements`,
  `off_grid`, `bbox`, and `get_netlist()`.
- 3-level `(C, P, G)` hierarchy rounds vertices once (0.00 nm gap across all
  non-`rot30` placements; `<= 1.415 nm` on the accepted `rot30`-without-export
  edge case).
- GDS write -> read-back -> merge has 0 cracks (`< 5 dbu` edge-to-edge gaps),
  0 off-grid placements, and 0 orphan top cells across:
  - `route_bundle_all_angle` (miss, cache hit, on-grid parent, off-grid parent),
  - all-angle materializers (`place_bends` + `place_straights` with `off_grid=True`),
  - 3-level and 4-level off-grid hierarchies built from cached cells.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt
import numpy as np
import pytest
from gdsfactory._materializers import Spine, chain, place_bends, place_straights
from gdsfactory.read.import_gds import import_gds_multiple_top_cells

OFF = 0.0004  # 0.4 nm (sub-dbu)
LAYER = (1, 0)
CRACK_DBU = 5


def _seg_dist(
    points: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, np.ndarray]:
    ab = b - a
    t = ((points[:, None, :] - a[None]) * ab[None]).sum(-1)
    t = np.clip(t / np.maximum((ab * ab).sum(-1), 1e-30)[None], 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((points[:, None, :] - nearest) ** 2).sum(-1))
    i = np.unravel_index(d.argmin(), d.shape)[0]
    return float(d.min()), points[i]


def _gap(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
    d1, w1 = _seg_dist(p, q, np.roll(q, -1, 0))
    d2, w2 = _seg_dist(q, p, np.roll(p, -1, 0))
    return (d1, w1) if d1 <= d2 else (d2, w2)


def _measure_cracks(
    c: gf.Component, gds_path: Path
) -> tuple[int, list[tuple[float, tuple[float, float]]]]:
    """Write `c` to GDS, read back, verify no off-grid refs, merge, and find cracks."""
    c.write_gds(gds_path)
    rb = gf.import_gds(gds_path)
    assert not rb.has_off_grid_placements, (
        f"{gds_path.name} leaked an off-grid Sref into GDS"
    )
    polys = rb.get_polygons_points(merge=True, layer=LAYER)
    polys = [np.round(np.asarray(p, dtype=float) * 1000) for p in polys]

    parent = list(range(len(polys)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    cracks: list[tuple[float, tuple[float, float]]] = []
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            d, where = _gap(polys[i], polys[j])
            if d == 0:
                parent[root(i)] = root(j)
            elif d < CRACK_DBU:
                cracks.append(
                    (
                        round(d, 3),
                        (
                            round(float(where[0]) / 1000, 3),
                            round(float(where[1]) / 1000, 3),
                        ),
                    )
                )
    regions = len({root(i) for i in range(len(polys))})
    return regions, cracks


@pytest.mark.parametrize(
    "cell_name", ["coupler_bend", "via_stack_corner45_extended", "crossing45"]
)
def test_exact_off_grid_library_cells_match_on_miss_and_hit(
    tmp_path: Path, cell_name: str
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    factory = getattr(gf.components, cell_name)
    c_miss = factory()
    c_hit = factory()

    assert c_miss.off_grid == c_hit.off_grid is True
    assert c_miss.has_off_grid_placements == c_hit.has_off_grid_placements is True
    assert len(c_miss.insts) == len(c_hit.insts) > 0
    assert c_miss.bbox() == c_hit.bbox()
    assert c_miss.get_netlist() == c_hit.get_netlist()


def test_coupler_bend_parent_gds_export_has_no_off_grid_srefs_or_orphans(
    tmp_path: Path,
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    # Warm cache, then place cached `coupler_bend` on-grid and off-grid.
    gf.components.coupler_bend()
    cb = gf.components.coupler_bend()
    assert len(cb.insts) == 3
    assert sorted(cb.get_netlist()["ports"]) == ["o1", "o2", "o3", "o4"]
    assert len(cb.get_netlist()["nets"]) == 1

    p_on = gf.Component("parent_on_grid")
    p_on << cb
    on_gds = tmp_path / "on.gds"
    p_on.write_gds(on_gds)
    assert list(import_gds_multiple_top_cells(on_gds).keys()) == ["parent_on_grid"]
    assert not gf.import_gds(on_gds).has_off_grid_placements

    p_off = gf.Component("parent_off_grid")
    p_off.add_ref_off_grid(cb, 1.3, 2.7, angle=30.0)
    off_gds = tmp_path / "off.gds"
    p_off.write_gds(off_gds)
    assert list(import_gds_multiple_top_cells(off_gds).keys()) == ["parent_off_grid"]
    assert not gf.import_gds(off_gds).has_off_grid_placements


def _leaf(kind: str) -> gf.Component:
    if kind == "grid":
        return gf.components.straight(length=10)
    return gf.components.bend_euler_all_angle(angle=37)


def _place(holder: gf.Component, child: gf.Component, mode: str) -> Any:
    if mode == "grid":
        return holder.add_ref(child)
    if mode == "snap":
        return holder.add_ref(child, OFF, 0)
    if mode == "exact":
        return holder.add_ref_off_grid(child, OFF, 0)
    return holder.add_ref(child, angle=30)


def test_three_level_hierarchy_single_rounding_matrix(tmp_path: Path) -> None:
    """The 3-level `(C, P, G)` matrix from `docs/notebooks/all_angle.md`."""
    gf.open_store(str(tmp_path / "store.gdsf"))
    modes = ["grid", "snap", "exact", "rot30"]

    @gf.cell
    def P(c_kind: str, p_mode: str, export: bool) -> gf.Component:
        c = gf.Component()
        ref = _place(c, _leaf(c_kind), p_mode)
        if export:
            for port in ref.ports:
                c.add_port(port.name, port=port)
        return c

    @gf.cell
    def G(c_kind: str, p_mode: str, export: bool, g_mode: str) -> gf.Component:
        c = gf.Component()
        _place(c, P(c_kind, p_mode, export), g_mode)
        return c

    def points(c: gf.Component) -> list[tuple[float, float]]:
        return [
            pt
            for polys in c.get_polygons_points().values()
            for poly in polys
            for pt in poly
        ]

    def max_gap_nm(a: gf.Component, b: gf.Component) -> float:
        pa, pb = points(a), points(b)
        return 1000.0 * max(min(math.dist(p, q) for q in pb) for p in pa)

    for c_kind, p_mode, g_mode in itertools.product(
        ["grid", "exact"], modes, ["exact", "rot30"]
    ):
        no_export = G(c_kind, p_mode, False, g_mode)
        with_export = G(c_kind, p_mode, True, g_mode)
        # Cache hit must match miss.
        with_export_hit = G(c_kind, p_mode, True, g_mode)
        assert len(with_export.insts) == len(with_export_hit.insts)
        assert with_export.off_grid == with_export_hit.off_grid

        gap = max_gap_nm(no_export, with_export)
        if p_mode != "rot30":
            assert gap == 0.0, (c_kind, p_mode, g_mode, gap)
        else:
            assert gap <= 1.415, (c_kind, p_mode, g_mode, gap)


@pytest.mark.parametrize(
    "bend",
    ["bend_euler_all_angle", "bend_circular_all_angle", "bend_topic_all_angle"],
)
def test_route_bundle_all_angle_crack_free_across_cache_and_parents(
    tmp_path: Path, bend: str
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def bundle_cell(bend_name: str = bend) -> gf.Component:
        c = gf.Component()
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
            bend=bend_name,
            cross_section="strip",
        )
        return c

    c_miss = bundle_cell(bend_name=bend)
    c_hit = bundle_cell(bend_name=bend)
    assert len(c_miss.insts) == len(c_hit.insts)
    assert c_miss.get_netlist() == c_hit.get_netlist()

    for label, comp in [
        ("miss", c_miss),
        ("hit", c_hit),
    ]:
        regions, cracks = _measure_cracks(comp, tmp_path / f"{bend}_{label}.gds")
        assert regions == 3 and not cracks, (bend, label, regions, cracks)

    p_on = gf.Component(f"pon_{bend}")
    p_on << c_hit
    regions, cracks = _measure_cracks(p_on, tmp_path / f"{bend}_parent_on.gds")
    assert regions == 3 and not cracks, (bend, "parent_on", regions, cracks)

    p_off = gf.Component(f"poff_{bend}")
    p_off.add_ref_off_grid(c_hit, 0.4, 0.3, angle=17.0)
    regions, cracks = _measure_cracks(p_off, tmp_path / f"{bend}_parent_off.gds")
    assert regions == 3 and not cracks, (bend, "parent_off", regions, cracks)


@pytest.mark.parametrize(
    "bend", [gf.components.bend_euler_all_angle, gf.components.bend_circular_all_angle]
)
def test_all_angle_materializer_bundle_crack_free(
    tmp_path: Path, bend: gt.ComponentSpecOrComponent
) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    c = gf.Component(f"mat_{bend.__name__}")
    pairs = []
    for i in range(3):
        a = c << gf.components.straight(length=10)
        a.move((0, 10 * i))
        b = c << gf.components.straight(length=10)
        b.dmove((150, 60 + 10 * i))
        b.rotate(30)
        pairs.append((a.ports["o2"], b.ports["o1"]))

    def spine(
        p1: tuple[float, float],
        p2: tuple[float, float],
        out: float = 15.0,
        back: float = 10.0,
    ) -> Spine:
        a0, b0 = np.array(p1.center), np.array(p2.center)
        da = np.array(
            [np.cos(np.radians(p1.orientation)), np.sin(np.radians(p1.orientation))]
        )
        db = np.array(
            [np.cos(np.radians(p2.orientation)), np.sin(np.radians(p2.orientation))]
        )
        return Spine(np.array([a0, a0 + out * da, b0 + back * db, b0]), p1, p2)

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
    regions, cracks = _measure_cracks(c, tmp_path / f"mat_{bend.__name__}.gds")
    assert regions == 3 and not cracks, (bend.__name__, regions, cracks)


def test_four_level_cached_off_grid_hierarchy_is_crack_free(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def P_cell() -> gf.Component:
        c = gf.Component()
        b = c.add_ref_off_grid(gf.components.bend_euler_all_angle(angle=37), OFF, 0)
        s = c.add_ref(gf.components.straight(length=5))
        s.connect("o1", b["o2"])
        c.add_port("o1", port=b["o1"])
        c.add_port("o2", port=s["o2"])
        return c

    @gf.cell
    def G_cell() -> gf.Component:
        c = gf.Component()
        p1 = c.add_ref_off_grid(P_cell(), 0.0003, 0.0002, angle=13.0)
        p2 = c.add_ref(P_cell())
        p2.connect("o1", p1["o2"])
        c.add_port("o1", port=p1["o1"])
        c.add_port("o2", port=p2["o2"])
        return c

    g_miss = G_cell()
    g_hit = G_cell()
    assert len(g_miss.insts) == len(g_hit.insts) == 2
    assert g_miss.get_netlist() == g_hit.get_netlist()

    for label, comp in [("G_miss", g_miss), ("G_hit", g_hit)]:
        regions, cracks = _measure_cracks(comp, tmp_path / f"{label}.gds")
        assert regions == 1 and not cracks, (label, regions, cracks)

    gg = gf.Component("GG")
    gg.add_ref_off_grid(g_hit, 0.0004, 0.0004, angle=29.0)
    regions, cracks = _measure_cracks(gg, tmp_path / "GG.gds")
    assert regions == 1 and not cracks, ("GG", regions, cracks)


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("loop_mirror", lambda: gf.c.loop_mirror(bend90=gf.c.bend_circular)),
        ("mzi_hermite", lambda: gf.c.mzi(bend=gf.c.bend_modified_hermite)),
        ("ring_single", lambda: gf.c.ring_single()),
        ("grating_coupler_tree", lambda: gf.c.grating_coupler_tree()),
    ],
)
def test_off_grid_rotation_preserves_t_junction_continuity(
    tmp_path: Path, name: str, factory: Callable[..., Any]
) -> None:
    """Baking a rotated hierarchical cell must not open cracks at internal T-junctions."""
    gf.open_store(str(tmp_path / "store.gdsf"))
    comp = factory()
    unrot_regions, unrot_cracks = _measure_cracks(comp, tmp_path / f"{name}_unrot.gds")
    assert not unrot_cracks, (name, unrot_cracks)

    top = gf.Component(f"rot_{name}")
    ref = top << comp
    ref.rotate(17.3)
    ref.move((0.1234, 0.4321))
    rot_regions, rot_cracks = _measure_cracks(top, tmp_path / f"{name}_rot.gds")
    assert rot_regions == unrot_regions and not rot_cracks, (
        name,
        unrot_regions,
        rot_regions,
        rot_cracks,
    )
