"""Bend conformance: every bend in every place a bend is used.

Each bend runs through routers, spirals, couplers, rings and bend chains. Every
result must:

- build without errors or routing warnings;
- draw the expected number of waveguide polygons, without cracks (no space
  below 10 nm between polygons);
- keep the same polygons, without cracks, when placed at an off-grid angle;
- keep the drawn spacing that the cell or router promises, where it promises one;
- for fixed-length cells, have the requested length.

Add new bends to ``MANHATTAN_BENDS`` or ``ALL_ANGLE_BENDS``, or to ``NOT_BENDS``
with the reason. ``test_every_bend_is_classified`` fails for unclassified cells.
Known failures are listed in ``KNOWN_FAILURES`` with their issue and are strict
xfails, so they show up as soon as they are fixed.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import gdsfactory as gf
import numpy as np
import pytest
import shapely
from gdsfactory.typings import ComponentSpec
from shapely.geometry.polygon import orient

WG = (1, 0)
CRACK = 0.010  # um (10 nm), smaller spaces between polygons are cracks
NOTCH_STEP = 0.100  # um (100 nm), outline discretization steps ignored in self-notch
TOLERANCE = 0.002  # um (2 nm), grid rounding of off-grid shapes

MANHATTAN_BENDS: dict[str, ComponentSpec] = {
    "bend_euler": "bend_euler",
    "bend_euler_p0.5": partial(gf.components.bend_euler, p=0.5),
    "bend_circular": "bend_circular",
    "bend_modified_hermite": "bend_modified_hermite",
    "bend_topic": "bend_topic",
}
ALL_ANGLE_BENDS: dict[str, ComponentSpec] = {
    "bend_euler_all_angle": "bend_euler_all_angle",
    "bend_circular_all_angle": "bend_circular_all_angle",
    "bend_modified_hermite_all_angle": "bend_modified_hermite_all_angle",
    "bend_topic_all_angle": "bend_topic_all_angle",
}
NOT_BENDS = {
    # 180 degree versions of the bends above
    "bend_circular180": "180 degree alias of bend_circular",
    "bend_euler180": "180 degree alias of bend_euler",
    "bend_modified_hermite180": "180 degree alias of bend_modified_hermite",
    "bend_topic180": "180 degree alias of bend_topic",
    # s-bends: no angle, routers use them as sbend
    "bend_s": "s-bend",
    "bend_s_offset": "s-bend",
    "bend_euler_s": "s-bend",
    "bend_modified_hermite_s": "s-bend",
    "bend_topic_s": "s-bend",
    "bend_s_mode_converter": "s-bend mode converter",
    # bends with extra structures or ports
    "bend_circular_heater": "heater bend with electrical ports",
}


@dataclass
class Result:
    component: gf.Component
    polygons: int | None  # expected waveguide polygons, None: don't check
    spacing: float | None = None  # promised drawn spacing in um, None: none
    length: tuple[float, float] | None = None  # (requested, drawn) length in um


def _two_straights(
    c: gf.Component, dx: float, dy: float, rotation: float = 90, **kwargs: object
) -> tuple[gf.Instance, gf.Instance]:
    a = c << gf.components.straight(length=10, **kwargs)
    b = c << gf.components.straight(length=10, **kwargs)
    b.rotate(rotation)
    b.move((dx, dy))
    return a, b


def _bundle_ports(c: gf.Component) -> tuple[list[gf.Port], list[gf.Port]]:
    for i in range(4):
        a = c << gf.components.straight(length=10)
        a.move((0, 20 * i))
        b = c << gf.components.straight(length=10)
        b.move((300, 150 + 20 * i))
        c.add_port(f"a{i}", port=a.ports["o2"])
        c.add_port(f"b{i}", port=b.ports["o1"])
    return [c.ports[f"a{i}"] for i in range(4)], [c.ports[f"b{i}"] for i in range(4)]


def route_l(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 100)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o1"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_z(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 50, rotation=0)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o1"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_u(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 0, 60, rotation=180)
    gf.routing.route_single(
        c, a.ports["o2"], b.ports["o2"], bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_steps(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 200, 120, rotation=0)
    gf.routing.route_single(
        c,
        a.ports["o2"],
        b.ports["o1"],
        bend=bend,
        cross_section="strip",
        steps=[{"dx": 60}, {"dy": 60}, {"dx": 60}, {"dy": 60}],
    )
    return Result(c, 1)


def route_auto_taper(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 100, 100, width=1.0)
    gf.routing.route_single(
        c,
        a.ports["o2"],
        b.ports["o1"],
        bend=bend,
        cross_section="strip",
        auto_taper=True,
        allow_width_mismatch=True,
    )
    return Result(c, 1)


def route_bundle(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c, ports1, ports2, bend=bend, cross_section="strip", separation=3
    )
    return Result(c, 4, spacing=3)


def route_bundle_waypoints(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c,
        ports1,
        ports2,
        bend=bend,
        cross_section="strip",
        separation=3,
        waypoints=[(100, 30), (100, 250), (200, 250)],
    )
    return Result(c, 4, spacing=3)


def route_bundle_start_end(bend: ComponentSpec) -> Result:
    c = gf.Component()
    ports1, ports2 = _bundle_ports(c)
    gf.routing.route_bundle(
        c,
        ports1,
        ports2,
        bend=bend,
        cross_section="strip",
        separation=3,
        start_straight_length=20,
        end_straight_length=20,
    )
    return Result(c, 4, spacing=3)


def route_south(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_south(c, mmi, bend=bend, cross_section="strip")
    return Result(c, 1)


def route_ports_to_side(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_ports_to_side(
        c, ports=mmi.ports, side="south", cross_section="strip", bend=bend
    )
    return Result(c, 1)


def route_astar(bend: ComponentSpec) -> Result:
    c = gf.Component()
    a, b = _two_straights(c, 80, 80)
    obstacle = c << gf.components.rectangle(size=(20, 20), layer=(2, 0))
    obstacle.move((30, -10))
    gf.routing.route_astar(
        c,
        a.ports["o2"],
        b.ports["o1"],
        cross_section="strip",
        bend=bend,
        avoid_layers=[(2, 0)],
        distance=2,
        resolution=1,
    )
    return Result(c, 1)


def add_fiber_array(bend: ComponentSpec) -> Result:
    c = gf.routing.add_fiber_array(
        gf.components.mmi2x2(), bend=bend, cross_section="strip"
    )
    return Result(c, None)


def add_edge_couplers(bend: ComponentSpec) -> Result:
    # facet leads two ports around the device: turns of both hands
    c = gf.routing.add_edge_couplers(
        gf.components.mmi2x2(), width=600, facet="east", bend=bend
    )
    return Result(c, 1)


def add_fiber_array_group(bend: ComponentSpec) -> Result:
    c = gf.routing.add_fiber_array_group([gf.components.mmi2x2()] * 2, bend=bend)
    return Result(c, None)


def spiral(bend: ComponentSpec) -> Result:
    # spacing is center to center
    return Result(gf.components.spiral(bend=bend, spacing=3), 1, spacing=2.5)


def spiral_double(bend: ComponentSpec) -> Result:
    # separation is center to center
    return Result(gf.components.spiral_double(bend=bend, separation=2), 1, spacing=1.5)


def spiral_racetrack(bend: ComponentSpec) -> Result:
    # the smallest spacing is 2 um, center to center
    return Result(gf.components.spiral_racetrack(bend=bend), 1, spacing=1.5)


def spiral_racetrack_fixed_length(bend: ComponentSpec) -> Result:
    c = gf.components.spiral_racetrack_fixed_length(bend=bend, length=1000)
    return Result(c, 1, length=(1000, c.info["length"]))


def spiral_racetrack_heater_metal(bend: ComponentSpec) -> Result:
    c = gf.components.spiral_racetrack_heater_metal(bend=bend, spacing=2)
    return Result(c, 1, spacing=1.5)


def coupler90(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler90(bend=bend, gap=0.2), 2, spacing=0.2)


def ring_crow(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_crow(bends=(bend,) * 3), 5, spacing=0.2)


def cutback_bend90(bend: ComponentSpec) -> Result:
    return Result(gf.components.cutback_bend90(component=bend), 1)


def bend_chain(bend: ComponentSpec) -> Result:
    """Bends connected to each other, turning both ways."""
    c = gf.Component()
    previous = c << gf.components.straight(length=5)
    for k in range(6):
        b = c << gf.get_component(bend)
        b.connect("o1", previous.ports["o2"], mirror=bool(k % 2))
        previous = b
    return Result(c, 1)


def route_bundle_all_angle(bend: ComponentSpec) -> Result:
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
        bend=bend,
        cross_section="strip",
    )
    return Result(c, 3)


def coupler_bend(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_bend(bend=bend), 2, spacing=0.2)


def ring_single_bend_coupler(bend: ComponentSpec) -> Result:
    return Result(
        gf.components.ring_single_bend_coupler(bend_all_angle=bend), 2, spacing=0.2
    )


def ring_double_bend_coupler(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_double_bend_coupler(bend=bend), 3, spacing=0.2)


def coupler_ring(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_ring(bend=bend, gap=0.2), 2, spacing=0.2)


def coupler90bend(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler90bend(bend=bend, gap=0.2), 2, spacing=0.2)


def coupler_broadband(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_broadband(bend=bend), 2, spacing=0.2)


def ring_single(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_single(bend=bend, gap=0.2), 2, spacing=0.2)


def ring_double(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_double(bend=bend, gap=0.2), 3, spacing=0.2)


def ring_double_heater(bend: ComponentSpec) -> Result:
    c = gf.components.ring_double_heater(bend=bend, gap=0.2)
    return Result(c, 3, spacing=0.2)


def ring_single_dut(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_single_dut(bend=bend), 2, spacing=0.2)


def ring_asymmetric(bend: ComponentSpec) -> Result:
    return Result(gf.components.ring_asymmetric(bend=bend), 1)


def ring_crow_couplers(bend: ComponentSpec) -> Result:
    c = gf.components.ring_crow_couplers(bends=(bend,) * 3)
    return Result(c, 5, spacing=0.2)


def mzi(bend: ComponentSpec) -> Result:
    return Result(gf.components.mzi(bend=bend), 1)


def mzit(bend: ComponentSpec) -> Result:
    return Result(gf.components.mzit(bend90=bend), 2, spacing=0.2)


def loop_mirror(bend: ComponentSpec) -> Result:
    return Result(gf.components.loop_mirror(bend90=bend), 1)


def cdsem_bend180(bend: ComponentSpec) -> Result:
    return Result(gf.components.cdsem_bend180(bend90=bend), 4)


def grating_coupler_array(bend: ComponentSpec) -> Result:
    # the grating teeth are separate polygons on the waveguide layer
    c = gf.components.grating_coupler_array(bend=bend, with_loopback=True)
    return Result(c, None)


def grating_coupler_tree(bend: ComponentSpec) -> Result:
    return Result(gf.components.grating_coupler_tree(bend=bend), None)


def delay_snake_sbend(bend: ComponentSpec) -> Result:
    return Result(gf.components.delay_snake_sbend(bend=bend), 1)


def spiral_racetrack_heater_doped(bend: ComponentSpec) -> Result:
    c = gf.components.spiral_racetrack_heater_doped(bend=bend)
    return Result(c, 1, spacing=1.5)


def ring_single_bend_coupler_output(bend: ComponentSpec) -> Result:
    c = gf.components.ring_single_bend_coupler(bend_output=bend)
    return Result(c, 2, spacing=0.19)


def coupler_ring_bend_output(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_ring_bend(bend_output=bend), 2, spacing=0.19)


def route_ports_to_x(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_ports_to_x(
        c, [mmi.ports["o3"], mmi.ports["o4"]], x=100, bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def route_ports_to_y(bend: ComponentSpec) -> Result:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    gf.routing.route_ports_to_y(
        c, [mmi.ports["o3"], mmi.ports["o4"]], y=100, bend=bend, cross_section="strip"
    )
    return Result(c, 1)


def coupler_ring_bend(bend: ComponentSpec) -> Result:
    return Result(gf.components.coupler_ring_bend(bend=bend), 2, spacing=0.2)


MANHATTAN_USES: list[Callable[[ComponentSpec], Result]] = [
    route_l,
    route_z,
    route_u,
    route_steps,
    route_auto_taper,
    route_bundle,
    route_bundle_waypoints,
    route_bundle_start_end,
    route_south,
    route_ports_to_side,
    route_astar,
    add_fiber_array,
    add_edge_couplers,
    add_fiber_array_group,
    spiral,
    spiral_double,
    spiral_racetrack,
    spiral_racetrack_fixed_length,
    spiral_racetrack_heater_metal,
    coupler90,
    ring_crow,
    cutback_bend90,
    bend_chain,
    coupler_ring,
    coupler90bend,
    coupler_broadband,
    ring_single,
    ring_double,
    ring_double_heater,
    ring_single_dut,
    ring_asymmetric,
    ring_crow_couplers,
    mzi,
    mzit,
    loop_mirror,
    cdsem_bend180,
    grating_coupler_array,
    grating_coupler_tree,
    delay_snake_sbend,
    spiral_racetrack_heater_doped,
    ring_single_bend_coupler_output,
    coupler_ring_bend_output,
    route_ports_to_x,
    route_ports_to_y,
]
ALL_ANGLE_USES: list[Callable[[ComponentSpec], Result]] = [
    route_bundle_all_angle,
    coupler_bend,
    ring_single_bend_coupler,
    ring_double_bend_coupler,
    coupler_ring_bend,
]

ISSUES = "https://github.com/gdsfactory/gdsfactory/issues"
# Shared with gdsfactory9: the reason links the issue filed there.
HERMITE_COUPLER = (
    f"bend_modified_hermite couplers need outer-wall matching ({ISSUES}/4982)"
)

KNOWN_FAILURES: dict[tuple[str, str], str] = {
    **{
        ("bend_modified_hermite", use): HERMITE_COUPLER
        for use in (
            "coupler90bend",
            "ring_double",
            "ring_double_heater",
            "ring_single_bend_coupler_output",
            "coupler_ring_bend_output",
        )
    },
    **{
        ("bend_modified_hermite_all_angle", use): HERMITE_COUPLER
        for use in (
            "coupler_bend",
            "ring_single_bend_coupler",
            "ring_double_bend_coupler",
            "coupler_ring_bend",
        )
    },
}


def _polygons(c: gf.Component) -> list[shapely.Polygon]:
    """Merged waveguide polygons on ``WG`` as valid, CCW-oriented Shapely polygons."""
    merged = gf.boolean(c, gf.Component(), "or", layer=WG, layer1=WG, layer2=WG)
    polys: list[shapely.Polygon] = []
    for pts in merged.get_polygons_points(layer=WG):
        poly = shapely.Polygon(pts)
        if not poly.is_valid:
            # GDSII encodes holes via keyhole cutlines; buffer(0) drops the
            # zero-area bridge and recovers exterior + interior rings.
            poly = poly.buffer(0)
        if isinstance(poly, shapely.Polygon):
            if not poly.is_empty:
                polys.append(orient(poly, sign=1.0))
        elif isinstance(poly, shapely.MultiPolygon):
            polys.extend(orient(g, sign=1.0) for g in poly.geoms if not g.is_empty)
    return polys


def _cracks(polys: list[shapely.Polygon]) -> int:
    """Count pairs of distinct polygons separated by less than ``CRACK``."""
    if len(polys) < 2:
        return 0
    tree = shapely.STRtree(polys)
    left, right = tree.query(polys, predicate="dwithin", distance=CRACK)
    return sum(
        1
        for i, j in zip(left, right, strict=True)
        if i < j and polys[i].distance(polys[j]) < CRACK
    )


def _self_notch_spacing(polys: list[shapely.Polygon], search: float) -> float | None:
    """Smallest exterior projection distance (um) between facing edges of one polygon.

    Edges closer than ``NOTCH_STEP`` (100 nm) are outline discretization steps,
    not waveguide spacing.
    """
    best: float | None = None
    for poly in polys:
        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []
        for ring in (poly.exterior, *poly.interiors):
            coords = np.asarray(ring.coords, dtype=np.float64)
            if len(coords) < 3:
                continue
            a = coords[:-1]
            b = coords[1:]
            keep = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]) > 1e-12
            if np.any(keep):
                starts.append(a[keep])
                ends.append(b[keep])
        if not starts:
            continue

        a_pts = np.vstack(starts)
        b_pts = np.vstack(ends)
        delta = b_pts - a_pts
        lengths = np.hypot(delta[:, 0], delta[:, 1])
        tangents = delta / lengths[:, None]
        # orient(poly, sign=1.0) makes exterior CCW and holes CW, so the right
        # normal (ty, -tx) points out of the waveguide into empty space on both.
        out_normals = np.column_stack((tangents[:, 1], -tangents[:, 0]))

        segs = shapely.linestrings(np.stack((a_pts, b_pts), axis=1))
        tree = shapely.STRtree(segs)
        idx_i, idx_j = tree.query(segs, predicate="dwithin", distance=search)
        distinct = idx_i != idx_j
        idx_i = idx_i[distinct]
        idx_j = idx_j[distinct]
        if len(idx_i) == 0:
            continue

        # Facing exterior edges have opposing outward normals.
        facing = np.sum(out_normals[idx_i] * out_normals[idx_j], axis=1) < -1e-9
        idx_i = idx_i[facing]
        idx_j = idx_j[facing]
        if len(idx_i) == 0:
            continue

        ai = a_pts[idx_i]
        ti = tangents[idx_i]
        ni = out_normals[idx_i]
        li = lengths[idx_i]
        da = a_pts[idx_j] - ai
        db = b_pts[idx_j] - ai

        ua = np.sum(da * ti, axis=1)
        ub = np.sum(db * ti, axis=1)
        u_lo = np.maximum(0.0, np.minimum(ua, ub))
        u_hi = np.minimum(li, np.maximum(ua, ub))
        overlap = (u_hi - u_lo) > 1e-9
        if not np.any(overlap):
            continue

        ua = ua[overlap]
        ub = ub[overlap]
        u_lo = u_lo[overlap]
        u_hi = u_hi[overlap]
        ni_o = ni[overlap]
        va = np.sum(da[overlap] * ni_o, axis=1)
        vb = np.sum(db[overlap] * ni_o, axis=1)

        du = ub - ua
        v_lo = va + (u_lo - ua) / du * (vb - va)
        v_hi = va + (u_hi - ua) / du * (vb - va)
        d_proj = np.minimum(v_lo, v_hi)

        valid = (d_proj > NOTCH_STEP) & (d_proj <= search)
        if np.any(valid):
            candidate = float(np.min(d_proj[valid]))
            if best is None or candidate < best:
                best = candidate
    return best


def _min_spacing(polys: list[shapely.Polygon], limit: float) -> float | None:
    """Smallest space (um) between waveguides and between parts of one waveguide."""
    search = limit + 1.0
    spaces: list[float] = []
    if len(polys) >= 2:
        tree = shapely.STRtree(polys)
        left, right = tree.query(polys, predicate="dwithin", distance=search)
        for i, j in zip(left, right, strict=True):
            if i < j:
                d = float(polys[i].distance(polys[j]))
                if d <= search:
                    spaces.append(d)
    notch = _self_notch_spacing(polys, search)
    if notch is not None:
        spaces.append(notch)
    return min(spaces, default=None)


@pytest.mark.parametrize("loops", [0.5, 1.2, 1.5, 2.25, 2.499999])
def test_spiral_double_fractional_turns(loops: float) -> None:
    """Both ports point along the last turn, even close to a half-turn."""
    c = gf.c.spiral_double(
        min_bend_radius=12,
        bend=partial(gf.c.bend_euler, p=0.75, with_arc_floorplan=False),
        separation=1.5,
        cross_section=gf.cross_section.strip(width=0.8),
        number_of_loops=loops,
        npoints=250,
    )
    assert c["o1"].angle == pytest.approx((180 + 360 * loops) % 360)
    assert c["o2"].angle == pytest.approx(360 * loops % 360)
    assert c["o1"].center == pytest.approx(-np.array(c["o2"].center))
    assert not c.insts
    polys = _polygons(c)
    assert len(polys) == 1
    gap = _min_spacing(polys, 0.7)
    assert gap is not None and gap >= 0.7 - TOLERANCE


def test_spiral_double_port_pitch() -> None:
    c = gf.c.spiral_double()
    assert c["o1"].center == pytest.approx((0.0, 22.0))
    assert c["o2"].center == pytest.approx((0.0, -22.0))
    # A standalone Archimedean arm still uses the radial pitch.
    assert gf.c._spiral_archimedean()["o2"].center == pytest.approx((0, 22))


def test_spiral_double_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="core width"):
        gf.c.spiral_double(separation=0.5)
    with pytest.raises(ValueError, match="positive loops"):
        gf.c.spiral_double(number_of_loops=0)
    with pytest.raises(ValueError, match="two points"):
        gf.c.spiral_double(npoints=1)
    with pytest.raises(ValueError, match="bend span"):
        gf.c.spiral_double(bend=gf.c.straight(length=0))
    with pytest.raises(ValueError, match="180 degree"):
        gf.c.spiral_double(bend=gf.c.bend_circular(angle=90))
    xs = gf.cross_section.strip(layer=(42, 0))
    with pytest.raises(ValueError, match="no geometry"):
        gf.c.spiral_double(bend=gf.c.bend_circular(angle=180, cross_section=xs))
    with pytest.raises(ValueError, match="does not fit"):
        gf.c.spiral_double(separation=12)


def _check(use: Callable[[ComponentSpec], Result], bend: ComponentSpec) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = use(bend)
    routing = [str(w.message) for w in caught if "Routing failed" in str(w.message)]
    assert not routing, routing

    component = result.component
    # Match @gf.cell return semantics for raw gf.Component() builders that place
    # plain rotated references (e.g. route_bundle_all_angle's rotated straight).
    if component.has_settled_off_grid_placements:
        component.flatten_to_grid(keep_exact=True)

    polys = _polygons(component)
    cracks = _cracks(polys)
    assert cracks == 0, f"{cracks} cracks"
    if result.polygons is not None:
        assert len(polys) == result.polygons, "waveguide polygons"

    top = gf.Component()
    ref = top << component
    ref.rotate(17.3)
    ref.move((0.1234, 0.4321))
    rotated = _polygons(top)
    assert len(rotated) == len(polys), "polygons placed off-grid"
    assert _cracks(rotated) == 0, "cracks placed off-grid"

    if result.spacing is not None:
        spacing = _min_spacing(polys, result.spacing)
        assert spacing is None or spacing >= result.spacing - TOLERANCE

    if result.length is not None:
        requested, drawn = result.length
        assert drawn == pytest.approx(requested, abs=0.01)


@pytest.mark.parametrize(
    "bend",
    [
        "bend_euler_all_angle",
        partial(gf.c.bend_euler_all_angle, p=0.8, angular_step=1.0),
        "bend_topic_all_angle",
        partial(gf.c.bend_topic_all_angle, p=0.2, npoints=180),
    ],
)
def test_coupler_bend_follows_inner_guide(bend: ComponentSpec) -> None:
    """A 165 degree TOPIC coupler used to keep two cores only 47 nm apart."""
    xi = gf.cross_section.strip(width=0.4)
    xo = gf.cross_section.strip(width=0.8)
    c = gf.c.coupler_bend(
        bend=bend,
        radius=10,
        coupling_angle_coverage=165,
        cross_section_inner=xi,
        cross_section_outer=xo,
    )
    polys = _polygons(c)
    assert len(polys) == 2
    assert polys[0].distance(polys[1]) == pytest.approx(0.2, abs=TOLERANCE)
    # The normal at the 45 degree tangent bisects the quarter turn. Scaling
    # a full bend can pass the minimum-gap check yet open the gap here.
    height = 10 + 0.2 + (xi.width + xo.width) / 2
    normal = shapely.LineString([(0, height), (height, 0)])
    a, b = (p.intersection(normal) for p in polys)
    assert a.distance(b) == pytest.approx(0.2, abs=TOLERANCE)

    _, bus, escape = c.insts
    assert bus["o2"].center == pytest.approx(escape["o1"].center, abs=1e-9)
    assert bus["o2"].angle == pytest.approx(82.5)
    assert escape["o1"].angle == pytest.approx(262.5)
    assert c["o1"].width == c["o3"].width == xo.width
    assert c["o2"].width == c["o4"].width == xi.width
    assert len(c.get_netlist()["nets"]) == 1


@pytest.mark.parametrize("bend", ["bend_euler_all_angle", "bend_topic_all_angle"])
def test_ring_single_partial_coverage(bend: str) -> None:
    c = gf.c.ring_single_bend_coupler(bend_all_angle=bend, coupling_angle_coverage=120)
    polys = _polygons(c)
    assert len(polys) == 2
    assert polys[0].distance(polys[1]) == pytest.approx(0.2, abs=TOLERANCE)


def _params(
    bends: dict[str, ComponentSpec], uses: list[Callable[[ComponentSpec], Result]]
) -> list[object]:
    params = []
    for use in uses:
        for name, bend in bends.items():
            issue = KNOWN_FAILURES.get((name, use.__name__))
            marks = [pytest.mark.xfail(reason=issue, strict=True)] if issue else []
            params.append(
                pytest.param(use, bend, id=f"{use.__name__}-{name}", marks=marks)
            )
    return params


@pytest.mark.parametrize(("use", "bend"), _params(MANHATTAN_BENDS, MANHATTAN_USES))
def test_manhattan_bend(
    use: Callable[[ComponentSpec], Result], bend: ComponentSpec
) -> None:
    _check(use, bend)


@pytest.mark.parametrize(("use", "bend"), _params(ALL_ANGLE_BENDS, ALL_ANGLE_USES))
def test_all_angle_bend(
    use: Callable[[ComponentSpec], Result], bend: ComponentSpec
) -> None:
    _check(use, bend)


def test_every_bend_is_classified() -> None:
    specs = [*MANHATTAN_BENDS.values(), *ALL_ANGLE_BENDS.values()]
    classified = {b for b in specs if isinstance(b, str)} | set(NOT_BENDS)
    cells = {name for name in dir(gf.components) if name.startswith("bend_")}
    assert cells <= classified, sorted(cells - classified)


# Parameters that take a 90 degree or all-angle bend.
BEND_PARAMETERS = {"bend", "bend90", "bends", "bend_output", "bend_all_angle"}
# Cells and routers whose bend is tested through a use with another name.
TESTED_AS = {
    "route_single": "route_l, route_z, route_u, route_steps, route_auto_taper",
    "route_fiber_array": "add_fiber_array",
    "add_fiber_single": "add_fiber_array",
    "route_bundle_from_waypoints": "route_bundle_waypoints",
    "cdsem_all": "cdsem_bend180",
}
# Cells and routers with a bend parameter that don't take a 90 degree bend.
NOT_USES = {
    "coupler": "takes an s-bend",
    "coupler_symmetric": "takes an s-bend",
    "splitter_chain": "takes an s-bend",
    "mode_converter": "takes an s-bend mode converter",
    "add_pads_top": "electrical routing, its bend is a wire corner",
    "add_pads_bot": "electrical routing, its bend is a wire corner",
}


def test_every_bend_user_is_tested() -> None:
    tested = {use.__name__ for use in [*MANHATTAN_USES, *ALL_ANGLE_USES]}
    tested |= set(TESTED_AS) | set(NOT_USES)
    users = set()
    for module in (gf.components, gf.routing):
        for name in dir(module):
            factory = getattr(module, name)
            if name.startswith("_") or not callable(factory):
                continue
            try:
                parameters = inspect.signature(factory).parameters
            except (TypeError, ValueError):
                continue
            if BEND_PARAMETERS & set(parameters):
                users.add(name)
    assert users <= tested, sorted(users - tested)
