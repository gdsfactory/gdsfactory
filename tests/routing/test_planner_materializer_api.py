"""Tests for standalone gf.plan kwargs, gf.materialize public API, Route returns,
handed bends, S-bend planning, bundle waypoints and pass geometry fixes."""

from __future__ import annotations

import math

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.routing.route_bundle import Route as BundleRoute


def _port(
    x: float,
    y: float,
    angle: float,
    xs: gf.CrossSection | None = None,
    *,
    mirror: bool = False,
) -> gf.Port:
    return gf.Port(
        center=(x, y),
        orientation=angle,
        cross_section=xs or gf.get_cross_section("strip"),
        mirror=mirror,
    )


@gf.cell
def _lead_out_bend(r: float = 10.0, lead: float = 3.0) -> gf.Component:
    c = gf.Component()
    arc = c << gf.components.bend_circular(radius=r)
    tail = c << gf.components.straight(length=lead)
    tail.connect("o1", arc.ports["o2"])
    c.add_port("o1", port=arc.ports["o1"])
    c.add_port("o2", port=tail.ports["o2"])
    return c


@gf.materializer(domain="optical", bend=10, sbend={"max_offset": 20})
def _sbend_waveguide(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    leftover: list[gf.Spine] = []
    for spine in spines:
        xs = spine.start.cross_section
        runs = gf.materialize.place_sbends(
            c,
            spine,
            lambda dy, xs=xs: gf.components.bend_s(size=(30, dy), cross_section=xs),
            max_offset=20,
        )
        runs = gf.materialize.place_bends_at_corners(
            c, runs, gf.components.bend_euler(radius=10, cross_section=xs)
        )
        leftover.extend(gf.materialize.place_straights(c, runs, gf.components.straight))
    return leftover


@gf.materializer(domain="optical", bend=10)
def _strip_waveguide(c: gf.Component, spines: list[gf.Spine]) -> list[gf.Spine]:
    leftover: list[gf.Spine] = []
    for spine in spines:
        xs = spine.start.cross_section
        runs = gf.materialize.place_bends_at_corners(
            c, spine, gf.components.bend_euler(radius=10, cross_section=xs)
        )
        leftover.extend(gf.materialize.place_straights(c, runs, gf.components.straight))
    return leftover


@gf.cell
def _offset_straight(
    length: float = 10.0, cross_section: gf.CrossSection | str = "strip"
) -> gf.Component:
    xs = gf.get_cross_section(cross_section)
    c = gf.Component()
    c.add_rectangle((1, 0), 5.0, 3.0 - xs.width / 2, 5.0 + length, 3.0 + xs.width / 2)
    c.add_port("o1", center=(5.0, 3.0), orientation=180, cross_section=xs)
    c.add_port("o2", center=(5.0 + length, 3.0), orientation=0, cross_section=xs)
    return c


@gf.cell
def _offset_taper(
    cross_section1: gf.CrossSection | str = "strip",
    cross_section2: gf.CrossSection | str = "strip",
) -> gf.Component:
    xs1 = gf.get_cross_section(cross_section1)
    xs2 = gf.get_cross_section(cross_section2)
    c = gf.Component()
    c.add_polygon(
        [
            (4.0, 2.0 - xs1.width / 2),
            (14.0, 2.0 - xs2.width / 2),
            (14.0, 2.0 + xs2.width / 2),
            (4.0, 2.0 + xs1.width / 2),
        ],
        layer=(1, 0),
    )
    c.add_port("o1", center=(4.0, 2.0), orientation=180, cross_section=xs1)
    c.add_port("o2", center=(14.0, 2.0), orientation=0, cross_section=xs2)
    return c


def test_public_materialize_exports_and_measure_bend() -> None:
    for name in (
        "UnplacedError",
        "bends_and_straights",
        "chain",
        "link",
        "measure_bend",
        "place",
        "place_all",
        "place_bends",
        "place_bends_at_corners",
        "place_crossings",
        "place_extrude",
        "place_sbends",
        "place_straights",
        "place_taper_polygon",
        "place_tapers",
        "plot_spines",
        "require_placed",
        "run_atomic",
    ):
        assert hasattr(gf.materialize, name)
    assert gf.UnplacedError is gf.materialize.UnplacedError
    assert gf.Route is BundleRoute

    arms = gf.materialize.measure_bend(_lead_out_bend())
    assert arms == pytest.approx((10.0, 13.0))

    pair = [(_port(0, 0, 0), _port(100, 23, 180))]
    (path,) = gf.plan.manhattan(pair, bend=arms)
    assert isinstance(path, gf.Spine)
    assert len(path.points) == 4 and path.length == pytest.approx(123.0)


def test_standalone_direct_kwargs_override_properties() -> None:
    pair = [(_port(0, 0, 0), _port(100, 23, 180))]
    # Explicit bend overrides properties["bend"].
    (tight,) = gf.plan.manhattan(pair, bend=(10, 13), properties={"bend": 20})
    (detour,) = gf.plan.manhattan(pair, bend=20, properties={"bend": [10, 13]})
    assert isinstance(tight, gf.Spine) and len(tight.points) == 4
    assert isinstance(detour, gf.Spine) and len(detour.points) == 6

    # Direct kwargs work on astar, loopback and manhattan_shape without properties.
    grid = np.zeros((40, 30), dtype=bool)
    (a_path,) = gf.plan.astar(
        [(_port(2, 5, 0), _port(35, 20, 180))], blocked_grid=grid, bend=2
    )
    assert isinstance(a_path, gf.Spine)

    (loop,) = gf.plan.loopback(
        [(_port(0, 80, 0), _port(0, 0, 0))], bend=10, d_loop=50, inside=True
    )
    assert isinstance(loop, gf.Spine)

    (shape,) = gf.plan.manhattan_shape([(_port(0, 0, 0), _port(100, 40, 180))], bend=10)
    assert isinstance(shape, gf.Spine)

    # Direct width & bend on bundle override properties.
    p0 = (_port(0, 0, 0), _port(100, 30, 180))
    p1 = (_port(0, 20, 0), _port(100, 50, 180))
    b0, b1 = gf.plan.bundle(
        [p0, p1], bend=5, width=6, separation=4, properties={"bend": 15, "width": 1}
    )
    assert isinstance(b0, gf.Spine) and isinstance(b1, gf.Spine)
    assert b0.points[1, 0] - b1.points[1, 0] == pytest.approx(6.0)


def test_handed_bend_footprints_in_manhattan() -> None:
    # Left turn needs (10, 13), right turn needs (5, 7).
    # Stepping up (+y) turns left then right -> middle leg needs left.exit + right.entry = 13 + 5 = 18.
    # Stepping down (-y) turns right then left -> middle leg needs right.exit + left.entry = 7 + 10 = 17.
    up_fit = [(_port(0, 0, 0), _port(100, 18, 180))]
    up_tight = [(_port(0, 0, 0), _port(100, 17, 180))]
    down_fit = [(_port(0, 0, 0), _port(100, -17, 180))]

    handed_tuple = ((10, 13), (5, 7))
    handed_dict = {"left": [10, 13], "right": [5, 7]}

    for bend in (handed_tuple, handed_dict):
        (p_up_fit,) = gf.plan.manhattan(up_fit, bend=bend)
        (p_up_tight,) = gf.plan.manhattan(up_tight, bend=bend)
        (p_down_fit,) = gf.plan.manhattan(down_fit, bend=bend)
        assert isinstance(p_up_fit, gf.Spine) and len(p_up_fit.points) == 4
        assert isinstance(p_up_tight, gf.Spine) and len(p_up_tight.points) == 6
        assert isinstance(p_down_fit, gf.Spine) and len(p_down_fit.points) == 4

    # Also works via properties["bend"].
    (from_props,) = gf.plan.manhattan(down_fit, properties={"bend": handed_dict})
    assert isinstance(from_props, gf.Spine) and len(from_props.points) == 4


def test_manhattan_sbend_max_offset_plans_and_materializes_sbend() -> None:
    xs = gf.get_cross_section("strip")
    pair = [(_port(0, 0, 0, xs), _port(80, 6, 180, xs))]

    # Without sbend_max_offset, bend=10 forces a 4-turn detour around a 6 um jog.
    (detour,) = gf.plan.manhattan(pair, bend=10)
    assert isinstance(detour, gf.Spine) and len(detour.points) == 6

    # With sbend_max_offset=20 (or via materializer properties), emits a centered 2-turn Z-step.
    (step_direct,) = gf.plan.manhattan(pair, bend=10, sbend_max_offset=20)
    (step_props,) = gf.plan.manhattan(pair, properties=_sbend_waveguide.properties)
    assert isinstance(step_direct, gf.Spine) and len(step_direct.points) == 4
    assert isinstance(step_props, gf.Spine)
    np.testing.assert_array_equal(step_direct.points, step_props.points)

    c = gf.Component("sbend_planned")
    routes = _sbend_waveguide(c, [step_props])
    assert len(routes) == 1
    assert any(inst.cell.function_name == "bend_s" for inst in routes[0].instances)


def test_bundle_waypoints_corridor() -> None:
    xs = gf.get_cross_section("strip")
    pairs = [(_port(0, y, 0, xs), _port(180, y, 180, xs)) for y in (0, 15, 30)]
    corridor = [(60, 80), (120, 80)]
    spines = gf.plan.bundle(pairs, bend=10, separation=5, waypoints=corridor)
    assert len(spines) == 3
    assert all(isinstance(s, gf.Spine) for s in spines)
    # Every lane rises into the y ~ 80 corridor with 5 um pitch.
    ys = sorted(float(s.points[2, 1]) for s in spines if isinstance(s, gf.Spine))
    assert np.allclose(np.diff(ys), 5.0, atol=1e-6)
    assert ys[1] == pytest.approx(80.0)
    c = gf.Component("corridor_mat")
    routes = gf.materialize.place_all(
        c,
        lambda comp, work: gf.materialize.bends_and_straights(comp, work, radius=10),
        spines,
    )
    assert len(routes) == 3
    assert all(r.n_bend90 == 4 for r in routes)

    with pytest.raises(ValueError, match="axis-aligned"):
        gf.plan.bundle(pairs, waypoints=[(0, 0), (50, 50)])
    with pytest.raises(ValueError, match="at least two distinct"):
        gf.plan.bundle(pairs, waypoints=[(10, 10)])


def test_checked_materializer_returns_routes_with_physical_length_and_zero_length_parity() -> (
    None
):
    c = gf.Component("route_results")
    left = c << gf.components.straight(length=10)
    right = c << gf.components.straight(length=10)
    right.move((110, 40))
    touch = c << gf.components.straight(length=10)
    touch.move((10, 0))

    (elbow,) = gf.plan.manhattan([(left.ports["o2"], right.ports["o1"])], bend=10)
    coincident = gf.Spine([(10, 0), (10, 0)], left.ports["o2"], touch.ports["o1"])
    assert isinstance(elbow, gf.Spine)

    routes = _strip_waveguide(c, [coincident, elbow])
    assert len(routes) == 2
    assert routes[0].spine is coincident and routes[0].instances == ()
    assert routes[1].spine is elbow
    assert routes[1].n_bend90 == 2
    assert len(routes[1].instances) == 4  # 2 bends + 2 straights (first leg == bend)
    # Euler bends are shorter than sharp Manhattan corners.
    assert routes[1].physical_length is not None
    assert 0 < routes[1].physical_length < routes[1].length
    assert math.isclose(
        routes[1].physical_length,
        sum(inst.cell.info["length"] for inst in routes[1].instances),
        rel_tol=1e-9,
    )


def test_place_straights_and_tapers_align_non_origin_ports() -> None:
    xs1 = gf.CrossSection("w1", bands=[((1, 0), -0.25, 0.25)], domain="optical")
    xs2 = gf.CrossSection("w2", bands=[((1, 0), -0.75, 0.75)], domain="optical")

    c = gf.Component("aligned")
    spine = gf.Spine([(10.0, 20.0), (40.0, 20.0)], xs1, xs2)
    rem = gf.materialize.place_tapers(
        c, spine, lambda a, b: _offset_taper(cross_section1=a, cross_section2=b)
    )
    rem = gf.materialize.place_straights(c, rem, _offset_straight)
    assert rem == []
    taper_ref, straight_ref = list(c.insts)
    assert taper_ref.ports["o1"].center == pytest.approx((10.0, 20.0))
    assert taper_ref.ports["o2"].center == pytest.approx((20.0, 20.0))
    assert straight_ref.ports["o1"].center == pytest.approx((20.0, 20.0))
    assert straight_ref.ports["o2"].center == pytest.approx((40.0, 20.0))


def test_place_taper_polygon_respects_asymmetric_reflection() -> None:
    # Asymmetric cross-sections: offset band (1, 2) sits on -y when unmirrored
    # and on +y when mirrored. Both taper and straight must stay on the same side.
    xs_narrow = gf.CrossSection(
        "asym_narrow",
        bands=[((1, 0), -0.25, 0.25), ((2, 0), 1.0, 2.0)],
        domain="electrical",
    )
    xs_wide = gf.CrossSection(
        "asym_wide",
        bands=[((1, 0), -0.5, 0.5), ((2, 0), 2.0, 4.0)],
        domain="electrical",
    )

    for mirror, sign in ((False, -1.0), (True, 1.0)):
        p_start = _port(0, 0, 0, xs_narrow, mirror=mirror)
        p_end = _port(40, 0, 180, xs_wide, mirror=not mirror)
        spine = gf.Spine([(0, 0), (40, 0)], p_start, p_end)

        c = gf.Component(f"taper_poly_{mirror}")
        rem = gf.materialize.place_taper_polygon(
            c, spine, lambda _a, _b: 20.0, at="start"
        )
        rem = gf.materialize.place_extrude(c, rem)
        assert rem == []
        polys = c.get_polygons(merge=True, by="tuple")[(2, 0)]
        assert len(polys) == 1
        pts = np.asarray(polys[0])
        if sign > 0:
            assert pts[:, 1].min() == pytest.approx(1.0)
            assert pts[:, 1].max() == pytest.approx(4.0)
        else:
            assert pts[:, 1].max() == pytest.approx(-1.0)
            assert pts[:, 1].min() == pytest.approx(-4.0)
