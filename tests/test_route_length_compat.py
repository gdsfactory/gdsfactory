"""A route's gdsfactory length lives on `Route.route_length`.

gdsfactory10 routes return a `gf.Spine`, so `Route.length` is the spine's polyline
length in µm (`specs/gdsf-python.md`). The ported tests that read gdsfactory's
length off `.length` are accepted divergences; these keep the values they
asserted pinned on `route_length`."""

from __future__ import annotations

import pytest

import gdsfactory as gf


def test_route_bundle_small_route_length() -> None:
    c = gf.Component()
    c1 = c << gf.components.mmi2x2()
    c2 = c << gf.components.mmi2x2()
    c2.dmove((100, 40))
    routes = gf.routing.route_bundle(
        c,
        [c1.ports["o3"], c1.ports["o4"]],
        [c2.ports["o2"], c2.ports["o1"]],
        separation=5.0,
        cross_section="strip",
        sort_ports=True,
    )
    for route in routes:
        assert route.route_length == pytest.approx(107774.356)


def test_route_bundle_electrical_obstacle_route_length() -> None:
    c = gf.Component()
    ptop = c << gf.components.pad_array(columns=2, port_orientation=270)
    pbot = c << gf.components.pad_array(columns=2, port_orientation=270)
    ptop.dmovex(300)
    ptop.dmovey(300)
    obstacle = c << gf.c.rectangle(size=(100, 100), layer="M3")
    obstacle.dymin = pbot.dymax
    obstacle.dxmin = pbot.dxmax + 10
    routes = gf.routing.route_bundle_electrical(
        c,
        reversed(pbot.ports),
        ptop.ports,
        start_straight_length=100,
        separation=20,
        bboxes=[obstacle.bbox()],
        cross_section=gf.cross_section.metal_routing,
    )
    assert [route.route_length for route in routes] == [700000, 1060000]


@pytest.mark.parametrize("radius", [20.0, 50.0])
def test_route_dubins_route_length_sums_the_placed_cells(radius: float) -> None:
    xs = gf.cross_section.strip()
    c = gf.Component()
    start = c.add_port("start", center=(0, 0), orientation=0, cross_section=xs)
    end = c.add_port("end", center=(150, 80), orientation=210, cross_section=xs)
    route = gf.routing.route_dubins(c, start, end, xs, radius=radius)
    assert route.route_length == pytest.approx(
        sum(instance.cell.info["length"] for instance in route.instances), abs=0.002
    )
