from __future__ import annotations

import gdsfactory as gf
import pytest


def test_route_south_mzi_with_bend() -> None:
    c = gf.Component()

    @gf.cell
    def mzi_with_bend() -> gf.Component:
        c = gf.Component()
        bend = c.add_ref(gf.components.bend_euler(radius=10))
        mzi = c.add_ref(gf.components.mzi())
        bend.connect("o1", mzi.ports["o2"])
        c.add_port(name="o1", port=mzi.ports["o1"])
        c.add_port(name="o2", port=bend.ports["o2"])
        return c

    cr = c << mzi_with_bend()
    routes = gf.routing.route_south(c, cr)
    assert len(routes) == 1


def test_route_south_with_auto_taper() -> None:
    c = gf.Component()
    cr = c << gf.components.straight(length=10, width=2)
    routes = gf.routing.route_south(c, cr, auto_taper=True)
    assert len(routes) == 1


def test_route_south_invalid_type() -> None:
    c = gf.Component()
    cr = c << gf.components.mmi2x2()
    with pytest.raises(ValueError, match="not in supported"):
        gf.routing.route_south(c, cr, optical_routing_type=3)


def test_route_south_empty_ports() -> None:
    c = gf.Component()
    cr = c << gf.components.mmi2x2()
    routes = gf.routing.route_south(c, cr, excluded_ports=("o1", "o2", "o3", "o4"))
    assert len(routes) == 0


def test_route_south_with_port_names() -> None:
    c = gf.Component()
    cr = c << gf.components.nxn(north=4, south=2, west=2, east=2)
    routes = gf.routing.route_south(c, cr, port_names=["o7", "o8"])
    assert len(routes) == 2


def test_route_south_nxn() -> None:
    c = gf.Component()
    cr = c << gf.components.nxn(north=4, south=2, west=2, east=2)
    routes = gf.routing.route_south(c, cr)
    assert len(routes) == 6  # 4 north + 2 east ports


def test_route_south_with_io_gratings() -> None:
    c = gf.Component()
    cr = c << gf.components.nxn(north=4, south=2, west=2, east=2)

    gc_line = [c << gf.components.grating_coupler_elliptical() for _ in range(6)]
    for i, gc in enumerate(gc_line[1:], 1):
        gc.movex(gc_line[0].x + i * 127)

    routes = gf.routing.route_south(
        component=c, component_to_route=cr, io_gratings_lines=[gc_line]
    )
    assert len(routes) == 6  # 4 north + 2 east ports


@pytest.mark.parametrize("component", ["mmi1x2", "straight"])
def test_route_south_ports_face_south(component: str) -> None:
    c = gf.Component()
    gf.routing.route_south(c, c << gf.get_component(component))
    assert len(c.ports) == len(gf.get_component(component).ports)
    assert all(port.orientation == 270 for port in c.ports)
    # A wire that carries on from a port leaves the routes alone.
    bottom = c.ymin
    for port in list(c.ports):
        (c << gf.components.straight(length=5)).connect("o1", port)
    assert c.ymin == bottom - 5
