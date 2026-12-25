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


def _routed(offset: float | None, port: str = "o1") -> dict[str, tuple[float, float]]:
    """Port centers of a routed mmi2x2 above a row of couplers 60 um apart."""
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    lines = None
    if offset is not None:
        row = [c << gf.components.grating_coupler_elliptical_te() for _ in range(4)]
        for index, coupler in enumerate(row):
            coupler.rotate(-90)
            coupler.move((index * 60 - 90 + offset - coupler[port].x, -150))
        lines = [row]
    gf.routing.route_south(c, mmi, io_gratings_lines=lines, gc_port_name=port)
    return {p.name: p.center for p in c.ports}


@pytest.mark.parametrize(
    ("offset", "xs"),
    # The positions are gdsfactory 9.51's.
    [
        (None, [-25, -21, 26.5, 30.5]),
        (-12, [-42, -21, 39, 43]),
        (0, [-51, -30, 30, 51]),
        (13, [-42, -38, 43, 64]),
    ],
)
def test_wires_line_up_with_the_gratings(offset: float | None, xs: list[float]) -> None:
    centers = _routed(offset)
    assert sorted(x for x, _ in centers.values()) == pytest.approx(xs)
    assert [y for _, y in centers.values()] == pytest.approx([-11.12] * 4, abs=0.01)


def test_the_gratings_are_found_by_the_named_port() -> None:
    c = gf.Component()
    mmi = c << gf.components.mmi2x2()
    row = [c << gf.components.grating_coupler_elliptical_te()]
    with pytest.raises((KeyError, ValueError)):
        gf.routing.route_south(c, mmi, io_gratings_lines=[row], gc_port_name="missing")


def test_cladding_does_not_move_the_wires() -> None:
    clad = gf.cross_section.strip(sections=(((111, 0), -4.5, 4.5),))
    xs = []
    for profile in ("strip", clad):
        c = gf.Component()
        mmi = c << gf.components.mmi2x2()
        gf.routing.route_south(c, mmi, cross_section=profile, auto_taper=False)
        xs.append(sorted(p.x for p in c.ports))
    assert xs[0] == pytest.approx(xs[1])


def test_wire_corners_keep_their_full_width_from_the_cell() -> None:
    c = gf.Component()
    heater = c << gf.components.straight_heater_metal(length=100)
    gf.routing.route_south(
        c,
        heater,
        cross_section=gf.cross_section.metal3(width=8),
        port_type="electrical",
        bend="wire_corner",
        port_names=["l_e1", "r_e3"],
        auto_taper=False,
    )
    assert sorted(p.x for p in c.ports) == pytest.approx([-24.9, 124.9])
