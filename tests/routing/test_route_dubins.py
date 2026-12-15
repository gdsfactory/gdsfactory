import gdsfactory as gf
from gdsfactory.component import Component


@gf.cell
def sample_route_dubins_basic() -> gf.Component:
    """Basic test showing Dubins path routing between two straight waveguides."""
    c = gf.Component()

    wg1 = c << gf.components.straight(length=100, width=3.2)
    wg2 = c << gf.components.straight(length=100, width=3.2)

    wg2.move((300, 50))
    wg2.rotate(45)

    gf.routing.route_dubins(
        c,
        port1=wg1.ports["o2"],
        port2=wg2.ports["o1"],
        cross_section=gf.cross_section.strip(width=3.2),
        radius=100,
    )
    return c


@gf.cell
def sample_route_dubins_array() -> gf.Component:
    """Test showing Dubins path routing between arrays of ports."""
    c = Component()

    comp1 = c << gf.components.nxn(
        west=0, east=10, xsize=10, ysize=100, layer=(30, 0), wg_width=3.2
    )
    comp2 = c << gf.components.nxn(
        west=0, east=10, xsize=10, ysize=100, layer=(30, 0), wg_width=3.2
    )

    comp2.rotate(30)
    comp2.move((500, -100))

    for i in range(10):
        port1_name = f"o{10 - i}"
        port2_name = f"o{i + 1}"
        gf.routing.route_dubins(
            c,
            port1=comp1.ports[port1_name],
            port2=comp2.ports[port2_name],
            cross_section=comp1.ports[port1_name].cross_section,
            radius=100 + i * 10,
        )
    return c


def test_route_dubins_basic() -> None:
    sample_route_dubins_basic()


def test_route_dubins_array() -> None:
    sample_route_dubins_array()
