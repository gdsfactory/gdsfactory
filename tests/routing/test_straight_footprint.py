"""Route straights must meet the spine at both physical terminals."""

import gdsfactory as gf
import pytest


@gf.cell
def displaced(length: float = 10) -> gf.Component:
    c = gf.Component()
    ref = c << gf.c.straight(length=length)
    ref.rotate(90)
    ref.move((3, 5))
    c.add_ports(ref.ports)
    return c


@gf.cell
def clipped(length: float = 10) -> gf.Component:
    return gf.c.straight(length=min(length, 40)).copy()


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("dy", [0, -80, 80])
def test_noncanonical_straight_frame(bundle: bool, dy: int) -> None:
    c = gf.Component()
    left, right = c << gf.c.straight(), c << gf.c.straight()
    right.move((160, dy))
    a, b = left.ports[1], right.ports[0]
    if bundle:
        (route,) = gf.routing.route_bundle(
            c, [a], [b], straight=displaced, cross_section="strip"
        )
    else:
        route = gf.routing.route_single(
            c, a, b, straight=displaced, cross_section="strip"
        )
    last = a
    for inst in route.instances:
        entry, exit_port = inst.ports
        assert last.center == entry.center
        assert (last.angle - entry.angle) % 360 == 180
        last = exit_port
    assert last.center == b.center
    assert (last.angle - b.angle) % 360 == 180


def test_shortened_final_run_leaves_no_partial_route() -> None:
    c = gf.Component()
    left, right = c << gf.c.straight(), c << gf.c.straight()
    right.move((160, 50))
    with pytest.raises(ValueError, match="straight"):
        gf.routing.route_single(
            c,
            left.ports[1],
            right.ports[0],
            straight=clipped,
            cross_section="strip",
            waypoints=[(10, 0), (40, 0), (40, 50), (160, 50)],
        )
    assert len(list(c.insts)) == 2
