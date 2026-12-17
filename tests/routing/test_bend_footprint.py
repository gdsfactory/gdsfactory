"""A logical route must also meet at each physical port."""

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("bundle", [False, True])
@pytest.mark.parametrize("dy", [-80, 80])
@pytest.mark.parametrize("radius", [None, 0.0, 17.0])
def test_wire_joints(bundle: bool, dy: int, radius: float | None) -> None:
    c = gf.Component()
    wire = gf.c.straight(length=8, cross_section="metal_routing")
    left, right = c << wire, c << wire
    right.move((160, dy))
    a, b = left.ports[1], right.ports[0]
    if bundle:
        (route,) = gf.routing.route_bundle(
            c, [a], [b], cross_section="metal_routing", radius=radius
        )
    else:
        route = gf.routing.route_single(
            c, a, b, cross_section="metal_routing", radius=radius
        )

    assert route.instances
    last = a
    for inst in route.instances:
        entry, exit_port = inst.ports
        assert last.center == entry.center
        assert (last.angle - entry.angle) % 360 == 180
        last = exit_port
    assert last.center == b.center
    assert (last.angle - b.angle) % 360 == 180


@gf.cell
def oversized_turn(radius: float = 10) -> gf.Component:
    return gf.c.bend_circular(radius=radius + 1).copy()


def test_wrong_floorplan_fails_before_placing_tapers() -> None:
    c = gf.Component()
    source = c << gf.c.straight(width=0.8)
    target = c << gf.c.straight(width=0.8)
    target.move((180, 90))
    with pytest.raises(ValueError, match="floorplan"):
        gf.routing.route_single(
            c,
            source.ports[1],
            target.ports[0],
            bend=oversized_turn,
            cross_section="strip",
            radius=10,
        )
    assert len(list(c.insts)) == 2


def test_last_leg_too_short_leaves_no_route_instances() -> None:
    c = gf.Component()
    wire = gf.c.straight(length=8, cross_section="metal_routing")
    left, right = c << wire, c << wire
    right.move((102, 70))
    with pytest.raises(ValueError, match="does not fit"):
        gf.routing.route_single(
            c,
            left.ports[1],
            right.ports[0],
            cross_section="metal_routing",
            waypoints=[(8, 0), (100, 0), (100, 70), (102, 70)],
        )
    assert len(list(c.insts)) == 2
