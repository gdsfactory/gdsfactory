"""A logical route must also meet at each physical port."""

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component import Instance
from gdsfactory.routing.route_bundle import Route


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
    """A fixed corner whose ports are its own tangent, not the radius it is given."""
    return gf.c.bend_circular(radius=radius + 1).copy()


def test_route_plans_with_the_bend_ports_not_the_radius() -> None:
    """A bend is placed by its own port distance; `radius` only picks it.

    A fixed bend cell carries its own geometry and need not agree with the radius
    its profile declares (an imported library cell is not built to a radius). The
    route must plan each corner with the tangent it measures on the bend it
    places, so this routes rather than refusing the mismatch.
    """
    c = gf.Component()
    source = c << gf.c.straight(cross_section="strip")
    target = c << gf.c.straight(cross_section="strip")
    target.move((180, 90))
    route = gf.routing.route_single(
        c,
        source.ports[1],
        target.ports[0],
        bend=oversized_turn,
        cross_section="strip",
        radius=10,
    )

    instances = list(route.instances)
    assert instances
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[0].ports[0].center == source.ports[1].center
    assert instances[-1].ports[1].center == target.ports[0].center
    # The router planned each corner with the ports of the bend it built at the
    # requested radius; it does not rebuild the bend at the planned distance.
    bends = [inst for inst in instances if "oversized" in inst.cell.name]
    assert bends
    for bend in bends:
        assert bend.cell.settings["radius"] == 10
        (x0, y0), (x1, y1) = bend.ports[0].center, bend.ports[1].center
        assert (round(abs(x1 - x0)), round(abs(y1 - y0))) == (11, 11)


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


@pytest.mark.parametrize("radius", [None, 25.0])
def test_fixed_corner_plans_with_its_own_ports(radius: float | None) -> None:
    """A square corner reserves half its width; `radius` is not part of the plan.

    `wire_corner` is 10 um wide, so each of its ports is 5 um from the crossing
    of the port lines. That is the leg it consumes, and the only number the spine
    is planned with, so the corner sits 5 um into the leg whatever radius the
    caller passes: `radius` is a construction argument for a bend factory, and a
    fixed cell takes none.
    """
    c = gf.Component()
    wire = gf.c.straight(cross_section="metal_routing", length=20)
    left, right = c << wire, c << wire
    right.move((120, 80))
    route = gf.routing.route_single(
        c,
        left.ports["o2"],
        right.ports["o1"],
        cross_section="metal_routing",
        bend=gf.c.wire_corner,
        radius=radius,
    )
    vertical = [
        inst
        for inst in route.instances
        if inst.ports[0].center[0] == inst.ports[1].center[0]
    ]
    assert len(vertical) == 1
    # The start port is at x=20 and the corner's own ports reserve 5 um.
    assert round(float(vertical[0].ports[0].center[0]), 3) == 25.0
    for previous, following in zip(list(route.instances), list(route.instances)[1:]):
        assert previous.ports[1].center == following.ports[0].center


@gf.cell
def built_bends(radius: float = 10.0) -> gf.Component:
    """A bend built at `radius` whose ports land `radius + 2` from the crossing."""
    return gf.c.bend_circular(radius=radius + 2).copy()


def test_radius_is_forwarded_to_the_bend_factory_only() -> None:
    """`radius` builds the bend; the plan is what that bend's ports say.

    The factory is called at the route's radius (25), and the cell it returns
    puts its ports 27 um apart. The corner is planned with 27 -- the ports of
    the bend the route places -- so plan and geometry agree, and nothing about
    the request's 25 reaches the spine.
    """
    c = gf.Component()
    source = c << gf.c.straight(cross_section="strip")
    target = c << gf.c.straight(cross_section="strip")
    target.move((180, 90))
    route = gf.routing.route_single(
        c,
        source.ports[1],
        target.ports[0],
        bend=built_bends,
        cross_section="strip",
        radius=25.0,
    )
    bends = [inst for inst in route.instances if "built_bends" in inst.cell.name]
    assert bends
    for bend in bends:
        # forwarded: the factory was called with the route's radius ...
        assert bend.cell.settings["radius"] == 25.0
        # ... and the plan followed the cell it built, 27 um per leg.
        (x0, y0), (x1, y1) = bend.ports[0].center, bend.ports[1].center
        assert (round(abs(x1 - x0)), round(abs(y1 - y0))) == (27, 27)
    # The spine's first corner sits one leg reserve from the start port: 27,
    # the bend's own port distance, not the requested 25.
    assert round(float(np.asarray(route.points)[1][0]), 3) == 10.0 + 27.0


@pytest.mark.parametrize("bundle", [False, True])
def test_a_built_bend_is_placed_as_built(bundle: bool) -> None:
    """A built bend is a black box: the route's `radius` does not rebuild it.

    `_corner_reserve` measures the cell the route places, and a built bend
    carries its own radius. The materializer must place that same cell even when
    the caller passes a different route `radius`; rebuilding the reference at
    the route's radius would leave plan and geometry disagreeing.
    """
    c = gf.Component()
    source = c << gf.c.straight(cross_section="strip")
    target = c << gf.c.straight(cross_section="strip")
    target.move((120, 80))
    built = gf.c.bend_euler(radius=10)
    if bundle:
        (route,) = gf.routing.route_bundle(
            c,
            [source.ports[1]],
            [target.ports[0]],
            bend=built,
            cross_section="strip",
            radius=25.0,
        )
    else:
        route = gf.routing.route_single(
            c,
            source.ports[1],
            target.ports[0],
            bend=built,
            cross_section="strip",
            radius=25.0,
        )
    bends = [inst for inst in route.instances if inst.cell.name == built.name]
    assert bends
    for bend in bends:
        # The built cell is placed as built, not rebuilt at the requested 25.
        assert bend.cell.settings["radius"] == 10.0
    # The plan is the built cell's own 10 um leg, not the requested 25.
    assert round(float(np.asarray(route.points)[1][0]), 3) == 10.0 + 10.0
    for previous, following in zip(list(route.instances), list(route.instances)[1:]):
        assert previous.ports[1].center == following.ports[0].center


@gf.cell
def flush_corner(radius: float = 10.0) -> gf.Component:
    """The same corner without any overhang: the joints are flush."""
    c = gf.Component()
    c.add_polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)], layer=(1, 0))
    c.add_port("e1", center=(-5, 0), width=10, orientation=180, layer=(1, 0))
    c.add_port("e2", center=(0, 5), width=10, orientation=90, layer=(1, 0))
    return c


@gf.cell
def square_corner_beyond_its_ports(radius: float = 10.0) -> gf.Component:
    """A fixed corner that draws 1 um past each port, for a DRC-friendly joint."""
    w = 10.0
    c = gf.Component()
    for poly in (
        [(-5, -5), (5, -5), (5, 5), (-5, 5)],
        [(-6, -5), (-5, -5), (-5, 5), (-6, 5)],
        [(-5, 5), (5, 5), (5, 6), (-5, 6)],
    ):
        c.add_polygon(poly, layer=(1, 0))
    c.add_port("e1", center=(-5, 0), width=w, orientation=180, layer=(1, 0))
    c.add_port("e2", center=(0, 5), width=w, orientation=90, layer=(1, 0))
    return c


def test_a_bend_may_draw_past_its_ports() -> None:
    """Geometry beyond a port is the cell's own business: nothing moves.

    A joint that needs enclosure (a metal corner, say) overhangs its neighbour;
    the router never sees it, so the plan, the corner's placement and the route
    length are those of the flush cell. Only the two joints gain overlap.
    """

    def route_with(
        bend: gf.Component, name: str
    ) -> tuple[gf.Component, tuple[Route, Instance]]:
        c = gf.Component(name)
        wire = gf.c.straight(cross_section="metal_routing", length=20)
        left, right = c << wire, c << wire
        right.move((120, 80))
        r = gf.routing.route_single(
            c,
            left.ports["o2"],
            right.ports["o1"],
            cross_section="metal_routing",
            bend=bend,
        )
        placed = [
            inst
            for inst in r.instances
            if "corner" in inst.cell.name and "bbox" not in inst.cell.name
        ][0]
        return c, (r, placed)

    (c0, (r0, p0)) = route_with(flush_corner(), "route_flush")
    (c1, (r1, p1)) = route_with(square_corner_beyond_its_ports(), "route_ext")

    np.testing.assert_allclose(np.asarray(r0.points), np.asarray(r1.points))
    assert round(r0.length, 6) == round(r1.length, 6)
    assert p0.origin == p1.origin and p0.angle == p1.angle
    assert [q.center for q in p0.ports] == [q.center for q in p1.ports]
    # Identical outline: the overhang is buried inside the neighbours.
    assert c0.bbox_np().tolist() == c1.bbox_np().tolist()
