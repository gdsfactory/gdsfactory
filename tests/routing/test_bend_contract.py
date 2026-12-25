"""The bend contract, stressed: what a router reads, and what it refuses.

A bend is a black box with two ports. These cases walk the shapes a route can
meet - an arc, a clothoid, an exotic curve, a squared corner, a cell whose ports
sit off its own centreline, and a fixed cell that carries short straights
inside itself the way an imported library bend does - and the edges of the contract:
unequal reserves, a port behind the crossing, parallel port lines, non-cardinal ports, a cell with three.
"""

from collections.abc import Callable

import gdsfactory as gf
import gdsfactory.typings as gt
import numpy as np
import pytest
from gdsfactory._routes import _bend_leg_reserve
from gdsfactory.component import Instance
from gdsfactory.routing.route_bundle import Route

STUB = 0.55
"""The straight an imported library bend carries inside itself, on each side."""


@gf.cell
def compound_bend(radius: float = 10.0) -> gf.Component:
    """A 90 degree bend with a short straight at each port, as a library cell is.

    Built at `radius`, but its ports sit `radius + STUB` from the crossing,
    because `STUB` of straight is drawn inside it on each side. A router that
    planned with the radius would leave the leg short by `STUB` per corner.
    """
    xs = gf.cross_section.cross_section(width=0.45, layer=(1, 0))
    path = (
        gf.path.straight(STUB)
        + gf.path.euler(radius=radius, angle=90, use_eff=True)
        + gf.path.straight(STUB)
    )
    drawn = path.extrude(xs)
    c = gf.Component()
    holder = c << drawn.copy()
    holder.move((-STUB, 0))  # the arc, not the stub, defines the cell origin
    c.add_ports(holder.ports)
    return c


def offset_bend(offset: float = 0.4) -> gf.Component:
    """A 90 degree arc whose core is shifted radially, ports unmoved."""
    xs = gf.cross_section.cross_section(width=0.5, offset=offset, layer=(1, 0))
    return gf.components.bend_circular(radius=10.0, cross_section=xs)


SHAPES: dict[str, Callable[[], gf.Component]] = {
    "circular": lambda: gf.components.bend_circular(radius=10.0),
    "euler": lambda: gf.components.bend_euler(radius=10.0),
    "modified_hermite": lambda: gf.components.bend_modified_hermite(radius=20.0),
    "compound (straights inside)": lambda: compound_bend(radius=10.0),
    "wire_corner (no curve)": lambda: gf.c.wire_corner(
        cross_section=gf.get_cross_section("metal_routing", width=10)
    ),
    "radially offset core": offset_bend,
}
PROFILE = {
    "circular": "strip",
    "euler": "strip",
    "modified_hermite": "strip",
    "compound (straights inside)": "strip",
    "wire_corner (no curve)": "metal_routing",
    "radially offset core": "strip",
}


def _reserve(cell: gf.Component) -> float:
    return _bend_leg_reserve(cell)[2]


def route_with(
    bend: gt.ComponentSpecOrComponent, cross_section: str
) -> tuple[Route, list[Instance], Instance, Instance]:
    c = gf.Component()
    xs = gf.get_cross_section(cross_section)
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, 80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], bend=bend, cross_section=xs
    )
    return route, list(route.instances), source, target


@pytest.mark.parametrize("shape", list(SHAPES))
def test_every_shape_routes_on_its_own_ports(shape: str) -> None:
    """The corner is planned with the bend's ports, whatever the shape is."""
    bend = SHAPES[shape]()
    reserve = _reserve(bend)
    route, instances, source, target = route_with(bend, PROFILE[shape])

    # the plan used the bend's own port reserve, not a radius
    assert round(float(np.asarray(route.points)[1][0]), 6) == round(20.0 + reserve, 6)
    # and everything meets, face to face
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[0].ports[0].center == source.ports["o2"].center
    assert instances[-1].ports[1].center == target.ports["o1"].center


def test_a_compound_bend_published_as_a_factory_routes() -> None:
    """A fixed bend is published as a factory taking a radius; the plan ignores it."""
    reserve = _reserve(compound_bend(radius=10.0))
    route, instances, _, target = route_with(compound_bend, "strip")
    bends = [i for i in instances if "compound" in i.cell.name]
    assert bends and bends[0].cell.settings["radius"] == 10.0
    assert round(float(np.asarray(route.points)[1][0]), 6) == round(20.0 + reserve, 6)
    assert instances[-1].ports[1].center == target.ports["o1"].center


def test_compound_bend_reserves_more_than_its_radius() -> None:
    """The compound shape: ports `radius + stub` out, so the plan grows by `stub`."""
    bend = compound_bend(radius=10.0)
    # a real cell, not a port skeleton: the straight inside is drawn
    assert bend.get_polygons()
    assert bend.bbox_np()[0][0] == pytest.approx(-STUB)
    assert _reserve(bend) == pytest.approx(10.0 + STUB)
    (x0, y0), (x1, y1) = (p.center for p in bend.ports)
    assert (round(x0, 6), round(y0, 6)) == (-STUB, 0.0)
    assert (round(x1, 6), round(y1, 6)) == (10.0, 10.0 + STUB)


def test_a_right_turn_mirrors_the_same_cell() -> None:
    """A right turn places the mirrored bend; the joints still meet."""
    bend = compound_bend(radius=10.0)
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    source = c << gf.components.straight(length=20, cross_section=xs)
    target = c << gf.components.straight(length=20, cross_section=xs)
    target.move((120, -80))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], bend=bend, cross_section=xs
    )
    instances = list(route.instances)
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[-1].ports[1].center == target.ports["o1"].center


def test_a_compound_bend_routes_in_a_bundle() -> None:
    """Both lanes of a bundle plan with the compound bend's reserve."""
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    starts, ends = [], []
    for i in range(2):
        a = c << gf.components.straight(length=20, cross_section=xs)
        a.movey(-40 * i)
        starts.append(a.ports["o2"])
        b = c << gf.components.straight(length=20, cross_section=xs)
        b.rotate(90).move((120, 80 - 40 * i))
        ends.append(b.ports["o1"])
    routes = gf.routing.route_bundle(
        c, starts, ends, bend=compound_bend(radius=10.0), cross_section=xs
    )
    assert len(routes) == 2
    for route in routes:
        instances = list(route.instances)
        for previous, following in zip(instances, instances[1:]):
            assert previous.ports[1].center == following.ports[0].center
        bends = [inst for inst in instances if "compound" in inst.cell.name]
        assert bends
        corner = np.asarray(route.points)[1]
        offsets = sorted(
            (
                round(abs(float(port.center[0]) - float(corner[0])), 6),
                round(abs(float(port.center[1]) - float(corner[1])), 6),
            )
            for port in bends[0].ports
        )
        # each port sits one reserve from the spine corner, on its own leg
        assert offsets == [(0.0, 10.0 + STUB), (10.0 + STUB, 0.0)]


def test_an_offset_core_keeps_the_ports_and_moves_only_the_metal() -> None:
    """A radial offset changes the drawn core; the plan and the ports do not move."""
    flush = gf.components.bend_circular(radius=10.0)
    offset = offset_bend(offset=0.4)
    assert [p.center for p in offset.ports] == [p.center for p in flush.ports]
    assert _reserve(offset) == _reserve(flush) == 10.0
    # the cell's metal, not the plan, is what shifted
    assert offset.bbox_np()[0][1] == pytest.approx(
        flush.bbox_np()[0][1] - 0.4, abs=1e-3
    )


LEAD = 3.0
"""The straight `lead_out_bend` carries at its `o2` end only."""


@gf.cell
def lead_out_bend(radius: float = 10.0, swap: bool = False) -> gf.Component:
    """A 90 degree bend with a straight at one end: `radius` and `radius + LEAD`.

    `swap` puts the straight at the entry port instead of the exit port."""
    c = gf.Component()
    bend = c << gf.components.bend_circular(radius=radius)
    lead = c << gf.components.straight(length=LEAD)
    lead.connect("o1", bend.ports["o1" if swap else "o2"])
    c.add_port("o1", port=lead.ports["o2"] if swap else bend.ports["o1"])
    c.add_port("o2", port=bend.ports["o2"] if swap else lead.ports["o2"])
    return c


def _assert_joined(instances: list[Instance], source: gf.Port, target: gf.Port) -> None:
    assert instances[0].ports[0].center == source.center
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[-1].ports[1].center == target.center


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("dy", [80, -80])
def test_unequal_port_reserves_plan_with_the_longer(swap: bool, dy: float) -> None:
    """The plan reserves the longer side; each leg is trimmed by its own port."""
    bend = lead_out_bend(swap=swap)
    assert _reserve(bend) == 10.0 + LEAD
    c = gf.Component()
    source = c << gf.components.straight(length=20)
    target = c << gf.components.straight(length=20)
    target.move((120, dy))
    route = gf.routing.route_single(
        c, source.ports["o2"], target.ports["o1"], bend=bend, cross_section="strip"
    )
    instances = list(route.instances)
    _assert_joined(instances, source.ports["o2"], target.ports["o1"])

    corners = np.asarray(route.points)[1:-1]
    bends = [inst for inst in instances if "lead_out" in inst.cell.name]
    assert len(bends) == len(corners) == 2
    entry, exit_length = (10.0 + LEAD, 10.0) if swap else (10.0, 10.0 + LEAD)
    for corner, inst in zip(corners, bends):
        distances = [np.abs(np.subtract(p.center, corner)).sum() for p in inst.ports]
        assert distances == pytest.approx([entry, exit_length])


def test_unequal_port_reserves_route_in_a_bundle() -> None:
    c = gf.Component()
    starts, ends = [], []
    for i in range(3):
        a = c << gf.components.straight(length=20)
        a.movey(-10 * i)
        starts.append(a.ports["o2"])
        b = c << gf.components.straight(length=20)
        b.move((150, 100 - 10 * i))
        ends.append(b.ports["o1"])
    routes = gf.routing.route_bundle(
        c, starts, ends, bend=lead_out_bend, cross_section="strip"
    )
    assert len(routes) == 3
    for route, start, end in zip(routes, starts, ends):
        _assert_joined(list(route.instances), start, end)


def test_unequal_port_reserves_fit_legs_of_their_own_length() -> None:
    """Waypoints may leave each leg only what the port on it consumes."""
    c = gf.Component()
    source = c << gf.components.straight(length=20)
    target = c << gf.components.straight(length=20)
    target.rotate(90).move((30, 10.0 + LEAD))
    route = gf.routing.route_single(
        c,
        source.ports["o2"],
        target.ports["o1"],
        bend=lead_out_bend,
        cross_section="strip",
        waypoints=[(20, 0), (30, 0), (30, 10.0 + LEAD)],
    )
    (bend,) = route.instances
    _assert_joined([bend], source.ports["o2"], target.ports["o1"])


@pytest.mark.parametrize("y", [0.0, -2.0])
def test_a_port_behind_the_crossing_is_refused(y: float) -> None:
    """Each port must sit ahead of the crossing, or its leg runs backwards."""
    c = gf.Component()
    c.add_port("o1", center=(-1.0, 0), width=0.5, orientation=180, layer=(1, 0))
    c.add_port("o2", center=(10.0, y), width=0.5, orientation=90, layer=(1, 0))
    with pytest.raises(ValueError, match="positive bend tangent lengths"):
        _bend_leg_reserve(c)


def test_parallel_port_lines_are_not_a_corner() -> None:
    """An S-bend is not a corner: its port lines never cross."""
    s = gf.components.bend_s(size=(20, 5), cross_section="strip")
    with pytest.raises(ValueError):
        _bend_leg_reserve(s)


def test_non_cardinal_ports_are_refused() -> None:
    """A Manhattan router needs 0/90/180/270 ports."""
    c = gf.Component()
    c.add_port("o1", center=(0, 0), width=0.5, orientation=135, layer=(1, 0))
    c.add_port("o2", center=(10, 10), width=0.5, orientation=45, layer=(1, 0))
    with pytest.raises(ValueError, match="perpendicular cardinal ports"):
        _bend_leg_reserve(c)


def test_a_cell_may_carry_extra_ports_but_names_its_route_ports() -> None:
    """A bend with a heater band or a monitor port still routes on o1 / o2."""
    bend = compound_bend(radius=10.0)
    extra = bend.copy()
    extra.add_port(
        "heater_left", center=(-0.3, 2.0), width=5.0, orientation=180, layer=(1, 0)
    )
    assert _bend_leg_reserve(extra)[:2] == ("o1", "o2")
    route, instances, _, target = route_with(extra, "strip")
    assert instances[-1].ports[1].center == target.ports["o1"].center


def test_three_unnamed_ports_are_refused() -> None:
    """Without the o1/o2 convention there is no way to know which two route."""
    c = gf.Component()
    for name, center, orientation in (
        ("a", (0, 0), 180),
        ("b", (10, 10), 90),
        ("c", (5, 0), 0),
    ):
        c.add_port(
            name, center=center, width=0.5, orientation=orientation, layer=(1, 0)
        )
    with pytest.raises(ValueError, match="two route ports"):
        _bend_leg_reserve(c)


def test_waypoints_keep_the_bend_reserve() -> None:
    """A caller's spine is still trimmed by the bend's own ports."""
    bend = compound_bend(radius=10.0)
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    a = c << gf.components.straight(length=20, cross_section=xs)
    b = c << gf.components.straight(length=20, cross_section=xs)
    b.move((120, 80))
    route = gf.routing.route_single(
        c,
        a.ports["o2"],
        b.ports["o1"],
        bend=bend,
        cross_section=xs,
        waypoints=[(20, 0), (100, 0), (100, 80), (120, 80)],
    )
    instances = list(route.instances)
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[-1].ports[1].center == b.ports["o1"].center


def test_the_geometry_aware_router_places_the_same_bend() -> None:
    """`route_astar` searches geometry, but it still places the cell by its ports."""
    bend = compound_bend(radius=10.0)
    c = gf.Component()
    xs = gf.get_cross_section("strip")
    a = c << gf.components.straight(length=20, cross_section=xs)
    b = c << gf.components.straight(length=20, cross_section=xs)
    b.move((120, 80))
    route = gf.routing.route_astar(
        c, a.ports["o2"], b.ports["o1"], bend=bend, cross_section=xs
    )
    instances = list(route.instances)
    assert [inst for inst in instances if "compound" in inst.cell.name]
    for previous, following in zip(instances, instances[1:]):
        assert previous.ports[1].center == following.ports[0].center
    assert instances[-1].ports[1].center == b.ports["o1"].center
