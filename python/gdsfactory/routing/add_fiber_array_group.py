"""`add_fiber_array_group`: several components on one shared fiber array.

gdsfactory10's own container: gdsfactory9 has no counterpart. The lanes of the
whole group are planned here rather than by `route_fiber_array`, which knows a
single component: every port is first led out of its component on one side, then
all lanes fan out to the gratings together. Neither step can cross two lanes,
because the gratings are taken in the order the lanes leave the group.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

import gdsfactory as gf
from gdsfactory._routes import _default_radius

from .route_fiber_array import _as_component, _optical
from .route_single import _bend_radius, _corner_reserve, _default_cells, route_single

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import (
        ComponentSpecOrComponent,
        CrossSectionSpec,
        Port,
        SelectPorts,
    )


__all__ = ["add_fiber_array_group"]

Arrangement = Literal["row", "column"]
Point = tuple[float, float]

_TOLERANCE = 5e-4
"""Half a database unit, in um: positions closer than this are the same."""


def _snap(value: float) -> float:
    return round(value * 1000) / 1000


@dataclass(frozen=True)
class _Rules:
    """The distances the lanes keep, in um."""

    leg: float
    """The length of each leg a bend consumes at a corner."""
    width: float
    """Width of a lane."""
    separation: float
    """Gap between neighbouring lanes, and between a lane and a bounding box."""

    @property
    def lane(self) -> float:
        """Centre-to-centre distance between neighbouring lanes."""
        return self.width + self.separation

    @property
    def clearance(self) -> float:
        """Distance from a lane's centre to a bounding box it passes."""
        return self.width / 2 + self.separation

    @property
    def corner_clearance(self) -> float:
        """The same distance for a lane that also turns at a corner of the box.

        A bend cuts its corner, so the lane has to pass both edges further out
        to stay `clearance` away from the box's corner itself. A quarter circle
        cuts deepest: Euler and square bends stay outside it.
        """
        diagonal = self.clearance + (math.sqrt(2) - 1) * self.leg
        return max(self.clearance, diagonal / math.sqrt(2))


@dataclass
class _Lane:
    """One port's way out: the corners from the port on, the port first."""

    port_name: str
    points: list[Point]

    def reach(self, leg: float) -> float:
        """How far along the last run the next corner has to be.

        That corner takes one leg, and so does the one the run starts at.
        """
        return leg * min(len(self.points), 2)


@dataclass
class _Block:
    """A component of the group with its lanes, in the frame of its exit.

    `u` runs outward, the way every lane leaves, and `v` a quarter turn
    counterclockwise from it. Rows leave southward and columns eastward, so in
    both the components follow each other along `v`.
    """

    component: gf.Component
    lanes: list[_Lane]
    """Ordered by the `v` they leave at."""
    front: float
    """The outward edge of the bounding box."""
    v_min: float
    v_max: float
    """The extent of the bounding box and the lanes."""


def _heading(
    port: Port, owner: str, outward: float
) -> Literal["out", "left", "back", "right"]:
    """Which way a port points, seen along the exit direction."""
    quarter = ((port.orientation - outward) % 360) / 90
    nearest = round(quarter)
    if abs(quarter - nearest) * 90 > 1e-3:
        raise ValueError(
            f"port {port.name!r} of {owner!r} points at {port.orientation:g} "
            "degrees; add_fiber_array_group routes ports at multiples of 90 degrees"
        )
    headings: tuple[Literal["out", "left", "back", "right"], ...]
    headings = ("out", "left", "back", "right")
    return headings[nearest % 4]


def _wrap(
    ports: list[tuple[str, float, float, bool]],
    *,
    side: int,
    back: float,
    edge: float,
    rules: _Rules,
) -> list[_Lane]:
    """Lanes past one side of the component, `side` 1 for +v and -1 for -v.

    `ports` are `(name, u, v, faces back)`, ordered so that each lane encloses
    the ones before it. `back` is the component's edge away from the exit and
    `edge` the one the lanes pass.
    """
    lanes: list[_Lane] = []
    height = side * edge + rules.corner_clearance
    around = back - rules.corner_clearance
    for _, u, v, away in ports:
        height = max(height, side * v + (2 if away else 1) * rules.leg)
        if away:
            around = min(around, u - rules.leg)
    height, around = _snap(height), _snap(around)
    for name, u, v, away in ports:
        points = [(u, v)]
        if away:
            points.append((around, v))
            around = _snap(around - rules.lane)
        points.append((points[-1][0], side * height))
        lanes.append(_Lane(name, points))
        height = _snap(height + rules.lane)
    return lanes


def _block(
    component: gf.Component, ports: list[Port], outward: float, rules: _Rules
) -> _Block:
    """Lead every port of a component out on one side."""
    if outward == 270:
        back, front = -component.ymax, -component.ymin
        v_min, v_max = component.xmin, component.xmax
        places = [(port, -port.y, port.x) for port in ports]
    else:
        back, front = component.xmin, component.xmax
        v_min, v_max = component.ymin, component.ymax
        places = [(port, port.x, port.y) for port in ports]

    facing: dict[str, list[tuple[str, float, float, bool]]]
    facing = {"out": [], "left": [], "back": [], "right": []}
    for port, u, v in places:
        heading = _heading(port, component.name, outward)
        facing[heading].append((port.name, u, v, heading == "back"))

    # Walking around the component from its exit: the ports on its side, the
    # nearest first, then those on its back, from the corner inwards.
    direct = sorted(facing["out"], key=lambda port: port[2])
    behind = sorted(facing["back"], key=lambda port: port[2])
    half = len(behind) // 2
    lower = sorted(facing["right"], key=lambda port: -port[1]) + behind[:half]
    upper = sorted(facing["left"], key=lambda port: -port[1]) + behind[half:][::-1]

    below = _wrap(lower, side=-1, back=back, edge=v_min, rules=rules)
    above = _wrap(upper, side=1, back=back, edge=v_max, rules=rules)
    lanes = [
        *reversed(below),
        *(_Lane(name, [(u, v)]) for name, u, v, _ in direct),
        *above,
    ]
    exits = [lane.points[-1][1] for lane in lanes]
    return _Block(
        component=component,
        lanes=lanes,
        front=front,
        v_min=min(v_min, exits[0] - rules.width / 2),
        v_max=max(v_max, exits[-1] + rules.width / 2),
    )


def _first_slot(xs: list[float], pitch: float, bends: float) -> float:
    """The first of the gratings, `pitch` apart, that lanes at the sorted `xs` take.

    The row is centred on the middle of the lanes. A jog takes two bends, so one
    shorter than `bends` cannot be routed: the row then moves by the least that
    leaves every lane straight or with room for its bends. Moving the row until
    the smallest jog is `bends` always does, so there is always such a position.
    """
    half = len(xs) // 2
    centred = _snap((xs[half] + xs[~half]) / 2 - (len(xs) - 1) / 2 * pitch)
    # The first slot that would run each lane straight.
    straight = [x - i * pitch for i, x in enumerate(xs)]

    def fits(first: float) -> bool:
        jogs = [abs(first - other) for other in straight]
        return all(jog <= _TOLERANCE or jog >= bends - _TOLERANCE for jog in jogs)

    moved = [_snap(other + jog) for other in straight for jog in (0.0, bends, -bends)]
    moved.sort(key=lambda first: abs(first - centred))
    return next(first for first in (centred, *moved) if fits(first))


def _fan_out(
    lanes: list[_Lane], slots: list[float], *, below: float, rules: _Rules
) -> float:
    """Jog the southward lanes to their slots, and return the lowest corner.

    The lanes turn at or under `below`. The outermost lane of each direction
    turns first, so it never crosses the ones that turn after it. A lane that
    moves west only ever shares a height with one that moves east, and those
    two part or stay a grating apart.
    """
    leg = rules.leg
    start = min(below, *(lane.points[-1][1] - lane.reach(leg) for lane in lanes))
    start = math.floor(start * 1000 + 1e-3) / 1000
    lowest = start + leg
    pairs = list(zip(lanes, slots, strict=True))
    west = [pair for pair in pairs if pair[1] < pair[0].points[-1][0] - _TOLERANCE]
    east = [pair for pair in pairs if pair[1] > pair[0].points[-1][0] + _TOLERANCE]
    for turning in (west, east[::-1]):
        for i, (lane, slot) in enumerate(turning):
            y = _snap(start - i * rules.lane)
            lane.points += [(lane.points[-1][0], y), (slot, y)]
            lowest = min(lowest, y)
    return lowest


def _place_grating(
    component: Component, grating: gf.Component, chip: Port, x: float, y: float
) -> Instance:
    """Place `grating` below `(x, y)`, its chip port there and pointing north."""
    reference = component << grating
    reference.rotate((90 - chip.orientation) % 360)
    port = reference.ports[chip.name]
    reference.move((_snap(x - port.x), _snap(y - port.y)))
    return reference


def add_fiber_array_group(
    components: Sequence[ComponentSpecOrComponent],
    grating_coupler: ComponentSpecOrComponent = "grating_coupler_te",
    arrangement: Arrangement = "row",
    spacing: float = 10.0,
    pitch: float = 127.0,
    cross_section: CrossSectionSpec = "strip",
    *,
    select_ports: SelectPorts | None = None,
    gc_port_name: str = "o1",
    gc_port_name_fiber: str = "o2",
    with_loopback: bool = True,
    with_loopback_inside: bool = True,
    separation: float = 5.0,
    bend: ComponentSpecOrComponent | None = None,
    straight: ComponentSpecOrComponent | None = None,
    radius: float | None = None,
) -> Component:
    """A group of components on one fiber array, as `add_fiber_array` for a single one.

    A set of test structures for one experiment, such as spirals of several
    lengths, is measured with one alignment and shares one loopback.

    The components are placed next to each other and every selected port is
    routed to its own grating coupler south of them. The gratings follow the
    components: in a row the first component has the leftmost gratings, and in a
    column the first component is at the bottom and has them too. The gratings
    of a component are next to each other.

    Port `o1` of the first component becomes the fiber port `0_o1`, that of the
    second `1_o1`, and so on, as `grid` names them. The ports that are not
    selected are exported with the same prefix. The loopback has the fiber ports
    `loopback1` and `loopback2`.

    Routes do not cross and keep `separation` from each other once they fan out.
    Beside a component they leave as close together as its ports are, up to
    their first bend.

    Args:
        components: component specs, in the order of their gratings. The same component can be there more than once.
        grating_coupler: grating coupler spec, one per port.
        arrangement: "row" places the components side by side, "column" stacks them, which suits long ones.
        spacing: gap between neighbouring components including the routes around them, in um. It is larger where a bend would come too close to the neighbour.
        pitch: distance between neighbouring gratings, in um.
        cross_section: cross_section spec of the routes.
        select_ports: function to select the ports of each component. Defaults to the optical ports.
        gc_port_name: name of the grating coupler port the route connects to.
        gc_port_name_fiber: name of the grating coupler port for the fiber.
        with_loopback: if True, adds a grating at each end of the array, connected to each other.
        with_loopback_inside: if True, the loopback runs down between its gratings and the others, else outside the array.
        separation: gap between neighbouring routes after they fan out from the component's ports, and between a route and the bounding boxes of the components and the gratings, in um.
        bend: bend spec. If None, the default bend of the cross_section.
        straight: straight spec.
        radius: bend radius in um. If None, as `route_single`.

    Returns:
        Resulting component.

    Raises:
        ValueError: if a component has no port to route, if a port is not as wide as the cross-section or not at a multiple of 90 degrees, or if the pitch is too small.

    Example:
        ```gdsf
        import gdsfactory as gf

        rings = [gf.components.ring_single(gap=gap) for gap in (0.2, 0.25, 0.3)]
        c = gf.routing.add_fiber_array_group(rings)
        c.plot()
        ```
    """
    if arrangement not in get_args(Arrangement):
        raise ValueError(
            f"arrangement = {arrangement!r} is not one of {get_args(Arrangement)}"
        )
    if not components:
        raise ValueError("components is empty")

    devices = [_as_component(component) for component in components]
    grating = _as_component(grating_coupler)
    xs = gf.get_cross_section(cross_section)
    names = [port.name for port in grating.ports]
    for name in (gc_port_name, gc_port_name_fiber):
        if name not in names:
            raise ValueError(
                f"grating coupler {grating.name!r} has no port {name!r}, only {names}"
            )
    chip = grating.ports[gc_port_name]
    if chip.orientation % 90:
        raise ValueError(
            f"port {gc_port_name!r} of {grating.name!r} points at "
            f"{chip.orientation:g} degrees, not at a multiple of 90"
        )

    selected: list[list[Port]] = []
    for device in devices:
        ports = list((select_ports or _optical)(device.ports))
        if not ports:
            raise ValueError(f"no optical ports found in {device.name!r}")
        selected.append(ports)
    for owner, ports in [(grating, [chip]), *zip(devices, selected, strict=True)]:
        for port in ports:
            if abs(port.width - xs.width) > _TOLERANCE:
                raise ValueError(
                    f"port {port.name!r} of {owner.name!r} is {port.width:g} um "
                    f"wide and the cross-section is {xs.width:g} um wide. Taper "
                    "the port or pass a matching cross_section"
                )

    if radius is None:
        radius = _default_radius(xs, _bend_radius(bend))
    corner, _ = _default_cells(xs, radius, bend, straight)
    rules = _Rules(
        # Ports can lie between grid points, and a corner next to one is rounded
        # to the grid: one more unit keeps the bend from coming out short.
        leg=math.ceil(_corner_reserve(chip, corner, radius) * 1000 - 1e-3) / 1000
        + 0.001,
        width=xs.width,
        separation=separation,
    )
    leg = rules.leg

    # Measure a grating apart, with its chip port on the origin.
    probe = _place_grating(gf.Component(), grating, chip, 0.0, 0.0)
    # How far beside its grating the loopback runs down.
    aside = max(2 * leg, max(probe.xmax, -probe.xmin) + rules.clearance)
    needed = max(probe.xsize, rules.lane)
    if with_loopback and with_loopback_inside:
        needed = max(
            needed, aside + max(probe.xmax, -probe.xmin, leg) + rules.clearance
        )
    if pitch < needed - _TOLERANCE:
        fits = math.ceil(needed * 1000 - 1e-3) / 1000
        raise ValueError(
            f"pitch = {pitch:g} um is smaller than the {fits:.10g} um that the "
            "grating couplers and the routes between them take"
        )

    c = gf.Component("add_fiber_array_group")
    refs: list[Instance] = []
    lanes: list[tuple[int, _Lane]] = []
    gap = max(spacing, rules.corner_clearance - rules.width / 2)
    v = 0.0
    for i, (device, ports) in enumerate(zip(devices, selected, strict=True)):
        block = _block(device, ports, 270 if arrangement == "row" else 0, rules)
        du, dv = _snap(-block.front), _snap(v - block.v_min)
        v += block.v_max - block.v_min + gap
        ref = c << device
        ref.move((dv, -du) if arrangement == "row" else (du, dv))
        refs.append(ref)
        for lane in block.lanes:
            points = [(_snap(u + du), _snap(w + dv)) for u, w in lane.points]
            if arrangement == "row":
                points = [(w, -u) for u, w in points]
            lanes.append((i, _Lane(lane.port_name, points)))

    plan = [lane for _, lane in lanes]
    if arrangement == "column":
        # All lanes leave eastward: turn them south, the lowest one first.
        x = max(
            rules.corner_clearance,
            *(lane.points[-1][0] + lane.reach(leg) for lane in plan),
        )
        for k, lane in enumerate(plan):
            lane.points.append((_snap(x + k * rules.lane), lane.points[-1][1]))

    bottom = min(ref.ymin for ref in refs)
    exits = [lane.points[-1][0] for lane in plan]
    first = _first_slot(exits, pitch, 2 * leg)
    slots = [_snap(first + k * pitch) for k in range(len(plan))]
    # The bends of the first turn are already below the components, so they
    # cannot come close to a corner.
    lowest = _fan_out(plan, slots, below=bottom - rules.clearance - leg, rules=rules)

    y = min(
        lowest - leg,
        min(lowest, bottom) - rules.clearance - probe.ymax,
    )
    if with_loopback:
        y = min(y, lowest - rules.lane - leg)
    y = math.floor(y * 1000 + 1e-3) / 1000

    ends: dict[tuple[int, str], Port] = {}
    for (i, lane), slot in zip(lanes, slots, strict=True):
        end = _place_grating(c, grating, chip, slot, y)
        route_single(
            c,
            refs[i].ports[lane.port_name],
            end.ports[gc_port_name],
            waypoints=[*lane.points, (slot, y)],
            bend=bend,
            straight=straight,
            cross_section=xs,
            radius=radius,
            auto_taper=False,
        )
        ends[i, lane.port_name] = end.ports[gc_port_name_fiber]

    for i, ref in enumerate(refs):
        for port in ref.ports:
            c.add_port(f"{i}_{port.name}", port=ends.get((i, port.name), port))

    if with_loopback:
        x1, x2 = _snap(slots[0] - pitch), _snap(slots[-1] + pitch)
        gc1 = _place_grating(c, grating, chip, x1, y)
        gc2 = _place_grating(c, grating, chip, x2, y)
        step = aside if with_loopback_inside else -aside
        above = y + leg
        under = min(gc1.ymin - rules.clearance, y - leg)
        points = [
            (x1, y),
            (x1, above),
            (x1 + step, above),
            (x1 + step, under),
            (x2 - step, under),
            (x2 - step, above),
            (x2, above),
            (x2, y),
        ]
        route_single(
            c,
            gc1.ports[gc_port_name],
            gc2.ports[gc_port_name],
            waypoints=[(_snap(px), _snap(py)) for px, py in points],
            bend=bend,
            straight=straight,
            cross_section=xs,
            radius=radius,
            auto_taper=False,
        )
        c.add_port("loopback1", port=gc1.ports[gc_port_name_fiber])
        c.add_port("loopback2", port=gc2.ports[gc_port_name_fiber])
    return c
