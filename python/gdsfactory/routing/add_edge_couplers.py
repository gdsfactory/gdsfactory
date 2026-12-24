"""`add_edge_couplers`: a component with an edge coupler per port on the facets.

gdsfactory10's own container: gdsfactory9 has no counterpart. The fan-out is
planned here rather than by `route_bundle`, because the number of lanes and the
room they need must be known before anything is placed: a fan-out that does not
fit between the component and the couplers raises instead of overlapping them.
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
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import (
        ComponentSpecOrComponent,
        CrossSectionSpec,
        Port,
        SelectPorts,
        Strs,
    )


__all__ = ["add_edge_couplers"]

Facet = Literal["west", "east"]

_TOLERANCE = 5e-4
"""Half a database unit, in um: positions closer than this are the same."""


def _snap(value: float) -> float:
    return round(value * 1000) / 1000


@dataclass(frozen=True)
class _Rules:
    """The distances the lanes keep, in um."""

    leg: float
    """The length of each leg a bend consumes at a corner."""
    lane: float
    """Centre-to-centre distance between neighbouring lanes."""
    clearance: float
    """Distance from a lane's centre to a bounding box it passes."""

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
    """One port's way to its slot, in the frame of its facet.

    `u` runs outward to the facet and `y` upward, so both facets are planned
    alike. `points` runs from the port to the fan-out, which the lane enters
    heading outward at `y_in`.
    """

    port: Port
    points: list[tuple[float, float]]
    y_in: float
    slot: float = 0.0
    u: float | None = None
    """Where the lane turns towards its slot; None when it runs straight."""


def _heading(port: Port, sign: int) -> Literal["out", "back", "up", "down"]:
    """Which way a port points, seen from the facet on the `sign` side."""
    angle = port.orientation % 360
    nearest = round(angle / 90) * 90
    if abs(angle - nearest) > 1e-3:
        raise ValueError(
            f"port {port.name!r} points at {port.orientation} degrees; "
            "add_edge_couplers routes ports at multiples of 90 degrees"
        )
    quarter = nearest % 360
    if quarter == 90:
        return "up"
    if quarter == 270:
        return "down"
    return "out" if (quarter == 0) == (sign > 0) else "back"


def _wrap(
    ports: list[Port],
    *,
    sign: int,
    side: int,
    slots: list[float],
    edge_u: float,
    edge_y: float,
    rules: _Rules,
) -> list[_Lane]:
    """Lanes over (`side` 1) or under (`side` -1) the component, innermost first.

    `ports` are ordered so that each lane encloses the ones before it.
    `edge_u` is the component's edge away from the facet and `edge_y` the one
    the lanes pass.
    """
    lanes: list[_Lane] = []
    height = side * edge_y + rules.corner_clearance
    around = edge_u - rules.corner_clearance
    for port in ports:
        away = _heading(port, sign) == "back"
        height = max(height, side * port.y + (2 if away else 1) * rules.leg)
        if away:
            around = min(around, sign * port.x - rules.leg)
    for port, slot in zip(ports, slots, strict=True):
        # The slot is fixed and the height is free, so move the lane out until
        # it meets the slot or leaves room for the two bends down to it.
        drop = height - side * slot
        if abs(drop) < 2 * rules.leg:
            height = side * slot + (0.0 if drop <= _TOLERANCE else 2 * rules.leg)
        height = _snap(height)
        u = sign * port.x
        points = [(u, port.y)]
        if _heading(port, sign) == "back":
            u = _snap(around)
            points.append((u, port.y))
            around -= rules.lane
        points.append((u, side * height))
        lanes.append(_Lane(port, points, y_in=side * height, slot=slot))
        height += rules.lane
    return lanes


def _first_slot(ys: list[float], pitch: float, bends: float) -> float:
    """The lowest of the slots, `pitch` apart, that ports at the sorted `ys` take.

    The slots are centred on the middle of the ports, which runs the middle one
    of an odd number straight and gives the middle two of an even number equal
    jogs. A jog takes two bends, so one shorter than `bends` cannot be routed:
    the row then moves by the least that leaves every port straight or with
    room for its bends. Moving the row until the smallest jog is `bends` always
    does, so there is always such a position.
    """
    half = len(ys) // 2
    centred = _snap((ys[half] + ys[~half]) / 2 - (len(ys) - 1) / 2 * pitch)
    # The first slot that would run each port straight.
    straight = [y - i * pitch for i, y in enumerate(ys)]

    def fits(first: float) -> bool:
        jogs = [abs(first - other) for other in straight]
        return all(jog <= _TOLERANCE or jog >= bends - _TOLERANCE for jog in jogs)

    moved = [other + jog for other in straight for jog in (0.0, bends, -bends)]
    moved.sort(key=lambda first: abs(first - centred))
    return next(first for first in (centred, *moved) if fits(first))


def _facet_lanes(
    ports: list[Port],
    *,
    sign: int,
    pitch: float,
    box: tuple[float, float, float, float],
    rules: _Rules,
) -> tuple[list[_Lane], float]:
    """The lanes of one facet from the lowest slot up, and how far out they end.

    `box` is the component's `(back, bottom, front, top)` in the facet's frame.
    """
    heading = {port.name: _heading(port, sign) for port in ports}

    def pointing(way: str) -> list[Port]:
        return [port for port in ports if heading[port.name] == way]

    back, bottom, front, top = box
    direct = sorted(pointing("out"), key=lambda port: port.y)
    behind = sorted(pointing("back"), key=lambda port: port.y)
    under = len(behind) // 2
    # Walking around the component from the facet: the ports on its side, the
    # nearest first, then those behind it, from the corner inwards.
    lower = sorted(pointing("down"), key=lambda port: -sign * port.x) + behind[:under]
    upper = (
        sorted(pointing("up"), key=lambda port: -sign * port.x) + behind[under:][::-1]
    )

    if direct:
        first = _first_slot([port.y for port in direct], pitch, 2 * rules.leg)
        first -= len(lower) * pitch
    else:
        first = -(len(ports) - 1) / 2 * pitch
    slots = [_snap(first + i * pitch) for i in range(len(ports))]

    n = len(lower)
    m = n + len(direct)
    below = _wrap(
        lower,
        sign=sign,
        side=-1,
        slots=slots[:n][::-1],
        edge_u=back,
        edge_y=bottom,
        rules=rules,
    )
    above = _wrap(
        upper,
        sign=sign,
        side=1,
        slots=slots[m:],
        edge_u=back,
        edge_y=top,
        rules=rules,
    )
    across = [
        _Lane(port, [(sign * port.x, port.y)], y_in=port.y, slot=slot)
        for port, slot in zip(direct, slots[n:m], strict=True)
    ]
    lanes = [*reversed(below), *across, *above]

    start = front + (rules.corner_clearance if lower or upper else rules.clearance)
    for lane in lanes:
        # A lane needs one bend to turn off a horizontal run and, when its run
        # started at a bend beside the component, room for that one too.
        beside = heading[lane.port.name] in ("up", "down")
        start = max(start, sign * lane.port.x + (2 if beside else 1) * rules.leg)

    # The outermost lane of each direction turns first, so it never crosses the
    # ones that turn after it.
    end = front
    for lane in lanes:
        turned = len(lane.points) > 1
        end = max(end, lane.points[-1][0] + (rules.leg if turned else 0.0))
    for side in (1, -1):
        turning = [
            lane for lane in lanes if side * (lane.slot - lane.y_in) > _TOLERANCE
        ]
        turning.sort(key=lambda lane: -side * lane.y_in)
        for i, lane in enumerate(turning):
            lane.u = _snap(start + i * rules.lane)
            end = max(end, lane.u + rules.leg)
    return lanes, end


def _coupler_ports(
    coupler: gf.Component, port_name: str, facet_port_name: str
) -> tuple[Port, Port]:
    """The coupler's chip and facet ports, checked to face opposite ways."""
    names = [port.name for port in coupler.ports]
    for name in (port_name, facet_port_name):
        if name not in names:
            raise ValueError(
                f"edge coupler {coupler.name!r} has no port {name!r}, only {names}"
            )
    chip, facet = coupler.ports[port_name], coupler.ports[facet_port_name]
    if chip.orientation % 90 or (facet.orientation - chip.orientation) % 360 != 180:
        raise ValueError(
            f"edge coupler {coupler.name!r} needs its ports {port_name!r} and "
            f"{facet_port_name!r} to face opposite ways along x or y; got "
            f"{chip.orientation} and {facet.orientation} degrees"
        )
    return chip, facet


def _check_width(port: Port, owner: str, width: float) -> None:
    if abs(port.width - width) > _TOLERANCE:
        raise ValueError(
            f"port {port.name!r} of {owner!r} is {port.width:g} um wide and the "
            f"cross-section is {width:g} um wide. Taper the port or pass a "
            "matching cross_section"
        )


def _place_coupler(
    component: Component,
    coupler: gf.Component,
    chip: Port,
    facet_port_name: str,
    sign: int,
    facet_x: float,
) -> Instance:
    """Place `coupler` on the facet line, drawn mirrored on the west facet."""
    reference = component << coupler
    reference.rotate((180 - chip.orientation) % 360)
    if sign < 0:
        reference.mirror()
    reference.movex(_snap(sign * facet_x - reference.ports[facet_port_name].x))
    reference.movey(_snap(-reference.ports[chip.name].y))
    return reference


def add_edge_couplers(
    component: ComponentSpecOrComponent = "straight",
    edge_coupler: ComponentSpecOrComponent = "edge_coupler_silicon",
    width: float = 1000.0,
    pitch: float = 127.0,
    cross_section: CrossSectionSpec = "strip",
    *,
    facet: Facet | None = None,
    select_ports: SelectPorts | None = None,
    port_names: Strs | None = None,
    edge_coupler_port_name: str = "o1",
    edge_coupler_port_name_facet: str = "o2",
    separation: float = 5.0,
    bend: ComponentSpecOrComponent | None = None,
    straight: ComponentSpecOrComponent | None = None,
    radius: float | None = None,
) -> Component:
    """A component with an edge coupler per optical port, the facet counterpart of `add_fiber_array`.

    The component sits centred on the origin between a west and an east facet
    `width` apart. Each selected port is routed to an edge coupler on the facet
    it faces, whose facet port lies on the facet line. The couplers of a facet
    are `pitch` apart, in the order of the ports they serve and centred on the
    middle of them, so a single port runs straight to its coupler. The row moves
    off that centre only when a coupler would be too close beside its port for
    the two bends between them.

    With `facet`, every port goes to that one facet: ports that face another
    way are led around the component, over it or under it.

    Routes keep `separation` from each other once they fan out. Beside the
    component they leave as close together as its ports are, up to their first
    bend.

    Each facet port takes the name of the device port its waveguide reaches.
    The ports that are not selected are exported unchanged.

    Args:
        component: component spec to connect to edge couplers.
        edge_coupler: edge coupler spec, one per port. The couplers on the west facet are mirrored.
        width: distance between the west and the east facet, in um.
        pitch: distance between neighbouring couplers on a facet, usually the pitch of the fiber array, in um.
        cross_section: cross_section spec of the routes.
        facet: "west" or "east" to bring every port to one facet. None routes each port to the facet it faces.
        select_ports: function to select ports. Defaults to the optical ports.
        port_names: names of the ports to route. Overrides select_ports.
        edge_coupler_port_name: name of the edge coupler port the route connects to.
        edge_coupler_port_name_facet: name of the edge coupler port on the facet.
        separation: gap between neighbouring routes after they fan out from the component's ports, and between a route and the bounding boxes of the component and the couplers, in um.
        bend: bend spec. If None, the default bend of the cross_section.
        straight: straight spec.
        radius: bend radius in um. If None, as `route_single`.

    Returns:
        Resulting component.

    Raises:
        ValueError: if a port is not as wide as the cross-section, if a port faces neither facet and `facet` is None, or if the component, the fan-out and the couplers do not fit in `width`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.routing.add_edge_couplers(gf.components.mmi2x2(), width=600, pitch=50)
        c.plot()
        ```
    """
    if facet is not None and facet not in get_args(Facet):
        raise ValueError(f"facet = {facet!r} is not one of {get_args(Facet)} or None")

    device = _as_component(component)
    coupler = _as_component(edge_coupler)
    xs = gf.get_cross_section(cross_section)
    chip, _ = _coupler_ports(
        coupler, edge_coupler_port_name, edge_coupler_port_name_facet
    )

    c = gf.Component("add_edge_couplers")
    ref = c << device
    ref.move((_snap(-ref.x), _snap(-ref.y)))

    if port_names is None:
        port_names = [port.name for port in (select_ports or _optical)(ref.ports)]
    ports = [ref.ports[name] for name in port_names]
    if not ports:
        raise ValueError(f"no optical ports found in {device.name!r}")
    _check_width(chip, coupler.name, xs.width)
    for port in ports:
        _check_width(port, device.name, xs.width)

    if radius is None:
        radius = _default_radius(xs, _bend_radius(bend))
    corner, _ = _default_cells(xs, radius, bend, straight)
    rules = _Rules(
        leg=_corner_reserve(chip, corner, radius),
        lane=xs.width + separation,
        clearance=xs.width / 2 + separation,
    )

    facets: dict[int, list[Port]]
    if facet is None:
        facets = {-1: [], 1: []}
        for port in ports:
            heading = _heading(port, 1)
            if heading in ("up", "down"):
                raise ValueError(
                    f"port {port.name!r} faces neither facet: it points at "
                    f"{port.orientation:g} degrees. Pass facet='west' or "
                    "facet='east' to lead every port to one facet, or select "
                    "other ports"
                )
            facets[1 if heading == "out" else -1].append(port)
    else:
        facets = {1 if facet == "east" else -1: ports}

    facet_x = _snap(width / 2)
    plans: dict[int, list[_Lane]] = {}
    needed = 0.0
    for sign, facing in facets.items():
        if not facing:
            continue
        if len(facing) > 1 and pitch < rules.lane:
            raise ValueError(
                f"pitch = {pitch:g} um is smaller than the {rules.lane:g} um "
                "between neighbouring routes (cross-section width plus separation)"
            )
        west, bottom, east, top = ref.xmin, ref.ymin, ref.xmax, ref.ymax
        box = (west, bottom, east, top) if sign > 0 else (-east, bottom, -west, top)
        lanes, end = _facet_lanes(facing, sign=sign, pitch=pitch, box=box, rules=rules)

        # Measure a coupler apart: nothing is placed until both facets fit.
        probe = _place_coupler(
            gf.Component(), coupler, chip, edge_coupler_port_name_facet, sign, facet_x
        )
        chip_u = sign * probe.ports[chip.name].x
        inner_u = probe.xmin if sign > 0 else -probe.xmax
        turns = [lane.u for lane in lanes if lane.u is not None]
        needed = max(
            needed,
            end - chip_u,
            box[2] - inner_u,
            max(turns, default=-facet_x) + rules.clearance - inner_u,
        )
        # The component is centred, so the other half of the width has to hold
        # what lies behind it.
        back = min(u for lane in lanes for u, _ in lane.points) - xs.width / 2
        needed = max(needed, -facet_x - min(box[0], back))
        plans[sign] = lanes
    if needed > _TOLERANCE:
        fits = math.ceil((facet_x + needed) * 1000 - 1e-3) / 500
        raise ValueError(
            f"width = {width:g} um leaves no room for the component, the "
            f"routes and the edge couplers; it needs {fits:.10g} um"
        )

    ends: dict[str, Port] = {}
    for sign, lanes in plans.items():
        for lane in lanes:
            end_ref = _place_coupler(
                c, coupler, chip, edge_coupler_port_name_facet, sign, facet_x
            )
            end_ref.movey(lane.slot)
            target = end_ref.ports[chip.name]
            points = [*lane.points]
            if lane.u is not None:
                points += [(lane.u, lane.y_in), (lane.u, lane.slot)]
            points.append((sign * target.x, lane.slot))
            route_single(
                c,
                lane.port,
                target,
                waypoints=[(sign * u, y) for u, y in points],
                bend=bend,
                straight=straight,
                cross_section=xs,
                radius=radius,
                auto_taper=False,
            )
            ends[lane.port.name] = end_ref.ports[edge_coupler_port_name_facet]

    for name in port_names:
        c.add_port(name, port=ends[name])
    c.add_ports([port for port in ref.ports if port.name not in ends])
    c.copy_child_info(device)
    return c
