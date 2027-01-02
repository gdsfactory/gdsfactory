"""Bundle conveniences: `route_bundle` and `route_bundle_electrical`.

The lane planner is shared with `gf.plan.bundle`. With a `config`, the
bundle's port-ended spines are materialized together through one `gf.route`
call. No multi-route type is introduced.

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, TypedDict, TypeGuard, cast

import numpy as np

import gdsfactory as gf
from gdsfactory._materializers import Route, Spine
from gdsfactory._migration import (
    MirrorAdded,
    MirrorAlternative,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory._routes import _default_radius

from ._bundle import lane_points, plan_lanes, waypoint_lanes
from .route_single import _bend_radius, _spine_between, _without_collinear

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory._routes import _BendHands
    from gdsfactory.typings import (
        BoundingBox,
        ComponentSpec,
        Coordinate,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        Pin,
        Port,
        Ports,
    )


__all__ = [
    "OpticalManhattanRoute",
    "Route",
    "TOLERANCE",
    "check_port_pairs",
    "get_min_spacing",
    "route_bundle",
    "route_bundle_electrical",
    "route_bundle_from_waypoints",
]


def _route(
    port1: gf.Port | SimpleNamespace,
    port2: gf.Port | SimpleNamespace,
    points: np.ndarray | Sequence[tuple[float, float]],
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    *,
    instances: tuple[gf.Instance, ...] = (),
    n_bend90: int = 0,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    _length: float | None = None,
) -> Route:
    """The `Route` of one routed pair: its port-ended spine
    with what was placed on it."""
    return Route(
        _spine_between(port1, port2, points, cross_section),
        instances=instances,
        n_bend90=n_bend90,
        _length=_length,
        layer=layer,
        width=width,
    )


def _is_port(value: object) -> TypeGuard[gf.Port]:
    return hasattr(value, "x") and hasattr(value, "y")


def _is_coordinate(value: object) -> TypeGuard[tuple[float, ...]]:
    return (
        isinstance(value, tuple)
        and len(value) in (2, 3)
        and all(isinstance(item, (int, float)) for item in value)
    )


def _as_list(
    value: gf.Port | Ports | Sequence[gf.Port | Pin] | tuple[float, ...],
) -> list[gf.Port | Pin | tuple[float, ...]]:
    if _is_port(value) or _is_coordinate(value):
        return [value]
    return list(cast("Sequence[gf.Port | Pin]", value))


def _is_pin(end: object) -> bool:
    return hasattr(end, "ports") and not hasattr(end, "x")


def _has_port_profile(port: object) -> TypeGuard[gf.Port]:
    return (
        hasattr(port, "width") and hasattr(port, "layer") and hasattr(port, "port_type")
    )


def _layer_label(layer: tuple[int, int]) -> str:
    """Return the active technology's layer name, or ``layer/datatype``."""
    try:
        name = gf.get_layer_name(layer)
    except (KeyError, ValueError, TypeError):
        name = ""
    return name if name else f"{layer[0]}/{layer[1]}"


def _resolve_pairs(pairs: list[tuple]) -> list[tuple]:
    """Resolve each pair of pins once, before taper and lane planning."""
    from .resolve_pins import resolve_pin_pair

    resolved = []
    for a, b in pairs:
        if _is_pin(a) != _is_pin(b):
            raise TypeError("route_bundle cannot mix Pins and Ports")
        resolved.append(resolve_pin_pair(a, b) if _is_pin(a) else (a, b))
    return resolved


def _check_resolved_pairs(
    pairs: Sequence[tuple[object, object]],
    *,
    allow_width_mismatch: bool = False,
    allow_layer_mismatch: bool = False,
    allow_type_mismatch: bool = False,
    sort_ports: bool = False,
) -> None:
    checks: list[tuple[str, Callable[[gf.Port], object]]] = []
    if not allow_width_mismatch:
        checks.append(("width", lambda p: p.width))
    if not allow_layer_mismatch:
        checks.append(("layer", lambda p: p.layer))
    if not allow_type_mismatch:
        checks.append(("port_type", lambda p: p.port_type))
    if not checks:
        return

    def _equal(name: str, a: object, b: object) -> bool:
        if (
            name == "width"
            and isinstance(a, (int, float))
            and isinstance(b, (int, float))
        ):
            return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
        return a == b

    def _label(name: str, value: object) -> str:
        if name == "layer" and isinstance(value, tuple) and len(value) == 2:
            return repr(_layer_label((int(value[0]), int(value[1]))))
        return repr(value)

    if sort_ports:
        side1 = [a for a, _ in pairs if _has_port_profile(a)]
        side2 = [b for _, b in pairs if _has_port_profile(b)]
        side1_has_anchors = len(side1) < len(pairs)
        side2_has_anchors = len(side2) < len(pairs)
        to_check: list[tuple[gf.Port, gf.Port]] = []
        for side, other, other_has_anchors in (
            (side1, side2, side2_has_anchors),
            (side2, side1, side1_has_anchors),
        ):
            if other_has_anchors:
                continue
            for p in side:
                if not any(
                    all(_equal(name, get(p), get(o)) for name, get in checks)
                    for o in other
                ):
                    to_check.append((p, other[0]) if side is side1 else (other[0], p))
    else:
        to_check = [
            (a, b) for a, b in pairs if _has_port_profile(a) and _has_port_profile(b)
        ]

    for p1, p2 in to_check:
        mismatches = [
            f"{name} {_label(name, get(p1))} != {_label(name, get(p2))}"
            for name, get in checks
            if not _equal(name, get(p1), get(p2))
        ]
        if mismatches:
            raise ValueError(
                f"Cannot route port {p1.name!r} to port {p2.name!r}: "
                + ", ".join(mismatches)
                + " (set check_port_compatibility=False to allow)"
            )


def check_port_pairs(
    ports1: (
        Port
        | Ports
        | Sequence[Port | Pin | Coordinate]
        | Sequence[tuple[Port | Pin | Coordinate, Port | Pin | Coordinate]]
    ),
    ports2: Port | Ports | Sequence[Port | Pin | Coordinate] | None = None,
    *,
    allow_width_mismatch: bool = False,
    allow_layer_mismatch: bool = False,
    allow_type_mismatch: bool = False,
    sort_ports: bool = False,
) -> None:
    """Raise ValueError if paired route ends differ in width, layer or port_type.

    Args:
        ports1: starting port, sequence of starting ports, or sequence of ``(start, end)`` pairs.
        ports2: end port or sequence of end ports, or ``None`` when ``ports1`` gives pairs.
        allow_width_mismatch: allow different port widths.
        allow_layer_mismatch: allow different port layers.
        allow_type_mismatch: allow different port types.
        sort_ports: when ``True`` and exact pairs are not yet resolved, check that
            every port matches at least one port on the opposite side.
    """
    pairs = _pairs(
        cast("Port | Ports | list[Pin] | list[gf.Port]", ports1),
        cast("Port | Ports | list[Pin] | list[gf.Port] | None", ports2),
    )
    _check_resolved_pairs(
        _resolve_pairs(pairs),
        allow_width_mismatch=allow_width_mismatch,
        allow_layer_mismatch=allow_layer_mismatch,
        allow_type_mismatch=allow_type_mismatch,
        sort_ports=sort_ports,
    )


def _pairs(
    ports1: Port | Ports | list[Pin] | list[gf.Port] | Sequence[tuple[Port, Port]],
    ports2: Port | Ports | list[Pin] | list[gf.Port] | None,
) -> list[tuple]:
    if ports2 is None:
        # Single-argument form: the iterable contains pairs, not two banks.
        return [(a, b) for a, b in cast("Sequence[tuple[Port, Port]]", ports1)]
    first = _as_list(cast("Port | Ports | list[Pin] | list[gf.Port]", ports1))
    second = _as_list(ports2)
    if len(first) != len(second):
        raise ValueError(f"ports1={len(first)} and ports2={len(second)} must be equal")
    return list(zip(first, second, strict=True))


def _with_angle(
    port: gf.Port | SimpleNamespace, angle: float | None
) -> gf.Port | SimpleNamespace:
    """`port` leaving at `angle` (unchanged when None), keeping its centre and
    width for the lane planner."""

    if angle is None:
        return port
    x, y = float(port.center[0]), float(port.center[1])
    return SimpleNamespace(
        x=x,
        y=y,
        center=(x, y),
        angle=float(angle),
        orientation=float(angle),
        width=getattr(port, "width", 0.0),
    )


def _anchor(port: gf.Port | tuple[float, float, float]) -> gf.Port | SimpleNamespace:
    """An `(x, y, angle)` end as a port-like value with a `center`, so the
    waypoint and steps paths read it like a `Port`."""
    if hasattr(port, "center") or hasattr(port, "ports"):
        return port

    x, y, angle = (float(v) for v in port)
    return SimpleNamespace(x=x, y=y, center=(x, y), angle=angle, orientation=angle)


def _join_ends(
    given: np.ndarray,
    port1: gf.Port | SimpleNamespace,
    port2: gf.Port | SimpleNamespace,
    radius: float,
) -> np.ndarray:
    """One pair's spine through `given` waypoints, taken literally.

    A port whose leg to its nearest waypoint is axis-aligned joins it
    directly. One whose leg would run diagonally joins through
    `route_manhattan` instead, arriving along the first leg of the waypoints
    and leaving along their last (kfactory bends its way onto the first and
    off the last waypoint), so the join turns with room for the bend and
    never doubles back over the waypoints. A single waypoint has no leg: it
    is crossed along the axis of its larger offset from `port1`.
    """
    from ._manhattan import route_manhattan

    points = [np.asarray(point, dtype=np.float64) for point in given]
    ends = [np.asarray(port.center, dtype=np.float64) for port in (port1, port2)]

    def diagonal(
        a: tuple[float, float] | np.ndarray, b: tuple[float, float] | np.ndarray
    ) -> bool:
        return abs(a[0] - b[0]) > 1e-9 and abs(a[1] - b[1]) > 1e-9

    def heading(vector: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(vector[1], vector[0]))) % 360

    if len(points) > 1:
        arrive, leave = points[1] - points[0], points[-1] - points[-2]
    else:
        offset = points[0] - ends[0]
        axis = (
            np.array([np.sign(offset[0]), 0.0])
            if abs(offset[0]) >= abs(offset[1])
            else np.array([0.0, np.sign(offset[1])])
        )
        arrive = leave = axis
    head = (
        route_manhattan(port1, (*points[0], heading(-arrive)), radius)[:-1]
        if diagonal(ends[0], points[0])
        else [ends[0]]
    )
    tail = (
        route_manhattan((*points[-1], heading(leave)), port2, radius)[1:]
        if diagonal(points[-1], ends[1])
        else [ends[1]]
    )
    return np.vstack([*head, *points, *tail])


def _per_port(angles: float | Sequence[float] | None, count: int) -> list:
    if angles is None or isinstance(angles, (int, float)):
        return [angles] * count
    return list(angles)


def _steps_waypoints(
    steps: Sequence[dict[str, float]] | None,
    waypoints: Sequence[tuple[float, float]] | None,
    first: gf.Port | SimpleNamespace,
    last: gf.Port | SimpleNamespace,
) -> Sequence[tuple[float, float]] | None:
    """gdsfactory9's `steps` lowered to `waypoints`.

    Each step is a dict of `x`, `y`, `dx`, `dy`, starting from the first start
    port's centre: `x`/`y` set a coordinate, `dx`/`dy` move it. A single step
    is widened into two corner points a third and two thirds of the way along,
    as gdsfactory9 does, so it still makes a corridor.
    """
    from gdsfactory.typings import STEP_DIRECTIVES

    if not steps:
        return waypoints
    if waypoints is not None:
        raise ValueError("Provide only one of steps or waypoints")
    x, y = float(first.center[0]), float(first.center[1])
    points = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError(
                f"Invalid step {step!r}. Each step must be a dict with keys (x, y, dx, dy)."
            )
        unknown = set(step) - STEP_DIRECTIVES
        if unknown:
            raise ValueError(
                f"Invalid step directives: {sorted(unknown)}. "
                f"Valid directives are {sorted(STEP_DIRECTIVES)}"
            )
        x = step.get("x", x) + step.get("dx", 0)
        y = step.get("y", y) + step.get("dy", 0)
        points.append((float(x), float(y)))
    if len(points) == 1:
        x1, y1 = float(first.center[0]), float(first.center[1])
        x2, y2 = float(last.center[0]), float(last.center[1])
        orientation = round(float(last.orientation)) % 360
        if orientation in (0, 180):
            points = [(x, y1 + (y2 - y1) / 3), (x, y1 + 2 * (y2 - y1) / 3)]
        else:
            points = [(x1 + (x2 - x1) / 3, y), (x1 + 2 * (x2 - x1) / 3, y)]
    return points


def _check_markers(show_waypoints: bool, layer_marker: gt.LayerSpec | None) -> None:
    """gdsfactory10 has no global marker layer, so `show_waypoints`
    needs an explicit `layer_marker`."""
    if show_waypoints and layer_marker is None:
        raise ValueError(
            "show_waypoints needs layer_marker: gdsfactory10 has no global marker layer"
        )


def _place_markers(
    component: gf.Component,
    waypoints: Sequence[tuple[float, float]] | None,
    layer_marker: gt.LayerSpec | None,
) -> None:
    """A 10 µm square on `layer_marker` at each waypoint, as gdsfactory9's
    `show_waypoints`/`layer_marker`, placed once the routes are."""
    if waypoints is None or layer_marker is None:
        return
    for x, y in waypoints:
        marker = component << gf.components.rectangle(
            size=(10, 10), layer=layer_marker, centered=True, port_type=None
        )
        marker.move((float(x), float(y)))


def _label_lengths(
    component: gf.Component, routes: Sequence[Route], layer_label: gt.LayerSpec | None
) -> None:
    """Each route's length as a label, as gdsfactory9's `layer_label`: the
    length in µm to three decimals (gdsfactory9 after 9.51.0; 9.51.0 wrote
    dbu), at the centre of the route's first instance (its start when it
    places none)."""
    if layer_label is None:
        return
    for route in routes:
        instances = getattr(route, "instances", None)
        position = (
            tuple(map(float, instances[0].dcenter))
            if instances
            else (float(route.points[0][0]), float(route.points[0][1]))
        )
        component.add_label(
            text=f"{route.route_length * 0.001:.3f}",
            position=position,
            layer=layer_label,
        )


def _bend_key(
    port: gf.Port | SimpleNamespace,
) -> tuple[str | None, gf.CrossSection | None]:
    return getattr(port, "domain", None), getattr(port, "cross_section", None)


@dataclass(eq=False)
class _PlannedBundle:
    """The planning half of `route_bundle`, shared with `gf.routing.plan`."""

    planned: list[
        tuple[
            gf.Port | SimpleNamespace,
            gf.Port | SimpleNamespace,
            np.ndarray,
        ]
    ]
    bundle: list[Spine]
    waypoints: Coordinates | None
    cross_section: CrossSectionSpec | None
    resolved: (
        gt.ComponentSpecOrComponent
        | tuple[gt.ComponentSpecOrComponent, gt.ComponentSpecOrComponent]
        | None
    )
    run: gt.ComponentSpecOrComponent | None
    radius: float
    hands: dict[tuple[str | None, gf.CrossSection | None], _BendHands]
    lanes: list[tuple[_TaperedEnd, _TaperedEnd]]
    """The ends of each planned lane, with the taper each still needs."""


@dataclass(eq=False)
class _TaperedEnd:
    """One end of a route: its port, and the taper to place there, if any.

    Planning runs from `far`, the port the taper's far end will have, so a
    route that does not fit is refused before any taper is placed.
    """

    port: gf.Port | SimpleNamespace
    taper: gf.Component | None
    reverse: bool = False
    far: gf.Port | SimpleNamespace = field(init=False)

    def __post_init__(self) -> None:
        self.far = self.port if self.taper is None else self.place(gf.Component())

    def place(self, component: gf.Component) -> gf.Port | SimpleNamespace:
        from .auto_taper import attach_auto_taper

        if self.taper is None:
            return self.port
        port = cast("gf.Port", self.port)
        if self.reverse:
            # Electrical tapers run from route width (o1) to port width (o2).
            ref = component << self.taper
            ref.connect("o2", port)
            return ref.ports["o1"]
        return attach_auto_taper(component, port, self.taper)


def _tapered_ends(
    ports: Sequence[gf.Port | SimpleNamespace],
    cross_section: CrossSectionSpec | None,
) -> list[_TaperedEnd]:
    """The ends of a bundle, tapered to `cross_section` where it is given.

    A port on the route's layer whose width differs takes the taper
    `add_auto_tapers` would place; an `(x, y, angle)` end has no width.
    """
    from .auto_taper import plan_auto_tapers

    ends = []
    for port in ports:
        taper = None
        if cross_section is not None and not isinstance(port, SimpleNamespace):
            ((_, taper),) = plan_auto_tapers([port], cross_section)
        ends.append(_TaperedEnd(port, taper))
    return ends


def _tapers_meet(start: _TaperedEnd, end: _TaperedEnd) -> bool:
    """Whether the tapers of two ports that face each other touch end to end,
    which leaves nothing to route. Raises when there is no room for them."""
    if start.taper is None and end.taper is None:
        return False
    turn = float(end.port.orientation) - float(start.port.orientation)
    if abs((turn % 360) - 180) > 1e-3:
        return False
    angle = math.radians(float(start.port.orientation))
    ahead = np.array([math.cos(angle), math.sin(angle)])
    span = np.subtract(end.port.center, start.port.center)
    reach = [
        abs(float(np.dot(np.subtract(one.far.center, one.port.center), ahead)))
        for one in (start, end)
    ]
    gap = float(np.dot(np.subtract(end.far.center, start.far.center), ahead))
    distance = float(np.dot(span, ahead))
    offset = abs(float(ahead[0] * span[1] - ahead[1] * span[0]))

    def reached(at: float) -> float:
        """How far the two ends reach towards each other `at` um from the start
        port: half of each width, a taper being linear between its ports."""
        total = 0.0
        for one, length, along in zip(
            (start, end), reach, (at, distance - at), strict=True
        ):
            width = float(getattr(one.port, "width", 0.0))
            if one.taper is not None:
                share = min(max(along / length, 0), 1)
                width += share * (float(one.far.width) - width)
            total += width / 2
        return total

    # Two linear widths are widest together where the shared stretch ends.
    shared = (max(distance - reach[1], 0), min(reach[0], distance))
    widths = [float(getattr(one.port, "width", 0.0)) for one in (start, end)]
    if distance <= 0 or offset >= max(sum(widths) / 2, *map(reached, shared)):
        return False
    if gap < -5e-4:
        names = [one.port.name for one in (start, end) if one.taper is not None]
        raise ValueError(
            f"the tapers on ports {names} need {distance - gap:.3f} um, but the "
            f"ports face each other {distance:.3f} um apart: leave more room, "
            "or pass auto_taper=False"
        )
    return gap < 5e-4 and offset < 5e-4


def _require_room_for_waypoints(
    ends: tuple[_TaperedEnd, _TaperedEnd], spine: np.ndarray
) -> None:
    """Raise when `spine` leaves two tapers that already touch: whichever way it
    goes, it starts on top of the other taper."""
    if not _tapers_meet(*ends):
        return
    if np.hypot(*np.diff(np.asarray(spine, dtype=float), axis=0).T).sum() > 5e-4:
        names = [one.port.name for one in ends if one.taper is not None]
        raise ValueError(
            f"the tapers on ports {names} touch end to end, which leaves no room "
            "to follow the waypoints: move the ports, or pass auto_taper=False"
        )


def _route_with_tapers(
    component: gf.Component,
    lanes: Sequence[tuple[_TaperedEnd, _TaperedEnd]],
    bundle: Sequence[gf.Spine],
    cross_section: CrossSectionSpec | None,
    config: dict[str, object],
) -> list[tuple[gf.Port | SimpleNamespace, gf.Port | SimpleNamespace]]:
    """Place the tapers and what `config` makes of the bundle as one step, so
    that a materializer which fails leaves neither. Returns the lanes' ends."""
    from gdsfactory._materializers import link, run_atomic

    def run(staged: gf.Component) -> None:
        spines = []
        for (start, end), one in zip(lanes, bundle, strict=True):
            far1, far2 = start.place(staged), end.place(staged)
            spines.append(_spine_between(far1, far2, one.points, cross_section))
        tapers = iter(list(staged.insts))
        for one in (end for lane in lanes for end in lane):
            if one.taper is not None:
                near = next(iter(next(tapers).ports))
                link(staged, cast("gf.Port", one.port), near)
        gf.route(staged, spines, config)

    before = len(list(component.insts))
    run_atomic(component, run, list(bundle))
    tapers = iter(list(component.insts)[before:])
    placed = [
        one.port if one.taper is None else list(next(tapers).ports)[1]
        for lane in lanes
        for one in lane
    ]
    return list(zip(placed[::2], placed[1::2], strict=True))


def _plan_bundle(
    ports1: Port | Ports | list[Pin] | list[Port] | None = None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    config: dict[str, object] | None = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Sequence[BoundingBox] | None = (),
    sort_ports: bool = False,
    waypoints: Coordinates | Sequence[Coordinate] | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    auto_taper: bool = False,
    check_port_compatibility: bool = False,
) -> _PlannedBundle:
    """Compute a bundle's port-ended spines without placing any geometry.

    With `auto_taper` the spines run between the far ends of the tapers the
    ports need, which the caller places."""
    if ports1 is None:
        raise TypeError(
            "route_bundle() missing 1 required positional argument: 'ports1'"
        )

    pairs = _resolve_pairs(_pairs(ports1, ports2))
    pairs = [(_anchor(a), _anchor(b)) for a, b in pairs]
    if isinstance(cross_section, str):
        cross_section = gf.get_cross_section(cross_section)
    taper_to = cross_section if auto_taper else None
    first = _tapered_ends([a for a, _ in pairs], taper_to)
    second = _tapered_ends([b for _, b in pairs], taper_to)
    pairs = [(a.far, b.far) for a, b in zip(first, second, strict=True)]
    if radius is None:
        fixed = _bend_radius(bend)
        if cross_section is None and fixed is None:
            # All lanes share one floorplan; reserve enough room for each.
            radius = max(
                _default_radius(getattr(port, "cross_section", None))
                for port, _ in pairs
            )
        else:
            radius = _default_radius(cross_section, fixed)
    planning_radius = radius
    resolved, run = bend, straight
    hands = {}
    if config is None:
        from .route_single import (
            _default_cells,
            _require_bend_radius,
            _resolve_bend_hands,
        )

        resolved, run = _default_cells(cross_section, radius, bend, straight)
        _require_bend_radius(cross_section, radius, resolved)
        # One shared floorplan has to fit both local hands of every profile.
        # Keep the measured cells for preflight even if the banks are re-paired.
        samples = {_bend_key(port): port for port, _ in pairs}
        hands = {
            key: _resolve_bend_hands(port, run, resolved, radius, cross_section)
            for key, port in samples.items()
        }
        planning_radius = max(
            max(*pair.left.arms, *pair.right.arms) for pair in hands.values()
        )
    waypoints = _steps_waypoints(steps, waypoints, pairs[0][0], pairs[0][1])
    _check_markers(show_waypoints, layer_marker)
    routers = plan_lanes(
        pairs,
        widths=[getattr(port1, "width", 0.0) for port1, _ in pairs],
        radius=planning_radius,
        gap=separation,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        bboxes=bboxes,
        sort_ports=sort_ports,
        start_angles=start_angles,
        end_angles=end_angles,
    )
    # A caller's `waypoints` is the corridor each route follows (gdsfactory's
    # `waypoints`), the route still starting and ending at its ports; without one
    # the planner's spine is what the route follows.
    given = None if waypoints is None else np.array(waypoints, dtype=np.float64)
    if given is not None:
        # A corridor that starts or stops at a port does so at its taper.
        for index, ends in ((0, first), (-1, second)):
            for one in ends:
                if one.taper is not None and np.allclose(
                    given[index], one.port.center, rtol=0, atol=5e-4
                ):
                    given[index] = one.far.center
                    break
    corridors = (
        _waypoint_lanes(
            [
                (_with_angle(a, sa), _with_angle(b, ea))
                for (a, b), sa, ea in zip(
                    pairs,
                    _per_port(start_angles, len(pairs)),
                    _per_port(end_angles, len(pairs)),
                )
            ],
            given,
            separation,
            planning_radius,
            sort_ports=sort_ports,
        )
        if given is not None and len(pairs) > 1
        else None
    )
    planned = []
    lanes = []
    for i, j, spine in corridors or []:
        lanes.append((first[i], second[j]))
        _require_room_for_waypoints(lanes[-1], spine)
        planned.append((pairs[i][0], pairs[j][1], spine))
    for index, router in enumerate([] if corridors is not None else routers):
        if given is not None:
            i = j = index
        else:
            i, j = router.start_index, router.end_index
        endpoint1, endpoint2 = pairs[i][0], pairs[j][1]
        lanes.append((first[i], second[j]))
        if given is not None:
            spine = _join_ends(
                given,
                _with_angle(endpoint1, _per_port(start_angles, len(pairs))[index]),
                _with_angle(endpoint2, _per_port(end_angles, len(pairs))[index]),
                planning_radius,
            )
            _require_room_for_waypoints(lanes[-1], spine)
        elif _tapers_meet(*lanes[-1]):
            spine = np.array([endpoint1.center, endpoint2.center])
        else:
            spine = lane_points(router)
        planned.append((endpoint1, endpoint2, spine))
    if check_port_compatibility:
        _check_resolved_pairs([(a, b) for a, b, _ in planned])
    bundle = []
    for (endpoint1, endpoint2, spine), ends in zip(planned, lanes, strict=True):
        try:
            bundle.append(
                _spine_between(
                    endpoint1,
                    endpoint2,
                    _without_collinear(spine),
                    cross_section,
                    check_start=start_angles is None,
                    check_end=end_angles is None,
                )
            )
        except ValueError as error:
            tapered = [end.port.name for end in ends if end.taper is not None]
            if not tapered:
                raise
            raise ValueError(
                f"{error}. The route starts at the far end of the tapers on "
                f"{tapered}: leave room for them, or pass auto_taper=False"
            ) from error
    return _PlannedBundle(
        planned=planned,
        bundle=bundle,
        waypoints=waypoints,
        cross_section=cross_section,
        resolved=resolved,
        run=run,
        radius=radius,
        hands=hands,
        lanes=lanes,
    )


@mirrors(
    "gdsfactory.routing.route_bundle",
    alternative={
        "layer": "cross_section",
        "port1": "ports1",
        "port2": "ports2",
        "route_width": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port_type": "a route's port type is its cross-section's domain",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "use route_bundle_electrical for the electrical model",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
    },
    pending=(
        "min_straight_taper",
        "path_length_matching_config",
        "sbend",
        "taper",
    ),
    type_divergence={
        "bboxes": "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box",
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
        "waypoints": "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point",
    },
    adds=("config", "check_port_compatibility"),
)
def route_bundle(
    component: Component,
    ports1: Port | Ports | list[Pin] | list[Port] | None = None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Annotated[
        Sequence[BoundingBox] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box"
        ),
    ] = (),
    sort_ports: bool = False,
    layer_label: LayerSpec | None = None,
    port1: Annotated[Port | None, MirrorAlternative("ports1")] = None,
    port2: Annotated[Port | None, MirrorAlternative("ports2")] = None,
    waypoints: Annotated[
        Coordinates | Sequence[Coordinate] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point"
        ),
    ] = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    auto_taper: bool = True,
    check_port_compatibility: Annotated[bool, MirrorAdded] = False,
) -> Annotated[
    list[Route],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Legacy · gdsfactory9. Route a bundle of port pairs, as `gf.routing.route_bundle`.

    `ports1`/`ports2` are two sequences of ports, or (with `ports2=None`)
    `ports1` is a sequence of `(start, end)` pairs. The pairs are one
    `route_smart` bundle, each materialized through `route_single`. An optical
    route whose first or last leg leaves its port more than 0.001 radians off
    the port orientation raises `ValueError`; `start_angles` skips the start
    check and `end_angles` the end check. Returns the spines.

    With `auto_taper` and a `cross_section`, a port on the route's layer whose
    width differs from the route's takes a taper first, as in `route_single`.
    The bundle is planned between the far ends of the tapers, and the returned
    routes start and end there.

    Args:
        component: component to add the routes to.
        ports1: starting port or list of starting ports.
        ports2: end port or list of end ports.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        bend: function for the bend. Defaults to euler.
        straight: function for the straight. Defaults to straight.
        cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
        radius: bend radius in um. If None, use a pre-built bend's radius or
            10 um raised to the cross-section's minimum if necessary.
        start_straight_length: minimum straight length in um after the start ports.
        end_straight_length: minimum straight length in um before the end ports.
        separation: edge-to-edge gap between neighbouring routes in um. Their center-to-center pitch is the route width plus this.
        bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
        sort_ports: sort port coordinates.
        layer_label: layer to place length labels on the route.
        port1: [alternative -> ports1] deprecated, use ports1. Single start port for single-port routing.
        port2: [alternative -> ports2] deprecated, use ports2. Single end port for single-port routing.
        waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
        steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
        end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
        show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
        layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.
        auto_taper: if True, tapers each port to the width of `cross_section`. Without a `cross_section` the route takes the width of its start port and places no taper.
        check_port_compatibility: [adds] if True, raise ValueError when paired ends, after any tapers, differ in width, layer or port_type.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] Use `cross_section` instead (layer to use for the route. Requires route_width. Mutually exclusive with cross_section.).
        route_width: [alternative -> cross_section] the route's width is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port_type: [removed] a route's port type is its cross-section's domain.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] only meaningful with taper.
        path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.
        sbend: [pending] the bundle planner has no S-bend fallback for ports offset by less than two bend radii.
        taper: [pending] long straights are not widened: the materializer places one straight per leg.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        a = c << gf.components.mmi1x2()
        b = c << gf.components.mmi1x2()
        b.move((60, 20))
        b.mirror()
        gf.routing.route_bundle(c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]], sort_ports=True)
        c.plot()
        ```
    """
    import warnings

    # gdsfactory's single-pair spelling, kept as a deprecated alias.
    if port1 is not None or port2 is not None:
        warnings.warn(
            "route_bundle(port1=, port2=) is deprecated; use ports1=, ports2=",
            stacklevel=2,
        )
        if ports1 is None and port1 is not None:
            ports1 = [port1]
        ports2 = (
            ports2 if ports2 is not None else ([port2] if port2 is not None else None)
        )
    if ports1 is None:
        raise TypeError(
            "route_bundle() missing 1 required positional argument: 'ports1'"
        )

    result = _plan_bundle(
        ports1,
        ports2,
        config=config,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=bboxes,
        sort_ports=sort_ports,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
        auto_taper=auto_taper,
        check_port_compatibility=check_port_compatibility,
    )
    planned, bundle = result.planned, result.bundle
    plans = []
    if config is None:
        from .route_single import _plan_builtin

        assert result.run is not None and result.resolved is not None
        # Preflight every lane before committing the first placement. Group
        # only adjacent lanes so the caller's order survives mixed profiles.
        lanes = zip(planned, bundle, strict=True)
        for key, group in groupby(lanes, key=lambda lane: _bend_key(lane[0][0])):
            plans.extend(
                _plan_builtin(
                    [one for _, one in group],
                    result.run,
                    result.resolved,
                    result.radius,
                    result.cross_section,
                    hands=result.hands[key],
                )
            )
    tapered = any(end.taper is not None for ends in result.lanes for end in ends)
    before = len(list(component.insts))
    if tapered:
        # The same spines, now joining the tapers placed in this component.
        if config is None:
            ends = [(a.place(component), b.place(component)) for a, b in result.lanes]
        else:
            ends = _route_with_tapers(
                component, result.lanes, bundle, result.cross_section, config
            )
        planned = [
            (start, end, spine)
            for (start, end), (_, _, spine) in zip(ends, planned, strict=True)
        ]
        bundle = [
            _spine_between(start, end, one.points, result.cross_section)
            for (start, end, _), one in zip(planned, bundle, strict=True)
        ]
    if config is None:
        from gdsfactory._materializers import _place_run

        placements = [
            _place_run(component, one, pieces)
            for one, pieces in zip(bundle, plans, strict=True)
        ]
    else:
        from gdsfactory._routes import _on_spine

        if not tapered:
            gf.route(component, bundle, config)
        n_tapers = sum(end.taper is not None for ends in result.lanes for end in ends)
        placed = list(component.insts)[before + n_tapers :]
        placements = [
            [inst for inst, _ in _on_spine(placed, one.points)] for one in bundle
        ]
    spines: list[Route] = []
    for (endpoint1, endpoint2, spine), placed in zip(planned, placements, strict=True):
        spines.append(
            _route(
                endpoint1,
                endpoint2,
                spine,
                result.cross_section,
                instances=tuple(placed),
                layer=getattr(endpoint1, "layer", None),
                width=getattr(endpoint1, "width", None),
                n_bend90=sum(1 for instance in placed if "bend" in instance.cell.name),
            )
        )
    _label_lengths(component, spines, layer_label)
    _place_markers(component, result.waypoints, layer_marker)
    return spines


class _BundlePlan(TypedDict):
    widths: list[int]
    bend90_radius: int
    separation: int
    starts: list[int]
    ends: list[int]


def _waypoint_lanes(
    pairs: Sequence[tuple[gf.Port | SimpleNamespace, gf.Port | SimpleNamespace]],
    waypoints: np.ndarray,
    separation: float,
    radius: float,
    width: float | None = None,
    sort_ports: bool = False,
) -> list[tuple[int, int, np.ndarray]]:
    """Delegate legacy corridor bundle planning to `_bundle.waypoint_lanes`."""
    planned = waypoint_lanes(
        pairs,
        waypoints,
        separation,
        radius,
        width=width,
        sort_ports=sort_ports,
    )
    return [(i, j, pts) for i, j, pts, _err in planned if pts is not None]


def route_bundle_from_waypoints(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port] | None = None,
    *,
    waypoints: Sequence[tuple[float, float]] | None = None,
    config: dict[str, object] | None = None,
    bend: gt.ComponentSpecOrComponent | None = None,
    straight: gt.ComponentSpecOrComponent | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Sequence[gt.BoundingBox] | None = (),
    sort_ports: bool = False,
    layer_label: gt.LayerSpec | None = None,
    port1: gf.Port | None = None,
    port2: gf.Port | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: gt.LayerSpec | None = None,
    auto_taper: bool = True,
    check_port_compatibility: bool = False,
) -> list[Route]:
    """Legacy · gdsfactory9. A bundle routed through an explicit corridor.

    The strategy a `.pic.yml` names when its routes carry `waypoints` (gdsfactory10's
    own name: gdsfactory9 has no such entry point — it passes `waypoints` to its
    `route_bundle`), so the corridor travels the same way. Its parameters are
    `route_bundle`'s, named rather than a `**kwargs` pass-through.

    """

    return route_bundle(
        component,
        ports1,
        ports2,
        waypoints=waypoints,
        config=config,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=bboxes,
        sort_ports=sort_ports,
        layer_label=layer_label,
        port1=port1,
        port2=port2,
        start_angles=start_angles,
        end_angles=end_angles,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
        auto_taper=auto_taper,
        check_port_compatibility=check_port_compatibility,
    )


@mirrors(
    "gdsfactory.routing.route_bundle_electrical",
    alternative={
        "auto_taper_taper": "taper",
        "layer": "cross_section",
        "port1": "ports1",
        "port2": "ports2",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "bend": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no bend cells",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "min_straight_taper": "gdsfactory10's electrical route is one polygon: it has no long straights to taper",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port_type": "a route's port type is its cross-section's domain",
        "radius": "gdsfactory10's electrical route is a straight mitered wire with no bend radius",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "route_bundle_electrical is already the electrical model",
        "sbend": "a wire with zero bend radius never needs an S-bend fallback",
        "straight": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no straight cells",
    },
    pending=("path_length_matching_config",),
    type_divergence={
        "bboxes": "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box",
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
        "waypoints": "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point",
    },
    adds=("width", "check_port_compatibility"),
)
def route_bundle_electrical(
    component: Component,
    ports1: Port | Ports | list[Pin] | list[Port] | None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    layer: Annotated[LayerSpec | None, MirrorAlternative("cross_section")] = None,
    width: Annotated[float | None, MirrorAdded] = None,
    route_width: float | None = None,
    cross_section: CrossSectionSpec | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    sort_ports: bool = False,
    auto_taper: bool = False,
    taper: ComponentSpec | None = None,
    bboxes: Annotated[
        Sequence[BoundingBox] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box"
        ),
    ] = (),
    waypoints: Annotated[
        Coordinates | Sequence[Coordinate] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point"
        ),
    ] = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    check_port_compatibility: Annotated[bool, MirrorAdded] = False,
) -> Annotated[
    list[Route],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Legacy · gdsfactory9. Route a bundle of electrical port pairs, as `gf.routing.route_bundle_electrical`.

    The pairs are one `route_smart` bundle (bend radius 0), each a mitered metal
    polygon. `width`/`route_width` is the wire width and `layer` a resolved
    `(layer, datatype)` pair; a `cross_section` supplies the layer, and the
    width unless `width`/`route_width` overrides it. With
    `auto_taper`, a `taper` spec adds a width taper on each port whose width
    differs from the profile's.

    Args:
        component: component to add the routes to.
        ports1: starting port or list of starting ports.
        ports2: end port or list of end ports.
        layer: [alternative -> cross_section] layer to use for the route. Requires route_width. Mutually exclusive with cross_section.
        width: [adds] Main waveguide or strip width in um.
        route_width: width of the route. If None, defaults to cross_section.width.
        cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
        start_straight_length: minimum straight length in um after the start ports.
        end_straight_length: minimum straight length in um before the end ports.
        separation: edge-to-edge gap between neighbouring routes in um. Their center-to-center pitch is the route width plus this.
        sort_ports: sort port coordinates.
        auto_taper: if True, auto-tapers ports to the cross-section of the route.
        taper: with auto_taper, the taper placed on each port whose width differs from the route's.
        bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
        waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
        steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
        end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
        layer_label: layer to place length labels on the route.
        show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
        layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.
        check_port_compatibility: [adds] if True, raise ValueError when paired ends, after any tapers, differ in width, layer or port_type.

    gdsfactory9 Args:
        auto_taper_taper: [alternative -> taper] Use `taper` instead (deprecated, use layer_transitions instead. When set together with auto_taper=True this taper is used and layer_transitions is ignored.).
        port1: [alternative -> ports1] Use `ports1` instead (deprecated, use ports1. Single start port for single-port routing.).
        port2: [alternative -> ports2] Use `ports2` instead (deprecated, use ports2. Single end port for single-port routing.).
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        bend: [removed] gdsfactory10's electrical route is a mitered polygon — it places no bend cells.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        min_straight_taper: [removed] gdsfactory10's electrical route is one polygon: it has no long straights to taper.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port_type: [removed] a route's port type is its cross-section's domain.
        radius: [removed] gdsfactory10's electrical route is a straight mitered wire with no bend radius.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] route_bundle_electrical is already the electrical model.
        sbend: [removed] a wire with zero bend radius never needs an S-bend fallback.
        straight: [removed] gdsfactory10's electrical route is a mitered polygon — it places no straight cells.
        path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        p1 = c << gf.components.pad_array(columns=2)
        p2 = c << gf.components.pad_array(columns=2)
        p2.move((0, 250))
        gf.routing.route_bundle_electrical(c, [p1.ports["e11"], p1.ports["e12"]], [p2.ports["e11"], p2.ports["e12"]], width=10, layer=(49, 0))
        c.plot()
        ```
    """
    import gdsfactory as gf

    pairs = _pairs(ports1, ports2)
    if cross_section is not None:
        # A spec may be a name, a dict, a factory or a profile.
        cross_section = gf.get_cross_section(cross_section)
        layer = cross_section.layer
        if width is None and route_width is None:
            width = cross_section.width
    # As gdsfactory's `get_cross_section(cross_section, width=route_width)`:
    # a given width overrides the cross-section's.
    line_width = width if width is not None else route_width

    def plan_taper(port: gf.Port) -> _TaperedEnd:
        if not auto_taper or taper is None:
            return _TaperedEnd(port, None)
        port_width = getattr(port, "width", None)
        if port_width is None or abs(float(port_width) - float(line_width)) < 1e-9:
            return _TaperedEnd(port, None)
        # On the `layer` path there is no cross-section: the taper takes the
        # route's layer instead.
        profile = (
            {"cross_section": cross_section}
            if cross_section is not None
            else {"layer": layer}
        )
        taper_cell = gf.get_component(
            taper,
            width1=line_width,
            width2=float(port_width),
            **profile,
            settings={"port_types": ("electrical", "electrical")}
            if taper == "taper"
            else None,
        )
        return _TaperedEnd(port, taper_cell, reverse=True)

    planned_first = [plan_taper(port1) for port1, _ in pairs]
    planned_second = [plan_taper(port2) for _, port2 in pairs]
    first = [end.far for end in planned_first]
    second = [end.far for end in planned_second]
    waypoints = _steps_waypoints(steps, waypoints, first[0], second[0])
    _check_markers(show_waypoints, layer_marker)
    if waypoints is None:
        routers = plan_lanes(
            list(zip(first, second)),
            widths=[cast(float, line_width)] * len(pairs),
            radius=0.0,
            gap=separation,
            start_straight_length=start_straight_length,
            end_straight_length=end_straight_length,
            bboxes=bboxes,
            sort_ports=sort_ports,
            start_angles=start_angles,
            end_angles=end_angles,
        )
        routed_indices = [
            (router.start_index, router.end_index, lane_points(router))
            for router in routers
        ]
    else:
        # A caller's corridor, as the optical bundle's: one pair runs through
        # it, several each take a lane `separation` apart.
        given = np.asarray(waypoints, dtype=np.float64)
        if len(pairs) == 1:
            routed_indices = [
                (
                    0,
                    0,
                    np.vstack([first[0].center, given, second[0].center]).astype(
                        np.float64
                    ),
                )
            ]
        else:
            corridors = _waypoint_lanes(
                [
                    (_with_angle(a, sa), _with_angle(b, ea))
                    for a, b, sa, ea in zip(
                        first,
                        second,
                        _per_port(start_angles, len(pairs)),
                        _per_port(end_angles, len(pairs)),
                    )
                ],
                given,
                separation,
                0.0,
                width=line_width,
                sort_ports=sort_ports,
            )
            routed_indices = [
                (i, j, _without_collinear(spine)) for i, j, spine in corridors
            ]
    if check_port_compatibility:
        _check_resolved_pairs([(first[i], second[j]) for i, j, _ in routed_indices])

    committed_first = [end.place(component) for end in planned_first]
    committed_second = [end.place(component) for end in planned_second]
    routed = [
        (committed_first[i], committed_second[j], spine)
        for i, j, spine in routed_indices
    ]
    spines: list[Route] = []
    for start, end, spine in routed:
        spines.append(_route(start, end, spine, layer=layer, width=line_width))
        gf.extrude(component, gf.rect(layer, line_width), spine, ports=None)
    for start, end, _ in routed:
        component.record_route_connect(start, end)
    _label_lengths(component, spines, layer_label)
    _place_markers(component, waypoints, layer_marker)
    return spines


@mirrors("gdsfactory.routing.route_bundle.get_min_spacing")
def get_min_spacing(
    ports1: Ports,
    ports2: Ports,
    separation: float = 5.0,
    radius: float = 5.0,
    sort_ports: bool = True,
) -> float:
    """The vertical room a fanout needs, as gdsfactory9's `get_min_spacing`.

    Args:
        ports1: first list of ports.
        ports2: second list of ports.
        separation: minimum separation between two straights in um.
        radius: bend radius in um.
        sort_ports: sort the ports according to the axis.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_bundle import get_min_spacing

        a = gf.components.mmi1x2()
        get_min_spacing([a.ports["o2"], a.ports["o3"]], [a.ports["o2"], a.ports["o3"]])
        ```
    """
    ports1 = list(ports1)
    ports2 = list(ports2)
    if not ports1 or not ports2:
        raise ValueError("ports1 and ports2 must be non-empty")
    if len(ports1) != len(ports2):
        raise ValueError(f"ports1={len(ports1)} and ports2={len(ports2)} must be equal")
    axis = "X" if ports1[0].orientation in (0, 180) else "Y"
    if sort_ports and axis == "X":
        ports1 = sorted(ports1, key=lambda port: port.y)
        ports2 = sorted(ports2, key=lambda port: port.y)
    elif sort_ports:
        ports1 = sorted(ports1, key=lambda port: port.x)
        ports2 = sorted(ports2, key=lambda port: port.x)
    j = 0
    min_j = 0
    max_j = 0
    for port1, port2 in zip(ports1, ports2):
        a = port1.y if axis == "X" else port1.x
        b = port2.y if axis == "X" else port2.x
        j += 1 if b >= a else -1
        min_j = min(min_j, j)
        max_j = max(max_j, j)
    return (max_j - min_j) * separation + 2 * radius + 1.0


TOLERANCE = 1
"""Tolerance, in database units, for placing a route, as gdsfactory's."""

OpticalManhattanRoute = Route
"""A manhattan route; gdsfactory9 names kfactory's, gdsfactory10 the materialized geometry."""
