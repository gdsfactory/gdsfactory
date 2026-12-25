"""gdsfactory10's mirror of gdsfactory9's ``routing/route_bundle_all_angle.py``.

gdsfactory9 routes with kfactory's all-angle bundle engine
(`kfactory.routing.aa.optical.route_bundle`). gdsfactory10 re-models it here: each
route is a polyline of corners, joined to its ports with one bend where the
two rays meet and two bends otherwise, and placed as off-grid
`straight_all_angle`/`bend_euler_all_angle` references, as
kfactory places virtual instances.

A `backbone` is offset per route into lanes at a pitch of the port width plus
`separation` (an edge-to-edge gap), as kfactory's `backbone2bundle`. With no
`backbone`, gdsfactory10 derives one when the bundle has a common start and end
direction, so the routes converge to `separation` along the trunk; where it
cannot (no common direction, or no room for the bends), each pair is routed
on its own, as kfactory does without a backbone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, TypedDict

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import (
        CellAllAngleSpec,
        ComponentSpec,
        Coordinates,
        CrossSectionSpec,
        Port,
    )


__all__ = ["route_bundle_all_angle"]

_TOLERANCE = 1e-3  # µm: one database unit of slack when fitting bends.
# Degrees: a smaller turn is a straight (grid-snapped ports leave such slivers).
_ANGLE_TOLERANCE = 0.01


def _direction(angle: float) -> np.ndarray:
    radians = math.radians(angle)
    return np.array([math.cos(radians), math.sin(radians)])


def _left(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[1], vector[0]])


def _wrap(angle: float) -> float:
    """An angle in degrees, normalized to `(-180, 180]`."""
    angle = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if angle == -180.0 else angle


def _angle_of(vector: np.ndarray) -> float:
    return math.degrees(math.atan2(vector[1], vector[0]))


def _cut(
    p: np.ndarray, d: np.ndarray, q: np.ndarray, e: np.ndarray
) -> tuple[float, float] | None:
    """`(t, u)` with `p + t*d == q + u*e`, or `None` for parallel lines."""
    det = d[0] * -e[1] - d[1] * -e[0]
    if abs(det) < 1e-12:
        return None
    rhs = q - p
    t = (rhs[0] * -e[1] - rhs[1] * -e[0]) / det
    u = (d[0] * rhs[1] - d[1] * rhs[0]) / det
    return t, u


class _CellOptions(TypedDict, total=False):
    cross_section: gt.CrossSectionSpec


class _Cells:
    """The route's straight and bend factories, with each bend's effective
    radius (the distance from a bend port to its tangents' crossing), as
    kfactory's `_get_effective_radius`."""

    def __init__(
        self,
        straight: gt.ComponentSpecOrComponent,
        bend: gt.ComponentSpecOrComponent,
        cross_section: gt.CrossSectionSpec | None,
        width: float,
    ) -> None:
        from gdsfactory._resolve import get_component

        self._get = get_component
        self.straight = straight
        self.bend = bend
        self.cross_section = cross_section
        self.width = width
        self._bends = {}
        # The 90 degree bend's tangent: an estimate for any other angle while
        # searching (exact for a circular or arc-floorplan bend), checked
        # against the real cell when it is placed.
        self.radius90 = self.bend_cell(90.0)[1]

    def _kwargs(self) -> _CellOptions:
        kwargs: _CellOptions = {}
        if self.cross_section is not None:
            kwargs["cross_section"] = self.cross_section
        return kwargs

    def straight_cell(self, length: float) -> gf.Component:
        return self._get(self.straight, length=length, **self._kwargs())

    def bend_cell(self, angle: float) -> tuple[gf.Component, float]:
        angle = round(abs(angle), 9)
        cached = self._bends.get(angle)
        if cached is None:
            cell = self._get(self.bend, angle=angle, **self._kwargs())
            ports = list(cell.ports)
            p1, p2 = ports[0], ports[1]
            c1 = np.asarray(p1.center, dtype=float)
            c2 = np.asarray(p2.center, dtype=float)
            hit = _cut(c1, _direction(p1.orientation), c2, _direction(p2.orientation))
            radius = math.inf if hit is None else abs(float(hit[0]))
            cached = (cell, radius)
            self._bends[angle] = cached
        return cached

    def estimate(self, angle: float) -> float:
        """A bend's effective radius for `angle` degrees, from the 90 degree one."""
        return self.radius90 * math.tan(math.radians(abs(angle)) / 2)


def _port_pose(port: _gdsf.Port) -> tuple[np.ndarray, float]:
    return np.asarray(port.center, dtype=float), float(port.orientation)


def _connect(
    cells: _Cells,
    start: np.ndarray,
    start_angle: float,
    end: np.ndarray,
    end_angle: float,
) -> list[np.ndarray]:
    """The corners joining a port to a target, as kfactory's
    `_get_connection_between_ports`.

    `start_angle` is the port's outward direction and `end_angle` the target's
    (pointing back toward the port). One corner where the two rays cross ahead
    of both; otherwise two, the first a bend's tangent ahead of the port and
    the second as close to the target as fits (kfactory's `optimize_route`).
    """
    d_start = _direction(start_angle)
    d_end = _direction(end_angle)
    hit = _cut(start, d_start, end, d_end)
    if hit is not None and hit[0] > _TOLERANCE and hit[1] > _TOLERANCE:
        return [start + hit[0] * d_start]
    gap = end - start
    if (
        hit is None
        and float(d_start @ d_end) < 0
        and abs(float(gap @ _left(d_start))) < _TOLERANCE
        and float(gap @ d_start) >= -_TOLERANCE
    ):
        # Already in line and facing the target: a straight run.
        return []

    best = None
    travel_in = end_angle + 180.0
    for alpha in np.arange(-180.0, 180.0, 0.05):
        turn1 = _wrap(alpha - start_angle)
        turn2 = _wrap(travel_in - alpha)
        if (
            abs(turn1) < 1e-9
            or abs(turn2) < 1e-9
            or abs(turn1) >= 179.9
            or abs(turn2) >= 179.9
        ):
            continue
        eff1 = cells.estimate(turn1)
        eff2 = cells.estimate(turn2)
        corner1 = start + eff1 * d_start
        cross = _cut(corner1, _direction(alpha), end, d_end)
        if cross is None:
            continue
        middle, tail = cross
        if middle < eff1 + eff2 - _TOLERANCE or tail < eff2 - _TOLERANCE:
            continue
        cost = (tail - eff2, abs(turn1) + abs(turn2))
        if best is None or cost < best[0]:
            best = (cost, [corner1, end + tail * d_end])
    if best is None:
        raise ValueError(
            f"Cannot find an automatic route from {tuple(start)} to {tuple(end)}"
        )
    return best[1]


def _offset_polyline(
    points: Sequence[np.ndarray] | np.ndarray, offset: float
) -> list[np.ndarray]:
    """`points` shifted `offset` to the left of their direction of travel: each
    edge shifted, and consecutive shifted edges cut (kfactory's
    `backbone2bundle`)."""
    points = [np.asarray(p, dtype=float) for p in points]
    edges = []
    for a, b in zip(points, points[1:]):
        d = b - a
        d = d / np.hypot(*d)
        shift = _left(d) * offset
        edges.append((a + shift, b + shift, d))
    result = [edges[0][0]]
    for (a1, _, d1), (a2, _, d2) in zip(edges, edges[1:]):
        hit = _cut(a1, d1, a2, d2)
        result.append(a2 if hit is None else a1 + hit[0] * d1)
    result.append(edges[-1][1])
    return result


def _lane_offsets(widths: Sequence[float], spacings: Sequence[float]) -> list[float]:
    """Each lane's offset left of the backbone, the first leftmost, at a pitch
    of the port width plus the spacing (kfactory's `backbone2bundle`, without
    its floor-division rounding)."""
    total = sum(widths) + sum(spacings)
    x = -total / 2
    offsets = []
    for width, spacing in zip(widths, spacings):
        x += width / 2 + spacing / 2
        offsets.append(-x)
        x += spacing / 2 + width / 2
    return offsets


def _join(
    cells: _Cells,
    port_start: tuple[np.ndarray, float],
    port_end: tuple[np.ndarray, float],
    lane: list[np.ndarray],
) -> list[np.ndarray]:
    """A route from `port_start` along `lane` to `port_end`: the lane with
    each end joined to its port (kfactory's `route_bundle` with a backbone)."""
    p1, a1 = port_start
    p2, a2 = port_end
    lane = [np.asarray(p, dtype=float) for p in lane]
    head = _connect(cells, p1, a1, lane[0], _angle_of(lane[0] - lane[1]))
    tail = _connect(cells, p2, a2, lane[-1], _angle_of(lane[-1] - lane[-2]))
    # One corner keeps the lane's end point (collinear, dropped below); two
    # replace it with the second corner, which lies on the lane's first edge.
    middle = lane if len(head) < 2 else lane[1:]
    middle = middle if len(tail) < 2 else middle[:-1]
    return _dedupe([p1, *head, *middle, *reversed(tail), p2])


def _dedupe(points: Sequence[np.ndarray] | np.ndarray) -> list[np.ndarray]:
    kept = []
    for point in points:
        if not kept or np.hypot(*(point - kept[-1])) > 1e-9:
            kept.append(point)
    # Drop collinear interior points: a zero-angle corner is not a bend.
    result = [kept[0]]
    for index in range(1, len(kept) - 1):
        turn = _wrap(
            _angle_of(kept[index + 1] - kept[index])
            - _angle_of(kept[index] - result[-1])
        )
        if abs(turn) > _ANGLE_TOLERANCE:
            result.append(kept[index])
    result.append(kept[-1])
    return result


def _fits(cells: _Cells, points: Sequence[np.ndarray] | np.ndarray) -> bool:
    """Whether every segment holds the bends at both of its ends (estimated)."""
    effs = [0.0]
    for a, b, c in zip(points, points[1:], points[2:]):
        effs.append(cells.estimate(_wrap(_angle_of(c - b) - _angle_of(b - a))))
    effs.append(0.0)
    for index, (a, b) in enumerate(zip(points, points[1:])):
        if np.hypot(*(b - a)) < effs[index] + effs[index + 1] - _TOLERANCE:
            return False
    return True


def _place(
    component: _gdsf.Component,
    cells: _Cells,
    points: Sequence[np.ndarray] | np.ndarray,
    straight_ports: tuple[str, str],
    bend_ports: tuple[str, str],
) -> list[tuple[gf.Instance, str, str]]:
    """Place one route's straights and bends along `points`, as kfactory's
    all-angle `route`, with off-grid references."""
    instances = []
    position = points[0]
    heading = _angle_of(points[1] - points[0])

    def put(cell: _gdsf.Component, entry: str, exit_: str) -> None:
        nonlocal position, heading
        ports = {port.name: port for port in cell.ports}
        port_in, port_out = ports[entry], ports[exit_]
        rotation = heading + 180.0 - float(port_in.orientation)
        r = math.radians(rotation)
        rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        origin = position - rot @ np.asarray(port_in.center, dtype=float)
        ref = component.add_ref_off_grid(
            cell, float(origin[0]), float(origin[1]), angle=rotation
        )
        position = origin + rot @ np.asarray(port_out.center, dtype=float)
        heading = float(port_out.orientation) + rotation
        instances.append((ref, entry, exit_))

    offset = 0.0
    previous = points[0]
    for index in range(1, len(points)):
        point = points[index]
        turn = 0.0
        radius = 0.0
        if index < len(points) - 1:
            turn = _wrap(
                _angle_of(points[index + 1] - point) - _angle_of(point - previous)
            )
            radius = cells.bend_cell(turn)[1]
        run = float(np.hypot(*(point - previous))) - offset - radius
        if run < -_TOLERANCE:
            raise ValueError(
                f"Not enough space to place bends at points "
                f"{[tuple(previous), tuple(point)]}. Needed space={offset + radius}, "
                f"available space={float(np.hypot(*(point - previous)))}"
            )
        if run > _TOLERANCE:
            put(cells.straight_cell(round(run, 6)), *straight_ports)
        if turn:
            cell = cells.bend_cell(turn)[0]
            if turn > 0:
                put(cell, bend_ports[0], bend_ports[1])
            else:
                put(cell, bend_ports[1], bend_ports[0])
        offset = radius
        previous = point
    return instances


def _auto_backbone(
    cells: _Cells,
    poses1: list[tuple[np.ndarray, float]],
    poses2: list[tuple[np.ndarray, float]],
    offsets: Sequence[float],
) -> list[np.ndarray] | None:
    """A trunk for a bundle with a common start and end direction, or `None`.

    The trunk leaves along the start ports' direction through their centroid
    and arrives along the end ports' direction through theirs; each end of it
    sits past the ports far enough for every route to S-bend onto its lane.
    """
    a1 = poses1[0][1]
    a2 = poses2[0][1]
    if any(abs(_wrap(a - a1)) > 1e-6 for _, a in poses1):
        return None
    if any(abs(_wrap(a - a2)) > 1e-6 for _, a in poses2):
        return None
    d1, d2 = _direction(a1), _direction(a2)
    c1 = np.mean([p for p, _ in poses1], axis=0)
    c2 = np.mean([p for p, _ in poses2], axis=0)
    n1 = _left(d1)
    n2 = _left(-d2)  # left of travel at the end, where the route moves along -d2

    def jog(lateral: float) -> float:
        """The run an S-bend of `lateral` takes, at up to 45 degrees."""
        lateral = abs(lateral)
        if lateral < 1e-9:
            return 0.0
        radius = cells.radius90
        limit = math.degrees(math.acos(max(-1.0, 1.0 - lateral / (2 * radius))))
        angle = min(45.0, limit)
        return 2 * radius * math.tan(math.radians(angle) / 2) + lateral / math.tan(
            math.radians(angle)
        )

    def reach(
        poses: list[tuple[np.ndarray, float]],
        centre: np.ndarray,
        d: np.ndarray,
        n: np.ndarray,
        lane_offsets: Sequence[float],
    ) -> float:
        front = max(float((p - centre) @ d) for p, _ in poses)
        need = max(
            jog(float((p - centre) @ n) - o) for (p, _), o in zip(poses, lane_offsets)
        )
        return front + need

    hit = _cut(c1, d1, c2, d2)
    if hit is not None and hit[0] > 0 and hit[1] > 0:
        corner = c1 + hit[0] * d1
        start = c1 + reach(poses1, c1, d1, n1, offsets) * d1
        end = c2 + reach(poses2, c2, d2, n2, offsets) * d2
        return [start, corner, end]
    if hit is None and float(d1 @ d2) < 0 and float((c2 - c1) @ d1) > 0:
        # Facing each other: a straight trunk midway between the two centroids.
        centre = (c1 + c2) / 2
        base1 = c1 + float((centre - c1) @ n1) * n1
        base2 = c2 + float((centre - c2) @ n1) * n1
        start = base1 + reach(poses1, base1, d1, n1, offsets) * d1
        end = base2 + reach(poses2, base2, d2, n2, offsets) * d2
        if float((end - start) @ d1) <= 0:
            return None
        return [start, end]
    return None


@mirrors(
    "gdsfactory.routing.route_bundle_all_angle.route_bundle_all_angle",
    type_divergence={
        "return": "gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute]",
    },
)
def route_bundle_all_angle(
    component: ComponentSpec,
    ports1: list[Port],
    ports2: list[Port],
    backbone: Coordinates | None = None,
    separation: list[float] | float = 3.0,
    straight: CellAllAngleSpec = "straight_all_angle",
    bend: CellAllAngleSpec = "bend_euler_all_angle",
    bend_ports: tuple[str, str] = ("o1", "o2"),
    straight_ports: tuple[str, str] = ("o1", "o2"),
    cross_section: CrossSectionSpec | None = None,
) -> Annotated[
    list[PlacedRoute],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute]"
    ),
]:
    """Legacy · gdsfactory9. Route a bundle between non-Manhattan ports.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    A `backbone` is offset into one lane per route, the first leftmost, at a
    pitch of the port width plus `separation` (a float, or one per route);
    each route bends from its port onto its lane and off it to its end port.
    With no `backbone`, gdsfactory10 derives a trunk when all start ports share a
    direction and all end ports share one, assigns the lanes in the start
    ports' order, and the routes run at `separation` along it — gdsfactory9
    routes each pair on its own there and ignores `separation`. Otherwise
    (or when the trunk leaves no room for the bends) each pair is routed on
    its own, as gdsfactory9's. Returns one spine per route, carrying its
    placed references and its polyline length in µm.

    Args:
        component: to add the routing.
        ports1: list of start ports to connect.
        ports2: list of end ports to connect.
        backbone: list of points to connect the ports.
        separation: list of spacings.
        straight: function to create straights.
        bend: function to create bends.
        bend_ports: tuple of ports to connect the bends.
        straight_ports: tuple of ports to connect the straights.
        cross_section: cross_section to use. Overrides the cross_section. None takes that of each start port, unless `straight` or `bend` is given.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes instead of gdsfactory9's list[OpticalAllAngleRoute]] Result of type `list[Route]`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        a = c << gf.components.mmi1x2()
        b = c << gf.components.mmi1x2()
        b.move((80, 30))
        b.rotate(150)
        gf.routing.route_bundle_all_angle(c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]])
        c.plot()
        ```
    """
    from gdsfactory.pdk import get_cross_section

    from .route_bundle import _route

    ports1 = list(ports1)
    ports2 = list(ports2)
    if len(ports1) != len(ports2):
        raise ValueError(f"ports1={len(ports1)} and ports2={len(ports2)} must be equal")
    if not ports1:
        return []
    if cross_section is not None:
        cross_section = get_cross_section(cross_section)
    count = len(ports1)
    spacings = (
        [float(s) for s in separation]
        if isinstance(separation, (list, tuple))
        else [float(separation)] * count
    )
    widths = [float(port.width) for port in ports1]
    poses1 = [_port_pose(port) for port in ports1]
    poses2 = [_port_pose(port) for port in ports2]
    cells_by_width = {}
    # A route that names no profile takes that of the port it starts on. Other
    # cells keep their own.
    default = straight == "straight_all_angle" and bend == "bend_euler_all_angle"
    profiles = {}
    if cross_section is None and default:
        profiles = {
            w: getattr(port, "cross_section", None) for w, port in zip(widths, ports1)
        }

    def cells_for(width: float) -> _Cells:
        if width not in cells_by_width:
            profile = profiles.get(width, cross_section)
            cells_by_width[width] = _Cells(straight, bend, profile, width)
        return cells_by_width[width]

    plans = None
    if backbone is not None and len(backbone) > 0:
        if len(backbone) < 2:
            raise NotImplementedError(
                "A bundle with less than two points has no orientation. "
                "Cannot automatically determine orientation."
            )
        offsets = _lane_offsets(widths, spacings)
        plans = [
            _join(
                cells_for(w),
                poses1[i],
                poses2[i],
                _offset_polyline(backbone, offsets[i]),
            )
            for i, w in enumerate(widths)
        ]
    else:
        # Lanes in the start ports' left-to-right order (left of travel first).
        d1 = _direction(poses1[0][1])
        order = sorted(range(count), key=lambda i: -float(poses1[i][0] @ _left(d1)))
        ranked = _lane_offsets([widths[i] for i in order], [spacings[i] for i in order])
        offsets = [0.0] * count
        for rank, index in enumerate(order):
            offsets[index] = ranked[rank]
        trunk = _auto_backbone(cells_for(widths[0]), poses1, poses2, offsets)
        if trunk is not None:
            try:
                plans = [
                    _join(
                        cells_for(w),
                        poses1[i],
                        poses2[i],
                        _offset_polyline(trunk, offsets[i]),
                    )
                    for i, w in enumerate(widths)
                ]
            except ValueError:
                plans = None
            if plans is not None and not all(
                _fits(cells_for(w), plan) for w, plan in zip(widths, plans)
            ):
                plans = None
        if plans is None:
            plans = []
            for i, w in enumerate(widths):
                (p1, a1), (p2, a2) = poses1[i], poses2[i]
                plans.append(_dedupe([p1, *_connect(cells_for(w), p1, a1, p2, a2), p2]))

    routes = []
    for i, plan in enumerate(plans):
        placed = _place(
            component, cells_for(widths[i]), plan, straight_ports, bend_ports
        )
        instances = [ref for ref, _, _ in placed]
        if placed:
            component.record_route_connect(ports1[i], placed[0][0].ports[placed[0][1]])
            for (prev_ref, _, prev_exit), (next_ref, next_entry, _) in zip(
                placed, placed[1:]
            ):
                component.record_route_connect(
                    prev_ref.ports[prev_exit], next_ref.ports[next_entry]
                )
            component.record_route_connect(
                placed[-1][0].ports[placed[-1][2]], ports2[i]
            )
        else:
            component.record_route_connect(ports1[i], ports2[i])
        route = _route(
            ports1[i],
            ports2[i],
            np.asarray(plan, dtype=np.float64),
            instances=tuple(instances),
            n_bend90=sum(1 for ref in instances if "bend" in ref.cell.name),
        )
        # The all-angle route reports its backbone length, in microns
        # (kfactory's `OpticalAllAngleRoute.length`, unlike the manhattan
        # routes' dbu).
        route._length = route.length
        routes.append(route)
    return routes
