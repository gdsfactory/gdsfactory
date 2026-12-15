"""gdsfactory10's mirror of gdsfactory9's ``routing/route_astar.py``."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import (
    MirrorAdded,
    MirrorRemoved,
    MirrorTypeDivergence,
    mirrors,
)

if TYPE_CHECKING:
    from typing import Sequence

    from numpy.typing import NDArray

    from gdsfactory._gdsf import Component
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import (
        ComponentSpec,
        Coordinate,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        Port,
        Route,
    )


__all__ = [
    "Node",
    "ROUTE_BUNDLE_KWARGS",
    "astar_grid",
    "count_bends",
    "get_route_bend_count",
    "nearest_open_node",
    "path_from_nodes",
    "route_astar",
    "route_astar_single",
    "route_astar_waypoints",
    "simplify_path",
]


class Node:
    """A point on the A* grid (gdsfactory9's ``Node``)."""

    def __init__(
        self,
        parent: _gdsf.Component | None = None,
        position: tuple[float, float] = (0, 0),
    ) -> None:
        self.parent = parent
        self.position = position
        self.g = 0
        self.h = 0
        self.f = self.g + self.h


ROUTE_BUNDLE_KWARGS = {"raise_on_error", "port_type", "radius"}


@mirrors("gdsfactory.routing.route_astar.astar_grid")
def astar_grid(
    blocked: NDArray[np.bool_],
    start_node: tuple[int, int],
    end_node: tuple[int, int],
) -> list[tuple[int, int]]:
    """A shortest Manhattan grid path, as gdsfactory9's ``astar_grid``.

    Re-modeled: gdsfactory9 raises `networkx.NetworkXNoPath`; gdsfactory10 does not
    depend on networkx and raises a `ValueError` instead.

    Args:
        blocked: Blocked.
        start_node: Start node.
        end_node: End node.

    Returns:
        Result of type `list[tuple[int, int]]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.routing.route_astar import astar_grid

        grid = np.zeros((5, 5), dtype=bool)
        grid[2, 1:4] = True
        len(astar_grid(grid, (0, 0), (4, 4)))
        ```
    """
    start = nearest_open_node(start_node, blocked)
    end = nearest_open_node(end_node, blocked)
    if start == end:
        return [start]

    nx_, ny_ = blocked.shape
    ex, ey = end
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    best_g = np.full((nx_, ny_, 4), np.inf)
    best_t = np.full((nx_, ny_, 4), 10**9, dtype=np.int32)
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    h0 = abs(start[0] - ex) + abs(start[1] - ey)
    heap: list[tuple[int, int, int, int, int, int]] = [
        (h0, 0, 0, start[0], start[1], -1)
    ]

    while heap:
        _, turns, neg_g, ci, cj, cd = heapq.heappop(heap)
        current_g = -neg_g
        if cd >= 0 and (
            current_g > best_g[ci, cj, cd]
            or (current_g == best_g[ci, cj, cd] and turns > best_t[ci, cj, cd])
        ):
            continue
        if ci == ex and cj == ey:
            path = [(ci, cj)]
            state = (ci, cj, cd)
            while state in came_from:
                state = came_from[state]
                path.append((state[0], state[1]))
            path.reverse()
            return path

        tentative_g = current_g + 1
        for nd, (di, dj) in enumerate(dirs):
            ni, nj = ci + di, cj + dj
            if ni < 0 or nj < 0 or ni >= nx_ or nj >= ny_ or blocked[ni, nj]:
                continue
            nt = turns if (cd < 0 or nd == cd) else turns + 1
            bg = best_g[ni, nj, nd]
            bt = best_t[ni, nj, nd]
            if tentative_g < bg or (tentative_g == bg and nt < bt):
                best_g[ni, nj, nd] = tentative_g
                best_t[ni, nj, nd] = nt
                came_from[(ni, nj, nd)] = (ci, cj, cd)
                nf = tentative_g + abs(ni - ex) + abs(nj - ey)
                heapq.heappush(heap, (nf, nt, -tentative_g, ni, nj, nd))

    raise ValueError(f"No path between {start_node} and {end_node}.")


@mirrors(
    "gdsfactory.routing.route_astar.count_bends",
    type_divergence={
        "waypoints": "gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint]"
    },
)
def count_bends(
    waypoints: Annotated[
        Sequence[Coordinate],
        MirrorTypeDivergence(
            "gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint]"
        ),
    ],
) -> int:
    """The number of direction changes along a polyline, as gdsfactory9's.

    Re-modeled: waypoints are `(x, y)` pairs (gdsfactory9 takes kfactory
    `DPoint`s).

    Args:
        waypoints: [type_divergence: gdsfactory10 takes Sequence[Coordinate] tuples instead of gdsfactory9's Sequence[kdb.DPoint]] Waypoints.

    Returns:
        Computed integer value.

    Example:
        ```gdsf
        from gdsfactory.routing.route_astar import count_bends

        count_bends([(0, 0), (10, 0), (10, 10), (20, 10)])
        ```
    """
    if len(waypoints) < 3:
        return 0
    bends = 0
    previous_direction = None
    for p1, p2 in pairwise(waypoints):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            continue
        length = np.hypot(dx, dy)
        direction = (round(dx / length, 4), round(dy / length, 4))
        if previous_direction is not None and direction != previous_direction:
            bends += 1
        previous_direction = direction
    return bends


def _parse_bbox_to_array(bbox: tuple[Coordinate, Coordinate]) -> NDArray[np.float64]:
    """A bbox `((x0, y0), (x1, y1))` as `[[x0, y0], [x1, y1]]`."""
    (x0, y0), (x1, y1) = bbox
    return np.array([[x0, y0], [x1, y1]], dtype=np.float64)


def _port_direction(port: _gdsf.Port) -> tuple[float, float]:
    """Unit Manhattan direction vector `(dx, dy)` for a port's orientation."""
    raw = float(port.orientation) % 360.0
    angle = round(raw) % 360
    if abs(((raw - angle + 180.0) % 360.0) - 180.0) > 1e-6 or angle not in (
        0,
        90,
        180,
        270,
    ):
        raise ValueError("port orientation must be in [0, 90, 180, 270]")
    return {
        0: (1.0, 0.0),
        90: (0.0, 1.0),
        180: (-1.0, 0.0),
        270: (0.0, -1.0),
    }[angle]


def _obstacle_boxes(
    c: _gdsf.Component, avoid_layers: Sequence[LayerSpec] | None = None
) -> list[tuple[float, float, float, float]]:
    """Axis-aligned obstacle bounding boxes `(x0, y0, x1, y1)` in `c`."""
    from gdsfactory.functions import get_polygons
    from gdsfactory.pdk import get_layer_tuple

    boxes: list[tuple[float, float, float, float]] = []
    if avoid_layers is None:
        for reference in c.insts.values():
            (x0, y0), (x1, y1) = reference.bbox
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
    else:
        layers = [get_layer_tuple(layer) for layer in avoid_layers]
        polygons = get_polygons(c, by="tuple", layers=layers)
        for layer_polygons in polygons.values():
            for polygon in layer_polygons:
                points = np.asarray(polygon, dtype=float)
                boxes.append(
                    (
                        float(points[:, 0].min()),
                        float(points[:, 1].min()),
                        float(points[:, 0].max()),
                        float(points[:, 1].max()),
                    )
                )
    return boxes


def _generate_grid(
    c: _gdsf.Component,
    resolution: float = 0.5,
    avoid_layers: Sequence[LayerSpec] | None = None,
    distance: float = 1,
    *,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """A discretization grid over `c` with obstacle cells set, as gdsfactory9's.

    Re-modeled: bboxes come from `Component.bbox`/`Instance.bbox`, and
    `avoid_layers` are `(layer, datatype)` pairs. Grid step is strictly
    `resolution` and every cell `[a[i], a[i] + resolution] x [b[j], b[j] + resolution]`
    overlapping an expanded obstacle is marked blocked so no grid edge can jump
    across an obstacle.
    """
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    if c.bbox is not None:
        (x0, y0), (x1, y1) = c.bbox
        if np.isfinite([x0, y0, x1, y1]).all():
            xmin, ymin, xmax, ymax = float(x0), float(y0), float(x1), float(y1)
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        xmin = min(xmin, float(bx0))
        ymin = min(ymin, float(by0))
        xmax = max(xmax, float(bx1))
        ymax = max(ymax, float(by1))
    if not np.isfinite([xmin, ymin, xmax, ymax]).all():
        xmin = ymin = xmax = ymax = 0.0

    margin = max(float(distance) + 2.0 * float(resolution), 2.0 * float(resolution))
    x0_grid = xmin - margin
    y0_grid = ymin - margin
    nx = max(int(np.ceil((xmax + margin - x0_grid) / resolution)) + 1, 2)
    ny = max(int(np.ceil((ymax + margin - y0_grid) / resolution)) + 1, 2)
    a = x0_grid + np.arange(nx, dtype=np.float64) * resolution
    b = y0_grid + np.arange(ny, dtype=np.float64) * resolution
    grid = np.zeros((len(a), len(b)), dtype=np.float64)

    for bx0, by0, bx1, by1 in _obstacle_boxes(c, avoid_layers):
        ix = (a + resolution > bx0 - distance) & (a < bx1 + distance)
        iy = (b + resolution > by0 - distance) & (b < by1 + distance)
        if not ix.any():
            ix[int(np.abs((a + resolution / 2.0) - (bx0 + bx1) / 2.0).argmin())] = True
        if not iy.any():
            iy[int(np.abs((b + resolution / 2.0) - (by0 + by1) / 2.0).argmin())] = True
        grid[np.ix_(ix, iy)] = 1.0

    return np.round(grid, 3), np.round(a, 3), np.round(b, 3)


def _clean_points(
    points: Sequence[Coordinate | np.ndarray],
) -> list[NDArray[np.float64]]:
    """Remove duplicate and collinear consecutive points."""
    if len(points) < 2:
        return [np.asarray(p, dtype=float) for p in points]
    deduped: list[NDArray[np.float64]] = [np.asarray(points[0], dtype=np.float64)]
    for point in points[1:]:
        if not np.allclose(point, deduped[-1], atol=1e-9, rtol=0.0):
            deduped.append(np.asarray(point, dtype=float))
    if len(deduped) < 3:
        return deduped
    cleaned = [deduped[0]]
    for i in range(1, len(deduped) - 1):
        previous, current, following = cleaned[-1], deduped[i], deduped[i + 1]
        v1 = current - previous
        v2 = following - current
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        # Keep 180-degree reversals so downstream validation can reject them
        # instead of silently collapsing a fold.
        if abs(cross) > 1e-9 or float(np.dot(v1, v2)) < 0.0:
            cleaned.append(current)
    cleaned.append(deduped[-1])
    return cleaned


def _connect_waypoints_to_ports(
    waypoints: Sequence[Coordinate | NDArray[np.float64]],
    port1: Port,
    port2: Port,
    radius: float,
) -> list[np.ndarray]:
    """Build a complete port-to-port Manhattan spine passing through `waypoints`.

    `route_single(..., waypoints=...)` treats `waypoints` as the full spine,
    whereas `route_astar_waypoints` produces interior A* grid points. Joining
    `port1` to `waypoints[0]` and `waypoints[-1]` to `port2` guarantees the
    route starts and ends on the ports along their orientations.
    """
    from .route_manhattan import route_manhattan

    c1 = np.array([float(port1.x), float(port1.y)], dtype=np.float64)
    c2 = np.array([float(port2.x), float(port2.y)], dtype=np.float64)
    u1 = np.array(_port_direction(port1), dtype=np.float64)
    u2 = np.array(_port_direction(port2), dtype=np.float64)

    pts = _clean_points(waypoints)
    if not pts:
        return list(route_manhattan(port1, port2, radius))

    # Trim overshoot if an end leg already passes through port1 or port2 along
    # the port's exit/entry direction.
    if len(pts) >= 2:
        d0 = pts[1] - pts[0]
        if (
            float(np.dot(d0, u1)) > 1e-9
            and abs(float(d0[0] * u1[1] - d0[1] * u1[0])) <= 1e-9
        ):
            rel = c1 - pts[0]
            if (
                abs(float(rel[0] * u1[1] - rel[1] * u1[0])) <= 1e-9
                and 0.0 <= float(np.dot(rel, u1)) < float(np.dot(d0, u1)) - 1e-9
            ):
                pts[0] = c1.copy()
        dend = pts[-1] - pts[-2]
        if (
            float(np.dot(dend, -u2)) > 1e-9
            and abs(float(dend[0] * u2[1] - dend[1] * u2[0])) <= 1e-9
        ):
            rel = c2 - pts[-2]
            if abs(float(rel[0] * u2[1] - rel[1] * u2[0])) <= 1e-9 and 1e-9 < float(
                np.dot(rel, -u2)
            ) <= float(np.dot(dend, -u2)):
                pts[-1] = c2.copy()
        pts = _clean_points(pts)

    def heading(vector: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(float(vector[1]), float(vector[0])))) % 360.0

    if len(pts) >= 2:
        v_start = pts[1] - pts[0]
        v_end = pts[-1] - pts[-2]
        d_start = v_start / float(np.hypot(*v_start))
        d_end = v_end / float(np.hypot(*v_end))
    else:
        offset = pts[0] - c1
        if abs(offset[0]) <= 1e-9 and abs(offset[1]) <= 1e-9:
            d_start = d_end = u1
        elif abs(offset[0]) >= abs(offset[1]):
            d_start = d_end = np.array([float(np.sign(offset[0])), 0.0])
        else:
            d_start = d_end = np.array([0.0, float(np.sign(offset[1]))])

    # Connect port1 -> pts[0]
    v1 = pts[0] - c1
    dist1 = float(np.hypot(*v1))
    along1 = float(np.dot(v1, u1))
    perp1 = abs(float(v1[0] * u1[1] - v1[1] * u1[0]))
    if dist1 <= 1e-9 and float(np.dot(d_start, u1)) > 0.5:
        head: list[np.ndarray] = []
    elif (
        perp1 <= 1e-9
        and along1 > 1e-9
        and (
            float(np.dot(d_start, u1)) > 0.5
            or (abs(float(np.dot(d_start, u1))) <= 1e-9 and along1 >= radius - 1e-9)
        )
    ):
        head = [c1]
    else:
        head = [
            np.asarray(p, dtype=float)
            for p in route_manhattan(
                port1, (float(pts[0][0]), float(pts[0][1]), heading(-d_start)), radius
            )[:-1]
        ]

    # Connect pts[-1] -> port2
    v2 = pts[-1] - c2
    dist2 = float(np.hypot(*v2))
    along2 = float(np.dot(v2, u2))
    perp2 = abs(float(v2[0] * u2[1] - v2[1] * u2[0]))
    if dist2 <= 1e-9 and float(np.dot(d_end, -u2)) > 0.5:
        tail: list[np.ndarray] = []
    elif (
        perp2 <= 1e-9
        and along2 > 1e-9
        and (
            float(np.dot(d_end, -u2)) > 0.5
            or (abs(float(np.dot(d_end, -u2))) <= 1e-9 and along2 >= radius - 1e-9)
        )
    ):
        tail = [c2]
    else:
        tail = [
            np.asarray(p, dtype=float)
            for p in route_manhattan(
                (float(pts[-1][0]), float(pts[-1][1]), heading(d_end)), port2, radius
            )[1:]
        ]

    return _clean_points([*head, *pts, *tail])


def _is_valid_port_spine(spine: Sequence[np.ndarray], port1: Port, port2: Port) -> bool:
    """Whether `spine` is a valid Manhattan polyline exiting `port1` and entering `port2`."""
    if len(spine) < 2:
        return False
    c1 = np.array([float(port1.x), float(port1.y)], dtype=np.float64)
    c2 = np.array([float(port2.x), float(port2.y)], dtype=np.float64)
    u1 = np.array(_port_direction(port1), dtype=np.float64)
    u2 = np.array(_port_direction(port2), dtype=np.float64)

    if (
        float(np.hypot(*(spine[0] - c1))) > 1e-6
        or float(np.hypot(*(spine[-1] - c2))) > 1e-6
    ):
        return False

    directions: list[np.ndarray] = []
    for p1, p2 in pairwise(spine):
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        length = float(np.hypot(dx, dy))
        if length <= 1e-9:
            return False
        if abs(dx) > 1e-6 and abs(dy) > 1e-6:
            return False
        directions.append(np.array([dx / length, dy / length], dtype=np.float64))

    if float(np.dot(directions[0], u1)) < 0.5:
        return False
    if float(np.dot(directions[-1], -u2)) < 0.5:
        return False
    for d1, d2 in pairwise(directions):
        if float(np.dot(d1, d2)) < -0.5:
            return False
    return True


def _segment_hits_box(
    p1: np.ndarray, p2: np.ndarray, box: tuple[float, float, float, float]
) -> bool:
    """Whether Manhattan segment `(p1, p2)` intersects `box`."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    bx0, by0, bx1, by1 = box
    if abs(x1 - x2) <= 1e-9:
        return bx0 <= x1 <= bx1 and max(min(y1, y2), by0) <= min(max(y1, y2), by1)
    if abs(y1 - y2) <= 1e-9:
        return by0 <= y1 <= by1 and max(min(x1, x2), bx0) <= min(max(x1, x2), bx1)
    return True


def _spine_avoids_obstacles(
    spine: Sequence[np.ndarray],
    boxes: Sequence[tuple[float, float, float, float]],
    clearance: float,
    radius: float,
    *,
    strict_interior_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> bool:
    """Whether all straight legs and circular bend arcs of `spine` clear obstacles."""
    eps = 1e-6
    expanded = [
        (
            x0 - clearance + eps,
            y0 - clearance + eps,
            x1 + clearance - eps,
            y1 + clearance - eps,
        )
        for x0, y0, x1, y1 in boxes
    ]
    interiors = [
        (x0 + eps, y0 + eps, x1 - eps, y1 - eps)
        for x0, y0, x1, y1 in strict_interior_boxes
        if x1 - x0 > 2 * eps and y1 - y0 > 2 * eps
    ]
    all_boxes = expanded + interiors
    if not all_boxes:
        return True

    for p1, p2 in pairwise(spine):
        for box in all_boxes:
            if _segment_hits_box(p1, p2, box):
                return False

    if radius > 0.0 and len(spine) >= 3:
        angles = np.linspace(0.0, np.pi / 2.0, 9)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        for i in range(1, len(spine) - 1):
            prev_p, corner, next_p = spine[i - 1], spine[i], spine[i + 1]
            vin = corner - prev_p
            vout = next_p - corner
            lin = float(np.hypot(*vin))
            lout = float(np.hypot(*vout))
            if lin <= 1e-9 or lout <= 1e-9:
                continue
            uin = vin / lin
            uout = vout / lout
            # Center of the inscribed quarter-circle arc of radius `radius`.
            center = corner - radius * uin + radius * uout
            arc_x = center[0] + radius * (-cos_a * uout[0] + sin_a * uin[0])
            arc_y = center[1] + radius * (-cos_a * uout[1] + sin_a * uin[1])
            for bx0, by0, bx1, by1 in all_boxes:
                if np.any(
                    (arc_x >= bx0) & (arc_x <= bx1) & (arc_y >= by0) & (arc_y <= by1)
                ):
                    return False

    return True


def _spine_length(spine: Sequence[np.ndarray]) -> float:
    return sum(float(np.hypot(*(p2 - p1))) for p1, p2 in pairwise(spine))


@mirrors("gdsfactory.routing.route_astar.get_route_bend_count")
def get_route_bend_count(route: Route | Sequence[Coordinate]) -> int:
    """The number of 90° bends in a route, as gdsfactory9's.

    Re-modeled: a gdsfactory10 route is a spine (points), so the bends are the path's
    direction changes (`count_bends`).

    Args:
        route: Route.

    Returns:
        Computed integer value.

    Example:
        ```gdsf
        from gdsfactory.routing.route_astar import get_route_bend_count

        get_route_bend_count([(0, 0), (10, 0), (10, 10), (20, 10)])
        ```
    """
    points = route if isinstance(route, Sequence) else route.points
    points = (
        points[0]
        if isinstance(points, (list, tuple))
        and points
        and isinstance(points[0], (list, tuple, np.ndarray))
        else points
    )
    return count_bends(list(points))


@mirrors(
    "gdsfactory.routing.route_astar.route_astar_waypoints",
    removed={
        "G": "gdsfactory10 does not depend on networkx \u2014 it builds the graph itself"
    },
    type_divergence={
        "return": "gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint]"
    },
)
def route_astar_waypoints(
    *,
    port1: Port,
    port2: Port,
    resolution: float,
    G: Annotated[
        object,
        MirrorRemoved(
            "gdsfactory10 does not depend on networkx \u2014 it builds the graph itself"
        ),
    ] = None,
    blocked_grid: NDArray[np.bool_] | None = None,
    x: NDArray[np.float64] | None = None,
    y: NDArray[np.float64] | None = None,
    start_node: tuple[int, int] | None = None,
    end_node: tuple[int, int] | None = None,
) -> Annotated[
    list[NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint]"
    ),
]:
    """The waypoints of an A* route, as gdsfactory9's.

    Re-modeled: gdsfactory9 also accepts a networkx graph `G`; gdsfactory10 takes the
    blocked grid alone, and `clean_points` is local.

    Args:
        port1: Start port.
        port2: End port.
        resolution: Resolution.
        G: [removed: gdsfactory10 does not depend on networkx — it builds the graph itself] G.
        blocked_grid: Blocked grid.
        x: X.
        y: Y.
        start_node: Start node.
        end_node: End node.

    Returns:
        [type_divergence: gdsfactory10 returns a list of coordinate arrays instead of gdsfactory9's list[kdb.DPoint]] Result of type `list[NDArray[np.float64]]`.

    Example:
        ```gdsf
        import numpy as np
        import gdsfactory as gf
        from gdsfactory.routing.route_astar import route_astar_waypoints

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((20, 15))
        xs = np.linspace(-5, 30, 36)
        ys = np.linspace(-5, 20, 26)
        grid = np.zeros((len(xs), len(ys)), dtype=bool)
        pts = route_astar_waypoints(
            port1=s1.ports["o2"],
            port2=s2.ports["o1"],
            resolution=1,
            blocked_grid=grid,
            x=xs,
            y=ys,
            start_node=(10, 5),
            end_node=(25, 20),
        )
        len(pts)
        ```
    """
    path = path_from_nodes(
        blocked_grid=blocked_grid, start_node=start_node, end_node=end_node
    )
    waypoints = [(x[i] + resolution / 2, y[j] + resolution / 2) for i, j in path]
    tol = min(0.05, float(resolution) / 4.0)
    my_waypoints = [
        list(np.round(point, 3)) for point in simplify_path(waypoints, tolerance=tol)
    ]

    for port, closest_index, second_closest_index in ((port1, 0, 1), (port2, -1, -2)):
        orient = round(float(port.orientation)) % 360
        if len(my_waypoints) == 1:
            if orient in (90, 270) and abs(my_waypoints[0][0] - port.x) <= resolution:
                my_waypoints[0][0] = float(port.x)
            elif orient in (0, 180) and abs(my_waypoints[0][1] - port.y) <= resolution:
                my_waypoints[0][1] = float(port.y)
            continue
        p_close = my_waypoints[closest_index]
        p_next = my_waypoints[second_closest_index]
        if orient in (90, 270) and abs(p_close[0] - port.x) <= resolution:
            if abs(p_next[0] - p_close[0]) <= 1e-9:
                p_next[0] = float(port.x)
                p_close[0] = float(port.x)
            elif (
                abs(p_next[1] - p_close[1]) <= 1e-9
                and (p_next[0] - port.x) * (p_next[0] - p_close[0]) > 0
            ):
                p_close[0] = float(port.x)
        elif orient in (0, 180) and abs(p_close[1] - port.y) <= resolution:
            if abs(p_next[1] - p_close[1]) <= 1e-9:
                p_next[1] = float(port.y)
                p_close[1] = float(port.y)
            elif (
                abs(p_next[0] - p_close[0]) <= 1e-9
                and (p_next[1] - port.y) * (p_next[1] - p_close[1]) > 0
            ):
                p_close[1] = float(port.y)
    return _clean_points(my_waypoints)


@mirrors(
    "gdsfactory.routing.route_astar.route_astar_single",
    type_divergence={
        "G": "gdsfactory10 does not depend on networkx",
        "return": "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route",
    },
)
def route_astar_single(
    component: Component,
    port1: Port,
    port2: Port,
    resolution: float = 1,
    cross_section: CrossSectionSpec = "strip",
    bend: ComponentSpec | None = None,
    G: Annotated[
        object, MirrorTypeDivergence("gdsfactory10 does not depend on networkx")
    ] = None,
    x: NDArray[np.float64] | None = None,
    y: NDArray[np.float64] | None = None,
    start_node: tuple[int, int] | None = None,
    end_node: tuple[int, int] | None = None,
    blocked_grid: NDArray[np.bool_] | None = None,
) -> Annotated[
    PlacedRoute,
    MirrorTypeDivergence(
        "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route"
    ),
]:
    """A single A* route between two ports, as gdsfactory9's.

    Args:
        component: Component in which the final route geometry will be inserted.
        port1: Start port of the route.
        port2: End port of the route.
        resolution: Grid discretization step in microns.
        cross_section: Cross-section specification for the routed waveguide.
        bend: Component used for bends (e.g. wire_corner or bend_euler).
        G: [type_divergence: gdsfactory10 does not depend on networkx] Precomputed NetworkX grid graph with obstacle nodes removed.
        x: 1D array of x-coordinates for grid columns.
        y: 1D array of y-coordinates for grid rows.
        start_node: Approximate (i, j) index of the start grid cell.
        end_node: Approximate (i, j) index of the end grid cell.
        blocked_grid: Precomputed grid with blocked obstacle cells.

    Returns:
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Spine`.

    Example:
        ```gdsf
        import numpy as np
        import gdsfactory as gf
        from gdsfactory.routing.route_astar import route_astar_single

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((30, 20))
        xs = np.linspace(-5, 40, 46)
        ys = np.linspace(-5, 30, 36)
        grid = np.zeros((len(xs), len(ys)), dtype=bool)
        route_astar_single(
            c,
            s1.ports["o2"],
            s2.ports["o1"],
            resolution=1,
            blocked_grid=grid,
            x=xs,
            y=ys,
            start_node=(10, 5),
            end_node=(35, 25),
        )
        c.plot()
        ```
    """
    from gdsfactory.pdk import get_cross_section
    from gdsfactory.routing.route_single import route_single

    if x is None or y is None or start_node is None or end_node is None:
        raise ValueError("x, y, start_node and end_node must not be None")
    waypoints = route_astar_waypoints(
        port1=port1,
        port2=port2,
        resolution=resolution,
        blocked_grid=blocked_grid,
        x=x,
        y=y,
        start_node=start_node,
        end_node=end_node,
    )
    profile = get_cross_section(cross_section)
    effective_radius = getattr(profile, "radius", None) or 10.0
    spine = _connect_waypoints_to_ports(waypoints, port1, port2, effective_radius)
    return route_single(
        component,
        port1,
        port2,
        cross_section=profile,
        bend=bend,
        waypoints=spine,
        auto_taper=False,
    )


@mirrors(
    "gdsfactory.routing.route_astar.route_astar",
    type_divergence={
        "return": "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route",
    },
    adds=("radius",),
)
def route_astar(
    component: Component,
    port1: Port,
    port2: Port,
    resolution: float = 1,
    avoid_layers: Sequence[LayerSpec] | None = None,
    distance: float = 8,
    cross_section: CrossSectionSpec = "strip",
    bend: ComponentSpec | None = None,
    radius: Annotated[float | None, MirrorAdded] = None,
) -> Annotated[
    PlacedRoute,
    MirrorTypeDivergence(
        "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route"
    ),
]:
    """An A* router that picks the fewest-bend route, as gdsfactory9's.

    Args:
        component: Component on which the final (optimized) route will be built.
        port1: Starting port for the route.
        port2: Ending port for the route.
        resolution: Grid discretization step in microns.
        avoid_layers: Layers that should be treated as obstacles.
        distance: Clearance distance from obstacles in microns.
        cross_section: Cross-section specification for the routed waveguide.
        bend: Component to use for bends (e.g. ``wire_corner`` or ``bend_euler``).
        radius: [adds] Bend radius in um.

    Returns:
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Spine`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_astar import route_astar

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((35, 25))
        route_astar(c, s1.ports["o2"], s2.ports["o1"], resolution=2)
        c.plot()
        ```
    """
    from gdsfactory.pdk import get_cross_section
    from gdsfactory.routing.route_manhattan import route_manhattan
    from gdsfactory.routing.route_single import route_single

    profile = get_cross_section(cross_section)
    effective_radius = (
        radius if radius is not None else (getattr(profile, "radius", None) or 10.0)
    )
    half_width = float(getattr(profile, "width", 0.0) or 0.0) / 2.0

    # Validate port orientations up front (raises ValueError for non-Manhattan ports).
    u1 = _port_direction(port1)
    u2 = _port_direction(port2)

    def candidates_for(port: _gdsf.Port, u: Sequence[float]) -> list[Coordinate]:
        px, py = float(port.x), float(port.y)
        ux, uy = u
        perp_x, perp_y = -uy, ux
        r = effective_radius
        d1 = r + resolution / 2.0
        d2 = 2.0 * r + resolution / 2.0
        d3 = 3.0 * r
        return [
            (px + d1 * ux, py + d1 * uy),
            (px + d2 * ux + 2.0 * r * perp_x, py + d2 * uy + 2.0 * r * perp_y),
            (px + d2 * ux - 2.0 * r * perp_x, py + d2 * uy - 2.0 * r * perp_y),
            (px + d3 * ux, py + d3 * uy),
            (px + d3 * ux + d3 * perp_x, py + d3 * uy + d3 * perp_y),
            (px + d3 * ux - d3 * perp_x, py + d3 * uy - d3 * perp_y),
        ]

    start_points = candidates_for(port1, u1)
    end_points = candidates_for(port2, u2)
    all_pts = [
        (float(port1.x), float(port1.y)),
        (float(port2.x), float(port2.y)),
        *start_points,
        *end_points,
    ]
    bounds = (
        min(p[0] for p in all_pts),
        min(p[1] for p in all_pts),
        max(p[0] for p in all_pts),
        max(p[1] for p in all_pts),
    )

    raw_boxes = _obstacle_boxes(component, avoid_layers)

    def _point_in_box(
        px: float, py: float, box: tuple[float, float, float, float], pad: float
    ) -> bool:
        bx0, by0, bx1, by1 = box
        return bx0 - pad <= px <= bx1 + pad and by0 - pad <= py <= by1 + pad

    if avoid_layers is None:
        # Endpoint instances own port1/port2 so their exterior cannot be padded
        # away from the ports, though the route still must not enter their interior.
        endpoint_boxes = [
            box
            for box in raw_boxes
            if _point_in_box(float(port1.x), float(port1.y), box, 1e-6)
            or _point_in_box(float(port2.x), float(port2.y), box, 1e-6)
        ]
        check_boxes = [box for box in raw_boxes if box not in endpoint_boxes]
    else:
        endpoint_boxes = []
        check_boxes = raw_boxes

    def collect_valid(
        clearance: float,
    ) -> list[tuple[int, float, int, list[np.ndarray]]]:
        grid, x, y = _generate_grid(
            component, resolution, avoid_layers, clearance, bounds=bounds
        )
        blocked_grid = grid == 1
        cx = x + resolution / 2.0
        cy = y + resolution / 2.0

        def to_node(pt: tuple[float, float]) -> tuple[int, int]:
            return (
                int(np.abs(cx - pt[0]).argmin()),
                int(np.abs(cy - pt[1]).argmin()),
            )

        # Exclude obstacle boxes that already contain a port center only if
        # needed, otherwise check every obstacle strictly.
        active_boxes = [
            box
            for box in check_boxes
            if not (
                _point_in_box(float(port1.x), float(port1.y), box, clearance - 1e-6)
                or _point_in_box(float(port2.x), float(port2.y), box, clearance - 1e-6)
            )
        ]

        spines: list[list[np.ndarray]] = []
        # Include the direct Manhattan spine when unobstructed.
        try:
            direct = _clean_points(route_manhattan(port1, port2, effective_radius))
            if _is_valid_port_spine(direct, port1, port2) and _spine_avoids_obstacles(
                direct,
                active_boxes,
                clearance,
                effective_radius,
                strict_interior_boxes=endpoint_boxes,
            ):
                spines.append(direct)
        except Exception:
            pass

        seen_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for start in start_points:
            try:
                s_open = nearest_open_node(to_node(start), blocked_grid)
            except Exception:
                continue
            for end in end_points:
                try:
                    e_open = nearest_open_node(to_node(end), blocked_grid)
                except Exception:
                    continue
                if (s_open, e_open) in seen_pairs:
                    continue
                seen_pairs.add((s_open, e_open))
                try:
                    waypoints = route_astar_waypoints(
                        port1=port1,
                        port2=port2,
                        resolution=resolution,
                        blocked_grid=blocked_grid,
                        x=x,
                        y=y,
                        start_node=s_open,
                        end_node=e_open,
                    )
                    spine = _connect_waypoints_to_ports(
                        waypoints, port1, port2, effective_radius
                    )
                except Exception:
                    continue
                if not _is_valid_port_spine(spine, port1, port2):
                    continue
                if not _spine_avoids_obstacles(
                    spine,
                    active_boxes,
                    clearance,
                    effective_radius,
                    strict_interior_boxes=endpoint_boxes,
                ):
                    continue
                spines.append(spine)

        valid_routes: list[tuple[int, float, int, list[np.ndarray]]] = []
        for spine in sorted(
            spines, key=lambda s: (count_bends(s), _spine_length(s), len(s))
        ):
            try:
                route = route_single(
                    type(component)(),
                    port1,
                    port2,
                    cross_section=profile,
                    bend=bend,
                    radius=radius,
                    waypoints=spine,
                    auto_taper=False,
                )
            except Exception:
                continue
            valid_routes.append(
                (get_route_bend_count(route), _spine_length(spine), len(spine), spine)
            )
        return valid_routes

    # Prefer full edge-to-edge clearance (distance + half_width); fall back to
    # centerline clearance (distance) if a narrow corridor requires it.
    valid = collect_valid(distance + half_width)
    if not valid and half_width > 0.0:
        valid = collect_valid(distance)
    if not valid:
        raise RuntimeError("All A* routing attempts failed.")
    _, _, _, optimized = min(valid, key=lambda item: (item[0], item[1], item[2]))
    return route_single(
        component,
        port1,
        port2,
        cross_section=profile,
        bend=bend,
        radius=radius,
        waypoints=optimized,
        auto_taper=False,
    )


@mirrors("gdsfactory.routing.route_astar.nearest_open_node")
def nearest_open_node(
    node: tuple[int, int], blocked: NDArray[np.bool_]
) -> tuple[int, int]:
    """The closest unblocked grid node (local BFS), as gdsfactory9's.

    Args:
        node: Node.
        blocked: Blocked.

    Returns:
        Result of type `tuple[int, int]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.routing.route_astar import nearest_open_node

        grid = np.zeros((5, 5), dtype=bool)
        grid[2, 2] = True
        nearest_open_node((2, 2), grid)
        ```
    """
    from collections import deque

    shape_x, shape_y = blocked.shape
    i = min(max(node[0], 0), shape_x - 1)
    j = min(max(node[1], 0), shape_y - 1)
    if not blocked[i, j]:
        return i, j

    queue = deque([(i, j)])
    seen = {(i, j)}
    while queue:
        ci, cj = queue.popleft()
        for ni, nj in ((ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)):
            if ni < 0 or nj < 0 or ni >= shape_x or nj >= shape_y or (ni, nj) in seen:
                continue
            if not blocked[ni, nj]:
                return ni, nj
            seen.add((ni, nj))
            queue.append((ni, nj))
    raise RuntimeError("No open grid node found")


@mirrors(
    "gdsfactory.routing.route_astar.path_from_nodes",
    removed={
        "G": "gdsfactory10 does not depend on networkx \u2014 it takes the blocked grid alone"
    },
)
def path_from_nodes(
    blocked_grid: NDArray[np.bool_] | None,
    start_node: tuple[int, int],
    end_node: tuple[int, int],
) -> list[tuple[int, int]]:
    """The grid path between two nodes of a blocked grid, as gdsfactory9's.

    Re-modeled: gdsfactory9 also accepts a networkx graph `G`; gdsfactory10 does not
    depend on networkx and takes the blocked grid alone.

    Args:
        blocked_grid: Blocked grid.
        start_node: Start node.
        end_node: End node.

    gdsfactory9 Args:
        G: [removed] gdsfactory10 does not depend on networkx — it takes the blocked grid alone.

    Returns:
        Result of type `list[tuple[int, int]]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.routing.route_astar import path_from_nodes

        grid = np.zeros((4, 4), dtype=bool)
        len(path_from_nodes(grid, (0, 0), (3, 3)))
        ```
    """
    return astar_grid(blocked_grid, start_node, end_node)


@mirrors("gdsfactory.routing.route_astar.simplify_path")
def simplify_path(waypoints: Coordinates, tolerance: float) -> list[Coordinate]:
    """Douglas-Peucker-simplified waypoints, as gdsfactory9's.

    Re-modeled onto gdsfactory10's Rust `simplify` (gdsfactory9 uses shapely).

    Args:
        waypoints: List of waypoints as coordinate pairs (x, y).
        tolerance: Simplification tolerance.

    Returns:
        List of simplified waypoints.

    Example:
        ```gdsf
        from gdsfactory.routing.route_astar import simplify_path

        simplify_path([(0, 0), (5, 0.01), (10, 0), (10, 10)], tolerance=0.1)
        ```
    """
    import gdsfactory as gf

    points = np.asarray(waypoints, dtype=np.float64)
    return [tuple(point) for point in gf.simplify(points, tolerance)]
