"""Manhattan A* grid search and port connections, without placement."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._planning import NoRoute

from ._manhattan import route_manhattan

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from gdsfactory.typings import Coordinate, Coordinates, Port


class _NoOpenNode(NoRoute):
    """The whole grid is blocked (a distinct error in the legacy API)."""


def astar_grid(
    blocked: NDArray[np.bool_],
    start_node: tuple[int, int],
    end_node: tuple[int, int],
) -> list[tuple[int, int]]:
    """Find a shortest Manhattan grid path, breaking ties by turn count."""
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

    raise NoRoute(f"No path between {start_node} and {end_node}.")


def count_bends(waypoints: Sequence[Coordinate]) -> int:
    """Count direction changes, skipping zero-length legs."""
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


def _clean_points(
    points: Sequence[Sequence[float] | np.ndarray],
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

    `route_astar_waypoints` produces interior A* grid points. Joining
    `port1` to `waypoints[0]` and `waypoints[-1]` to `port2` guarantees the
    route starts and ends on the ports along their orientations.
    """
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


def route_astar_waypoints(
    *,
    port1: Port,
    port2: Port,
    resolution: float,
    blocked_grid: NDArray[np.bool_],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    start_node: tuple[int, int],
    end_node: tuple[int, int],
) -> list[NDArray[np.float64]]:
    """Search the grid and align the interior waypoints to the port axes."""
    path = astar_grid(blocked_grid, start_node, end_node)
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


def nearest_open_node(
    node: tuple[int, int], blocked: NDArray[np.bool_]
) -> tuple[int, int]:
    """Find the nearest open grid node by breadth-first search."""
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
    raise _NoOpenNode("No open grid node found")


def simplify_path(waypoints: Coordinates, tolerance: float) -> list[Coordinate]:
    """Simplify grid waypoints with Douglas-Peucker."""
    points = np.asarray(waypoints, dtype=np.float64)
    return [tuple(point) for point in _gdsf.simplify(points, tolerance)]
