"""Legacy · gdsfactory9 A* grid adapters and obstacle-aware placement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, cast

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import (
    MirrorAdded,
    MirrorRemoved,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory.routing.obstacles import obstacle_boxes, routing_grid

from . import _astar
from ._astar import (
    _clean_points,
    _connect_waypoints_to_ports,
    _is_valid_port_spine,
    _port_direction,
    _spine_avoids_obstacles,
    _spine_length,
)
from ._astar import _segment_hits_box as _segment_hits_box
from ._manhattan import route_manhattan

if TYPE_CHECKING:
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
    """Legacy · gdsfactory9. A shortest Manhattan grid path.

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
    try:
        return _astar.astar_grid(blocked, start_node, end_node)
    except _astar._NoOpenNode as error:
        raise RuntimeError(str(error)) from error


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
    """Legacy · gdsfactory9. The number of direction changes along a polyline.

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
    return _astar.count_bends(waypoints)


def _parse_bbox_to_array(bbox: tuple[Coordinate, Coordinate]) -> NDArray[np.float64]:
    """A bbox `((x0, y0), (x1, y1))` as `[[x0, y0], [x1, y1]]`."""
    (x0, y0), (x1, y1) = bbox
    return np.array([[x0, y0], [x1, y1]], dtype=np.float64)


@mirrors("gdsfactory.routing.route_astar.get_route_bend_count")
def get_route_bend_count(route: Route | Sequence[Coordinate]) -> int:
    """Legacy · gdsfactory9. The number of 90° bends in a route.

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
    """Legacy · gdsfactory9. The waypoints of an A* route.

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
    # The mirrored signature has optional defaults, but the grid search
    # needs all five inputs. Forward them unchanged, including invalid calls.
    try:
        return _astar.route_astar_waypoints(
            port1=port1,
            port2=port2,
            resolution=resolution,
            blocked_grid=cast("NDArray[np.bool_]", blocked_grid),
            x=cast("NDArray[np.float64]", x),
            y=cast("NDArray[np.float64]", y),
            start_node=cast(tuple[int, int], start_node),
            end_node=cast(tuple[int, int], end_node),
        )
    except _astar._NoOpenNode as error:
        raise RuntimeError(str(error)) from error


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
    """Legacy · gdsfactory9. A single A* route between two ports.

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
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Route`.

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
    """Legacy · gdsfactory9. An A* router that picks the fewest-bend route.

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
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's Route] Result of type `Route`.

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

    raw_boxes = obstacle_boxes(component, avoid_layers)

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
        grid, x, y = routing_grid(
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
    """Legacy · gdsfactory9. The closest unblocked grid node (local BFS).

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
    try:
        return _astar.nearest_open_node(node, blocked)
    except _astar._NoOpenNode as error:
        raise RuntimeError(str(error)) from error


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
    """Legacy · gdsfactory9. The grid path between two nodes of a blocked grid.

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
    return astar_grid(cast("NDArray[np.bool_]", blocked_grid), start_node, end_node)


@mirrors("gdsfactory.routing.route_astar.simplify_path")
def simplify_path(waypoints: Coordinates, tolerance: float) -> list[Coordinate]:
    """Legacy · gdsfactory9. Douglas-Peucker-simplified waypoints.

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
    return _astar.simplify_path(waypoints, tolerance)
