"""`gf.routing.plan`: planners that return `gf.Spine` objects.

A planner chooses a polyline between two ports (or endpoints); a materializer
turns a `Spine` into geometry. These functions wrap the gdsfactory9-style
planners with that interface: every one returns a `Spine` (or, for a bundle,
a list of them) ready for `gf.route`, so callers do not have to know whether
the legacy helper returns points, a `Path`, or waypoints.

The legacy helpers stay public and unchanged. Later the wrapping can be
inverted: the implementation lives here and the legacy names delegate to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from gdsfactory._materializers import Spine
from gdsfactory._routes import route_spine

from ._dubins import _dubins_pose, _dubins_spine_points
from .route_astar import _connect_waypoints_to_ports, route_astar_waypoints
from .route_dubins import dubins_path
from .route_loopback import route_loopback
from .route_manhattan import route_manhattan
from .route_sharp import (
    path_C,
    path_J,
    path_L,
    path_manhattan,
    path_straight,
    path_U,
    path_V,
    path_Z,
)
from .route_single import _spine_between

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._routes import _Anchor


__all__ = [
    "plan_C",
    "plan_dubins",
    "plan_J",
    "plan_L",
    "plan_U",
    "plan_V",
    "plan_Z",
    "plan_astar",
    "plan_bundle",
    "plan_loopback",
    "plan_manhattan",
    "plan_manhattan_shape",
    "plan_spine",
    "plan_straight",
]


def plan_spine(
    from_: _Anchor,
    to: _Anchor,
    waypoints: npt.ArrayLike = (),
    *,
    free: bool | None = None,
    from_direction: str | None = None,
    to_direction: str | None = None,
) -> Spine:
    """Plan the shared Manhattan spine between two endpoints.

    Wraps `gf.route_spine`; `waypoints` are interior points and `free` keeps a
    literal polyline instead of repairing endpoint legs.
    """
    points = route_spine(
        from_,
        to,
        waypoints,
        free=free,
        from_direction=from_direction,
        to_direction=to_direction,
    )
    return _spine_between(from_, to, points)


def plan_manhattan(
    port1: gf.Port | tuple[float, float, float],
    port2: gf.Port | tuple[float, float, float],
    radius: float,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    invert: bool = False,
) -> Spine:
    """Plan kfactory's Manhattan backbone, wrapping `gf.routing.route_manhattan`."""
    points = route_manhattan(
        port1,
        port2,
        radius,
        start_straight=start_straight,
        end_straight=end_straight,
        invert=invert,
    )
    return _spine_between(port1, port2, np.asarray(points, dtype=np.float64))


def plan_loopback(
    port1: gf.Port,
    port2: gf.Port,
    radius: float,
    bend180_radius: float | None = None,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    d_loop: float = 200.0,
    inside: bool = False,
) -> Spine:
    """Plan a loopback between two parallel ports, wrapping `route_loopback`."""
    points = route_loopback(
        port1,
        port2,
        radius,
        bend180_radius=bend180_radius,
        start_straight=start_straight,
        end_straight=end_straight,
        d_loop=d_loop,
        inside=inside,
    )
    return _spine_between(port1, port2, np.asarray(points, dtype=np.float64))


def plan_straight(port1: gf.Port, port2: gf.Port) -> Spine:
    """Plan a straight spine, wrapping `path_straight`."""
    return _spine_between(port1, port2, path_straight(port1, port2).points)


def plan_L(port1: gf.Port, port2: gf.Port) -> Spine:
    """Plan an L-shaped spine, wrapping `path_L`."""
    return _spine_between(port1, port2, path_L(port1, port2).points)


def plan_U(port1: gf.Port, port2: gf.Port, length1: float = 200) -> Spine:
    """Plan a U-shaped spine, wrapping `path_U`."""
    return _spine_between(port1, port2, path_U(port1, port2, length1=length1).points)


def plan_J(
    port1: gf.Port,
    port2: gf.Port,
    length1: float = 200,
    length2: float = 200,
) -> Spine:
    """Plan a J-shaped spine, wrapping `path_J`."""
    return _spine_between(
        port1, port2, path_J(port1, port2, length1=length1, length2=length2).points
    )


def plan_C(
    port1: gf.Port,
    port2: gf.Port,
    length1: float = 100,
    left1: float = 100,
    length2: float = 100,
) -> Spine:
    """Plan a C-shaped spine, wrapping `path_C`."""
    return _spine_between(
        port1,
        port2,
        path_C(port1, port2, length1=length1, left1=left1, length2=length2).points,
    )


def plan_Z(
    port1: gf.Port,
    port2: gf.Port,
    length1: float = 100,
    length2: float = 100,
) -> Spine:
    """Plan a Z-shaped spine, wrapping `path_Z`."""
    return _spine_between(
        port1, port2, path_Z(port1, port2, length1=length1, length2=length2).points
    )


def plan_V(port1: gf.Port, port2: gf.Port) -> Spine:
    """Plan a V-shaped spine, wrapping `path_V`."""
    return _spine_between(port1, port2, path_V(port1, port2).points)


def plan_manhattan_shape(port1: gf.Port, port2: gf.Port, radius: float) -> Spine:
    """Plan the sharp Manhattan shape, wrapping `path_manhattan`."""
    return _spine_between(port1, port2, path_manhattan(port1, port2, radius).points)


def plan_astar(
    *,
    port1: gf.Port,
    port2: gf.Port,
    resolution: float = 1.0,
    blocked_grid: npt.NDArray[np.bool_] | None = None,
    x: npt.NDArray[np.float64] | None = None,
    y: npt.NDArray[np.float64] | None = None,
    start_node: tuple[int, int] | None = None,
    end_node: tuple[int, int] | None = None,
    radius: float | None = None,
) -> Spine:
    """Plan an A* spine between two ports, wrapping `route_astar_waypoints`.

    The legacy planner returns interior grid waypoints; this connects them to
    the ports as `route_astar_single` does. `radius` is the bend radius used
    for those connection legs; with `None` it comes from the port's profile,
    or 10 µm.
    """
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
    profile = getattr(port1, "cross_section", None)
    effective_radius = (
        radius if radius is not None else (getattr(profile, "radius", None) or 10.0)
    )
    points: Sequence[np.ndarray] = _connect_waypoints_to_ports(
        waypoints, port1, port2, effective_radius
    )
    return _spine_between(port1, port2, np.asarray(points, dtype=np.float64))


def plan_bundle(
    ports1: gf.Port | gt.Ports | list[gt.Pin] | list[gf.Port] | None = None,
    ports2: gf.Port | gt.Ports | list[gt.Pin] | list[gf.Port] | None = None,
    *,
    bend: gt.ComponentSpec | None = None,
    straight: gt.ComponentSpec | None = None,
    cross_section: gt.CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Sequence[gt.BoundingBox] | None = (),
    sort_ports: bool = False,
    waypoints: gt.Coordinates | Sequence[gt.Coordinate] | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
) -> list[Spine]:
    """Plan a bundle of port pairs, wrapping `route_bundle`'s planner.

    Returns one `Spine` per route, in the order `route_bundle` pairs them
    (after `sort_ports` and pin resolution). No geometry is placed.
    """
    from .route_bundle import _plan_bundle

    if ports1 is None:
        raise TypeError(
            "plan_bundle() missing 1 required positional argument: 'ports1'"
        )
    return _plan_bundle(
        ports1,
        ports2,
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
    ).bundle


def plan_dubins(
    start: gf.Port | tuple[float, float, float],
    end: gf.Port | tuple[float, float, float],
    cross_section: gt.CrossSectionSpec | None = None,
    radius: float | None = None,
) -> Spine:
    """Plan a Dubins spine between two poses or ports, wrapping `dubins_path`.

    `start`/`end` are legacy `(x, y, angle)` tuples, where the angle is the
    travel heading, or ports (the end port's outward angle is turned to the
    arriving heading). Arcs become corners whose tangent lines meet, so an
    all-angle bend materializer (e.g. `place_bends` with `bend_circular` at
    the same radius) draws the Dubins path. With `radius=None` the legacy
    default of 10 µm is used.
    """
    start_pose = _dubins_pose(start, inward=False)
    end_pose = _dubins_pose(end, inward=True)
    if cross_section is None:
        cross_section = (
            getattr(start, "cross_section", None)
            or getattr(end, "cross_section", None)
            or "strip"
        )
    segments = dubins_path(start_pose, end_pose, cross_section, radius=radius)
    points = _dubins_spine_points(start_pose, end_pose, segments)
    return _spine_between(start, end, points, cross_section)
