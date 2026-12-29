"""Plan ordered port pairs without placing geometry.

Every planner works standalone with explicit geometric arguments (such as
``bend``, ``separation``, ``width`` or ``radius``) and also accepts an
optional ``properties=mat.properties`` mapping as defaults; explicit
arguments always take precedence.

Every planner returns one ``Spine`` or ``ErrorSpine`` per input pair. Only
``sort_ports`` re-pairs banks. Lengths are in µm. Infeasibility is local to
a connection; invalid settings and unexpected exceptions still raise.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from gdsfactory import _gdsf
from gdsfactory._gdsf import Port
from gdsfactory._materializers import Spine
from gdsfactory._planning import (
    ErrorSpine,
    NoRoute,
    length,
    pairs_list,
    resolve_bend,
    resolve_bend_handed,
    resolve_sbend_max_offset,
)
from gdsfactory._routes import route_spine
from gdsfactory.routing import _astar, _dubins, _manhattan, _shapes
from gdsfactory.routing._bundle import bundle, sort_ports
from gdsfactory.routing._loopback import route_loopback

__all__ = [
    "C",
    "J",
    "L",
    "U",
    "V",
    "Z",
    "astar",
    "bundle",
    "dubins",
    "loopback",
    "manhattan",
    "manhattan_shape",
    "sort_ports",
    "spine",
    "straight",
]

type _Pairs = Sequence[tuple[Port, Port]]
type _Properties = Mapping[str, object] | None
type _Results = list[Spine | ErrorSpine]


def _batch(
    pairs: _Pairs,
    properties: _Properties,
    search: Callable[[Port, Port], npt.ArrayLike],
) -> _Results:
    if properties is not None and not isinstance(properties, Mapping):
        raise TypeError("properties must be a mapping, e.g. mat.properties")
    results: _Results = []
    for a, b in pairs_list(pairs):
        try:
            points = search(a, b)
        except NoRoute as error:
            results.append(ErrorSpine(a, b, str(error)))
        else:
            results.append(Spine(np.asarray(points, dtype=float), a, b))
    return results


def manhattan(
    pairs: _Pairs,
    *,
    bend: object = None,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    invert: bool = False,
    sbend_max_offset: float | None = None,
    properties: _Properties = None,
) -> _Results:
    """Plan independently, reserving the entry and exit arms at each turn.

    ``bend`` is a 90° corner allowance in µm: a scalar ``r``, an ordered
    ``(entry, exit)`` pair, or handed ``((l_in, l_out), (r_in, r_out))`` /
    ``{"left": ..., "right": ...}``. When omitted, falls back to
    ``properties["bend"]`` (or ``0``). ``start_straight`` and ``end_straight``
    reserve additional clear leads. ``invert`` searches backwards while
    returning paths in input direction. ``sbend_max_offset`` (or
    ``properties["sbend"]``) permits a centered tight Z-step for opposing
    parallel ports when the lateral offset is smaller than that threshold.
    """
    left_arms, right_arms = resolve_bend_handed(bend, properties)
    start = length(start_straight, "start_straight", allow_zero=True)
    end = length(end_straight, "end_straight", allow_zero=True)
    sbend = resolve_sbend_max_offset(sbend_max_offset, properties)

    def search(a: Port, b: Port) -> list[tuple[float, float]]:
        if left_arms == right_arms:
            return _manhattan.plan_points(a, b, left_arms, start, end, invert, sbend)
        return _manhattan.plan_handed(
            a, b, left_arms, right_arms, start, end, invert, sbend
        )

    return _batch(pairs, properties, search)


def astar(
    pairs: _Pairs,
    *,
    blocked_grid: npt.NDArray[np.bool_],
    bend: object = None,
    resolution: float = 1.0,
    x: npt.NDArray[np.float64] | None = None,
    y: npt.NDArray[np.float64] | None = None,
    start_node: tuple[int, int] | None = None,
    end_node: tuple[int, int] | None = None,
    properties: _Properties = None,
) -> _Results:
    """Search a shared occupancy grid independently for each pair.

    ``blocked_grid[i, j]`` forbids a centerline through that cell; inflate
    obstacles for the desired clearance before calling. ``bend`` reserves
    corner leg space in µm (falling back to ``properties["bend"]``). ``x``
    and ``y`` are cell lower edges, starting at zero by default. Supply
    explicit grid nodes for a single pair or let the port positions select them.
    """
    arms = resolve_bend(bend, properties)
    step = length(resolution, "resolution")
    if (
        blocked_grid.ndim != 2
        or blocked_grid.dtype != np.bool_
        or not blocked_grid.size
    ):
        raise ValueError("blocked_grid must be a nonempty 2D boolean grid")

    def axis(values: np.ndarray | None, size: int) -> np.ndarray:
        if values is None:
            return np.arange(size) * step
        if (
            values.shape != (size,)
            or not np.isfinite(values).all()
            or not np.allclose(np.diff(values), step)
        ):
            raise ValueError("grid axes must match blocked_grid and resolution")
        return values

    xs, ys = (axis(v, n) for v, n in zip((x, y), blocked_grid.shape, strict=True))
    for node in (start_node, end_node):
        if node is not None and (
            len(pairs) != 1
            or len(node) != 2
            or not all(
                isinstance(i, (int, np.integer)) and 0 <= i < n
                for i, n in zip(node, blocked_grid.shape, strict=True)
            )
        ):
            raise ValueError(
                "explicit grid nodes must be in bounds and require a single pair"
            )

    def locate(port: Port, lead: float) -> tuple[int, int]:
        dx, dy = _astar._port_direction(port)
        return (
            int(np.argmin(abs(xs + step / 2 - (port.x + dx * lead)))),
            int(np.argmin(abs(ys + step / 2 - (port.y + dy * lead)))),
        )

    def cells(axis: np.ndarray, low: float, high: float) -> slice:
        left = max(0, axis.searchsorted(low, side="right") - 1)
        return slice(left, axis.searchsorted(high, side="right"))

    def search(a: Port, b: Port) -> np.ndarray:
        _manhattan.check_ports(a, b)
        waypoints = _astar.route_astar_waypoints(
            port1=a,
            port2=b,
            resolution=step,
            blocked_grid=blocked_grid,
            x=xs,
            y=ys,
            start_node=start_node or locate(a, arms[0]),
            end_node=end_node or locate(b, arms[1]),
        )
        points = np.asarray(
            _astar._connect_waypoints_to_ports(waypoints, a, b, max(arms))
        )
        _manhattan.validate_points(a, b, points, arms)
        # Axis alignment and the two lead connections can move the original
        # grid path. Never silently return a shortcut through a blocked cell.
        for p, q in zip(points, points[1:]):
            lo, hi = np.minimum(p, q), np.maximum(p, q)
            if blocked_grid[cells(xs, lo[0], hi[0]), cells(ys, lo[1], hi[1])].any():
                raise NoRoute("A* port connection intersects a blocked cell")
        return points

    return _batch(pairs, properties, search)


def spine(
    pairs: _Pairs,
    *,
    waypoints: npt.ArrayLike = (),
    free: bool | None = None,
    from_direction: str | None = None,
    to_direction: str | None = None,
    properties: _Properties = None,
) -> _Results:
    """Join ports through authored waypoints. No automatic bend allowances."""
    return _batch(
        pairs,
        properties,
        lambda a, b: route_spine(
            a,
            b,
            waypoints,
            free=free,
            from_direction=from_direction,
            to_direction=to_direction,
        ),
    )


def loopback(
    pairs: _Pairs,
    *,
    bend: object = None,
    bend180_radius: float | None = None,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    d_loop: float = 200.0,
    inside: bool = False,
    properties: _Properties = None,
) -> _Results:
    """Join parallel ports using a loop of depth ``d_loop``."""
    arms = resolve_bend(bend, properties)
    start = length(start_straight, "start_straight", allow_zero=True)
    end = length(end_straight, "end_straight", allow_zero=True)
    depth = length(d_loop, "d_loop", allow_zero=True)
    turn = None if bend180_radius is None else length(bend180_radius, "bend180_radius")

    def search(a: Port, b: Port) -> np.ndarray:
        _manhattan.check_ports(a, b)
        if a.orientation != b.orientation:
            raise NoRoute("Loopback ports must point in the same direction")
        # Even a sharp return needs distinct vertices to establish the heading.
        reserve = max(_gdsf.dbu(), *arms)
        points = route_loopback(a, b, reserve, turn, start, end, depth, inside)
        _manhattan.validate_points(a, b, points, arms, start, end)
        return points

    return _batch(pairs, properties, search)


def straight(pairs: _Pairs, *, properties: _Properties = None) -> _Results:
    """Connect facing ports directly."""
    return _batch(pairs, properties, lambda a, b: _shapes.path_straight(a, b).points)


def L(pairs: _Pairs, *, properties: _Properties = None) -> _Results:
    """Join orthogonal ports with one corner."""
    return _batch(pairs, properties, lambda a, b: _shapes.path_L(a, b).points)


def U(
    pairs: _Pairs, *, length1: float = 200, properties: _Properties = None
) -> _Results:
    """Join parallel ports with a U of the specified first leg length."""
    first = length(length1, "length1", allow_zero=True)
    return _batch(pairs, properties, lambda a, b: _shapes.path_U(a, b, first).points)


def J(
    pairs: _Pairs,
    *,
    length1: float = 200,
    length2: float = 200,
    properties: _Properties = None,
) -> _Results:
    """Join orthogonal ports with a J and two specified leads."""
    first = length(length1, "length1", allow_zero=True)
    last = length(length2, "length2", allow_zero=True)
    return _batch(
        pairs, properties, lambda a, b: _shapes.path_J(a, b, first, last).points
    )


def C(
    pairs: _Pairs,
    *,
    length1: float = 100,
    left1: float = 100,
    length2: float = 100,
    properties: _Properties = None,
) -> _Results:
    """Join parallel ports with a C; ``left1`` is the signed side step."""
    first = length(length1, "length1", allow_zero=True)
    last = length(length2, "length2", allow_zero=True)
    if not np.isfinite(left1):
        raise ValueError("left1 must be finite")
    return _batch(
        pairs, properties, lambda a, b: _shapes.path_C(a, b, first, left1, last).points
    )


def Z(
    pairs: _Pairs,
    *,
    length1: float = 100,
    length2: float = 100,
    properties: _Properties = None,
) -> _Results:
    """Connect two specified leads with a diagonal or orthogonal leg."""
    first = length(length1, "length1", allow_zero=True)
    last = length(length2, "length2", allow_zero=True)
    return _batch(
        pairs, properties, lambda a, b: _shapes.path_Z(a, b, first, last).points
    )


def V(pairs: _Pairs, *, properties: _Properties = None) -> _Results:
    """Intersect the port rays at a single vertex."""
    return _batch(pairs, properties, lambda a, b: _shapes.path_V(a, b).points)


def manhattan_shape(
    pairs: _Pairs, *, bend: object = None, properties: _Properties = None
) -> _Results:
    """Choose a sharp shape with a conservative equal-arm reserve."""
    reserve = max(resolve_bend(bend, properties))
    return _batch(
        pairs, properties, lambda a, b: _shapes.path_manhattan(a, b, reserve).points
    )


def dubins(
    pairs: _Pairs, *, radius: float | None = None, properties: _Properties = None
) -> _Results:
    """Return tangent-line corners of circular Dubins paths.

    Give the solver an explicit ``radius`` or declare a circular ``bend_model``.
    A quarter-turn footprint alone says nothing about physical curvature.
    """
    if radius is None:
        model = (
            properties.get("bend_model") if isinstance(properties, Mapping) else None
        )
        if (
            not isinstance(model, Mapping)
            or model.get("type") != "circular"
            or not isinstance(model.get("radius"), (int, float))
        ):
            raise ValueError(
                "Dubins requires radius or a circular bend_model with a radius"
            )
        radius = model["radius"]
    r = length(radius, "radius")

    def search(a: Port, b: Port) -> np.ndarray:
        start = _dubins._dubins_pose(a, inward=False)
        end = _dubins._dubins_pose(b, inward=True)
        segments = _dubins.dubins_path(start, end, r)
        return _dubins._dubins_spine_points(start, end, segments)

    return _batch(pairs, properties, search)
