"""gdsfactory10's mirror of gdsfactory9's ``functions.py``."""

from __future__ import annotations

import typing
import warnings
from collections.abc import Sequence
from functools import partial
from itertools import pairwise
from math import pi, ulp
from typing import TYPE_CHECKING, Annotated

import numpy as np

from gdsfactory._migration import MirrorRemoved, MirrorTypeDivergence, mirrors
from gdsfactory._removed import module_getattr, removed

if TYPE_CHECKING:
    from typing import Literal, Sequence

    from numpy.typing import NDArray

    from gdsfactory._component import PolygonContours
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import LayerSpec, LayerSpecs


__all__ = [
    "DEG2RAD",
    "GetPolygonsResult",
    "RAD2DEG",
    "angles_deg",
    "angles_rad",
    "area",
    "centered_diff",
    "centered_diff2",
    "curvature",
    "extract",
    "extrude_path",
    "get_layers",
    "get_point_inside",
    "get_polygons",
    "get_polygons_points",
    "mirror",
    "move_port",
    "move_port_to_zero",
    "move_to_center",
    "path_length",
    "radius_of_curvature",
    "remove_shapes_near_exclusion",
    "rotate",
    "rotate180",
    "rotate270",
    "rotate90",
    "sign_shape",
    "snap_angle",
    "trim",
]


DEG2RAD = pi / 180.0


# A component's polygons per layer, as gdsfactory's `GetPolygonsResult`.
# gdsfactory keys by a layer spec and holds kfactory `kdb.Polygon`s; gdsfactory10 keys
# by a `(layer, datatype)` pair and holds point arrays.
GetPolygonsResult = dict[int | str | tuple[int, int], list[np.ndarray]]


RAD2DEG = 180.0 / pi


@mirrors("gdsfactory.functions.angles_deg")
def angles_deg(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """The angles (degrees) between each point and the next, as gdsfactory9's.

    Args:
        pts: Pts.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import angles_deg

        angles_deg(np.array([(0, 0), (1, 0), (1, 1)], dtype=float)).round(1).tolist()
        ```
    """
    return angles_rad(pts) * RAD2DEG


@mirrors("gdsfactory.functions.angles_rad")
def angles_rad(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """The angles (radians) between each point and the next, as gdsfactory9's.

    Args:
        pts: Pts.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import angles_rad

        angles_rad(np.array([(0, 0), (1, 0), (1, 1)], dtype=float)).round(3).tolist()
        ```
    """
    rolled = np.roll(pts, -1, 0)
    return np.array(np.arctan2(rolled[:, 1] - pts[:, 1], rolled[:, 0] - pts[:, 0]))


@mirrors("gdsfactory.functions.area")
def area(pts: NDArray[np.float64]) -> float:
    """The area of a polygon from its points, as `gf.functions.area`.

    Args:
        pts: Pts.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        from gdsfactory.functions import area

        area([(0, 0), (4, 0), (4, 3), (0, 3)])
        ```
    """
    pts = np.asarray(pts, dtype=np.float64)
    rolled = np.roll(pts, 1, axis=0)
    dx = rolled[:, 0] - pts[:, 0]
    y = rolled[:, 1] + pts[:, 1]
    return float(np.sum(dx * y) / 2)


@mirrors("gdsfactory.functions.centered_diff")
def centered_diff(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """A centered first difference over axis 0, as gdsfactory9's.

    Args:
        a: A.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        from gdsfactory.functions import centered_diff

        centered_diff([0.0, 1.0, 4.0, 9.0]).tolist()
        ```
    """
    d = (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / 2
    return np.array(d)[1:-1]


@mirrors("gdsfactory.functions.centered_diff2")
def centered_diff2(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """A centered second difference over axis 0, as gdsfactory9's.

    Args:
        a: A.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        from gdsfactory.functions import centered_diff2

        centered_diff2([0.0, 1.0, 4.0, 9.0]).tolist()
        ```
    """
    d = (np.roll(a, -1, axis=0) - a) - (a - np.roll(a, 1, axis=0))
    return np.array(d[1:-1])


@mirrors("gdsfactory.functions.curvature")
def curvature(
    points: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The curvature at each interior point, as `gf.functions.curvature`.

    `points` is `(n, 2)` and `t` the tangent size `n`; the first and last point
    are excluded.

    Args:
        points: Sequence of (x, y) coordinates in um.
        t: T.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import curvature

        t = np.linspace(0, np.pi / 2, 20)
        pts = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
        round(float(np.mean(curvature(pts, t))), 3)
        ```
    """
    dt = centered_diff(t)
    dp = centered_diff(points)
    dp2 = centered_diff2(points)

    dx = dp[:, 0] / dt
    dy = dp[:, 1] / dt
    dx2 = dp2[:, 0] / dt**2
    dy2 = dp2[:, 1] / dt**2

    return (dx * dy2 - dx2 * dy) / (dx**2 + dy**2) ** (3 / 2)


@mirrors("gdsfactory.functions.extract")
def extract(
    component: Component,
    layers: LayerSpecs,
    recursive: bool = True,
) -> Component:
    """Extract a list of layers into a new component, as gdsfactory9's.

    Re-modeled: `layers` are `(layer, datatype)` pairs (no PDK), and gdsfactory10
    reads a component's own boundaries (`recursive` is not honored).

    Args:
        component: to extract the layers from.
        layers: list of layers to extract.
        recursive: if True, extracts the shapes recursively.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import extract

        c = gf.components.straight(length=10)
        extract(c, layers=[(1, 0)]).plot()
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    c = type(component)()
    layer_tuples = [get_layer_tuple(layer) for layer in layers]
    # A referenced child's geometry counts (the read flattens).
    flat = component.copy_anonymous()
    flat.flatten()
    component_layers = [
        layer for layer in flat.layer_pairs() if flat.polygon_contours(layer)
    ]
    for layer_tuple in layer_tuples:
        if layer_tuple not in component_layers:
            warnings.warn(
                f"Layer {layer_tuple} not found in component {component.name!r} "
                f"layers. {component_layers}",
                stacklevel=3,
            )
    for layer_tuple in component_layers:
        if layer_tuple in layer_tuples:
            c._copy_polygons_from(flat, layer_tuple, layer_tuple)
    return c


@mirrors("gdsfactory.functions.extrude_path")
def extrude_path(
    points: NDArray[np.float64],
    width: float,
    with_manhattan_facing_angles: bool = True,
    spike_length: np.float64 | int | float = 0,
    start_angle: int | None = None,
    end_angle: int | None = None,
    grid: float | None = None,
) -> NDArray[np.float64]:
    """Extrude a path of `width` along `points`, as gdsfactory9's.

    Re-modeled: the default grid is the 1 nm store grid (gdsfactory9 reads the
    layout's dbu).

    Args:
        points: numpy 2D array of shape (N, 2).
        width: of the path to extrude.
        with_manhattan_facing_angles: snaps to manhattan angles.
        spike_length: in um.
        start_angle: in degrees.
        end_angle: in degrees.
        grid: in um.

    Returns:
        numpy 2D array of shape (2*N, 2).

    Example:
        ```gdsf
        from gdsfactory.functions import extrude_path

        extrude_path([(0, 0), (10, 0)], width=0.5).shape
        ```
    """
    grid = grid or 0.001

    if isinstance(points, list):
        points = np.stack([(point[0], point[1]) for point in points], axis=0)

    a = angles_deg(points)
    if with_manhattan_facing_angles:
        _start_angle = snap_angle(a[0] + 180)
        _end_angle = snap_angle(a[-2])
    else:
        _start_angle = a[0] + 180
        _end_angle = a[-2]

    start_angle_ = start_angle if start_angle is not None else _start_angle
    end_angle_ = end_angle if end_angle is not None else _end_angle

    a2 = angles_rad(points) * 0.5
    a1 = np.roll(a2, 1)
    a2[-1] = end_angle_ * DEG2RAD - a2[-2]
    a1[0] = start_angle_ * DEG2RAD - a1[1]

    a_plus = a2 + a1
    cos_a_min = np.cos(a2 - a1)
    offsets = np.column_stack(
        (-np.sin(a_plus) / cos_a_min, np.cos(a_plus) / cos_a_min)
    ) * (0.5 * width)

    points_back = np.flipud(points - offsets)
    if spike_length != 0:
        d = spike_length
        a_start = start_angle_ * DEG2RAD
        a_end = end_angle_ * DEG2RAD
        p_start_spike = points[0] + d * np.array([[np.cos(a_start), np.sin(a_start)]])
        p_end_spike = points[-1] + d * np.array([[np.cos(a_end), np.sin(a_end)]])
        pts = np.vstack((p_start_spike, points + offsets, p_end_spike, points_back))
    else:
        pts = np.vstack((points + offsets, points_back))

    return np.array(np.round(pts / grid) * grid)


@mirrors("gdsfactory.functions.get_layers")
def get_layers(component: Component) -> list[tuple[int, int]]:
    """The `(layer, datatype)` pairs a component's own geometry sits on.

    Args:
        component: to get the layers from.

    Returns:
        Result of type `list[tuple[int, int]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import get_layers

        get_layers(gf.components.straight(length=10))
        ```
    """
    return list(component.layers())


@mirrors(
    "gdsfactory.functions.get_point_inside",
    type_divergence={
        "component_or_instance": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def get_point_inside(
    component_or_instance: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    layer: LayerSpec,
) -> NDArray[np.float64]:
    """Return a point strictly inside the geometry on `layer`, including child cells.

    Args:
        component_or_instance: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to find a point inside.
        layer: to find a point inside.

    Returns:
        The mean of the distinct vertices of the largest interior trapezoid,
        in microns. For an instance, coordinates are in the parent cell's frame.
        The point can be off grid. Snapping it may move it onto an edge.

    Raises:
        ValueError: If the layer has no geometry with positive area.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import get_point_inside

        get_point_inside(gf.components.rectangle(size=(10, 4)), layer=(1, 0))
        ```
    """
    from gdsfactory._gdsf import Instance
    from gdsfactory.pdk import get_layer_tuple

    pair = get_layer_tuple(layer)
    source = component_or_instance
    if isinstance(source, Instance):
        source = source.to_component()
    elif source.insts:
        source = source.copy_anonymous()
        source.flatten()

    corners = _largest_trapezoid(source.polygon_contours(pair, exact=True))
    if not corners:
        raise ValueError(f"No geometry found on layer {layer!r}")
    return np.mean(corners, axis=0, dtype=np.float64)


def _largest_trapezoid(
    polygons: Sequence[PolygonContours],
) -> list[tuple[float, float]]:
    """Split each polygon into horizontal bands without rounding crossings to DBU."""
    best: list[tuple[float, float]] = []
    best_area = 0.0
    for polygon in polygons:
        starts: dict[float, list[tuple[float, float, float, float, int]]] = {}
        xs = [x for x, _ in polygon.exterior]
        width = max(xs) - min(xs)
        tolerance = 4 * ulp(max(map(abs, xs)))
        for ring in (polygon.exterior, *polygon.holes):
            for (x0, y0), (x1, y1) in pairwise(ring):
                direction = 1 if y0 < y1 else -1
                if y0 > y1:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                starts.setdefault(y0, []).append((x0, y0, x1, y1, direction))
                starts.setdefault(y1, [])

        active = []
        levels = sorted(starts, reverse=True)
        while len(levels) > 1:
            bottom = levels.pop()
            top = levels[-1]
            active.extend(starts.pop(bottom, []))
            # Delay pruning expired edges until a band can beat the winner.
            if width * (top - bottom) <= best_area:
                continue
            # Horizontal edges expire at the same height they start.
            active = [edge for edge in active if edge[3] > bottom]
            crossings = []
            for x0, y0, x1, y1, direction in active:
                slope = (x1 - x0) / (y1 - y0)
                low = x0 if bottom == y0 else x0 + (bottom - y0) * slope
                high = x1 if top == y1 else x0 + (top - y0) * slope
                crossings.append((low, high, direction))

            # A self-crossing walk can swap edge order inside the band.
            # Split at the intersection before considering either side.
            crossings.sort(key=lambda edge: edge[0] + edge[1])
            for (a, b, _), (c, d, _) in pairwise(crossings):
                if (a < c and b > d) or (a > c and b < d):
                    t = (c - a) / ((c - a) + (b - d))
                    y = bottom + t * (top - bottom)
                    if bottom < y < top:
                        levels.extend((y, bottom))
                        break
            else:
                winding = 0
                for (a, b, direction), (c, d, _) in pairwise(crossings):
                    winding += direction
                    # Owned holes are disjoint and may have either winding.
                    if not winding or (polygon.holes and winding % 2 == 0):
                        continue
                    # Intersecting edges can disagree by a few ulps at the apex.
                    c = a if abs(c - a) <= tolerance else c
                    d = b if abs(d - b) <= tolerance else d
                    area = ((c - a) + (d - b)) * (top - bottom) / 2
                    if area > best_area:
                        best_area = area
                        corners = [(a, bottom), (c, bottom), (d, top), (b, top)]
                        best = list(dict.fromkeys(corners))
    return best


@mirrors(
    "gdsfactory.functions.get_polygons",
    removed={
        "smooth": "gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries",
    },
    type_divergence={
        "component_or_instance": "gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference",
        "return": "gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists)",
    },
)
def get_polygons(
    component_or_instance: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference"
        ),
    ],
    merge: bool = False,
    by: Literal["index", "name", "tuple"] = "index",
    layers: LayerSpecs | None = None,
    smooth: Annotated[
        float | None,
        MirrorRemoved(
            "gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries"
        ),
    ] = None,
) -> Annotated[
    dict[tuple[int, int] | str, list[NDArray[np.float64]]],
    MirrorTypeDivergence(
        "gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists)"
    ),
]:
    """A dict of polygons per layer, as gdsfactory9's `get_polygons`.

    Re-modeled: gdsfactory10 has no klayout `Region`; the value is a list of point
    arrays (the boundary vertices). `by` is honoured for `name`, but `index`
    and `tuple` both key by the `(layer, datatype)` pair (no layer index).

    Args:
        component_or_instance: [type_divergence: gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference] to extract the polygons.
        merge: if True, merges the polygons.
        by: the format of the resulting keys in the dictionary ('index', 'name', 'tuple').
        layers: list of layer specs to extract the polygons from. If None, extracts all layers.
        smooth: [removed: gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries] if True, smooths the polygons.

    Returns:
        [type_divergence: gdsfactory10 returns dict[tuple[int, int] | str, list[NDArray[np.float64]]] instead of gdsfactory9's GetPolygonsResult (kdb.Polygon lists)] Result of type `dict[tuple[int, int] | str, list[NDArray[np.float64]]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import get_polygons

        polys = get_polygons(gf.components.straight(length=10))
        {k: len(v) for k, v in polys.items()}
        ```
    """
    from gdsfactory.pdk import get_layer_name

    if not hasattr(component_or_instance, "polygons"):
        raise TypeError(
            "gdsfactory10's get_polygons reads a Component, not a reference"
        )
    # The Rust reader flattens, so a referenced cell's polygons count too.
    flattened = component_or_instance.get_polygons(
        merge=merge, by="tuple", layers=layers
    )
    return {
        (get_layer_name(layer) if by == "name" else layer): [
            np.asarray(polygon, dtype=np.float64) for polygon in polygons
        ]
        for layer, polygons in flattened.items()
    }


@mirrors(
    "gdsfactory.functions.get_polygons_points",
    type_divergence={
        "component_or_instance": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def get_polygons_points(
    component_or_instance: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    merge: bool = False,
    scale: float | None = None,
    by: Literal["index", "name", "tuple"] = "index",
    layers: LayerSpecs | None = None,
) -> dict[int | str | tuple[int, int], list[NDArray[np.float64]]]:
    """A dict with a list of point arrays per layer, as gdsfactory9's.

    Args:
        component_or_instance: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to extract the polygons.
        merge: if True, merges the polygons.
        scale: if not None, scales the points.
        by: the format of the resulting keys in the dictionary ('index', 'name', 'tuple').
        layers: list of layer specs to extract the polygons from. If None, extracts all layers.

    Returns:
        Result of type `dict[int | str | tuple[int, int], list[NDArray[np.float64]]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import get_polygons_points

        polys = get_polygons_points(gf.components.straight(length=10))
        {k: len(v) for k, v in polys.items()}
        ```
    """
    polygons = get_polygons(
        component_or_instance=component_or_instance, merge=merge, by=by, layers=layers
    )
    scale = scale or 1
    return {
        layer: [scale * points for points in value] for layer, value in polygons.items()
    }


removed(
    "gdsfactory.functions",
    "kdb",
    "gdsfactory10 does not depend on klayout; there is no kdb namespace",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)


@mirrors("gdsfactory.functions.mirror")
def mirror(component: Component, x_mirror: bool = True) -> Component:
    """A mirrored copy of a component, as gdsfactory9's.

    Args:
        component: to rotate.
        x_mirror: if True, mirrors the component along the x-axis. Returns: Rotated component.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import mirror

        mirror(gf.components.bend_euler()).plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component

    c = Component()
    if not isinstance(component, Component):
        component = get_component(component)
    reference = c << component
    if x_mirror:
        reference.mirror_x()
    else:
        reference.mirror_y()
    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c


@mirrors("gdsfactory.functions.move_port")
def move_port(
    component: Component,
    port_name: str,
    dx: float = 0,
    dy: float = 0,
) -> Component:
    """A container with `component` referenced so `port_name` sits at (dx, dy).

    Re-modeled: gdsfactory9 moves the component in place; gdsfactory10's `Component`
    has no `transform`, so it returns a new container instead.

    Args:
        component: to move the port.
        port_name: to move.
        dx: to move the port.
        dy: to move the port.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import move_port

        c = move_port(gf.components.straight(length=10), "o2", dx=5, dy=2)
        c.ports["o2"].center
        ```
    """
    from gdsfactory import Component

    c = Component()
    reference = c << component
    movement = np.array(reference.ports[port_name].center)
    reference.move(tuple(-movement + np.array([dx, dy])))
    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c


@mirrors("gdsfactory.functions.move_port_to_zero")
def move_port_to_zero(
    component: Component,
    port_name: str = "o1",
    mirror: bool = False,
) -> Component:
    """A container with `component` referenced so `port_name` sits at (0, 0),
    as gdsfactory9's.

    Args:
        component: to move the port to (0, 0).
        port_name: to move to (0, 0).
        mirror: if True, mirrors the component.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import move_port_to_zero

        c = move_port_to_zero(gf.components.straight(length=10), "o2")
        c.ports["o2"].center
        ```
    """
    from gdsfactory import Component

    port_names = [port.name for port in component.ports]
    if port_name not in port_names:
        raise ValueError(f"port_name = {port_name!r} not in {port_names}")

    c = Component()
    reference = c << component
    if mirror:
        reference.mirror()
    movement = np.array(reference.ports[port_name].center)
    reference.move(tuple(-movement))
    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c


@mirrors("gdsfactory.functions.move_to_center")
def move_to_center(
    component: Component,
    dx: float = 0,
    dy: float = 0,
) -> Component:
    """A container with `component` referenced so its center sits at (dx, dy).

    Re-modeled: gdsfactory9 moves the component in place; gdsfactory10's `Component`
    has no `transform`, so it returns a new container instead.

    Args:
        component: Component to operate on.
        dx: Dx.
        dy: Dy.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import move_to_center

        move_to_center(gf.components.straight(length=10)).plot()
        ```
    """
    from gdsfactory import Component

    c = Component()
    reference = c << component
    (xmin, ymin), (xmax, ymax) = component.bbox
    reference.move((-(xmin + xmax) / 2 + dx, -(ymin + ymax) / 2 + dy))
    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c


@mirrors("gdsfactory.functions.path_length")
def path_length(points: NDArray[np.float64]) -> float:
    """The length of a point path, as `gf.functions.path_length`.

    Args:
        points: With shape (N, 2) representing N points with coordinates x, y.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import path_length

        path_length(np.array([(0, 0), (3, 0), (3, 4)], dtype=float))
        ```
    """
    dpts = points[1:, :] - points[:-1, :]
    d = dpts**2
    return float(np.sum(np.sqrt(d[:, 0] + d[:, 1])))


@mirrors("gdsfactory.functions.radius_of_curvature")
def radius_of_curvature(
    points: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The radius of curvature at each interior point, as gdsfactory9's.

    Args:
        points: Sequence of (x, y) coordinates in um.
        t: T.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import radius_of_curvature

        t = np.linspace(0, np.pi / 2, 20)
        pts = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
        round(float(np.mean(radius_of_curvature(pts, t))), 1)
        ```
    """
    return 1 / curvature(points, t)


def _bbox(polygon: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
    points = np.asarray(polygon, dtype=float)
    return (
        points[:, 0].min(),
        points[:, 1].min(),
        points[:, 0].max(),
        points[:, 1].max(),
    )


def _intersects(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


@mirrors("gdsfactory.functions.remove_shapes_near_exclusion")
def remove_shapes_near_exclusion(
    c: Component,
    target_layer: LayerSpec,
    exclusion_layer: LayerSpec,
    *,
    margin: float = 2.0,
    remove_entire_shapes: bool = True,
    flatten: bool = True,
) -> Component:
    """A copy of `c` without target-layer shapes near the exclusion layer, as gdsfactory9's.

    The halo is the exclusion layer (read through the whole hierarchy) grown by
    `margin`. With `remove_entire_shapes` every merged target shape that
    overlaps the halo with non-zero area is dropped; without it the halo is
    subtracted from the target layer. Either way the remaining target shapes
    come back merged, as gdsfactory9's KLayout region does. Only `c`'s own
    target shapes are processed, so `flatten=False` leaves target shapes inside
    references untouched. gdsfactory9 edits `c` in place; gdsfactory10 returns a new
    cell because a built cell is an immutable store entry.

    Args:
        c: Component to modify.
        target_layer: Layer containing shapes to potentially remove.
        exclusion_layer: Layer defining exclusion zones.
        margin: Exclusion margin/halo in microns (default 2.0).
        remove_entire_shapes: If True, removes entire shapes that touch the exclusion zone. If False, only clips the overlapping portions.
        flatten: If True, flattens the component before processing.

    Returns:
        Modified component with shapes removed/clipped.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import remove_shapes_near_exclusion

        c = gf.Component()
        c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(1, 0))
        c.add_polygon([(10, 0), (12, 0), (12, 2), (10, 2)], layer=(1, 0))
        c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(2, 0))
        remove_shapes_near_exclusion(c, target_layer=(1, 0), exclusion_layer=(2, 0)).plot()
        ```
    """
    from gdsfactory._gdsf import Component, boolean
    from gdsfactory.pdk import get_layer_tuple

    target = tuple(get_layer_tuple(target_layer))
    exclusion = tuple(get_layer_tuple(exclusion_layer))

    out = c.copy()
    if flatten:
        out.flatten()

    import warnings

    from gdsfactory._migration import GdsfDivergenceWarning

    flat = Component()
    with warnings.catch_warnings():
        # A scratch view of `out`'s flattened geometry, never placed or saved.
        warnings.simplefilter("ignore", GdsfDivergenceWarning)
        flat.add_ref(out)
    flat.flatten()
    halo = Component()
    halo._copy_polygons_from(flat, exclusion, exclusion)
    if margin:
        halo.offset(exclusion, margin)

    shapes = Component()
    shapes._copy_polygons_from(out, target, target)
    if remove_entire_shapes:
        merged = boolean(
            shapes, shapes, "or", layer=target, layer1=target, layer2=target
        )
        halo_boxes = [_bbox(p.exterior) for p in halo.polygon_contours(exclusion)]
        kept = []
        for polygon in merged.polygon_contours(target):
            if any(_intersects(_bbox(polygon.exterior), box) for box in halo_boxes):
                piece = Component()
                piece.add_polygon(polygon.exterior, target, holes=polygon.holes)
                hit = boolean(
                    piece, halo, "and", layer=target, layer1=target, layer2=exclusion
                )
                if hit.area(target) > 0:
                    continue
            kept.append(polygon)
    else:
        kept = boolean(
            shapes, halo, "not", layer=target, layer1=target, layer2=exclusion
        ).polygon_contours(target)

    out.remove_layers([target], recursive=False)
    for polygon in kept:
        out.add_polygon(polygon.exterior, target, holes=polygon.holes)
    return out


@mirrors("gdsfactory.functions.rotate")
def rotate(component: Component, angle: float) -> Component:
    """A rotated copy of a component, as gdsfactory9's.

    Args:
        component: to rotate.
        angle: in increments of 90°. Returns: Rotated component.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import rotate

        rotate(gf.components.straight(length=10), 45).plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component

    c = Component()
    if not isinstance(component, Component):
        component = get_component(component)
    reference = c << component
    reference.rotate(angle)
    c.add_ports(reference.ports)
    c.copy_child_info(component)
    return c


rotate90 = partial(rotate, angle=90)


rotate180 = partial(rotate, angle=180)


rotate270 = partial(rotate, angle=270)


@mirrors("gdsfactory.functions.sign_shape")
def sign_shape(pts: NDArray[np.float64]) -> float:
    """The orientation sign of a polygon, as `gf.functions.sign_shape`.

    Args:
        pts: Pts.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.functions import sign_shape

        sign_shape(np.array([(0, 0), (4, 0), (4, 2), (0, 2)], dtype=float))
        ```
    """
    pts2 = np.roll(pts, 1, axis=0)
    dx = pts2[:, 0] - pts[:, 0]
    y = pts2[:, 1] + pts[:, 1]
    return float(np.sign((dx * y).sum()))


@mirrors("gdsfactory.functions.snap_angle")
def snap_angle(a: float) -> float:
    """Snap an angle in degrees to 0/90/180/270, as `gf.functions.snap_angle`.

    Args:
        a: A.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        from gdsfactory.functions import snap_angle

        snap_angle(89.9)
        ```
    """
    a = a % 360
    if -45 < a < 45:
        return 0
    if 45 < a < 135:
        return 90
    if 135 < a < 225:
        return 180
    if 225 < a < 315:
        return 270
    return 0


@mirrors("gdsfactory.functions.trim")
def trim(
    component: Component,
    domain: Sequence[tuple[float, float]],
    flatten: bool = False,
) -> Component:
    """A copy of `component` clipped to `domain`, as gdsfactory9's `trim`.

    Re-modeled: the clipping is Sutherland–Hodgman (no klayout), which is exact
    for a convex `domain`; a new component is returned rather than mutating.

    Args:
        component: Component(/Reference).
        domain: list of array-like[N][2] representing the boundary of the component to keep.
        flatten: if True, flattens the component. Returns: New component with layers (and possibly ports) of the component restricted to the domain.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.functions import trim

        c = gf.components.rectangle(size=(10, 4))
        trim(c, domain=[(0, 0), (5, 0), (5, 4), (0, 4)]).plot()
        ```
    """
    import numpy as np

    from gdsfactory._gdsf import Component, boolean

    clip = np.asarray(domain, dtype=float)
    flat = component.copy_anonymous()
    flat.flatten()
    c = Component()
    for layer in flat.layer_pairs():
        mask = Component()
        mask.add_polygon(clip, layer)
        clipped = boolean(flat, mask, "and", layer=layer, layer1=layer, layer2=layer)
        c._copy_polygons_from(clipped, layer, layer)
    c.add_ports(component.ports)
    return c
