"""gdsfactory10's mirror of gdsfactory9's ``component_layout.py``."""

from __future__ import annotations

from math import cos, pi, sin
from typing import TYPE_CHECKING

import numpy as np
from numpy.linalg import norm

from gdsfactory import kdb
from gdsfactory._gdsf import Port
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from typing import Sequence

    from numpy.typing import NDArray

    from gdsfactory.typings import Axis, Coordinate


__all__ = [
    "parse_coordinate",
    "parse_move",
    "pprint_ports",
    "reflect_points",
    "rotate_points",
]


@mirrors("gdsfactory.component_layout.parse_coordinate")
def parse_coordinate(c: Coordinate | Port | NDArray[np.float64]) -> Coordinate:
    """Translate a list, tuple or `Port` to an `(x, y)` coordinate, as gdsfactory9's.

    Args:
        c: array-like[N] or Port Input to translate into a coordinate.

    Returns:
        c : array-like[2] Parsed coordinate.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component_layout import parse_coordinate

        c = gf.components.straight(length=10)
        parse_coordinate(c.ports["o2"])
        ```
    """
    if isinstance(c, Port):
        return c.center
    if isinstance(c, kdb.Point):
        return c._gdsf_point_um()
    if np.array(c).size == 2:
        return tuple(c)
    raise ValueError(
        "Could not parse coordinate, input should be array-like (e.g. [1.5,2.3] or a Port"
    )


@mirrors("gdsfactory.component_layout.parse_move")
def parse_move(
    origin: Coordinate | NDArray[np.float64],
    destination: Coordinate | NDArray[np.float64] | None,
    axis: Axis | None = None,
) -> tuple[float, float]:
    """A move's `(dx, dy)`, as gdsfactory9's.

    Args:
        origin: Origin.
        destination: Destination.
        axis: Axis.

    Returns:
        dx : int or float Change in position in the x-direction. dy : int or float Change in position in the y-direction.

    Example:
        ```gdsf
        from gdsfactory.component_layout import parse_move

        tuple(float(v) for v in parse_move((1.0, 2.0), (4.0, 6.0)))
        ```
    """
    if destination is None:
        destination = origin
        origin = (0, 0)
    d = parse_coordinate(destination)
    o = parse_coordinate(origin)
    if axis == "x":
        d = (d[0], o[1])
    if axis == "y":
        d = (o[0], d[1])
    dx, dy = np.array(d) - o
    return dx, dy


@mirrors("gdsfactory.component_layout.pprint_ports")
def pprint_ports(ports: Sequence[Port]) -> None:
    """Print the ports as a table, as gdsfactory9's.

    Re-modeled: gdsfactory9 prints a rich table; gdsfactory10 prints the plain text
    table from `gdsfactory.port.pprint_ports` and takes no rich dependency.

    Args:
        ports: Ports to process.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component_layout import pprint_ports

        pprint_ports(gf.components.straight(length=10).ports)
        ```
    """
    from gdsfactory.port import pprint_ports as _pprint_ports

    return _pprint_ports(ports)


@mirrors("gdsfactory.component_layout.reflect_points")
def reflect_points(
    points: NDArray[np.float64],
    p1: Coordinate = (0, 0),
    p2: Coordinate = (1, 0),
) -> NDArray[np.float64]:
    """Reflect points across the line `p1`-`p2`, as
    `gf.component_layout.reflect_points`.

    `points` may be a single point `[1, 2]` or array-like `[N][2]`, and comes
    back in kind.

    Args:
        points: Sequence of (x, y) coordinates in um.
        p1: P1.
        p2: P2.

    Returns:
        A new set of points that are reflected across ``p1`` and ``p2``.

    Example:
        ```gdsf
        from gdsfactory.component_layout import reflect_points

        reflect_points([[1.0, 2.0], [3.0, 4.0]], p1=(0, 0), p2=(1, 0)).round(3).tolist()
        ```
    """
    original_shape = np.shape(points)
    points = np.atleast_2d(kdb._points_um(points))
    p1_array = np.asarray(kdb._point_um(p1))
    p2_array = np.asarray(kdb._point_um(p2))

    line_vec = p2_array - p1_array
    line_vec_norm = norm(line_vec) ** 2

    proj = np.sum(line_vec * (points - p1_array), axis=-1, keepdims=True)
    reflected = 2 * (p1_array + (p2_array - p1_array) * proj / line_vec_norm) - points
    return reflected if original_shape[0] > 1 else reflected[0]


@mirrors("gdsfactory.component_layout.rotate_points")
def rotate_points(
    points: NDArray[np.float64],
    angle: float = 45,
    center: Coordinate = (0, 0),
) -> NDArray[np.float64]:
    """Rotate points around `center`, as `gf.component_layout.rotate_points`.

    `points` may be a single point `[1, 2]` or array-like `[N][2]`, and comes
    back in kind.

    Args:
        points: Sequence of (x, y) coordinates in um.
        angle: Angle in degrees.
        center: Center.

    Returns:
        A new set of points that are rotated around ``center``.

    Example:
        ```gdsf
        from gdsfactory.component_layout import rotate_points

        rotate_points([[1.0, 0.0], [0.0, 1.0]], angle=90).round(3).tolist()
        ```
    """
    points = kdb._points_um(points)
    if angle == 0:
        return points
    angle = angle * pi / 180
    ca = float(cos(angle))
    sa = float(sin(angle))
    sa_array = np.array((-sa, sa))
    c0 = np.array(kdb._point_um(center))
    if np.asarray(points).ndim == 2:
        return (points - c0) * ca + (points - c0)[:, ::-1] * sa_array + c0
    if np.asarray(points).ndim == 1:
        return (points - c0) * ca + (points - c0)[::-1] * sa_array + c0
    raise ValueError("Input points must be array-like[N][2] or array-like[2]")
