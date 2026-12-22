"""bends._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import numpy as np

from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics


def euler_end(
    radius: float = 10.0,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int = 0,
) -> tuple[float, float]:
    """Where `bend_euler` with these parameters ends (its `o2`), for cells that
    place one and must know its far port without reading it."""
    return geometry.euler(radius, angle, p, with_arc_floorplan, npoints or None)[-1]


def arc_end(radius: float = 10.0, angle: float = 90.0) -> tuple[float, float]:
    """Where a circular bend ends: `(R sin a, R (1 - cos a))`."""
    a = math.radians(angle)
    return radius * math.sin(a), radius * (1 - math.cos(a))


def find_min_curv_bezier_control_points(
    start_point: tuple[float, float],
    end_point: tuple[float, float],
    start_angle: float,
    end_angle: float,
    npoints: int = 201,
    alpha: float = 0.05,
    nb_pts: int = 2,
) -> tuple[object, ...]:
    """The Bezier control points that minimize curvature (gdsfactory9's),
    Nelder-Mead over the interior points."""
    t = np.linspace(0, 1, npoints)
    dt = _numerics._centered_diff(t)
    sx, sy = start_point
    ex, ey = end_point
    cubic = nb_pts == 2
    w0, w1, w2, w3 = (
        geometry._bezier_weights_array(3, npoints).T if cubic else (None,) * 4
    )

    def objective(p: np.ndarray) -> float:
        if cubic:
            path = np.empty((npoints, 2))
            path[:, 0] = w0 * sx + w1 * p[0] + w2 * p[2] + w3 * ex
            path[:, 1] = w0 * sy + w1 * p[1] + w2 * p[3] + w3 * ey
        else:
            controls = (start_point, *zip(p[::2], p[1::2]), end_point)
            path = geometry._bezier_array(controls, npoints)
        max_curv = float(np.abs(_numerics.curvature(path, t, dt=dt)).max())
        begin = math.degrees(
            math.atan2(path[1, 1] - path[0, 1], path[1, 0] - path[0, 0])
        )
        finish = math.degrees(
            math.atan2(path[-1, 1] - path[-2, 1], path[-1, 0] - path[-2, 0])
        )
        return float(
            (abs(begin - start_angle) + abs(finish - end_angle)) * alpha + max_curv
        )

    x0, y0 = start_point
    xn, yn = end_point
    guess = []
    for i in range(nb_pts):
        guess += [(i + 1) * (x0 + xn) / nb_pts, (i + 1) * (y0 + yn) / nb_pts]
    p, _ = _numerics.nelder_mead(objective, guess)
    points = [start_point, *zip(p[::2], p[1::2]), end_point]
    return tuple((round(float(x), 3), round(float(y), 3)) for x, y in points)
