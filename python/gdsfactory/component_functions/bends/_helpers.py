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

    cubic = None
    if (
        nb_pts == 2
        and npoints >= 3
        and type(start_point) is tuple
        and type(end_point) is tuple
        and all(type(v) in (float, int, np.float64) for v in (*start_point, *end_point))
    ):
        w0, w1, w2, w3 = np.asarray(geometry._bezier_weights(3, npoints)).T
        cubic = (
            w0[:, None] * np.asarray(start_point, dtype=float),
            w1[:, None],
            w2[:, None],
            w3[:, None] * np.asarray(end_point, dtype=float),
        )

    def objective(p: np.ndarray) -> float:
        if cubic is None:
            controls = [start_point, *zip(p[::2], p[1::2]), end_point]
            path = np.asarray(geometry.bezier(controls, npoints))
        else:
            first, left, right, last = cubic
            # Rounding from regrouping the terms can change the optimizer's steps.
            path = first + left * p[:2] + right * p[2:] + last
        max_curv = float(np.abs(_numerics.curvature(path, t)).max())
        # Only the first and last segments contribute to the angle penalty.
        stride = len(path) - 2
        deltas = path[1::stride] - path[:-1:stride]
        angles = np.degrees(np.arctan2(deltas[:, 1], deltas[:, 0]))
        return float(
            (abs(angles[0] - start_angle) + abs(angles[1] - end_angle)) * alpha
            + max_curv
        )

    x0, y0 = start_point
    xn, yn = end_point
    guess = []
    for i in range(nb_pts):
        guess += [(i + 1) * (x0 + xn) / nb_pts, (i + 1) * (y0 + yn) / nb_pts]
    p, _ = _numerics.nelder_mead(objective, guess)
    points = [start_point, *zip(p[::2], p[1::2]), end_point]
    return tuple((round(float(x), 3), round(float(y), 3)) for x, y in points)
