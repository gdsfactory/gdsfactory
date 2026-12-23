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
    if cubic:
        w0, w1, w2, w3 = geometry._bezier_weights_array(3, npoints).T
        # The cubic's path and its centered finite differences are linear in the
        # control points, so fix the endpoint parts and the weight bases once
        # instead of rebuilding a path array every optimizer step.
        inv_dt = 1.0 / dt
        inv_dt2 = inv_dt * inv_dt
        base_x = w0 * sx + w3 * ex
        base_y = w0 * sy + w3 * ey
        dx_base = _numerics._centered_diff(base_x) * inv_dt
        dy_base = _numerics._centered_diff(base_y) * inv_dt
        dx2_base = _numerics._centered_diff2(base_x) * inv_dt2
        dy2_base = _numerics._centered_diff2(base_y) * inv_dt2
        d_w1 = _numerics._centered_diff(w1) * inv_dt
        d_w2 = _numerics._centered_diff(w2) * inv_dt
        d2_w1 = _numerics._centered_diff2(w1) * inv_dt2
        d2_w2 = _numerics._centered_diff2(w2) * inv_dt2
        start_x, start_y, start_w1, start_w2 = base_x[1], base_y[1], w1[1], w2[1]
        end_x, end_y, end_w1, end_w2 = base_x[-2], base_y[-2], w1[-2], w2[-2]
        weights_x = np.stack((d_w1, d_w2))
        weights_x2 = np.stack((d2_w1, d2_w2))
        coefficients = np.empty((2, 2))

        def objective(p: np.ndarray) -> float:
            p0, p1, p2, p3 = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            coefficients[0, 0] = p0
            coefficients[0, 1] = p2
            coefficients[1, 0] = p1
            coefficients[1, 1] = p3
            delta = coefficients @ weights_x
            delta2 = coefficients @ weights_x2
            dx = dx_base + delta[0]
            dy = dy_base + delta[1]
            dx2 = dx2_base + delta2[0]
            dy2 = dy2_base + delta2[1]
            denominator = dx * dx + dy * dy
            curv = (dx * dy2 - dx2 * dy) / (denominator * np.sqrt(denominator))
            maximum = float(curv.max())
            minimum = float(curv.min())
            max_curv = maximum if maximum >= -minimum else -minimum
            begin = math.degrees(
                math.atan2(
                    start_y + start_w1 * p1 + start_w2 * p3 - sy,
                    start_x + start_w1 * p0 + start_w2 * p2 - sx,
                )
            )
            finish = math.degrees(
                math.atan2(
                    ey - (end_y + end_w1 * p1 + end_w2 * p3),
                    ex - (end_x + end_w1 * p0 + end_w2 * p2),
                )
            )
            return float(
                (abs(begin - start_angle) + abs(finish - end_angle)) * alpha + max_curv
            )
    else:

        def objective(p: np.ndarray) -> float:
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
