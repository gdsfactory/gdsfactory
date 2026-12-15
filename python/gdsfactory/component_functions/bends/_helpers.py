"""bends._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf


import math

import numpy as np

from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions import _numerics


def euler_end(radius=10.0, angle=90.0, p=0.5, with_arc_floorplan=True, npoints=0):
    """Where `bend_euler` with these parameters ends (its `o2`), for cells that
    place one and must know its far port without reading it."""
    return geometry.euler(radius, angle, p, with_arc_floorplan, npoints or None)[-1]


def arc_end(radius=10.0, angle=90.0):
    """Where a circular bend ends: `(R sin a, R (1 - cos a))`."""
    a = math.radians(angle)
    return radius * math.sin(a), radius * (1 - math.cos(a))


def find_min_curv_bezier_control_points(
    start_point, end_point, start_angle, end_angle, npoints=201, alpha=0.05, nb_pts=2
):
    """The Bezier control points that minimize curvature (gdsfactory9's),
    Nelder-Mead over the interior points."""
    t = np.linspace(0, 1, npoints)

    def objective(p):
        controls = [start_point, *zip(p[::2], p[1::2]), end_point]
        path = geometry.bezier(controls, npoints)
        max_curv = float(np.abs(_numerics.curvature(path, t)).max())
        angles = _numerics.angles_deg(path)
        return float(
            (abs(angles[0] - start_angle) + abs(angles[-2] - end_angle)) * alpha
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
