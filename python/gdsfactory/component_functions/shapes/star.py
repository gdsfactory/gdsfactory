"""shapes.star: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import math

import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer


def star(inner_radius=5.0, outer_radius=10.0, n_points=5, layer="WG"):
    """Returns a star shape with alternating inner and outer radii.

    Args:
        inner_radius: radius of inner vertices.
        outer_radius: radius of outer vertices.
        n_points: number of star points.
        layer: layer spec.

    Notes:
        A star with `n_points` tips.
    """
    if n_points < 3:
        raise ValueError(f"n_points={n_points} must be >= 3")
    if inner_radius <= 0 or outer_radius <= 0:
        raise ValueError("radii must be > 0")
    c = gf.Component("star")
    points = []
    for i in range(2 * n_points):
        r = outer_radius if i % 2 == 0 else inner_radius
        a = 2 * math.pi * i / (2 * n_points)
        points.append((r * math.cos(a), r * math.sin(a)))
    c.add_polygon(points, get_layer(layer))
    return c
