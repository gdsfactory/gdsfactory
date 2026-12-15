"""shapes.ellipse: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["ellipse"]


def ellipse(
    radii: tuple[float, float] = (10.0, 5.0),
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns ellipse component.

    Args:
        radii: Semimajor and semiminor axis lengths of the ellipse.
        angle_resolution: number of degrees per point.
        layer: Specific layer(s) to put polygon geometry on.

    The orientation of the ellipse is determined by the order of the radii variables;
    if the first element is larger, the ellipse will be horizontal and if the second
    element is larger, the ellipse will be vertical.

    Notes:
        An ellipse centred on the origin, with semi-axes `radii=(x, y)`.
    """
    radius_x, radius_y = radii
    c = gf.Component("ellipse")
    a, b = radius_x, radius_y
    points = []
    for t in linspace(0, 2 * math.pi, int(360 / angle_resolution) + 1):
        r = a * b / math.sqrt((b * math.cos(t)) ** 2 + (a * math.sin(t)) ** 2)
        points.append((r * math.cos(t), r * math.sin(t)))
    c.add_polygon(points, get_layer(layer))
    return c
