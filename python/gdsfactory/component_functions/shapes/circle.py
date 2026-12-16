"""shapes.circle: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["circle"]


def circle(
    radius: float = 10.0, angle_resolution: float = 2.5, layer: gt.LayerSpec = "WG"
) -> gf.Component:
    """Generate a circle geometry.

    Args:
        radius: of the circle.
        angle_resolution: number of degrees per point.
        layer: layer.

    Notes:
        A circle centred on the origin.
    """
    if radius <= 0:
        raise ValueError(f"radius={radius} must be > 0")
    c = gf.Component("circle")
    num = int(round(360.0 / angle_resolution)) + 1
    points = [
        (radius * math.cos(t), radius * math.sin(t))
        for t in linspace(0, 2 * math.pi, num)
    ]
    c.add_polygon(points, get_layer(layer))
    return c
