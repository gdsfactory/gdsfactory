"""shapes.pie_arc: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["pie_arc"]


def pie_arc(
    radius: float = 10.0,
    radius_y: float | None = 0.0,
    start_angle: float = 0.0,
    end_angle: float = 90.0,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a pie-shaped arc (sector/wedge), centered at origin.

    The shape is a closed polygon from the origin along two radial lines
    connected by an elliptical arc.

    Args:
        radius: x-radius (or uniform radius if radius_y is None).
        radius_y: y-radius for elliptical arc. Defaults to radius.
        start_angle: start angle in degrees.
        end_angle: end angle in degrees.
        angle_resolution: degrees per arc point.
        layer: layer spec.

    Notes:
        A pie slice from the origin; `radius_y` (when not 0) makes it elliptical.
    """
    radius_y = radius_y or radius
    c = gf.Component("pie_arc")
    num = max(int(abs(end_angle - start_angle) / angle_resolution), 2)
    theta = linspace(math.radians(start_angle), math.radians(end_angle), num)
    points = [(0.0, 0.0)] + [
        (radius * math.cos(t), radius_y * math.sin(t)) for t in theta
    ]
    c.add_polygon(points, get_layer(layer))
    return c
