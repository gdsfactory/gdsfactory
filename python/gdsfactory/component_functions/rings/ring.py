"""rings.ring: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["ring"]


def ring(
    radius: float = 10.0,
    width: float = 0.5,
    angle_resolution: float = 2.5,
    layer: gt.LayerSpec = "WG",
    angle: float = 360.0,
    distance_resolution: float | None = None,
) -> gf.Component:
    """Returns a ring.

    Args:
        radius: ring radius.
        width: of the ring.
        angle_resolution: max number of degrees per point.
        layer: layer.
        angle: angular coverage of the ring
        distance_resolution: max distance between points. This is an alternate way to describe the resolution besides setting angle_resolution. If distance_resolution and angle_resolution are both set, distance_resolution determines the resolution.

    Notes:
        A ring of `radius` (to the waveguide centre) and `width`, as one polygon:
        the inner arc, then the outer arc back.
    """
    if radius < width / 2:
        raise ValueError(f"radius={radius} must be >= width / 2")
    if not 0 <= angle <= 360:
        raise ValueError(f"angle={angle} must be in [0, 360]")
    if distance_resolution is not None and distance_resolution <= 0:
        raise ValueError(f"distance_resolution={distance_resolution} must be positive")
    c = gf.Component("ring")
    inner, outer = radius - width / 2, radius + width / 2
    num = (
        int(math.ceil(2 * math.pi * outer * angle / 360 / distance_resolution))
        if distance_resolution is not None
        else int(math.ceil(angle / angle_resolution))
    )
    t = [math.radians(angle) * i / num for i in range(num + 1)]
    points = [(inner * math.cos(a), inner * math.sin(a)) for a in t]
    points += [(outer * math.cos(a), outer * math.sin(a)) for a in reversed(t)]
    c.add_polygon(points, get_layer(layer))
    return c
