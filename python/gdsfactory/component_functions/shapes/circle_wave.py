"""shapes.circle_wave: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer

__all__ = ["circle_wave"]


def circle_wave(
    radius: float = 10.0,
    amplitude: float = 1.0,
    n_oscillations: int = 8,
    angle_resolution: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a circle with a sinusoidal boundary variation.

    The boundary radius varies as r(theta) = radius + amplitude * sin(n * theta).

    Args:
        radius: mean radius.
        amplitude: amplitude of sinusoidal modulation.
        n_oscillations: number of oscillations around the boundary.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A circle whose radius ripples `n_oscillations` times around it.
    """
    c = gf.Component("circle_wave")
    num = int(round(360.0 / angle_resolution)) + 1
    points = []
    for t in linspace(0, 2 * math.pi, num):
        r = radius + amplitude * math.sin(n_oscillations * t)
        points.append((r * math.cos(t), r * math.sin(t)))
    c.add_polygon(points, get_layer(layer))
    return c
