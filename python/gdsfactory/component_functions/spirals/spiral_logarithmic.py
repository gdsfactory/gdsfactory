"""spirals.spiral_logarithmic: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta

__all__ = ["spiral_logarithmic"]


def spiral_logarithmic(
    width: float = 0.5,
    n_turns: int = 4,
    a: float = 1.0,
    b: float = 0.1,
    angle_resolution: float = 2.0,
    layer: gt.LayerSpec = "WG",
) -> "gf.Component":
    """Returns a logarithmic spiral: r = a * exp(b * theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: initial radius scaling factor.
        b: growth rate.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A logarithmic spiral, `r = a exp(b theta)`, of `n_turns`.
    """
    theta = _theta(n_turns, angle_resolution)
    r = a * np.exp(b * theta)
    outer, inner = _edges(theta, r, b * r, width)
    return _polygon("spiral_logarithmic", layer, outer, inner)
