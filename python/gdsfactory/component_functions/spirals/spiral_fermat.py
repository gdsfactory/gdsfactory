"""spirals.spiral_fermat: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta

__all__ = ["spiral_fermat"]


def spiral_fermat(
    width: float = 1.0,
    n_turns: int = 5,
    a: float = 5.0,
    angle_resolution: float = 2.0,
    layer: gt.LayerSpec = "WG",
) -> "gf.Component":
    """Returns a Fermat spiral: r = a * sqrt(theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: scaling factor.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A Fermat spiral, `r = a sqrt(theta)`, of `n_turns`.
    """
    theta = _theta(n_turns, angle_resolution, start=1e-6)
    outer, inner = _edges(theta, a * np.sqrt(theta), a / (2 * np.sqrt(theta)), width)
    return _polygon("spiral_fermat", layer, outer, inner)
