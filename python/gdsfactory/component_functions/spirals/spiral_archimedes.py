"""spirals.spiral_archimedes: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta

__all__ = ["spiral_archimedes"]


def spiral_archimedes(
    width: float = 1.0,
    n_turns: int = 5,
    separation: float = 2.0,
    angle_resolution: float = 2.0,
    layer: gt.LayerSpec = "WG",
) -> "gf.Component":
    """Returns an Archimedes spiral: r = (separation + width) / (2 * pi) * theta.

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        separation: gap between adjacent traces.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        An Archimedean spiral of `n_turns`, its turns `separation` apart,
        trimmed at the centre where the inner edge would cross itself.
    """
    growth = (separation + width) / (2 * np.pi)
    theta = _theta(n_turns, angle_resolution)
    r = growth * theta
    inner, outer = _edges(theta, r, np.full_like(theta, growth), width)
    start = int(
        np.argmin(
            np.sqrt((inner[0] - outer[0][0]) ** 2 + (inner[1] - outer[1][0]) ** 2)
        )
    )
    outer = (outer[0][start:], outer[1][start:])
    inner = (inner[0][start:], inner[1][start:])
    return _polygon("spiral_archimedes", layer, outer, inner)
