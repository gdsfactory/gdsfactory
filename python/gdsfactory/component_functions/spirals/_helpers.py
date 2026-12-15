"""spirals._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import numpy as np

from gdsfactory.component_functions.layers import get_layer


def _theta(n_turns, angle_resolution, start=0.0):
    theta_max = n_turns * 2 * np.pi
    return np.linspace(
        start, theta_max, int(np.ceil(theta_max / np.radians(angle_resolution))) + 1
    )


def _edges(theta, r, dr, width):
    """The centre line `r(theta)` offset by half `width` along its normal, to
    the left (`+`) and the right (`-`)."""
    tx = dr * np.cos(theta) - r * np.sin(theta)
    ty = dr * np.sin(theta) + r * np.cos(theta)
    length = np.sqrt(tx**2 + ty**2)
    length = np.where(length == 0, 1.0, length)
    nx, ny = -ty / length, tx / length
    x, y = r * np.cos(theta), r * np.sin(theta)
    hw = width / 2.0
    return (x + nx * hw, y + ny * hw), (x - nx * hw, y - ny * hw)


def _polygon(name, layer, outer, inner):
    """A polygon along `outer` and back along `inner`."""
    c = gf.Component(name)
    xs = np.concatenate([outer[0], inner[0][::-1]]).tolist()
    ys = np.concatenate([outer[1], inner[1][::-1]]).tolist()
    c.add_polygon(list(zip(xs, ys)), get_layer(layer))
    return c
