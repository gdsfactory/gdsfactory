"""spirals._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer


def _theta(n_turns: int, angle_resolution: float, start: float = 0.0) -> np.ndarray:
    theta_max = n_turns * 2 * np.pi
    return np.linspace(
        start, theta_max, int(np.ceil(theta_max / np.radians(angle_resolution))) + 1
    )


def _edges(
    theta: np.ndarray, r: np.ndarray, dr: float | np.ndarray, width: float
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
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


def _polygon(
    name: str,
    layer: "gt.LayerSpec",
    outer: tuple[np.ndarray, np.ndarray],
    inner: tuple[np.ndarray, np.ndarray],
) -> gf.Component:
    """A polygon along `outer` and back along `inner`."""
    c = gf.Component(name)
    xs = np.concatenate([outer[0], inner[0][::-1]]).tolist()
    ys = np.concatenate([outer[1], inner[1][::-1]]).tolist()
    c.add_polygon(list(zip(xs, ys)), get_layer(layer))
    return c
