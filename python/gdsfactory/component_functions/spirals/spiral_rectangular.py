"""spirals.spiral_rectangular: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["spiral_rectangular"]


def spiral_rectangular(
    n_turns: int = 4,
    width: float = 1.0,
    start_length: float = 10.0,
    pitch: float = 3.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a rectangular/Manhattan spiral as a polygon.

    Each segment grows by pitch per half-turn, building an expanding
    rectangular spiral. The outline is created with the given width offset.

    Args:
        n_turns: number of full turns.
        width: width of the spiral trace.
        start_length: initial segment length.
        pitch: spacing between adjacent turns (center-to-center).
        layer: layer spec.

    Notes:
        A rectangular spiral out from the origin: right, up, left, down, each
        pair of segments `pitch` longer than the last.
    """
    steps = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    xs, ys = [0.0], [0.0]
    length = start_length
    for i in range(n_turns * 4):
        dx, dy = steps[i % 4]
        xs.append(xs[-1] + dx * length)
        ys.append(ys[-1] + dy * length)
        if i % 2 == 1:
            length += pitch
    hw = width / 2.0
    outer, inner = [], []
    for i in range(len(xs) - 1):
        sx, sy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
        n = np.sqrt(sx**2 + sy**2)
        if n == 0:
            continue
        nx, ny = -sy / n, sx / n
        outer += [
            (xs[i] + nx * hw, ys[i] + ny * hw),
            (xs[i + 1] + nx * hw, ys[i + 1] + ny * hw),
        ]
        inner += [
            (xs[i] - nx * hw, ys[i] - ny * hw),
            (xs[i + 1] - nx * hw, ys[i + 1] - ny * hw),
        ]
    c = gf.Component("spiral_rectangular")
    c.add_polygon(
        [(float(x), float(y)) for x, y in outer + inner[::-1]], get_layer(layer)
    )
    return c
