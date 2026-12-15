"""shapes.fractal: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["fractal"]


def _sierpinski_triangle(depth: int, size: float) -> list[list[tuple[float, float]]]:
    h = size * math.sqrt(3) / 2
    if depth == 0:
        return [[(-size / 2, -h / 3), (size / 2, -h / 3), (0, 2 * h / 3)]]
    sub = _sierpinski_triangle(depth - 1, size * 0.5)
    offsets = [(0, h / 3), (-size / 4, -h / 6), (size / 4, -h / 6)]
    return [[(x + ox, y + oy) for x, y in poly] for ox, oy in offsets for poly in sub]


def _square_fractal(
    offsets: Sequence[tuple[float, float]],
) -> Callable[[int, float], list[list[tuple[float, float]]]]:
    """A fractal of squares: each square is replaced by thirds at `offsets`
    (in units of a third)."""

    def generate(depth: int, size: float) -> list[list[tuple[float, float]]]:
        hs = size / 2
        if depth == 0:
            return [[(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)]]
        third = size / 3
        sub = generate(depth - 1, third)
        return [
            [(x + i * third, y + j * third) for x, y in poly]
            for i, j in offsets
            for poly in sub
        ]

    return generate


_FRACTALS = {
    "sierpinski_triangle": _sierpinski_triangle,
    "sierpinski_carpet": _square_fractal(
        [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
    ),
    "vicsek_cross": _square_fractal([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]),
    "vicsek_saltire": _square_fractal([(0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]),
}


def fractal(
    fractal_type: str = "sierpinski_triangle",
    depth: int = 4,
    size: float = 100.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a fractal pattern.

    Args:
        fractal_type: type of fractal.
        depth: recursion depth (max recommended: 6).
        size: overall size of the fractal.
        layer: layer spec.

    Notes:
        A fractal of `depth` levels, `size` across: a Sierpinski triangle or
        carpet, or a Vicsek cross or saltire.
    """
    if depth > 6:
        raise ValueError(f"depth={depth} too large, max 6 recommended")
    c = gf.Component("fractal")
    lay = get_layer(layer)
    for polygon in _FRACTALS[fractal_type](depth, size):
        c.add_polygon(polygon, lay)
    return c
