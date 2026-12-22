"""shapes.fiducial_squares: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["fiducial_squares"]


def fiducial_squares(
    layers: Sequence[gt.LayerSpec] = ("WG",),
    size: tuple[float, float] = (5.0, 5.0),
    offset: float = 0.14,
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns fiducials with two squares.

    Args:
        layers: list of layers to draw the squares.
        size: size of each square in um.
        offset: space between squares in x and y.

    Notes:
        Two squares touching diagonally at the origin, `offset` apart, on each
        of `layers`.
    """
    c = gf.Component("fiducial_squares")
    size_x, size_y = size
    dx, dy = (size_x + offset) / 2, (size_y + offset) / 2
    rectangle_factory = gf.get_cell(rectangle)
    for layer in layers:
        square = rectangle_factory(size=size, layer=layer, centered=True)
        (c << square).move((dx, dy))
        (c << square).move((-dx, -dy))
    return c
