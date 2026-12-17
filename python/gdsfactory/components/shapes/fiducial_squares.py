from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["fiducial_squares"]


@gf.cell
def fiducial_squares(
    layers: Sequence[gt.LayerSpec] = ("WG",),
    size: tuple[float, float] = (5.0, 5.0),
    offset: float = 0.14,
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
    return cf.fiducial_squares(
        layers=layers, size=size, offset=offset, rectangle=gf.c.rectangle
    )
