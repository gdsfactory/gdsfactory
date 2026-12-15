"""shapes.fiducial_squares: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf

from gdsfactory.component_functions.shapes.rectangle import rectangle


def fiducial_squares(layers=("WG",), size=(5.0, 5.0), offset=0.14, *, rectangle):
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
    for layer in layers:
        square = gf.get_cell(rectangle)(size=size, layer=layer, centered=True)
        (c << square).move((dx, dy))
        (c << square).move((-dx, -dy))
    return c
