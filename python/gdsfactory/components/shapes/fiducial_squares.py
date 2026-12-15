import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def fiducial_squares(layers=("WG",), size=(5.0, 5.0), offset=0.14):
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
        layers=layers, size=size, offset=offset, rectangle="rectangle"
    )
