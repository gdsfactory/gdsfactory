import math
import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.shapes.fractal import (
    _sierpinski_triangle,
    _square_fractal,
    _FRACTALS,
)


@gf.cell
def fractal(fractal_type="sierpinski_triangle", depth=4, size=100.0, layer="WG"):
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
    return cf.fractal(fractal_type=fractal_type, depth=depth, size=size, layer=layer)
