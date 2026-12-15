import math
import gdsfactory as gf
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def ellipse(radii=(10.0, 5.0), angle_resolution=2.5, layer="WG"):
    """Returns ellipse component.

    Args:
        radii: Semimajor and semiminor axis lengths of the ellipse.
        angle_resolution: number of degrees per point.
        layer: Specific layer(s) to put polygon geometry on.

    The orientation of the ellipse is determined by the order of the radii variables;
    if the first element is larger, the ellipse will be horizontal and if the second
    element is larger, the ellipse will be vertical.

    Notes:
        An ellipse centred on the origin, with semi-axes `radii=(x, y)`.
    """
    return cf.ellipse(radii=radii, angle_resolution=angle_resolution, layer=layer)
