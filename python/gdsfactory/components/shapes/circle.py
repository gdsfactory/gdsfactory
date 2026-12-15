import math
import gdsfactory as gf
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def circle(radius=10.0, angle_resolution=2.5, layer="WG"):
    """Generate a circle geometry.

    Args:
        radius: of the circle.
        angle_resolution: number of degrees per point.
        layer: layer.

    Notes:
        A circle centred on the origin.
    """
    return cf.circle(radius=radius, angle_resolution=angle_resolution, layer=layer)
