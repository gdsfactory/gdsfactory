import math
import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-closed")
def ring(
    radius=10.0,
    width=0.5,
    angle_resolution=2.5,
    layer="WG",
    angle=360.0,
    distance_resolution=None,
):
    """Returns a ring.

    Args:
        radius: ring radius.
        width: of the ring.
        angle_resolution: max number of degrees per point.
        layer: layer.
        angle: angular coverage of the ring
        distance_resolution: max distance between points. This is an alternate way to describe the resolution besides setting angle_resolution. If distance_resolution and angle_resolution are both set, distance_resolution determines the resolution.

    Notes:
        A ring of `radius` (to the waveguide centre) and `width`, as one polygon:
        the inner arc, then the outer arc back.
    """
    return cf.ring(
        radius=radius,
        width=width,
        angle_resolution=angle_resolution,
        layer=layer,
        angle=angle,
        distance_resolution=distance_resolution,
    )
