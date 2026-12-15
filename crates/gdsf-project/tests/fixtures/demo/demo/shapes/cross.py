import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def cross(length=10.0, width=3.0, layer="WG", port_type=None):
    """Returns a cross from two rectangles of length and width.

    Args:
        length: float Length of the cross from one end to the other.
        width: float Width of the arms of the cross.
        layer: layer for geometry.
        port_type: None, optical, electrical.

    Notes:
        Two `width`-wide bars, `length` long, crossing at the origin.
    """
    return cf.cross(length=length, width=width, layer=layer, port_type=port_type)
