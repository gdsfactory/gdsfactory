import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell(symbol="taper")
def ramp(length=10.0, width1=5.0, width2=8.0, layer="WG"):
    """Return a ramp component.

    Based on phidl.

    Args:
        length: Length of the ramp section.
        width1: Width of the start of the ramp section.
        width2: Width of the end of the ramp section (defaults to width1).
        layer: Specific layer to put polygon geometry on.

    Notes:
        A one-sided taper: flat along y=0, from `width1` to `width2`.
    """
    return cf.ramp(length=length, width1=width1, width2=width2, layer=layer)
