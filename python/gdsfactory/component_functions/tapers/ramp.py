"""tapers.ramp: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer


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
    width2 = width2 or width1
    c = gf.Component("ramp")
    lay = get_layer(layer)
    c.add_polygon([(0, width1), (length, width2), (length, 0), (0, 0)], lay)
    c.add_port("o1", 0, width1 / 2, 180, gf.rect(lay, width1))
    c.add_port("o2", length, width2 / 2, 0, gf.rect(lay, width2))
    return c
