"""tapers.taper_parabolic: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer


def taper_parabolic(
    length=20.0, width1=0.5, width2=5.0, exp=0.5, npoints=100, layer="WG"
):
    """Returns a parabolic_taper.

    Args:
        length: in um.
        width1: in um.
        width2: in um.
        exp: exponent.
        npoints: number of points.
        layer: layer spec.

    Notes:
        A taper whose width grows as `width1 + (width2 - width1) * t**exp`.
    """
    c = gf.Component("taper_parabolic")
    lay = get_layer(layer)
    ts = linspace(0, 1, npoints)
    upper = [(length * t, (width1 + (width2 - width1) * t**exp) / 2) for t in ts]
    lower = [(x, -y) for x, y in reversed(upper)]
    c.add_polygon(upper + lower, lay)
    c.add_port("o1", 0, 0, 180, gf.rect(lay, width1))
    c.add_port("o2", length, 0, 0, gf.rect(lay, width2))
    return c
