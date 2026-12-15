import gdsfactory as gf
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell(symbol="taper")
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
    return cf.taper_parabolic(
        length=length,
        width1=width1,
        width2=width2,
        exp=exp,
        npoints=npoints,
        layer=layer,
    )
