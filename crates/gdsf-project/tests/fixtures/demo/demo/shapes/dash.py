import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.shapes.dash import _bezier3


@gf.cell
def dash(
    width=10.0,
    width_end=1.0,
    length=20.0,
    taper_length=5.0,
    tip_length=2.0,
    n_bezier_points=30,
    layer="WG",
):
    """Returns a dash shape with Bezier-curved tapered tips.

    An elongated shape wider in the middle (width) that tapers via
    Bezier curves to a narrower tip (width_end) at each end. Based on
    the pyNISTtoolbox Dash pattern.

    Args:
        width: width at the center/body of the dash.
        width_end: width at the tips.
        length: total length of the straight body section.
        taper_length: length of each tapered transition.
        tip_length: length of each rounded tip beyond the taper.
        n_bezier_points: points per Bezier curve segment.
        layer: layer spec.

    Notes:
        A dash: a `width` bar `length` long whose ends taper, on Bezier curves,
        to rounded tips `width_end` wide.
    """
    return cf.dash(
        width=width,
        width_end=width_end,
        length=length,
        taper_length=taper_length,
        tip_length=tip_length,
        n_bezier_points=n_bezier_points,
        layer=layer,
    )
