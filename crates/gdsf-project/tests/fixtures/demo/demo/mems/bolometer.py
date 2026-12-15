import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box
import gdsfactory.component_functions as cf


@gf.cell
def bolometer(
    absorber_width=20.0,
    absorber_length=20.0,
    leg_width=0.5,
    leg_length=15.0,
    n_legs=4,
    pad_width=5.0,
    pad_length=5.0,
    layer="WG",
    port_type="electrical",
):
    """Returns a bolometer thermal detector.

    A central absorber rectangle with thin L-shaped support legs extending
    outward to anchor pads distributed around the perimeter.

    Args:
        absorber_width: width of the central absorber.
        absorber_length: length of the central absorber.
        leg_width: width of each support leg.
        leg_length: length of each support leg.
        n_legs: number of support legs (distributed around perimeter).
        pad_width: width of each anchor pad.
        pad_length: length of each anchor pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A square absorber held by `n_legs` legs spread round it, each ending
        in a pad with a port `e<i>`.
    """
    return cf.bolometer(
        absorber_width=absorber_width,
        absorber_length=absorber_length,
        leg_width=leg_width,
        leg_length=leg_length,
        n_legs=n_legs,
        pad_width=pad_width,
        pad_length=pad_length,
        layer=layer,
        port_type=port_type,
    )
