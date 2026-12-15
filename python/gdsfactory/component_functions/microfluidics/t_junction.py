"""microfluidics.t_junction: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.microfluidics._helpers import _junction


def t_junction(
    main_width=1.0,
    branch_width=1.0,
    main_length=20.0,
    branch_length=10.0,
    reservoir_radius=0.0,
    n_reservoir_points=64,
    layer="WG",
    port_type="optical",
):
    """Returns a microfluidic T-junction.

    A horizontal main channel with a vertical branch going up from
    the center. Optionally adds circular reservoirs at the three
    endpoints.

    Args:
        main_width: width of the main horizontal channel.
        branch_width: width of the vertical branch channel.
        main_length: total length of the main channel.
        branch_length: length of the vertical branch.
        reservoir_radius: radius of circular reservoirs at endpoints (0 to disable).
        n_reservoir_points: number of polygon points for reservoir circles.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A T: a main channel with one branch up from its middle.
    """
    return _junction(
        "t_junction",
        main_width,
        branch_width,
        main_length,
        branch_length,
        reservoir_radius,
        n_reservoir_points,
        layer,
        port_type,
        (1,),
    )
