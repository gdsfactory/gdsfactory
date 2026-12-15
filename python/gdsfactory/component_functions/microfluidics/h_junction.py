"""microfluidics.h_junction: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.microfluidics._helpers import _junction


def h_junction(
    main_width=1.0,
    branch_width=1.0,
    main_length=20.0,
    branch_length=10.0,
    reservoir_radius=0.0,
    n_reservoir_points=64,
    layer="WG",
    port_type="optical",
):
    """Returns a microfluidic H-junction.

    A horizontal main channel with two vertical branches extending
    up and down from the center. Optionally adds circular reservoirs
    at the four endpoints.

    Args:
        main_width: width of the main horizontal channel.
        branch_width: width of the vertical branch channels.
        main_length: total length of the main channel.
        branch_length: length of each vertical branch.
        reservoir_radius: radius of circular reservoirs at endpoints (0 to disable).
        n_reservoir_points: number of polygon points for reservoir circles.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A cross: a main channel with branches up and down from its middle.
    """
    return _junction(
        "h_junction",
        main_width,
        branch_width,
        main_length,
        branch_length,
        reservoir_radius,
        n_reservoir_points,
        layer,
        port_type,
        (1, -1),
    )
