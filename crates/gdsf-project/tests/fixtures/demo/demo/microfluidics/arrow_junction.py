import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.microfluidics._helpers import _ports, _reservoirs
import gdsfactory.component_functions as cf


@gf.cell
def arrow_junction(
    main_width=1.0,
    branch_width=1.0,
    main_length=20.0,
    branch_length=10.0,
    branch_angle=35.0,
    reservoir_radius=0.0,
    n_reservoir_points=64,
    layer="WG",
    port_type="optical",
):
    """Returns a microfluidic arrow (Y) junction.

    A main horizontal channel on the right side with two angled branches
    diverging to the left at +/- branch_angle from horizontal. The
    junction point is at the origin.

    Args:
        main_width: width of the main horizontal channel.
        branch_width: width of each angled branch channel.
        main_length: length of the main channel (extends to the right).
        branch_length: length of each angled branch.
        branch_angle: angle of each branch from horizontal (degrees).
        reservoir_radius: radius of circular reservoirs at endpoints (0 to disable).
        n_reservoir_points: number of polygon points for reservoir circles.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        An arrow: a main channel east of the origin and two branches back
        west from it at `branch_angle` up and down.
    """
    return cf.arrow_junction(
        main_width=main_width,
        branch_width=branch_width,
        main_length=main_length,
        branch_length=branch_length,
        branch_angle=branch_angle,
        reservoir_radius=reservoir_radius,
        n_reservoir_points=n_reservoir_points,
        layer=layer,
        port_type=port_type,
    )
