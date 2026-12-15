"""microfluidics.arrow_junction: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.microfluidics._helpers import _ports, _reservoirs

__all__ = ["arrow_junction"]


def arrow_junction(
    main_width: float = 1.0,
    branch_width: float = 1.0,
    main_length: float = 20.0,
    branch_length: float = 10.0,
    branch_angle: float = 35.0,
    reservoir_radius: float = 0.0,
    n_reservoir_points: int = 64,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "optical",
) -> gf.Component:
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
    c = gf.Component("arrow_junction")
    lay = get_layer(layer)
    mhw, bhw = main_width / 2, branch_width / 2
    angle = np.radians(branch_angle)
    c.add_rectangle(lay, 0, -mhw, main_length, mhw)
    for sign in (1, -1):
        dx, dy = -np.cos(sign * angle), np.sin(sign * angle)
        nx, ny = -dy, dx
        x1, y1 = branch_length * dx, branch_length * dy
        c.add_polygon(
            [
                (float(bhw * nx), float(bhw * ny)),
                (float(-bhw * nx), float(-bhw * ny)),
                (float(x1 - bhw * nx), float(y1 - bhw * ny)),
                (float(x1 + bhw * nx), float(y1 + bhw * ny)),
            ],
            lay,
        )
    end_x, end_y = (
        float(-branch_length * np.cos(angle)),
        float(branch_length * np.sin(angle)),
    )
    _reservoirs(
        c,
        lay,
        [(main_length, 0), (end_x, end_y), (end_x, -end_y)],
        reservoir_radius,
        n_reservoir_points,
    )
    _ports(
        c,
        lay,
        [
            (main_length, 0, 0, main_width),
            (end_x, end_y, 180 + branch_angle, branch_width),
            (end_x, -end_y, 180 - branch_angle, branch_width),
        ],
        port_type,
    )
    return c
