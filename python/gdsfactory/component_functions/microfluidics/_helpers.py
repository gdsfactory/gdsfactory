"""microfluidics._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import numpy as np

from gdsfactory.component_functions._geometry import clockwise
from gdsfactory.component_functions.layers import get_layer


def _ports(c, lay, ports, port_type):
    """Adds `ports` — `(x, y, angle, width)` — named in clockwise order."""
    if not port_type:
        return
    prefix = "o" if port_type == "optical" else "e"
    for index, (x, y, angle, width) in enumerate(clockwise(ports)):
        c.add_port(f"{prefix}{index + 1}", x, y, angle % 360, gf.rect(lay, width))


def _reservoirs(c, lay, centres, radius, n_points):
    if radius <= 0:
        return
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    for cx, cy in centres:
        c.add_polygon(
            list(
                zip(
                    (cx + radius * np.cos(angles)).tolist(),
                    (cy + radius * np.sin(angles)).tolist(),
                )
            ),
            lay,
        )


def _junction(
    name,
    main_width,
    branch_width,
    main_length,
    branch_length,
    reservoir_radius,
    n_reservoir_points,
    layer,
    port_type,
    branches,
):
    """A main channel centred on the origin with branches up (`branches`
    including 1) and down (-1)."""
    c = gf.Component(name)
    lay = get_layer(layer)
    mhw, bhw, half = main_width / 2, branch_width / 2, main_length / 2
    c.add_rectangle(lay, -half, -mhw, half, mhw)
    ends = [(-half, 0), (half, 0)]
    ports = [(-half, 0, 180, main_width), (half, 0, 0, main_width)]
    for sign in branches:
        y0, y1 = sign * mhw, sign * (mhw + branch_length)
        c.add_rectangle(lay, -bhw, min(y0, y1), bhw, max(y0, y1))
        ends.append((0, y1))
        ports.append((0, y1, 90 if sign > 0 else 270, branch_width))
    _reservoirs(c, lay, ends, reservoir_radius, n_reservoir_points)
    _ports(c, lay, ports, port_type)
    return c
