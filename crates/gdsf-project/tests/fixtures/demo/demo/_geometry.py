"""Re-export of the SDK's geometry helpers.

The helpers moved to `gdsfactory.component_functions`; this keeps `demo._geometry`
working for the demo's cells.
"""

from gdsfactory.component_functions._geometry import (
    BEND_POINTS_DISTANCE,
    Counter,
    MAX_DEGREES_PER_BEND_POINT,
    add_clockwise,
    arc,
    auto_rename_ports,
    bend_npoints,
    bezier,
    clockwise,
    electrical_port,
    euler,
    gf,
    join,
    linspace,
    math,
    np,
    path_length,
    port_orientation,
    rename_clockwise_key,
    rotate,
    sequence,
    straight_points,
    sweep,
    sweep_varying,
    topic,
    transition_adiabatic,
    transition_sweep,
)
