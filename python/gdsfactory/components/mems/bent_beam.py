import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box
import gdsfactory.component_functions as cf


@gf.cell
def bent_beam(
    beam_width=1.0,
    beam_length=40.0,
    bend_angle=170.0,
    anchor_width=5.0,
    anchor_length=5.0,
    layer="WG",
    port_type="electrical",
):
    """Returns a V-shaped bent beam thermal actuator.

    Two straight beam segments meeting at an apex that points upward,
    with anchor pads at both ends.

    Args:
        beam_width: width of the beam.
        beam_length: length of each beam segment (center-line).
        bend_angle: angle between the two beam segments in degrees.
        anchor_width: width (vertical) of each anchor pad.
        anchor_length: length (horizontal) of each anchor pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A chevron: two `beam_length` arms meeting at `bend_angle` above the
        origin, between two anchors.
    """
    return cf.bent_beam(
        beam_width=beam_width,
        beam_length=beam_length,
        bend_angle=bend_angle,
        anchor_width=anchor_width,
        anchor_length=anchor_length,
        layer=layer,
        port_type=port_type,
    )
