"""mems.bent_beam: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box

__all__ = ["bent_beam"]


def bent_beam(
    beam_width: float = 1.0,
    beam_length: float = 40.0,
    bend_angle: float = 170.0,
    anchor_width: float = 5.0,
    anchor_length: float = 5.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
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
    c = gf.Component("bent_beam")
    lay = get_layer(layer)
    half_angle = np.radians((180.0 - bend_angle) / 2.0)
    dx, dy = beam_length * np.cos(half_angle), beam_length * np.sin(half_angle)
    left = np.array([dx, dy]) / np.linalg.norm([dx, dy])
    right = np.array([dx, -dy]) / np.linalg.norm([dx, -dy])
    left_norm, right_norm = (
        np.array([-left[1], left[0]]),
        np.array([-right[1], right[0]]),
    )
    hw = beam_width / 2
    start, apex, end = np.array([-dx, 0.0]), np.array([0.0, dy]), np.array([dx, 0.0])
    points = [
        start + left_norm * hw,
        apex + left_norm * hw,
        apex + right_norm * hw,
        end + right_norm * hw,
        end - right_norm * hw,
        apex - right_norm * hw,
        apex - left_norm * hw,
        start - left_norm * hw,
    ]
    c.add_polygon([tuple(p.tolist()) for p in points], lay)
    _box(c, lay, -dx - anchor_length, -anchor_width / 2, -dx, anchor_width / 2)
    _box(c, lay, dx, -anchor_width / 2, dx + anchor_length, anchor_width / 2)
    electrical_port(c, "e1", -dx - anchor_length, 0, 180, anchor_width, lay, port_type)
    electrical_port(c, "e2", dx + anchor_length, 0, 0, anchor_width, lay, port_type)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
