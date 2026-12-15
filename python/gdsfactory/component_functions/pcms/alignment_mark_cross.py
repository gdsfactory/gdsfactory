"""pcms.alignment_mark_cross: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["alignment_mark_cross"]


def alignment_mark_cross(
    arm_width: float = 2.0,
    arm_length: float = 20.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "",
) -> gf.Component:
    """Custom alignment cross mark for lithography alignment.

    Creates a cross shape centered at the origin composed of two
    overlapping rectangles (horizontal and vertical arms).

    Args:
        arm_width: Width of each arm in um.
        arm_length: Length of each arm in um (full extent from tip to tip is 2 * arm_length).
        layer: Layer specification for the cross geometry.
        port_type: Optional port type. If provided, ports are added at the four arm tips.

    Notes:
        A cross of two `arm_width` bars reaching `arm_length` from the origin;
        with a `port_type`, a port at each arm's end (`o1` west, `o2` east, `o3`
        south, `o4` north).
    """
    c = gf.Component("alignment_mark_cross")
    lay = get_layer(layer)
    hw = arm_width / 2
    c.add_polygon(
        [(-arm_length, -hw), (arm_length, -hw), (arm_length, hw), (-arm_length, hw)],
        lay,
    )
    c.add_polygon(
        [(-hw, -arm_length), (hw, -arm_length), (hw, arm_length), (-hw, arm_length)],
        lay,
    )
    if port_type:
        profile = gf.rect(lay, arm_width)
        for name, x, y, angle in (
            ("o1", -arm_length, 0, 180),
            ("o2", arm_length, 0, 0),
            ("o3", 0, -arm_length, 270),
            ("o4", 0, arm_length, 90),
        ):
            c.add_port(name, x, y, angle, profile)
    return c
