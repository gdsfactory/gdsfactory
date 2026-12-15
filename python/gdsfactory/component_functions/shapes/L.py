"""shapes.L: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["L"]


def L(
    width: float = 1.0,
    size: tuple[float, float] = (10.0, 20.0),
    layer: gt.LayerSpec = "MTOP",
    port_type: str = "electrical",
) -> gf.Component:
    """Generates an 'L' geometry with ports on both ends.

    Based on phidl.

    Args:
        width: of the line.
        size: length and height of the base.
        layer: spec.
        port_type: for port.

    Notes:
        An L: a `size[0]` arm and a `size[1]` arm meeting at the origin, ports at
        their ends (`e1` up, `e2` right).
    """
    c = gf.Component("L")
    lay = get_layer(layer)
    w = width / 2
    s1, s2 = size
    c.add_polygon([(-w, -w), (s1, -w), (s1, w), (w, w), (w, s2), (-w, s2)], lay)
    electrical_port(c, "e1", 0, s2, 90, width, lay, port_type)
    electrical_port(c, "e2", s1, 0, 0, width, lay, port_type)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
