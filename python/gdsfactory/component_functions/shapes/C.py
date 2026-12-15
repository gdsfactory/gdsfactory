"""shapes.C: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["C"]


def C(
    width: float = 1.0,
    size: tuple[float, float] = (10.0, 20.0),
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
    """C geometry with ports on both ends.

    based on phidl.

    Args:
        width: of the line.
        size: length and height of the base.
        layer: layer spec.
        port_type: optical or electrical.

    ```text
         ______
        |       o1
        |   ___
        |  |
        |  |___
        ||<---> size[0]
        |______ o2
    ```

    Notes:
        A C: two arms `size[0]` long joined by a `size[1]` spine, ports at the
        arm ends (`o1` top, `o2` bottom).
    """
    c = gf.Component("C")
    lay = get_layer(layer)
    w = width / 2
    s1, s2 = size
    c.add_polygon(
        [
            (-w, -w),
            (s1, -w),
            (s1, w),
            (w, w),
            (w, s2 - w),
            (s1, s2 - w),
            (s1, s2 + w),
            (-w, s2 + w),
        ],
        lay,
    )
    electrical_port(c, "o1", s1, s2, 0, width, lay, port_type)
    electrical_port(c, "o2", s1, 0, 0, width, lay, port_type)
    c.add_pin("o1", ["o1"])
    c.add_pin("o2", ["o2"])
    return c
