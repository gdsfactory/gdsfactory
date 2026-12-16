"""shapes.rect_su_shape: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import clockwise
from gdsfactory.component_functions.layers import get_layer

__all__ = ["rect_su_shape"]


def rect_su_shape(
    L1: float = 10.0,
    L2: float = 10.0,
    L3: float = 20.0,
    width: float = 1.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a rectangular S- or U-shaped routing structure.

    The shape consists of three connected rectangular segments forming
    an S or U pattern. Positive and negative values of L1, L2, L3
    produce different orientations (S-shape, U-shape, etc.).

    Args:
        L1: length of first vertical segment.
        L2: length of horizontal segment.
        L3: length of second vertical segment.
        width: width of all segments.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        An S or U of three `width` segments: up `L1`, across `L2`, up `L3`,
        with electrical ports at the two ends when all three are positive.
    """
    c = gf.Component("rect_su_shape")
    lay = get_layer(layer)
    w = width / 2
    if L1 >= 0 and L2 >= 0 and L3 >= 0:
        c.add_polygon(
            [
                (-w, 0),
                (w, 0),
                (w, L1),
                (L2 + w, L1),
                (L2 + w, L1 + L3),
                (L2 - w, L1 + L3),
                (L2 - w, L1 + width),
                (-w, L1 + width),
            ],
            lay,
        )
        profile = gf.rect(lay, width)
        ports = [(0, 0, 270), (L2, L1 + L3, 90)]
        for index, (x, y, angle) in enumerate(clockwise(ports)):
            c.add_port(f"e{index + 1}", x, y, angle, profile, port_type=port_type)
        c.add_pin("e1", ["e1"])
        c.add_pin("e2", ["e2"])
        return c
    r1 = c << gf.get_cell(rectangle)(size=(width, abs(L1)), layer=layer)
    r1.center = (0, 0)
    r2 = c << gf.get_cell(rectangle)(size=(abs(L2), width), layer=layer)
    r2.xmin = -w
    if L1 >= 0:
        r2.ymin = abs(L1) / 2 - w
    else:
        r2.ymax = -abs(L1) / 2 + w
    r3 = c << gf.get_cell(rectangle)(size=(width, abs(L3)), layer=layer)
    if L2 >= 0:
        r3.xmin = abs(L2) - w
    else:
        r3.xmax = -abs(L2) + w
    if L3 >= 0:
        r3.ymin = r2.ymin
    else:
        r3.ymax = r2.ymax
    return c
