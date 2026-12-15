"""shapes.rect_taper: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["rect_taper"]


def rect_taper(
    rect_width: float = 1.0,
    rect_length: float = 10.0,
    taper_length: float = 5.0,
    taper_width: float = 4.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "optical",
) -> gf.Component:
    """Returns a rectangle connected to a linear taper.

    The rectangle of width rect_width and length rect_length is connected
    on the right to a taper that linearly expands from rect_width to
    taper_width over taper_length.

    Args:
        rect_width: width of the rectangular section.
        rect_length: length of the rectangular section.
        taper_length: length of the taper section.
        taper_width: end width of the taper.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A `rect_width` bar `rect_length` long that tapers to `taper_width` over
        `taper_length`; optical ports `o1` west and `o2` east.
    """
    c = gf.Component("rect_taper")
    lay = get_layer(layer)
    hw, tw = rect_width / 2, taper_width / 2
    total = rect_length + taper_length
    c.add_polygon(
        [
            (0, -hw),
            (rect_length, -hw),
            (total, -tw),
            (total, tw),
            (rect_length, hw),
            (0, hw),
        ],
        lay,
    )
    c.add_port("o1", 0, 0, 180, gf.rect(lay, rect_width), port_type=port_type)
    c.add_port("o2", total, 0, 0, gf.rect(lay, taper_width), port_type=port_type)
    return c
