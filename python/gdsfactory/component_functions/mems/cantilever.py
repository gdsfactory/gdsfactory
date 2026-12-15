"""mems.cantilever: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box

__all__ = ["cantilever"]


def cantilever(
    beam_width: float = 2.0,
    beam_length: float = 20.0,
    anchor_width: float = 5.0,
    anchor_length: float = 5.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
    """Returns a simple cantilever beam with an anchor.

    A rectangular anchor on the left with a thinner beam extending to the right.

    Args:
        beam_width: width of the cantilever beam.
        beam_length: length of the cantilever beam.
        anchor_width: width (vertical) of the anchor pad.
        anchor_length: length (horizontal) of the anchor pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A beam reaching east from an anchor at the origin; ports `e1` at the
        anchor and `e2` at the free tip.
    """
    c = gf.Component("cantilever")
    lay = get_layer(layer)
    _box(c, lay, 0, -anchor_width / 2, anchor_length, anchor_width / 2)
    _box(
        c,
        lay,
        anchor_length,
        -beam_width / 2,
        anchor_length + beam_length,
        beam_width / 2,
    )
    electrical_port(c, "e1", 0, 0, 180, anchor_width, lay, port_type)
    electrical_port(
        c, "e2", anchor_length + beam_length, 0, 0, beam_width, lay, port_type
    )
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
