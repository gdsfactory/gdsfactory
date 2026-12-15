"""mems._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer


def _box(c: gf.Component, lay: Any, x0: float, y0: float, x1: float, y1: float) -> None:
    """A rectangle between two corners, in any order."""
    c.add_rectangle(lay, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _beam_between_anchors(
    name: str,
    beam_width: Any,
    beam_length: Any,
    anchor_width: Any,
    anchor_length: Any,
    layer: "gt.LayerSpec",
    port_type: str = "electrical",
) -> gf.Component:
    """A `beam_width` beam between two anchors, centred on the origin, ports
    `e1` west and `e2` east."""
    c = gf.Component(name)
    lay = get_layer(layer)
    x0 = -(2 * anchor_length + beam_length) / 2
    x1, x2, x3 = (
        x0 + anchor_length,
        x0 + anchor_length + beam_length,
        x0 + 2 * anchor_length + beam_length,
    )
    _box(c, lay, x0, -anchor_width / 2, x1, anchor_width / 2)
    _box(c, lay, x1, -beam_width / 2, x2, beam_width / 2)
    _box(c, lay, x2, -anchor_width / 2, x3, anchor_width / 2)
    electrical_port(c, "e1", x0, 0, 180, anchor_width, lay, port_type=port_type)
    electrical_port(c, "e2", x3, 0, 0, anchor_width, lay, port_type=port_type)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
