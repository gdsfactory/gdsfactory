"""mems.folded_spring: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box

__all__ = ["folded_spring"]


def folded_spring(
    beam_width: float = 0.5,
    beam_length: float = 20.0,
    n_folds: int = 4,
    fold_gap: float = 1.0,
    anchor_width: float = 5.0,
    anchor_length: float = 3.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
    """Returns a folded flexure spring (serpentine meander).

    Alternating horizontal beams connected at their ends forming a
    serpentine pattern. Starts at a bottom anchor and ends at a top anchor.

    Args:
        beam_width: width of each beam segment.
        beam_length: length of each horizontal beam segment.
        n_folds: number of horizontal beam segments.
        fold_gap: vertical gap between adjacent beams.
        anchor_width: width (horizontal) of the anchor pads.
        anchor_length: length (vertical) of the anchor pads.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A serpentine of `n_folds` beams from an anchor below the origin (`e1`)
        to an anchor on top (`e2`).
    """
    c = gf.Component("folded_spring")
    lay = get_layer(layer)
    _box(c, lay, -anchor_width / 2, -anchor_length, anchor_width / 2, 0)
    y = 0.0
    for i in range(n_folds):
        top = y + beam_width
        _box(c, lay, 0, y, beam_length, top)
        if i < n_folds - 1:
            x0 = beam_length - beam_width if i % 2 == 0 else 0
            _box(c, lay, x0, top, x0 + beam_width, top + fold_gap)
        y += beam_width + fold_gap
    top_y = y - fold_gap
    anchor_x = beam_length if (n_folds - 1) % 2 == 0 else 0.0
    _box(
        c,
        lay,
        anchor_x - anchor_width / 2,
        top_y,
        anchor_x + anchor_width / 2,
        top_y + anchor_length,
    )
    electrical_port(c, "e1", 0, -anchor_length, 270, anchor_width, lay, port_type)
    electrical_port(
        c, "e2", anchor_x, top_y + anchor_length, 90, anchor_width, lay, port_type
    )
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
