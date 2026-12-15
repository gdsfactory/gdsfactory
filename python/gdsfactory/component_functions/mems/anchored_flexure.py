"""mems.anchored_flexure: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.mems._helpers import _beam_between_anchors

__all__ = ["anchored_flexure"]


def anchored_flexure(
    hinge_width: float = 0.3,
    hinge_length: float = 5.0,
    pad_width: float = 10.0,
    pad_length: float = 10.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> "gf.Component":
    """Returns a flexure hinge between two pads.

    Two rectangular pads connected by a thin hinge, all centered vertically.

    Args:
        hinge_width: width of the thin flexure hinge.
        hinge_length: length of the hinge connecting the two pads.
        pad_width: width (vertical) of each pad.
        pad_length: length (horizontal) of each pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        Two pads joined by a thin hinge, centred on the origin.
    """
    return _beam_between_anchors(
        "anchored_flexure",
        hinge_width,
        hinge_length,
        pad_width,
        pad_length,
        layer,
        port_type=port_type,
    )
