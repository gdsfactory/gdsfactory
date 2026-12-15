"""mems.doubly_clamped_beam: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.mems._helpers import _beam_between_anchors

__all__ = ["doubly_clamped_beam"]


def doubly_clamped_beam(
    beam_width: float = 1.0,
    beam_length: float = 30.0,
    anchor_width: float = 5.0,
    anchor_length: float = 5.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> "gf.Component":
    """Returns a doubly clamped beam fixed at both ends.

    Two anchor pads connected by a thin beam, centered at the origin.

    Args:
        beam_width: width of the beam.
        beam_length: length of the beam between the two anchors.
        anchor_width: width (vertical) of each anchor pad.
        anchor_length: length (horizontal) of each anchor pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A beam clamped by an anchor at each end, centred on the origin.
    """
    return _beam_between_anchors(
        "doubly_clamped_beam",
        beam_width,
        beam_length,
        anchor_width,
        anchor_length,
        layer,
        port_type=port_type,
    )
