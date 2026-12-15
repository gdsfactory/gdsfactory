"""mems.doubly_clamped_beam: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.mems._helpers import _beam_between_anchors


def doubly_clamped_beam(
    beam_width=1.0,
    beam_length=30.0,
    anchor_width=5.0,
    anchor_length=5.0,
    layer="WG",
    port_type="electrical",
):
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
