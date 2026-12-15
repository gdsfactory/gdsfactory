import gdsfactory as gf
from gdsfactory.component_functions.mems._helpers import _beam_between_anchors
import gdsfactory.component_functions as cf


@gf.cell
def anchored_flexure(
    hinge_width=0.3,
    hinge_length=5.0,
    pad_width=10.0,
    pad_length=10.0,
    layer="WG",
    port_type="electrical",
):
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
    return cf.anchored_flexure(
        hinge_width=hinge_width,
        hinge_length=hinge_length,
        pad_width=pad_width,
        pad_length=pad_length,
        layer=layer,
        port_type=port_type,
    )
