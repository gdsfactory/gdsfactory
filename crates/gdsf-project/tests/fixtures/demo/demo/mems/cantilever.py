import gdsfactory as gf
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box
import gdsfactory.component_functions as cf


@gf.cell
def cantilever(
    beam_width=2.0,
    beam_length=20.0,
    anchor_width=5.0,
    anchor_length=5.0,
    layer="WG",
    port_type="electrical",
):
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
    return cf.cantilever(
        beam_width=beam_width,
        beam_length=beam_length,
        anchor_width=anchor_width,
        anchor_length=anchor_length,
        layer=layer,
        port_type=port_type,
    )
