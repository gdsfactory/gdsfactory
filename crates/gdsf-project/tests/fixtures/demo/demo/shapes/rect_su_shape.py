import gdsfactory as gf
from gdsfactory.component_functions._geometry import clockwise
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def rect_su_shape(
    L1=10.0, L2=10.0, L3=20.0, width=1.0, layer="WG", port_type="electrical"
):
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
    return cf.rect_su_shape(
        L1=L1,
        L2=L2,
        L3=L3,
        width=width,
        layer=layer,
        port_type=port_type,
        rectangle="rectangle",
    )
