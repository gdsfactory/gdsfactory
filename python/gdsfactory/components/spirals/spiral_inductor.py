import math
import gdsfactory as gf
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.spirals.spiral_inductor import CHUNK


@gf.cell(symbol="inductor-electrical")
def spiral_inductor(
    width=3.0, pitch=3.0, turns=16, outer_diameter=800, tail=50.0, layer="M1"
):
    """Polygonal spiral inductor.

    Args:
        width: Metal trace width in micrometers.
        pitch:
        turns:
        outer_diameter:
        tail:
        layer:

    Returns:
        Component with 2 RF ports:
          P1  ->  entry terminal  (layer_winding)
          P2  ->  exit terminal   (layer_underpass)

    Notes:
        A spiral inductor: a `tail` lead, `2 * turns` semicircles whose radius
        shrinks by `(pitch + width) / 2` each turn, and a closing `tail`; ports
        `e1` and `e2`.
    """
    return cf.spiral_inductor(
        width=width,
        pitch=pitch,
        turns=turns,
        outer_diameter=outer_diameter,
        tail=tail,
        layer=layer,
    )
