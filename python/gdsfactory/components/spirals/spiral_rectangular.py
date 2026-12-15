import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def spiral_rectangular(n_turns=4, width=1.0, start_length=10.0, pitch=3.0, layer="WG"):
    """Returns a rectangular/Manhattan spiral as a polygon.

    Each segment grows by pitch per half-turn, building an expanding
    rectangular spiral. The outline is created with the given width offset.

    Args:
        n_turns: number of full turns.
        width: width of the spiral trace.
        start_length: initial segment length.
        pitch: spacing between adjacent turns (center-to-center).
        layer: layer spec.

    Notes:
        A rectangular spiral out from the origin: right, up, left, down, each
        pair of segments `pitch` longer than the last.
    """
    return cf.spiral_rectangular(
        n_turns=n_turns,
        width=width,
        start_length=start_length,
        pitch=pitch,
        layer=layer,
    )
