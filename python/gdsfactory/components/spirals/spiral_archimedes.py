import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta
import gdsfactory.component_functions as cf


@gf.cell
def spiral_archimedes(
    width=1.0, n_turns=5, separation=2.0, angle_resolution=2.0, layer="WG"
):
    """Returns an Archimedes spiral: r = (separation + width) / (2 * pi) * theta.

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        separation: gap between adjacent traces.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        An Archimedean spiral of `n_turns`, its turns `separation` apart,
        trimmed at the centre where the inner edge would cross itself.
    """
    return cf.spiral_archimedes(
        width=width,
        n_turns=n_turns,
        separation=separation,
        angle_resolution=angle_resolution,
        layer=layer,
    )
