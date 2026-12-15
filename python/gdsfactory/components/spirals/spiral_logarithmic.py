import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta
import gdsfactory.component_functions as cf


@gf.cell
def spiral_logarithmic(
    width=0.5, n_turns=4, a=1.0, b=0.1, angle_resolution=2.0, layer="WG"
):
    """Returns a logarithmic spiral: r = a * exp(b * theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: initial radius scaling factor.
        b: growth rate.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A logarithmic spiral, `r = a exp(b theta)`, of `n_turns`.
    """
    return cf.spiral_logarithmic(
        width=width,
        n_turns=n_turns,
        a=a,
        b=b,
        angle_resolution=angle_resolution,
        layer=layer,
    )
