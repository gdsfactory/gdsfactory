import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.spirals._helpers import _edges, _polygon, _theta
import gdsfactory.component_functions as cf


@gf.cell
def spiral_fermat(width=1.0, n_turns=5, a=5.0, angle_resolution=2.0, layer="WG"):
    """Returns a Fermat spiral: r = a * sqrt(theta).

    Args:
        width: width of the spiral trace.
        n_turns: number of turns.
        a: scaling factor.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A Fermat spiral, `r = a sqrt(theta)`, of `n_turns`.
    """
    return cf.spiral_fermat(
        width=width,
        n_turns=n_turns,
        a=a,
        angle_resolution=angle_resolution,
        layer=layer,
    )
