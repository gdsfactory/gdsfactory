import math
import gdsfactory as gf
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def circle_wave(
    radius=10.0, amplitude=1.0, n_oscillations=8, angle_resolution=1.0, layer="WG"
):
    """Returns a circle with a sinusoidal boundary variation.

    The boundary radius varies as r(theta) = radius + amplitude * sin(n * theta).

    Args:
        radius: mean radius.
        amplitude: amplitude of sinusoidal modulation.
        n_oscillations: number of oscillations around the boundary.
        angle_resolution: degrees per point.
        layer: layer spec.

    Notes:
        A circle whose radius ripples `n_oscillations` times around it.
    """
    return cf.circle_wave(
        radius=radius,
        amplitude=amplitude,
        n_oscillations=n_oscillations,
        angle_resolution=angle_resolution,
        layer=layer,
    )
