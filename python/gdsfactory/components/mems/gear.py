import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def gear(
    n_teeth=20,
    module_size=2.0,
    pressure_angle=20.0,
    hub_radius=0.0,
    hub_hole_radius=0.0,
    layer="WG",
):
    """Returns a gear with simplified trapezoidal teeth.

    Args:
        n_teeth: number of teeth.
        module_size: gear module (pitch diameter / number of teeth).
        pressure_angle: pressure angle in degrees.
        hub_radius: radius of the central hub disc. Defaults to root_radius * 0.6.
        hub_hole_radius: radius of a center hole (0 to disable).
        layer: layer spec.

    Notes:
        A spur gear of `n_teeth` trapezoidal teeth over a hub disk (`hub_radius`
        0 means 0.6 of the root radius).
    """
    return cf.gear(
        n_teeth=n_teeth,
        module_size=module_size,
        pressure_angle=pressure_angle,
        hub_radius=hub_radius,
        hub_hole_radius=hub_hole_radius,
        layer=layer,
    )
