import math
import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def star(inner_radius=5.0, outer_radius=10.0, n_points=5, layer="WG"):
    """Returns a star shape with alternating inner and outer radii.

    Args:
        inner_radius: radius of inner vertices.
        outer_radius: radius of outer vertices.
        n_points: number of star points.
        layer: layer spec.

    Notes:
        A star with `n_points` tips.
    """
    return cf.star(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        n_points=n_points,
        layer=layer,
    )
