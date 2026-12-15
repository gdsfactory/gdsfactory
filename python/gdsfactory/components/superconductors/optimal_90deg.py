import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def optimal_90deg(width=100.0, num_pts=15, length_adjust=1.0, layer="WG"):
    """Returns optimally-rounded 90 degree bend that is sharp on the outer corner.

    Args:
        width: Width of the ports on either side of the bend.
        num_pts: The number of points comprising the curved section of the bend.
        length_adjust: Adjusts the length of the non-curved portion of the bend.
        layer: Specific layer(s) to put polygon geometry on.

    Notes:
        Optimal structure from <https://doi.org/10.1103/PhysRevB.84.174510>
        Clem, J., & Berggren, K. (2011). Geometry-dependent critical currents in
        superconducting nanocircuits. Physical Review B, 84(17), 1-27.

    Notes:
        A 90-degree bend of `width` whose inner corner follows the optimal
        curve, ports `e1` north and `e2` east.
    """
    return cf.optimal_90deg(
        width=width, num_pts=num_pts, length_adjust=length_adjust, layer=layer
    )
