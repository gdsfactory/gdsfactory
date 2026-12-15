import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def optimal_step(
    start_width=10,
    end_width=22,
    num_pts=50,
    width_tol=0.001,
    anticrowding_factor=1.2,
    symmetric=False,
    layer=(1, 0),
):
    """Returns an optimally-rounded step geometry.

    Args:
        start_width: Width of the connector on the left end of the step.
        end_width: Width of the connector on the right end of the step.
        num_pts: number of points comprising the entire step geometry.
        width_tol: Point at which to terminate the calculation of the optimal step
        anticrowding_factor: Factor to reduce current crowding by elongating the structure and reducing the curvature
        symmetric: If True, adds a mirrored copy of the step across the x-axis to the geometry and adjusts the width of the ports.
        layer: layer spec to put polygon geometry on.

    based on phidl.geometry
    Optimal structure from <https://doi.org/10.1103/PhysRevB.84.174510>
    Clem, J., & Berggren, K. (2011). Geometry-dependent critical currents in
    superconducting nanocircuits. Physical Review B, 84(17), 1-27.

    Notes:
        An optimally-rounded step from `start_width` to `end_width` (Clem &
        Berggren): the parametric curve of the current-crowding-free transition,
        with its endpoints found by inverting the curve.
    """
    return cf.optimal_step(
        start_width=start_width,
        end_width=end_width,
        num_pts=num_pts,
        width_tol=width_tol,
        anticrowding_factor=anticrowding_factor,
        symmetric=symmetric,
        layer=layer,
    )
