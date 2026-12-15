"""superconductors.optimal_90deg: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["optimal_90deg"]


def optimal_90deg(
    width: float = 100.0,
    num_pts: int = 15,
    length_adjust: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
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
    c = gf.Component("optimal_90deg")
    lay = get_layer(layer)
    a = 2 * width
    v = np.logspace(-length_adjust, length_adjust, num_pts)
    xi = (
        a
        / 2.0
        * ((1 + 2 / np.pi * np.arcsinh(1 / v)) + 1j * (1 + 2 / np.pi * np.arcsinh(v)))
    )
    xpts, ypts = list(np.real(xi)), list(np.imag(xi))
    d = 2 * xpts[0]
    xpts += [width, 0, 0, d, d, xpts[0]]
    ypts += [d, d, 0, 0, width, ypts[0]]
    c.add_polygon(list(zip(map(float, xpts), map(float, ypts))), lay)
    electrical_port(c, "e1", float(a / 4), float(d), 90, a / 2, lay)
    electrical_port(c, "e2", float(d), float(a / 4), 0, a / 2, lay)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
