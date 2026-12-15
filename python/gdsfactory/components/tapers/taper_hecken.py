import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.tapers.taper_hecken import (
    _microstrip_Z,
    _microstrip_Z_with_Lk,
    _microstrip_v_with_Lk,
    _find_microstrip_wire_width,
    _G,
)


@gf.cell(symbol="taper")
def taper_hecken(
    length=200,
    B=4.0091,
    dielectric_thickness=0.25,
    eps_r=2,
    Lk_per_sq=2.5e-10,
    Z1=50,
    Z2=100,
    width1=0.0,
    width2=0.0,
    num_pts=100,
    layer="WG",
):
    """Creates a Hecken-tapered microstrip.

    Args:
        length: Length of the microstrip.
        B: Controls the intensity of the taper.
        dielectric_thickness: Thickness of the substrate.
        eps_r: Dielectric constant of the substrate.
        Lk_per_sq: Kinetic inductance per square of the microstrip.
        Z1: Impedance of the left side region of the microstrip.
        Z2: Impedance of the right side region of the microstrip.
        width1: Width of the left side of the microstrip.
        width2: Width of the right side of the microstrip.
        num_pts: Number of points comprising the curve of the entire microstrip.
        layer: Specific layer(s) to put polygon geometry on.

    Returns:
        Component containing a Hecken-tapered microstrip.

    Notes:
        A Hecken-tapered microstrip matching `Z1` to `Z2` over `length`; the
        width profile follows the Hecken impedance taper, corrected for the
        microstrip's varying velocity. `width1`/`width2` fix the ends' widths
        instead of their impedances.
    """
    return cf.taper_hecken(
        length=length,
        B=B,
        dielectric_thickness=dielectric_thickness,
        eps_r=eps_r,
        Lk_per_sq=Lk_per_sq,
        Z1=Z1,
        Z2=Z2,
        width1=width1,
        width2=width2,
        num_pts=num_pts,
        layer=layer,
    )
