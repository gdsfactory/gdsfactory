import math
import gdsfactory as gf
from gdsfactory.component_functions._geometry import linspace
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def torus(
    inner_radius=5.0,
    outer_radius=10.0,
    start_angle=0.0,
    end_angle=360.0,
    angle_resolution=2.5,
    layer="WG",
    port_type=None,
):
    """Returns a torus (annular sector / ring sector) centered at origin.

    Args:
        inner_radius: inner radius.
        outer_radius: outer radius.
        start_angle: start angle in degrees.
        end_angle: end angle in degrees.
        angle_resolution: degrees per arc point.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A ring (or a ring sector) as one polygon: the outer arc, then the inner
        arc back, which closes a full ring with a zero-width seam.
    """
    return cf.torus(
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        start_angle=start_angle,
        end_angle=end_angle,
        angle_resolution=angle_resolution,
        layer=layer,
        port_type=port_type,
    )
