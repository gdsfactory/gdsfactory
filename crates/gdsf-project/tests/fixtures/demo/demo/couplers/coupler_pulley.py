import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.couplers.coupler_pulley import _cubic_bezier


@gf.cell(symbol="ring-single")
def coupler_pulley(
    radius=10.0,
    ring_width=0.0,
    gap=0.2,
    coupling_angle=60.0,
    wg_length=40.0,
    wg_height=10.0,
    n_segments=128,
    layer="WG",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns a disc or ring with a pulley-coupled waveguide.

    A waveguide wraps symmetrically around the top of a disc/ring
    over coupling_angle degrees. Bezier S-curves (following the CNST
    discPulley construction, eq. 2.22) route the waveguide from the
    coupling arc down to horizontal exits on both sides.

    Args:
        radius: radius of the disc, or outer radius of the ring.
        ring_width: width of the ring annulus. None for a solid disc.
        gap: gap between the waveguide inner edge and the disc/ring.
        coupling_angle: total wrap angle in degrees (symmetric about top).
        wg_length: horizontal half-length of the waveguide from the disc center to the exit end. Controls S-curve extent. Corresponds to CNST parameter L.
        wg_height: vertical drop from disc center to exit waveguide level. Corresponds to CNST parameter H.
        n_segments: number of points for each curved section.
        layer: layer spec for the disc/ring.
        cross_section: cross-section spec for the coupling waveguide.

    Notes:
        A pulley coupler: a disc of `radius` (a ring of `ring_width`, if not 0)
        with a bus wrapping `coupling_angle` of its top, `gap` away, then
        Bezier curves down `wg_height` to straight exits (`o1` west, `o2`
        east).
    """
    return cf.coupler_pulley(
        radius=radius,
        ring_width=ring_width,
        gap=gap,
        coupling_angle=coupling_angle,
        wg_length=wg_length,
        wg_height=wg_height,
        n_segments=n_segments,
        layer=layer,
        cross_section=cross_section,
    )
