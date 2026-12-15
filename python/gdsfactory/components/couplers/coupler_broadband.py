import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler-broadband")
def coupler_broadband(
    w_sc=0.5,
    gap_sc=0.2,
    w_top=0.6,
    gap_pc=0.3,
    legnth_taper=1.0,
    length_coupler_straight=12.4,
    lenght_coupler_big_gap=4.7,
    radius=10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend="bend_euler",
    coupler_straight="coupler_straight",
):
    """Returns broadband coupler component.

    <https://docs.flexcompute.com/projects/tidy3d/en/latest/notebooks/BroadbandDirectionalCoupler.html>
    proposed in Zeqin Lu, Han Yun, Yun Wang, Zhitian Chen, Fan Zhang, Nicolas A. F. Jaeger, and Lukas Chrostowski,
    "Broadband silicon photonic directional coupler using asymmetric-waveguide based phase control,"
    Opt. Express 23, 3795-3808 (2015), DOI: 10.1364/OE.23.003795.

    Args:
        w_sc: width of waveguides in the symmetric coupler section.
        gap_sc: gap size between the waveguides in the symmetric coupler section.
        w_top: width of the top waveguide in the phase control section.
        gap_pc: gap size in the phase control section.
        legnth_taper: length of the tapers.
        length_coupler_straight: optimal L_1 from the 3d fdtd analysis.
        lenght_coupler_big_gap: optimal L_2 from the 3d fdtd analysis.
        radius: bend radius.
        cross_section: cross_section of the waveguides.
        bend: bend factory.
        coupler_straight: coupler_straight factory.

    Notes:
        A broadband directional coupler: two `coupler_straight`s either side of
        a phase-control section where the top guide widens to `w_top` and the
        gap opens to `gap_pc`, with Euler bends fanning out at both ends.
        gdsfactory9's parameter names (typos included) are kept; its bend and
        coupler are components, here the demo's `bend_euler` and
        `coupler_straight`.
    """
    return cf.coupler_broadband(
        w_sc=w_sc,
        gap_sc=gap_sc,
        w_top=w_top,
        gap_pc=gap_pc,
        legnth_taper=legnth_taper,
        length_coupler_straight=length_coupler_straight,
        lenght_coupler_big_gap=lenght_coupler_big_gap,
        radius=radius,
        cross_section=cross_section,
        bend=bend,
        coupler_straight=coupler_straight,
    )
