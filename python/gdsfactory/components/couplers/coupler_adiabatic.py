import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_s import bezier
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.tapers.taper import taper
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler")
def coupler_adiabatic(
    length1=20.0,
    length2=50.0,
    length3=30.0,
    wg_sep=1.0,
    input_wg_sep=3.0,
    output_wg_sep=3.0,
    dw=0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns 50/50 adiabatic coupler.

    Design based on asymmetric adiabatic 3dB coupler designs, such as those.
    - <https://doi.org/10.1364/CLEO.2010.CThAA2>,
    - <https://doi.org/10.1364/CLEO_SI.2017.SF1I.5>
    - <https://doi.org/10.1364/CLEO_SI.2018.STh4B.4>

    The input S-bends bring two unequal-width waveguides together. A pair
    of tapers returns them to the nominal width at a constant edge gap,
    then the output S-bends separate them.

    Args:
        length1: Horizontal length of the input S-bends.
        length2: Length of the coupling tapers.
        length3: Horizontal length of the output S-bends.
        wg_sep: Edge-to-edge gap in the coupling region.
        input_wg_sep: Edge-to-edge gap at the input ports.
        output_wg_sep: Edge-to-edge gap at the output ports.
        dw: Width offset added to the upper input arm and subtracted from the lower one.
        cross_section: Cross-section specification for the nominal waveguide.

    Notes:
        All lengths and gaps are in micrometres.
    """
    return cf.coupler_adiabatic(
        length1=length1,
        length2=length2,
        length3=length3,
        wg_sep=wg_sep,
        input_wg_sep=input_wg_sep,
        output_wg_sep=output_wg_sep,
        dw=dw,
        cross_section=cross_section,
        bezier="bezier",
        coupler_straight="coupler_straight",
        taper="taper",
    )
