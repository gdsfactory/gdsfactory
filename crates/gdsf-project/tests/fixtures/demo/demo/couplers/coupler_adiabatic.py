import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_s import bezier
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip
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

    The coupler comprises five regions:

    1. is the first half of input S-bend where input widths taper by +dw and -dw
    2. is the second half of the S-bend straight with constant, unbalanced widths
    3. is the region where the two asymmetric straights gradually come together
    4. straights taper back to the original width at a fixed distance from one another
    5. is the output S-bend straight.

    Args:
        length1: region that gradually brings the two asymmetric straights together. In this region the straight widths gradually change to be different by `dw`.
        length2: coupling region, where asymmetric straights gradually become the same width.
        length3: output region where the two straights separate.
        wg_sep: Distance between edge-to-edge in the coupling region (Region 2).
        input_wg_sep: Separation of the two straights at the input, edge-to-edge.
        output_wg_sep: Separation of the two straights at the output, edge-to-edge.
        dw: Change in straight width. In Region 1, top arm tapers to width+dw, bottom taper to width-dw.
        cross_section: cross_section spec.

    Notes:
        An adiabatic coupler: two guides `dw` wider and narrower than the
        profile S-bend in from `input_wg_sep`, taper back to the profile's width
        over `length2` at `wg_sep`, and S-bend out to `output_wg_sep`. The
        S-bends are gdsfactory's 201-point Beziers, here `bezier`.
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
