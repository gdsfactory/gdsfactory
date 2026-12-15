import gdsfactory as gf
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.bends.bend_s import bend_s
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler")
def coupler_full(
    coupling_length=40.0,
    dx=10.0,
    dy=4.8,
    gap=0.5,
    dw=0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width=None,
):
    """Adiabatic Full coupler.

    Design based on asymmetric adiabatic full
    coupler designs, such as the one reported in 'Integrated Optic Adiabatic
    Devices on Silicon' by Y. Shani, et al (IEEE Journal of Quantum
    Electronics, Vol. 27, No. 3 March 1991).

    1. is the first half of the input S-bend straight where the
    input straights widths taper by +dw and -dw,
    2. is the second half of the S-bend straight with constant,
    unbalanced widths,
    3. is the coupling region where the straights from unbalanced widths to
    balanced widths to reverse polarity unbalanced widths,
    4. is the fixed width straight that curves away from the coupling region,
    5.is the final curve where the straights taper back to the regular width
    specified in the straight template.

    Args:
        coupling_length: Length of the coupling region in um.
        dx: Length of the bend regions in um.
        dy: Port-to-port distance between the bend regions in um.
        gap: Distance between the two straights in um.
        dw: delta width. Top arm tapers to width - dw, bottom to width + dw in um.
        cross_section: cross-section spec.
        width: width of the waveguide. If None, it will use the width of the cross_section.

    Notes:
        An adiabatic full coupler: two guides `dw` wider and narrower than the
        profile taper past each other over `coupling_length`, `gap` apart, with
        S-bends fanning in and out to `dy`.
    """
    return cf.coupler_full(
        coupling_length=coupling_length,
        dx=dx,
        dy=dy,
        gap=gap,
        dw=dw,
        cross_section=cross_section,
        width=width,
        bend_s="bend_s",
        taper="taper",
    )
