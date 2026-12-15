import gdsfactory as gf
from gdsfactory.component_functions._geometry import (
    add_clockwise,
    bezier,
    transition_sweep,
)
from gdsfactory.component_functions.couplers.coupler_straight_asymmetric import (
    coupler_straight_asymmetric,
)
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def polarization_splitter_rotator(
    width_taper_in=(0.54, 0.69, 0.83),
    length_taper_in=(4.0, 44.0),
    width_coupler=(0.9, 0.404),
    length_coupler=7.0,
    gap=0.15,
    width_out=0.54,
    length_out=14.33,
    dy=5.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns polarization splitter rotator.

    "Novel concept for ultracompact polarization splitter-rotator
    based on silicon nanowires." By D. Dai, and J. E. Bowers
    (Optics express vol 19, no. 11 pp. 10940-10949 (2011)).

    Args:
        width_taper_in: Three west widths of the input tapers in um.
        length_taper_in: Two or three length of the bend regions in um.
        width_coupler: Top and bottom widths of the coupling region in um.
        length_coupler: Length of the coupling region in um.
        gap: Distance between the coupler in um.
        width_out: Width of the splitter region in um.
        length_out: Length of the splitter region in um.
        dy: Port-to-port distance between the splitter region in um.
        cross_section: cross-section spec.

    Notes:
        The length of third input taper is automatically determined
        if only two lengths are in arguments.

    Notes:
        A polarization splitter-rotator: three tapers into an asymmetric
        coupler, whose wide guide tapers out to `width_out` (`o2`) and whose
        narrow one leaves through an S-bend widening linearly to `width_out`
        (`o3`). The third input taper's length follows from the first's slope.
    """
    return cf.polarization_splitter_rotator(
        width_taper_in=width_taper_in,
        length_taper_in=length_taper_in,
        width_coupler=width_coupler,
        length_coupler=length_coupler,
        gap=gap,
        width_out=width_out,
        length_out=length_out,
        dy=dy,
        cross_section=cross_section,
        coupler_straight_asymmetric="coupler_straight_asymmetric",
        polarization_splitter_rotator_bend="polarization_splitter_rotator_bend",
        taper="taper",
    )


@gf.cell(symbol="sbend")
def polarization_splitter_rotator_bend(
    length_out=14.33, dy=5.0, width1=0.404, width2=0.54
):
    """`polarization_splitter_rotator`'s S-bend: a 201-point Bezier whose
    width grows linearly with its length from `width1` to `width2`.

    Args:
        length_out: length of the output S-bend.
        dy: vertical offset of the S-bend.
        width1: width at the input.
        width2: width at the output.
    """
    return cf.polarization_splitter_rotator_bend(
        length_out=length_out, dy=dy, width1=width1, width2=width2
    )
