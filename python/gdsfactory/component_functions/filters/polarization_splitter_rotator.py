"""filters.polarization_splitter_rotator: gdsfactory-compatible cells rebuilt with gdsfactory10."""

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


def polarization_splitter_rotator(
    width_taper_in=(0.54, 0.69, 0.83),
    length_taper_in=(4.0, 44.0),
    width_coupler=(0.9, 0.404),
    length_coupler=7.0,
    gap=0.15,
    width_out=0.54,
    length_out=14.33,
    dy=5.0,
    cross_section="strip",
    *,
    coupler_straight_asymmetric,
    polarization_splitter_rotator_bend,
    taper,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("polarization_splitter_rotator")
    w0, w1, w2 = width_taper_in
    w3, w4 = width_coupler
    l1, l2 = length_taper_in
    l3 = l1 * (w3 - w2) / (w1 - w0)
    in1 = c << gf.get_cell(taper)(
        length=l1, width1=w0, width2=w1, cross_section=cross_section
    )
    in2 = c << gf.get_cell(taper)(
        length=l2, width1=w1, width2=w2, cross_section=cross_section
    )
    in3 = c << gf.get_cell(taper)(
        length=l3, width1=w2, width2=w3, cross_section=cross_section
    )
    coupler = c << gf.get_cell(coupler_straight_asymmetric)(
        length=length_coupler,
        gap=gap,
        width_top=w4,
        width_bot=w3,
        cross_section=cross_section,
    )
    out = c << gf.get_cell(taper)(
        length=length_out, width1=w3, width2=width_out, cross_section=cross_section
    )
    bend = c << gf.get_cell(polarization_splitter_rotator_bend)(
        length_out=length_out, dy=dy, width1=w4, width2=width_out
    )
    in3.connect("o2", coupler["o1"])
    in2.connect("o2", in3["o1"])
    in1.connect("o2", in2["o1"])
    out.connect("o1", coupler["o4"])
    bend.connect("o1", coupler["o3"])
    add_clockwise(c, [in1["o1"], bend["o2"], out["o2"]])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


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
    c = gf.Component("polarization_splitter_rotator_bend")
    points = bezier(
        ((0, 0), (length_out / 2, 0), (length_out / 2, dy), (length_out, dy)), 201
    )
    transition_sweep(
        c, points, strip(width=width1), strip(width=width2), "linear", "linear", 0, 0
    )
    return c
