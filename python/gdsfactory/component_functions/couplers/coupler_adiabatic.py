"""couplers.coupler_adiabatic: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf

from gdsfactory.component_functions.bends.bend_s import bezier
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.cross_section import with_width


def coupler_adiabatic(length1=20.0, length2=50.0, length3=30.0, wg_sep=1.0, input_wg_sep=3.0, output_wg_sep=3.0, dw=0.1, cross_section="strip", *, bezier, coupler_straight, taper):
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
        wg_sep: Distance between center-to-center in the coupling region (Region 2).
        input_wg_sep: Separation of the two straights at the input, center-to-center.
        output_wg_sep: Separation of the two straights at the output, center-to-center.
        dw: Change in straight width. In Region 1, top arm tapers to width+dw/2.0, bottom taper to width-dw/2.0.
        cross_section: cross_section spec.

    Notes:
        An adiabatic coupler: the input and output S-bends are gdsfactory9's
        cubic Beziers through explicit control points, the coupling region is a
        `coupler_straight` and the width steps are `taper`s.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_adiabatic")
    width = float(cross_section.width)
    width_top = width + dw
    width_bot = width - dw
    x_top = with_width(cross_section, width_top)
    x_bot = with_width(cross_section, width_bot)

    control_points_input_top = (
        (0, 0),
        (length1 / 2.0, 0),
        (length1 / 2.0, -input_wg_sep / 2.0 + wg_sep / 2.0),
        (length1, -input_wg_sep / 2.0 + wg_sep / 2.0),
    )
    control_points_input_bottom = (
        (0, -input_wg_sep),
        (length1 / 2.0, -input_wg_sep),
        (length1 / 2.0, -input_wg_sep / 2.0 - wg_sep / 2.0),
        (length1, -input_wg_sep / 2.0 - wg_sep / 2.0),
    )
    control_points_output_top = (
        (length1 + length2, -input_wg_sep / 2.0 + wg_sep / 2.0),
        (length1 + length2 + length3 / 2.0, -input_wg_sep / 2.0 + wg_sep / 2.0),
        (length1 + length2 + length3 / 2.0, -input_wg_sep / 2.0 + output_wg_sep / 2.0),
        (length1 + length2 + length3, -input_wg_sep / 2.0 + output_wg_sep / 2.0),
    )

    coupler = c << gf.get_cell(coupler_straight)(length=length2, cross_section=cross_section)
    taper_top = c << gf.get_cell(taper)(width1=width, width2=width_top, cross_section=cross_section)
    taper_bot = c << gf.get_cell(taper)(width1=width, width2=width_bot, cross_section=cross_section)
    taper_bot.connect("o1", coupler["o1"])
    taper_top.connect("o1", coupler["o2"])

    sbend_left_top = c << gf.get_cell(bezier)(control_points=control_points_input_top, cross_section=x_top)
    sbend_left_bot = c << gf.get_cell(bezier)(control_points=control_points_input_bottom, cross_section=x_bot)
    sbend_left_top.connect("o2", taper_top["o2"])
    sbend_left_bot.connect("o2", taper_bot["o2"])

    sbend_right = gf.get_cell(bezier)(control_points=control_points_output_top, cross_section=cross_section)
    sbend_right_top = c << sbend_right
    sbend_right_bot = c << sbend_right
    sbend_right_top.connect("o1", coupler["o3"])
    sbend_right_bot.connect("o1", coupler["o4"], mirror=True)

    c.add_port("o1", port=sbend_left_bot["o1"])
    c.add_port("o2", port=sbend_left_top["o1"])
    c.add_port("o3", port=sbend_right_top["o2"])
    c.add_port("o4", port=sbend_right_bot["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
