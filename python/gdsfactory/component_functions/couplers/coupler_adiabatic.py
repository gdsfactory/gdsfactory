"""couplers.coupler_adiabatic: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.cross_section import with_width

__all__ = ["coupler_adiabatic"]


def coupler_adiabatic(
    length1: float = 20.0,
    length2: float = 50.0,
    length3: float = 30.0,
    wg_sep: float = 1.0,
    input_wg_sep: float = 3.0,
    output_wg_sep: float = 3.0,
    dw: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bezier: gt.ComponentSpecOrComponent,
    coupler_straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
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

    # The straight sets the gap only; the tapers span the entire coupling region.
    coupler = c << gf.get_cell(coupler_straight)(
        length=0, gap=wg_sep, cross_section=cross_section
    )
    taper_top = c << gf.get_cell(taper)(
        length=length2, width1=width, width2=width_top, cross_section=cross_section
    )
    taper_bot = c << gf.get_cell(taper)(
        length=length2, width1=width, width2=width_bot, cross_section=cross_section
    )
    taper_bot.connect("o1", coupler["o1"])
    taper_top.connect("o1", coupler["o2"])

    sbend_left_top = c << gf.get_cell(bezier)(
        control_points=control_points_input_top, cross_section=x_top
    )
    sbend_left_bot = c << gf.get_cell(bezier)(
        control_points=control_points_input_bottom, cross_section=x_bot
    )
    sbend_left_top.connect("o2", taper_top["o2"])
    sbend_left_bot.connect("o2", taper_bot["o2"])

    sbend_right = gf.get_cell(bezier)(
        control_points=control_points_output_top, cross_section=cross_section
    )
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
