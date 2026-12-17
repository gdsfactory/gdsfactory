"""couplers.coupler_broadband: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler_broadband"]


def coupler_broadband(
    w_sc: float = 0.5,
    gap_sc: float = 0.2,
    w_top: float = 0.6,
    gap_pc: float = 0.3,
    legnth_taper: float = 1.0,
    length_coupler_straight: float = 12.4,
    lenght_coupler_big_gap: float = 4.7,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    coupler_straight: gt.ComponentSpecOrComponent = "coupler_straight",
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_broadband")
    layer, width = core(cross_section)
    L_t, L_2, L_1 = legnth_taper, lenght_coupler_big_gap, length_coupler_straight
    y_coupler = -w_sc + width / 2 + gap_pc / 2
    coupler = gf.get_cell(coupler_straight)(
        length=L_1, gap=gap_sc, cross_section=cross_section
    )
    bend_component = gf.get_cell(bend)(radius=radius, cross_section=cross_section)
    left = c << coupler
    left.xmin = -L_2 / 2 - L_t - L_1
    left.y = y_coupler
    bend_lb = (c << bend_component).connect("o1", left["o1"])
    bend_lt = (c << bend_component).connect("o1", left["o2"], mirror=True)
    primary = cross_section.core_bands[0]
    for lay, w in [(layer, None)] + [
        (band_layer, (high - low) / 2)
        for index, (band_layer, low, high) in enumerate(cross_section.bands())
        if index != primary
    ]:
        if w is None:
            top = [
                (L_2 / 2 + L_t, 0),
                (L_2 / 2 + L_t, w_sc),
                (L_2 / 2 + L_t, w_sc),
                (L_2 / 2, w_top),
                (-L_2 / 2, w_top),
                (-L_2 / 2 - L_t, w_sc),
                (-L_2 / 2 - L_t, w_sc),
                (-L_2 / 2 - L_t, 0),
            ]
            bot = [
                (L_2 / 2 + L_t, -gap_sc - w_sc),
                (L_2 / 2 + L_t, -gap_sc),
                (L_2 / 2 + L_t, -gap_sc),
                (L_2 / 2, -gap_pc),
                (-L_2 / 2, -gap_pc),
                (-L_2 / 2 - L_t, -gap_sc),
                (-L_2 / 2 - L_t, -gap_sc),
                (-L_2 / 2 - L_t, -gap_sc - w_sc),
            ]
        else:
            top = [
                (L_2 / 2 + L_t, -w),
                (L_2 / 2 + L_t, w),
                (L_2 / 2 + L_t, w),
                (L_2 / 2, w_top + w),
                (-L_2 / 2, w_top + w),
                (-L_2 / 2 - L_t, w),
                (-L_2 / 2 - L_t, w),
                (-L_2 / 2 - L_t, -w),
            ]
            bot = [
                (L_2 / 2 + L_t, -gap_sc - w),
                (L_2 / 2 + L_t, -gap_sc + w),
                (L_2 / 2 + L_t, -gap_sc + w),
                (L_2 / 2, -gap_pc + w),
                (-L_2 / 2, -gap_pc + w),
                (-L_2 / 2 - L_t, -gap_sc + w),
                (-L_2 / 2 - L_t, -gap_sc + w),
                (-L_2 / 2 - L_t, -gap_sc - w),
            ]
        c.add_polygon(top, lay)
        c.add_polygon(bot, lay)
    right = c << coupler
    right.xmax = L_2 / 2 + L_t + L_1
    right.y = y_coupler
    bend_rb = (c << bend_component).connect("o1", right["o3"])
    bend_rt = (c << bend_component).connect("o1", right["o4"], mirror=True)
    c.add_port("o1", port=bend_lb["o2"])
    c.add_port("o2", port=bend_lt["o2"])
    c.add_port("o3", port=bend_rt["o2"])
    c.add_port("o4", port=bend_rb["o2"])
    return c
