"""mmis.mmi2x2_with_sbend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import numpy as np

from gdsfactory.component_functions.bends.bend_s import bend_s
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip


def mmi2x2_with_sbend(
    with_sbend=True, s_bend="bend_s", cross_section="strip", *, taper
):
    """Returns mmi2x2 for Cband.

    C_band 2x2MMI in 220nm thick silicon
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-25-23-28957&id=376719>

    Args:
        with_sbend: add sbend.
        s_bend: S-bend function.
        cross_section: spec.

    Notes:
        A compact 2x2 MMI: a section whose width steps through a five-point
        profile, 0.5 -> 0.7 um tapers at its four corners, and (`with_sbend`)
        an S-bend on each taper. `o1`/`o2` west, `o3`/`o4` east.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mmi2x2_with_sbend")
    layer, _ = core(cross_section)
    # gdsfactory extrudes a straight 8 um path of five points whose width
    # follows this profile; the edges are straight between them.
    x = np.linspace(0, 2 * 2.4 + 2 * 1.6, 5)
    half = np.array([2 * 0.7 + 0.2, 1.48, 1.48, 1.48, 1.6]) / 2
    c.add_polygon(list(zip(x, half)) + list(zip(x[::-1], -half[::-1])), layer)
    tip = gf.get_cell(taper)(
        length=1, width1=0.5, width2=0.7, cross_section=cross_section
    )
    top_left = (c << tip).move((-1, 0.45))
    bottom_left = (c << tip).move((-1, -0.45))
    top_right = (c << tip).mirror(p1=(0, 1), p2=(0, 0)).move((9, 0.45))
    bottom_right = (c << tip).mirror(p1=(0, 1), p2=(0, 0)).move((9, -0.45))
    if not with_sbend:
        c.add_port("o2", port=top_left["o1"])
        c.add_port("o1", port=bottom_left["o1"])
        c.add_port("o3", port=top_right["o1"])
        c.add_port("o4", port=bottom_right["o1"])
        return c
    sbend = gf.get_component(s_bend, cross_section=cross_section)
    tl = (c << sbend).connect("o1", top_left["o1"], mirror=True)
    bl = (c << sbend).connect("o1", bottom_left["o1"])
    tr = (c << sbend).connect("o1", top_right["o1"])
    br = (c << sbend).connect("o1", bottom_right["o1"], mirror=True)
    c.add_port("o1", port=bl["o2"])
    c.add_port("o2", port=tl["o2"])
    c.add_port("o3", port=tr["o2"])
    c.add_port("o4", port=br["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
