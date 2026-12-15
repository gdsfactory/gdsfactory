"""pcms.cdsem_bend180: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.bends.bend_circular import bend_circular
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def cdsem_bend180(
    width=0.5,
    radius=10.0,
    wg_length=LINE_LENGTH,
    straight="straight",
    bend90="bend_circular",
    cross_section="strip",
    text="text_rectangular",
    text_size=1.0,
):
    """Returns CDSEM structures.

    Args:
        width: of the line.
        radius: um.
        wg_length: in um.
        straight: spec.
        bend90: spec.
        cross_section: spec.
        text: spec.
        text_size: um.

    Notes:
        A U-turn of two circular strip bends of `width` with `wg_length`
        straights on both ends, labelled with its width in nm, turned a quarter
        round (`wg_length` 0 means twice the radius).
    """
    from gdsfactory.cross_section import with_width

    c = gf.Component("cdsem_bend180")
    wg_length = wg_length or 2 * radius
    xs = with_width(gf.get_cross_section(cross_section), width)
    bend = gf.get_component(bend90, radius=radius, cross_section=xs)
    wg = gf.get_component(straight, length=wg_length, cross_section=xs)
    b1 = c << bend
    b2 = (c << bend).connect("o2", b1["o1"])
    w1 = (c << wg).connect("o1", b1["o2"])
    w2 = (c << wg).connect("o1", b2["o1"])
    label = c << gf.get_cell(text)(text=str(int(width * 1e3)), size=text_size)
    label.ymax = b2.ymin - 5
    label.x = 0
    # gdsfactory builds this and places it turned a quarter round in a new
    # component; here every reference is turned about the origin instead.
    for ref in (b1, b2, w1, w2, label):
        ref.rotate(90)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
