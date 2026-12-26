"""pcms.cdsem_bend180: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH, nm_text

__all__ = ["cdsem_bend180"]


def cdsem_bend180(
    width: float = 0.5,
    radius: float = 10.0,
    wg_length: float | None = LINE_LENGTH,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend90: gt.ComponentSpecOrComponent = "bend_circular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent = "text_rectangular",
    text_size: float = 1.0,
) -> gf.Component:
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
    label = c << gf.get_cell(text)(text=nm_text(width), size=text_size)
    label.ymax = b2.ymin - 5
    label.x = 0
    # gdsfactory builds this and places it turned a quarter round in a new
    # component; here every reference is turned about the origin instead.
    for ref in (b1, b2, w1, w2, label):
        ref.rotate(90)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
