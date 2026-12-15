import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_circular import bend_circular
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def cdsem_bend180(
    width=0.5,
    radius=10.0,
    wg_length=LINE_LENGTH,
    straight="straight",
    bend90="bend_circular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.cdsem_bend180(
        width=width,
        radius=radius,
        wg_length=wg_length,
        straight=straight,
        bend90=bend90,
        cross_section=cross_section,
        text=text,
        text_size=text_size,
    )
