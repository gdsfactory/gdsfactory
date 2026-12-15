import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH

__all__ = ["cdsem_bend180"]


@gf.cell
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
