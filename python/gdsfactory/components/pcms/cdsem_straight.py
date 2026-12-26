from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH

__all__ = ["cdsem_straight"]


@gf.cell
def cdsem_straight(
    widths: Sequence[float] = (0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    length: float = LINE_LENGTH,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    spacing: float = 7.0,
    positions: Sequence[float | None] | None = None,
    text_size: float = 1.0,
) -> gf.Component:
    """Returns straight waveguide lines width sweep.

    Args:
        widths: for the sweep.
        length: for the line.
        cross_section: for the lines, drawn at each of `widths`.
        text: optional text for labels.
        spacing: Vertical pitch in µm when positions are omitted.
        positions: Bottom y coordinates in µm, one per structure. Zero places
            it at y = 0; a None entry repeats the previous y (initially 0).
        text_size: in um.

    Notes:
        Straights of each width in `widths`, `spacing` apart (`positions`
        overrides the y of each), each labelled with its width in nm, for CD-SEM.
    """
    return cf.cdsem_straight(
        widths=widths,
        length=length,
        cross_section=cross_section,
        text=text,
        spacing=spacing,
        positions=positions,
        text_size=text_size,
        straight="straight",
    )
