"""pcms.cdsem_straight: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH, nm_text
from gdsfactory.component_functions.tapers._helpers import at_width

__all__ = ["cdsem_straight"]


def cdsem_straight(
    widths: Sequence[float] = (0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    length: float = LINE_LENGTH,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    spacing: float = 7.0,
    positions: Sequence[float | None] | None = None,
    text_size: float = 1.0,
    *,
    straight: gt.ComponentSpecOrComponent,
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
    c = gf.Component("cdsem_straight")
    if positions is None:
        positions = [i * spacing for i in range(len(widths))]
    p = 0.0
    for width, position in zip(widths, positions):
        line = c << gf.get_cell(straight)(
            length=length, cross_section=at_width(cross_section, width)
        )
        if position is not None:
            p = position
        line.ymin = p
        if text:
            label = c << gf.get_cell(text)(text=nm_text(width), size=text_size)
            label.xmin = line.xmax + 5
            label.ymin = p
    return c
