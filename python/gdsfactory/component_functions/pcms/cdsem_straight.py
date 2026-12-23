"""pcms.cdsem_straight: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH
from gdsfactory.component_functions.xsections import strip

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
        cross_section: for the lines.
        text: optional text for labels.
        spacing: Optional center to center spacing.
        positions: Optional positions for the text labels.
        text_size: in um.

    Notes:
        Straights of each width in `widths`, `spacing` apart (`positions`
        overrides the y of each), each labelled with its width in nm, for CD-SEM.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cdsem_straight")
    straight_factory = gf.get_cell(straight)
    text_factory = gf.get_cell(text) if text else None
    if positions is None:
        positions = [i * spacing for i in range(len(widths))]
    p = 0.0
    for width, position in zip(widths, positions):
        line = c << straight_factory(length=length, cross_section=strip(width=width))
        p = position or p
        line.ymin = p
        if text_factory is not None:
            label = c << text_factory(text=str(int(width * 1e3)), size=text_size)
            label.xmin = line.xmax + 5
            label.ymin = p
    return c
