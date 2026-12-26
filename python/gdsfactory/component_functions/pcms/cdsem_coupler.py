"""pcms.cdsem_coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import nm_text
from gdsfactory.component_functions.xsections import strip

__all__ = ["cdsem_coupler"]


def cdsem_coupler(
    length: float = 420.0,
    gaps: Sequence[float] = (0.15, 0.2, 0.25),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    spacing: float = 7.0,
    positions: Sequence[float | None] | None = None,
    width: float | None = 0.0,
    text_size: float = 1.0,
    *,
    coupler_straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns 2 coupled waveguides gap sweep.

    Args:
        length: for the line.
        gaps: list of gaps for the sweep.
        cross_section: for the lines.
        text: optional text for labels.
        spacing: Vertical pitch in µm when positions are omitted.
        positions: Bottom y coordinates in µm, one per structure. Zero places
            it at y = 0; a None entry repeats the previous y (initially 0).
        width: width of the waveguide. If None, it will use the width of the cross_section.
        text_size: size of the text.

    Notes:
        `coupler_straight`s for each gap in `gaps`, `spacing` apart (`positions`
        overrides the y of each), each labelled with its gap in nm. `width` 0 means
        the profile's.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cdsem_coupler")
    xs = strip(width=width) if width else cross_section
    if positions is None:
        positions = [i * spacing for i in range(len(gaps))]
    p = 0.0
    for gap, position in zip(gaps, positions):
        line = c << gf.get_cell(coupler_straight)(
            length=length, cross_section=xs, gap=gap
        )
        if position is not None:
            p = position
        line.ymin = p
        if text:
            label = c << gf.get_cell(text)(text=nm_text(gap), size=text_size)
            label.xmin = line.xmax + 5
            label.ymin = p
    return c
