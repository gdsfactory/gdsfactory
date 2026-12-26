from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["cdsem_coupler"]


@gf.cell
def cdsem_coupler(
    length: float = 420.0,
    gaps: Sequence[float] = (0.15, 0.2, 0.25),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    spacing: float = 7.0,
    positions: Sequence[float | None] | None = None,
    width: float | None = 0.0,
    text_size: float = 1.0,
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
    return cf.cdsem_coupler(
        length=length,
        gaps=gaps,
        cross_section=cross_section,
        text=text,
        spacing=spacing,
        positions=positions,
        width=width,
        text_size=text_size,
        coupler_straight="coupler_straight",
    )
