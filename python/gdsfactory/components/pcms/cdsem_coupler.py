import gdsfactory as gf
from gdsfactory.component_functions.couplers.coupler import coupler_straight
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def cdsem_coupler(
    length=420.0,
    gaps=(0.15, 0.2, 0.25),
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text="text_rectangular",
    spacing=7.0,
    positions=None,
    width=0.0,
    text_size=1.0,
):
    """Returns 2 coupled waveguides gap sweep.

    Args:
        length: for the line.
        gaps: list of gaps for the sweep.
        cross_section: for the lines.
        text: optional text for labels.
        spacing: Optional center to center spacing.
        positions: Optional positions for the text labels.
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
