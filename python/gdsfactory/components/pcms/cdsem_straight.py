import gdsfactory as gf
from gdsfactory.component_functions.pcms._helpers import LINE_LENGTH
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def cdsem_straight(
    widths=(0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    length=LINE_LENGTH,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text="text_rectangular",
    spacing=7.0,
    positions=None,
    text_size=1.0,
):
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
