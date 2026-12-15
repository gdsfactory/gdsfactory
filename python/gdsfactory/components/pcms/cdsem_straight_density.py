import gdsfactory as gf
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf
from gdsfactory.component_functions.pcms.cdsem_straight_density import gaps, widths


@gf.cell
def cdsem_straight_density(
    widths=(0.3,) * 10,
    gaps=(0.3,) * 10,
    length=420.0,
    label="",
    text_size=1.0,
    text="text_rectangular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns sweep of dense straight lines.

    Args:
        widths: list of widths.
        gaps: list of gaps.
        length: of the lines.
        label: defaults to widths[0] gaps[0].
        text_size: size of the text.
        text: optional function for text.
        cross_section: spec.

    Notes:
        A strip straight per `(width, gap)` in `widths`/`gaps`, stacked, labelled
        (by default with the first width and gap in nm).
    """
    return cf.cdsem_straight_density(
        widths=widths,
        gaps=gaps,
        length=length,
        label=label,
        text_size=text_size,
        text=text,
        cross_section=cross_section,
        straight="straight",
    )
