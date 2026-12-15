"""pcms.cdsem_straight_density: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def cdsem_straight_density(
    widths=(0.3,) * 10,
    gaps=(0.3,) * 10,
    length=420.0,
    label="",
    text_size=1.0,
    text="text_rectangular",
    cross_section="strip",
    *,
    straight,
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
    from gdsfactory.cross_section import with_width

    c = gf.Component("cdsem_straight_density")
    width, gap = widths[0], gaps[0]
    label = label or f"{int(width * 1e3)} {int(gap * 1e3)}"
    ymin = 0.0
    ref = None
    for width, gap in zip(widths, gaps):
        tooth = gf.get_cell(straight)(
            length=length,
            cross_section=with_width(gf.get_cross_section(cross_section), width),
        )
        ref = c << tooth
        ref.ymin = ymin
        ymin += width + gap
    if ref is not None:
        marker = c << gf.get_cell(text)(text=label, size=text_size)
        marker.xmin = ref.xmax + 5
    return c


# gdsfactory's default ten equal widths and gaps.
widths = 10 * (0.3,)
gaps = 10 * (0.3,)
