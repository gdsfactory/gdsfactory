"""pcms.cdsem_coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.xsections import strip


def cdsem_coupler(
    length=420.0,
    gaps=(0.15, 0.2, 0.25),
    cross_section="strip",
    text="text_rectangular",
    spacing=7.0,
    positions=None,
    width=0.0,
    text_size=1.0,
    *,
    coupler_straight,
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
        p = position or p
        line.ymin = p
        if text:
            label = c << gf.get_cell(text)(text=str(int(gap * 1e3)), size=text_size)
            label.xmin = line.xmax + 5
            label.ymin = p
    return c
