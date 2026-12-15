"""pcms.verniers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.xsections import strip


def verniers(
    widths=(0.1, 0.2, 0.3, 0.4, 0.5),
    gap=0.1,
    xsize=100.0,
    layer_label="TEXT",
    straight="straight",
    cross_section="strip",
):
    """Returns a component with verniers.

    Args:
        widths: list of widths.
        gap: gap between verniers.
        xsize: size of the component.
        layer_label: layer for the labels.
        straight: straight function.
        cross_section: cross_section spec.

    Notes:
        A stack of `straight` bars of `widths`, `gap` apart, each labelled in nm
        on `layer_label`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("verniers")
    y = 0.0
    for width in widths:
        w = c << gf.get_component(
            straight, width=width, length=xsize, cross_section=cross_section
        )
        y += width / 2
        w.y = y
        c.add_label(get_layer(layer_label), text=str(int(width * 1e3)), position=(0, y))
        y += width / 2 + gap
    return c
