"""pcms.verniers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.pcms._helpers import nm_text

__all__ = ["verniers"]


def verniers(
    widths: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
    gap: float = 0.1,
    xsize: float = 100.0,
    layer_label: gt.LayerSpec = "TEXT",
    straight: gt.ComponentSpecOrComponent = "straight",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
        c.add_label(get_layer(layer_label), text=nm_text(width), position=(0, y))
        y += width / 2 + gap
    return c
