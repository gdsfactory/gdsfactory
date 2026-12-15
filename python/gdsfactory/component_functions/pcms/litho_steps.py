"""pcms.litho_steps: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.texts.text import text


def litho_steps(
    line_widths=(1.0, 2.0, 4.0, 8.0, 16.0),
    line_spacing=10.0,
    height=100.0,
    layer="WG",
    *,
    rectangle,
    text,
):
    """Positive + negative tone linewidth test.

    used for lithography resolution test patterning
    based on phidl

    Args:
        line_widths: in um.
        line_spacing: in um.
        height: in um.
        layer: Specific layer to put the ruler geometry on.

    Notes:
        Positive/negative-tone linewidth test: a rotated `text` label of the
        widest line beside a row of `rectangle`s, one per width in `line_widths`.
    """
    c = gf.Component("litho_steps")
    height = height / 2
    ref = c << gf.get_cell(text)(
        text=str(line_widths[-1]), size=height, justify="center", layer=layer
    )
    ref.rotate(90)
    ref.movex(-height / 10)
    r1 = gf.get_cell(rectangle)(size=(line_spacing, height), layer=layer)
    (c << r1).movey(-height)
    count = 0.0
    for i in reversed(line_widths):
        count += line_spacing + i
        r2 = gf.get_cell(rectangle)(size=(i, height), layer=layer)
        (c << r1).movex(count).movey(-height)
        (c << r2).movex(count - i)
    return c
