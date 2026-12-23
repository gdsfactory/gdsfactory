"""pcms.litho_steps: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["litho_steps"]


def litho_steps(
    line_widths: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
    line_spacing: float = 10.0,
    height: float = 100.0,
    layer: gt.LayerSpec = "WG",
    *,
    rectangle: gt.ComponentSpecOrComponent,
    text: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    rectangle_factory = gf.get_cell(rectangle)
    rectangles = {}

    def bar(bar_width: float) -> gf.Component:
        component = rectangles.get(bar_width)
        if component is None:
            component = rectangles[bar_width] = rectangle_factory(
                size=(bar_width, height), layer=layer
            )
        return component

    r1 = bar(line_spacing)
    (c << r1).movey(-height)
    count = 0.0
    for i in reversed(line_widths):
        count += line_spacing + i
        (c << r1).movex(count).movey(-height)
        (c << bar(i)).movex(count - i)
    return c
