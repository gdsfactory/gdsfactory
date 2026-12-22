"""texts.text_rectangular: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.texts.text_rectangular_font import (
    _DEFAULT_GLYPHS,
    CHARACTERS,
    _glyph_layout,
)

__all__ = ["text_rectangular", "text_rectangular_multi_layer"]


def text_rectangular(
    text: str = "abcd",
    size: float = 10.0,
    position: tuple[float, float] = (0.0, 0.0),
    justify: str = "left",
    layer: gt.LayerSpec = "WG",
    layers: Sequence[gt.LayerSpec] | None = None,
    font: Callable[[], dict[str, list[str]]] | None = None,
) -> gf.Component:
    """Pixel based font, guaranteed to be manhattan, without acute angles.

    Args:
        text: string.
        size: pixel size in um.
        position: coordinate.
        justify: left, right or center.
        layer: for text.
        layers: optional for duplicating the text.
        font: function that returns dictionary of characters.

    Notes:
        `text` in the 5x5 pixel font, `size` per pixel, the whole block offset
        by `position`; lines split on newlines,
        each `6 * size` below the last. `justify` (left, center, right) aligns the
        text's left edge, middle or right edge with `position`'s x. `layers` draws
        it on extra layers too.
    """
    advance = size * 6
    default_glyphs = font is None
    characters = CHARACTERS if default_glyphs else font()
    squares = []
    xmin = xmax = None
    x = y = 0.0
    for line in text.split("\n"):
        for character in line:
            # A space advances; a character the font lacks is skipped.
            if character == " ":
                x += advance
                continue
            upper = character.upper()
            if default_glyphs:
                layout = _DEFAULT_GLYPHS.get(upper)
                if layout is None:
                    continue
                min_i, max_i, cells = layout
            else:
                rows = characters.get(upper)
                if rows is None:
                    continue
                min_i, max_i, cells = _glyph_layout(tuple(rows))
            if cells:
                low = x + min_i * size
                high = x + (max_i + 1) * size
                if xmin is None or low < xmin:
                    xmin = low
                if xmax is None or high > xmax:
                    xmax = high
                squares.extend([(x + i * size, y + j * size) for i, j in cells])
            x += advance
        y -= advance
        x = 0.0
    c = gf.Component("text_rectangular")
    if not squares:
        return c
    justify = justify.lower()
    if justify == "left":
        shift = -xmin
    elif justify == "right":
        shift = -xmax
    elif justify == "center":
        shift = -(xmin + xmax) / 2
    else:
        raise ValueError(f"justify={justify!r} not valid (left, center, right)")
    position_x, position_y = position
    dx = shift + position_x
    dy = position_y
    add_rectangle = c.add_rectangle
    for lay_spec in (layer, *(layers or ())):
        lay = get_layer(lay_spec)
        for sx, sy in squares:
            x0 = sx + dx
            y0 = sy + dy
            add_rectangle(lay, x0, y0, x0 + size, y0 + size)
    return c


def text_rectangular_multi_layer(
    text: str = "abcd",
    layers: Sequence[gt.LayerSpec] = ("WG", "M1", "M2", "MTOP"),
    text_factory: gt.ComponentSpecOrComponent = "text_rectangular",
    size: float = 10.0,
    justify: str = "left",
) -> gf.Component:
    """Returns rectangular text in different layers.

    Args:
        text: string of text.
        layers: list of layers to replicate the text.
        text_factory: function to create the text Components.
        size:
        justify:

    Keyword Args:
        size: pixel size.
        position: coordinate.
        justify: left, right or center.
        font: function that returns dictionary of characters.

    Notes:
        `text_factory` drawn on each of `layers` (WG, M1, M2 and MTOP by
        default).
    """
    c = gf.Component("text_rectangular_multi_layer")
    for layer in layers:
        c << gf.get_component(
            text_factory, text=text, size=size, justify=justify, layer=layer
        )
    return c
