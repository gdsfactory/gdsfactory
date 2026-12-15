import gdsfactory as gf
from gdsfactory._stub import stub
from gdsfactory.component_functions._font_glyph import GLYPH, INDENT, WIDTH
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
import gdsfactory.component_functions as cf


@gf.cell
def text_lines(text="Chip\n01", size=0.4, layer="WG"):
    """Returns a Component from a text lines.

    Args:
        text: list of strings.
        size: text size.
        layer: text layer.

    Notes:
        Lines of `text_rectangular`, one per line of `text`, each `6 * size`
        below the last, the first `6 * size` below the origin. gdsfactory9 takes
        the lines as a tuple; here they are one string split on newlines.
    """
    return cf.text_lines(
        text=text, size=size, layer=layer, text_rectangular="text_rectangular"
    )


@gf.cell(symbol="text")
def text(text="abcd", size=10.0, position=(0.0, 0.0), justify="left", layer="WG"):
    """Text shapes.

    Args:
        text: string.
        size: in um of each character.
        position: x, y position.
        justify: left, right, center.
        layer: for the text.

    Notes:
        `text` in gdsfactory9's stroke font (`GLYPH`), `size` per 1000-unit glyph,
        lines split on newlines and justified about `position[0]`.
    """
    return cf.text(
        text=text, size=size, position=position, justify=justify, layer=layer
    )


@stub(reason="needs: port")
def text_klayout(*args, **kwargs):
    """gdsfactory9's ``text_klayout`` (a KLayout text cell)."""
