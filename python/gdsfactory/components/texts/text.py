from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory._stub import stub

__all__ = ["text", "text_klayout", "text_lines"]


@gf.cell
def text_lines(
    text: str = "Chip\n01",
    size: float = 0.4,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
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
def text(
    text: str = "abcd",
    size: float = 10.0,
    position: tuple[float, float] = (0.0, 0.0),
    justify: str = "left",
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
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
def text_klayout(*args: Any, **kwargs: Any) -> None:
    """gdsfactory9's ``text_klayout`` (a KLayout text cell)."""
