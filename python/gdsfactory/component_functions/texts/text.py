"""texts.text: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._stub import stub
from gdsfactory.component_functions._font_glyph import GLYPH, INDENT, WIDTH
from gdsfactory.component_functions.layers import get_layer

__all__ = ["text", "text_klayout", "text_lines"]


def text_lines(
    text: str = "Chip\n01",
    size: float = 0.4,
    layer: gt.LayerSpec = "WG",
    *,
    text_rectangular: gt.ComponentSpecOrComponent,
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
    c = gf.Component("text_lines")
    for i, line in enumerate(text.split("\n")):
        (c << gf.get_cell(text_rectangular)(text=line, size=size, layer=layer)).movey(
            -6 * size * (i + 1)
        )
    return c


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
    scaling = size / 1000
    position_x, position_y = position
    xoffset = position_x
    yoffset = position_y
    lay = get_layer(layer)
    c = gf.Component("text")
    for line in text.split("\n"):
        line_polys = []
        for character in line:
            ascii_val = ord(character)
            if character == " ":
                xoffset += 500 * scaling
            elif 33 <= ascii_val <= 126:
                for poly in GLYPH[ascii_val]:
                    line_polys.append(
                        [
                            (x * scaling + xoffset, y * scaling + yoffset)
                            for x, y in poly
                        ]
                    )
                xoffset += (WIDTH[ascii_val] + INDENT[ascii_val]) * scaling
            else:
                raise ValueError(f"No character with ascii value {ascii_val!r}")
        if line_polys:
            xs = [x for poly in line_polys for x, _ in poly]
            if justify == "left":
                shift = position_x - min(xs)
            elif justify == "right":
                shift = position_x - max(xs)
            elif justify == "center":
                shift = position_x - (min(xs) + max(xs)) / 2
            else:
                raise ValueError(
                    f"justify = {justify!r} not in ('center', 'right', 'left')"
                )
            for poly in line_polys:
                points = [(x + shift, y) for x, y in poly]
                # `GLYPH` stores each contour closed (its last point repeats the
                # first), and `add_polygon` closes a polygon itself, so handing
                # it the closed list leaves a duplicated vertex — a zero-length
                # edge gdsfactory's text does not carry, which perturbs a
                # boolean XOR against it (`version_stamp`'s sliver). The
                # comparison is by tolerance: `x * scaling + xoffset` is applied
                # to the same glyph coordinate twice, and that can differ by a
                # float ULP (six orders below the database grid).
                closes = (
                    len(points) > 1
                    and abs(points[-1][0] - points[0][0]) <= 1e-9
                    and abs(points[-1][1] - points[0][1]) <= 1e-9
                )
                if closes:
                    points = points[:-1]
                c.add_polygon(np.asarray(points, dtype=float), lay)
        yoffset -= 1500 * scaling
        xoffset = position_x
    return c


@stub(reason="needs: port")
def text_klayout(*args: object, **kwargs: object) -> None:
    """Returns a text component.

    Args:

    Notes:
        gdsfactory9's ``text_klayout`` (a KLayout text cell).
    """
