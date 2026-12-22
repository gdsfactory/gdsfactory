"""texts.text_rectangular_font: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import functools

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._stub import stub_value
from gdsfactory.component_functions.layers import get_layer

__all__ = ["CHARACTERS", "FONT", "character_a", "pixel_array", "rectangular_font"]

FONT = """\
A
1	1	1	1	1
1	0	0	0	1
1	1	1	0	1
1	0	0	0	1
1	0	0	0	1
B
1	1	1	1	1
1	0	0	0	1
1	0	1	1	1
1	0	0	0	1
1	0	1	1	1
C
1	1	1	1	1
1	0	0	0	1
1	0	0	0	0
1	0	0	0	1
1	1	1	1	1
D
1	1	1	1	1
1	0	0	0	1
1	0	0	0	1
1	0	0	0	1
1	0	1	1	1
E
1	1	1	1	1
1	0	0	0	0
1	0	1	1	0
1	0	0	0	0
1	0	1	1	1
F
1	1	1	1	1
1	0	0	0	0
1	0	1	1	0
1	0	0	0	0
1	0	0	0	0
G
1	1	1	1	1
1	0	0	0	0
1	0	1	1	1
1	0	0	0	1
1	1	1	1	1
H
1	0	0	0	1
1	0	0	0	1
1	1	1	1	1
1	0	0	0	1
1	0	0	0	1
I
1	1	1	1	1
0	0	1	0	0
0	0	1	0	0
0	0	1	0	0
1	1	1	1	1
J
0	0	0	0	1
0	0	0	0	1
0	0	0	0	1
1	0	0	0	1
1	1	1	1	1
K
1	0	0	0	1
1	0	0	1	1
1	1	1	1	0
1	0	0	1	1
1	0	0	0	1
L
1	0	0	0	0
1	0	0	0	0
1	0	0	0	0
1	0	0	0	0
1	1	1	1	1
M
1	1	0	1	1
1	1	1	1	1
1	0	1	0	1
1	0	0	0	1
1	0	0	0	1
N
1	1	1	0	1
1	0	1	0	1
1	0	1	1	1
1	0	0	1	1
1	0	0	0	1
O
1	1	1	1	1
1	0	0	0	1
1	0	0	0	1
1	0	0	0	1
1	1	0	1	1
P
1	1	1	1	1
1	0	0	0	1
1	0	1	1	1
1	0	0	0	0
1	0	0	0	0
Q
1	1	1	1	0
1	0	0	1	0
1	0	0	1	0
1	0	0	1	0
1	1	1	1	1
R
1	1	1	1	0
1	0	0	1	0
1	0	1	1	1
1	0	0	0	1
1	0	0	0	1
S
1	1	1	1	1
1	1	0	0	0
0	1	1	1	0
0	0	0	1	1
1	1	1	1	1
T
1	1	1	1	1
0	0	1	0	0
0	0	1	0	0
0	0	1	0	0
0	0	1	0	0
U
1	0	0	0	1
1	0	0	0	1
1	0	0	0	1
1	0	0	0	1
1	1	1	1	1
V
1	0	0	0	1
0	0	0	0	0
0	1	0	1	0
0	0	0	0	0
0	0	1	0	0
W
1	0	0	0	1
1	0	0	0	1
1	0	1	0	1
1	1	1	1	1
1	1	0	1	1
X
1	1	0	1	1
1	1	1	1	1
0	1	1	1	0
1	1	1	1	1
1	1	0	1	1
Y
1	0	0	0	1
1	0	0	0	1
1	1	1	1	1
0	0	1	0	0
0	0	1	0	0
Z
1	1	1	1	1
0	0	0	1	1
0	0	1	1	0
0	1	1	0	0
1	1	1	1	1
1
0	1	1	0	0
0	0	1	0	0
0	0	1	0	0
0	0	1	0	0
0	1	1	1	0
2
1	1	1	1	1
0	0	0	1	1
1	1	1	1	1
1	1	0	0	0
1	1	1	1	1
3
1	1	1	1	1
0	0	0	1	1
1	1	1	1	1
0	0	0	1	1
1	1	1	1	1
4
1	0	0	1	1
1	0	0	1	1
1	1	1	1	1
0	0	0	1	1
0	0	0	1	1
5
1	1	1	1	1
1	1	0	0	0
1	1	1	1	1
0	0	0	1	1
1	1	1	1	1
6
1	1	1	1	1
1	0	0	0	0
1	1	1	1	1
1	1	0	1	1
1	1	1	1	1
7
1	1	1	1	1
0	0	0	1	1
0	0	0	1	1
0	0	0	1	1
0	0	0	1	1
8
1	1	1	1	1
1	1	0	1	1
1	1	1	1	1
1	1	0	1	1
1	1	1	1	1
9
1	1	1	1	1
1	1	0	1	1
1	1	1	1	1
0	0	0	1	1
0	0	0	1	1
0
0	1	1	1	1
0	1	0	0	1
0	1	0	0	1
0	1	0	0	1
0	1	1	1	1
+
0	0	0	0	0
0	0	1	0	0
0	1	1	1	0
0	0	1	0	0
0	0	0	0	0
-
0	0	0	0	0
0	0	0	0	0
0	1	1	1	0
0	0	0	0	0
0	0	0	0	0
_
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	1	1	1	0
.
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	0	1	0	0

0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
0	0	0	0	0
"""


def _font() -> dict[str, list[str]]:
    """The pixel table as `{character: [row, ...]}`, rows top to bottom."""
    characters: dict[str, list[str]] = {}
    lines = FONT.split("\n")
    while lines:
        line = lines.pop(0)
        if not line:
            break
        rows: list[str] = [
            lines.pop(0).replace("\t", "").replace(" ", "") for _ in range(5)
        ]
        characters[line[0]] = rows
    return characters


CHARACTERS = _font()


@functools.lru_cache(maxsize=256)
def _glyph_layout(
    rows: tuple[str, ...],
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """A glyph's lit pixel offsets, bottom row first, and its column span."""
    cells = []
    min_i = max_i = 0
    for j, row in enumerate(reversed([row for row in rows if row])):
        for i, pixel in enumerate(row):
            if pixel in ("X", "1"):
                cells.append((i, j))
                if len(cells) == 1:
                    min_i = max_i = i
                else:
                    if i < min_i:
                        min_i = i
                    elif i > max_i:
                        max_i = i
    return min_i, max_i, tuple(cells)


def _pixels(
    rows: list[str], pixel_size: float, x0: float, y0: float
) -> list[tuple[float, float]]:
    """The squares a glyph's rows draw, bottom row at `y0`."""
    _, _, cells = _glyph_layout(tuple(rows))
    return [(x0 + i * pixel_size, y0 + j * pixel_size) for i, j in cells]


_DEFAULT_GLYPHS = {
    character: _glyph_layout(tuple(rows)) for character, rows in CHARACTERS.items()
}


def pixel_array(
    pixels: str = "\n XXX\nX   X\nXXXXX\nX   X\nX   X\n\n",
    pixel_size: float = 10.0,
    layer: gt.LayerSpec = "M1",
) -> gf.Component:
    """Returns a pixel component from a string representing the pixels.

    Args:
        pixels: string representing the pixels
        pixel_size: width/height for each pixel
        layer: layer for each pixel

    Notes:
        Squares drawn from a picture: `X` or `1` is a pixel, rows top to bottom,
        separated by newlines. The default is gdsfactory9's: an "A".
    """
    c = gf.Component("pixel_array")
    lay = get_layer(layer)
    for x, y in _pixels(pixels.split("\n"), pixel_size, 0.0, 0.0):
        c.add_rectangle(lay, x, y, x + pixel_size, y + pixel_size)
    return c


# gdsfactory9's glyph dictionary under its own name; gdsfactory10 builds it in `_font`.
rectangular_font = _font
# gdsfactory's ASCII "A"; documentation only.
character_a = stub_value(
    "gdsfactory.component_functions.texts.text_rectangular_font.character_a"
)
