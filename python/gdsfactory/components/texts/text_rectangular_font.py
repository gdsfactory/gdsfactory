import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.texts.text_rectangular_font import (
    FONT,
    _font,
    CHARACTERS,
    _pixels,
)
from gdsfactory.component_functions.texts.text_rectangular_font import (
    character_a,
    rectangular_font,
)


@gf.cell
def pixel_array(
    pixels="\n XXX\nX   X\nXXXXX\nX   X\nX   X\n\n", pixel_size=10.0, layer="M1"
):
    """Returns a pixel component from a string representing the pixels.

    Args:
        pixels: string representing the pixels
        pixel_size: width/height for each pixel
        layer: layer for each pixel

    Notes:
        Squares drawn from a picture: `X` or `1` is a pixel, rows top to bottom,
        separated by newlines. The default is gdsfactory9's: an "A".
    """
    return cf.pixel_array(pixels=pixels, pixel_size=pixel_size, layer=layer)
