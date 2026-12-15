import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell(symbol="text")
def text_freetype(
    text="a", size=10.0, justify="left", font=None, layer="WG", layers=None
):
    """Returns text Component.

    Args:
        text: string.
        size: in um.
        justify: left, right, center.
        font: Font face to use. Default DEPLOF does not require additional libraries, otherwise freetype load fonts. You can choose font by name (e.g. "Times New Roman"), or by file OTF or TTF filepath.
        layer: list of layers to use for the text.
        layers: list of layers to use for the text.

    Notes:
        `text_freetype`: real glyph outlines, rendered in Rust
        (`gdsfactory.text_freetype`) and hole-cut the way gdsfactory9's `_get_glyph` does. `font` is a path to a TrueType font; `None` uses
        the bundled public-domain OCR-A, standing in for gdsfactory9's
        proprietary default (`PATH.font_ocr`). `layers` draws it
        on each of those layers.
    """
    return cf.text_freetype(
        text=text, size=size, justify=justify, font=font, layer=layer, layers=layers
    )
