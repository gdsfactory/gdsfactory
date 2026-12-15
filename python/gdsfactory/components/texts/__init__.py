"""Texts component factories."""

from .text import text, text_lines
from .text_freetype import text_freetype
from .text_rectangular import text_rectangular, text_rectangular_multi_layer
from .text_rectangular_font import pixel_array

__all__ = [
    "pixel_array",
    "text",
    "text_freetype",
    "text_lines",
    "text_rectangular",
    "text_rectangular_multi_layer",
]
