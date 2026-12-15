import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.texts.text import text
import gdsfactory.component_functions as cf


@gf.cell
def die(
    size=(10000.0, 10000.0),
    street_width=100.0,
    street_length=1000.0,
    die_name="chip99",
    text_size=100.0,
    text_location="SW",
    layer="FLOORPLAN",
    bbox_layer="FLOORPLAN",
    text_layer="WG",
    text="text",
    draw_corners=False,
):
    """Returns die with optional markers marking the boundary of the die.

    Args:
        size: x, y dimensions of the die.
        street_width: Width of the corner marks for die-sawing.
        street_length: Length of the corner marks for die-sawing.
        die_name: Label text. If None, no label is added.
        text_size: Label text size.
        text_location: {'NW', 'N', 'NE', 'SW', 'S', 'SE'} or (x, y) coordinate.
        layer: For street widths. None to not draw the street widths.
        bbox_layer: optional bbox layer drawn bounding box around the die.
        text_layer: Layer for the die name text.
        text: function use for generating text. Needs to accept text, size, layer.
        draw_corners: True draws only corners. False draws a square die.

    Notes:
        A die floorplan: four corner street marks and a bounding box on
        `FLOORPLAN`, with `die_name` set by the `text` factory at `text_location`
        (a compass point or an (x, y) pair).
    """
    return cf.die(
        size=size,
        street_width=street_width,
        street_length=street_length,
        die_name=die_name,
        text_size=text_size,
        text_location=text_location,
        layer=layer,
        bbox_layer=bbox_layer,
        text_layer=text_layer,
        text=text,
        draw_corners=draw_corners,
    )
