import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.texts.text_rectangular import text_rectangular
import gdsfactory.component_functions as cf


@gf.cell
def ruler(
    height_long=55.0,
    height_short=5.0,
    height_numbered=10.0,
    width=2.0,
    spacing=5.0,
    layer="WG",
    text_size=3.5,
    marks=(
        -100,
        None,
        -90,
        None,
        -80,
        None,
        -70,
        None,
        -60,
        None,
        -50,
        None,
        -40,
        None,
        -30,
        None,
        -20,
        None,
        -10,
        None,
        0,
    ),
    long_marks=(-50, 0),
    bbox_layers=None,
    bbox_offset=3.0,
):
    """Ruler structure for lithographic measurement.

    Includes marks of varying scales to allow for easy reading by eye.

    Args:
        height_long: Height of the long ruling marks in um.
        height_short: Height of the short ruling marks in um.
        height_numbered: Height of the numbered ruling marks in um.
        width: Width of the ruling marks in um.
        spacing: Center-to-center spacing of the ruling marks in um.
        layer: Specific layer to put the ruler geometry on.
        text_size: Size of the text in um.
        marks: Height scale pattern of marks.
        long_marks: Marks that are long.
        bbox_layers: Layers to include in the bounding box.
        bbox_offset: Offsets for each bounding box layer.

    Notes:
        A ruler of `marks`, every other one numbered and those in `long_marks`
        `height_long` tall, `spacing` apart, the numbers turned a quarter round
        beside them. `bbox_layers` draws a bounding box grown by `bbox_offset`.
    """
    return cf.ruler(
        height_long=height_long,
        height_short=height_short,
        height_numbered=height_numbered,
        width=width,
        spacing=spacing,
        layer=layer,
        text_size=text_size,
        marks=marks,
        long_marks=long_marks,
        bbox_layers=bbox_layers,
        bbox_offset=bbox_offset,
        rectangle="rectangle",
        text_rectangular="text_rectangular",
    )
