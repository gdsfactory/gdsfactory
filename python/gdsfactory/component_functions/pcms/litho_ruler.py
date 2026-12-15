"""pcms.litho_ruler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.rectangle import rectangle


def litho_ruler(
    height=2.0,
    width=0.5,
    spacing=2.0,
    scale=(3, 1, 1, 1, 1, 2, 1, 1, 1, 1),
    num_marks=21,
    layer="WG",
    *,
    rectangle,
):
    """Ruler structure for lithographic measurement.

    Includes marks of varying scales to allow for easy reading by eye.

    based on phidl.geometry

    Args:
        height: Height of the ruling marks in um.
        width: Width of the ruling marks in um.
        spacing: Center-to-center spacing of the ruling marks in um.
        scale: Height scale pattern of marks.
        num_marks: Total number of marks to generate.
        layer: Specific layer to put the ruler geometry on.

    Notes:
        A ruler of `num_marks` marks, `spacing` apart, their heights cycling
        through `scale`.
    """
    c = gf.Component("litho_ruler")
    pitch = spacing + width
    for n in range(num_marks):
        mark = c << gf.get_cell(rectangle)(
            size=(width, height * scale[n % len(scale)]), layer=layer
        )
        mark.movex((n - num_marks / 2) * pitch + spacing / 2.0)
    return c
