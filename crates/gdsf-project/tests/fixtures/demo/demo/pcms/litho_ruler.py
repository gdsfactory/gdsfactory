import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def litho_ruler(
    height=2.0,
    width=0.5,
    spacing=2.0,
    scale=(3, 1, 1, 1, 1, 2, 1, 1, 1, 1),
    num_marks=21,
    layer="WG",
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
    return cf.litho_ruler(
        height=height,
        width=width,
        spacing=spacing,
        scale=scale,
        num_marks=num_marks,
        layer=layer,
        rectangle="rectangle",
    )
